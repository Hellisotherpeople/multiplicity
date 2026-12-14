import AppKit
import Foundation

final class MultiplicityMenuBarApp: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private var statusHeaderItem: NSMenuItem!
    private var toggleSoundItem: NSMenuItem!
    private var daemonStatusItem: NSMenuItem!
    private var toggleDaemonItem: NSMenuItem!
    private var testItem: NSMenuItem!

    private var timer: Timer?
    private var daemonUp = false
    private var manifoldCount = 0

    private let soundsDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".claude/sounds")
    private var muteFile: URL { soundsDir.appendingPathComponent(".muted") }
    private var daemonPlist: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/com.claude.titan-os.plist")
    }
    private var ctlScript: String { soundsDir.appendingPathComponent("titan_ctl.sh").path }

    private var isMuted: Bool {
        FileManager.default.fileExists(atPath: muteFile.path)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu()
        menu.delegate = self

        statusHeaderItem = NSMenuItem(title: "Multiplicity", action: nil, keyEquivalent: "")
        statusHeaderItem.isEnabled = false
        menu.addItem(statusHeaderItem)

        toggleSoundItem = NSMenuItem(title: "Mute Sound", action: #selector(toggleSound), keyEquivalent: "m")
        toggleSoundItem.target = self
        menu.addItem(toggleSoundItem)

        menu.addItem(NSMenuItem.separator())

        daemonStatusItem = NSMenuItem(title: "Daemon: Checking…", action: nil, keyEquivalent: "")
        daemonStatusItem.isEnabled = false
        menu.addItem(daemonStatusItem)

        toggleDaemonItem = NSMenuItem(title: "Stop Daemon", action: #selector(toggleDaemon), keyEquivalent: "")
        toggleDaemonItem.target = self
        menu.addItem(toggleDaemonItem)

        testItem = NSMenuItem(title: "Test Voice", action: #selector(testVoice), keyEquivalent: "t")
        testItem.target = self
        menu.addItem(testItem)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "Quit Menu Bar App", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
        refreshIconAndLabels()
        pollDaemonHealth()

        // Keep icon in sync if toggled from CLI (titan_ctl.sh mute/unmute)
        timer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: true) { [weak self] _ in
            self?.refreshIconAndLabels()
            self?.pollDaemonHealth()
        }
    }

    func menuWillOpen(_ menu: NSMenu) {
        refreshIconAndLabels()
        pollDaemonHealth()
    }

    private func refreshIconAndLabels() {
        let muted = isMuted
        if let button = statusItem.button {
            let symbolName = muted ? "speaker.slash" : "waveform"
            let desc = muted ? "Multiplicity Muted" : "Multiplicity Active"
            if let img = NSImage(systemSymbolName: symbolName, accessibilityDescription: desc) {
                img.isTemplate = true
                button.image = img
                button.title = ""
            } else {
                button.title = muted ? "M✕" : "M◉"
            }
            button.toolTip = muted
                ? "Multiplicity: Muted (click to enable)"
                : "Multiplicity: Active (click to mute)"
        }

        statusHeaderItem.title = muted ? "Multiplicity: Muted" : "Multiplicity: Active"
        toggleSoundItem.title = muted ? "Turn Sound On" : "Mute Sound"
        testItem.isEnabled = !muted && daemonUp

        if daemonUp {
            daemonStatusItem.title = manifoldCount > 0
                ? "Daemon: Running (\(manifoldCount) voices)"
                : "Daemon: Running"
            toggleDaemonItem.title = "Stop Daemon (Free RAM)"
        } else {
            daemonStatusItem.title = "Daemon: Stopped"
            toggleDaemonItem.title = "Start Daemon"
        }
    }

    private func pollDaemonHealth() {
        guard let url = URL(string: "http://127.0.0.1:7274/health") else { return }
        var req = URLRequest(url: url, timeoutInterval: 1.0)
        req.httpMethod = "GET"
        URLSession.shared.dataTask(with: req) { [weak self] data, resp, _ in
            var ok = false
            var count = 0
            if let http = resp as? HTTPURLResponse, http.statusCode == 200, let data = data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                ok = true
                count = (obj["manifold_voices"] as? Int) ?? 0
            }
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.daemonUp = ok
                self.manifoldCount = count
                self.refreshIconAndLabels()
            }
        }.resume()
    }

    @objc private func toggleSound() {
        if isMuted {
            try? FileManager.default.removeItem(at: muteFile)
        } else {
            FileManager.default.createFile(atPath: muteFile.path, contents: nil)
            runShell("/usr/bin/pkill -f 'afplay.*sounds' >/dev/null 2>&1 || true")
        }
        refreshIconAndLabels()
    }

    @objc private func toggleDaemon() {
        let plistPath = daemonPlist.path
        if daemonUp {
            if FileManager.default.fileExists(atPath: plistPath) {
                runShell("/bin/launchctl unload \"\(plistPath)\" >/dev/null 2>&1 || true")
            }
            runShell("\"\(ctlScript)\" stop >/dev/null 2>&1 || true")
            daemonUp = false
        } else {
            if FileManager.default.fileExists(atPath: plistPath) {
                runShell("/bin/launchctl load -w \"\(plistPath)\" >/dev/null 2>&1 || true")
            } else {
                runShell("\"\(ctlScript)\" start >/dev/null 2>&1 &")
            }
        }
        refreshIconAndLabels()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) { [weak self] in
            self?.pollDaemonHealth()
        }
    }

    @objc private func testVoice() {
        guard !isMuted else { return }
        runShell("\"\(ctlScript)\" say ronin 'Audio channel active. Control returns to Origin.' >/dev/null 2>&1 &")
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }

    private func runShell(_ cmd: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        p.arguments = ["-c", cmd]
        try? p.run()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = MultiplicityMenuBarApp()
app.delegate = delegate
app.run()

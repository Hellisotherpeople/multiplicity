import AppKit
import Foundation

final class MultiplicityMenuBarApp: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private var statusHeaderItem: NSMenuItem!
    private var toggleSoundItem: NSMenuItem!
    private var volumeLabel: NSTextField!
    private var volumeSlider: NSSlider!
    private var daemonStatusItem: NSMenuItem!
    private var toggleDaemonItem: NSMenuItem!
    private var testItem: NSMenuItem!

    private var timer: Timer?
    private var daemonUp = false
    private var manifoldCount = 0

    private let soundsDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".claude/sounds")
    private var muteFile: URL { soundsDir.appendingPathComponent(".muted") }
    private var volumeFile: URL { soundsDir.appendingPathComponent(".volume") }
    private var daemonPlist: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/com.claude.titan-os.plist")
    }
    private var ctlScript: String { soundsDir.appendingPathComponent("titan_ctl.sh").path }

    private var isMuted: Bool {
        FileManager.default.fileExists(atPath: muteFile.path)
    }

    private func readVolume() -> Double {
        if let raw = try? String(contentsOf: volumeFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
           let v = Double(raw), v >= 0.05 && v <= 1.0 {
            return v
        }
        return 0.65
    }

    private func writeVolume(_ v: Double) {
        let clamped = min(max(v, 0.05), 1.0)
        try? String(format: "%.2f\n", clamped).write(to: volumeFile, atomically: true, encoding: .utf8)
    }

    private func makeVolumeMenuItem() -> NSMenuItem {
        let item = NSMenuItem()
        let container = NSView(frame: NSRect(x: 0, y: 0, width: 220, height: 46))

        volumeLabel = NSTextField(labelWithString: "Volume: 65%")
        volumeLabel.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        volumeLabel.textColor = .secondaryLabelColor
        volumeLabel.frame = NSRect(x: 16, y: 24, width: 188, height: 16)
        container.addSubview(volumeLabel)

        volumeSlider = NSSlider(value: readVolume(), minValue: 0.05, maxValue: 1.0, target: self, action: #selector(volumeChanged(_:)))
        volumeSlider.isContinuous = true
        volumeSlider.frame = NSRect(x: 16, y: 4, width: 188, height: 20)
        container.addSubview(volumeSlider)

        item.view = container
        return item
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

        menu.addItem(makeVolumeMenuItem())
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

    /// Draw our bespoke Multiplicity geometric rosette (3 interwoven orbital ellipses converging
    /// on a radiant Origin dot) as a crisp Retina template image — completely distinct from
    /// macOS's native Sound/Speaker icons.
    private func makeMenuBarIcon(muted: Bool) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let img = NSImage(size: size, flipped: false) { rect in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let cx = rect.midX
            let cy = rect.midY

            ctx.saveGState()
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)

            let color = NSColor.black.withAlphaComponent(muted ? 0.45 : 1.0)
            color.setStroke()
            color.setFill()

            // Three interwoven 60°-rotated manifold orbits converging through Origin
            let rx: CGFloat = 7.3
            let ry: CGFloat = 2.85
            for deg in [0.0, 60.0, 120.0] {
                ctx.saveGState()
                ctx.translateBy(x: cx, y: cy)
                ctx.rotate(by: CGFloat(deg * .pi / 180.0))
                let orbit = CGRect(x: -rx, y: -ry, width: rx * 2, height: ry * 2)
                ctx.setLineWidth(muted ? 1.05 : 1.25)
                ctx.strokeEllipse(in: orbit)
                ctx.restoreGState()
            }

            // Central Origin core: solid bright dot when Active, hollow ring when Muted
            let coreR: CGFloat = 2.2
            let coreRect = CGRect(x: cx - coreR, y: cy - coreR, width: coreR * 2, height: coreR * 2)
            if muted {
                ctx.setLineWidth(1.1)
                ctx.strokeEllipse(in: coreRect)
            } else {
                ctx.fillEllipse(in: coreRect)
            }

            // Crisp diagonal slash across the rosette when Muted (still unmistakably Multiplicity, never a speaker!)
            if muted {
                NSColor.black.setStroke()
                ctx.setLineWidth(1.65)
                ctx.setLineCap(.round)
                ctx.move(to: CGPoint(x: 2.4, y: 15.6))
                ctx.addLine(to: CGPoint(x: 15.6, y: 2.4))
                ctx.strokePath()
            }

            ctx.restoreGState()
            return true
        }
        img.isTemplate = true
        return img
    }

    private func refreshIconAndLabels() {
        let muted = isMuted
        if let button = statusItem.button {
            button.image = makeMenuBarIcon(muted: muted)
            button.title = ""
            button.toolTip = muted
                ? "Multiplicity: Muted (click to enable)"
                : "Multiplicity: Active (click to mute)"
        }

        statusHeaderItem.title = muted ? "Multiplicity: Muted" : "Multiplicity: Active"
        toggleSoundItem.title = muted ? "Turn Sound On" : "Mute Sound"
        let vol = readVolume()
        volumeSlider.doubleValue = vol
        volumeLabel.stringValue = "Volume: \(Int(round(vol * 100)))%"
        volumeSlider.isEnabled = !muted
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

    @objc private func volumeChanged(_ sender: NSSlider) {
        let v = sender.doubleValue
        writeVolume(v)
        volumeLabel.stringValue = "Volume: \(Int(round(v * 100)))%"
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

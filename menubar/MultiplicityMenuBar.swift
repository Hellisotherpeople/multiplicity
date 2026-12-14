import AppKit
import CoreAudio
import Foundation

final class MultiplicityMenuBarApp: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem!
    private var statusHeaderItem: NSMenuItem!
    private var toggleSoundItem: NSMenuItem!
    private var volumeLabel: NSTextField!
    private var volumeSlider: NSSlider!
    private var cohesionLabel: NSTextField!
    private var cohesionSlider: NSSlider!

    private var modeItems: [String: NSMenuItem] = [:]
    private var autoMuteMicItem: NSMenuItem!
    private var chimeItem: NSMenuItem!
    private var queueItem: NSMenuItem!
    private var minDurItems: [Double: NSMenuItem] = [:]

    private var recentMenu: NSMenu!
    private var daemonStatusItem: NSMenuItem!
    private var toggleDaemonItem: NSMenuItem!
    private var testItem: NSMenuItem!

    private var timer: Timer?
    private var cohesionDebounce: Timer?
    private var daemonUp = false
    private var manifoldCount = 0
    private var micActive = false
    private var synthesizingTest = false

    private var currentMode = "mosaic"
    private var currentCohesion = 0.45
    private var instantChime = true
    private var queuePlayback = true
    private var minTurnSeconds = 0.0
    private var recentEntries: [[String: Any]] = []

    private let baseURL = "http://127.0.0.1:7274"
    private let soundsDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".claude/sounds")
    private var muteFile: URL { soundsDir.appendingPathComponent(".muted") }
    private var autoMuteFile: URL { soundsDir.appendingPathComponent(".auto_muted") }
    private var autoMutePrefFile: URL { soundsDir.appendingPathComponent(".auto_mute_pref") }
    private var volumeFile: URL { soundsDir.appendingPathComponent(".volume") }
    private var daemonPlist: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/com.claude.titan-os.plist")
    }
    private var ctlScript: String { soundsDir.appendingPathComponent("titan_ctl.sh").path }

    private var isManuallyMuted: Bool {
        FileManager.default.fileExists(atPath: muteFile.path)
    }

    private var isAutoMuteEnabled: Bool {
        if let raw = try? String(contentsOf: autoMutePrefFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines) {
            return raw != "0"
        }
        return true // ON by default
    }

    private var isEffectivelyMuted: Bool {
        isManuallyMuted || (isAutoMuteEnabled && micActive)
    }

    // MARK: - CoreAudio Live Microphone Detection

    private func detectActiveMicrophone() -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize) == noErr,
              dataSize > 0 else { return false }

        let count = Int(dataSize) / MemoryLayout<AudioDeviceID>.size
        var devices = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &devices) == noErr else {
            return false
        }

        for dev in devices {
            // Check if device has any input channels
            var inAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyStreamConfiguration,
                mScope: kAudioDevicePropertyScopeInput,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfgSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(dev, &inAddr, 0, nil, &cfgSize) == noErr, cfgSize > 0 else {
                continue
            }
            let bufPtr = UnsafeMutableRawPointer.allocate(byteCount: Int(cfgSize), alignment: MemoryLayout<AudioBufferList>.alignment)
            defer { bufPtr.deallocate() }
            guard AudioObjectGetPropertyData(dev, &inAddr, 0, nil, &cfgSize, bufPtr) == noErr else { continue }
            let abl = UnsafeMutableAudioBufferListPointer(bufPtr.assumingMemoryBound(to: AudioBufferList.self))
            let inputChannels = abl.reduce(0) { $0 + Int($1.mNumberChannels) }
            if inputChannels == 0 { continue }

            // Check if this input device is currently running anywhere (Zoom, Meet, Slack, FaceTime, etc.)
            var runAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
                mScope: kAudioDevicePropertyScopeInput,
                mElement: kAudioObjectPropertyElementMain
            )
            var running: UInt32 = 0
            var runSize = UInt32(MemoryLayout<UInt32>.size)
            if AudioObjectGetPropertyData(dev, &runAddr, 0, nil, &runSize, &running) == noErr, running != 0 {
                return true
            }
        }
        return false
    }

    private func syncAutoMuteState() {
        let nowActive = isAutoMuteEnabled && detectActiveMicrophone()
        let changed = (nowActive != micActive)
        micActive = nowActive
        if nowActive {
            if !FileManager.default.fileExists(atPath: autoMuteFile.path) {
                FileManager.default.createFile(atPath: autoMuteFile.path, contents: nil)
                stopAllAudio()
            }
        } else {
            if FileManager.default.fileExists(atPath: autoMuteFile.path) {
                try? FileManager.default.removeItem(at: autoMuteFile)
            }
        }
        if changed {
            refreshIconAndLabels()
        }
    }

    // MARK: - Persistence & HTTP Helpers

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

    private func postJSON(_ path: String, body: [String: Any], completion: (([String: Any]?) -> Void)? = nil) {
        guard let url = URL(string: "\(baseURL)\(path)"),
              let data = try? JSONSerialization.data(withJSONObject: body) else {
            completion?(nil)
            return
        }
        var req = URLRequest(url: url, timeoutInterval: 20.0)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = data
        URLSession.shared.dataTask(with: req) { d, _, _ in
            let parsed = d.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            DispatchQueue.main.async { completion?(parsed) }
        }.resume()
    }

    private func stopAllAudio() {
        postJSON("/stop-audio", body: [:])
        runShell("/usr/bin/pkill -f 'afplay.*sounds' >/dev/null 2>&1 || true")
    }

    // MARK: - Custom Slider Menu Items

    private func makeSliderMenuItem(
        title: String,
        value: Double,
        minVal: Double,
        maxVal: Double,
        action: Selector
    ) -> (NSMenuItem, NSTextField, NSSlider) {
        let item = NSMenuItem()
        let container = NSView(frame: NSRect(x: 0, y: 0, width: 230, height: 44))

        let lbl = NSTextField(labelWithString: title)
        lbl.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        lbl.textColor = .secondaryLabelColor
        lbl.frame = NSRect(x: 16, y: 23, width: 198, height: 15)
        container.addSubview(lbl)

        let sld = NSSlider(value: value, minValue: minVal, maxValue: maxVal, target: self, action: action)
        sld.isContinuous = true
        sld.frame = NSRect(x: 16, y: 3, width: 198, height: 20)
        container.addSubview(sld)

        item.view = container
        return (item, lbl, sld)
    }

    // MARK: - App Lifecycle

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

        let (volItem, vLbl, vSld) = makeSliderMenuItem(
            title: "Volume: 65%", value: readVolume(), minVal: 0.05, maxVal: 1.0, action: #selector(volumeChanged(_:))
        )
        volumeLabel = vLbl
        volumeSlider = vSld
        menu.addItem(volItem)

        let (cohItem, cLbl, cSld) = makeSliderMenuItem(
            title: "Voice Cohesion: 45%", value: currentCohesion, minVal: 0.0, maxVal: 0.85, action: #selector(cohesionChanged(_:))
        )
        cohesionLabel = cLbl
        cohesionSlider = cSld
        menu.addItem(cohItem)

        menu.addItem(NSMenuItem.separator())

        // Mode submenu
        let modeParent = NSMenuItem(title: "Voice Mode", action: nil, keyEquivalent: "")
        let modeSub = NSMenu()
        for (key, label) in [("mosaic", "Liquid Mosaic"), ("choir", "Warm Choir"), ("solo", "Solo Voice")] {
            let mi = NSMenuItem(title: label, action: #selector(selectMode(_:)), keyEquivalent: "")
            mi.target = self
            mi.representedObject = key
            modeSub.addItem(mi)
            modeItems[key] = mi
        }
        modeParent.submenu = modeSub
        menu.addItem(modeParent)

        // Options submenu
        let optParent = NSMenuItem(title: "Options", action: nil, keyEquivalent: "")
        let optSub = NSMenu()

        autoMuteMicItem = NSMenuItem(title: "Auto-Mute on Active Mic", action: #selector(toggleAutoMuteMic), keyEquivalent: "")
        autoMuteMicItem.target = self
        optSub.addItem(autoMuteMicItem)

        chimeItem = NSMenuItem(title: "Instant Onset Chime", action: #selector(toggleInstantChime), keyEquivalent: "")
        chimeItem.target = self
        optSub.addItem(chimeItem)

        queueItem = NSMenuItem(title: "Queue Overlapping Turns", action: #selector(toggleQueuePlayback), keyEquivalent: "")
        queueItem.target = self
        optSub.addItem(queueItem)

        optSub.addItem(NSMenuItem.separator())
        let minDurParent = NSMenuItem(title: "Speak on Turns ≥", action: nil, keyEquivalent: "")
        let minDurSub = NSMenu()
        for (sec, lbl) in [(0.0, "All turns"), (8.0, "8 seconds"), (20.0, "20 seconds")] {
            let di = NSMenuItem(title: lbl, action: #selector(selectMinTurn(_:)), keyEquivalent: "")
            di.target = self
            di.representedObject = sec
            minDurSub.addItem(di)
            minDurItems[sec] = di
        }
        minDurParent.submenu = minDurSub
        optSub.addItem(minDurParent)

        optParent.submenu = optSub
        menu.addItem(optParent)

        // Recent Lines submenu
        let recentParent = NSMenuItem(title: "Recent Lines", action: nil, keyEquivalent: "")
        recentMenu = NSMenu()
        recentParent.submenu = recentMenu
        menu.addItem(recentParent)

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
        syncAutoMuteState()
        refreshIconAndLabels()
        pollDaemonHealth()
        pollHistory()

        timer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.syncAutoMuteState()
            self?.refreshIconAndLabels()
            self?.pollDaemonHealth()
        }
    }

    func menuWillOpen(_ menu: NSMenu) {
        syncAutoMuteState()
        refreshIconAndLabels()
        pollDaemonHealth()
        pollHistory()
    }

    // MARK: - Bespoke Multiplicity Rosette Icon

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

            let coreR: CGFloat = 2.2
            let coreRect = CGRect(x: cx - coreR, y: cy - coreR, width: coreR * 2, height: coreR * 2)
            if muted {
                ctx.setLineWidth(1.1)
                ctx.strokeEllipse(in: coreRect)
                NSColor.black.setStroke()
                ctx.setLineWidth(1.65)
                ctx.setLineCap(.round)
                ctx.move(to: CGPoint(x: 2.4, y: 15.6))
                ctx.addLine(to: CGPoint(x: 15.6, y: 2.4))
                ctx.strokePath()
            } else {
                ctx.fillEllipse(in: coreRect)
            }

            ctx.restoreGState()
            return true
        }
        img.isTemplate = true
        return img
    }

    private func refreshIconAndLabels() {
        let manual = isManuallyMuted
        let effective = isEffectivelyMuted

        if let button = statusItem.button {
            button.image = makeMenuBarIcon(muted: effective)
            button.title = ""
            if manual {
                button.toolTip = "Multiplicity: Muted (click to enable)"
            } else if micActive && isAutoMuteEnabled {
                button.toolTip = "Multiplicity: Auto-Muted while microphone is active"
            } else {
                button.toolTip = "Multiplicity: Active (click to mute)"
            }
        }

        if manual {
            statusHeaderItem.title = "Multiplicity: Muted"
        } else if micActive && isAutoMuteEnabled {
            statusHeaderItem.title = "Multiplicity: Auto-Muted (Mic Active)"
        } else {
            statusHeaderItem.title = "Multiplicity: Active"
        }

        toggleSoundItem.title = manual ? "Turn Sound On" : "Mute Sound"

        let vol = readVolume()
        volumeSlider.doubleValue = vol
        volumeLabel.stringValue = "Volume: \(Int(round(vol * 100)))%"
        volumeSlider.isEnabled = !effective

        cohesionSlider.doubleValue = currentCohesion
        cohesionLabel.stringValue = "Voice Cohesion: \(Int(round(currentCohesion * 100)))%"
        cohesionSlider.isEnabled = daemonUp

        for (k, item) in modeItems {
            item.state = (k == currentMode) ? .on : .off
            item.isEnabled = daemonUp
        }

        autoMuteMicItem.state = isAutoMuteEnabled ? .on : .off
        chimeItem.state = instantChime ? .on : .off
        chimeItem.isEnabled = daemonUp
        queueItem.state = queuePlayback ? .on : .off
        queueItem.isEnabled = daemonUp

        for (sec, item) in minDurItems {
            item.state = (abs(sec - minTurnSeconds) < 0.5) ? .on : .off
            item.isEnabled = daemonUp
        }

        testItem.title = synthesizingTest ? "Synthesizing…" : "Test Voice"
        testItem.isEnabled = !effective && daemonUp && !synthesizingTest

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

    private func rebuildRecentMenu() {
        recentMenu.removeAllItems()
        if recentEntries.isEmpty {
            let empty = NSMenuItem(title: "No lines generated yet", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            recentMenu.addItem(empty)
            return
        }

        for entry in recentEntries.reversed().prefix(8) {
            let ts = (entry["ts"] as? String) ?? ""
            let txt = (entry["text"] as? String) ?? ""
            let wav = (entry["wav"] as? String) ?? ""
            let shortTxt = txt.count > 46 ? String(txt.prefix(45)) + "…" : txt
            let item = NSMenuItem(title: "[\(ts)] \(shortTxt)", action: #selector(replayLine(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = wav
            item.isEnabled = !wav.isEmpty && daemonUp
            recentMenu.addItem(item)
        }

        recentMenu.addItem(NSMenuItem.separator())
        let pinLast = NSMenuItem(title: "Pin Most Recent Line to Custom", action: #selector(pinLastLine), keyEquivalent: "")
        pinLast.target = self
        pinLast.isEnabled = daemonUp
        recentMenu.addItem(pinLast)
    }

    // MARK: - Daemon Polling

    private func pollDaemonHealth() {
        guard let url = URL(string: "\(baseURL)/health") else { return }
        var req = URLRequest(url: url, timeoutInterval: 1.0)
        req.httpMethod = "GET"
        URLSession.shared.dataTask(with: req) { [weak self] data, resp, _ in
            var ok = false
            var count = 0
            var cfg: [String: Any]?
            if let http = resp as? HTTPURLResponse, http.statusCode == 200, let data = data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                ok = true
                count = (obj["manifold_voices"] as? Int) ?? 0
                cfg = obj["config"] as? [String: Any]
            }
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.daemonUp = ok
                self.manifoldCount = count
                if let cfg = cfg {
                    if let m = cfg["mode"] as? String { self.currentMode = m }
                    if let c = cfg["cohesion"] as? Double { self.currentCohesion = c }
                    if let ch = cfg["instant_chime"] as? Bool { self.instantChime = ch }
                    if let q = cfg["queue_playback"] as? Bool { self.queuePlayback = q }
                    if let md = cfg["min_turn_seconds"] as? Double { self.minTurnSeconds = md }
                }
                self.refreshIconAndLabels()
            }
        }.resume()
    }

    private func pollHistory() {
        guard let url = URL(string: "\(baseURL)/history") else { return }
        URLSession.shared.dataTask(with: URLRequest(url: url, timeoutInterval: 1.2)) { [weak self] data, resp, _ in
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200, let data = data,
                  let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return }
            DispatchQueue.main.async {
                self?.recentEntries = arr
                self?.rebuildRecentMenu()
            }
        }.resume()
    }

    // MARK: - Actions

    @objc private func volumeChanged(_ sender: NSSlider) {
        let v = sender.doubleValue
        writeVolume(v)
        volumeLabel.stringValue = "Volume: \(Int(round(v * 100)))%"
    }

    @objc private func cohesionChanged(_ sender: NSSlider) {
        let v = sender.doubleValue
        currentCohesion = v
        cohesionLabel.stringValue = "Voice Cohesion: \(Int(round(v * 100)))%"
        cohesionDebounce?.invalidate()
        cohesionDebounce = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: false) { [weak self] _ in
            self?.postJSON("/config", body: ["cohesion": v])
        }
    }

    @objc private func selectMode(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        currentMode = key
        refreshIconAndLabels()
        postJSON("/config", body: ["mode": key])
    }

    @objc private func toggleAutoMuteMic() {
        let next = !isAutoMuteEnabled
        try? (next ? "1\n" : "0\n").write(to: autoMutePrefFile, atomically: true, encoding: .utf8)
        syncAutoMuteState()
        refreshIconAndLabels()
    }

    @objc private func toggleInstantChime() {
        instantChime.toggle()
        refreshIconAndLabels()
        postJSON("/config", body: ["instant_chime": instantChime])
    }

    @objc private func toggleQueuePlayback() {
        queuePlayback.toggle()
        refreshIconAndLabels()
        postJSON("/config", body: ["queue_playback": queuePlayback])
    }

    @objc private func selectMinTurn(_ sender: NSMenuItem) {
        guard let sec = sender.representedObject as? Double else { return }
        minTurnSeconds = sec
        refreshIconAndLabels()
        postJSON("/config", body: ["min_turn_seconds": sec])
    }

    @objc private func replayLine(_ sender: NSMenuItem) {
        guard let wav = sender.representedObject as? String, !wav.isEmpty else { return }
        postJSON("/replay", body: ["wav": wav, "volume": String(format: "%.2f", readVolume())])
    }

    @objc private func pinLastLine() {
        postJSON("/pin", body: [:])
    }

    @objc private func toggleSound() {
        if isManuallyMuted {
            try? FileManager.default.removeItem(at: muteFile)
        } else {
            FileManager.default.createFile(atPath: muteFile.path, contents: nil)
            stopAllAudio()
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
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in
            self?.pollDaemonHealth()
        }
    }

    @objc private func testVoice() {
        guard !isEffectivelyMuted && daemonUp && !synthesizingTest else { return }
        synthesizingTest = true
        refreshIconAndLabels()
        postJSON("/say", body: [
            "text": "Audio channel active. Control returns to Origin.",
            "telemetry": ["turn_type": "substantial", "needs_decision": false],
            "volume": String(format: "%.2f", readVolume()),
            "play": true,
        ]) { [weak self] _ in
            self?.synthesizingTest = false
            self?.refreshIconAndLabels()
            self?.pollHistory()
        }
    }

    @objc private func quitApp() {
        if FileManager.default.fileExists(atPath: autoMuteFile.path) {
            try? FileManager.default.removeItem(at: autoMuteFile)
        }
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

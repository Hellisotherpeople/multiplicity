import AppKit
import AudioToolbox
import AVFoundation
import Carbon
import CoreAudio
import Foundation
import Network
import ScreenCaptureKit
import Vision

// =============================================================================
// Native AVAudioEngine Player (live mid-sentence volume, smooth fade-out,
// explicit CoreAudio output device routing)
// =============================================================================

final class NativeAudioPlayer {
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let lock = NSLock()
    private var currentVolume: Float = 0.65
    private var selectedDeviceID: AudioDeviceID? = nil
    private var playSemaphore: DispatchSemaphore?
    private(set) var isPlaying: Bool = false
    var onStateChange: ((Bool) -> Void)?

    init() {
        engine.attach(playerNode)
        if #available(macOS 27.0, *) {
            _ = try? engine.connectNode(playerNode, to: engine.mainMixerNode, format: nil)
        } else {
            engine.connect(playerNode, to: engine.mainMixerNode, format: nil)
        }
        engine.mainMixerNode.outputVolume = currentVolume
    }

    func setVolume(_ vol: Float) {
        let clamped = min(max(vol, 0.0), 1.5)
        lock.lock()
        currentVolume = clamped
        engine.mainMixerNode.outputVolume = clamped
        lock.unlock()
    }

    func setOutputDevice(_ deviceID: AudioDeviceID?) {
        lock.lock()
        selectedDeviceID = deviceID
        if engine.isRunning {
            playerNode.stop()
            engine.stop()
        }
        applyOutputDeviceLocked()
        lock.unlock()
    }

    private func applyOutputDeviceLocked() {
        var devID: AudioDeviceID
        if let chosen = selectedDeviceID {
            devID = chosen
        } else {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var defID: AudioDeviceID = 0
            var size = UInt32(MemoryLayout<AudioDeviceID>.size)
            guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &defID) == noErr else {
                return
            }
            devID = defID
        }
        let applyToUnit: (AudioUnit) -> Void = { unit in
            var id = devID
            AudioUnitSetProperty(
                unit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &id,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
        }
        if #available(macOS 27.0, *) {
            engine.outputNode.withAudioUnit { maybeUnit in
                if let u = maybeUnit { applyToUnit(u) }
            }
        } else if let u = engine.outputNode.audioUnit {
            applyToUnit(u)
        }
    }

    func playBlocking(wavPath: String, volume: Float) -> Bool {
        let url = URL(fileURLWithPath: wavPath)
        guard let file = try? AVAudioFile(forReading: url) else { return false }

        let sem = DispatchSemaphore(value: 0)
        lock.lock()
        // Stop any previous playback cleanly
        if playerNode.isPlaying {
            playerNode.stop()
            playSemaphore?.signal()
        }
        playSemaphore = sem
        currentVolume = min(max(volume, 0.0), 1.5)

        // Reconnect with the file's exact processing format (handles mono or stereo cleanly)
        if engine.isRunning {
            engine.stop()
        }
        applyOutputDeviceLocked()
        engine.disconnectNodeOutput(playerNode)
        if #available(macOS 27.0, *) {
            _ = try? engine.connectNode(playerNode, to: engine.mainMixerNode, format: file.processingFormat)
        } else {
            engine.connect(playerNode, to: engine.mainMixerNode, format: file.processingFormat)
        }
        engine.mainMixerNode.outputVolume = currentVolume

        do {
            try engine.start()
        } catch {
            isPlaying = false
            playSemaphore = nil
            lock.unlock()
            return false
        }

        isPlaying = true
        let cb = onStateChange
        playerNode.scheduleFile(file, at: nil, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self = self else { return }
            self.lock.lock()
            let matches = (self.playSemaphore === sem)
            if matches {
                self.isPlaying = false
                self.playSemaphore = nil
            }
            self.lock.unlock()
            sem.signal()
            if matches {
                DispatchQueue.main.async { self.onStateChange?(false) }
            }
        }
        if #available(macOS 27.0, *) {
            _ = try? playerNode.playAudio()
        } else {
            playerNode.play()
        }
        lock.unlock()

        DispatchQueue.main.async { cb?(true) }
        _ = sem.wait(timeout: .now() + 28.0)
        return true
    }

    func fadeOutAndStop() {
        lock.lock()
        let wasPlaying = isPlaying || playerNode.isPlaying
        let startVol = engine.mainMixerNode.outputVolume
        lock.unlock()
        guard wasPlaying else { return }

        // Smooth 160ms linear fade-out so muting never clicks or jolts
        let steps = 8
        for i in 1...steps {
            let v = startVol * Float(steps - i) / Float(steps)
            engine.mainMixerNode.outputVolume = v
            Thread.sleep(forTimeInterval: 0.02)
        }

        lock.lock()
        playerNode.stop()
        engine.mainMixerNode.outputVolume = currentVolume
        isPlaying = false
        playSemaphore?.signal()
        playSemaphore = nil
        let cb = onStateChange
        lock.unlock()
        DispatchQueue.main.async { cb?(false) }
    }
}

// =============================================================================
// Tiny Localhost HTTP Audio Endpoint (127.0.0.1:7275) for titan_daemon.py
// =============================================================================

final class LocalAudioServer {
    private var listener: NWListener?
    private let player: NativeAudioPlayer
    private let queue = DispatchQueue(label: "com.claude.titan-os.audio-server", qos: .userInitiated)

    init(player: NativeAudioPlayer) {
        self.player = player
    }

    func start(port: UInt16 = 7275) {
        guard let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: nwPort)
        guard let l = try? NWListener(using: params) else { return }
        l.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }
        l.start(queue: queue)
        listener = l
    }

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, _, _ in
            guard let self = self, let data = data, let raw = String(data: data, encoding: .utf8) else {
                conn.cancel()
                return
            }
            let parts = raw.components(separatedBy: "\r\n\r\n")
            let headerLines = parts.first?.components(separatedBy: "\r\n") ?? []
            let reqLine = headerLines.first ?? ""
            let bodyStr = parts.count > 1 ? parts.dropFirst().joined(separator: "\r\n\r\n") : "{}"
            let json = (try? JSONSerialization.jsonObject(with: Data(bodyStr.utf8)) as? [String: Any]) ?? [:]

            var status = "200 OK"
            var respBody = "{\"ok\":true}"

            if reqLine.contains("POST /play") {
                if let wav = json["wav"] as? String {
                    let vol = Float((json["volume"] as? Double) ?? 0.65)
                    let ok = self.player.playBlocking(wavPath: wav, volume: vol)
                    if !ok {
                        status = "500 Internal Server Error"
                        respBody = "{\"ok\":false}"
                    }
                } else {
                    status = "400 Bad Request"
                    respBody = "{\"error\":\"missing wav\"}"
                }
            } else if reqLine.contains("POST /stop") {
                self.player.fadeOutAndStop()
            } else if reqLine.contains("GET /health") {
                respBody = "{\"status\":\"ok\",\"playing\":\(self.player.isPlaying ? "true" : "false")}"
            } else {
                status = "404 Not Found"
                respBody = "{\"error\":\"not found\"}"
            }

            let resp = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(respBody.utf8.count)\r\nConnection: close\r\n\r\n\(respBody)"
            conn.send(content: Data(resp.utf8), completion: .contentProcessed { _ in
                conn.cancel()
            })
        }
    }
}

// =============================================================================
// CoreAudio Device Discovery & System Guard Helpers
// =============================================================================

struct AudioOutDevice {
    let id: AudioDeviceID
    let uid: String
    let name: String
    let isBuiltIn: Bool
}

// =============================================================================
// Main Menu Bar Application Delegate
// =============================================================================

final class MultiplicityMenuBarApp: NSObject, NSApplicationDelegate, NSMenuDelegate, @unchecked Sendable {
    private let audioPlayer = NativeAudioPlayer()
    private var audioServer: LocalAudioServer!

    private var statusItem: NSStatusItem!
    private var statusHeaderItem: NSMenuItem!
    private var toggleSoundItem: NSMenuItem!
    private var volumeLabel: NSTextField!
    private var volumeSlider: NSSlider!
    private var cohesionLabel: NSTextField!
    private var cohesionSlider: NSSlider!

    private var modeItems: [String: NSMenuItem] = [:]
    private var poolItems: [String: NSMenuItem] = [:]
    private var singleVoiceItems: [String: NSMenuItem] = [:]
    private var autoMuteMicItem: NSMenuItem!
    private var unplugPauseItem: NSMenuItem!
    private var dndMuteItem: NSMenuItem!
    private var chimeItem: NSMenuItem!
    private var queueItem: NSMenuItem!
    private var pipelineItem: NSMenuItem!
    private var minDurItems: [Double: NSMenuItem] = [:]

    private var outputMenu: NSMenu!
    private var clustersMenu: NSMenu!
    private var recentMenu: NSMenu!
    private var badgeBannerItem: NSMenuItem!
    private var badgeUsefulItem: NSMenuItem!
    private var badgeNoisyItem: NSMenuItem!
    private var obsEnableItem: NSMenuItem!
    private var obsSpendItem: NSMenuItem!
    private var obsSessionsItem: NSMenuItem!
    private var obsScreenOCRItem: NSMenuItem!
    private var obsSpeakItem: NSMenuItem!
    private var obsBackendItems: [String: NSMenuItem] = [:]
    private var obsModelItems: [String: NSMenuItem] = [:]
    private var obsInsightsMenu: NSMenu!
    private var obsMemoryInfoItem: NSMenuItem!
    private var obsAskItem: NSMenuItem!
    private var obsWipeItem: NSMenuItem!
    private var hotKeyRefs: [EventHotKeyRef?] = []
    private var obsSpendToday: Double = 0.0
    private var obsDailyBudget: Double = 1.0

    private var daemonStatusItem: NSMenuItem!
    private var toggleDaemonItem: NSMenuItem!
    private var speakTextItem: NSMenuItem!
    private var speakClipboardItem: NSMenuItem!
    private var testItem: NSMenuItem!

    private var pollTimer: Timer?
    private var ocrTimer: Timer?
    private var animTimer: Timer?
    private var animPhase: CGFloat = 0.0
    private var cohesionDebounce: Timer?

    // Experimental Beta Ambient Observer state (100% OFF by default)
    private var obsEnabled = false
    private var obsWatchSessions = true
    private var obsWatchScreenOCR = false
    private var obsSpeakInterventions = true
    private var obsBackend = "local"
    private var obsEscalationModel = "claude-opus-5-5"
    private var obsMemoryEvents = 0
    private var obsUnreadBadge: [String: Any]? = nil
    private var obsInsights: [[String: Any]] = []
    private var lastOCRTokens: Set<String> = []
    private var ocrInFlight = false

    private var daemonUp = false
    private var daemonActivity = "idle"
    private var manifoldCount = 0
    private var micActive = false
    private var dndActive = false
    private var unpluggedPaused = false
    private var lastDefaultWasExternal = false
    private var synthesizingTest = false

    private var currentMode = "mosaic"
    private var currentVoicePool = "hybrid"
    private var currentPinnedVoice: String? = nil
    private var currentCohesion = 0.45
    private var currentCallsign = "Origin"
    private var currentTemp = 0.95
    private var currentMinP = 0.08
    private var instantChime = true
    private var queuePlayback = true
    private var pipelineSentences = true
    private var minTurnSeconds = 0.0
    private var activeCluster: String? = nil
    private var savedClusters: [String] = []
    private var recentEntries: [[String: Any]] = []
    private var selectedOutputUID: String? = nil

    private let baseURL = "http://127.0.0.1:7274"
    private let soundsDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".claude/sounds")
    private var muteFile: URL { soundsDir.appendingPathComponent(".muted") }
    private var autoMuteFile: URL { soundsDir.appendingPathComponent(".auto_muted") }
    private var volumeFile: URL { soundsDir.appendingPathComponent(".volume") }
    private var prefsFile: URL { soundsDir.appendingPathComponent(".menubar_prefs.json") }
    private var daemonPlist: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/LaunchAgents/com.claude.titan-os.plist")
    }
    private var ctlScript: String { soundsDir.appendingPathComponent("titan_ctl.sh").path }

    private var prefAutoMuteMic = true
    private var prefPauseOnUnplug = true
    private var prefAutoMuteDND = true

    private var isManuallyMuted: Bool { FileManager.default.fileExists(atPath: muteFile.path) }
    private var autoMuteReason: String? {
        if prefAutoMuteMic && micActive { return "Mic Active" }
        if prefPauseOnUnplug && unpluggedPaused { return "Headphones Unplugged" }
        if prefAutoMuteDND && dndActive { return "Focus / DND" }
        return nil
    }
    private var isEffectivelyMuted: Bool { isManuallyMuted || autoMuteReason != nil }
    private var isAnimated: Bool { !isEffectivelyMuted && (audioPlayer.isPlaying || daemonActivity != "idle" || synthesizingTest) }

    // MARK: - CoreAudio Queries

    private func listOutputDevices() -> [AudioOutDevice] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr, size > 0 else {
            return []
        }
        var devs = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &devs) == noErr else {
            return []
        }

        var out: [AudioOutDevice] = []
        for dev in devs {
            var outAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyStreamConfiguration,
                mScope: kAudioDevicePropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfgSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(dev, &outAddr, 0, nil, &cfgSize) == noErr, cfgSize > 0 else { continue }
            let buf = UnsafeMutableRawPointer.allocate(byteCount: Int(cfgSize), alignment: MemoryLayout<AudioBufferList>.alignment)
            defer { buf.deallocate() }
            guard AudioObjectGetPropertyData(dev, &outAddr, 0, nil, &cfgSize, buf) == noErr else { continue }
            let abl = UnsafeMutableAudioBufferListPointer(buf.assumingMemoryBound(to: AudioBufferList.self))
            if abl.reduce(0, { $0 + Int($1.mNumberChannels) }) == 0 { continue }

            var nameAddr = AudioObjectPropertyAddress(
                mSelector: kAudioObjectPropertyName,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfName: Unmanaged<CFString>?
            var nSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            var name = "Audio Device \(dev)"
            if AudioObjectGetPropertyData(dev, &nameAddr, 0, nil, &nSize, &cfName) == noErr, let un = cfName {
                name = un.takeRetainedValue() as String
            }

            var uidAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyDeviceUID,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfUID: Unmanaged<CFString>?
            var uSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            var uid = "\(dev)"
            if AudioObjectGetPropertyData(dev, &uidAddr, 0, nil, &uSize, &cfUID) == noErr, let un = cfUID {
                uid = un.takeRetainedValue() as String
            }

            var trAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyTransportType,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var tr: UInt32 = 0
            var trSize = UInt32(MemoryLayout<UInt32>.size)
            var builtIn = false
            if AudioObjectGetPropertyData(dev, &trAddr, 0, nil, &trSize, &tr) == noErr {
                builtIn = (tr == kAudioDeviceTransportTypeBuiltIn)
            }
            out.append(AudioOutDevice(id: dev, uid: uid, name: name, isBuiltIn: builtIn))
        }
        return out
    }

    private func defaultOutputIsExternal() -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dev: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &dev) == noErr else {
            return false
        }
        var trAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyTransportType,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var tr: UInt32 = 0
        var trSize = UInt32(MemoryLayout<UInt32>.size)
        if AudioObjectGetPropertyData(dev, &trAddr, 0, nil, &trSize, &tr) == noErr {
            return tr != kAudioDeviceTransportTypeBuiltIn
        }
        return false
    }

    private func detectActiveMicrophone() -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize) == noErr, dataSize > 0 else {
            return false
        }
        var devices = [AudioDeviceID](repeating: 0, count: Int(dataSize) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &dataSize, &devices) == noErr else {
            return false
        }
        for dev in devices {
            var inAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyStreamConfiguration,
                mScope: kAudioDevicePropertyScopeInput,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfgSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(dev, &inAddr, 0, nil, &cfgSize) == noErr, cfgSize > 0 else { continue }
            let buf = UnsafeMutableRawPointer.allocate(byteCount: Int(cfgSize), alignment: MemoryLayout<AudioBufferList>.alignment)
            defer { buf.deallocate() }
            guard AudioObjectGetPropertyData(dev, &inAddr, 0, nil, &cfgSize, buf) == noErr else { continue }
            let abl = UnsafeMutableAudioBufferListPointer(buf.assumingMemoryBound(to: AudioBufferList.self))
            if abl.reduce(0, { $0 + Int($1.mNumberChannels) }) == 0 { continue }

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

    private func detectFocusDND() -> Bool {
        let p = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/DoNotDisturb/DB/Assertions.json")
        guard let data = try? Data(contentsOf: p),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let arr = obj["data"] as? [[String: Any]] else {
            return false
        }
        for entry in arr {
            if let records = entry["storeAssertionRecords"] as? [[String: Any]], !records.isEmpty {
                return true
            }
        }
        return false
    }

    private func syncSafetyGuards() {
        let extNow = defaultOutputIsExternal()
        if prefPauseOnUnplug && lastDefaultWasExternal && !extNow {
            // Headphones/Bluetooth just unplugged -> safety pause immediately!
            unpluggedPaused = true
        } else if extNow {
            unpluggedPaused = false
        }
        lastDefaultWasExternal = extNow

        micActive = prefAutoMuteMic && detectActiveMicrophone()
        dndActive = prefAutoMuteDND && detectFocusDND()

        let shouldAutoMute = (autoMuteReason != nil)
        let hadAutoMute = FileManager.default.fileExists(atPath: autoMuteFile.path)
        if shouldAutoMute && !hadAutoMute {
            FileManager.default.createFile(atPath: autoMuteFile.path, contents: nil)
            stopAllAudio()
        } else if !shouldAutoMute && hadAutoMute {
            try? FileManager.default.removeItem(at: autoMuteFile)
        }
    }

    // MARK: - Prefs & HTTP

    private func loadPrefs() {
        guard let data = try? Data(contentsOf: prefsFile),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        if let v = obj["auto_mute_mic"] as? Bool { prefAutoMuteMic = v }
        if let v = obj["pause_on_unplug"] as? Bool { prefPauseOnUnplug = v }
        if let v = obj["auto_mute_dnd"] as? Bool { prefAutoMuteDND = v }
        if let u = obj["output_uid"] as? String, !u.isEmpty { selectedOutputUID = u }
    }

    private func savePrefs() {
        let obj: [String: Any] = [
            "auto_mute_mic": prefAutoMuteMic,
            "pause_on_unplug": prefPauseOnUnplug,
            "auto_mute_dnd": prefAutoMuteDND,
            "output_uid": selectedOutputUID ?? "",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted]) {
            try? data.write(to: prefsFile)
        }
    }

    private func applySavedOutputDevice() {
        guard let uid = selectedOutputUID else {
            audioPlayer.setOutputDevice(nil)
            return
        }
        if let dev = listOutputDevices().first(where: { $0.uid == uid }) {
            audioPlayer.setOutputDevice(dev.id)
        } else {
            audioPlayer.setOutputDevice(nil)
        }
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
        audioPlayer.setVolume(Float(clamped))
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
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.audioPlayer.fadeOutAndStop()
        }
        postJSON("/stop-audio", body: [:])
        runShell("/usr/bin/pkill -f 'afplay.*sounds' >/dev/null 2>&1 || true")
    }

    // MARK: - Menu Helpers

    private func makeSliderMenuItem(
        title: String, value: Double, minVal: Double, maxVal: Double, action: Selector
    ) -> (NSMenuItem, NSTextField, NSSlider) {
        let item = NSMenuItem()
        let container = NSView(frame: NSRect(x: 0, y: 0, width: 236, height: 44))
        let lbl = NSTextField(labelWithString: title)
        lbl.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        lbl.textColor = .secondaryLabelColor
        lbl.frame = NSRect(x: 16, y: 23, width: 204, height: 15)
        container.addSubview(lbl)

        let sld = NSSlider(value: value, minValue: minVal, maxValue: maxVal, target: self, action: action)
        sld.isContinuous = true
        sld.frame = NSRect(x: 16, y: 3, width: 204, height: 20)
        container.addSubview(sld)
        item.view = container
        return (item, lbl, sld)
    }

    /// Install a minimal Edit main menu so Cmd+V / Cmd+C / Cmd+A / Cmd+Z work inside NSAlert text boxes.
    private func installEditMenuShortcuts() {
        let mainMenu = NSMenu()
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)
        NSApp.mainMenu = mainMenu
    }

    /// Register global macOS hotkeys via Carbon (no Accessibility permission needed):
    ///   Ctrl+Opt+M -> Mute/Unmute, Ctrl+Opt+V -> Speak Clipboard, Ctrl+Opt+A -> Ask Rolling Memory
    private func registerGlobalHotKeys() {
        var eventType = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(
            GetApplicationEventTarget(),
            { (_ nextHandler, event, userData) -> OSStatus in
                guard let userData = userData, let event = event else { return noErr }
                var hkID = EventHotKeyID()
                GetEventParameter(
                    event,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &hkID
                )
                let app = Unmanaged<MultiplicityMenuBarApp>.fromOpaque(userData).takeUnretainedValue()
                DispatchQueue.main.async {
                    switch hkID.id {
                    case 1: app.toggleSound()
                    case 2: app.speakClipboard()
                    case 3: app.askRollingMemory()
                    default: break
                    }
                }
                return noErr
            },
            1,
            &eventType,
            selfPtr,
            nil
        )

        let mods = UInt32(controlKey | optionKey)
        let sig: OSType = 0x4D554C54 // 'MULT'
        let specs: [(UInt32, UInt32)] = [
            (1, UInt32(kVK_ANSI_M)), // Ctrl+Opt+M: Mute/Unmute
            (2, UInt32(kVK_ANSI_V)), // Ctrl+Opt+V: Speak Clipboard
            (3, UInt32(kVK_ANSI_A)), // Ctrl+Opt+A: Ask Rolling Memory
        ]
        for (id, vk) in specs {
            var ref: EventHotKeyRef?
            let hkID = EventHotKeyID(signature: sig, id: id)
            if RegisterEventHotKey(vk, mods, hkID, GetApplicationEventTarget(), 0, &ref) == noErr {
                hotKeyRefs.append(ref)
            }
        }
    }

    // MARK: - App Lifecycle

    func applicationDidFinishLaunching(_ notification: Notification) {
        installEditMenuShortcuts()
        registerGlobalHotKeys()
        loadPrefs()
        lastDefaultWasExternal = defaultOutputIsExternal()
        audioPlayer.setVolume(Float(readVolume()))
        applySavedOutputDevice()
        audioPlayer.onStateChange = { [weak self] _ in
            self?.updateAnimationTimer()
            self?.refreshIconAndLabels()
        }
        audioServer = LocalAudioServer(player: audioPlayer)
        audioServer.start(port: 7275)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu()
        menu.delegate = self

        statusHeaderItem = NSMenuItem(title: "Multiplicity", action: nil, keyEquivalent: "")
        statusHeaderItem.isEnabled = false
        menu.addItem(statusHeaderItem)

        badgeBannerItem = NSMenuItem(title: "", action: #selector(speakAndClearBadge), keyEquivalent: "")
        badgeBannerItem.target = self
        badgeBannerItem.isHidden = true
        menu.addItem(badgeBannerItem)

        badgeUsefulItem = NSMenuItem(title: "   ↳ Rate Insight: Useful", action: #selector(rateBadgeUseful), keyEquivalent: "")
        badgeUsefulItem.target = self
        badgeUsefulItem.isHidden = true
        menu.addItem(badgeUsefulItem)

        badgeNoisyItem = NSMenuItem(title: "   ↳ Rate Insight: Too Noisy", action: #selector(rateBadgeNoisy), keyEquivalent: "")
        badgeNoisyItem.target = self
        badgeNoisyItem.isHidden = true
        menu.addItem(badgeNoisyItem)

        toggleSoundItem = NSMenuItem(title: "Mute Sound (⌃⌥M)", action: #selector(toggleSound), keyEquivalent: "m")
        toggleSoundItem.target = self
        menu.addItem(toggleSoundItem)

        let (volItem, vLbl, vSld) = makeSliderMenuItem(
            title: "Volume: 65%", value: readVolume(), minVal: 0.05, maxVal: 1.0, action: #selector(volumeChanged(_:))
        )
        volumeLabel = vLbl; volumeSlider = vSld
        menu.addItem(volItem)

        let (cohItem, cLbl, cSld) = makeSliderMenuItem(
            title: "Voice Cohesion: 45%", value: currentCohesion, minVal: 0.0, maxVal: 0.85, action: #selector(cohesionChanged(_:))
        )
        cohesionLabel = cLbl; cohesionSlider = cSld
        menu.addItem(cohItem)

        menu.addItem(NSMenuItem.separator())

        // Mode submenu
        let modeParent = NSMenuItem(title: "Voice Mode", action: nil, keyEquivalent: "")
        let modeSub = NSMenu()
        for (key, label) in [("mosaic", "Liquid Mosaic"), ("choir", "Warm Choir"), ("solo", "Solo Voice")] {
            let mi = NSMenuItem(title: label, action: #selector(selectMode(_:)), keyEquivalent: "")
            mi.target = self; mi.representedObject = key
            modeSub.addItem(mi); modeItems[key] = mi
        }
        modeParent.submenu = modeSub
        menu.addItem(modeParent)

        // Voice Pool submenu (Hybrid: Titans + Global | All 8 Titans Only | Global 64 Only)
        let poolParent = NSMenuItem(title: "Voice Pool", action: nil, keyEquivalent: "")
        let poolSub = NSMenu()
        for (key, label) in [
            ("hybrid", "Hybrid (All 14 Titans + 64 Global)"),
            ("local", "All 14 Titans Only (Standard + Prime)"),
            ("global", "Global Manifold Only (64)"),
        ] {
            let pi = NSMenuItem(title: label, action: #selector(selectVoicePool(_:)), keyEquivalent: "")
            pi.target = self; pi.representedObject = key
            poolSub.addItem(pi); poolItems[key] = pi
        }
        poolParent.submenu = poolSub
        menu.addItem(poolParent)

        // Single Voice submenu (BT-7274, all 7 Standard Titans, all 6 Prime Titans, + Featured Global Voices)
        let svParent = NSMenuItem(title: "Single Voice", action: nil, keyEquivalent: "")
        let svSub = NSMenu()
        let offItem = NSMenuItem(title: "Off (Use Multiplicity Pool)", action: #selector(selectSingleVoice(_:)), keyEquivalent: "")
        offItem.target = self; offItem.representedObject = ""
        svSub.addItem(offItem); singleVoiceItems[""] = offItem
        svSub.addItem(NSMenuItem.separator())

        let addSV: (NSMenu, String, String) -> Void = { targetMenu, key, title in
            let item = NSMenuItem(title: title, action: #selector(self.selectSingleVoice(_:)), keyEquivalent: "")
            item.target = self; item.representedObject = key
            targetMenu.addItem(item); self.singleVoiceItems[key] = item
        }
        addSV(svSub, "bt", "BT-7274")
        svSub.addItem(NSMenuItem.separator())

        let stdParent = NSMenuItem(title: "Standard Titans", action: nil, keyEquivalent: "")
        let stdSub = NSMenu()
        for (k, t) in [
            ("ronin", "Ronin"), ("scorch", "Scorch"), ("legion", "Legion"),
            ("monarch", "Monarch"), ("northstar", "Northstar"), ("ion", "Ion"), ("tone", "Tone"),
        ] { addSV(stdSub, k, t) }
        stdParent.submenu = stdSub; svSub.addItem(stdParent)

        let prmParent = NSMenuItem(title: "Prime Titans", action: nil, keyEquivalent: "")
        let prmSub = NSMenu()
        for (k, t) in [
            ("ronin_prime", "Ronin Prime"), ("scorch_prime", "Scorch Prime"), ("legion_prime", "Legion Prime"),
            ("northstar_prime", "Northstar Prime"), ("ion_prime", "Ion Prime"), ("tone_prime", "Tone Prime"),
        ] { addSV(prmSub, k, t) }
        prmParent.submenu = prmSub; svSub.addItem(prmParent)

        let globParent = NSMenuItem(title: "Featured Global Voices", action: nil, keyEquivalent: "")
        let globSub = NSMenu()
        for (k, t) in [
            ("kyoto_alto", "Kyoto Alto"), ("reykjavik_alto", "Reykjavik Alto"),
            ("lagos_baritone", "Lagos Baritone"), ("edinburgh_tenor", "Edinburgh Tenor"),
            ("boston_bass", "Boston Bass"), ("cairo_baritone", "Cairo Baritone"),
            ("paris_alto", "Paris Alto"), ("seoul_mezzo", "Seoul Mezzo"),
            ("helsinki_bass", "Helsinki Bass"), ("mumbai_contralto", "Mumbai Contralto"),
            ("dublin_alto", "Dublin Alto"), ("tokyo_baritone", "Tokyo Baritone"),
        ] { addSV(globSub, k, t) }
        globParent.submenu = globSub; svSub.addItem(globParent)

        svParent.submenu = svSub
        menu.addItem(svParent)

        // Saved Voice Clusters submenu
        let clustParent = NSMenuItem(title: "Voice Clusters", action: nil, keyEquivalent: "")
        clustersMenu = NSMenu()
        clustParent.submenu = clustersMenu
        menu.addItem(clustParent)

        // Audio Output Device submenu
        let outParent = NSMenuItem(title: "Audio Output", action: nil, keyEquivalent: "")
        outputMenu = NSMenu()
        outParent.submenu = outputMenu
        menu.addItem(outParent)

        // Options submenu
        let optParent = NSMenuItem(title: "Options", action: nil, keyEquivalent: "")
        let optSub = NSMenu()

        autoMuteMicItem = NSMenuItem(title: "Auto-Mute on Active Mic", action: #selector(toggleAutoMuteMic), keyEquivalent: "")
        autoMuteMicItem.target = self; optSub.addItem(autoMuteMicItem)

        unplugPauseItem = NSMenuItem(title: "Pause if Headphones Unplug", action: #selector(toggleUnplugPause), keyEquivalent: "")
        unplugPauseItem.target = self; optSub.addItem(unplugPauseItem)

        dndMuteItem = NSMenuItem(title: "Auto-Mute in Focus / DND", action: #selector(toggleDNDMute), keyEquivalent: "")
        dndMuteItem.target = self; optSub.addItem(dndMuteItem)

        optSub.addItem(NSMenuItem.separator())

        chimeItem = NSMenuItem(title: "Instant Onset Chime", action: #selector(toggleInstantChime), keyEquivalent: "")
        chimeItem.target = self; optSub.addItem(chimeItem)

        queueItem = NSMenuItem(title: "Queue Overlapping Turns", action: #selector(toggleQueuePlayback), keyEquivalent: "")
        queueItem.target = self; optSub.addItem(queueItem)

        pipelineItem = NSMenuItem(title: "Pipeline Sentences (Faster Start)", action: #selector(togglePipeline), keyEquivalent: "")
        pipelineItem.target = self; optSub.addItem(pipelineItem)

        let minDurParent = NSMenuItem(title: "Speak on Turns ≥", action: nil, keyEquivalent: "")
        let minDurSub = NSMenu()
        for (sec, lbl) in [(0.0, "All turns"), (8.0, "8 seconds"), (20.0, "20 seconds")] {
            let di = NSMenuItem(title: lbl, action: #selector(selectMinTurn(_:)), keyEquivalent: "")
            di.target = self; di.representedObject = sec
            minDurSub.addItem(di); minDurItems[sec] = di
        }
        minDurParent.submenu = minDurSub
        optSub.addItem(minDurParent)

        optSub.addItem(NSMenuItem.separator())
        let editCall = NSMenuItem(title: "Edit Callsign…", action: #selector(editCallsign), keyEquivalent: "")
        editCall.target = self; optSub.addItem(editCall)

        let editSamp = NSMenuItem(title: "Edit Sampling (min_p / temp)…", action: #selector(editSampling), keyEquivalent: "")
        editSamp.target = self; optSub.addItem(editSamp)

        optParent.submenu = optSub
        menu.addItem(optParent)

        // Recent Lines submenu
        let recentParent = NSMenuItem(title: "Recent Lines", action: nil, keyEquivalent: "")
        recentMenu = NSMenu()
        recentParent.submenu = recentMenu
        menu.addItem(recentParent)

        // Experimental (Beta): Ambient Observer, Local-First / Frontier Escalation & Rolling Memory
        let betaParent = NSMenuItem(title: "Experimental (Beta)", action: nil, keyEquivalent: "")
        let betaSub = NSMenu()

        obsEnableItem = NSMenuItem(title: "Enable Ambient Observer (Beta)", action: #selector(toggleObsEnabled), keyEquivalent: "")
        obsEnableItem.target = self; betaSub.addItem(obsEnableItem)

        obsMemoryInfoItem = NSMenuItem(title: "Status: Off (0 background activity)", action: nil, keyEquivalent: "")
        obsMemoryInfoItem.isEnabled = false; betaSub.addItem(obsMemoryInfoItem)

        obsSpendItem = NSMenuItem(title: "Frontier spend today: $0.00 / $1.00", action: nil, keyEquivalent: "")
        obsSpendItem.isEnabled = false; betaSub.addItem(obsSpendItem)

        betaSub.addItem(NSMenuItem.separator())

        obsSessionsItem = NSMenuItem(title: "Watch Claude Sessions & Git", action: #selector(toggleObsSessions), keyEquivalent: "")
        obsSessionsItem.target = self; betaSub.addItem(obsSessionsItem)

        obsScreenOCRItem = NSMenuItem(title: "Watch Screen via ANE OCR", action: #selector(toggleObsScreenOCR), keyEquivalent: "")
        obsScreenOCRItem.target = self; betaSub.addItem(obsScreenOCRItem)

        obsSpeakItem = NSMenuItem(title: "Spoken Interventions", action: #selector(toggleObsSpeak), keyEquivalent: "")
        obsSpeakItem.target = self; betaSub.addItem(obsSpeakItem)

        betaSub.addItem(NSMenuItem.separator())

        let backendParent = NSMenuItem(title: "Reasoning Backend", action: nil, keyEquivalent: "")
        let backendSub = NSMenu()
        for (key, label) in [
            ("local", "Local Only (Qwen3.5-4B · $0)"),
            ("local-escalate", "Local Gate → Frontier Escalation"),
            ("frontier", "Frontier Direct"),
        ] {
            let bi = NSMenuItem(title: label, action: #selector(selectObsBackend(_:)), keyEquivalent: "")
            bi.target = self; bi.representedObject = key
            backendSub.addItem(bi); obsBackendItems[key] = bi
        }
        backendParent.submenu = backendSub
        betaSub.addItem(backendParent)

        let modelParent = NSMenuItem(title: "Frontier Model", action: nil, keyEquivalent: "")
        let modelSub = NSMenu()
        for (key, label) in [
            ("claude-haiku-5-5", "Claude Haiku 5.5 (Cheap · $0.10/M)"),
            ("claude-sonnet-5-5", "Claude Sonnet 5.5 (Balanced · $2/M)"),
            ("claude-opus-5-5", "Claude Opus 5.5 (Default Frontier · $4/M)"),
            ("claude-fable-5-2", "Claude Fable 5.2 (Maximum · $8/M)"),
        ] {
            let mi = NSMenuItem(title: label, action: #selector(selectObsModel(_:)), keyEquivalent: "")
            mi.target = self; mi.representedObject = key
            modelSub.addItem(mi); obsModelItems[key] = mi
        }
        modelParent.submenu = modelSub
        betaSub.addItem(modelParent)

        betaSub.addItem(NSMenuItem.separator())

        obsAskItem = NSMenuItem(title: "Ask 24h Rolling Memory…", action: #selector(askRollingMemory), keyEquivalent: "")
        obsAskItem.target = self; betaSub.addItem(obsAskItem)

        let insightsParent = NSMenuItem(title: "Recent Insights", action: nil, keyEquivalent: "")
        obsInsightsMenu = NSMenu()
        insightsParent.submenu = obsInsightsMenu
        betaSub.addItem(insightsParent)

        obsWipeItem = NSMenuItem(title: "Wipe 24h Memory", action: #selector(wipeRollingMemory), keyEquivalent: "")
        obsWipeItem.target = self; betaSub.addItem(obsWipeItem)

        betaParent.submenu = betaSub
        menu.addItem(betaParent)

        menu.addItem(NSMenuItem.separator())

        daemonStatusItem = NSMenuItem(title: "Daemon: Checking…", action: nil, keyEquivalent: "")
        daemonStatusItem.isEnabled = false
        menu.addItem(daemonStatusItem)

        toggleDaemonItem = NSMenuItem(title: "Stop Daemon", action: #selector(toggleDaemon), keyEquivalent: "")
        toggleDaemonItem.target = self
        menu.addItem(toggleDaemonItem)

        menu.addItem(NSMenuItem.separator())

        speakTextItem = NSMenuItem(title: "Speak Custom Text…", action: #selector(speakCustomText), keyEquivalent: "s")
        speakTextItem.target = self
        menu.addItem(speakTextItem)

        speakClipboardItem = NSMenuItem(title: "Speak Clipboard (⌃⌥V)", action: #selector(speakClipboard), keyEquivalent: "v")
        speakClipboardItem.target = self
        menu.addItem(speakClipboardItem)

        testItem = NSMenuItem(title: "Test Voice", action: #selector(testVoice), keyEquivalent: "t")
        testItem.target = self
        menu.addItem(testItem)

        let dashItem = NSMenuItem(title: "Open Control Room…", action: #selector(openControlRoom), keyEquivalent: "d")
        dashItem.target = self
        menu.addItem(dashItem)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "Quit Menu Bar App", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
        syncSafetyGuards()
        refreshIconAndLabels()
        pollDaemonHealth()
        pollHistory()

        pollTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] _ in
            self?.syncSafetyGuards()
            self?.pollDaemonHealth()
            self?.refreshIconAndLabels()
        }
    }

    func menuWillOpen(_ menu: NSMenu) {
        syncSafetyGuards()
        rebuildOutputMenu()
        rebuildClustersMenu()
        rebuildInsightsMenu()
        refreshIconAndLabels()
        pollDaemonHealth()
        pollHistory()
        pollObserverInsights()
    }

    // MARK: - Animated Bespoke Multiplicity Rosette

    private func updateAnimationTimer() {
        if isAnimated {
            if animTimer == nil {
                animTimer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
                    guard let self = self else { return }
                    self.animPhase += 0.14
                    if let btn = self.statusItem.button {
                        btn.image = self.makeMenuBarIcon(muted: self.isEffectivelyMuted, phase: self.animPhase)
                    }
                }
            }
        } else if let t = animTimer {
            t.invalidate()
            animTimer = nil
            animPhase = 0.0
            if let btn = statusItem.button {
                btn.image = makeMenuBarIcon(muted: isEffectivelyMuted, phase: 0.0)
            }
        }
    }

    private func makeMenuBarIcon(muted: Bool, phase: CGFloat = 0.0) -> NSImage {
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

            let rotOffset = muted ? 0.0 : Double(phase) * 18.0
            let pulse: CGFloat = muted ? 1.0 : (1.0 + 0.12 * sin(phase * 1.4))
            let rx: CGFloat = 7.3
            let ry: CGFloat = 2.85
            for deg in [0.0, 60.0, 120.0] {
                ctx.saveGState()
                ctx.translateBy(x: cx, y: cy)
                ctx.rotate(by: CGFloat((deg + rotOffset) * .pi / 180.0))
                let orbit = CGRect(x: -rx, y: -ry, width: rx * 2, height: ry * 2)
                ctx.setLineWidth(muted ? 1.05 : 1.25)
                ctx.strokeEllipse(in: orbit)
                ctx.restoreGState()
            }

            let coreR: CGFloat = 2.2 * pulse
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

            // Subtle corner indicator dot when Beta Screen OCR is armed OR an unread insight badge is waiting
            if (self.obsEnabled && self.obsWatchScreenOCR) || self.obsUnreadBadge != nil {
                NSColor.black.setFill()
                ctx.fillEllipse(in: CGRect(x: 13.6, y: 13.6, width: 3.4, height: 3.4))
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
        updateAnimationTimer()

        if let button = statusItem.button, animTimer == nil {
            button.image = makeMenuBarIcon(muted: effective, phase: 0.0)
            button.title = ""
        }
        if let button = statusItem.button {
            if manual {
                button.toolTip = "Multiplicity: Muted"
            } else if let reason = autoMuteReason {
                button.toolTip = "Multiplicity: Auto-Muted (\(reason))"
            } else {
                button.toolTip = "Multiplicity: Active (\(currentCallsign))"
            }
        }

        if manual {
            statusHeaderItem.title = "Multiplicity: Muted"
        } else if let reason = autoMuteReason {
            statusHeaderItem.title = "Multiplicity: Paused (\(reason))"
        } else if audioPlayer.isPlaying || daemonActivity == "speaking" {
            statusHeaderItem.title = "Multiplicity: Speaking…"
        } else if daemonActivity == "synthesizing" {
            statusHeaderItem.title = "Multiplicity: Synthesizing…"
        } else {
            statusHeaderItem.title = "Multiplicity: Active (\(currentCallsign))"
        }

        if unpluggedPaused && !manual {
            toggleSoundItem.title = "Resume on Speakers"
        } else {
            toggleSoundItem.title = manual ? "Turn Sound On" : "Mute Sound"
        }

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
        for (k, item) in poolItems {
            item.state = (k == currentVoicePool && currentPinnedVoice == nil) ? .on : .off
            item.isEnabled = daemonUp
        }
        let activeKey = currentPinnedVoice ?? ""
        for (k, item) in singleVoiceItems {
            item.state = (k == activeKey) ? .on : .off
            item.isEnabled = daemonUp
        }

        autoMuteMicItem.state = prefAutoMuteMic ? .on : .off
        unplugPauseItem.state = prefPauseOnUnplug ? .on : .off
        dndMuteItem.state = prefAutoMuteDND ? .on : .off
        chimeItem.state = instantChime ? .on : .off
        chimeItem.isEnabled = daemonUp
        queueItem.state = queuePlayback ? .on : .off
        queueItem.isEnabled = daemonUp
        pipelineItem.state = pipelineSentences ? .on : .off
        pipelineItem.isEnabled = daemonUp

        for (sec, item) in minDurItems {
            item.state = (abs(sec - minTurnSeconds) < 0.5) ? .on : .off
            item.isEnabled = daemonUp
        }

        speakTextItem.isEnabled = !effective && daemonUp && !synthesizingTest
        speakClipboardItem.isEnabled = !effective && daemonUp && !synthesizingTest
        testItem.title = synthesizingTest ? "Synthesizing…" : "Test Voice"
        testItem.isEnabled = !effective && daemonUp && !synthesizingTest

        // Experimental (Beta) Observer menu sync
        obsEnableItem.state = obsEnabled ? .on : .off
        obsEnableItem.isEnabled = daemonUp
        obsSessionsItem.state = obsWatchSessions ? .on : .off
        obsSessionsItem.isEnabled = daemonUp && obsEnabled
        obsScreenOCRItem.state = obsWatchScreenOCR ? .on : .off
        obsScreenOCRItem.isEnabled = daemonUp && obsEnabled
        obsSpeakItem.state = obsSpeakInterventions ? .on : .off
        obsSpeakItem.isEnabled = daemonUp && obsEnabled
        for (k, item) in obsBackendItems {
            item.state = (k == obsBackend) ? .on : .off
            item.isEnabled = daemonUp && obsEnabled
        }
        for (k, item) in obsModelItems {
            item.state = (k == obsEscalationModel) ? .on : .off
            item.isEnabled = daemonUp && obsEnabled
        }
        obsAskItem.isEnabled = daemonUp && obsEnabled
        obsWipeItem.isEnabled = daemonUp
        obsMemoryInfoItem.title = obsEnabled
            ? "Status: Active (\(obsMemoryEvents) events · \(obsBackend))"
            : "Status: Off (0 background activity)"
        obsSpendItem.title = String(format: "Frontier spend today: $%.4f / $%.2f", obsSpendToday, obsDailyBudget)

        if let b = obsUnreadBadge, let msg = b["message"] as? String, !msg.isEmpty {
            let shortM = msg.count > 42 ? String(msg.prefix(41)) + "…" : msg
            badgeBannerItem.title = "★ Insight: \(shortM)"
            badgeBannerItem.isHidden = false
            badgeUsefulItem.isHidden = false
            badgeNoisyItem.isHidden = false
        } else {
            badgeBannerItem.isHidden = true
            badgeUsefulItem.isHidden = true
            badgeNoisyItem.isHidden = true
        }
        updateOCRTimer()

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

    private func rebuildOutputMenu() {
        outputMenu.removeAllItems()
        let defItem = NSMenuItem(title: "System Default", action: #selector(selectOutputDevice(_:)), keyEquivalent: "")
        defItem.target = self
        defItem.representedObject = ""
        defItem.state = (selectedOutputUID == nil) ? .on : .off
        outputMenu.addItem(defItem)
        outputMenu.addItem(NSMenuItem.separator())

        for dev in listOutputDevices() {
            let item = NSMenuItem(title: dev.name, action: #selector(selectOutputDevice(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = dev.uid
            item.state = (selectedOutputUID == dev.uid) ? .on : .off
            outputMenu.addItem(item)
        }
    }

    private func rebuildClustersMenu() {
        clustersMenu.removeAllItems()
        let freeItem = NSMenuItem(title: "Free Manifold (All \(manifoldCount > 0 ? manifoldCount : 72))", action: #selector(selectCluster(_:)), keyEquivalent: "")
        freeItem.target = self
        freeItem.representedObject = ""
        freeItem.state = (activeCluster == nil) ? .on : .off
        freeItem.isEnabled = daemonUp
        clustersMenu.addItem(freeItem)

        if !savedClusters.isEmpty {
            clustersMenu.addItem(NSMenuItem.separator())
            for name in savedClusters {
                let ci = NSMenuItem(title: name, action: #selector(selectCluster(_:)), keyEquivalent: "")
                ci.target = self
                ci.representedObject = name
                ci.state = (activeCluster == name) ? .on : .off
                ci.isEnabled = daemonUp
                clustersMenu.addItem(ci)
            }
        }

        clustersMenu.addItem(NSMenuItem.separator())
        let saveItem = NSMenuItem(title: "Save Current Voice Cluster…", action: #selector(saveCurrentCluster), keyEquivalent: "")
        saveItem.target = self
        saveItem.isEnabled = daemonUp
        clustersMenu.addItem(saveItem)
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
            item.target = self; item.representedObject = wav
            item.isEnabled = !wav.isEmpty && daemonUp
            recentMenu.addItem(item)
        }
        recentMenu.addItem(NSMenuItem.separator())
        let pinLast = NSMenuItem(title: "Pin Most Recent Line to Custom", action: #selector(pinLastLine), keyEquivalent: "")
        pinLast.target = self; pinLast.isEnabled = daemonUp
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
            var act = "idle"
            var cfg: [String: Any]?
            var obs: [String: Any]?
            var clusters: [String] = []
            if let http = resp as? HTTPURLResponse, http.statusCode == 200, let data = data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                ok = true
                count = (obj["manifold_voices"] as? Int) ?? 0
                act = (obj["activity"] as? String) ?? "idle"
                cfg = obj["config"] as? [String: Any]
                obs = obj["observer"] as? [String: Any]
                clusters = (obj["clusters"] as? [String]) ?? []
            }
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.daemonUp = ok
                self.manifoldCount = count
                self.daemonActivity = act
                self.savedClusters = clusters
                if let cfg = cfg {
                    if let m = cfg["mode"] as? String { self.currentMode = m }
                    if let vp = cfg["voice_pool"] as? String { self.currentVoicePool = vp }
                    self.currentPinnedVoice = cfg["pinned_voice"] as? String
                    if let c = cfg["cohesion"] as? Double { self.currentCohesion = c }
                    if let cs = cfg["callsign"] as? String { self.currentCallsign = cs }
                    if let t = cfg["temp"] as? Double { self.currentTemp = t }
                    if let mp = cfg["min_p"] as? Double { self.currentMinP = mp }
                    if let ch = cfg["instant_chime"] as? Bool { self.instantChime = ch }
                    if let q = cfg["queue_playback"] as? Bool { self.queuePlayback = q }
                    if let ps = cfg["pipeline_sentences"] as? Bool { self.pipelineSentences = ps }
                    if let md = cfg["min_turn_seconds"] as? Double { self.minTurnSeconds = md }
                    self.activeCluster = cfg["active_cluster"] as? String
                }
                if let obs = obs {
                    self.obsMemoryEvents = (obs["memory_events"] as? Int) ?? 0
                    self.obsUnreadBadge = obs["unread_badge"] as? [String: Any]
                    self.obsSpendToday = (obs["spend_today_usd"] as? Double) ?? 0.0
                    self.obsDailyBudget = (obs["daily_budget_usd"] as? Double) ?? 1.0
                    if let ocfg = obs["config"] as? [String: Any] {
                        if let v = ocfg["enabled"] as? Bool { self.obsEnabled = v }
                        if let v = ocfg["watch_sessions"] as? Bool { self.obsWatchSessions = v }
                        if let v = ocfg["watch_screen_ocr"] as? Bool { self.obsWatchScreenOCR = v }
                        if let v = ocfg["speak_interventions"] as? Bool { self.obsSpeakInterventions = v }
                        if let v = ocfg["backend"] as? String { self.obsBackend = v }
                        if let v = ocfg["escalation_model"] as? String { self.obsEscalationModel = v }
                    }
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
        currentMode = key; refreshIconAndLabels()
        postJSON("/config", body: ["mode": key])
    }

    @objc private func selectVoicePool(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        currentVoicePool = key
        currentPinnedVoice = nil
        refreshIconAndLabels()
        postJSON("/config", body: ["voice_pool": key, "pinned_voice": NSNull()])
    }

    @objc private func selectSingleVoice(_ sender: NSMenuItem) {
        let key = (sender.representedObject as? String) ?? ""
        currentPinnedVoice = key.isEmpty ? nil : key
        refreshIconAndLabels()
        postJSON("/config", body: ["pinned_voice": key.isEmpty ? NSNull() : key])
    }

    @objc private func selectOutputDevice(_ sender: NSMenuItem) {
        let uid = (sender.representedObject as? String) ?? ""
        selectedOutputUID = uid.isEmpty ? nil : uid
        savePrefs()
        applySavedOutputDevice()
        rebuildOutputMenu()
    }

    @objc private func selectCluster(_ sender: NSMenuItem) {
        let name = (sender.representedObject as? String) ?? ""
        activeCluster = name.isEmpty ? nil : name
        postJSON("/config", body: ["active_cluster": name.isEmpty ? NSNull() : name])
        rebuildClustersMenu()
    }

    @objc private func saveCurrentCluster() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Save Current Voice Cluster"
        alert.informativeText = "Name this voice manifold neighborhood to reuse it later:"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 240, height: 24))
        field.placeholderString = "e.g. Warm Evening Alto"
        alert.accessoryView = field
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn {
            let name = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            postJSON("/save-cluster", body: ["name": name]) { [weak self] _ in
                self?.pollDaemonHealth()
            }
        }
    }

    @objc private func editCallsign() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Edit Partner Callsign"
        alert.informativeText = "Name used by Multiplicity when handing control back:"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 220, height: 24))
        field.stringValue = currentCallsign
        alert.accessoryView = field
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn {
            let cs = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cs.isEmpty {
                currentCallsign = cs
                postJSON("/config", body: ["callsign": cs])
                refreshIconAndLabels()
            }
        }
    }

    @objc private func editSampling() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "LLM Sampling Parameters"
        alert.informativeText = "Pure min-p sampling (top_p = 1.0, no repetition penalty):"
        let box = NSView(frame: NSRect(x: 0, y: 0, width: 240, height: 58))
        let l1 = NSTextField(labelWithString: "min_p:")
        l1.frame = NSRect(x: 0, y: 34, width: 65, height: 20); box.addSubview(l1)
        let f1 = NSTextField(frame: NSRect(x: 70, y: 32, width: 160, height: 22))
        f1.stringValue = String(format: "%.2f", currentMinP); box.addSubview(f1)

        let l2 = NSTextField(labelWithString: "temp:")
        l2.frame = NSRect(x: 0, y: 6, width: 65, height: 20); box.addSubview(l2)
        let f2 = NSTextField(frame: NSRect(x: 70, y: 4, width: 160, height: 22))
        f2.stringValue = String(format: "%.2f", currentTemp); box.addSubview(f2)

        alert.accessoryView = box
        alert.addButton(withTitle: "Apply")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn {
            var patch: [String: Any] = [:]
            if let mp = Double(f1.stringValue) { currentMinP = mp; patch["min_p"] = mp }
            if let tp = Double(f2.stringValue) { currentTemp = tp; patch["temp"] = tp }
            if !patch.isEmpty { postJSON("/config", body: patch) }
        }
    }

    @objc private func toggleAutoMuteMic() { prefAutoMuteMic.toggle(); savePrefs(); syncSafetyGuards(); refreshIconAndLabels() }
    @objc private func toggleUnplugPause() { prefPauseOnUnplug.toggle(); if !prefPauseOnUnplug { unpluggedPaused = false }; savePrefs(); syncSafetyGuards(); refreshIconAndLabels() }
    @objc private func toggleDNDMute() { prefAutoMuteDND.toggle(); savePrefs(); syncSafetyGuards(); refreshIconAndLabels() }

    @objc private func toggleInstantChime() { instantChime.toggle(); refreshIconAndLabels(); postJSON("/config", body: ["instant_chime": instantChime]) }
    @objc private func toggleQueuePlayback() { queuePlayback.toggle(); refreshIconAndLabels(); postJSON("/config", body: ["queue_playback": queuePlayback]) }
    @objc private func togglePipeline() { pipelineSentences.toggle(); refreshIconAndLabels(); postJSON("/config", body: ["pipeline_sentences": pipelineSentences]) }

    @objc private func selectMinTurn(_ sender: NSMenuItem) {
        guard let sec = sender.representedObject as? Double else { return }
        minTurnSeconds = sec; refreshIconAndLabels()
        postJSON("/config", body: ["min_turn_seconds": sec])
    }

    @objc private func replayLine(_ sender: NSMenuItem) {
        guard let wav = sender.representedObject as? String, !wav.isEmpty else { return }
        postJSON("/replay", body: ["wav": wav, "volume": String(format: "%.2f", readVolume())])
    }

    @objc private func pinLastLine() { postJSON("/pin", body: [:]) }

    @objc private func toggleSound() {
        if unpluggedPaused && !isManuallyMuted {
            unpluggedPaused = false
            syncSafetyGuards()
            refreshIconAndLabels()
            return
        }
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
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in self?.pollDaemonHealth() }
    }

    private func speakArbitraryText(_ rawText: String, modeOverride: String? = nil, saveName: String? = nil) {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, daemonUp, !isEffectivelyMuted else { return }
        // Cap length so an accidental giant clipboard dump won't stall TTS
        let text = trimmed.count > 600 ? String(trimmed.prefix(600)) : trimmed
        synthesizingTest = true
        refreshIconAndLabels()

        var body: [String: Any] = [
            "text": text,
            "telemetry": ["turn_type": "substantial", "needs_decision": false, "outcome": "success"],
            "volume": String(format: "%.2f", readVolume()),
            "play": true,
        ]
        if let m = modeOverride, !m.isEmpty { body["mode"] = m }
        if let sn = saveName, !sn.isEmpty { body["save_name"] = sn }

        postJSON("/say", body: body) { [weak self] _ in
            self?.synthesizingTest = false
            self?.refreshIconAndLabels()
            self?.pollHistory()
        }
    }

    @objc private func speakCustomText() {
        guard daemonUp && !isEffectivelyMuted else { return }
        NSApp.activate(ignoringOtherApps: true)

        let alert = NSAlert()
        alert.messageText = "Speak with Multiplicity"
        alert.informativeText = "Type or paste any text (⌘V) for Multiplicity to synthesize:"

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 380, height: 158))

        // Scrollable multi-line text view
        let scroll = NSScrollView(frame: NSRect(x: 0, y: 42, width: 380, height: 112))
        scroll.hasVerticalScroller = true
        scroll.borderType = .bezelBorder
        let tv = NSTextView(frame: NSRect(x: 0, y: 0, width: 364, height: 112))
        tv.font = NSFont.systemFont(ofSize: 13)
        tv.isRichText = false
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.allowsUndo = true
        scroll.documentView = tv
        container.addSubview(scroll)

        // Mode picker + optional Save to Custom checkbox
        let modeLbl = NSTextField(labelWithString: "Mode:")
        modeLbl.frame = NSRect(x: 0, y: 10, width: 44, height: 20)
        container.addSubview(modeLbl)

        let modePop = NSPopUpButton(frame: NSRect(x: 46, y: 6, width: 150, height: 26), pullsDown: false)
        modePop.addItems(withTitles: ["Current (\(currentMode))", "Liquid Mosaic", "Warm Choir", "Solo Voice"])
        container.addSubview(modePop)

        let saveCheck = NSButton(checkboxWithTitle: "Save to Custom", target: nil, action: nil)
        saveCheck.frame = NSRect(x: 215, y: 10, width: 155, height: 20)
        container.addSubview(saveCheck)

        alert.accessoryView = container
        alert.addButton(withTitle: "Speak")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = tv

        if alert.runModal() == .alertFirstButtonReturn {
            let text = tv.string
            let modeMap = [0: "", 1: "mosaic", 2: "choir", 3: "solo"]
            let modeSel = modeMap[modePop.indexOfSelectedItem] ?? ""
            let saveName: String? = (saveCheck.state == .on) ? "custom_\(Int(Date().timeIntervalSince1970))" : nil
            speakArbitraryText(text, modeOverride: modeSel.isEmpty ? nil : modeSel, saveName: saveName)
        }
    }

    @objc private func speakClipboard() {
        guard daemonUp && !isEffectivelyMuted else { return }
        guard let clip = NSPasteboard.general.string(forType: .string)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !clip.isEmpty else {
            NSSound.beep()
            return
        }
        speakArbitraryText(clip)
    }

    @objc private func testVoice() {
        speakArbitraryText("Audio channel active. Control returns to \(currentCallsign).")
    }

    // MARK: - Experimental (Beta) Ambient Observer, Privacy-Safe ANE OCR & Rolling Memory

    private let ocrDeniedTerms: [String] = [
        "1password", "keychain", "passwords", "bitwarden", "keepass", "lastpass",
        "signal", "messages", "whatsapp", "telegram", "zoom", "facetime",
        "system settings", "system preferences",
        "incognito", "inprivate", "private browsing", "banking", "chase", "schwab", "fidelity", "venmo",
    ]

    private func updateOCRTimer() {
        let shouldRun = daemonUp && obsEnabled && obsWatchScreenOCR && !isEffectivelyMuted
        if shouldRun {
            if ocrTimer == nil {
                ocrTimer = Timer.scheduledTimer(withTimeInterval: 10.0, repeats: true) { [weak self] _ in
                    self?.captureAndOCRScreenIfSafe()
                }
            }
        } else if let t = ocrTimer {
            t.invalidate()
            ocrTimer = nil
        }
    }

    private func captureAndOCRScreenIfSafe() {
        guard daemonUp && obsEnabled && obsWatchScreenOCR && !isEffectivelyMuted && !ocrInFlight else { return }
        guard let frontApp = NSWorkspace.shared.frontmostApplication else { return }
        let appName = frontApp.localizedName ?? ""
        let lowerApp = appName.lowercased()
        let bundle = (frontApp.bundleIdentifier ?? "").lowercased()
        let frontPID = frontApp.processIdentifier
        for denied in ocrDeniedTerms {
            if lowerApp.contains(denied) || bundle.contains(denied) { return }
        }

        ocrInFlight = true
        // Native in-memory ScreenCaptureKit capture + window-title privacy denylist (zero disk writes!)
        Task { [weak self] in
            defer { DispatchQueue.main.async { self?.ocrInFlight = false } }
            guard let self = self else { return }
            guard let content = try? await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true) else {
                return
            }

            // Inspect active frontmost window title for private/incognito/banking tabs before touching pixels
            let frontWindows = content.windows.filter { $0.owningApplication?.processID == frontPID && $0.isOnScreen }
            for w in frontWindows {
                let title = (w.title ?? "").lowercased()
                for denied in self.ocrDeniedTerms {
                    if title.contains(denied) { return }
                }
            }

            guard let display = content.displays.first else { return }
            let filter = SCContentFilter(display: display, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.width = min(display.width, 1600)
            cfg.height = min(display.height, 1000)
            cfg.showsCursor = false

            guard let cgImg = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg) else {
                return
            }

            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .fast
            req.usesLanguageCorrection = false
            let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
            guard (try? handler.perform([req])) != nil,
                  let obs = req.results else { return }

            let lines = obs.compactMap { $0.topCandidates(1).first?.string }
            let joined = lines.joined(separator: " ")
            if joined.count < 25 { return }

            let tokens = Set(joined.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count > 2 })
            guard !tokens.isEmpty else { return }
            let inter = tokens.intersection(self.lastOCRTokens).count
            let union = tokens.union(self.lastOCRTokens).count
            let delta = union > 0 ? 1.0 - (Double(inter) / Double(union)) : 1.0
            if delta < 0.22 { return }
            self.lastOCRTokens = tokens

            let snippet = String(joined.prefix(1800))
            self.postJSON("/observer/ingest", body: [
                "source": "screen_ocr",
                "app": appName,
                "summary": "Screen updated in \(appName): " + String(joined.prefix(180)),
                "raw_text": snippet,
                "priority": "low",
            ])
        }
    }

    @objc private func openControlRoom() {
        if let url = URL(string: "\(baseURL)/") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func rateBadgeUseful() {
        let id = (obsUnreadBadge?["id"] as? String) ?? ""
        obsUnreadBadge = nil
        postJSON("/observer/feedback", body: ["id": id, "rating": "useful"])
        refreshIconAndLabels()
    }

    @objc private func rateBadgeNoisy() {
        let id = (obsUnreadBadge?["id"] as? String) ?? ""
        obsUnreadBadge = nil
        postJSON("/observer/feedback", body: ["id": id, "rating": "noisy"])
        refreshIconAndLabels()
    }

    private func pollObserverInsights() {
        guard daemonUp else { return }
        guard let url = URL(string: "\(baseURL)/observer/insights") else { return }
        URLSession.shared.dataTask(with: URLRequest(url: url, timeoutInterval: 1.2)) { [weak self] data, resp, _ in
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200, let data = data,
                  let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return }
            DispatchQueue.main.async {
                self?.obsInsights = arr
                self?.rebuildInsightsMenu()
            }
        }.resume()
    }

    private func rebuildInsightsMenu() {
        obsInsightsMenu.removeAllItems()
        if obsInsights.isEmpty {
            let empty = NSMenuItem(title: "No insights yet", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            obsInsightsMenu.addItem(empty)
            return
        }
        for ins in obsInsights.reversed().prefix(8) {
            let ts = (ins["ts"] as? String) ?? ""
            let msg = (ins["message"] as? String) ?? ""
            let shortM = msg.count > 46 ? String(msg.prefix(45)) + "…" : msg
            let mi = NSMenuItem(title: "[\(ts)] \(shortM)", action: #selector(speakInsightItem(_:)), keyEquivalent: "")
            mi.target = self; mi.representedObject = msg
            mi.isEnabled = !msg.isEmpty && daemonUp && !isEffectivelyMuted
            obsInsightsMenu.addItem(mi)
        }
    }

    @objc private func speakInsightItem(_ sender: NSMenuItem) {
        guard let msg = sender.representedObject as? String else { return }
        speakArbitraryText(msg)
    }

    @objc private func speakAndClearBadge() {
        let msg = (obsUnreadBadge?["message"] as? String) ?? ""
        obsUnreadBadge = nil
        postJSON("/observer/clear-badge", body: [:])
        refreshIconAndLabels()
        if !msg.isEmpty && !isEffectivelyMuted {
            speakArbitraryText(msg)
        }
    }

    @objc private func toggleObsEnabled() {
        obsEnabled.toggle()
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["enabled": obsEnabled])
    }

    @objc private func toggleObsSessions() {
        obsWatchSessions.toggle()
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["watch_sessions": obsWatchSessions])
    }

    @objc private func toggleObsScreenOCR() {
        let next = !obsWatchScreenOCR
        if next && !CGPreflightScreenCaptureAccess() {
            CGRequestScreenCaptureAccess()
        }
        obsWatchScreenOCR = next
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["watch_screen_ocr": obsWatchScreenOCR])
    }

    @objc private func toggleObsSpeak() {
        obsSpeakInterventions.toggle()
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["speak_interventions": obsSpeakInterventions])
    }

    @objc private func selectObsBackend(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        obsBackend = key
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["backend": key])
    }

    @objc private func selectObsModel(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        obsEscalationModel = key
        refreshIconAndLabels()
        postJSON("/observer/config", body: ["escalation_model": key])
    }

    @objc private func askRollingMemory() {
        guard daemonUp && obsEnabled else { return }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Ask 24h Rolling Memory (Beta)"
        alert.informativeText = "Query recent Claude sessions, diffs, and captured context (\(obsBackend)):"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 340, height: 24))
        field.placeholderString = "e.g. What failed in the other terminal earlier?"
        alert.accessoryView = field
        alert.addButton(withTitle: "Ask")
        alert.addButton(withTitle: "Ask & Speak")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = field

        let resp = alert.runModal()
        guard resp == .alertFirstButtonReturn || resp == .alertSecondButtonReturn else { return }
        let q = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        let wantSpeak = (resp == .alertSecondButtonReturn)

        postJSON("/observer/ask", body: ["question": q, "speak": wantSpeak]) { parsed in
            let ans = (parsed?["answer"] as? String) ?? "No response from observer."
            let model = (parsed?["model"] as? String) ?? "local"
            NSApp.activate(ignoringOtherApps: true)
            let out = NSAlert()
            out.messageText = "Multiplicity Memory (\(model))"
            out.informativeText = ans
            out.addButton(withTitle: "OK")
            out.runModal()
        }
    }

    @objc private func wipeRollingMemory() {
        postJSON("/observer/wipe", body: [:]) { [weak self] _ in
            self?.obsMemoryEvents = 0
            self?.obsUnreadBadge = nil
            self?.obsInsights = []
            self?.rebuildInsightsMenu()
            self?.refreshIconAndLabels()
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

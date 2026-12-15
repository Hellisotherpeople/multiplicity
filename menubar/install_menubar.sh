#!/usr/bin/env bash
# Compile and install the native macOS Menu Bar toggle app (with bespoke AppIcon.icns) for Multiplicity.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$HOME/.claude/sounds/MultiplicityMenuBar.app"
BIN="$APP/Contents/MacOS/MultiplicityMenuBar"
RES="$APP/Contents/Resources"
PLIST="$HOME/Library/LaunchAgents/com.claude.titan-os-menubar.plist"

mkdir -p "$APP/Contents/MacOS" "$RES" "$HOME/Library/LaunchAgents"

echo "Compiling MultiplicityMenuBar.app..."
swiftc -O -framework AppKit -framework CoreAudio -framework AVFoundation -framework AudioToolbox -framework Network -framework ScreenCaptureKit -framework Carbon -framework Vision "$SRC_DIR/MultiplicityMenuBar.swift" -o "$BIN"

# Generate bespoke AppIcon.icns via native CoreGraphics + iconutil
TMP_ICONSET="$(mktemp -d)/AppIcon.iconset"
mkdir -p "$TMP_ICONSET"
swift - "$TMP_ICONSET" <<'SWIFT_EOF'
import AppKit
import Foundation

let outDir = URL(fileURLWithPath: CommandLine.arguments[1])

func renderIcon(px: Int) -> Data {
    let s = CGFloat(px)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: px,
        pixelsHigh: px,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let ctx = NSGraphicsContext.current!.cgContext
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    let cx = s * 0.5
    let cy = s * 0.5

    // Obsidian squircle background
    let pad = s * 0.04
    let r = s * 0.22
    let bgPath = CGPath(roundedRect: CGRect(x: pad, y: pad, width: s - 2 * pad, height: s - 2 * pad), cornerWidth: r, cornerHeight: r, transform: nil)
    ctx.saveGState()
    ctx.addPath(bgPath)
    ctx.clip()
    let cs = CGColorSpaceCreateDeviceRGB()
    let bgGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            CGColor(red: 0.10, green: 0.12, blue: 0.21, alpha: 1.0),
            CGColor(red: 0.04, green: 0.05, blue: 0.10, alpha: 1.0),
        ] as CFArray,
        locations: [0.0, 1.0]
    )!
    ctx.drawRadialGradient(bgGrad, startCenter: CGPoint(x: cx, y: s * 0.62), startRadius: 0, endCenter: CGPoint(x: cx, y: cy), endRadius: s * 0.65, options: [.drawsAfterEndLocation])

    // Ambient warm Origin glow
    let glowGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            CGColor(red: 1.0, green: 0.94, blue: 0.78, alpha: 0.55),
            CGColor(red: 0.91, green: 0.70, blue: 0.35, alpha: 0.18),
            CGColor(red: 0.91, green: 0.70, blue: 0.35, alpha: 0.0),
        ] as CFArray,
        locations: [0.0, 0.45, 1.0]
    )!
    ctx.drawRadialGradient(glowGrad, startCenter: CGPoint(x: cx, y: cy), startRadius: 0, endCenter: CGPoint(x: cx, y: cy), endRadius: s * 0.30, options: [])
    ctx.restoreGState()

    // Subtle glass rim
    ctx.addPath(bgPath)
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.16))
    ctx.setLineWidth(max(1.0, s * 0.008))
    ctx.strokePath()

    let gold = CGColor(red: 0.95, green: 0.76, blue: 0.43, alpha: 0.95)
    let indigo = CGColor(red: 0.50, green: 0.72, blue: 0.98, alpha: 0.92)

    // 6 interwoven harmonic manifold orbits (3 gold + 3 indigo)
    for (i, deg) in [0.0, 60.0, 120.0].enumerated() {
        ctx.saveGState()
        ctx.translateBy(x: cx, y: cy)
        ctx.rotate(by: CGFloat(deg * .pi / 180.0))
        ctx.setStrokeColor(i % 2 == 0 ? gold : indigo)
        ctx.setLineWidth(max(1.4, s * 0.017))
        ctx.strokeEllipse(in: CGRect(x: -s * 0.33, y: -s * 0.125, width: s * 0.66, height: s * 0.25))
        ctx.restoreGState()
    }
    for (i, deg) in [30.0, 90.0, 150.0].enumerated() {
        ctx.saveGState()
        ctx.translateBy(x: cx, y: cy)
        ctx.rotate(by: CGFloat(deg * .pi / 180.0))
        ctx.setStrokeColor(i % 2 == 0 ? indigo : gold)
        ctx.setLineWidth(max(1.0, s * 0.011))
        ctx.strokeEllipse(in: CGRect(x: -s * 0.245, y: -s * 0.088, width: s * 0.49, height: s * 0.176))
        ctx.restoreGState()
    }

    // Central Origin core
    let ringR = s * 0.068
    ctx.setFillColor(CGColor(red: 0.05, green: 0.06, blue: 0.11, alpha: 1.0))
    ctx.fillEllipse(in: CGRect(x: cx - ringR, y: cy - ringR, width: ringR * 2, height: ringR * 2))
    ctx.setStrokeColor(gold)
    ctx.setLineWidth(max(1.0, s * 0.010))
    ctx.strokeEllipse(in: CGRect(x: cx - ringR, y: cy - ringR, width: ringR * 2, height: ringR * 2))

    let dotR = s * 0.036
    ctx.setFillColor(CGColor(red: 1.0, green: 0.97, blue: 0.88, alpha: 1.0))
    ctx.fillEllipse(in: CGRect(x: cx - dotR, y: cy - dotR, width: dotR * 2, height: dotR * 2))

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

let sizes: [(String, Int)] = [
    ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
]
for (name, px) in sizes {
    try renderIcon(px: px).write(to: outDir.appendingPathComponent(name))
}
SWIFT_EOF

iconutil -c icns "$TMP_ICONSET" -o "$RES/AppIcon.icns"
rm -rf "$(dirname "$TMP_ICONSET")"

cat >"$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>MultiplicityMenuBar</string>
  <key>CFBundleIdentifier</key>
  <string>com.claude.titan-os.menubar</string>
  <key>CFBundleName</key>
  <string>Multiplicity</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleVersion</key>
  <string>1.1</string>
  <key>LSUIElement</key>
  <true/>
</dict>
</plist>
EOF

cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.claude.titan-os-menubar</string>
  <key>ProgramArguments</key>
  <array>
    <string>${BIN}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <false/>
</dict>
</plist>
EOF

launchctl unload "$PLIST" 2>/dev/null || true
pkill -f "MultiplicityMenuBar" 2>/dev/null || true
launchctl load -w "$PLIST"
echo "Installed and launched MultiplicityMenuBar.app with custom Multiplicity rosette icon."

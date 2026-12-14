#!/usr/bin/env bash
# Compile and install the native macOS Menu Bar toggle app for Multiplicity.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$HOME/.claude/sounds/MultiplicityMenuBar.app"
BIN="$APP/Contents/MacOS/MultiplicityMenuBar"
PLIST="$HOME/Library/LaunchAgents/com.claude.titan-os-menubar.plist"

mkdir -p "$APP/Contents/MacOS" "$HOME/Library/LaunchAgents"

echo "Compiling MultiplicityMenuBar.app..."
swiftc -O -framework AppKit "$SRC_DIR/MultiplicityMenuBar.swift" -o "$BIN"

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
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleVersion</key>
  <string>1.0</string>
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
echo "Installed and launched MultiplicityMenuBar.app (look in your top-right menu bar!)."

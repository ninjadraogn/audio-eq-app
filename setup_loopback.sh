#!/usr/bin/env bash
# Creates a PulseAudio virtual sink so AudioEQ can capture system audio.
# Run this once before starting the app.

set -e

SINK="audioeq_loopback"

echo "=== AudioEQ Loopback Setup (PulseAudio / PipeWire-pulse) ==="

# Check for pactl
if ! command -v pactl &>/dev/null; then
    echo "ERROR: pactl not found. Install pulseaudio-utils or pipewire-pulse." >&2
    exit 1
fi

# Unload previous instance if it exists
OLD=$(pactl list short modules | awk "/null-sink.*sink_name=$SINK/{print \$1}")
if [[ -n "$OLD" ]]; then
    echo "Removing existing virtual sink (module $OLD)..."
    pactl unload-module "$OLD"
fi

# Create null sink
MODULE_ID=$(pactl load-module module-null-sink \
    sink_name="$SINK" \
    sink_properties="device.description='AudioEQ Loopback'")

echo "Loaded null sink as module $MODULE_ID  (sink: $SINK)"
echo "Monitor source: ${SINK}.monitor"
echo ""
echo "To route your audio through AudioEQ:"
echo "  - Open your music/video player's audio settings and set output to 'AudioEQ Loopback'"
echo "  OR use pavucontrol: in the Playback tab, switch the app stream to 'AudioEQ Loopback'"
echo ""
echo "In the AudioEQ app, click 'Auto-Detect Loopback' — it will find '${SINK}.monitor'."
echo ""
echo "To remove the virtual sink when done:"
echo "  pactl unload-module $MODULE_ID"

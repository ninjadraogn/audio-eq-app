# AudioEQ

System-wide parametric EQ and binaural renderer for Linux. Routes all system audio through a PulseAudio/PipeWire virtual sink so every app is processed automatically — no per-app setup needed.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![Linux](https://img.shields.io/badge/platform-Linux-lightgrey)

## Features

- **10-band parametric EQ** — draggable curve nodes, presets (Bass Boost, V-Shape, Vocal, Rock, etc.), EQ on/off toggle
- **Real-time visualiser** — waveform, spectrum analyser with spectral centroid and average level lines, stereo loudness meter with peak hold
- **Binaural / surround modes**
  - Crossfeed (BS2B) — reduces stereo fatigue on headphones
  - HRTF Stereo / Wide / Surround — virtualises speakers at ±30°, ±60°, or 4-point ±30°/±110°
- **HRTF subject selector** — uses measured HRTFs from real human ears (CIPIC database) or falls back to the analytical Brown-Duda model; switch subjects while audio is playing
- **Voice Boost** — detects speech content and applies a broadcast-style vocal clarity curve (1600 Hz + 4000 Hz) with a live detection indicator
- **System tray** — close hides to tray, audio keeps running; right-click to quit or reset routing
- **Single instance** — launching again raises the existing window
- **Settings persistence** — EQ bands, surround mode, selected HRTF subject, and presets saved automatically

## Requirements

- Linux with PulseAudio or PipeWire + `pactl`
- Python 3.10+

```
pip install -r requirements.txt
```

## Quick start

```bash
python3 main.py
```

Press **START** to route all system audio through the EQ. Press **STOP** or use the tray icon to restore normal routing.

## HRTF setup (optional but recommended)

The app works out of the box with the analytical Brown-Duda model. For significantly better spatial audio, download measured HRTFs from real human ears:

```bash
# Install h5py (one-time)
pip3 install h5py --break-system-packages

# Download default 5 CIPIC subjects
python3 setup_hrtf.py

# Or download specific subjects
python3 setup_hrtf.py 3 21 40 127

# Or download all 44 subjects (~80 MB)
python3 setup_hrtf.py --all
```

Then select a subject in the **Subject** dropdown (visible when any HRTF mode is active). Different subjects work better for different people — try a few to find what sounds most natural to you.

To find subjects similar to one you already like, use the similarity search in `setup_hrtf.py` documentation or download subjects in batches and compare.

## How auto-routing works

On **START**:
1. Saves the name of the current default PulseAudio sink (your real speakers/headphones)
2. Creates a null sink called `audioeq_loopback` and sets it as the system default
3. Moves all existing audio streams to the new sink
4. Opens a duplex audio stream: reads from `audioeq_loopback.monitor`, processes through the EQ pipeline, writes to the real output device

On **STOP**, all streams are moved back and the original default sink is restored.

If something goes wrong (crash, etc.) use **Reset audio routing** in the tray menu to recover.

## File overview

| File | Purpose |
|---|---|
| `main.py` | Entry point — single-instance lock, XWayland fix |
| `audio_engine.py` | EQ, HRTF renderer, Voice Boost, audio stream management |
| `app_window.py` | All UI (PyQt6 + pyqtgraph) |
| `pulse_helper.py` | PulseAudio routing via `pactl` |
| `setup_hrtf.py` | Download CIPIC human HRTF subjects |
| `setup_kemar.py` | Download MIT KEMAR mannequin HRTFs |
| `setup_loopback.sh` | Manual loopback setup helper |

## Credits

- [CIPIC HRTF Database](https://www.ece.ucdavis.edu/cipic/spatial-sound/hrtf-data/) — UC Davis, Algazi et al.
- [MIT KEMAR](https://sound.media.mit.edu/resources/KEMAR.html) — Gardner & Martin
- SOFA files via [sofacoustics.org](https://sofacoustics.org)

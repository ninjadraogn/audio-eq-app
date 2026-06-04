"""
PulseAudio/PipeWire helper — makes AudioEQ the system default sink so all
audio routes through it automatically, without needing pavucontrol.
"""

import subprocess
import platform

SINK_NAME = "audioeq_loopback"
MONITOR_NAME = "audioeq_loopback.monitor"


def _run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def is_available() -> bool:
    return platform.system() == "Linux" and _run("which", "pactl").returncode == 0


def ensure_sink() -> bool:
    """Create the null sink if it doesn't exist yet. Returns True on success."""
    r = _run("pactl", "list", "short", "sinks")
    if SINK_NAME in r.stdout:
        return True
    r = _run(
        "pactl", "load-module", "module-null-sink",
        f"sink_name={SINK_NAME}",
        f"sink_properties=device.description=AudioEQ",
    )
    return r.returncode == 0


def get_default_sink() -> str:
    return _run("pactl", "get-default-sink").stdout.strip()


def set_default_sink(name: str):
    _run("pactl", "set-default-sink", name)


def list_sink_inputs() -> list[str]:
    """Return list of current sink-input IDs."""
    r = _run("pactl", "list", "short", "sink-inputs")
    ids = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if parts:
            ids.append(parts[0])
    return ids


def move_all_inputs(target_sink: str):
    for sid in list_sink_inputs():
        _run("pactl", "move-sink-input", sid, target_sink)


class PulseRouter:
    """Manages routing all system audio through the AudioEQ virtual sink."""

    def __init__(self):
        self._original_sink: str | None = None

    @property
    def active(self) -> bool:
        return self._original_sink is not None

    def get_real_sink_name(self) -> str | None:
        """Return the best output sink — prefers one with active audio over default.

        If the default sink is our virtual sink (left over from a crash), fall
        back to the first RUNNING hardware sink, then any non-audioeq sink.
        """
        if not is_available():
            return None

        current_default = get_default_sink()

        # If default is not our virtual sink, trust it
        if current_default and SINK_NAME not in current_default:
            return current_default

        # Default is our virtual sink (crash lefover) — find a real one
        r = _run("pactl", "list", "short", "sinks")
        first_real = None
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            name  = parts[1]
            state = parts[-1]   # RUNNING / SUSPENDED / IDLE
            if SINK_NAME in name:
                continue
            if state == "RUNNING":
                return name         # best pick: already active
            if first_real is None:
                first_real = name
        return first_real

    def activate(self) -> str | None:
        """
        Create sink if needed, set as default, move all streams.
        Returns the monitor source name on success, None on failure.
        """
        if not is_available():
            return None
        if not ensure_sink():
            return None

        original = get_default_sink()
        # Guard against a previous run that left the sink as default
        self._original_sink = original if original != SINK_NAME else None

        set_default_sink(SINK_NAME)
        move_all_inputs(SINK_NAME)
        return MONITOR_NAME

    def deactivate(self):
        """Move all streams back to the original sink and restore default."""
        if not is_available():
            return
        target = self._original_sink or self.get_real_sink_name()
        if target:
            move_all_inputs(target)
            set_default_sink(target)
        self._original_sink = None

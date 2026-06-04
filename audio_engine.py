import platform
import queue
import time
import threading
import numpy as np
import sounddevice as sd
from scipy import signal as sp
from collections import deque
from pulse_helper import PulseRouter, MONITOR_NAME

BAND_FREQS = [32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
WAVEFORM_BUFSIZE = 16384


def make_peak_sos(freq, gain_db, q, fs):
    """Peaking EQ biquad as a second-order section array."""
    if abs(gain_db) < 0.05:
        return None
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * freq / fs
    sin_w0 = np.sin(w0)
    cos_w0 = np.cos(w0)
    alpha = sin_w0 / (2.0 * q)
    b0 = 1 + alpha * A
    b1 = -2 * cos_w0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cos_w0
    a2 = 1 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def compute_response(bands, fs, n=512):
    """Combined EQ frequency response; returns (freqs_hz, gains_db)."""
    freqs = np.logspace(np.log10(20), np.log10(20000), n)
    w = np.clip(freqs * np.pi / (fs / 2.0), 1e-6, np.pi - 1e-6)
    H = np.ones(n, dtype=complex)
    for band in bands:
        sos = make_peak_sos(band["freq"], band["gain"], band["q"], fs)
        if sos is not None:
            _, h = sp.sosfreqz(sos, worN=w)
            H *= h
    return freqs, 20 * np.log10(np.abs(H) + 1e-12)


class HRTFRenderer:
    """
    HRTF binaural renderer with two paths:

    KEMAR path (default when kemar_hrtf.npz is present):
      FIR convolution using measured MIT KEMAR impulse responses.
      Run setup_kemar.py once to download the data file.

    Analytical fallback (Woodworth + Brown-Duda extensions):
      - ITD  : integer-sample delay + 1st-order allpass (sub-sample fraction)
      - ILD  : 1st-order Brown-Duda head shadow (Duda-Martens ear-frequency formula)
      - Pinna: ipsilateral boost at 8 kHz + notch at 8.5 kHz (elevation cue)
      - Global diffuse-field compensation at 3 kHz

    Modes
    -----
    stereo   – virtual speakers at ±30° (standard loudspeaker stereo)
    wide     – virtual speakers at ±60° (wider soundstage)
    surround – front ±30° + rear ±110° decoded from a stereo M/S matrix
    """

    HEAD_R = 0.0875   # metres
    C      = 343.0    # m/s

    MODES = {
        "stereo":   [("L", -30.0), ("R",  30.0)],
        "wide":     [("L", -60.0), ("R",  60.0)],
        "surround": [("L", -30.0), ("R",  30.0), ("LS", -110.0), ("RS", 110.0)],
    }

    def __init__(self):
        self.mode      = "off"
        self._fs       = 48000
        self._ready    = False
        self._st       = {}
        self._hrtf     = None   # dict[int, {'L': ir, 'R': ir}] or None
        self._hrtf_path = None  # path of the loaded .npz
        self._df_sos   = None
        self._df_zi    = None

    # ------------------------------------------------------------------
    # Build / subject management
    # ------------------------------------------------------------------

    @staticmethod
    def available_subjects() -> list[tuple[str, str | None]]:
        """Return [(display_name, path), ...] for all subject options.

        path is None for the analytical fallback entry.
        """
        import os, glob
        d = os.path.dirname(os.path.abspath(__file__))
        results = []
        for f in sorted(glob.glob(os.path.join(d, "cipic_*.npz"))):
            num = os.path.splitext(os.path.basename(f))[0].replace("cipic_", "")
            results.append((f"Human {num}", f))
        kemar = os.path.join(d, "kemar_hrtf.npz")
        if os.path.exists(kemar):
            results.append(("KEMAR", kemar))
        results.append(("Analytical  (Brown-Duda)", None))
        return results

    def build(self, fs: int):
        self._fs    = fs
        self._ready = True
        # Load default subject only if none was pre-selected
        if self._hrtf is None:
            subjects = self.available_subjects()
            if subjects:
                self._hrtf      = self._load_hrtf(subjects[0][1])
                self._hrtf_path = subjects[0][1]
        df = make_peak_sos(3000.0, 2.5, 1.2, fs)
        self._df_sos = df
        self._df_zi  = np.zeros((df.shape[0], 2, 2)) if df is not None else None
        self._init_states()

    def set_subject(self, path: str | None):
        """Load a subject .npz; pass None to revert to analytical fallback."""
        self._hrtf      = self._load_hrtf(path) if path else None
        self._hrtf_path = path
        if self._ready:
            self._init_states()

    @property
    def using_kemar(self) -> bool:
        return self._hrtf is not None

    def _load_hrtf(self, path: str):
        try:
            d = np.load(path)
            data = {az: {"L": d[f"ir_L_{az}"].copy(), "R": d[f"ir_R_{az}"].copy()}
                    for az in (30, 60, 110)}
            # RMS-normalise so all subjects play at the same loudness.
            # Peak normalisation (used at save time) leaves different RMS levels
            # across subjects because pinna resonance shapes vary.
            all_irs = [ir for az_d in data.values() for ir in az_d.values()]
            mean_rms = float(np.sqrt(np.mean([np.mean(ir ** 2) for ir in all_irs])))
            if mean_rms > 0:
                scale = 0.07 / mean_rms
                for az_d in data.values():
                    az_d["L"] = (az_d["L"] * scale).astype(np.float32)
                    az_d["R"] = (az_d["R"] * scale).astype(np.float32)
            return data
        except Exception as exc:
            print(f"HRTF load failed ({path}): {exc}")
            return None

    # ------------------------------------------------------------------
    # Analytical filter helpers (fallback path only)
    # ------------------------------------------------------------------

    def _itd_samples(self, az: float) -> float:
        t = np.radians(az)
        if abs(t) <= np.pi / 2:
            itd_s = (self.HEAD_R / self.C) * (np.sin(t) + t)
        else:
            itd_s = (self.HEAD_R / self.C) * (np.sign(t) * np.pi / 2 + t)
        return max(0.0, abs(itd_s) * self._fs)

    def _frac_allpass_sos(self, frac: float):
        if frac < 1e-4:
            return None
        alpha = (1.0 - frac) / (1.0 + frac)
        return np.array([[alpha, 1.0, 0.0, 1.0, alpha, 0.0]])

    def _shadow_sos(self, az: float):
        theta = abs(np.radians(az))
        eta   = np.sin(min(theta, np.pi / 2))
        f_e   = self.C / (np.pi * self.HEAD_R * (1.0 + 0.5 * eta))
        fc    = np.clip(f_e, 300.0, self._fs / 2 - 200.0)
        return sp.butter(1, fc / (self._fs / 2), btype="low", output="sos")

    def _pinna_sos(self, az: float, contra: bool):
        gain = max(0.5, 3.5 * abs(np.cos(np.radians(az))))
        if contra:
            gain *= 0.35
        return make_peak_sos(8000.0, gain, 2.5, self._fs)

    def _pinna_notch_sos(self, az: float, contra: bool):
        if contra:
            return None
        depth = max(1.0, 6.0 * abs(np.cos(np.radians(az))))
        return make_peak_sos(8500.0, -depth, 4.0, self._fs)

    # ------------------------------------------------------------------
    # State initialisation
    # ------------------------------------------------------------------

    def _init_states(self):
        self._st = {}
        for name, az in self.MODES.get(self.mode, []):
            for ear in ("L", "R"):
                contra = (ear == "R" and az < 0) or (ear == "L" and az > 0)

                if self._hrtf is not None:
                    # KEMAR FIR path
                    # ir_L_{az} = left-ear IR for right-side source (contralateral)
                    # ir_R_{az} = right-ear IR for right-side source (ipsilateral)
                    # Symmetry: flip L/R files for left-side sources
                    abs_az  = min(self._hrtf.keys(), key=lambda k: abs(k - abs(az)))
                    ir_set  = self._hrtf[abs_az]
                    ir      = ir_set["L"] if contra else ir_set["R"]
                    self._st[(name, ear)] = {
                        "ir":      ir,
                        "overlap": np.zeros(len(ir) - 1, dtype=np.float32),
                    }
                else:
                    # Analytical fallback
                    itd   = self._itd_samples(az) if contra else 0.0
                    n_int = int(itd)
                    frac  = itd - n_int
                    fs_sos = self._frac_allpass_sos(frac)
                    ss     = self._shadow_sos(az) if contra else None
                    ps     = self._pinna_sos(az, contra)
                    pn     = self._pinna_notch_sos(az, contra)
                    self._st[(name, ear)] = {
                        "delay_n":         n_int,
                        "delay_buf":       np.zeros(n_int) if n_int > 0 else None,
                        "frac_sos":        fs_sos,
                        "frac_zi":         np.zeros((1, 2)) if fs_sos is not None else None,
                        "shadow_sos":      ss,
                        "shadow_zi":       np.zeros((ss.shape[0], 2)) if ss is not None else None,
                        "pinna_sos":       ps,
                        "pinna_zi":        np.zeros((ps.shape[0], 2)) if ps is not None else None,
                        "pinna_notch_sos": pn,
                        "pinna_notch_zi":  np.zeros((pn.shape[0], 2)) if pn is not None else None,
                    }

    def set_mode(self, mode: str):
        self.mode = mode
        if self._ready:
            self._init_states()

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def _apply(self, sig: np.ndarray, key: tuple) -> np.ndarray:
        st = self._st[key]

        if "ir" in st:
            # KEMAR: overlap-add FIR convolution
            y    = sp.fftconvolve(sig, st["ir"])   # length = N + ir_len - 1
            tail = len(st["overlap"])
            y[:tail] += st["overlap"]
            st["overlap"] = y[len(sig):].copy()
            return y[:len(sig)]

        # Analytical fallback
        out = sig.copy()
        n = st["delay_n"]
        if n > 0 and st["delay_buf"] is not None:
            out = np.concatenate([st["delay_buf"], sig[:-n]])
            st["delay_buf"] = sig[-n:].copy()
        if st["frac_sos"] is not None:
            out, st["frac_zi"] = sp.sosfilt(st["frac_sos"], out, zi=st["frac_zi"])
        if st["shadow_sos"] is not None:
            out, st["shadow_zi"] = sp.sosfilt(st["shadow_sos"], out, zi=st["shadow_zi"])
        if st["pinna_sos"] is not None:
            out, st["pinna_zi"] = sp.sosfilt(st["pinna_sos"], out, zi=st["pinna_zi"])
        if st["pinna_notch_sos"] is not None:
            out, st["pinna_notch_zi"] = sp.sosfilt(
                st["pinna_notch_sos"], out, zi=st["pinna_notch_zi"])
        return out

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self.mode == "off" or not self._ready or audio.shape[1] < 2:
            return audio

        L_in = audio[:, 0]
        R_in = audio[:, 1]

        if self.mode == "surround":
            M = (L_in + R_in) * 0.5
            S = (L_in - R_in) * 0.5
            sources = {"L": L_in * 0.7, "R": R_in * 0.7,
                       "LS": S * 0.55, "RS": -S * 0.55}
        else:
            sources = {"L": L_in, "R": R_in}

        out_L = np.zeros(len(L_in))
        out_R = np.zeros(len(R_in))

        for name, az in self.MODES[self.mode]:
            src = sources.get(name, np.zeros(len(L_in)))
            out_L += self._apply(src, (name, "L"))
            out_R += self._apply(src, (name, "R"))

        # Diffuse-field compensation — analytical path only (KEMAR already has real pinna)
        if self._hrtf is None and self._df_sos is not None and self._df_zi is not None:
            out_L, self._df_zi[:, :, 0] = sp.sosfilt(
                self._df_sos, out_L, zi=self._df_zi[:, :, 0])
            out_R, self._df_zi[:, :, 1] = sp.sosfilt(
                self._df_sos, out_R, zi=self._df_zi[:, :, 1])

        result = np.stack([out_L, out_R], axis=1)
        peak = np.max(np.abs(result))
        if peak > 0.95:
            result *= 0.95 / peak
        return result


class VoiceBoost:
    """
    Detects speech content and applies a two-band vocal clarity curve.

    Boost bands (broadcast dialogue enhancement curve):
      1600 Hz  +2.5 dB  Q=1.2  — vowel formants, body
      4000 Hz  +4.0 dB  Q=0.9  — upper presence, consonant clarity

    Detection: voice-band energy ratio (300–3500 Hz) on mono (L+R)/2.
    Each filter is applied in parallel to the original audio; their boost
    deltas are summed and scaled by the detection score, so the bands
    remain independent and the gain law is linear.
    """

    BOOST_BANDS = [
        (1600, 2.5, 1.2),   # (freq_hz, gain_db, Q)
        (4000, 4.0, 0.9),
    ]

    def __init__(self):
        self.enabled   = False
        self.score     = 0.0   # smoothed detection score 0-1, read by UI
        self._score    = 0.0
        self._sos_list = []
        self._zi_list  = []
        self._fs       = 48000
        self._channels = 2

    def build(self, fs: int, channels: int):
        self._fs       = fs
        self._channels = channels
        self._sos_list = []
        self._zi_list  = []
        for freq, gain, q in self.BOOST_BANDS:
            sos = make_peak_sos(freq, gain, q, fs)
            if sos is not None:
                self._sos_list.append(sos)
                self._zi_list.append(np.zeros((sos.shape[0], 2, channels)))

    def process(self, audio: np.ndarray) -> np.ndarray:
        if not self.enabled or not self._sos_list:
            return audio

        # Voice-band energy ratio on mono average (catches panned voices)
        n       = audio.shape[0]
        mono    = (audio[:, 0] + audio[:, -1]) * 0.5
        fft_mag = np.abs(np.fft.rfft(mono))
        freqs   = np.fft.rfftfreq(n, 1.0 / self._fs)
        vmask   = (freqs >= 300) & (freqs <= 3500)
        total   = float(np.dot(fft_mag, fft_mag)) + 1e-10
        voice   = float(np.dot(fft_mag[vmask], fft_mag[vmask]))
        raw     = float(np.clip(voice / total * 2.5, 0.0, 1.0))

        # Fast attack, slow release — voice shouldn't cut out between words
        alpha       = 0.35 if raw > self._score else 0.07
        self._score = alpha * raw + (1.0 - alpha) * self._score
        self.score  = self._score

        if self._score < 0.04:
            return audio

        # Apply each band to the original audio independently, sum the deltas.
        # out = original + score * (delta_1600 + delta_4000)
        n_ch  = min(self._channels, audio.shape[1])
        delta = np.zeros_like(audio)
        for i, (sos, zi) in enumerate(zip(self._sos_list, self._zi_list)):
            for ch in range(n_ch):
                filtered, self._zi_list[i][:, :, ch] = sp.sosfilt(
                    sos, audio[:, ch], zi=zi[:, :, ch])
                delta[:, ch] += filtered - audio[:, ch]

        return audio + self._score * delta


class AudioEngine:
    def __init__(self):
        self.fs = 48000
        self.channels = 2
        self.block_size = 1024
        self._lock = threading.Lock()

        self.bands = [{"freq": f, "gain": 0.0, "q": 1.41} for f in BAND_FREQS]
        self.eq_enabled = True
        self.surround_mode = "off"  # "off" | "headphones"

        self._waveform: deque = deque(maxlen=WAVEFORM_BUFSIZE)
        self._rms_l: float = 0.0
        self._rms_r: float = 0.0

        # EQ filter state (per band)
        self._sos: list = [None] * len(BAND_FREQS)
        self._zi: list = [None] * len(BAND_FREQS)

        # Crossfeed state
        self._cf_sos = None
        self._cf_zi = None  # shape: (n_sections, 2, channels)

        self._stream = None       # duplex (preferred)
        self._in_stream = None    # fallback separate
        self._out_stream = None
        self._audio_queue: queue.Queue | None = None
        self.running = False
        self._router = PulseRouter()
        self.voice_boost = VoiceBoost()
        self.hrtf = HRTFRenderer()

    # ------------------------------------------------------------------
    # Filter setup
    # ------------------------------------------------------------------

    def _rebuild_eq_filters(self):
        for i, band in enumerate(self.bands):
            sos = make_peak_sos(band["freq"], band["gain"], band["q"], self.fs)
            self._sos[i] = sos
            self._zi[i] = (
                np.zeros((sos.shape[0], 2, self.channels)) if sos is not None else None
            )

    def _rebuild_cf_filter(self):
        sos = sp.butter(2, 700.0 / (self.fs / 2.0), btype="low", output="sos")
        self._cf_sos = sos
        zi0 = sp.sosfilt_zi(sos)  # (n_sections, 2)
        self._cf_zi = np.stack([zi0.copy() for _ in range(self.channels)], axis=2)
        delay_n = max(1, int(0.25 * self.fs / 1000))
        self._cf_delay = np.zeros((delay_n, 2), dtype=np.float32)
        self.voice_boost.build(self.fs, self.channels)
        self.hrtf.build(self.fs)

    # ------------------------------------------------------------------
    # Public controls
    # ------------------------------------------------------------------

    def set_band_gain(self, idx: int, gain_db: float):
        with self._lock:
            self.bands[idx]["gain"] = float(gain_db)
            sos = make_peak_sos(
                self.bands[idx]["freq"], gain_db, self.bands[idx]["q"], self.fs
            )
            self._sos[idx] = sos
            self._zi[idx] = (
                np.zeros((sos.shape[0], 2, self.channels)) if sos is not None else None
            )

    @property
    def levels_db(self) -> tuple[float, float]:
        """Current RMS level in dBFS for (L, R) channels."""
        l = 20.0 * np.log10(max(self._rms_l, 1e-10))
        r = 20.0 * np.log10(max(self._rms_r, 1e-10))
        return float(l), float(r)

    def get_waveform(self, n: int = 2048) -> np.ndarray:
        data = list(self._waveform)
        if len(data) < n:
            data = [0.0] * (n - len(data)) + data
        return np.array(data[-n:], dtype=np.float32)

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    def list_devices(self):
        devs = sd.query_devices()
        inputs = [(i, d["name"]) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
        outputs = [(i, d["name"]) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
        return inputs, outputs

    def find_loopback(self):
        """Auto-detect system audio loopback device; returns (dev_idx, extra_settings).

        On Linux, prefers virtual/null-sink monitors over hardware monitors to
        avoid feedback when the app's output is on the same physical device.
        """
        devs = sd.query_devices()
        if platform.system() == "Linux":
            # Pass 1: prefer monitors of virtual/null sinks (no feedback risk)
            for i, d in enumerate(devs):
                name = d["name"].lower()
                if d["max_input_channels"] > 0 and "monitor" in name:
                    if any(k in name for k in ("null", "loopback", "audioeq", "virtual")):
                        return i, None
            # Pass 2: fall back to any monitor (hardware — feedback warning applies)
            for i, d in enumerate(devs):
                if "monitor" in d["name"].lower() and d["max_input_channels"] > 0:
                    return i, "hardware_monitor_warning"
        elif platform.system() == "Windows":
            hostapis = sd.query_hostapis()
            wasapi_i = next(
                (i for i, a in enumerate(hostapis) if "WASAPI" in a["name"]), None
            )
            WasapiSettings = getattr(sd, "WasapiSettings", None)
            if wasapi_i is not None and WasapiSettings is not None:
                for i, d in enumerate(devs):
                    if d["hostapi"] == wasapi_i and d["max_output_channels"] > 0:
                        return i, WasapiSettings(loopback=True)
        return None, None

    # ------------------------------------------------------------------
    # Audio processing
    # ------------------------------------------------------------------

    def _apply_eq(self, audio: np.ndarray) -> np.ndarray:
        out = audio.copy()
        for i in range(len(self.bands)):
            sos = self._sos[i]
            zi = self._zi[i]
            if sos is None or zi is None:
                continue
            for ch in range(min(self.channels, out.shape[1])):
                out[:, ch], new_zi = sp.sosfilt(sos, out[:, ch], zi=zi[:, :, ch])
                zi[:, :, ch] = new_zi
        return out

    def _apply_crossfeed(self, audio: np.ndarray) -> np.ndarray:
        """BS2B-style crossfeed for headphone virtualisation."""
        if self._cf_sos is None or audio.shape[1] < 2:
            return audio

        strength = 0.42
        scale = 1.0 / (1.0 + strength)  # keep output level constant
        delay_n = self._cf_delay.shape[0]

        # Low-pass filter both channels (stateful across blocks)
        lp = []
        for ch in range(2):
            filtered, new_zi = sp.sosfilt(
                self._cf_sos, audio[:, ch], zi=self._cf_zi[:, :, ch]
            )
            self._cf_zi[:, :, ch] = new_zi
            lp.append(filtered)

        # Delay the crossfeed signal using the persistent tail buffer
        # so there are no discontinuities at block boundaries
        r_delayed = np.concatenate([self._cf_delay[:, 1], lp[1]])[:len(lp[1])]
        l_delayed = np.concatenate([self._cf_delay[:, 0], lp[0]])[:len(lp[0])]

        # Save tail for next block
        self._cf_delay[:, 0] = lp[0][-delay_n:]
        self._cf_delay[:, 1] = lp[1][-delay_n:]

        out = audio.copy()
        out[:, 0] = (audio[:, 0] + strength * r_delayed) * scale
        out[:, 1] = (audio[:, 1] + strength * l_delayed) * scale
        return out

    def _callback(self, indata, outdata, frames, time_info, status):
        """Duplex callback — zero timing jitter, preferred path."""
        audio = indata.copy()
        with self._lock:
            eq_on = self.eq_enabled
            surround = self.surround_mode
        if eq_on:
            audio = self._apply_eq(audio)
        if surround == "headphones":
            audio = self._apply_crossfeed(audio)
        audio = self.hrtf.process(audio)
        audio = self.voice_boost.process(audio)
        mono = audio[:, 0] if audio.shape[1] == 1 else (audio[:, 0] + audio[:, 1]) * 0.5
        self._waveform.extend(mono.tolist())
        self._rms_l = float(np.sqrt(np.mean(audio[:, 0] ** 2)))
        self._rms_r = float(np.sqrt(np.mean(audio[:, -1] ** 2)))
        outdata[:] = audio

    def _in_callback(self, indata, frames, time_info, status):
        """Separate-stream input callback (fallback path)."""
        audio = indata.copy()
        with self._lock:
            eq_on = self.eq_enabled
            surround = self.surround_mode
        if eq_on:
            audio = self._apply_eq(audio)
        if surround == "headphones":
            audio = self._apply_crossfeed(audio)
        audio = self.hrtf.process(audio)
        audio = self.voice_boost.process(audio)
        mono = audio[:, 0] if audio.shape[1] == 1 else (audio[:, 0] + audio[:, 1]) * 0.5
        self._waveform.extend(mono.tolist())
        self._rms_l = float(np.sqrt(np.mean(audio[:, 0] ** 2)))
        self._rms_r = float(np.sqrt(np.mean(audio[:, -1] ** 2)))
        try:
            self._audio_queue.put_nowait(audio)
        except queue.Full:
            # Drop oldest frame to stay low-latency rather than drifting further
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(audio)
            except queue.Empty:
                pass

    def _out_callback(self, outdata, frames, time_info, status):
        """Separate-stream output callback (fallback path)."""
        try:
            data = self._audio_queue.get_nowait()
            n = min(len(data), frames)
            outdata[:n] = data[:n]
            if n < frames:
                outdata[n:].fill(0)
        except queue.Empty:
            outdata.fill(0)

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------

    def start(self, input_dev=None, output_dev=None, extra_settings=None):
        self.stop()
        try:
            # Auto mode: no manual device chosen → take over system default sink
            if input_dev is None and extra_settings is None:
                # Find the SPECIFIC device index for the real speakers now, before
                # we change the PulseAudio default.  We cannot use sd.default.device
                # because that returns the "default" virtual device (index 12) which
                # dynamically follows whatever PulseAudio's default is — after
                # activate() it would point to audioeq_loopback, not real speakers.
                real_sink_name = self._router.get_real_sink_name()
                devs = sd.query_devices()
                if real_sink_name and output_dev is None:
                    for i, d in enumerate(devs):
                        if (real_sink_name in d["name"]
                                and d["max_output_channels"] > 0
                                and "monitor" not in d["name"].lower()):
                            output_dev = i
                            break

                monitor_name = self._router.activate()
                if monitor_name is None:
                    return "Failed to set up audio routing (is pactl installed?)"

                # Brief wait for PipeWire/PulseAudio to register the new device
                time.sleep(0.4)

                # Find audioeq_loopback.monitor by name
                devs = sd.query_devices()
                for i, d in enumerate(devs):
                    name = d["name"].lower()
                    if "audioeq" in name and d["max_input_channels"] > 0:
                        input_dev = i
                        break

                if input_dev is None:
                    self._router.deactivate()
                    return "AudioEQ monitor source not found in device list"

            if input_dev is not None:
                info = sd.query_devices(input_dev)
                self.fs = int(info.get("default_samplerate", 48000))
                self.channels = min(2, info["max_input_channels"])
            else:
                self.fs = 48000
                self.channels = 2

            self._rebuild_eq_filters()
            self._rebuild_cf_filter()

            common = dict(
                samplerate=self.fs,
                channels=self.channels,
                dtype="float32",
                blocksize=self.block_size,
            )

            # --- Try full-duplex first (same hostAPI → no clock drift) ---
            try:
                kw = dict(**common, callback=self._callback)
                if input_dev is not None or output_dev is not None:
                    kw["device"] = (input_dev, output_dev)
                if extra_settings is not None:
                    kw["extra_settings"] = extra_settings
                self._stream = sd.Stream(**kw)
                self._stream.start()
                self.running = True
                return True
            except sd.PortAudioError:
                pass  # Different hostAPIs — fall through to separate streams

            # --- Fallback: separate streams with queue ---
            self._audio_queue = queue.Queue(maxsize=16)

            in_kw = dict(**common, callback=self._in_callback)
            if input_dev is not None:
                in_kw["device"] = input_dev
            if extra_settings is not None:
                in_kw["extra_settings"] = extra_settings

            out_kw = dict(**common, callback=self._out_callback)
            if output_dev is not None:
                out_kw["device"] = output_dev

            self._in_stream = sd.InputStream(**in_kw)
            self._out_stream = sd.OutputStream(**out_kw)
            self._in_stream.start()
            self._out_stream.start()
            self.running = True
            return True

        except Exception as exc:
            self.running = False
            return str(exc)

    def stop(self):
        for attr in ("_stream", "_in_stream", "_out_stream"):
            s = getattr(self, attr, None)
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._router.deactivate()
        self.running = False

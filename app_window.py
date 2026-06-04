import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QPoint, pyqtSignal, QTimer, QRect
from PyQt6.QtGui import QColor, QIcon, QPixmap, QPainter, QPen, QBrush, QFont
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QRadioButton,
    QButtonGroup, QMessageBox, QFrame, QApplication,
    QSystemTrayIcon, QMenu,
)

from audio_engine import AudioEngine, compute_response

# --------------------------------------------------------------------------
# EQ Widget
# --------------------------------------------------------------------------

FREQ_TICKS = [
    (20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"),
    (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k"),
]
DB_RANGE = 18  # ± dB


class EQWidget(pg.PlotWidget):
    band_changed = pyqtSignal(int, float)

    def __init__(self, engine: AudioEngine, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.bands = engine.bands  # shared reference

        self._dragging: int | None = None
        self._drag_start_y: float = 0.0
        self._drag_start_gain: float = 0.0

        self._setup_plot()
        self._update_display()

    def _setup_plot(self):
        self.setBackground("#0d0d1a")
        self.setMouseEnabled(x=False, y=False)
        self.setMenuEnabled(False)

        self.setXRange(np.log10(20), np.log10(20000), padding=0.02)
        self.setYRange(-DB_RANGE, DB_RANGE, padding=0.05)

        # Axis labels
        ax = self.getAxis("bottom")
        ay = self.getAxis("left")
        ax.setLabel("Frequency", units="Hz", color="#888888")
        ay.setLabel("Gain", units="dB", color="#888888")

        ax.setTicks([[(np.log10(f), lbl) for f, lbl in FREQ_TICKS]])
        ay.setTicks([[(v, f"{v:+d}") for v in range(-DB_RANGE, DB_RANGE + 1, 6)]])

        for axis_name in ("bottom", "left"):
            self.getAxis(axis_name).setPen(pg.mkPen("#444466"))
            self.getAxis(axis_name).setTextPen(pg.mkPen("#888888"))

        self.showGrid(x=True, y=True, alpha=0.15)

        # 0 dB reference line
        self.addLine(
            y=0,
            pen=pg.mkPen("#445566", width=1, style=Qt.PenStyle.DashLine),
        )

        # Frequency response curve
        self._curve = self.plot(pen=pg.mkPen("#00d4ff", width=2.5))

        # Band control nodes
        self._nodes = self.plot(
            pen=None,
            symbol="o",
            symbolSize=13,
            symbolBrush=pg.mkBrush("#ff6b35"),
            symbolPen=pg.mkPen("#ffffff", width=1.5),
        )

    def _update_display(self):
        fs = self.engine.fs if self.engine.fs else 48000
        freqs, gains = compute_response(self.bands, fs)
        self._curve.setData(np.log10(freqs), gains)

        xs = np.array([np.log10(b["freq"]) for b in self.bands])
        ys = np.array([b["gain"] for b in self.bands])
        self._nodes.setData(xs, ys)

    def _scene_to_data(self, pos_f):
        """Convert widget-local QPointF to data (x, y) coordinates."""
        scene_pos = self.mapToScene(QPoint(int(pos_f.x()), int(pos_f.y())))
        vp = self.plotItem.vb.mapSceneToView(scene_pos)
        return vp.x(), vp.y()

    def _nearest_band(self, dx, dy):
        """Return index of the band node nearest to (dx, dy) in data coords, or None."""
        x_span = np.log10(20000) - np.log10(20)
        y_span = DB_RANGE * 2
        for i, band in enumerate(self.bands):
            bx = np.log10(band["freq"])
            by = band["gain"]
            if (
                abs(dx - bx) / x_span < 0.04
                and abs(dy - by) / y_span < 0.08
            ):
                return i
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            dx, dy = self._scene_to_data(event.position())
            idx = self._nearest_band(dx, dy)
            if idx is not None:
                self._dragging = idx
                self._drag_start_y = dy
                self._drag_start_gain = self.bands[idx]["gain"]
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging is not None:
            _, dy = self._scene_to_data(event.position())
            new_gain = float(
                np.clip(
                    self._drag_start_gain + (dy - self._drag_start_y),
                    -DB_RANGE,
                    DB_RANGE,
                )
            )
            self.bands[self._dragging]["gain"] = new_gain
            self._update_display()
            self.band_changed.emit(self._dragging, new_gain)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging is not None:
            self._dragging = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def reset_all(self):
        for i, band in enumerate(self.bands):
            band["gain"] = 0.0
            self.band_changed.emit(i, 0.0)
        self._update_display()


# --------------------------------------------------------------------------
# Waveform + Spectrum Widget
# --------------------------------------------------------------------------

class LoudnessMeter(QWidget):
    DB_MIN = -60.0
    DB_MAX = 0.0
    HOLD_FRAMES = 45   # ~1.5 s at 30 fps
    DECAY = 0.7        # dB per frame after hold expires

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(72)
        self._rms  = [self.DB_MIN, self.DB_MIN]
        self._peak = [self.DB_MIN, self.DB_MIN]
        self._hold = [0, 0]

    def update_levels(self, db_l: float, db_r: float):
        for ch, db in enumerate([db_l, db_r]):
            self._rms[ch] = max(self.DB_MIN, min(self.DB_MAX, db))
            if db >= self._peak[ch]:
                self._peak[ch] = db
                self._hold[ch] = self.HOLD_FRAMES
            else:
                if self._hold[ch] > 0:
                    self._hold[ch] -= 1
                else:
                    self._peak[ch] = max(self.DB_MIN, self._peak[ch] - self.DECAY)
        self.update()

    def _x(self, db: float, bar_w: int) -> int:
        t = (db - self.DB_MIN) / (self.DB_MAX - self.DB_MIN)
        return int(np.clip(t, 0, 1) * bar_w)

    def _color(self, db: float) -> QColor:
        if db <= -18:
            return QColor("#00cc66")
        if db <= -6:
            t = (db + 18) / 12.0
            return QColor(int(t * 255), 204, 80)
        t = (db + 6) / 6.0
        return QColor(255, int((1 - t) * 180), 0)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()

        LABEL_W = 18
        SCALE_H = 18
        bar_w   = w - LABEL_W - 6
        bar_h   = (h - SCALE_H - 10) // 2

        p.fillRect(0, 0, w, h, QColor("#0d0d1a"))

        font = QFont("monospace", 7)
        p.setFont(font)

        for ch in range(2):
            y = 4 + ch * (bar_h + 5)

            # Channel label
            p.setPen(QColor("#888888"))
            p.drawText(QRect(0, y, LABEL_W - 2, bar_h),
                       Qt.AlignmentFlag.AlignCenter, "L" if ch == 0 else "R")

            bx = LABEL_W

            # Track background
            p.fillRect(bx, y, bar_w, bar_h, QColor("#111122"))

            # Segmented level bar
            level_x = self._x(self._rms[ch], bar_w)
            seg, gap = 4, 1
            sx = 0
            while sx < level_x:
                seg_db = self.DB_MIN + (sx / bar_w) * (self.DB_MAX - self.DB_MIN)
                p.fillRect(bx + sx, y + 1, min(seg, level_x - sx), bar_h - 2,
                           self._color(seg_db))
                sx += seg + gap

            # Peak hold tick
            px = self._x(self._peak[ch], bar_w)
            p.fillRect(bx + px, y, 2, bar_h, self._color(self._peak[ch]))

            # dB readout
            p.setPen(QColor("#aaaacc"))
            p.drawText(QRect(bx + bar_w + 2, y, 38, bar_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       f"{self._rms[ch]:.1f}")

        # Scale ticks
        p.setPen(QColor("#444466"))
        scale_y = h - SCALE_H + 2
        for db in [-60, -48, -36, -24, -18, -12, -6, -3, 0]:
            tx = LABEL_W + self._x(db, bar_w)
            p.drawLine(tx, scale_y, tx, scale_y + 4)
            lbl = "0" if db == 0 else str(db)
            p.drawText(QRect(tx - 12, scale_y + 4, 24, 10),
                       Qt.AlignmentFlag.AlignCenter, lbl)
        p.end()


class WaveformWidget(QWidget):
    def __init__(self, engine: AudioEngine, parent=None):
        super().__init__(parent)
        self.engine = engine
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Waveform (time domain)
        self.wave_plot = pg.PlotWidget()
        self._configure_plot(self.wave_plot, yrange=(-1.2, 1.2), hide_bottom=True)
        self.wave_plot.getAxis("left").setLabel("Level", color="#888888")
        self.wave_curve = self.wave_plot.plot(pen=pg.mkPen("#00ff88", width=1))
        layout.addWidget(self.wave_plot, stretch=1)

        # Loudness meter
        self.meter = LoudnessMeter()
        layout.addWidget(self.meter)

        # Spectrum (frequency domain)
        self.spec_plot = pg.PlotWidget()
        self._configure_plot(self.spec_plot, yrange=(-90, 5), hide_bottom=False)
        self.spec_plot.setXRange(np.log10(20), np.log10(20000), padding=0.02)
        ax = self.spec_plot.getAxis("bottom")
        ax.setTicks([[(np.log10(f), lbl) for f, lbl in FREQ_TICKS]])
        ax.setLabel("Frequency", units="Hz", color="#888888")
        self.spec_plot.getAxis("left").setLabel("dB", color="#888888")
        self.spec_curve = self.spec_plot.plot(
            pen=pg.mkPen((123, 47, 255), width=1.5),
            fillLevel=-90,
            brush=pg.mkBrush((123, 47, 255, 55)),
        )

        # Average dB line (horizontal)
        self._avg_line = pg.InfiniteLine(
            angle=0, movable=False,
            pen=pg.mkPen("#ffaa00", width=1, style=Qt.PenStyle.DashLine),
        )
        self.spec_plot.addItem(self._avg_line)

        # Spectral centroid line (vertical)
        self._centroid_line = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen("#00d4ff", width=1, style=Qt.PenStyle.DashLine),
        )
        self.spec_plot.addItem(self._centroid_line)

        # Readout label
        self._stats_label = QLabel("Avg: —   Center: —")
        self._stats_label.setStyleSheet(
            "color:#888888; font-size:10px; padding:0 4px;"
        )
        layout.addWidget(self._stats_label)

        layout.addWidget(self.spec_plot, stretch=1)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def _configure_plot(self, pw: pg.PlotWidget, yrange, hide_bottom):
        pw.setBackground("#0d0d1a")
        pw.setMouseEnabled(x=False, y=False)
        pw.setMenuEnabled(False)
        pw.setYRange(*yrange, padding=0)
        pw.showGrid(x=False, y=True, alpha=0.12)
        for axis_name in ("bottom", "left"):
            pw.getAxis(axis_name).setPen(pg.mkPen("#444466"))
            pw.getAxis(axis_name).setTextPen(pg.mkPen("#888888"))
        if hide_bottom:
            pw.hideAxis("bottom")

    def _refresh(self):
        if not self.engine.running:
            return
        data = self.engine.get_waveform(2048)
        self.wave_curve.setData(data)

        n = len(data)
        window = np.hanning(n)
        fft = np.fft.rfft(data * window)
        freqs = np.fft.rfftfreq(n, 1.0 / self.engine.fs)
        mask = (freqs >= 20) & (freqs <= 20000)
        f_plot = freqs[mask]
        linear = np.abs(fft[mask])
        mag = np.clip(20 * np.log10(linear / (n * 0.5) + 1e-12), -90, 5)

        # Loudness meter
        db_l, db_r = self.engine.levels_db
        self.meter.update_levels(db_l, db_r)

        if len(f_plot) > 1:
            self.spec_curve.setData(np.log10(f_plot), mag)

            # Average dB — mean of bins above the noise floor
            active = mag[mag > -80]
            if len(active):
                avg_db = float(np.mean(active))
                self._avg_line.setPos(avg_db)
                avg_str = f"{avg_db:.1f} dB"
            else:
                avg_str = "—"

            # Spectral centroid — amplitude-weighted average frequency
            total = float(np.sum(linear))
            if total > 1e-12:
                centroid = float(np.sum(f_plot * linear) / total)
                self._centroid_line.setPos(np.log10(centroid))
                centroid_str = (f"{centroid/1000:.2f} kHz"
                                if centroid >= 1000 else f"{centroid:.0f} Hz")
            else:
                centroid_str = "—"

            self._stats_label.setText(
                f"Avg level: {avg_str}   ·   Spectral center: {centroid_str}"
            )

    def stop_timer(self):
        self._timer.stop()


# --------------------------------------------------------------------------
# Band gain label strip
# --------------------------------------------------------------------------

class BandStrip(QWidget):
    def __init__(self, bands, parent=None):
        super().__init__(parent)
        self.bands = bands
        hbox = QHBoxLayout(self)
        hbox.setContentsMargins(4, 0, 4, 0)
        hbox.setSpacing(0)
        self._labels: list[QLabel] = []

        for band in bands:
            f = band["freq"]
            freq_str = f"{f // 1000}k" if f >= 1000 else str(f)
            col = QVBoxLayout()
            col.setSpacing(1)
            gl = QLabel("0.0")
            gl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            gl.setStyleSheet("color: #ff6b35; font-size: 10px;")
            fl = QLabel(freq_str)
            fl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fl.setStyleSheet("color: #555577; font-size: 9px;")
            col.addWidget(gl)
            col.addWidget(fl)
            hbox.addLayout(col)
            hbox.addStretch(1)
            self._labels.append(gl)

    def update_band(self, idx: int, gain: float):
        self._labels[idx].setText(f"{gain:+.1f}")

    def reset_all(self):
        for lbl in self._labels:
            lbl.setText("0.0")


# --------------------------------------------------------------------------
# Main Window
# --------------------------------------------------------------------------

PRESETS = {
    "Flat":         [0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    "Bass Boost":   [8,  6,  4,  2,  0,  0,  0,  0,  0,  0],
    "Treble Boost": [0,  0,  0,  0,  0,  0,  2,  4,  6,  8],
    "V-Shape":      [8,  5,  2,  0, -3, -3,  0,  2,  5,  8],
    "Classical":    [0,  0,  0,  0,  0,  0, -2, -3, -3, -5],
    "Pop":          [-1, 2,  4,  4,  1, -1,  2,  4,  4,  3],
    "Rock":         [4,  3,  2,  0, -1,  0,  2,  3,  3,  4],
    "Vocal":        [-2,-1,  0,  2,  4,  4,  3,  1,  0, -1],
}


def _make_icon(size: int = 64) -> QIcon:
    """Draw a simple EQ bars icon programmatically."""
    px = QPixmap(size, size)
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QBrush(QColor("#0d0d1a")))
    p.setPen(QPen(QColor("#00d4ff"), 2))
    p.drawRoundedRect(2, 2, size - 4, size - 4, 10, 10)
    heights = [0.45, 0.75, 0.95, 0.60, 0.80, 0.40]
    n = len(heights)
    bar_w = max(4, (size - 18) // (n * 2 - 1))
    gap = bar_w
    total = n * bar_w + (n - 1) * gap
    x0 = (size - total) // 2
    max_h = size - 22
    p.setPen(Qt.PenStyle.NoPen)
    for i, h in enumerate(heights):
        bh = max(2, int(h * max_h))
        x = x0 + i * (bar_w + gap)
        y = size - 10 - bh
        p.setBrush(QBrush(QColor("#00d4ff") if i % 2 == 0 else QColor("#ff6b35")))
        p.drawRoundedRect(x, y, bar_w, bh, 2, 2)
    p.end()
    return QIcon(px)


class MainWindow(QMainWindow):
    SETTINGS_PATH = "/home/david/audio_eq_app/settings.json"

    def __init__(self):
        super().__init__()
        self.engine = AudioEngine()
        self._extra_settings = None
        self._app_icon = _make_icon()
        self.setWindowIcon(self._app_icon)
        self._setup_ui()
        self._apply_stylesheet()
        self._populate_devices()
        self._setup_tray()

        # Debounce save timer
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._save_settings)

        self._load_settings()

        # Voice indicator refresh (~20 fps)
        self._voice_timer = QTimer(self)
        self._voice_timer.setInterval(50)
        self._voice_timer.timeout.connect(self._update_voice_indicator)
        self._voice_timer.start()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self):
        self.setWindowTitle("AudioEQ — EQ & Surround Sound")
        self.setMinimumSize(1020, 780)

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)
        vbox.setContentsMargins(14, 10, 14, 10)
        vbox.setSpacing(8)

        vbox.addWidget(self._build_top_bar())
        vbox.addWidget(self._build_eq_section())
        vbox.addWidget(self._build_band_strip())
        vbox.addWidget(self._build_waveform_section())
        vbox.addWidget(self._build_bottom_bar())

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)

        title = QLabel("◈  AUDIO EQ")
        title.setStyleSheet(
            "color:#00d4ff; font-size:20px; font-weight:700; letter-spacing:2px;"
        )
        h.addWidget(title)
        h.addSpacing(16)

        h.addWidget(self._sep())

        h.addWidget(QLabel("Source:"))
        self.input_combo = QComboBox()
        self.input_combo.setMinimumWidth(240)
        h.addWidget(self.input_combo)

        h.addWidget(QLabel("Output:"))
        self.output_combo = QComboBox()
        self.output_combo.setMinimumWidth(180)
        h.addWidget(self.output_combo)

        h.addStretch()

        self.power_btn = QPushButton("▶  START")
        self.power_btn.setCheckable(True)
        self.power_btn.setObjectName("powerBtn")
        self.power_btn.clicked.connect(self._toggle_power)
        h.addWidget(self.power_btn)

        return bar

    def _build_eq_section(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("panelFrame")
        v = QVBoxLayout(frame)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(0)

        label_row = QHBoxLayout()
        lbl = QLabel("EQUALIZER")
        lbl.setStyleSheet("color:#00d4ff; font-size:11px; font-weight:600; letter-spacing:1px;")
        label_row.addWidget(lbl)
        label_row.addStretch()

        self.eq_on_btn = QPushButton("EQ ON")
        self.eq_on_btn.setCheckable(True)
        self.eq_on_btn.setChecked(True)
        self.eq_on_btn.clicked.connect(self._toggle_eq)
        label_row.addWidget(self.eq_on_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset_eq)
        label_row.addWidget(reset_btn)

        v.addLayout(label_row)

        self.eq_widget = EQWidget(self.engine)
        self.eq_widget.band_changed.connect(self._on_band_changed)
        self.eq_widget.setMinimumHeight(300)
        v.addWidget(self.eq_widget)
        return frame

    def _build_band_strip(self) -> QWidget:
        self.band_strip = BandStrip(self.engine.bands)
        return self.band_strip

    def _build_waveform_section(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("panelFrame")
        v = QVBoxLayout(frame)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(0)

        lbl = QLabel("WAVEFORM  /  SPECTRUM")
        lbl.setStyleSheet("color:#00ff88; font-size:11px; font-weight:600; letter-spacing:1px;")
        v.addWidget(lbl)

        self.waveform_widget = WaveformWidget(self.engine)
        self.waveform_widget.setMinimumHeight(220)
        v.addWidget(self.waveform_widget)
        return frame

    def _build_bottom_bar(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(12)

        # Surround
        surround_lbl = QLabel("SURROUND:")
        surround_lbl.setStyleSheet("color:#888888; font-size:10px; font-weight:600;")
        h.addWidget(surround_lbl)

        self.surround_combo = QComboBox()
        self.surround_combo.setMinimumWidth(200)
        self.surround_combo.addItems([
            "Off",
            "Crossfeed  (BS2B)",
            "HRTF – Stereo  (±30°)",
            "HRTF – Wide  (±60°)",
            "HRTF – Surround  (4-point)",
        ])
        self.surround_combo.currentIndexChanged.connect(self._set_surround)
        h.addWidget(self.surround_combo)

        self._subject_lbl = QLabel("Subject:")
        self._subject_lbl.setStyleSheet("color:#888888; font-size:10px; font-weight:600;")
        self._subject_lbl.setEnabled(False)
        h.addWidget(self._subject_lbl)

        self.subject_combo = QComboBox()
        self.subject_combo.setMinimumWidth(120)
        self.subject_combo.setEnabled(False)
        self._populate_hrtf_subjects()
        self.subject_combo.currentIndexChanged.connect(self._set_hrtf_subject)
        h.addWidget(self.subject_combo)

        h.addWidget(self._sep())

        # Voice boost
        self.voice_btn = QPushButton("Voice Boost")
        self.voice_btn.setCheckable(True)
        self.voice_btn.setToolTip(
            "Automatically boosts voice/dialogue when speech is detected")
        self.voice_btn.toggled.connect(self._toggle_voice_boost)
        h.addWidget(self.voice_btn)

        self.voice_indicator = QLabel("●")
        self.voice_indicator.setToolTip("Voice detection level")
        self.voice_indicator.setStyleSheet("color:#1a1a3a; font-size:16px;")
        h.addWidget(self.voice_indicator)

        h.addWidget(self._sep())

        # Presets
        preset_lbl = QLabel("PRESET:")
        preset_lbl.setStyleSheet("color:#888888; font-size:10px; font-weight:600;")
        h.addWidget(preset_lbl)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        h.addWidget(self.preset_combo)

        h.addStretch()

        self.status_lbl = QLabel("●  Stopped")
        self.status_lbl.setStyleSheet("color:#555577; font-size:11px;")
        h.addWidget(self.status_lbl)

        return bar

    def _sep(self):
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color:#333355;")
        return sep

    # ------------------------------------------------------------------
    # System tray
    # ------------------------------------------------------------------

    def _setup_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        self.tray = QSystemTrayIcon(self._app_icon, self)
        self.tray.setToolTip("AudioEQ — Stopped")

        menu = QMenu()
        menu.setStyleSheet(
            "QMenu { background:#14142a; color:#d0d0e0; border:1px solid #2a2a4a; }"
            "QMenu::item:selected { background:#1e1e3e; }"
        )

        self._tray_status_action = menu.addAction("●  Stopped")
        self._tray_status_action.setEnabled(False)
        menu.addSeparator()

        show_action = menu.addAction("Show / Hide window")
        show_action.triggered.connect(self._tray_toggle_window)

        self._tray_startstop_action = menu.addAction("▶  Start")
        self._tray_startstop_action.triggered.connect(self._tray_toggle_power)

        reset_action = menu.addAction("Reset audio routing")
        reset_action.triggered.connect(self._reset_audio_routing)

        menu.addSeparator()
        quit_action = menu.addAction("Quit")
        quit_action.triggered.connect(self._quit_app)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()

    def _tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._tray_toggle_window()

    def _tray_toggle_window(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()
            self.activateWindow()

    def _tray_toggle_power(self):
        # Mirror the power button
        self.power_btn.setChecked(not self.power_btn.isChecked())
        self._toggle_power(self.power_btn.isChecked())

    def _update_tray_status(self, running: bool):
        if not hasattr(self, "tray"):
            return
        if running:
            self._tray_status_action.setText("●  Running")
            self._tray_startstop_action.setText("■  Stop")
            self.tray.setToolTip("AudioEQ — Running")
        else:
            self._tray_status_action.setText("●  Stopped")
            self._tray_startstop_action.setText("▶  Start")
            self.tray.setToolTip("AudioEQ — Stopped")

    def _reset_audio_routing(self):
        """Emergency: stop processing, restore routing, unmute real speakers."""
        import subprocess
        self.engine.stop()
        self.power_btn.setChecked(False)
        self.power_btn.setText("▶  START")

        real = self.engine._router.get_real_sink_name()
        if real:
            # Move every stream back and unmute
            r = subprocess.run(["pactl", "list", "short", "sink-inputs"],
                               capture_output=True, text=True)
            for line in r.stdout.splitlines():
                parts = line.split()
                if parts:
                    subprocess.run(["pactl", "move-sink-input", parts[0], real],
                                   capture_output=True)
            subprocess.run(["pactl", "set-default-sink", real], capture_output=True)
            subprocess.run(["pactl", "set-sink-mute",   real, "0"], capture_output=True)
            subprocess.run(["pactl", "set-sink-volume", real, "65536"], capture_output=True)
            self.status_lbl.setText(f"↺  Routing reset → {real.split('.')[-1]}")
            self.status_lbl.setStyleSheet("color:#00d4ff; font-size:11px;")
        else:
            self.status_lbl.setText("↺  Could not find output sink")
            self.status_lbl.setStyleSheet("color:#ffaa00; font-size:11px;")

    def _quit_app(self):
        self._save_settings()
        self.engine.stop()
        self.waveform_widget.stop_timer()
        QApplication.quit()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _load_settings(self):
        import json, os
        if not os.path.exists(self.SETTINGS_PATH):
            return
        try:
            with open(self.SETTINGS_PATH) as f:
                s = json.load(f)
        except Exception:
            return

        # EQ bands
        for i, gain in enumerate(s.get("eq_bands", [])):
            if i < len(self.engine.bands):
                self.engine.bands[i]["gain"] = float(gain)
                self.engine.set_band_gain(i, float(gain))
                self.band_strip.update_band(i, float(gain))
        self.eq_widget._update_display()

        # EQ on/off
        eq_on = s.get("eq_enabled", True)
        self.engine.eq_enabled = eq_on
        self.eq_on_btn.setChecked(eq_on)
        self.eq_on_btn.setText("EQ ON" if eq_on else "EQ OFF")

        # Surround mode
        idx = s.get("surround_idx", 0)
        self.surround_combo.blockSignals(True)
        self.surround_combo.setCurrentIndex(idx)
        self.surround_combo.blockSignals(False)
        self._set_surround(idx)

        # Preset label (visual only — gains already restored above)
        preset = s.get("preset", "Flat")
        idx = self.preset_combo.findText(preset)
        if idx >= 0:
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(idx)
            self.preset_combo.blockSignals(False)

        # Voice boost
        vb = s.get("voice_boost", False)
        self.engine.voice_boost.enabled = vb
        self.voice_btn.setChecked(vb)

        # HRTF subject
        subj_file = s.get("hrtf_subject", "")
        if subj_file:
            if subj_file == "__analytical__":
                # Find the analytical entry (data=None, name contains Brown-Duda)
                idx = next((i for i in range(self.subject_combo.count())
                            if self.subject_combo.itemData(i) is None
                            and "Brown" in self.subject_combo.itemText(i)), -1)
            else:
                import os
                idx = self.subject_combo.findData(subj_file, role=Qt.ItemDataRole.UserRole)
                if idx < 0:  # stored full path moved — match by basename
                    for i in range(self.subject_combo.count()):
                        d = self.subject_combo.itemData(i)
                        if d and os.path.basename(d) == os.path.basename(subj_file):
                            idx = i
                            break
            if idx >= 0:
                self.subject_combo.blockSignals(True)
                self.subject_combo.setCurrentIndex(idx)
                self.subject_combo.blockSignals(False)
                self.engine.hrtf.set_subject(self.subject_combo.itemData(idx))

        # Devices (match by name)
        for combo, key in [(self.input_combo, "input_device"),
                           (self.output_combo, "output_device")]:
            name = s.get(key, "")
            idx = combo.findText(name)
            if idx >= 0:
                combo.setCurrentIndex(idx)

    def _save_settings(self):
        import json
        s = {
            "eq_bands":      [b["gain"] for b in self.engine.bands],
            "eq_enabled":    self.engine.eq_enabled,
            "surround_idx":  self.surround_combo.currentIndex(),
            "voice_boost":   self.engine.voice_boost.enabled,
            "preset":        self.preset_combo.currentText(),
            "input_device":  self.input_combo.currentText(),
            "output_device": self.output_combo.currentText(),
            "hrtf_subject":  self.subject_combo.currentData() or "__analytical__",
        }
        try:
            with open(self.SETTINGS_PATH, "w") as f:
                json.dump(s, f, indent=2)
        except Exception:
            pass

    def _schedule_save(self):
        self._save_timer.start()  # restarts the timer if already running

    def _populate_devices(self):
        inputs, outputs = self.engine.list_devices()
        self.input_combo.clear()
        self.output_combo.clear()
        self.input_combo.addItem("All system audio  (Auto)", None)
        self.output_combo.addItem("Default", None)
        for i, name in inputs:
            self.input_combo.addItem(name[:46], i)
        for i, name in outputs:
            self.output_combo.addItem(name[:46], i)
        self.input_combo.currentIndexChanged.connect(self._schedule_save)
        self.output_combo.currentIndexChanged.connect(self._schedule_save)

    def _toggle_power(self, checked: bool):
        if checked:
            in_dev = self.input_combo.currentData()   # None = Auto mode
            out_dev = self.output_combo.currentData()
            extra = self._extra_settings if in_dev is not None else None
            result = self.engine.start(in_dev, out_dev, extra)
            if result is True:
                self.power_btn.setText("■  STOP")
                src = "all system audio" if in_dev is None else self.input_combo.currentText()
                self.status_lbl.setText(f"●  Running  {self.engine.fs // 1000}kHz  —  {src}")
                self.status_lbl.setStyleSheet("color:#00ff88; font-size:11px;")
                self._update_tray_status(True)
            else:
                self.power_btn.setChecked(False)
                self.status_lbl.setText(f"✖  {result}")
                self.status_lbl.setStyleSheet("color:#ff4455; font-size:11px;")
                self._update_tray_status(False)
        else:
            self.engine.stop()
            self.power_btn.setText("▶  START")
            self.status_lbl.setText("●  Stopped")
            self.status_lbl.setStyleSheet("color:#555577; font-size:11px;")
            self._update_tray_status(False)

    def _on_band_changed(self, idx: int, gain: float):
        self.engine.set_band_gain(idx, gain)
        self.band_strip.update_band(idx, gain)
        self._schedule_save()

    def _toggle_eq(self, checked: bool):
        self.engine.eq_enabled = checked
        self.eq_on_btn.setText("EQ ON" if checked else "EQ OFF")
        self._schedule_save()

    def _reset_eq(self):
        self.eq_widget.reset_all()
        self.band_strip.reset_all()
        self._schedule_save()

    def _toggle_voice_boost(self, checked: bool):
        self.engine.voice_boost.enabled = checked
        self._schedule_save()

    def _update_voice_indicator(self):
        if not self.engine.running or not self.engine.voice_boost.enabled:
            self.voice_indicator.setStyleSheet("color:#1a1a3a; font-size:16px;")
            return
        score = self.engine.voice_boost.score
        # Interpolate dark → cyan as score goes 0 → 1
        r = int(0   + score * 0)
        g = int(50  + score * 205)
        b = int(80  + score * 175)
        self.voice_indicator.setStyleSheet(
            f"color: rgb({r},{g},{b}); font-size:16px;")

    def _populate_hrtf_subjects(self):
        from audio_engine import HRTFRenderer
        self.subject_combo.blockSignals(True)
        self.subject_combo.clear()
        subjects = HRTFRenderer.available_subjects()
        if not subjects:
            self.subject_combo.addItem("None  (run setup_hrtf.py)", None)
        else:
            for name, path in subjects:
                self.subject_combo.addItem(name, path)
        self.subject_combo.blockSignals(False)

    def _set_hrtf_subject(self, idx: int):
        path = self.subject_combo.itemData(idx)
        self.engine.hrtf.set_subject(path)
        self._schedule_save()

    def _set_surround(self, index: int):
        modes = ["off", "headphones", "stereo", "wide", "surround"]
        mode = modes[index] if index < len(modes) else "off"
        hrtf_active = mode in ("stereo", "wide", "surround")
        self._subject_lbl.setEnabled(hrtf_active)
        self.subject_combo.setEnabled(hrtf_active)
        if mode in ("off", "headphones"):
            self.engine.surround_mode = mode
            self.engine.hrtf.set_mode("off")
        else:
            self.engine.surround_mode = "off"
            self.engine.hrtf.set_mode(mode)
        self._schedule_save()

    def _apply_preset(self, name: str):
        gains = PRESETS.get(name, [0.0] * 10)
        for i, gain in enumerate(gains):
            self.engine.bands[i]["gain"] = float(gain)
            self.engine.set_band_gain(i, float(gain))
            self.band_strip.update_band(i, float(gain))
        self.eq_widget._update_display()
        self._schedule_save()

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------

    def _apply_stylesheet(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #0d0d1a;
                color: #d0d0e0;
                font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
                font-size: 12px;
            }
            QFrame#panelFrame {
                background: #10101f;
                border: 1px solid #1e1e3a;
                border-radius: 6px;
            }
            QLabel { color: #d0d0e0; }
            QPushButton {
                background: #14142a;
                color: #c0c0d8;
                border: 1px solid #2a2a4a;
                border-radius: 4px;
                padding: 4px 14px;
            }
            QPushButton:hover {
                background: #1e1e3e;
                border-color: #00d4ff;
                color: #ffffff;
            }
            QPushButton:checked {
                background: #002244;
                border-color: #00ff88;
                color: #00ff88;
            }
            QPushButton#powerBtn {
                font-size: 13px;
                font-weight: 700;
                padding: 6px 20px;
                border-color: #445566;
            }
            QPushButton#powerBtn:checked {
                background: #1a0022;
                border-color: #ff4455;
                color: #ff4455;
            }
            QComboBox {
                background: #14142a;
                color: #c0c0d8;
                border: 1px solid #2a2a4a;
                border-radius: 4px;
                padding: 3px 8px;
            }
            QComboBox:hover { border-color: #00d4ff; }
            QComboBox::drop-down { border: none; width: 16px; }
            QComboBox QAbstractItemView {
                background: #14142a;
                color: #c0c0d8;
                selection-background-color: #1e1e3e;
            }
            QRadioButton { color: #c0c0d8; spacing: 6px; }
            QRadioButton::indicator {
                width: 12px; height: 12px;
                border-radius: 6px;
                border: 1px solid #445566;
                background: #0d0d1a;
            }
            QRadioButton::indicator:checked {
                background: #00d4ff;
                border-color: #00d4ff;
            }
            """
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        if hasattr(self, "tray") and self.tray.isVisible():
            event.ignore()
            self.hide()
            self.tray.showMessage(
                "AudioEQ",
                "Still running in the background.\nRight-click the tray icon to quit.",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
        else:
            self._quit_app()

import os
import sys
import subprocess

# Run under XWayland so wmctrl can control the window reliably.
# On a Wayland session, native Wayland focus-stealing prevention blocks
# activateWindow() — XWayland sidesteps this via wmctrl.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtNetwork import QLocalServer, QLocalSocket
from app_window import MainWindow

SOCKET_NAME = "audioeq-single-instance"


def _force_focus(window):
    """Bring window to front via Qt + wmctrl (finds window by our PID)."""
    window.show()
    state = window.windowState()
    state &= ~Qt.WindowState.WindowMinimized
    state |= Qt.WindowState.WindowActive
    window.setWindowState(state)
    window.raise_()
    window.activateWindow()
    if window.windowHandle():
        window.windowHandle().requestActivate()

    # Find our window ID by PID and activate it with wmctrl
    pid = str(os.getpid())
    try:
        lines = subprocess.check_output(
            ["wmctrl", "-lp"], text=True, timeout=2
        ).splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) >= 3 and parts[2] == pid:
                subprocess.Popen(["wmctrl", "-ia", parts[0]])
                return
        # Fallback: match by title substring
        subprocess.Popen(["wmctrl", "-a", "AudioEQ"])
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        pass


def _try_raise_existing() -> bool:
    """If another instance is running, tell it to show and return True."""
    sock = QLocalSocket()
    sock.connectToServer(SOCKET_NAME)
    if sock.waitForConnected(500):
        sock.write(b"raise")
        sock.waitForBytesWritten(500)
        sock.disconnectFromServer()
        return True
    return False


def _setup_server(window: MainWindow) -> QLocalServer:
    """Listen for 'raise' messages from future instances."""
    QLocalServer.removeServer(SOCKET_NAME)
    server = QLocalServer()
    server.listen(SOCKET_NAME)

    def _on_connection():
        conn = server.nextPendingConnection()
        if conn and conn.waitForReadyRead(300):
            if b"raise" in bytes(conn.readAll()):
                _force_focus(window)
        if conn:
            conn.disconnectFromServer()

    server.newConnection.connect(_on_connection)
    return server


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("AudioEQ")
    app.setOrganizationName("AudioEQ")
    app.setQuitOnLastWindowClosed(False)

    if _try_raise_existing():
        sys.exit(0)

    window = MainWindow()
    _server = _setup_server(window)

    if "--minimized" not in sys.argv:
        window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

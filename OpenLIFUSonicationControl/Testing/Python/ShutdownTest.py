"""Run in the Dev Slicer Python console with no equipment connected."""
import threading
import unittest
from unittest.mock import Mock

from OpenLIFUSonicationControl import OpenLIFUSonicationControlLogic


class FakeLogic(OpenLIFUSonicationControlLogic):
    def __init__(self):
        self._signal_lock = threading.RLock()
        self._shutting_down = False
        self.monitoring_timer = Mock()
        self._monitor_thread = Mock()
        self._monitor_thread.is_alive.return_value = False
        self._monitor_loop = Mock()
        self._monitor_loop.is_closed.return_value = False
        self.cur_lifu_interface = Mock()
        self.qt_signals = Mock()


class ShutdownTest(unittest.TestCase):
    def test_late_callbacks(self):
        logic = FakeLogic()
        logic.on_lifu_data_received("test", "before")
        logic.qt_signals.dataReceived.emit.assert_called_once_with("test", "before")
        logic.shutdown()
        logic.shutdown()
        logic.cur_lifu_interface.close.assert_called_once()
        logic.qt_signals.deleteLater.assert_called_once()
        logic.on_lifu_data_received("test", "late")
        logic.on_lifu_device_connected("test", "late")
        logic.on_lifu_device_disconnected("test", "late")
        logic.qt_signals.dataReceived.emit.assert_called_once()
        logic.qt_signals.deviceConnected.emit.assert_not_called()
        logic.qt_signals.deviceDisconnected.emit.assert_not_called()

    def test_slow_worker_keeps_original_loop(self):
        logic = FakeLogic()
        worker = logic._monitor_thread
        loop = logic._monitor_loop
        worker.is_alive.return_value = True
        with self.assertLogs(level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "Mode change cancelled"):
                logic.reinitialize_lifu_interface()
        worker.join.assert_called_once()
        self.assertIs(worker, logic._monitor_thread)
        self.assertIs(loop, logic._monitor_loop)
        loop.close.assert_not_called()
        logic.cur_lifu_interface.close.assert_not_called()

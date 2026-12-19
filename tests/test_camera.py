"""
Тесты для модуля camera.py.
"""

from __future__ import annotations
import pytest
from unittest.mock import patch, MagicMock
import threading
import time


from app.camera import CameraStream, CameraUnavailable


def test_camera_is_stopped_by_default() -> None:
    stream = CameraStream(index=99)

    status = stream.status()
    assert status["running"] is False
    assert status["frame_available"] is False
    assert stream.stop()["running"] is False


def test_snapshot_without_frame_raises() -> None:
    stream = CameraStream(index=99)

    with pytest.raises(CameraUnavailable):
        stream.snapshot()
    with pytest.raises(CameraUnavailable):
        stream.wait_for_frame(timeout=0.01)


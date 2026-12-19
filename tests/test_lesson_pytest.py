"""Занятие 9: фикстуры, параметризация и подмены на реальном API проекта.

Ни один тест не скачивает веса моделей и не открывает настоящую камеру.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from app import config
from app import main as main_module
from app.camera import CameraStream, CameraUnavailable


# --- 1. Простой тест на фикстуре client -------------------------------------
def test_health_returns_ok(client):
    payload = client.get("/api/health").json()

    assert payload["status"] == "ok"        # в проекте "ok", а не "healthy"
    assert payload["app"] == config.APP_NAME
    assert set(payload["models"]) == {"resnet50", "mobilenet_v3"}


# --- 2. Параметризация: поддерживаемые форматы ------------------------------
@pytest.mark.parametrize("name", ["p.png", "p.jpg", "p.jpeg", "p.webp", "p.bmp", "p.gif"])
def test_supported_formats_are_accepted(client, make_image, spy_classify, name):
    make_image(name)

    response = client.post("/api/classify", json={"source": "local", "value": name})

    assert response.status_code == 200
    assert spy_classify[0]["model"] == "resnet50"   # default из Pydantic-схемы


# --- 3. Параметризация: запрещённые расширения -> 400 -----------------------
@pytest.mark.parametrize("name", ["notes.txt", "script.py", "archive.zip"])
def test_unsupported_extension_returns_400(client, image_dir, name):
    (image_dir / name).write_bytes(b"not an image")

    response = client.post("/api/classify", json={"source": "local", "value": name})

    assert response.status_code == 400
    assert "Формат не поддерживается" in response.json()["detail"]


# --- 4. Валидация Pydantic -> 422 -------------------------------------------
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"source": "local"},
        {"source": "ftp", "value": "x.png"},
        {"source": "local", "value": ""},
        {"source": "local", "value": "p.png", "model": "vgg16"},
        {"source": "local", "value": "p.png", "top_k": 0},
        {"source": "local", "value": "p.png", "top_k": 11},
    ],
)
def test_invalid_payload_returns_422(client, body):
    response = client.post("/api/classify", json=body)

    assert response.status_code == 422


# --- 5. Валидные границы доходят до сервиса ---------------------------------
@pytest.mark.parametrize("top_k", [1, 5, 10])
def test_top_k_reaches_model_service(client, make_image, spy_classify, top_k):
    name = make_image()

    response = client.post(
        "/api/classify", json={"source": "local", "value": name, "top_k": top_k}
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == top_k
    assert spy_classify == [{"model": "resnet50", "top_k": top_k, "size": (32, 24)}]


# --- 6. Граничный случай:超大 изображение ужимается --------------------------
def test_oversized_image_is_downscaled(client, make_image, spy_classify):
    name = make_image("wide.png", size=(config.MAX_IMAGE_SIDE + 1000, 100))

    response = client.post("/api/classify", json={"source": "local", "value": name})

    assert response.status_code == 200
    assert max(spy_classify[0]["size"]) == config.MAX_IMAGE_SIDE


# --- 7. Детекция: невалидный порог ------------------------------------------
@pytest.mark.parametrize("conf", [-0.1, 1.5])
def test_detect_invalid_threshold_returns_422(client, make_image, conf):
    name = make_image()

    response = client.post(
        "/api/detect", json={"source": "local", "value": name, "conf_threshold": conf}
    )

    assert response.status_code == 422


# --- 8. Отказ оборудования -> 503 -------------------------------------------
def test_camera_start_returns_503_when_unavailable(client, monkeypatch):
    def _fail():
        raise CameraUnavailable("Камера недоступна")

    monkeypatch.setattr(main_module.camera, "start", _fail)

    response = client.post("/api/camera/start")

    assert response.status_code == 503
    assert "Камера недоступна" in response.json()["detail"]


# --- 9. Настоящий CameraStream + фейковое железо ----------------------------
class _FakeCapture:
    """Дублёр cv2.VideoCapture: тот же интерфейс, но без камеры."""

    def __init__(self, index):
        self.index = index
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def read(self):
        time.sleep(0.01)                     # не крутим цикл чтения на полной скорости
        return True, np.zeros((16, 16, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_camera(monkeypatch):
    from app import camera as camera_module

    monkeypatch.setattr(camera_module.cv2, "VideoCapture", _FakeCapture)
    stream = CameraStream(index=99, width=16, height=16, fps=30)
    yield stream
    stream.stop()                            # teardown: гасим фоновый поток чтения


def test_camera_produces_jpeg(fake_camera):
    assert fake_camera.start()["running"] is True

    frame = fake_camera.wait_for_frame(timeout=3.0)

    assert frame.startswith(b"\xff\xd8")     # SOI-маркер JPEG
    assert fake_camera.status()["frame_available"] is True


def test_mjpeg_chunk_has_multipart_headers(fake_camera):
    fake_camera.start()

    async def _first_chunk():
        agen = fake_camera.mjpeg()
        try:
            return await agen.__anext__()
        finally:
            await agen.aclose()

    chunk = asyncio.run(_first_chunk())

    assert chunk.startswith(b"--frame\r\n")
    assert b"Content-Type: image/jpeg\r\n" in chunk
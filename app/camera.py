"""Потокобезопасный захват веб-камеры и MJPEG-стрим."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import AsyncIterator

import cv2

from app import config


class CameraUnavailable(RuntimeError):
    """Камера не открылась или не отдаёт кадры."""


class CameraStream:
    """Один фоновый поток чтения камеры на процесс."""

    def __init__(
        self,
        index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
        jpeg_quality: int = config.CAMERA_JPEG_QUALITY,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.jpeg_quality = max(1, min(jpeg_quality, 100))
        self._condition = threading.Condition(threading.RLock())
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._frame: bytes | None = None
        self._seq = 0
        self._running = False
        self._error: str | None = None

    def status(self) -> dict[str, object]:
        with self._condition:
            return {
                "index": self.index,
                "running": self._running,
                "frame_available": self._frame is not None,
                "error": self._error,
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
            }

    def start(self) -> dict[str, object]:
        with self._condition:
            if self._running:
                return self.status()

            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                cap.release()
                raise CameraUnavailable(
                    f"Не удалось открыть камеру с индексом {self.index}. "
                    "Проверьте подключение и разрешения."
                )

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self._cap = cap
            self._running = True
            self._error = None
            self._frame = None
            self._seq = 0
            self._thread = threading.Thread(
                target=self._reader_loop,
                name="camera-reader",
                daemon=True,
            )
            self._thread.start()

        return self.status()

    def stop(self) -> dict[str, object]:
        with self._condition:
            self._running = False
            cap = self._cap
            thread = self._thread
            self._cap = None
            self._thread = None
            self._seq += 1
            self._condition.notify_all()

        if cap is not None:
            cap.release()
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

        with self._condition:
            self._frame = None
            self._condition.notify_all()

        return self.status()

    def _reader_loop(self) -> None:
        with self._condition:
            cap = self._cap
        if cap is None:
            return

        try:
            while True:
                with self._condition:
                    if not self._running or self._cap is not cap:
                        break

                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._condition:
                        self._error = "Камера перестала отдавать кадры"
                        self._running = False
                        self._seq += 1
                        self._condition.notify_all()
                    break

                encoded, buffer = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not encoded:
                    continue

                with self._condition:
                    if not self._running:
                        break
                    self._frame = buffer.tobytes()
                    self._seq += 1
                    self._error = None
                    self._condition.notify_all()
        except Exception as exc:  # noqa: BLE001 - поток не должен падать молча
            with self._condition:
                self._error = f"Ошибка чтения камеры: {exc}"
                self._running = False
                self._seq += 1
                self._condition.notify_all()
        finally:
            with self._condition:
                if self._cap is cap:
                    self._cap = None
                self._running = False
                self._seq += 1
                self._condition.notify_all()
            cap.release()

    def wait_for_frame(self, timeout: float = 5.0) -> bytes:
        """Вернуть последний JPEG-кадр, дождавшись его при необходимости."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._frame is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    raise CameraUnavailable(
                        self._error or "Камера не запущена или не отдаёт кадры"
                    )
                self._condition.wait(timeout=remaining)

            if self._frame is None:
                raise CameraUnavailable(
                    self._error or "Камера не запущена или не отдаёт кадры"
                )
            return self._frame

    def snapshot(self) -> bytes:
        with self._condition:
            if self._frame is None:
                raise CameraUnavailable("Кадр ещё не получен")
            return self._frame

    async def mjpeg(self) -> AsyncIterator[bytes]:
        while True:
            try:
                frame = await asyncio.to_thread(self.wait_for_frame, 5.0)
            except CameraUnavailable:
                break

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(frame)).encode("ascii")
                + b"\r\n\r\n"
                + frame
                + b"\r\n"
            )
            await asyncio.sleep(1.0 / self.fps)


camera = CameraStream()

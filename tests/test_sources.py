from __future__ import annotations

import asyncio

import pytest
from PIL import Image

from app import sources


@pytest.mark.parametrize(
    "value",
    ["127.0.0.1", "10.1.2.3", "192.168.1.1", "169.254.1.1", "::1", "fc00::1"],
)
def test_private_addresses_are_not_public(value: str) -> None:
    assert sources._is_public_ip(value) is False


@pytest.mark.parametrize("value", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
def test_public_addresses(value: str) -> None:
    assert sources._is_public_ip(value) is True


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/image.jpg",
        "file:///etc/passwd",
        "http://",
        "https://user:password@example.com/image.jpg",
    ],
)
def test_invalid_url_syntax(url: str) -> None:
    with pytest.raises(sources.ImageSourceError):
        sources._validate_url_syntax(url)


def test_remote_localhost_is_rejected() -> None:
    with pytest.raises(sources.ImageSourceError):
        asyncio.run(sources._validate_remote_url("http://127.0.0.1/image.jpg"))


def test_list_local_images_ignores_hidden_and_foreign_files(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(sources.config, "DATA_DIR", tmp_path)
    Image.new("RGB", (24, 16), (10, 20, 30)).save(tmp_path / "photo.PNG")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / ".hidden.png").write_bytes(b"hidden")

    assert sources.list_local_images() == ["photo.PNG"]


def test_resolve_local_image_rejects_traversal(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sources.config, "DATA_DIR", tmp_path)
    (tmp_path / "photo.png").write_bytes(b"png")

    assert sources.resolve_local_image("photo.png") == (tmp_path / "photo.png").resolve()

    with pytest.raises(sources.ImageSourceError):
        sources.resolve_local_image("../photo.png")
    with pytest.raises(sources.ImageSourceError):
        sources.resolve_local_image("missing.png")


def test_load_local_image_returns_rgb(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sources.config, "DATA_DIR", tmp_path)
    Image.new("RGB", (40, 30), (255, 0, 0)).save(tmp_path / "red.png")

    image, name = asyncio.run(sources.load_image("local", "red.png"))

    assert name == "red.png"
    assert image.mode == "RGB"
    assert image.size == (40, 30)


def test_invalid_local_image_is_reported(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sources.config, "DATA_DIR", tmp_path)
    (tmp_path / "broken.png").write_bytes(b"not really a png")

    with pytest.raises(sources.ImageSourceError):
        asyncio.run(sources.load_image("local", "broken.png"))

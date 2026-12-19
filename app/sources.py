"""Загрузка изображений из локального каталога и из сети."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from app import config

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS
ImageFile.LOAD_TRUNCATED_IMAGES = False

SourceKind = Literal["local", "url"]


class ImageSourceError(ValueError):
    """Некорректный или недоступный источник изображения."""


def list_local_images() -> list[str]:
    """Имена поддерживаемых файлов в DATA_DIR (без вложенных каталогов)."""
    if not config.DATA_DIR.is_dir():
        return []

    names = [
        path.name
        for path in config.DATA_DIR.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in config.ALLOWED_IMAGE_EXTENSIONS
    ]
    return sorted(names, key=str.casefold)


def resolve_local_image(name: str) -> Path:
    """Безопасно превратить имя файла в путь внутри DATA_DIR."""
    if not name or Path(name).name != name:
        raise ImageSourceError("Недопустимое имя локального файла")

    path = (config.DATA_DIR / name).resolve()
    try:
        path.relative_to(config.DATA_DIR)
    except ValueError as exc:
        raise ImageSourceError("Выход за пределы каталога изображений запрещён") from exc

    if path.suffix.lower() not in config.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_IMAGE_EXTENSIONS))
        raise ImageSourceError(f"Формат не поддерживается. Разрешены: {allowed}")
    if not path.is_file():
        raise ImageSourceError(f"Файл не найден: {name}")
    return path


def _is_public_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return address.is_global


def _validate_url_syntax(url: str) -> None:
    if not url or len(url) > 2048:
        raise ImageSourceError("URL пустой или слишком длинный")

    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ImageSourceError("Разрешены только URL со схемой http или https")
    if not parsed.hostname:
        raise ImageSourceError("В URL отсутствует имя хоста")
    if parsed.username or parsed.password:
        raise ImageSourceError("URL с логином/паролем не поддерживаются")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ImageSourceError("Некорректный порт в URL") from exc


async def _validate_remote_url(url: str) -> None:
    """Проверить URL и запретить обращения к локальной сети (базовая SSRF-защита)."""
    _validate_url_syntax(url)
    parsed = urlparse(url)
    hostname = parsed.hostname
    if hostname is None:
        raise ImageSourceError("В URL отсутствует имя хоста")

    loop = asyncio.get_running_loop()
    try:
        info = await loop.run_in_executor(
            None,
            lambda: socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM),
        )
    except OSError as exc:
        raise ImageSourceError(f"Не удалось разрешить хост {hostname}: {exc}") from exc

    addresses = {item[4][0] for item in info}
    if not addresses:
        raise ImageSourceError(f"Хост {hostname} не имеет IP-адресов")
    if any(not _is_public_ip(address) for address in addresses):
        raise ImageSourceError("Обращения к локальным и служебным адресам запрещены")


def _normalize_image(image: Image.Image, source: str) -> Image.Image:
    """Учесть EXIF-ориентацию, привести к RGB и ограничить размер."""
    try:
        oriented = ImageOps.exif_transpose(image)
        rgb = oriented.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ImageSourceError(f"Не удалось обработать изображение: {source}") from exc

    if rgb.width * rgb.height > config.MAX_IMAGE_PIXELS:
        raise ImageSourceError("Изображение превышает допустимое число пикселей")
    if max(rgb.size) > config.MAX_IMAGE_SIDE:
        rgb.thumbnail(
            (config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE),
            Image.Resampling.LANCZOS,
        )
    return rgb


def _decode_image(data: bytes, source: str) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            return _normalize_image(image, source)
    except ImageSourceError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise ImageSourceError(f"Не удалось декодировать изображение: {source}") from exc


def _load_local_image(name: str) -> tuple[Image.Image, str]:
    path = resolve_local_image(name)
    try:
        with Image.open(path) as image:
            image.load()
            return _normalize_image(image, name), name
    except ImageSourceError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise ImageSourceError(f"Не удалось открыть изображение: {name}") from exc


async def _download_remote(url: str) -> tuple[bytes, str]:
    headers = {
        "User-Agent": "demo-decorator-image-service/0.1",
        "Accept": "image/*,*/*;q=0.5",
    }
    timeout = httpx.Timeout(config.URL_TIMEOUT_SEC)
    current = url

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        headers=headers,
    ) as client:
        for _ in range(config.URL_MAX_REDIRECTS + 1):
            await _validate_remote_url(current)
            async with client.stream("GET", current) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ImageSourceError("Редирект без заголовка Location")
                    current = urljoin(current, location)
                    continue

                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if content_type and not (
                    content_type.startswith("image/")
                    or "octet-stream" in content_type
                ):
                    raise ImageSourceError(
                        f"URL вернул тип {content_type}, а не изображение"
                    )

                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > config.MAX_URL_BYTES:
                        raise ImageSourceError(
                            "Удалённое изображение превышает лимит размера"
                        )
                    chunks.append(chunk)
                return b"".join(chunks), current

    raise ImageSourceError("Слишком много редиректов")


async def fetch_remote_image(url: str) -> tuple[Image.Image, str]:
    try:
        data, final_url = await _download_remote(url)
    except httpx.HTTPStatusError as exc:
        raise ImageSourceError(
            f"Сервер вернул HTTP {exc.response.status_code}"
        ) from exc
    except httpx.HTTPError as exc:
        raise ImageSourceError(f"Ошибка загрузки по URL: {exc}") from exc

    return _decode_image(data, final_url), final_url


async def load_image(source: SourceKind, value: str) -> tuple[Image.Image, str]:
    if source == "local":
        return await asyncio.to_thread(_load_local_image, value)
    if source == "url":
        return await fetch_remote_image(value)
    raise ImageSourceError("source должен быть local или url")

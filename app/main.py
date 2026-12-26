"""FastAPI-приложение: веб-камера, локальные изображения, URL и инференс."""

from __future__ import annotations

import os
import asyncio
import logging
import mimetypes
from contextlib import asynccontextmanager
from io import BytesIO
import shutil
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile, File
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import config
from app.camera import CameraUnavailable, camera
from app.models import get_model_service
from app.schemas import ClassifyRequest, DetectRequest
from app.sources import (
    ImageSourceError,
    fetch_remote_image,
    list_local_images,
    load_image,
    resolve_local_image,
)

from app.history import historyStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

model_service = get_model_service()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Запуск %s v%s", config.APP_NAME, config.APP_VERSION)
    if config.PRELOAD_MODELS:
        logger.info("Предзагрузка всех моделей...")
        await asyncio.to_thread(model_service.preload)
    yield
    camera.stop()
    logger.info("Остановка приложения")


app = FastAPI(
    title=config.APP_NAME,
    description=(
        "Микросервис визуальной аналитики: веб-камера, локальные изображения, "
        "загрузка по URL, классификация и детекция."
    ),
    version=config.APP_VERSION,
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

templates = Jinja2Templates(directory=config.TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "app_name": config.APP_NAME,
            "app_version": config.APP_VERSION,
            "models": model_service.available_models(),
            "camera_index": config.CAMERA_INDEX,
        },
    )


@app.get("/api/health")
@app.get("/health", include_in_schema=False)
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "models": model_service.loaded(),
        "camera": camera.status(),
    }


@app.get("/api/models")
async def models() -> dict[str, object]:
    return {
        "models": model_service.available_models(),
        "loaded": model_service.loaded(),
        "device": str(model_service.device),
    }


@app.get("/api/images")
async def local_images() -> dict[str, object]:
    names = list_local_images()
    return {
        "images": [
            {"name": name, "url": f"/api/images/{quote(name, safe='')}"}
            for name in names
        ]
    }


@app.get("/api/images/{filename}")
async def local_image_file(filename: str) -> FileResponse:
    try:
        path = resolve_local_image(filename)
    except ImageSourceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@app.get("/api/fetch")
async def fetch_image(url: str = Query(min_length=1, max_length=2048)) -> Response:
    """Прокси для предпросмотра удалённого изображения без CORS-проблем."""
    try:
        image, _ = await fetch_remote_image(url)
    except ImageSourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )








@app.post("/api/upload")
def upload(
    file: UploadFile = File(...),
    descriotion: str = "Загрузить изображение"
    ):
    """
    Загружаем изображение через multipart/form-data
    и сохраняем в data/images
    """
    
    # Поддерживаются JPG, PNG, WEBP, BMP, GIF.

    allwed_types = {"inages/jpeg", "image/png", "image/bmp", "image/webp"}

    # если формат файла не верный
    if file.content_type not in allwed_types:
        raise HTTPException(
            status_code = 400,
            detail= "Upload unsupported type file"
        )
    # формат файла верный
    filename = file.filename.lower()
    if not any (filename.endswith(ext) for ext in ['.jpg', 'png', 'bmp', 'webp']):
        raise HTTPException(
            status_code = 400,
            detail= "Upload unsupported type file"
        )
    
    #  сохраняем файл
    upload_dir = "data/images"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "status": "uploaded",
        "file_name": file.filename,
        "size": file.size,
        "path": file_path
    }




@app.get("api/all_history")
def get_all_history():
    """ получить всю историю"""

    entries = historyStore()

    return {
        "entries": entries.get_history_all(),
    }

     
@app.get("api/history_id/{entry_id}")
def get_history_id(entry_id: str):
    """ получить историю одного запуска по id"""

    entry = historyStore.get_history(entry_id)

    if not entry:
        raise HTTPException(status_code = 404, details= "Объекта с таким id нет в истории операций")
    
    return entry









    

async def _load_request_image(source: str, value: str):
    try:
        return await load_image(source, value)  # type: ignore[arg-type]
    except ImageSourceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _run_inference(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - ошибки загрузки весов/инференса
        logger.exception("Ошибка инференса")
        raise HTTPException(
            status_code=503,
            detail=f"Не удалось выполнить инференс: {exc}",
        ) from exc


@app.post("/api/classify")
async def classify(payload: ClassifyRequest) -> dict[str, object]:
    image, label = await _load_request_image(payload.source, payload.value)
    result = await asyncio.to_thread(
        _run_inference,
        model_service.classify,
        image,
        payload.model,
        payload.top_k,
    )

    historyStore.add(task="classify", source=payload.source, model=payload.model, result={"source": result})

    return {"source": label, **result}


@app.post("/api/detect")
async def detect(payload: DetectRequest) -> dict[str, object]:
    image, label = await _load_request_image(payload.source, payload.value)
    result = await asyncio.to_thread(
        _run_inference,
        model_service.detect,
        image,
        payload.model,
        payload.conf_threshold,
        payload.max_detections,
    )
    return {"source": label, **result}


@app.get("/api/camera/status")
async def camera_status() -> dict[str, object]:
    return camera.status()


@app.post("/api/camera/start")
async def camera_start() -> dict[str, object]:
    try:
        return camera.start()
    except CameraUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/camera/stop")
async def camera_stop() -> dict[str, object]:
    return camera.stop()


@app.get("/api/camera/snapshot")
async def camera_snapshot() -> Response:
    try:
        frame = camera.snapshot()
    except CameraUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/camera/stream")
async def camera_stream() -> StreamingResponse:
    try:
        camera.start()
    except CameraUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return StreamingResponse(
        camera.mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.exception_handler(ImageSourceError)
async def image_source_error_handler(
    request: Request,
    exc: ImageSourceError,
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})

"""Локальные модели классификации и детекции.

В интерфейсе доступны два семейства моделей:

* ``resnet50``      — ResNet50 для классификации,
                      Faster R-CNN ResNet50 FPN v2 для детекции;
* ``mobilenet_v3``  — MobileNetV3 Large для классификации,
                      SSDLite MobileNetV3 Large для детекции.

Веса скачиваются один раз в ``models/`` (через ``TORCH_HOME``) и далее
используются локально. Первый запрос к каждой модели может быть медленным.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from app.config import MODEL_DEVICE

logger = logging.getLogger(__name__)

ModelLoader = Callable[[], tuple[torch.nn.Module, Any]]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    description: str
    classification_loader: ModelLoader
    detection_loader: ModelLoader


def _load_resnet50_classifier() -> tuple[torch.nn.Module, Any]:
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.DEFAULT
    return resnet50(weights=weights), weights


def _load_resnet50_detector() -> tuple[torch.nn.Module, Any]:
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    return fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05), weights


def _load_mobilenet_classifier() -> tuple[torch.nn.Module, Any]:
    from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

    weights = MobileNet_V3_Large_Weights.DEFAULT
    return mobilenet_v3_large(weights=weights), weights


def _load_mobilenet_detector() -> tuple[torch.nn.Module, Any]:
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    return ssdlite320_mobilenet_v3_large(weights=weights), weights


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet50": ModelSpec(
        key="resnet50",
        title="ResNet50",
        description="ResNet50 + Faster R-CNN ResNet50 FPN v2",
        classification_loader=_load_resnet50_classifier,
        detection_loader=_load_resnet50_detector,
    ),
    "mobilenet_v3": ModelSpec(
        key="mobilenet_v3",
        title="MobileNetV3 Large",
        description="MobileNetV3 Large + SSDLite MobileNetV3 Large",
        classification_loader=_load_mobilenet_classifier,
        detection_loader=_load_mobilenet_detector,
    ),
}


def _resolve_device(device: str | None) -> torch.device:
    requested = (device or MODEL_DEVICE or "auto").strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("MODEL_DEVICE должен быть auto, cpu или cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA недоступна, переключаюсь на CPU")
        return torch.device("cpu")
    return torch.device(requested)


class ModelService:
    """Ленивая загрузка и потокобезопасный инференс моделей."""

    def __init__(self, device: str | None = None) -> None:
        self.device = _resolve_device(device)
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str], tuple[torch.nn.Module, Any]] = {}

    def available_models(self) -> list[dict[str, str]]:
        return [
            {
                "key": spec.key,
                "title": spec.title,
                "description": spec.description,
            }
            for spec in MODEL_SPECS.values()
        ]

    def loaded(self) -> dict[str, dict[str, bool]]:
        with self._lock:
            return {
                key: {
                    "classification": (key, "classification") in self._cache,
                    "detection": (key, "detection") in self._cache,
                }
                for key in MODEL_SPECS
            }

    def preload(self) -> None:
        """Загрузить все четыре набора весов (блокирующий вызов)."""
        for key in MODEL_SPECS:
            self._ensure(key, "classification")
            self._ensure(key, "detection")

    def _ensure(self, model_key: str, task: str) -> tuple[torch.nn.Module, Any]:
        if model_key not in MODEL_SPECS:
            available = ", ".join(sorted(MODEL_SPECS))
            raise ValueError(
                f"Неизвестная модель: {model_key}. Доступные: {available}"
            )

        cache_key = (model_key, task)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

            spec = MODEL_SPECS[model_key]
            loader = (
                spec.classification_loader
                if task == "classification"
                else spec.detection_loader
            )
            logger.info("Загрузка %s (%s)", model_key, task)
            started = time.perf_counter()
            model, weights = loader()
            model.to(self.device)
            model.eval()
            self._cache[cache_key] = (model, weights)
            logger.info(
                "Модель %s (%s) загружена за %.1f с",
                model_key,
                task,
                time.perf_counter() - started,
            )
            return model, weights

    def classify(
        self,
        image: Image.Image,
        model_key: str = "resnet50",
        top_k: int = 5,
    ) -> dict[str, Any]:
        if not 1 <= top_k <= 10:
            raise ValueError("top_k должен быть в диапазоне 1..10")

        model, weights = self._ensure(model_key, "classification")
        transform = weights.transforms()
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(self.device)

        started = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = logits.softmax(dim=1)[0].detach().cpu()
        inference_ms = (time.perf_counter() - started) * 1000

        categories = weights.meta.get("categories", [])
        values, indices = torch.topk(probabilities, k=min(top_k, probabilities.numel()))
        predictions = [
            {
                "label": categories[index] if index < len(categories) else str(index),
                "score": round(float(value), 6),
            }
            for value, index in zip(values.tolist(), indices.tolist())
        ]

        return {
            "task": "classification",
            "model": model_key,
            "model_title": MODEL_SPECS[model_key].title,
            "device": str(self.device),
            "inference_ms": round(inference_ms, 1),
            "image_size": {"width": image.width, "height": image.height},
            "predictions": predictions,
        }

    def detect(
        self,
        image: Image.Image,
        model_key: str = "mobilenet_v3",
        conf_threshold: float = 0.35,
        max_detections: int = 20,
    ) -> dict[str, Any]:
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold должен быть в диапазоне 0..1")
        if not 1 <= max_detections <= 100:
            raise ValueError("max_detections должен быть в диапазоне 1..100")

        model, weights = self._ensure(model_key, "detection")
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(self.device)

        started = time.perf_counter()
        with torch.inference_mode():
            output = model([tensor])[0]
        inference_ms = (time.perf_counter() - started) * 1000

        categories = weights.meta.get("categories", [])
        width, height = rgb.size
        detections: list[dict[str, Any]] = []

        boxes = output.get("boxes", torch.empty((0, 4))).detach().cpu().tolist()
        labels = output.get("labels", torch.empty((0,), dtype=torch.int64)).detach().cpu().tolist()
        scores = output.get("scores", torch.empty((0,))).detach().cpu().tolist()

        for box, label, score in zip(boxes, labels, scores):
            if float(score) < conf_threshold:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            x1 = max(0.0, min(x1, width))
            y1 = max(0.0, min(y1, height))
            x2 = max(0.0, min(x2, width))
            y2 = max(0.0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                continue

            label_name = (
                categories[int(label)]
                if 0 <= int(label) < len(categories)
                else str(label)
            )
            if label_name == "N/A":
                continue

            detections.append(
                {
                    "label": label_name,
                    "score": round(float(score), 6),
                    "box": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2),
                    ],
                }
            )
            if len(detections) >= max_detections:
                break

        counts = Counter(item["label"] for item in detections)
        return {
            "task": "detection",
            "model": model_key,
            "model_title": MODEL_SPECS[model_key].title,
            "device": str(self.device),
            "inference_ms": round(inference_ms, 1),
            "image_size": {"width": width, "height": height},
            "total_objects": len(detections),
            "class_counts": dict(counts.most_common()),
            "detections": detections,
        }


_service: ModelService | None = None
_service_lock = threading.Lock()


def get_model_service() -> ModelService:
    global _service
    with _service_lock:
        if _service is None:
            _service = ModelService()
        return _service

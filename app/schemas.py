"""Pydantic-схемы запросов API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ModelKey = Literal["resnet50", "mobilenet_v3"]
SourceKind = Literal["local", "url"]


class ImageRequest(BaseModel):
    source: SourceKind
    value: str = Field(min_length=1, max_length=2048)
    model: ModelKey = "resnet50"


class ClassifyRequest(ImageRequest):
    top_k: int = Field(default=5, ge=1, le=10)


class DetectRequest(ImageRequest):
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_detections: int = Field(default=20, ge=1, le=100)

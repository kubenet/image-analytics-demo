from __future__ import annotations

import pytest
from PIL import Image

from app.models import MODEL_SPECS, ModelService


def test_model_specs_are_available() -> None:
    assert set(MODEL_SPECS) == {"resnet50", "mobilenet_v3"}
    assert "Faster R-CNN" in MODEL_SPECS["resnet50"].description
    assert "SSDLite" in MODEL_SPECS["mobilenet_v3"].description


def test_service_lists_models_without_loading_weights() -> None:
    service = ModelService(device="cpu")

    assert {item["key"] for item in service.available_models()} == {
        "resnet50",
        "mobilenet_v3",
    }
    assert service.loaded() == {
        "resnet50": {"classification": False, "detection": False},
        "mobilenet_v3": {"classification": False, "detection": False},
    }


def test_unknown_model_fails_before_loading() -> None:
    service = ModelService(device="cpu")
    image = Image.new("RGB", (16, 16), "white")

    with pytest.raises(ValueError, match="Неизвестная модель"):
        service.classify(image, "unknown")


def test_parameter_validation() -> None:
    service = ModelService(device="cpu")
    image = Image.new("RGB", (16, 16), "white")

    with pytest.raises(ValueError, match="top_k"):
        service.classify(image, "resnet50", top_k=0)
    with pytest.raises(ValueError, match="conf_threshold"):
        service.detect(image, "mobilenet_v3", conf_threshold=2.0)


def test_invalid_device() -> None:
    with pytest.raises(ValueError, match="MODEL_DEVICE"):
        ModelService(device="tpu")

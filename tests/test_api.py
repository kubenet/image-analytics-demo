from __future__ import annotations

from PIL import Image
from io import BytesIO
from app import config
from app import main as main_module


def _make_image(directory, name: str = "sample.png") -> str:
    path = directory / name
    Image.new("RGB", (32, 24), (20, 120, 220)).save(path)
    return name


def test_health(client) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app"] == config.APP_NAME
    assert set(payload["models"]) == {"resnet50", "mobilenet_v3"}
    assert "camera" in payload

    alias = client.get("/health")
    assert alias.status_code == 200
    assert alias.json()["status"] == "ok"


def test_models_endpoint(client) -> None:
    response = client.get("/api/models")

    assert response.status_code == 200
    payload = response.json()
    assert {item["key"] for item in payload["models"]} == {
        "resnet50",
        "mobilenet_v3",
    }
    assert set(payload["loaded"]) == {"resnet50", "mobilenet_v3"}
    assert payload["device"] in {"cpu", "cuda"}


def test_index_page(client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert config.APP_NAME in response.text
    assert "/static/app.js" in response.text
    assert "ResNet50" in response.text
    assert "MobileNetV3" in response.text


def test_local_images_listing_and_file(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    name = _make_image(tmp_path)

    listing = client.get("/api/images")
    assert listing.status_code == 200
    assert any(item["name"] == name for item in listing.json()["images"])

    file_response = client.get(f"/api/images/{name}")
    assert file_response.status_code == 200
    assert file_response.headers["content-type"].startswith("image/")


def test_missing_local_file_is_rejected(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)

    response = client.get("/api/images/absent.png")
    assert response.status_code == 404

    body = {
        "source": "local",
        "value": "absent.png",
        "model": "resnet50",
        "top_k": 5,
    }
    classify = client.post("/api/classify", json=body)
    assert classify.status_code == 400


def test_private_url_is_rejected(client) -> None:
    body = {
        "source": "url",
        "value": "http://127.0.0.1/image.jpg",
        "model": "mobilenet_v3",
        "top_k": 5,
    }

    response = client.post("/api/classify", json=body)
    assert response.status_code == 400


def test_invalid_model_is_validation_error(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    name = _make_image(tmp_path)

    body = {"source": "local", "value": name, "model": "unknown-model"}
    response = client.post("/api/classify", json=body)

    assert response.status_code == 422


def test_classify_endpoint_uses_model_service(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    name = _make_image(tmp_path)

    captured: dict[str, object] = {}

    def fake_classify(image, model_key, top_k):
        captured["model"] = model_key
        captured["top_k"] = top_k
        captured["size"] = image.size
        return {
            "task": "classification",
            "model": model_key,
            "model_title": "ResNet50",
            "device": "cpu",
            "inference_ms": 1.0,
            "image_size": {"width": image.width, "height": image.height},
            "predictions": [{"label": "test", "score": 0.99}],
        }

    monkeypatch.setattr(main_module.model_service, "classify", fake_classify)

    body = {
        "source": "local",
        "value": name,
        "model": "resnet50",
        "top_k": 3,
    }
    response = client.post("/api/classify", json=body)

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == name
    assert payload["predictions"][0]["label"] == "test"
    assert captured == {"model": "resnet50", "top_k": 3, "size": (32, 24)}


def test_detect_endpoint_uses_model_service(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    name = _make_image(tmp_path)

    captured: dict[str, object] = {}

    def fake_detect(image, model_key, conf_threshold, max_detections):
        captured["model"] = model_key
        captured["threshold"] = conf_threshold
        captured["max"] = max_detections
        return {
            "task": "detection",
            "model": model_key,
            "model_title": "MobileNetV3 Large",
            "device": "cpu",
            "inference_ms": 2.0,
            "image_size": {"width": image.width, "height": image.height},
            "total_objects": 1,
            "class_counts": {"cat": 1},
            "detections": [
                {"label": "cat", "score": 0.9, "box": [1.0, 2.0, 20.0, 22.0]}
            ],
        }

    monkeypatch.setattr(main_module.model_service, "detect", fake_detect)

    body = {
        "source": "local",
        "value": name,
        "model": "mobilenet_v3",
        "conf_threshold": 0.5,
        "max_detections": 10,
    }
    response = client.post("/api/detect", json=body)

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == name
    assert payload["total_objects"] == 1
    assert captured == {"model": "mobilenet_v3", "threshold": 0.5, "max": 10}


def test_camera_status_and_missing_snapshot(client) -> None:
    status = client.get("/api/camera/status")
    assert status.status_code == 200
    assert "running" in status.json()

    snapshot = client.get("/api/camera/snapshot")
    assert snapshot.status_code == 503



def test_root_endpoint(client):
    """
    Тест главного endpoint'а.
    Проверяем, что главная страница возвращает статус 200.
    """
    response = client.get("/")
    assert response.status_code == 200



"use strict";

const $ = (id) => document.getElementById(id);

const state = {
    source: null,
    previewObjectUrl: null,
    busy: false,
    cameraRunning: false,
};

function setStatus(id, text, kind = "") {
    const element = $(id);
    element.textContent = text;
    element.className = "status" + (kind ? ` ${kind}` : "");
}

function setMessage(id, text, kind = "") {
    const element = $(id);
    element.textContent = text;
    element.className = "message" + (kind ? ` ${kind}` : "");
}

function detailToText(detail) {
    if (typeof detail === "string") {
        return detail;
    }
    return JSON.stringify(detail);
}

async function api(path, options = {}) {
    const response = await fetch(path, options);
    if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try {
            const payload = await response.json();
            if (payload && payload.detail !== undefined) {
                message = detailToText(payload.detail);
            }
        } catch (_error) {
            // Тело ответа может быть не JSON — оставляем HTTP-код.
        }
        throw new Error(message);
    }
    return response;
}

async function apiJson(path, options = {}) {
    const response = await api(path, options);
    return response.json();
}

function setBusy(value) {
    state.busy = value;
    const controls = [
        "classify-btn",
        "detect-btn",
        "load-url",
        "camera-start",
        "camera-stop",
        "camera-snapshot",
        "refresh-images",
        "local-select",
        "url-input",
        "model-select",
    ];
    for (const id of controls) {
        const element = $(id);
        if (element) {
            element.disabled = value;
        }
    }
}

function addChip(container, text) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = text;
    container.appendChild(chip);
}

function clearResults() {
    const summary = $("result-summary");
    summary.replaceChildren();
    const hint = document.createElement("p");
    hint.className = "muted";
    hint.textContent = "Здесь появятся предсказания или найденные объекты.";
    summary.appendChild(hint);
    $("json-output").textContent = "—";

    const overlay = $("detection-overlay");
    overlay.replaceChildren();
    overlay.hidden = true;
}

function revokePreviewObjectUrl() {
    if (state.previewObjectUrl) {
        URL.revokeObjectURL(state.previewObjectUrl);
        state.previewObjectUrl = null;
    }
}

function setPreview(url) {
    const image = $("preview");
    const placeholder = $("preview-placeholder");
    image.onload = () => {
        image.hidden = false;
        placeholder.hidden = true;
    };
    image.onerror = () => {
        image.hidden = true;
        placeholder.hidden = false;
        setMessage("image-message", "Не удалось показать изображение.", "error");
    };
    image.src = url;
    $("detection-overlay").hidden = true;
    $("detection-overlay").replaceChildren();
}

function selectLocal(name) {
    revokePreviewObjectUrl();
    if (!name) {
        state.source = null;
        $("preview").hidden = true;
        $("preview-placeholder").hidden = false;
        $("preview").removeAttribute("src");
        setStatus("image-status", "источник не выбран");
        setMessage("image-message", "");
        clearResults();
        return;
    }
    state.source = { source: "local", value: name };
    setPreview(`/api/images/${encodeURIComponent(name)}`);
    setStatus("image-status", `локально: ${name}`, "ok");
    setMessage("image-message", "Изображение выбрано. Можно запускать анализ.");
    clearResults();
}

async function refreshImages() {
    try {
        const data = await apiJson("/api/images");
        const select = $("local-select");
        const previous = select.value;
        select.replaceChildren();

        const emptyOption = document.createElement("option");
        emptyOption.value = "";
        emptyOption.textContent = "— выберите изображение —";
        select.appendChild(emptyOption);

        for (const item of data.images) {
            const option = document.createElement("option");
            option.value = item.name;
            option.textContent = item.name;
            select.appendChild(option);
        }

        if (previous && data.images.some((item) => item.name === previous)) {
            select.value = previous;
        } else if (!state.source && data.images.length > 0) {
            select.value = data.images[0].name;
            selectLocal(data.images[0].name);
            setMessage(
                "image-message",
                `В data/images найдено файлов: ${data.images.length}. Первый выбран автоматически.`,
                "ok"
            );
        } else if (data.images.length === 0) {
            setMessage(
                "image-message",
                "В data/images пока нет файлов. Скопируйте туда изображения или загрузите по URL.",
                "error"
            );
        }
    } catch (error) {
        setMessage("image-message", `Не удалось получить список файлов: ${error.message}`, "error");
    }
}

async function loadRemoteImage() {
    const url = $("url-input").value.trim();
    if (!url) {
        setMessage("image-message", "Введите URL изображения.", "error");
        return;
    }

    setBusy(true);
    setStatus("image-status", "загрузка URL...", "busy");
    setMessage("image-message", "Сервер загружает изображение по ссылке...", "busy");
    try {
        const response = await api(`/api/fetch?url=${encodeURIComponent(url)}`);
        const blob = await response.blob();
        revokePreviewObjectUrl();
        state.previewObjectUrl = URL.createObjectURL(blob);
        state.source = { source: "url", value: url };
        setPreview(state.previewObjectUrl);
        setStatus("image-status", "URL загружен", "ok");
        setMessage("image-message", "Изображение по URL загружено. Можно запускать анализ.", "ok");
        clearResults();
    } catch (error) {
        setStatus("image-status", "ошибка URL", "error");
        setMessage("image-message", `Не удалось загрузить URL: ${error.message}`, "error");
    } finally {
        setBusy(false);
    }
}

function renderClassification(data) {
    const summary = $("result-summary");

    for (const prediction of data.predictions) {
        const wrapper = document.createElement("div");
        wrapper.className = "prediction";

        const head = document.createElement("div");
        head.className = "prediction-head";
        const label = document.createElement("strong");
        label.textContent = prediction.label;
        const score = document.createElement("span");
        score.className = "score";
        score.textContent = `${(prediction.score * 100).toFixed(2)}%`;
        head.append(label, score);

        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("i");
        fill.style.width = `${Math.max(1, Math.min(100, prediction.score * 100))}%`;
        bar.appendChild(fill);

        wrapper.append(head, bar);
        summary.appendChild(wrapper);
    }
}

function drawDetections(data) {
    const overlay = $("detection-overlay");
    overlay.replaceChildren();
    overlay.hidden = false;

    const width = data.image_size.width;
    const height = data.image_size.height;
    if (!width || !height) {
        return;
    }

    for (const detection of data.detections) {
        const [x1, y1, x2, y2] = detection.box;
        const box = document.createElement("div");
        box.className = "det-box";
        box.style.left = `${(x1 / width) * 100}%`;
        box.style.top = `${(y1 / height) * 100}%`;
        box.style.width = `${((x2 - x1) / width) * 100}%`;
        box.style.height = `${((y2 - y1) / height) * 100}%`;

        const label = document.createElement("span");
        label.textContent = `${detection.label} ${(detection.score * 100).toFixed(1)}%`;
        box.appendChild(label);
        overlay.appendChild(box);
    }
}

function renderDetection(data) {
    const summary = $("result-summary");

    if (data.total_objects === 0) {
        const empty = document.createElement("p");
        empty.className = "empty";
        empty.textContent = "Объекты выше порога не найдены. Попробуйте снизить порог уверенности.";
        summary.appendChild(empty);
        return;
    }

    const list = document.createElement("div");
    list.className = "detection-list";
    for (const detection of data.detections) {
        const item = document.createElement("div");
        item.className = "detection-item";
        const name = document.createElement("strong");
        name.textContent = detection.label;
        const score = document.createElement("span");
        score.textContent = `${(detection.score * 100).toFixed(1)}%`;
        item.append(name, score);
        list.appendChild(item);
    }
    summary.appendChild(list);
    drawDetections(data);
}

function renderResult(data) {
    $("json-output").textContent = JSON.stringify(data, null, 2);

    const overlay = $("detection-overlay");
    overlay.replaceChildren();
    overlay.hidden = true;

    const summary = $("result-summary");
    summary.replaceChildren();

    const meta = document.createElement("div");
    meta.className = "meta";
    addChip(meta, data.model_title || data.model);
    addChip(meta, `${data.inference_ms} мс`);
    addChip(meta, data.device);
    if (data.image_size) {
        addChip(meta, `${data.image_size.width}×${data.image_size.height}`);
    }
    if (data.task === "detection") {
        addChip(meta, `объектов: ${data.total_objects}`);
    }
    summary.appendChild(meta);

    if (data.task === "classification") {
        renderClassification(data);
    } else {
        renderDetection(data);
    }
}

async function analyze(task) {
    if (!state.source) {
        setMessage("image-message", "Сначала выберите локальное изображение или загрузите URL.", "error");
        return;
    }

    const model = $("model-select").value;
    const payload = { ...state.source, model };
    let endpoint = "/api/classify";
    let action = "Классификация";

    if (task === "detect") {
        endpoint = "/api/detect";
        action = "Детекция";
        payload.conf_threshold = 0.35;
        payload.max_detections = 20;
    } else {
        payload.top_k = 5;
    }

    setBusy(true);
    setStatus("image-status", `${action.toLowerCase()}...`, "busy");
    setMessage(
        "image-message",
        "Выполняется инференс. Первый запрос к модели может скачивать веса и быть долгим.",
        "busy"
    );

    try {
        const data = await apiJson(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        renderResult(data);
        setStatus("image-status", `готово · ${data.inference_ms} мс`, "ok");
        setMessage(
            "image-message",
            `Готово: ${data.model_title}, ${data.inference_ms} мс, устройство ${data.device}.`,
            "ok"
        );
    } catch (error) {
        setStatus("image-status", "ошибка", "error");
        setMessage("image-message", `${action} не выполнена: ${error.message}`, "error");
        clearResults();
    } finally {
        setBusy(false);
    }
}

async function startCamera() {
    setBusy(true);
    setStatus("camera-status", "запуск...", "busy");
    setMessage("camera-message", "Открываю камеру...", "busy");
    try {
        await apiJson("/api/camera/start", { method: "POST" });
        const feed = $("camera-feed");
        feed.hidden = false;
        $("camera-placeholder").hidden = true;
        feed.src = `/api/camera/stream?ts=${Date.now()}`;
        feed.onerror = () => {
            setStatus("camera-status", "нет потока", "error");
            setMessage("camera-message", "Поток камеры прервался.", "error");
        };
        state.cameraRunning = true;
        setStatus("camera-status", "активна", "ok");
        setMessage("camera-message", "Поток открыт.", "ok");
    } catch (error) {
        state.cameraRunning = false;
        setStatus("camera-status", "ошибка", "error");
        setMessage("camera-message", `Камера недоступна: ${error.message}`, "error");
    } finally {
        setBusy(false);
    }
}

async function stopCamera() {
    const feed = $("camera-feed");
    feed.onerror = null;
    feed.src = "";
    feed.hidden = true;
    $("camera-placeholder").hidden = false;
    state.cameraRunning = false;
    setStatus("camera-status", "остановка...", "busy");

    try {
        await apiJson("/api/camera/stop", { method: "POST" });
        setStatus("camera-status", "остановлена");
        setMessage("camera-message", "Камера остановлена.");
    } catch (error) {
        setStatus("camera-status", "ошибка", "error");
        setMessage("camera-message", `Не удалось остановить камеру: ${error.message}`, "error");
    }
}

function openSnapshot() {
    if (!state.cameraRunning) {
        setMessage("camera-message", "Сначала запустите камеру.", "error");
        return;
    }
    window.open(`/api/camera/snapshot?ts=${Date.now()}`, "_blank", "noopener");
}

async function loadModelInfo() {
    try {
        const data = await apiJson("/api/models");
        $("device-badge").textContent = `device: ${data.device}`;
        const select = $("model-select");
        for (const option of select.options) {
            const loaded = data.loaded[option.value] || {};
            if (loaded.classification || loaded.detection) {
                option.textContent = `${option.textContent} · загружена`;
            }
        }
    } catch (_error) {
        // Информационный бейдж не критичен для работы интерфейса.
    }
}

document.addEventListener("DOMContentLoaded", () => {
    $("local-select").addEventListener("change", (event) => selectLocal(event.target.value));
    $("refresh-images").addEventListener("click", refreshImages);
    $("load-url").addEventListener("click", loadRemoteImage);
    $("url-input").addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
            loadRemoteImage();
        }
    });
    $("classify-btn").addEventListener("click", () => analyze("classify"));
    $("detect-btn").addEventListener("click", () => analyze("detect"));
    $("camera-start").addEventListener("click", startCamera);
    $("camera-stop").addEventListener("click", stopCamera);
    $("camera-snapshot").addEventListener("click", openSnapshot);

    loadModelInfo();
    refreshImages();
});

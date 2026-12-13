"""Unit tests for the Agri Vision Flask application."""

from __future__ import annotations

import importlib
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_app_module():
    """Import app.py, providing a lightweight TensorFlow stub when TF is absent."""
    if "tensorflow" not in sys.modules:
        try:
            importlib.import_module("tensorflow")
        except ImportError:
            tf_stub = types.ModuleType("tensorflow")
            keras_stub = types.ModuleType("tensorflow.keras")
            models_stub = types.ModuleType("tensorflow.keras.models")
            models_stub.load_model = lambda path: None
            keras_stub.models = models_stub
            tf_stub.keras = keras_stub
            sys.modules["tensorflow"] = tf_stub
            sys.modules["tensorflow.keras"] = keras_stub
            sys.modules["tensorflow.keras.models"] = models_stub

    return importlib.import_module("app")


agri_app = _load_app_module()


@pytest.fixture()
def client():
    agri_app.app.config["TESTING"] = True
    with agri_app.app.test_client() as test_client:
        yield test_client


def _make_sample_png() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(34, 139, 34)).save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("leaf.png", True),
        ("leaf.JPG", True),
        ("photo.jpeg", True),
        ("sample.webp", True),
        ("scan.bmp", True),
        ("document.pdf", False),
        ("no_extension", False),
    ],
)
def test_allowed_file(filename: str, expected: bool) -> None:
    assert agri_app.allowed_file(filename) is expected


def test_index_returns_html(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert b"Agri Vision" in response.data


def test_predict_rejects_missing_file(client) -> None:
    response = client.post("/predict", data={})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_rejects_empty_filename(client) -> None:
    response = client.post(
        "/predict",
        data={"file": (io.BytesIO(b""), "")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_rejects_unsupported_extension(client) -> None:
    response = client.post(
        "/predict",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "Format file tidak didukung" in response.get_json()["error"]


def test_predict_returns_classification_and_cleans_upload(client, monkeypatch) -> None:
    class DummyModel:
        def predict(self, img_array, verbose=0):
            assert img_array.shape == (1, 224, 224, 3)
            assert img_array.dtype == np.float32
            return np.array([[0.9642, 0.0158, 0.0100, 0.0100]], dtype=np.float32)

    monkeypatch.setattr(agri_app, "get_model", lambda: DummyModel())
    monkeypatch.setattr(
        agri_app,
        "get_class_names",
        lambda: ["Brown_Spot", "Healthy", "Leaf_Blast", "Tungro"],
    )

    response = client.post(
        "/predict",
        data={"file": (_make_sample_png(), "rice_leaf.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted_class"] == "Brown_Spot"
    assert payload["confidence_score"] == "96.42%"
    assert "fungisida nabati" in payload["recommendation"]
    assert not os.path.exists(os.path.join(agri_app.UPLOAD_FOLDER, "rice_leaf.png"))

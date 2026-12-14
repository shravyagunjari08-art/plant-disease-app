"""Invalid-input and smoke tests. Run with: pytest"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def post(client, data, filename, url="/predict"):
    return client.post(url, data={"image": (io.BytesIO(data), filename)}, content_type="multipart/form-data")


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), (60, 140, 70)).save(buf, format="JPEG")
    return buf.getvalue()


def test_home_page_loads(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Check a leaf" in resp.data


def test_no_file_chosen(client):
    resp = client.post("/predict", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert b"No file was chosen" in resp.data


def test_wrong_file_type(client):
    resp = post(client, b"hello", "notes.txt")
    assert resp.status_code == 400
    assert b"Upload a photo in JPG or PNG" in resp.data


def test_empty_file(client):
    resp = post(client, b"", "empty.jpg")
    assert resp.status_code == 400
    assert b"That file is empty" in resp.data


def test_corrupt_image(client):
    resp = post(client, b"this is not really a jpeg", "broken.jpg")
    assert resp.status_code == 400
    assert b"can&#39;t be opened as an image" in resp.data


def test_too_large(client):
    resp = post(client, b"0" * (6 * 1024 * 1024), "huge.jpg")
    assert resp.status_code == 413


def test_valid_image_gives_result(client):
    resp = post(client, jpeg_bytes(), "leaf.jpg")
    assert resp.status_code == 200
    assert b"Confidence" in resp.data
    assert b"What this is for" in resp.data


def test_api_probabilities_sum_to_one(client):
    resp = post(client, jpeg_bytes(), "leaf.jpg", url="/api/predict")
    probs = resp.get_json()["probabilities"].values()
    assert abs(sum(probs) - 1) < 1e-4


def test_api_includes_details_and_timing(client):
    resp = post(client, jpeg_bytes(), "leaf.jpg", url="/api/predict")
    result = resp.get_json()
    assert {"type", "about", "signs", "what_to_do"} <= set(result["info"])
    assert result["elapsed_ms"] >= 0


def test_every_disease_has_details():
    from app import DISEASE_INFO, predictor
    missing = [l for l in predictor.labels if not l.endswith("healthy") and l not in DISEASE_INFO]
    assert missing == []


def test_live_page_has_upload_controls(client):
    html = client.get("/").data
    assert b'id="drop-zone"' in html and b'capture="environment"' in html and b"app.js" in html


def textured_jpeg(size=(400, 300), brightness=1.0):
    import numpy as np
    rng = np.random.RandomState(0)
    arr = (rng.rand(size[1], size[0], 3) * 255 * brightness).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def post_with_crop(client, data, crop):
    return client.post("/api/predict", data={"image": (io.BytesIO(data), "leaf.jpg"), "crop": crop},
                       content_type="multipart/form-data")


def test_heatmap_is_returned(client):
    result = post(client, textured_jpeg(), "leaf.jpg", url="/api/predict").get_json()
    assert result["heatmap"] is None or result["heatmap"].startswith("data:image/jpeg;base64,")


def test_crop_filter_limits_answers(client):
    from app import PICKABLE_CROPS
    crop = PICKABLE_CROPS[0]
    result = post_with_crop(client, textured_jpeg(), crop).get_json()
    assert result["crop"] == crop
    assert all(t["name"].startswith(crop) for t in result["top"])
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-4


def test_unknown_crop_is_ignored(client):
    result = post_with_crop(client, textured_jpeg(), "Banana").get_json()
    assert result["crop"] == ""


def test_single_class_crops_are_not_offered():
    from app import CROP_CLASSES, PICKABLE_CROPS
    assert all(len(CROP_CLASSES[c]) > 1 for c in PICKABLE_CROPS)


def test_quality_warnings():
    from inference import photo_quality
    dark = Image.fromarray((np.random.RandomState(1).rand(300, 300, 3) * 30).astype("uint8"))
    tiny = Image.fromarray((np.random.RandomState(2).rand(80, 80, 3) * 255).astype("uint8"))
    flat = Image.new("RGB", (400, 400), (90, 140, 70))
    sharp = Image.fromarray((np.random.RandomState(3).rand(400, 400, 3) * 255).astype("uint8"))
    assert any("dark" in w for w in photo_quality(dark))
    assert any("small" in w for w in photo_quality(tiny))
    assert any("blurry" in w for w in photo_quality(flat))
    assert photo_quality(sharp) == []


def test_parity_unchanged_by_heatmap(client):
    from app import predictor
    img = Image.open(io.BytesIO(textured_jpeg())).convert("RGB")
    before = predictor.predict_proba(img)
    post(client, textured_jpeg(), "leaf.jpg", url="/api/predict")
    after = predictor.predict_proba(img)
    assert np.allclose(before, after)


def test_every_disease_has_treatment_and_urgency():
    from app import DISEASE_INFO
    for label, info in DISEASE_INFO.items():
        assert info["urgency"] in ("high", "medium", "low"), label
        assert info["cultural"], f"{label} has no first steps"
        for key in ("organic", "chemical"):
            assert isinstance(info[key], list), label


def test_treatments_hidden_when_not_confident(client):
    result = post(client, textured_jpeg(), "leaf.jpg", url="/api/predict").get_json()
    assert result["show_treatment"] == result["confident"]


def test_no_doses_in_treatment_text():
    import re
    from app import DISEASE_INFO
    text = json.dumps(DISEASE_INFO).lower()
    assert not re.search(r"\d+\s?(ml|g|kg|l|litre|liter|%)\b", text), "treatment text must not contain doses"

"""Flask web app: handles requests and responses only.

All model logic is in inference.py. Routes:
  GET  /             live upload page
  POST /predict      HTML result page (works without JavaScript)
  POST /api/predict  JSON result (used by the live page and the parity check)
"""
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

from inference import InvalidImageError, Predictor, crop_of, photo_quality

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

predictor = Predictor()  # loaded once, at startup
DISEASE_INFO = json.loads((Path(__file__).parent / "disease_info.json").read_text())

CROP_CLASSES = {}
for i, label in enumerate(predictor.labels):
    CROP_CLASSES.setdefault(crop_of(label), []).append(i)
CROPS = sorted(CROP_CLASSES)
# a crop with one class would always get that class at 100%, so only offer crops with a real choice
PICKABLE_CROPS = [c for c in CROPS if len(CROP_CLASSES[c]) > 1]


class UploadError(ValueError):
    pass


def disease_info(label):
    if label.endswith("healthy"):
        return DISEASE_INFO["_healthy"]
    return DISEASE_INFO.get(label, {"type": "", "about": "No extra details for this class.", "signs": "", "what_to_do": ""})


def read_upload():
    """Validate the uploaded file and return a PIL image, or raise UploadError."""
    file = request.files.get("image")
    if file is None or file.filename == "":
        raise UploadError("No file was chosen. Choose a photo of a leaf, then select Check leaf.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        shown = ext or "a file with no extension"
        raise UploadError(f"That file is {shown}. Upload a photo in JPG or PNG format.")
    data = file.read()
    if not data:
        raise UploadError("That file is empty. Choose a different photo.")
    try:
        return predictor.load_image(io.BytesIO(data))
    except InvalidImageError:
        raise UploadError("That file can't be opened as an image. It may be damaged; try another photo.")


def to_data_uri(img, size=640):
    thumb = img.copy()
    thumb.thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heatmap_overlay(img, cam):
    """Blend a red-yellow heatmap over the photo; strong areas are more visible."""
    base = np.asarray(img, dtype=np.float32)
    colour = np.stack([np.full_like(cam, 255), 255 * (1 - cam) * 0.8 + 40, np.full_like(cam, 30)], axis=-1)
    alpha = (cam ** 1.5 * 0.65)[..., None]
    blended = base * (1 - alpha) + colour * alpha
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def check_leaf(img, crop=""):
    allowed = CROP_CLASSES.get(crop) if crop in PICKABLE_CROPS else None

    start = time.perf_counter()
    result = predictor.predict(img, allowed=allowed)
    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000)

    best = result["top"][0]
    result["info"] = disease_info(best["label"])
    # treatment options are only shown when the model is confident in its answer
    result["show_treatment"] = result["confident"]
    result["quality"] = photo_quality(img)
    result["crop"] = crop if allowed else ""

    if allowed:
        unfiltered = predictor.predict(img)["top"][0]
        if unfiltered["label"] != best["label"]:
            result["unfiltered_top"] = unfiltered

    small = img.copy()
    small.thumbnail((640, 640))
    cam = predictor.heatmap(small, predictor.labels.index(best["label"]))
    result["heatmap"] = to_data_uri(heatmap_overlay(small, cam)) if cam.max() > 0 else None
    return result


def page_args(**extra):
    return dict(crops=CROPS, pickable_crops=PICKABLE_CROPS, max_mb=MAX_UPLOAD_MB, **extra)


@app.get("/")
def index():
    return render_template("index.html", **page_args())


@app.post("/predict")
def predict_page():
    try:
        img = read_upload()
    except UploadError as err:
        return render_template("index.html", **page_args(error=str(err))), 400
    result = check_leaf(img, request.form.get("crop", ""))
    return render_template("result.html", result=result, image=to_data_uri(img),
                           elapsed_ms=result["elapsed_ms"], **page_args())


@app.post("/api/predict")
def predict_api():
    try:
        img = read_upload()
    except UploadError as err:
        return jsonify({"error": str(err)}), 400
    return jsonify(check_leaf(img, request.form.get("crop", "")))


@app.errorhandler(413)
def too_large(_err):
    msg = f"That file is larger than {MAX_UPLOAD_MB} MB. Use a smaller photo."
    if request.path.startswith("/api/"):
        return jsonify({"error": msg}), 413
    return render_template("index.html", **page_args(error=msg)), 413


if __name__ == "__main__":
    app.run(debug=False)

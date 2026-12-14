# Leaf check: plant disease detection web app

A Flask app that checks a photo of a leaf for disease in real time. Drop,
choose or take a photo and the result appears instantly on the same page: the
most likely condition, its confidence, the top 3, and a short card on the
cause, signs and what to do. Runs offline on a laptop CPU.

## Features

- **Live checking:** drop, choose or take photos; results appear without reloading.
- **Where it looked:** a Grad-CAM heatmap shows which part of the leaf drove the answer.
- **Crop picker:** optionally limit the answer to one crop's conditions (only crops with
  more than one possible condition are offered). If the unfiltered top guess differs,
  the app says so.
- **Photo check:** warns when a photo is very small, dark, bright or blurry.
- **Several photos at once:** select multiple photos and they are checked one by one.
- **History:** the last 20 checks are kept in the browser on that device only, with a
  CSV download. Nothing is stored on the server.
- **Print / save as PDF:** a one-page report of a result.
- **Disease details:** cause, signs, what to do and what it can spread to, for every condition.
- **Urgency badge:** "Act today", "Act this week" or "Keep watching".
- **Treatment options:** first steps without chemicals, organic options and types of
  treatment an adviser may use. Shown **only when the model is confident**, with **no
  doses**, and with a reminder to confirm the diagnosis, check local approval and follow
  the product label.
- **Read aloud:** reads a short summary using the browser's built-in speech.
- **Share result:** opens the phone's share menu (e.g. WhatsApp, email), or copies the
  summary on a computer.
- **Was this right?** Yes/No feedback saved in the history CSV, useful as test evidence.

The model is the best of five configurations trained in Google Colab on
PlantVillage and tested on PlantDoc field photos: EfficientNet-B0 (configs A–D)
or DINOv2 ViT-S/14 (config E). `model/config.json` says which one is used.

**What it is for:** suggesting likely diseases for the crops it was trained on.
It is a student project, not a diagnosis.

## Project layout

```
app.py                 Flask routes: live page, HTML result, JSON API, error handling
inference.py           Loads the model once (EfficientNet-B0 or DINOv2); preprocessing + prediction
disease_info.json      Short cause / signs / what-to-do notes for each disease
static/app.js          Live upload: drag and drop, camera, instant result without reloading
model/                 Artefacts exported from Colab
  model_weights.pt       trained weights (state_dict)
  config.json            architecture, image size, normalisation, threshold, library versions
  labels.json            class names in output order
  parity_reference.json  notebook probabilities for the 3 parity images
templates/, static/    HTML and CSS
colab/export_cell.py   The notebook cell that writes model/
scripts/               Parity check, CPU timing, batch prediction
parity/                The 3 images used for the parity check
samples/               Unseen test photos (not from either dataset)
tests/                 pytest tests, including invalid inputs
```

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-username>/plant-disease-app.git
cd plant-disease-app

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

python app.py
```

Then open http://127.0.0.1:5000 in your browser. On a Mac, port 5000 is used
by AirPlay, so run `flask --app app run --port 5001` and open
http://127.0.0.1:5001 instead.

### Using it from a phone (same Wi-Fi)

```bash
flask --app app run --host 0.0.0.0 --port 5001
```

Find your laptop's local IP address (on a Mac: System Settings → Wi-Fi →
Details), then open `http://<that-address>:5001` on the phone. **Take photo**
opens the phone's camera.

## How to check it

```bash
pytest                                            # invalid-input and smoke tests
python scripts/parity_check.py                    # notebook vs app probabilities
python scripts/predict_folder.py samples          # results for unseen photos
python scripts/time_prediction.py samples/<photo>.jpg   # CPU time per prediction
```

## Re-exporting the model

Run `colab/export_cell.py` as the last cell of the training notebook. It
downloads `model_export.zip`; unzip it into `model/` and copy the three parity
images into `parity/`.

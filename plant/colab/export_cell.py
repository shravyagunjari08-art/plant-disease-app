# ============================================================
# EXPORT CELL: paste into your Colab notebook and run AFTER training.
# Assumes these already exist in the notebook:
#   model     - your trained EfficientNet-B0 (classifier[1] replaced)
#   train_ds  - the torchvision ImageFolder used for training
#   PARITY_IMAGES - list of 3 image paths (also copy them into the repo's parity/ folder)
# ============================================================
import datetime
import json
import os
import shutil

import torch
import torchvision
from PIL import Image
from torchvision import transforms

EXPORT_DIR = "export"
os.makedirs(EXPORT_DIR, exist_ok=True)

# 1. The evaluation transform. It MUST be identical to build_transform() in inference.py.
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# 2. Weights: state_dict only, saved from the CPU copy of the model.
model = model.eval().cpu()
torch.save(model.state_dict(), f"{EXPORT_DIR}/model_weights.pt")

# 3. Labels, in the same order as the model's output neurons.
labels = [name for name, idx in sorted(train_ds.class_to_idx.items(), key=lambda kv: kv[1])]
with open(f"{EXPORT_DIR}/labels.json", "w") as f:
    json.dump(labels, f, indent=2)

# 4. Configuration: everything needed to rebuild the model and preprocess an image.
config = {
    "architecture": "efficientnet_b0",
    "library": "torchvision",
    "num_classes": len(labels),
    "image_size": IMAGE_SIZE,
    "mean": MEAN,
    "std": STD,
    "confidence_threshold": 0.5,
    "torch_version": torch.__version__,
    "torchvision_version": torchvision.__version__,
    "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
}
with open(f"{EXPORT_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=2)

# 5. Parity reference: notebook probabilities for 3 fixed images.
parity = {}
with torch.no_grad():
    for path in PARITY_IMAGES:
        img = Image.open(path).convert("RGB")
        probs = torch.softmax(model(eval_transform(img).unsqueeze(0)), dim=1)[0]
        parity[os.path.basename(path)] = {
            "top_label": labels[int(probs.argmax())],
            "probabilities": [round(float(p), 6) for p in probs],
        }
with open(f"{EXPORT_DIR}/parity_reference.json", "w") as f:
    json.dump(parity, f, indent=2)

# 6. Zip and download.
shutil.make_archive("model_export", "zip", EXPORT_DIR)
print("Exported:", os.listdir(EXPORT_DIR))
from google.colab import files
files.download("model_export.zip")

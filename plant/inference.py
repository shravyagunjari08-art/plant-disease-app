"""Inference module.

Everything the app needs to turn an image into predictions lives here, so the
same code is used by the Flask routes, the parity check and the timing script.
The model is loaded once, when Predictor() is created, not on every request.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms

MODEL_DIR = Path(__file__).resolve().parent / "model"


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a readable image."""


def build_model(config):
    """Rebuild the exact architecture used in the notebook (weights loaded separately)."""
    if config.get("library", "torchvision") == "timm":
        import timm
        return timm.create_model(config["architecture"], pretrained=False,
                                 num_classes=config["num_classes"], **config.get("timm_kwargs", {}))
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, config["num_classes"])
    return model


def build_transform(config):
    """Must match the notebook's evaluation transform exactly, or parity fails."""
    size = config["image_size"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(config["mean"], config["std"]),
    ])


def pretty_label(raw):
    """'Tomato___Tomato_Yellow_Leaf_Curl_Virus' -> 'Tomato: yellow leaf curl virus'."""
    crop, _, condition = raw.partition("___")
    crop = crop.replace("_", " ").replace(",", "").strip()
    condition = condition.replace("_", " ").strip().lower() or raw
    first_word = crop.split()[0].lower()
    if condition.startswith(first_word + " "):
        condition = condition[len(first_word) + 1:]
    return f"{crop}: {condition}"


def crop_of(raw):
    return raw.partition("___")[0].replace("_", " ").replace(",", "").strip()


def photo_quality(img):
    """Simple checks for photos that are likely to give poor results."""
    warnings = []
    width, height = img.size
    if min(width, height) < 150:
        warnings.append(f"The photo is very small ({width}×{height}). A larger, closer photo works better.")

    gray = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    brightness = gray.mean()
    if brightness < 45:
        warnings.append("The photo is very dark. Try again in better light.")
    elif brightness > 220:
        warnings.append("The photo is very bright or washed out. Try again out of direct sunlight.")

    # variance of the Laplacian: low values mean few sharp edges, i.e. a blurry photo
    laplacian = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                 - gray[1:-1, :-2] - gray[1:-1, 2:])
    if laplacian.var() < 40:
        warnings.append("The photo looks blurry. Hold the phone still and tap the leaf to focus.")
    return warnings


class Predictor:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.labels = json.loads((model_dir / "labels.json").read_text())
        if len(self.labels) != self.config["num_classes"]:
            raise ValueError(f"labels.json has {len(self.labels)} labels but config.json "
                             f"says num_classes={self.config['num_classes']}")
        self.threshold = self.config.get("confidence_threshold", 0.5)
        self.transform = build_transform(self.config)
        self.model = build_model(self.config)
        state = torch.load(model_dir / "model_weights.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @staticmethod
    def load_image(source):
        """Open a path or file-like object as RGB, or raise InvalidImageError."""
        try:
            img = Image.open(source)
            img.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Not a readable image") from exc
        return img.convert("RGB")

    @torch.no_grad()
    def predict_proba(self, img):
        x = self.transform(img).unsqueeze(0)
        return torch.softmax(self.model(x), dim=1)[0].numpy()

    def predict(self, img, top_k=3, allowed=None):
        """Top-k prediction. `allowed` limits the answer to some classes (e.g. one crop)."""
        probs = self.predict_proba(img)
        if allowed:
            mask = np.zeros_like(probs)
            mask[allowed] = 1
            probs = probs * mask / (probs * mask).sum()
            top_k = min(top_k, len(allowed))

        order = np.argsort(probs)[::-1][:top_k]
        top = [{"label": self.labels[i], "name": pretty_label(self.labels[i]), "probability": float(probs[i])}
               for i in order]
        return {
            "top": top,
            "confident": top[0]["probability"] >= self.threshold,
            "threshold": self.threshold,
            "probabilities": {self.labels[i]: float(p) for i, p in enumerate(probs)},
        }

    def _cam_layer(self):
        if self.config.get("library") == "timm":
            return self.model.blocks[-1]
        return self.model.features[-1]

    def heatmap(self, img, class_index):
        """Grad-CAM: which parts of the image pushed the model towards this class (0-1, image size)."""
        x = self.transform(img).unsqueeze(0)
        saved = {}

        def hook(module, inputs, output):
            saved["act"] = output
            output.register_hook(lambda grad: saved.__setitem__("grad", grad))

        handle = self._cam_layer().register_forward_hook(hook)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                self.model.zero_grad()
                logits[0, class_index].backward()
        finally:
            handle.remove()

        act, grad = saved["act"].detach(), saved["grad"].detach()
        if act.dim() == 3:   # transformer tokens -> 2D grid, dropping the class token(s)
            n = getattr(self.model, "num_prefix_tokens", 1)
            act, grad = act[:, n:], grad[:, n:]
            side = int(act.shape[1] ** 0.5)
            act = act.reshape(1, side, side, -1).permute(0, 3, 1, 2)
            grad = grad.reshape(1, side, side, -1).permute(0, 3, 1, 2)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1))[0]
        cam = cam / (cam.max() + 1e-8)
        cam_img = Image.fromarray((cam.numpy() * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
        return np.asarray(cam_img, dtype=np.float32) / 255

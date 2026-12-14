"""Run the model on every image in a folder (e.g. samples/) and print a table.
Useful for the 'unseen inputs' evidence. Usage: python scripts/predict_folder.py samples
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference import InvalidImageError, Predictor  # noqa: E402


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "samples")
    predictor = Predictor()
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        try:
            result = predictor.predict(predictor.load_image(path))
        except InvalidImageError:
            print(f"{path.name:<30} not a readable image")
            continue
        top = result["top"]
        flag = "" if result["confident"] else "  (low confidence)"
        tops = "; ".join(f"{t['name']} {t['probability']:.3f}" for t in top)
        print(f"{path.name:<30} {tops}{flag}")


if __name__ == "__main__":
    main()

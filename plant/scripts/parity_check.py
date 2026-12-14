"""Parity check: do the notebook and the app give the same probabilities?

Sends each image in parity/ through the real Flask route (/api/predict) and
compares every class probability with model/parity_reference.json.
Usage: python scripts/parity_check.py [--tolerance 0.001]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app, predictor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    reference = json.loads((ROOT / "model" / "parity_reference.json").read_text())
    client = app.test_client()
    all_ok = True

    print(f"{'Image':<28}{'Top class':<38}{'Notebook':>10}{'App':>10}{'Max diff':>12}  Result")
    for filename, ref in reference.items():
        path = ROOT / "parity" / filename
        with open(path, "rb") as f:
            resp = client.post("/api/predict", data={"image": (f, filename)}, content_type="multipart/form-data")
        if resp.status_code != 200:
            print(f"{filename:<28}request failed: {resp.get_json()}")
            all_ok = False
            continue
        app_probs = [resp.get_json()["probabilities"][label] for label in predictor.labels]
        nb_probs = ref["probabilities"]
        max_diff = max(abs(a - b) for a, b in zip(app_probs, nb_probs))
        top = ref["top_label"]
        i = predictor.labels.index(top)
        ok = max_diff <= args.tolerance
        all_ok &= ok
        print(f"{filename:<28}{top:<38}{nb_probs[i]:>10.4f}{app_probs[i]:>10.4f}{max_diff:>12.2e}  {'PASS' if ok else 'FAIL'}")

    print("\nAll images match to within", args.tolerance, "" if all_ok else "-- NO, see FAIL rows")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

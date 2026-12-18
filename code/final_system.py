import sys
from pathlib import Path

import joblib
import pandas as pd

from detect_cracks import RESULTS_DIR, annotate, detect, get_client
from train_risk_model import FEATURES

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULTS = {"days_since_maintenance": 90, "vibration": 3.0, "temperature": 30.0}


def risk_level(score):
    if score < 30:
        return "LOW", "Routine inspection"
    if score < 60:
        return "MEDIUM", "Schedule inspection within 2 weeks"
    return "HIGH", "Immediate maintenance / speed restriction review"


def fake_detect(path):
    """Demo only - NOT real model output."""
    n = sum(map(ord, path.stem)) % 4
    preds = [{"x": 200 + 60 * i, "y": 150, "width": 80 + 20 * i, "height": 30,
              "confidence": 0.8 - 0.1 * i, "class": "crack"} for i in range(n)]
    return preds, (640, 480)


def load_log():
    f = ROOT / "maintenance" / "maintenance_log.csv"
    return pd.read_csv(f).set_index("image").to_dict("index") if f.exists() else {}


def main():
    demo = "--demo" in sys.argv
    model_file = ROOT / "models" / "risk_model.joblib"
    if not model_file.exists():
        sys.exit("Run python code/train_risk_model.py first.")
    model = joblib.load(model_file)
    client = None if demo else get_client()
    log = load_log()

    images = sorted(p for p in (ROOT / "test_images").iterdir() if p.suffix.lower() in IMG_EXT)
    if not images:
        sys.exit("Put some track images in test_images/ first.")

    rows = []
    for img in images:
        preds, (w, h) = fake_detect(img) if demo else detect(img, client)
        areas = [p["width"] * p["height"] / (w * h) * 100 for p in preds]
        extra = {**DEFAULTS, **log.get(img.name, {})}
        feats = {
            "crack_count": len(preds),
            "max_crack_area": max(areas, default=0.0),
            "average_confidence": sum(p["confidence"] for p in preds) / len(preds) if preds else 0.0,
            "days_since_maintenance": extra["days_since_maintenance"],
            "vibration": extra["vibration"],
            "temperature": extra["temperature"],
        }
        score = float(model.predict(pd.DataFrame([feats])[FEATURES])[0])
        level, action = risk_level(score)
        if not demo:
            annotate(img, preds, RESULTS_DIR / f"{img.stem}_detected.png")
        rows.append({"image": img.name, **feats, "risk_score": round(score, 1),
                     "risk_level": level, "recommended_action": action})
        print(f"{img.name:25s} cracks={len(preds)}  risk={score:5.1f}  {level}")

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "report.csv", index=False)
    print(f"\nReport saved to {RESULTS_DIR / 'report.csv'}")


if __name__ == "__main__":
    main()

import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

MODEL_ID = "railway-track-crack-model-r4ytj/1"   # workspace: advaits-workspace-ajswu
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def get_client():
    from inference_sdk import InferenceHTTPClient
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set the ROBOFLOW_API_KEY environment variable first.")
    return InferenceHTTPClient(api_url="https://detect.roboflow.com", api_key=key)


def detect(image_path, client=None, confidence=0.3):
    """Return (list_of_predictions, (img_w, img_h))."""
    client = client or get_client()
    result = client.infer(str(image_path), model_id=MODEL_ID)
    preds = [p for p in result.get("predictions", []) if p.get("confidence", 0) >= confidence]
    w, h = Image.open(image_path).size
    return preds, (w, h)


def annotate(image_path, preds, out_path):
    """Draw boxes (center x/y + width/height, Roboflow format) and save."""
    img = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(img)
    for p in preds:
        x0, y0 = p["x"] - p["width"] / 2, p["y"] - p["height"] / 2
        x1, y1 = p["x"] + p["width"] / 2, p["y"] + p["height"] / 2
        d.rectangle([x0, y0, x1, y1], outline="red", width=3)
        d.text((x0 + 3, max(y0 - 12, 0)), f'{p.get("class", "crack")} {p["confidence"]:.2f}', fill="red")
    RESULTS_DIR.mkdir(exist_ok=True)
    img.save(out_path)
    return out_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python code/detect_cracks.py <image_path>")
    path = Path(sys.argv[1])
    predictions, size = detect(path)
    out = annotate(path, predictions, RESULTS_DIR / f"{path.stem}_detected.png")
    print(f"{len(predictions)} crack(s) found. Saved: {out}")
    for p in predictions:
        print(f'  {p.get("class")}: conf={p["confidence"]:.2f}, box={p["width"]:.0f}x{p["height"]:.0f}px')

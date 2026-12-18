
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["crack_count", "max_crack_area", "average_confidence",
            "days_since_maintenance", "vibration", "temperature"]


def make_synthetic(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "crack_count": rng.integers(0, 11, n),
        "max_crack_area": rng.uniform(0, 50, n),          
        
        "average_confidence": rng.uniform(0, 1, n),
        "days_since_maintenance": rng.integers(0, 366, n),
        "vibration": rng.uniform(0, 10, n),               
        "temperature": rng.uniform(10, 60, n),            
    })
    has = (df.crack_count > 0).astype(float)
    risk = (has * (5 * df.crack_count + 1.2 * df.max_crack_area + 10 * df.average_confidence)
            + 0.05 * df.days_since_maintenance
            + 2.0 * df.vibration
            + 0.15 * np.clip(df.temperature - 35, 0, None)
            + rng.normal(0, 3, n))
    df["risk"] = np.clip(risk, 0, 100)
    return df


if __name__ == "__main__":
    df = make_synthetic()
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df["risk"], test_size=0.2, random_state=1)
    model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=-1).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"MAE: {mean_absolute_error(y_te, pred):.2f}   R2: {r2_score(y_te, pred):.3f}")
    print("Feature importance:")
    for f, v in sorted(zip(FEATURES, model.feature_importances_), key=lambda t: -t[1]):
        print(f"  {f:24s}{v:.3f}")
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "maintenance").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "risk_model.joblib")
    df.head(200).to_csv(ROOT / "maintenance" / "synthetic_sample.csv", index=False)
    print("Saved models/risk_model.joblib")

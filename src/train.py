from __future__ import annotations

from pathlib import Path
import yaml
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "params.yaml"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"


def load_params() -> dict:
    with open(PARAMS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    params = load_params()
    C = float(params["model"]["C"])
    max_iter = int(params["model"]["max_iter"])
    random_state = int(params["data"]["random_state"])

    ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)),
        ]
    )

    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

    print(f"[train] model saved: {MODEL_PATH}")
    print(f"[train] train rows: {len(df)}")


if __name__ == "__main__":
    main()

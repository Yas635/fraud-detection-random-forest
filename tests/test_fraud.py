import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fraud_model import FEATURES, fraud_probability, load_artifacts  # noqa: E402
from train import train  # noqa: E402


def synthetic_dataset(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    X["Time"] = rng.uniform(0, 170000, n)
    X["Amount"] = rng.exponential(80, n)
    y = (rng.random(n) < 0.05).astype(int)
    X.loc[y == 1, ["V1", "V2", "V3"]] += 3.0  # les fraudes sont séparables
    X["Class"] = y
    return X


def test_training_pipeline_on_synthetic_data(tmp_path):
    csv = tmp_path / "data.csv"
    synthetic_dataset().to_csv(csv, index=False)
    metrics = train(csv, tmp_path / "models", use_smote=False, verbose=False)
    assert metrics["roc_auc"] > 0.9
    assert (tmp_path / "models" / "random_forest_model.pkl").exists()
    assert (tmp_path / "models" / "metrics.json").exists()


def test_shipped_model_returns_probabilities():
    model, scaler = load_artifacts()
    df = pd.read_csv(ROOT / "examples" / "sample_transactions.csv")
    p = fraud_probability(df, model, scaler)
    assert len(p) == len(df) and ((p >= 0) & (p <= 1)).all()


def test_missing_columns_are_reported():
    model, scaler = load_artifacts()
    try:
        fraud_probability(pd.DataFrame({"Time": [1.0]}), model, scaler)
    except ValueError as exc:
        assert "Colonnes manquantes" in str(exc)
    else:
        raise AssertionError("ValueError attendue")

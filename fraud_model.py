"""Fonctions communes : colonnes attendues, chargement du modèle, prédiction."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Jeu de données « Credit Card Fraud Detection » : Time, V1..V28 (composantes PCA anonymisées), Amount
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SCALED_COLUMNS = ["Time", "Amount"]
MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_THRESHOLD = 0.5


def load_artifacts(model_dir=MODEL_DIR):
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "random_forest_model.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    return model, scaler


def fraud_probability(df: pd.DataFrame, model, scaler) -> np.ndarray:
    """Probabilité de fraude pour chaque ligne d'un DataFrame contenant FEATURES."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing[:5]}{'...' if len(missing) > 5 else ''}")
    X = df[FEATURES].astype(float).copy()
    X[SCALED_COLUMNS] = scaler.transform(X[SCALED_COLUMNS])
    return model.predict_proba(X)[:, 1]

"""Entraîne un Random Forest de détection de fraude (avec SMOTE) et l'évalue.

Usage : python train.py --data data/creditcard.csv
"""
import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fraud_model import FEATURES, SCALED_COLUMNS


def train(csv_path, out_dir="models", use_smote=True, threshold=0.5, verbose=True):
    df = pd.read_csv(csv_path)
    X, y = df[FEATURES].copy(), df["Class"]
    if verbose:
        print(f"Données : {df.shape} | fraudes : {int(y.sum())} ({y.mean():.3%})")

    # 1) Découpage AVANT toute transformation (évite la fuite d'information)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # 2) Standardisation ajustée sur l'entraînement uniquement
    scaler = StandardScaler().fit(X_train[SCALED_COLUMNS])
    X_train[SCALED_COLUMNS] = scaler.transform(X_train[SCALED_COLUMNS])
    X_test[SCALED_COLUMNS] = scaler.transform(X_test[SCALED_COLUMNS])

    # 3) SMOTE sur l'entraînement uniquement (jamais sur le test)
    if use_smote:
        from imblearn.over_sampling import SMOTE

        X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 4) Évaluation : sur des classes très déséquilibrées, l'accuracy ne dit presque rien.
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),          # calculé sur les probabilités
        "pr_auc": float(average_precision_score(y_test, proba)),  # plus parlant que le ROC-AUC ici
        "precision_fraud": float(report["1"]["precision"]),
        "recall_fraud": float(report["1"]["recall"]),
        "f1_fraud": float(report["1"]["f1-score"]),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "threshold": threshold,
        "test_size": int(len(y_test)),
    }
    if verbose:
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred, zero_division=0))
        print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "random_forest_model.pkl"))
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="models")
    parser.add_argument("--no-smote", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    train(args.data, args.out, use_smote=not args.no_smote, threshold=args.threshold)

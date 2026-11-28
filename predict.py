"""Prédit la fraude pour les transactions d'un fichier CSV.

Usage : python predict.py examples/sample_transactions.csv [--threshold 0.5]
Le CSV doit contenir les colonnes Time, V1..V28 et Amount.
"""
import argparse

import pandas as pd

from fraud_model import DEFAULT_THRESHOLD, fraud_probability, load_artifacts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    model, scaler = load_artifacts()
    df = pd.read_csv(args.csv)
    for i, p in enumerate(fraud_probability(df, model, scaler)):
        verdict = "🚨 FRAUDE probable" if p >= args.threshold else "💳 Transaction normale"
        print(f"Ligne {i}: probabilité de fraude = {p:.1%}  ->  {verdict}")

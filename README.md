# Détection de fraude bancaire (Random Forest + SMOTE)

Projet de Machine Learning qui détecte les transactions frauduleuses par carte bancaire, avec un **Random Forest** entraîné sur des données très déséquilibrées (**SMOTE**), et une **interface de bureau (PyQt6)** qui simule un GAB avec alerte e-mail.

## Principe

1. **Données** : jeu public « Credit Card Fraud Detection » (voir [`data/README.md`](data/README.md)). Les fraudes représentent environ 0,17 % des transactions.
2. **Prétraitement** : découpage 70/30 stratifié **avant** toute transformation, standardisation de `Time` et `Amount` ajustée sur l'entraînement uniquement.
3. **Déséquilibre** : SMOTE appliqué à l'entraînement uniquement (jamais au test).
4. **Modèle** : Random Forest (100 arbres).
5. **Évaluation** : matrice de confusion, précision / rappel / F1 sur la classe « fraude », ROC-AUC calculé sur les probabilités, et PR-AUC (plus parlant que le ROC-AUC quand la classe positive est très rare). Le seuil de décision est réglable.

## Résultats

Lancez l'entraînement pour obtenir vos chiffres : ils sont affichés et enregistrés dans `models/metrics.json`.

| Métrique (classe fraude) | Valeur |
|---|---|
| Précision | à compléter |
| Rappel | à compléter |
| F1-score | à compléter |
| PR-AUC | à compléter |

> En détection de fraude, le **rappel** (fraudes détectées) et la **précision** (fausses alertes) comptent bien plus que l'accuracy.

## Installation et utilisation

```bash
pip install -r requirements.txt

# Entraîner (nécessite data/creditcard.csv)
python train.py --data data/creditcard.csv

# Prédire à partir d'un CSV (colonnes Time, V1..V28, Amount)
python predict.py examples/sample_transactions.csv

# Interface GAB
python app.py
```

Des fichiers `models/*.pkl` sont fournis pour tester la prédiction sans entraîner. Ils ont été créés avec une version précédente du script (standardisation ajustée avant le découpage) : ré-entraînez pour obtenir des résultats strictement comparables à la méthode décrite ci-dessus. `examples/sample_transactions.csv` contient 2 lignes **synthétiques** qui illustrent seulement le format, leur verdict n'a pas de sens.

Tests : `pytest` (utilise des données synthétiques, sans le vrai jeu de données).

### Alerte e-mail (facultatif)

Définissez `FRAUD_ALERT_SENDER`, `FRAUD_ALERT_PASSWORD` (mot de passe d'application) et `FRAUD_ALERT_RECEIVER` (voir `.env.example`). Sans ces variables, l'alerte est désactivée et l'interface fonctionne normalement.

## Structure

```
fraud_model.py   colonnes attendues, chargement du modèle, probabilité de fraude
train.py         entraînement et évaluation
predict.py       prédiction sur un fichier CSV
app.py           interface GAB (PyQt6)
tests/           tests (données synthétiques)
models/          modèle et scaler (.pkl)
```

## Limites

- Les variables `V1`–`V28` sont anonymisées : le modèle ne peut pas être expliqué en termes métier.
- L'interface demande de saisir 30 valeurs à la main : c'est une démonstration, pas un outil de production.
- Un modèle entraîné sur un jeu de données public ne se généralise pas tel quel à une vraie banque (dérive des fraudes, coût des fausses alertes).

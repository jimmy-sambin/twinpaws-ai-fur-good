# -*- coding: utf-8 -*-
"""
Semaine 1 - Pipeline de validation SANS FUITE
Concours Kaggle : PetFinder.my - AI Fur Good

Objectifs :
1. Charger les deux datasets starters (Adoption Prediction + Pawpularity)
2. EDA rapide : audit des donnees, cible long-stay, stats cles
3. Baselines LightGBM : GroupKFold(RescuerID) vs random split (mesurer l'ecart)
4. Calibration (isotonic) + Brier Score
5. Sauvegarde des resultats dans reports/

Usage :  python src/week1_validation.py [--data-dir DATA_DIR]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold, StratifiedKFold

RNG = 42

# ---------------------------------------------------------------- loaders
def load_adoption(data_dir: Path) -> pd.DataFrame:
    """Charge train.csv d'Adoption Prediction (14 993 profils)."""
    p = data_dir / "petfinder-adoption-prediction" / "train" / "train.csv"
    if not p.exists():
        sys.exit(f"Fichier introuvable : {p}")
    df = pd.read_csv(p)
    return df

# ---------------------------------------------------------------- features
TABULAR_NUM = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "MaturitySize",
               "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]
TABULAR_CAT = ["Type", "Gender", "Color1", "Color2", "Color3", "Breed1", "Breed2", "State"]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[TABULAR_NUM + TABULAR_CAT].copy()
    for c in TABULAR_CAT:
        X[c] = X[c].astype("category")
    # features simples derivees
    X["desc_len"] = df["Description"].fillna("").str.len() if "Description" in df else 0
    X["has_fee"] = (df["Fee"] > 0).astype(int)
    return X

def make_target(df: pd.DataFrame) -> np.ndarray:
    """Cible long-stay : AdoptionSpeed == 4 (aucune adoption apres 100 jours)."""
    return (df["AdoptionSpeed"] == 4).astype(int).values

# ---------------------------------------------------------------- eval
def cv_auc_groups(X, y, groups):
    """GroupKFold sur RescuerID : aucune fiche d'un meme sauveteur ne passe
    en validation si elle a ete vue en train (evite la fuite d'entite)."""
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        m = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                           num_leaves=31, min_child_samples=30,
                           random_state=RNG, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof

def cv_auc_random(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        m = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                           num_leaves=31, min_child_samples=30,
                           random_state=RNG, verbose=-1)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(__file__).resolve().parents[1] / "reports"
    out_dir.mkdir(exist_ok=True)
    results = {}

    # ---------------- EDA Adoption Prediction
    df = load_adoption(data_dir)
    print(f"[1] Adoption Prediction train : {df.shape}")
    y = make_target(df)
    print(f"    taux long-stay global : {y.mean():.1%}")
    print(f"    sauveteurs uniques    : {df['RescuerID'].nunique()}")
    results["shape"] = df.shape
    results["long_stay_rate"] = round(float(y.mean()), 4)
    results["n_rescuers"] = int(df["RescuerID"].nunique())

    # stats cles type EDA starter
    fee = df["Fee"]
    results["paid_listings"] = int((fee > 0).sum())
    results["median_paid_fee"] = float(fee[fee > 0].median()) if (fee > 0).any() else None
    print(f"    annonces payantes     : {results['paid_listings']} "
          f"(mediane {results['median_paid_fee']} MYR)")

    # ---------------- baselines
    X = build_features(df)
    groups = df["RescuerID"].values

    print("[2] CV GroupKFold(RescuerID)...")
    oof_g = cv_auc_groups(X, y, groups)
    auc_g = roc_auc_score(y, oof_g)
    print(f"    AUC = {auc_g:.4f}")

    print("[3] CV random (fuite attendue)...")
    oof_r = cv_auc_random(X, y)
    auc_r = roc_auc_score(y, oof_r)
    print(f"    AUC = {auc_r:.4f}  (ecart vs GroupKFold : +{auc_r - auc_g:.3f})")

    # ---------------- calibration
    print("[4] Calibration isotonic (5-fold, groupes)...")
    gkf = GroupKFold(n_splits=5)
    oof_cal = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        base = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                              num_leaves=31, min_child_samples=30,
                              random_state=RNG, verbose=-1)
        cal = CalibratedClassifierCV(base, method="isotonic", cv=3)
        cal.fit(X.iloc[tr], y[tr])
        oof_cal[va] = cal.predict_proba(X.iloc[va])[:, 1]
    brier = brier_score_loss(y, oof_cal)
    print(f"    Brier = {brier:.4f} | AUC calibree = {roc_auc_score(y, oof_cal):.4f}")

    results["auc_groupkfold"] = round(float(auc_g), 4)
    results["auc_random"] = round(float(auc_r), 4)
    results["leak_gap"] = round(float(auc_r - auc_g), 4)
    results["brier_calibrated"] = round(float(brier), 4)

    # ---------------- Pawpularity (audit simple)
    p = data_dir / "petfinder-pawpularity-score" / "train.csv"
    if p.exists():
        paw = pd.read_csv(p)
        print(f"[5] Pawpularity train : {paw.shape}, score moyen {paw['Pawpularity'].mean():.1f}")
        results["pawpularity_shape"] = paw.shape
        results["pawpularity_mean"] = round(float(paw["Pawpularity"].mean()), 2)

    out = out_dir / "week1_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResultats ecrits dans {out}")

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Module economique (Semaine 2) : risque calibre -> deficit financier MYR
Concours Kaggle : PetFinder.my - AI Fur Good

Principe (documente pour le writeup) :
1. Modele multiclasse sur AdoptionSpeed -> distribution de probabilites
   par animal (GroupKFold RescuerID)
2. Mapping jours de refuge attends (hypothese centre des intervalles officiels,
   long-stay majore a 180 j) : {0:1, 1:7, 2:30, 3:90, 4:180}
3. Cout MYR : nourriture 4 MYR/jour (fourchette refuges malaisiens 3-5),
   sterilisation 120 MYR one-off si non sterilisee
4. Simulation de parrainage sur predictions OOF : budget 1 000 MYR/mois
   finance 30 jours de nourriture (120 MYR) par animal -> 8 animaux/mois.
   Strategies comparees : aleatoire vs modele. Verite-terrain = duree reelle
   (AdoptionSpeed) issue des donnees, jamais les predictions.

Caches : reports/cache/{sentiment,meta}.parquet (lecture unique des JSON).

Usage :  python src/economic_module.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from features_v2 import (OUT_DIR, ROOT, TRAIN_CSV, build_matrix, lgbm,
                         load_sentiment)
from features_v3_image import load_metadata_aggregates

RNG = 42
CACHE = OUT_DIR / "cache"
DAYS_MAP = {0: 1, 1: 7, 2: 30, 3: 90, 4: 180}   # hypothese, documentee
FOOD_MYR_PER_DAY = 4.0
STERILIZATION_MYR = 120.0
BUDGET_MYR = 1000.0
PER_ANIMAL_MYR = 30 * FOOD_MYR_PER_DAY          # 120 MYR / animal / mois


def cached_frames(df: pd.DataFrame) -> tuple:
    CACHE.mkdir(exist_ok=True)
    sp, mp = CACHE / "sentiment.parquet", CACHE / "meta.parquet"
    if sp.exists():
        sent = pd.read_parquet(sp)
    else:
        print("    [cache] lecture des JSON de sentiment...")
        sent = load_sentiment(df)
        sent.to_parquet(sp)
    if mp.exists():
        meta = pd.read_parquet(mp)
    else:
        print("    [cache] lecture des 58k JSON metadata (une seule fois)...")
        meta = load_metadata_aggregates(df["PetID"], df["Type"])
        meta.to_parquet(mp)
    return sent, meta


def main():
    df = pd.read_csv(TRAIN_CSV)
    y_bin = (df["AdoptionSpeed"] == 4).astype(int).values
    y_speed = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    gkf = GroupKFold(n_splits=5)

    print("[1] caches sentiment + metadata...")
    sent, meta = cached_frames(df)

    print("[2] matrice (tabulaire + sentiment + metadata, sans TF-IDF)...")
    text_stats = pd.DataFrame({
        "desc_chars": df["Description"].fillna("").astype(str).str.len(),
        "desc_words": df["Description"].fillna("").astype(str).str.split().str.len(),
    }, index=df.index)
    X = pd.concat([build_matrix(df), sent, text_stats, meta], axis=1)
    print(f"    {X.shape}")

    # ---------- modele multiclasse duree de sejour
    print("[3] modele multiclasse AdoptionSpeed (GroupKFold)...")
    probs = np.zeros((len(df), 5))
    for tr, va in gkf.split(X, y_speed, groups):
        m = lgbm().fit(X.iloc[tr], y_speed[tr])
        probs[va] = m.predict_proba(X.iloc[va])
    ll = log_loss(y_speed, probs, labels=[0, 1, 2, 3, 4])
    exp_days = probs @ np.array([DAYS_MAP[i] for i in range(5)])
    print(f"    log_loss = {ll:.4f}")

    # ---------- couts individuels
    sterilized = (df["Sterilized"] == 1).values
    expected_cost = exp_days * FOOD_MYR_PER_DAY + \
        np.where(sterilized, 0.0, STERILIZATION_MYR)
    print(f"[4] cout attendu : mediane {np.median(expected_cost):.0f} MYR, "
          f"p90 {np.percentile(expected_cost, 90):.0f} MYR")

    # ---------- fusion avec le risque long-stay calibre v3 (OOF)
    oof3 = pd.read_csv(OUT_DIR / "oof_v3.csv")
    assert (oof3["PetID"] == df["PetID"]).all()
    p_long = oof3["p_cal"].values

    # priorite composite : risque long-stay (principal) x duree attendue
    priority = p_long * exp_days

    # ---------- simulation de parrainage
    print("[5] simulation : budget 1 000 MYR/mois, 120 MYR/animal -> "
          f"{int(BUDGET_MYR // PER_ANIMAL_MYR)} animaux")
    n_sel = int(BUDGET_MYR // PER_ANIMAL_MYR)
    actual_days = np.array([DAYS_MAP[s] for s in y_speed], dtype=float)
    # verite-terrain : jours de refuge reels (estimes par palier officiel)

    def funded_days(idx):
        """Jours de refuge reels couverts par le financement (cap 30 j)."""
        return float(np.minimum(actual_days[idx], 30).sum())

    rng = np.random.default_rng(RNG)
    n = len(df)
    rand_scores = []
    for _ in range(200):
        idx = rng.choice(n, size=n_sel, replace=False)
        rand_scores.append(funded_days(idx))
    rand_mean, rand_std = np.mean(rand_scores), np.std(rand_scores)

    ours_idx = np.argsort(priority)[::-1][:n_sel]
    ours = funded_days(ours_idx)
    lowrisk_idx = np.argsort(priority)[:n_sel]      # anti-exemple : les plus vus
    lowrisk = funded_days(lowrisk_idx)

    uplift_vs_rand = (ours / rand_mean - 1) * 100
    longstay_share = y_bin[ours_idx].mean()          # % vrais long-stay finance
    longstay_base = y_bin.mean()
    print(f"    aleatoire      : {rand_mean:.0f} j couverts (±{rand_std:.0f})")
    print(f"    anti-exemple   : {lowrisk:.0f} j couverts")
    print(f"    NOTRE modele   : {ours:.0f} j couverts  -> +{uplift_vs_rand:.0f}% "
          f"vs aleatoire")
    print(f"    part de vrais long-stay finances : {longstay_share:.0%} "
          f"(base {longstay_base:.0%})")

    # ---------- livrables
    out = pd.DataFrame({
        "PetID": df["PetID"], "Type": df["Type"], "Age": df["Age"],
        "p_longstay_cal": p_long.round(4),
        "expected_days": exp_days.round(1),
        "expected_cost_myr": expected_cost.round(0),
        "priority": priority.round(2),
    }).sort_values("priority", ascending=False)
    out.to_csv(OUT_DIR / "funding_priority.csv", index=False)

    results = {
        "multiclass_log_loss": round(float(ll), 4),
        "expected_cost_median_myr": float(np.median(expected_cost)),
        "expected_cost_p90_myr": float(np.percentile(expected_cost, 90)),
        "sim_budget_myr": BUDGET_MYR, "sim_n_animals": n_sel,
        "days_covered_random": round(float(rand_mean), 1),
        "days_covered_model": round(float(ours), 1),
        "uplift_vs_random_pct": round(float(uplift_vs_rand), 1),
        "funded_true_longstay_rate": round(float(longstay_share), 3),
        "base_longstay_rate": round(float(longstay_base), 3),
        "assumptions": {
            "days_map": DAYS_MAP,
            "food_myr_per_day": FOOD_MYR_PER_DAY,
            "sterilization_myr": STERILIZATION_MYR,
            "per_animal_myr_monthly": PER_ANIMAL_MYR,
        },
    }
    (OUT_DIR / "economic_module_results.json").write_text(json.dumps(results, indent=2))
    print(f"[6] -> funding_priority.csv + economic_module_results.json")

    joblib.dump({"multiclass_probas_oof": probs, "expected_days": exp_days,
                 "expected_cost": expected_cost, "priority": priority},
                OUT_DIR / "economic_oof.joblib")


if __name__ == "__main__":
    main()

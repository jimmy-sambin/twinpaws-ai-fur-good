# -*- coding: utf-8 -*-
"""
Features v3 : v2 (texte+sentiment) + METADONNEES IMAGES (Google Vision)
Concours Kaggle : PetFinder.my - AI Fur Good

Nouveautes vs v2 (agregats par PetID sur toutes ses photos) :
- confiance du top label (photo montre bien un animal)
- scores cat/dog max -> incoherence espece declaree vs detectee
- labels age (kitten/puppy), yeux/visage
- couleurs dominantes (fraction pixels de la couleur principale, colorfulness)
- hints de recadrage (importance)

Usage :  python src/features_v3_image.py
"""
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from features_v2 import (OUT_DIR, SENT_DIR, TABULAR_CAT, TABULAR_NUM,
                         build_matrix, load_sentiment, lgbm)

RNG = 42
ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv"
META_DIR = ROOT / "data" / "petfinder-adoption-prediction" / "train_metadata"

AGE_LABELS = {"kitten", "puppy", "young", "baby", "cub"}
FACE_LABELS = {"eye", "face", "head", "nose", "whiskers", "fur", "snout"}


def load_metadata_aggregates(pet_ids: pd.Series, pet_types: pd.Series) -> pd.DataFrame:
    """Parcours train_metadata/*.json une seule fois et agrege par PetID.
    pet_types : Type (1=chien, 2=chat) pour la coherence espece."""
    groups = {}
    for p in META_DIR.glob("*.json"):
        pid = p.stem.rsplit("-", 1)[0]
        groups.setdefault(pid, []).append(p)

    rows = []
    for pet_id in pet_ids:
        files = groups.get(pet_id, [])
        n = len(files)
        if n == 0:
            rows.append({
                "meta_n_images": 0, "meta_top1_score_mean": np.nan,
                "meta_cat_score_max": 0.0, "meta_dog_score_max": 0.0,
                "meta_age_label_max": 0.0, "meta_face_label_max": 0.0,
                "meta_main_color_frac_mean": np.nan,
                "meta_colorfulness_mean": np.nan,
                "meta_crop_importance_mean": np.nan,
                "meta_label_diversity": 0.0,
            })
            continue

        top_scores, cat_max, dog_max = [], 0.0, 0.0
        age_max, face_max = 0.0, 0.0
        color_fracs, colorfulness, crop_imps = [], [], []
        label_counts = Counter()

        for p in files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            labels = d.get("labelAnnotations", [])
            if labels:
                top_scores.append(labels[0].get("score", np.nan))
                for lab in labels:
                    desc = (lab.get("description") or "").lower()
                    s = lab.get("score", 0.0)
                    label_counts[desc] += 1
                    if desc == "cat":
                        cat_max = max(cat_max, s)
                    elif desc == "dog":
                        dog_max = max(dog_max, s)
                    elif desc in AGE_LABELS:
                        age_max = max(age_max, s)
                    elif desc in FACE_LABELS:
                        face_max = max(face_max, s)
            props = d.get("imagePropertiesAnnotation", {})
            colors = props.get("dominantColors", {}).get("colors", [])
            if colors:
                main = colors[0]
                color_fracs.append(main.get("pixelFraction", np.nan))
                colorfulness.append(min(1.0, len(colors) / 10.0))
            ch = d.get("cropHintsAnnotation", {}).get("cropHints", [])
            if ch:
                crop_imps.append(ch[0].get("importanceFraction", np.nan))

        rows.append({
            "meta_n_images": n,
            "meta_top1_score_mean": float(np.nanmean(top_scores)) if top_scores else np.nan,
            "meta_cat_score_max": cat_max, "meta_dog_score_max": dog_max,
            "meta_age_label_max": age_max, "meta_face_label_max": face_max,
            "meta_main_color_frac_mean": float(np.nanmean(color_fracs)) if color_fracs else np.nan,
            "meta_colorfulness_mean": float(np.nanmean(colorfulness)) if colorfulness else np.nan,
            "meta_crop_importance_mean": float(np.nanmean(crop_imps)) if crop_imps else np.nan,
            "meta_label_diversity": float(len(label_counts) / n),
        })

    meta = pd.DataFrame(rows, index=pet_ids.index)
    # incoherence espece declaree vs detectee (Type: 1=chien, 2=chat)
    declared = pet_types.values
    detected = np.where(meta["meta_cat_score_max"] >= meta["meta_dog_score_max"], 2, 1)
    no_detect = (meta["meta_dog_score_max"] + meta["meta_cat_score_max"]) == 0
    meta["meta_species_mismatch"] = np.where(no_detect, 0.0, (detected != declared).astype(float))
    return meta


def main():
    df = pd.read_csv(TRAIN_CSV)
    y = (df["AdoptionSpeed"] == 4).astype(int).values
    groups = df["RescuerID"].values
    print(f"[1] train : {df.shape}, long-stay {y.mean():.1%}")

    print("[2] sentiments...")
    sent = load_sentiment(df)

    print("[3] TF-IDF + SVD (reutilise logique v2)...")
    from features_v2 import text_features
    text_feats, vectorizers = text_features(df, sent)

    print("[4] metadonnees images (58k JSON, lecture unique)...")
    meta = load_metadata_aggregates(df["PetID"], df["Type"])
    cov = (meta["meta_n_images"] > 0).mean()
    print(f"    couverture metadata : {cov:.1%}")

    X = pd.concat([build_matrix(df), text_feats, meta], axis=1)
    print(f"[5] matrice finale : {X.shape}")

    print("[6] GroupKFold(RescuerID) x5...")
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for i, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = lgbm()
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        print(f"    fold {i + 1} ok")
    auc = roc_auc_score(y, oof)
    print(f"[7] AUC GroupKFold = {auc:.4f}")

    oof_cal = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        cal = CalibratedClassifierCV(lgbm(), method="isotonic", cv=3)
        cal.fit(X.iloc[tr], y[tr])
        oof_cal[va] = cal.predict_proba(X.iloc[va])[:, 1]
    auc_cal = roc_auc_score(y, oof_cal)
    brier = brier_score_loss(y, oof_cal)
    print(f"[8] AUC calibree = {auc_cal:.4f} | Brier = {brier:.4f}")

    m = lgbm().fit(X, y)
    imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_meta = (imp / imp.sum() * 100)[[c for c in imp.index if c.startswith("meta_")]]
    top_meta = top_meta.sort_values(ascending=False).head(10).round(2)
    print("[9] Importance features metadata (share of gain %) :")
    for k, v in top_meta.items():
        print(f"    {k}: {v}")

    np.save(OUT_DIR / "oof_calibrated_v3.npy", oof_cal)
    pd.DataFrame({"PetID": df["PetID"], "y": y, "p_oof": oof,
                  "p_cal": oof_cal}).to_csv(OUT_DIR / "oof_v3.csv", index=False)
    joblib.dump({"model": m, "vectorizers": vectorizers},
                OUT_DIR / "model_v3.joblib")
    results = {
        "matrix_shape": list(X.shape),
        "auc_groupkfold": round(float(auc), 4),
        "auc_calibrated": round(float(auc_cal), 4),
        "brier": round(float(brier), 4),
        "metadata_coverage": round(float(cov), 4),
        "top_meta_features": {k: float(v) for k, v in top_meta.items()},
    }
    (OUT_DIR / "features_v3_results.json").write_text(json.dumps(results, indent=2))
    print(f"[10] Resultats -> {OUT_DIR / 'features_v3_results.json'}")


if __name__ == "__main__":
    main()

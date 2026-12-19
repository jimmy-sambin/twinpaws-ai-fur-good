# -*- coding: utf-8 -*-
"""
Features v2 : enrichissement TEXTE + SENTIMENT + stats sauveteur (sans fuite)
Concours Kaggle : PetFinder.my - AI Fur Good

Pipeline :
1. train.csv + train_sentiment/*.json (documentSentiment, langue, entites)
2. Features texte : longueurs, sentiment, TF-IDF (word 1-2g + char 3-5g) -> SVD
3. Stats sauveteur SANS cible : nb d'annonces (le mean-target serait une fuite
   en GroupKFold car les groupes restent entiers)
4. GroupKFold(RescuerID) : AUC + calibration isotonic + Brier + error analysis
5. OOF sauvegarde (npy + csv) pour la suite (matching, demo)

Usage :  python src/features_v2.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

RNG = 42
ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv"
SENT_DIR = ROOT / "data" / "petfinder-adoption-prediction" / "train_sentiment"
OUT_DIR = ROOT / "reports"

TABULAR_NUM = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "MaturitySize",
               "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]
TABULAR_CAT = ["Type", "Gender", "Color1", "Color2", "Color3", "Breed1", "Breed2", "State"]


def load_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Lit les JSON de sentiment pour chaque PetID (fichier absent -> NaN)."""
    rows = []
    cache = {}
    for pet_id in df["PetID"]:
        if pet_id in cache:
            rows.append(cache[pet_id])
            continue
        p = SENT_DIR / f"{pet_id}.json"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                ds = d.get("documentSentiment", {})
                row = {
                    "sent_score": ds.get("score", np.nan),
                    "sent_magnitude": ds.get("magnitude", np.nan),
                    "sent_language_en": int(d.get("language", "") == "en"),
                    "n_entities": len(d.get("entities", [])),
                }
            except Exception:
                row = {"sent_score": np.nan, "sent_magnitude": np.nan,
                       "sent_language_en": 0, "n_entities": 0}
        else:
            row = {"sent_score": np.nan, "sent_magnitude": np.nan,
                   "sent_language_en": 0, "n_entities": 0}
        cache[pet_id] = row
        rows.append(row)
    return pd.DataFrame(rows, index=df.index)


def text_features(df: pd.DataFrame, sent: pd.DataFrame, svd_dim: int = 64):
    desc = df["Description"].fillna("").astype(str)

    t = pd.DataFrame(index=df.index)
    t["desc_chars"] = desc.str.len()
    t["desc_words"] = desc.str.split().str.len()
    t["desc_exclam"] = desc.str.count("!")
    t["desc_emoji"] = desc.str.count(r"[\U0001F300-\U0001FAFF]")
    t["desc_upper_ratio"] = (desc.str.count(r"[A-Z]") /
                             (desc.str.len().clip(lower=1)))
    t["has_fee"] = (df["Fee"] > 0).astype(int)

    t = pd.concat([t, sent], axis=1)
    t["sent_score"] = t["sent_score"].fillna(0.0)
    t["sent_magnitude"] = t["sent_magnitude"].fillna(0.0)

    # TF-IDF + SVD (word + char)
    tfidf_w = TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                              min_df=2, sublinear_tf=True)
    Xw = tfidf_w.fit_transform(desc)
    svd_w = TruncatedSVD(n_components=svd_dim, random_state=RNG)
    W = svd_w.fit_transform(Xw)

    tfidf_c = TfidfVectorizer(max_features=100000, analyzer="char",
                              ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    Xc = tfidf_c.fit_transform(desc)
    svd_c = TruncatedSVD(n_components=32, random_state=RNG)
    C = svd_c.fit_transform(Xc)

    cols_w = [f"svd_w{i}" for i in range(W.shape[1])]
    cols_c = [f"svd_c{i}" for i in range(C.shape[1])]
    emb = pd.DataFrame(np.hstack([W, C]), index=df.index, columns=cols_w + cols_c)
    return pd.concat([t, emb], axis=1), (svd_w, tfidf_w, svd_c, tfidf_c)


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[TABULAR_NUM + TABULAR_CAT].copy()
    for c in TABULAR_CAT:
        X[c] = X[c].astype("category")
    # stats sauveteur sans fuite : nombre d'annonces du sauveteur uniquement
    resc_count = df.groupby("RescuerID")["PetID"].transform("count")
    X["rescuer_n_listings"] = resc_count
    return X


def lgbm():
    return LGBMClassifier(n_estimators=800, learning_rate=0.04, num_leaves=63,
                          min_child_samples=30, colsample_bytree=0.8,
                          subsample=0.9, subsample_freq=1, random_state=RNG,
                          verbose=-1)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(TRAIN_CSV)
    y = (df["AdoptionSpeed"] == 4).astype(int).values
    groups = df["RescuerID"].values
    print(f"[1] train : {df.shape}, long-stay {y.mean():.1%}")

    print("[2] lecture des sentiments (14 993 JSON)...")
    sent = load_sentiment(df)
    print(f"    couverts : {sent['sent_score'].notna().sum()} / {len(sent)}")

    print("[3] TF-IDF + SVD...")
    text_feats, vectorizers = text_features(df, sent)
    X = pd.concat([build_matrix(df), text_feats], axis=1)
    print(f"    matrice finale : {X.shape}")

    print("[4] GroupKFold(RescuerID) x5...")
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for i, (tr, va) in enumerate(gkf.split(X, y, groups)):
        m = lgbm()
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        print(f"    fold {i + 1} ok")
    auc = roc_auc_score(y, oof)
    print(f"[5] AUC GroupKFold = {auc:.4f}")

    # calibration
    oof_cal = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        cal = CalibratedClassifierCV(lgbm(), method="isotonic", cv=3)
        cal.fit(X.iloc[tr], y[tr])
        oof_cal[va] = cal.predict_proba(X.iloc[va])[:, 1]
    auc_cal = roc_auc_score(y, oof_cal)
    brier = brier_score_loss(y, oof_cal)
    print(f"[6] AUC calibree = {auc_cal:.4f} | Brier = {brier:.4f}")

    # error analysis : ecart prediction/ reel par decile
    dec = pd.qcut(oof_cal, 10, labels=False, duplicates="drop")
    ea = pd.DataFrame({"dec": dec, "p": oof_cal, "y": y}).groupby("dec").agg(
        pred=("p", "mean"), real=("y", "mean"), n=("y", "size"))
    ea["gap"] = ea["pred"] - ea["real"]
    print("[7] Error analysis par decile (pred vs reel) :")
    for d, row in ea.iterrows():
        print(f"    d{d}: pred {row['pred']:.2f} / reel {row['real']:.2f} "
              f"(gap {row['gap']:+.2f}, n={row['n']})")

    # importance des features (gain)
    m = lgbm().fit(X, y)
    imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    top = (imp / imp.sum() * 100).head(12).round(1)
    print("[8] Top features (share of gain %) :")
    for k, v in top.items():
        print(f"    {k}: {v}")

    # sauvegardes
    np.save(OUT_DIR / "oof_calibrated_v2.npy", oof_cal)
    pd.DataFrame({"PetID": df["PetID"], "y": y, "p_oof": oof,
                  "p_cal": oof_cal}).to_csv(OUT_DIR / "oof_v2.csv", index=False)
    results = {
        "matrix_shape": list(X.shape),
        "auc_groupkfold": round(float(auc), 4),
        "auc_calibrated": round(float(auc_cal), 4),
        "brier": round(float(brier), 4),
        "sentiment_coverage": int(sent["sent_score"].notna().sum()),
        "top_features": {k: float(v) for k, v in top.items()},
    }
    (OUT_DIR / "features_v2_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[9] Resultats -> {OUT_DIR / 'features_v2_results.json'}")

    # refit final sur 100% pour production (utilise S2)
    import joblib
    joblib.dump({"model": m, "vectorizers": vectorizers}, OUT_DIR / "model_v2.joblib")
    print("[10] Modele + vectorizers sauvegardes (model_v2.joblib)")


if __name__ == "__main__":
    main()

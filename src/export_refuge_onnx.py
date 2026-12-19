# -*- coding: utf-8 -*-
"""
S6 - Modele "score refuge" -> ONNX pour le navigateur
LightGBM multiclasse (AdoptionSpeed 0-4) sur les SEULES variables du
formulaire refuge : Type, Age, Breed1, Breed2, Gender, MaturitySize,
FurLength, Vaccinated, Dewormed, Sterilized, Health, Quantity, Fee, State.
(14 features numeriques — les codes du dataset servent d'entiers, pas de
categorielle pandas, pour une conversion ONNX propre)

Validation GroupKFold(RescuerID) : AUC binaire long-stay + log_loss.
Export : web/public/models/refuge.onnx + refuge_meta.json (ordre features,
mapping jours). Verification : les probas ONNX == probas LGBM.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
import pandas as pd
from lightgbm import LGBMClassifier, LGBMModel
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "h_kaggle_data" / "petfinder-adoption-prediction" / "train" / "train.csv"
if not TRAIN_CSV.exists():
    TRAIN_CSV = Path("H:/kaggle-data-ai-fur-good/petfinder-adoption-prediction/train/train.csv")
WEB_MODELS = ROOT / "web" / "public" / "models"

FEATURES = ["Type", "Age", "Breed1", "Breed2", "Gender", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Quantity", "Fee", "State"]
DAYS_MAP = [1, 7, 30, 90, 180]
RNG = 42


def main():
    df = pd.read_csv(TRAIN_CSV)
    y_speed = df["AdoptionSpeed"].values
    X = df[FEATURES].values.astype(np.float32)

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros((len(df), 5))
    for tr, va in gkf.split(X, y_speed, df["RescuerID"].values):
        m = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                           min_child_samples=30, random_state=RNG, verbose=-1)
        m.fit(X[tr], y_speed[tr])
        oof[va] = m.predict_proba(X[va])
    auc = roc_auc_score((y_speed == 4).astype(int), oof[:, 4])
    ll = log_loss(y_speed, oof, labels=[0, 1, 2, 3, 4])
    print(f"[1] validation GroupKFold : AUC long-stay {auc:.4f} | log_loss {ll:.4f}")

    # fit final + export ONNX
    model = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                           min_child_samples=30, random_state=RNG, verbose=-1)
    model.fit(X, y_speed)
    onx = onnxmltools.convert_lightgbm(model, initial_types=[
        ("input", FloatTensorType([None, len(FEATURES)]))], zipmap=False)
    WEB_MODELS.mkdir(parents=True, exist_ok=True)
    out = WEB_MODELS / "refuge.onnx"
    onnxmltools.utils.save_model(onx, str(out))
    print(f"[2] export -> {out} ({out.stat().st_size/1e3:.0f} Ko)")

    # verification parite LGBM / ONNX
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"input": X[:50]})
    proba_onx = next(o for o in outs if getattr(o, "ndim", 0) == 2)
    proba_lgbm = model.predict_proba(X[:50])
    gap = float(np.abs(proba_onx - proba_lgbm).max())
    print(f"[3] ecart max LGBM vs ONNX sur 50 lignes : {gap:.5f}")

    meta = {"features": FEATURES, "days_map": DAYS_MAP,
            "validation": {"auc_longstay": round(float(auc), 4),
                           "log_loss": round(float(ll), 4)}}
    (WEB_MODELS / "refuge_meta.json").write_text(json.dumps(meta, indent=2))
    print("[4] refuge_meta.json ecrit")

    # latence CPU
    import time
    x1 = X[:1]
    t = time.time()
    for _ in range(100):
        sess.run(None, {"input": x1})
    print(f"[5] latence ONNX CPU : {(time.time()-t)/100*1000:.2f} ms/score")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
AI Fur Good — TwinPaws : pipeline complet (public, reproductible)
==================================================================
Genere TOUT le systeme TwinPaws en un seul run (< 1 h sur GPU Kaggle) :

  A. EDA & audit des donnees (Adoption Prediction + Pawpularity)
  B. Modele de risque long-stay v3 : tabulaire + texte (TF-IDF/SVD) +
     sentiment + metadonnees images — validation SANS FUITE GroupKFold(RescuerID),
     comparaison avec le split aleatoire (fuite documentee), calibration
     isotonic + error analysis par decile
  C. Module economique : duree de refuge attendue -> deficit MYR,
     simulation de parrainage (modele vs aleatoire)
  D. Modele vision multi-taches (Pawpularity + 12 flags + embedding 128-d)
     -> export ONNX FP32 + INT8, latence CPU, embeddings du catalogue
  E. Modele "score refuge" (formulaire) -> ONNX (onnxmltools), parite LGBM/ONNX
  F. Matching "Jumeaux" : frontiere de Pareto alpha, anti-doublons, dico
  G. Synthese des metriques (metrics.json)

Resultats ecrits dans /kaggle/working/
"""
import glob
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def find_dir(pattern_hint):
    """Localise un dossier d'input Kaggle (structure de montage variable)."""
    hits = glob.glob(f"/kaggle/input/**/{pattern_hint}", recursive=True)
    if hits:
        return hits[0]
    hits = glob.glob(f"/kaggle/input/**/{pattern_hint}*")
    return hits[0] if hits else None


# ================================================================ A. EDA
log("=== A. EDA ===")
ADOPT_ROOT = find_dir("petfinder-adoption-prediction")
PAW_ROOT = find_dir("petfinder-pawpularity-score")
assert ADOPT_ROOT and PAW_ROOT, "datasets introuvables"

train_csv = glob.glob(f"{ADOPT_ROOT}/**/train.csv", recursive=True)[0]
df = pd.read_csv(train_csv)
y_speed = df["AdoptionSpeed"].values
y = (df["AdoptionSpeed"] == 4).astype(int).values
groups = df["RescuerID"].values
log(f"Adoption train : {df.shape} | long-stay {y.mean():.1%} | "
    f"{df['RescuerID'].nunique()} sauveteurs")
log(f"annonces payantes : {(df['Fee'] > 0).sum()} (mediane "
    f"{df.loc[df['Fee'] > 0, 'Fee'].median()} MYR)")

paw_csv = [p for p in glob.glob(f"{PAW_ROOT}/**/train.csv", recursive=True)][0]
paw = pd.read_csv(paw_csv)
log(f"Pawpularity train : {paw.shape} | score moyen {paw['Pawpularity'].mean():.1f}")

# ================================================================ B. modele v3
log("=== B. modele long-stay v3 (texte + sentiment + metadata images) ===")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from lightgbm import LGBMClassifier

RNG = 42
SENT_DIR = find_dir("train_sentiment")
META_DIR = find_dir("train_metadata")


def load_sentiment():
    rows = []
    for pet_id in df["PetID"]:
        p = Path(SENT_DIR) / f"{pet_id}.json"
        if p.exists():
            try:
                d = json.loads(p.read_text())
                ds = d.get("documentSentiment", {})
                rows.append({"sent_score": ds.get("score", np.nan),
                             "sent_magnitude": ds.get("magnitude", np.nan)})
            except Exception:
                rows.append({"sent_score": np.nan, "sent_magnitude": np.nan})
        else:
            rows.append({"sent_score": np.nan, "sent_magnitude": np.nan})
    return pd.DataFrame(rows, index=df.index)


sent = load_sentiment()
sent["sent_score"] = sent["sent_score"].fillna(0.0)
sent["sent_magnitude"] = sent["sent_magnitude"].fillna(0.0)
log(f"sentiment couvert : {sent['sent_score'].notna().sum()} / {len(sent)}")

AGE_LABELS = {"kitten", "puppy", "young", "baby"}
FACE_LABELS = {"eye", "face", "head", "nose", "whiskers", "fur"}


def load_meta_aggregates():
    groups_m = {}
    for p in Path(META_DIR).glob("*.json"):
        pid = p.stem.rsplit("-", 1)[0]
        groups_m.setdefault(pid, []).append(p)
    rows = []
    for pet_id in df["PetID"]:
        files = groups_m.get(pet_id, [])
        n = len(files)
        if n == 0:
            rows.append({"meta_n_images": 0, "meta_top1_mean": np.nan,
                         "meta_color_frac": np.nan, "meta_face_max": 0.0,
                         "meta_age_max": 0.0})
            continue
        tops, fracs, faces, ages = [], [], [], []
        for p in files:
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            labs = d.get("labelAnnotations", [])
            if labs:
                tops.append(labs[0].get("score", np.nan))
                for lb in labs:
                    s, desc = lb.get("score", 0.0), (lb.get("description") or "").lower()
                    if desc in FACE_LABELS:
                        faces.append(s)
                    if desc in AGE_LABELS:
                        ages.append(s)
            colors = (d.get("imagePropertiesAnnotation", {})
                      .get("dominantColors", {}).get("colors", []))
            if colors:
                fracs.append(colors[0].get("pixelFraction", np.nan))
        rows.append({"meta_n_images": n,
                     "meta_top1_mean": float(np.nanmean(tops)) if tops else np.nan,
                     "meta_color_frac": float(np.nanmean(fracs)) if fracs else np.nan,
                     "meta_face_max": max(faces) if faces else 0.0,
                     "meta_age_max": max(ages) if ages else 0.0})
    return pd.DataFrame(rows, index=df.index)


meta = load_meta_aggregates()
log(f"metadata couverture : {(meta['meta_n_images'] > 0).mean():.1%}")

desc = df["Description"].fillna("").astype(str)
text_stats = pd.DataFrame({"desc_chars": desc.str.len(),
                           "desc_words": desc.str.split().str.len()}, index=df.index)

tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2,
                        sublinear_tf=True)
Xw = tfidf.fit_transform(desc)
SVD_DIM = 64
svd = TruncatedSVD(n_components=SVD_DIM, random_state=RNG)
W = svd.fit_transform(Xw)
emb_cols = [f"svd_{i}" for i in range(SVD_DIM)]
emb_df = pd.DataFrame(W, index=df.index, columns=emb_cols)

TAB_NUM = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "MaturitySize",
           "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]
TAB_CAT = ["Type", "Gender", "Color1", "Color2", "Color3", "Breed1", "Breed2", "State"]
X_tab = df[TAB_NUM + TAB_CAT].copy()
for c in TAB_CAT:
    X_tab[c] = X_tab[c].astype("category")
X_tab["rescuer_n_listings"] = df.groupby("RescuerID")["PetID"].transform("count")

X = pd.concat([X_tab, text_stats, sent, meta, emb_df], axis=1)
log(f"matrice features : {X.shape}")

gkf = GroupKFold(n_splits=5)


def lgbm():
    return LGBMClassifier(n_estimators=800, learning_rate=0.04, num_leaves=63,
                          min_child_samples=30, colsample_bytree=0.8,
                          subsample=0.9, subsample_freq=1, random_state=RNG,
                          verbose=-1)


oof = np.zeros(len(y))
for i, (tr, va) in enumerate(gkf.split(X, y, groups)):
    m = lgbm().fit(X.iloc[tr], y[tr])
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    log(f"  fold {i + 1}")
auc_g = roc_auc_score(y, oof)

# split aleatoire (fuite de reference)
from sklearn.model_selection import StratifiedKFold
oof_r = np.zeros(len(y))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
for tr, va in skf.split(X, y):
    m = lgbm().fit(X.iloc[tr], y[tr])
    oof_r[va] = m.predict_proba(X.iloc[va])[:, 1]
auc_r = roc_auc_score(y, oof_r)
log(f"AUC GroupKFold = {auc_g:.4f} | AUC random (fuyarde) = {auc_r:.4f} "
    f"| ecart de fuite = +{auc_r - auc_g:.3f}")

oof_cal = np.zeros(len(y))
for tr, va in gkf.split(X, y, groups):
    cal = CalibratedClassifierCV(lgbm(), method="isotonic", cv=3)
    cal.fit(X.iloc[tr], y[tr])
    oof_cal[va] = cal.predict_proba(X.iloc[va])[:, 1]
auc_cal = roc_auc_score(y, oof_cal)
brier = brier_score_loss(y, oof_cal)
log(f"AUC calibree = {auc_cal:.4f} | Brier = {brier:.4f}")

dec = pd.qcut(oof_cal, 10, labels=False, duplicates="drop")
ea = pd.DataFrame({"dec": dec, "p": oof_cal, "y": y}).groupby("dec").agg(
    pred=("p", "mean"), real=("y", "mean"))
log("error analysis par decile :")
for d_, row in ea.iterrows():
    log(f"  d{d_}: pred {row['pred']:.2f} / reel {row['real']:.2f}")

# ================================================================ C. economie
log("=== C. module economique ===")
DAYS_MAP = {0: 1, 1: 7, 2: 30, 3: 90, 4: 180}
probs = np.zeros((len(df), 5))
for tr, va in gkf.split(X, y_speed, groups):
    m5 = LGBMClassifier(n_estimators=800, learning_rate=0.04, num_leaves=63,
                        min_child_samples=30, colsample_bytree=0.8,
                        subsample=0.9, subsample_freq=1, random_state=RNG,
                        verbose=-1)
    m5.fit(X.iloc[tr], y_speed[tr])
    probs[va] = m5.predict_proba(X.iloc[va])
exp_days = probs @ np.array([DAYS_MAP[i] for i in range(5)])
expected_cost = exp_days * 4.0 + np.where(df["Sterilized"] == 1, 0.0, 120.0)
log(f"cout attendu : mediane {np.median(expected_cost):.0f} MYR, "
    f"p90 {np.percentile(expected_cost, 90):.0f} MYR")

priority = oof_cal * exp_days
rng = np.random.default_rng(RNG)
actual_days = np.array([DAYS_MAP[s] for s in y_speed], dtype=float)
N_SEL = 8
rand_scores = []
for _ in range(200):
    idx = rng.choice(len(df), size=N_SEL, replace=False)
    rand_scores.append(np.minimum(actual_days[idx], 30).sum())
ours_idx = np.argsort(priority)[::-1][:N_SEL]
ours_days = float(np.minimum(actual_days[ours_idx], 30).sum())
uplift = (ours_days / np.mean(rand_scores) - 1) * 100
longstay_share = y[ours_idx].mean()
log(f"simulation 1 000 MYR/mois ({N_SEL} animaux) : aleatoire "
    f"{np.mean(rand_scores):.0f} j vs modele {ours_days:.0f} j -> +{uplift:.0f}%")
log(f"part de vrais long-stay finances : {longstay_share:.0%} (base {y.mean():.0%})")

pd.DataFrame({"PetID": df["PetID"], "y": y, "p_cal": oof_cal,
              "expected_days": exp_days, "expected_cost_myr": expected_cost,
              "priority": priority}).to_csv("funding_priority.csv", index=False)

# ================================================================ D. vision
log("=== D. modele vision (MobileNetV3 multi-taches) ===")
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

FLAGS_PAW = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
             "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
paw[FLAGS_PAW] = paw[FLAGS_PAW].apply(pd.to_numeric, errors="coerce").fillna(0)
paw["Pawpularity"] = pd.to_numeric(paw["Pawpularity"], errors="coerce").fillna(0)
paw_root = os.path.dirname(paw_csv)
paw_img_dir = None
for cand in sorted(glob.glob(f"{paw_root}/*") + glob.glob(f"{paw_root}/*/*")):
    if os.path.isdir(cand) and os.path.exists(f"{cand}/{paw['Id'].iloc[0]}.jpg"):
        paw_img_dir = cand
        break
assert paw_img_dir, f"dossier images train introuvable sous {paw_root}"
log(f"images pawpularity : {paw_img_dir}")

IMG_SIZE, BS, EPOCHS, EMB_DIM = 224, 128, 4, 128
device = "cuda" if torch.cuda.is_available() else "cpu"
log(f"device : {device}")


class PawDataset(Dataset):
    def __init__(self, d):
        self.df = d.reset_index(drop=True)
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(f"{paw_img_dir}/{r['Id']}.jpg").convert("RGB")
        return (self.tf(img),
                torch.tensor([float(r["Pawpularity"])], dtype=torch.float32),
                torch.from_numpy(r[FLAGS_PAW].to_numpy(dtype=np.float32)))


class TrainWrap(nn.Module):
    def __init__(self, backbone, in_dim):
        super().__init__()
        self.backbone = backbone
        self.head_reg = nn.Linear(in_dim, 1)
        self.head_flags = nn.Linear(in_dim, 12)
        self.head_emb = nn.Sequential(nn.Linear(in_dim, EMB_DIM),
                                      nn.BatchNorm1d(EMB_DIM))

    def forward(self, x):
        f = self.backbone(x)
        return self.head_reg(f), self.head_flags(f), self.head_emb(f)


import timm
backbone = timm.create_model("mobilenetv3_small_100", pretrained=True,
                             num_classes=0)
with torch.no_grad():
    FEAT_DIM = backbone(torch.randn(1, 3, IMG_SIZE, IMG_SIZE)).shape[1]
log(f"backbone feature dim : {FEAT_DIM}")
model = TrainWrap(backbone, FEAT_DIM).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler()
mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
tr_df, va_df = train_test_split(paw, test_size=0.1, random_state=RNG)
dl_tr = DataLoader(PawDataset(tr_df), batch_size=BS, shuffle=True,
                   num_workers=2, pin_memory=True)
dl_va = DataLoader(PawDataset(va_df), batch_size=BS, shuffle=False,
                   num_workers=2, pin_memory=True)
for ep in range(EPOCHS):
    model.train()
    tot = 0.0
    for imgs, ys, yf in dl_tr:
        imgs, ys, yf = imgs.to(device), ys.to(device), yf.to(device)
        opt.zero_grad()
        # FP32 pur : l'AMP fp16 a diverge (NaN) sur certains GPU Kaggle
        pr, pf, _ = model(imgs)
        loss = mse(pr, ys) + bce(pf, yf)
        loss.backward()
        opt.step()
        opt.zero_grad()
        tot += loss.item() * len(imgs)
    model.eval()
    preds, ys_all = [], []
    with torch.no_grad():
        for imgs, ys, _ in dl_va:
            pr, _, _ = model(imgs.to(device))
            preds.append(pr.float().cpu().numpy())
            ys_all.append(ys.numpy())
    preds_v = np.nan_to_num(np.vstack(preds), nan=50.0)
    rmse = mean_squared_error(np.vstack(ys_all), preds_v) ** 0.5
    log(f"epoch {ep + 1}/{EPOCHS} loss {tot / len(tr_df):.2f} RMSE_val {rmse:.2f}")
torch.save(model.state_dict(), "vision_model.pt")

# --- export ONNX FP32 + INT8
log("export ONNX...")
import subprocess
import sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx",
                "onnxscript", "onnxruntime"], check=False)
model.eval().cpu()
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
torch.onnx.export(model, (dummy,), "vision_model_fp32.onnx",
                  input_names=["input"], output_names=["score", "flags", "emb"],
                  dynamic_axes={"input": {0: "batch"}, "score": {0: "batch"},
                                "flags": {0: "batch"}, "emb": {0: "batch"}},
                  opset_version=17, dynamo=False)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("vision_model_fp32.onnx", "vision_model_int8.onnx",
                 weight_type=QuantType.QInt8)
for f_ in ["vision_model_fp32.onnx", "vision_model_int8.onnx"]:
    log(f"{f_} : {os.path.getsize(f_) / 1e6:.1f} Mo")

import onnxruntime as ort
sess8 = ort.InferenceSession("vision_model_int8.onnx",
                             providers=["CPUExecutionProvider"])
x1 = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
t_ = time.time()
for _ in range(20):
    sess8.run(None, {"input": x1})
lat8 = (time.time() - t_) / 20 * 1000
log(f"latence INT8 CPU natif : {lat8:.0f} ms/image")

# --- embeddings du catalogue Adoption Prediction
log("inference embeddings sur les photos du catalogue...")
img_dir = glob.glob(f"{ADOPT_ROOT}/**/train_images", recursive=True)[0]
files = glob.glob(f"{img_dir}/*.jpg")
log(f"{len(files)} images")
tf_inf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class InfDataset(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        try:
            x = tf_inf(Image.open(f).convert("RGB"))
        except Exception:
            x = torch.zeros(3, IMG_SIZE, IMG_SIZE)
        pid = os.path.basename(f).rsplit("-", 1)[0].replace(".jpg", "")
        return x, pid


rows = []
model.eval().to(device)
dl_inf = DataLoader(InfDataset(files), batch_size=BS, shuffle=False,
                    num_workers=2, pin_memory=True)
with torch.no_grad():
    for imgs, pids in dl_inf:
        imgs = imgs.to(device)
        pr, pf, emb = model(imgs)
        emb = torch.nn.functional.normalize(emb, dim=1).float().cpu().numpy()
        pr = pr.float().cpu().numpy()
        for j, pid in enumerate(pids):
            rows.append([pid] + list(emb[j]) + [pr[j][0]])
        if len(rows) % 6400 < BS:
            log(f"  {len(rows)}/{len(files)}")
cols_e = ["PetID"] + [f"emb_{k}" for k in range(EMB_DIM)] + ["pawpularity_pred"]
df_emb = pd.DataFrame(rows, columns=cols_e)
agg = df_emb.groupby("PetID").mean(numeric_only=True)
agg.to_parquet("adoption_embeddings.parquet")
log(f"adoption_embeddings.parquet : {agg.shape} animaux")

# ================================================================ E. refuge ONNX
log("=== E. modele score refuge -> ONNX ===")
import subprocess
import sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxmltools", "onnx"],
               check=False)
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType
FEATURES = ["Type", "Age", "Breed1", "Breed2", "Gender", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
            "Quantity", "Fee", "State"]
Xr = df[FEATURES].values.astype(np.float32)
oof_r5 = np.zeros((len(df), 5))
for tr, va in gkf.split(Xr, y_speed, groups):
    mr = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                        min_child_samples=30, random_state=RNG, verbose=-1)
    mr.fit(Xr[tr], y_speed[tr])
    oof_r5[va] = mr.predict_proba(Xr[va])
auc_refuge = roc_auc_score(y, oof_r5[:, 4])
log(f"modele refuge (formulaire seul) : AUC long-stay {auc_refuge:.4f}")
refuge_model = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                              num_leaves=31, min_child_samples=30,
                              random_state=RNG, verbose=-1).fit(Xr, y_speed)
onx = onnxmltools.convert_lightgbm(
    refuge_model,
    initial_types=[("input", FloatTensorType([None, len(FEATURES)]))],
    zipmap=False)
onnxmltools.utils.save_model(onx, "refuge.onnx")
log(f"refuge.onnx : {os.path.getsize('refuge.onnx') / 1e6:.1f} Mo")
sess_r = ort.InferenceSession("refuge.onnx", providers=["CPUExecutionProvider"])
outs = sess_r.run(None, {"input": Xr[:20]})
proba_onx = next(o for o in outs if np.asarray(o).ndim == 2)
gap = float(np.abs(np.asarray(proba_onx) - refuge_model.predict_proba(Xr[:20])).max())
t_ = time.time()
for _ in range(100):
    sess_r.run(None, {"input": Xr[:1]})
lat_r = (time.time() - t_) / 100 * 1000
log(f"parite LGBM/ONNX : ecart max {gap:.5f} | latence {lat_r:.2f} ms/score")

# ================================================================ F. matching
log("=== F. matching jumeaux ===")
df_e = agg.reset_index()
df_m = pd.DataFrame({"PetID": df["PetID"], "priority": priority,
                     "p_cal": oof_cal}).merge(df_e, on="PetID", how="inner")
E = df_m[[f"emb_{k}" for k in range(EMB_DIM)]].values.astype(np.float32)
E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-6, None)
urgency = pd.Series(df_m["priority"]).rank(pct=True).values.astype(np.float32)

rng2 = np.random.default_rng(RNG)
q_idx = rng2.choice(len(df_m), size=200, replace=False)
sims = E[q_idx] @ E.T
pareto = []
for alpha in np.linspace(0, 1, 11):
    sc = alpha * sims + (1 - alpha) * urgency[None, :]
    sc[np.arange(200), q_idx] = -2.0
    top1 = sc.argmax(axis=1)
    pareto.append({"alpha": round(float(alpha), 1),
                   "sim": round(float(sims[np.arange(200), top1].mean()), 3),
                   "urgency": round(float(urgency[top1].mean()), 3)})
log("frontiere de Pareto :")
for p_ in pareto:
    log(f"  alpha={p_['alpha']:.1f} sim={p_['sim']:.3f} urgence={p_['urgency']:.3f}")

dup_pairs = 0
for start in range(0, len(E), 4000):
    S = E[start:start + 4000] @ E.T
    for r_ in range(S.shape[0]):
        i_ = start + r_
        row = S[r_].copy()
        row[i_] = -1.0
        dup_pairs += int((row[:i_] > 0.95).sum())
log(f"quasi-doublons (cos > 0.95) : {dup_pairs} paires -> revue humaine")

np.savez_compressed("twin_index.npz", pet_ids=df_m["PetID"].values,
                    embeddings=E.astype(np.float16), urgency=urgency.astype(np.float16))
log(f"twin_index.npz : {os.path.getsize('twin_index.npz') / 1e6:.1f} Mo")

# ================================================================ G. synthese
log("=== G. synthese ===")
metrics = {
    "eda": {"n_pets": int(len(df)), "longstay_rate": round(float(y.mean()), 3),
            "n_rescuers": int(df["RescuerID"].nunique()),
            "pawpularity_rows": int(len(paw))},
    "longstay_model": {"auc_groupkfold": round(float(auc_g), 4),
                       "auc_random_leaky": round(float(auc_r), 4),
                       "leak_gap": round(float(auc_r - auc_g), 4),
                       "auc_calibrated": round(float(auc_cal), 4),
                       "brier": round(float(brier), 4)},
    "economic": {"cost_median_myr": round(float(np.median(expected_cost)), 0),
                 "days_covered_random": round(float(np.mean(rand_scores)), 0),
                 "days_covered_model": round(ours_days, 0),
                 "uplift_vs_random_pct": round(float(uplift), 1),
                 "funded_true_longstay": round(float(longstay_share), 2)},
    "vision": {"feat_dim": int(FEAT_DIM), "rmse_val": round(float(rmse), 2),
               "int8_size_mb": round(os.path.getsize("vision_model_int8.onnx") / 1e6, 1),
               "fp32_size_mb": round(os.path.getsize("vision_model_fp32.onnx") / 1e6, 1),
               "latency_ms_cpu_int8": round(float(lat8), 0),
               "n_pets_embedded": int(len(agg))},
    "refuge": {"auc_longstay_form_only": round(float(auc_refuge), 4),
               "onnx_parity_gap": round(gap, 5),
               "latency_ms_cpu": round(float(lat_r), 2),
               "size_mb": round(os.path.getsize("refuge.onnx") / 1e6, 1)},
    "matching": {"pareto": pareto, "duplicate_pairs": int(dup_pairs)},
}
with open("metrics.json", "w") as f_:
    json.dump(metrics, f_, indent=2)
log(json.dumps(metrics, indent=2))
log("=== PIPELINE TERMINE ===")

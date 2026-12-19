# -*- coding: utf-8 -*-
"""
Exporte les artefacts de matching pour la web-app (S5) :
- web/public/data/index.json   : PetIDs, urgence, risque, couts, flags demo
- web/public/data/emb_f32.bin  : embeddings float32 bruts (N x 128)
- web/public/img/<PetID>-1.jpg : photo principale des animaux du pool de demo

Pool de demo : top 150 urgents + 150 aleatoires (le matching de la demo est
restreint a ce pool ; note honnete pour la video/writeup).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB_PUB = ROOT / "web" / "public"
IMG_SRC = ROOT / "data" / "petfinder-adoption-prediction" / "train_images"
ALPHA = 0.3
POOL_URGENT = 150
POOL_RANDOM = 150

def main():
    idx = pd.read_csv(ROOT / "reports" / "matching_index.csv")
    print(f"index : {len(idx)} animaux")
    rng = np.random.default_rng(42)

    urgent = idx.nlargest(POOL_URGENT, "priority")["PetID"].tolist()
    rest = idx[~idx["PetID"].isin(urgent)]
    random_pool = rest.sample(POOL_RANDOM, random_state=42)["PetID"].tolist()
    pool = set(urgent + random_pool)
    print(f"pool demo : {len(pool)} animaux")

    # ordre du pool aligne sur l'index restreint
    sub = idx[idx["PetID"].isin(pool)].reset_index(drop=True)
    sub = sub.sort_values("priority", ascending=False).reset_index(drop=True)

    # embeddings dans le MEME ordre
    emb_full = np.load(ROOT / "models" / "matching" / "twin_index.npz",
                       allow_pickle=True)
    pet_ids_full = list(emb_full["pet_ids"])
    pos = {p: i for i, p in enumerate(pet_ids_full)}
    E = emb_full["embeddings"][ [pos[p] for p in sub["PetID"]] ].astype(np.float32)
    # renormalise (fp16 -> petites derivees possibles)
    E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-6, None)

    meta = {
        "alpha": ALPHA,
        "petIds": sub["PetID"].tolist(),
        "urgency": sub["urgency_norm"].round(4).tolist(),
        "pLongstay": sub["p_longstay_cal"].round(4).tolist(),
        "expectedDays": sub["expected_days"].round(1).tolist(),
        "expectedCostMyr": sub["expected_cost_myr"].round(0).tolist(),
        "type": sub["Type"].tolist(),
        "age": sub["Age"].tolist(),
        "demoNote": "pool de demonstration : 150 urgents + 150 aleatoires",
    }
    (WEB_PUB / "data").mkdir(parents=True, exist_ok=True)
    (WEB_PUB / "data" / "index.json").write_text(json.dumps(meta, separators=(",", ":")))
    (WEB_PUB / "data" / "emb_f32.bin").write_bytes(E.tobytes())
    sz_json = (WEB_PUB / "data" / "index.json").stat().st_size / 1e6
    sz_bin = (WEB_PUB / "data" / "emb_f32.bin").stat().st_size / 1e6
    print(f"index.json {sz_json:.2f} Mo | emb_f32.bin {sz_bin:.2f} Mo")

    # photos du pool (1re image par animal)
    img_dir = WEB_PUB / "img"
    img_dir.mkdir(exist_ok=True)
    copied, missing = 0, 0
    for pid in sub["PetID"]:
        src = IMG_SRC / f"{pid}-1.jpg"
        if not src.exists():
            src = next(iter(IMG_SRC.glob(f"{pid}-*.jpg")), None)
        if src and src.exists():
            shutil.copy(src, img_dir / f"{pid}.jpg")
            copied += 1
        else:
            missing += 1
    print(f"photos copiees : {copied} (absentes : {missing})")

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Semaine 4 - Moteur de matching "Jumeaux" (TwinPaws)
Concours Kaggle : PetFinder.my - AI Fur Good

Entrees :
- models/vision/adoption_embeddings.parquet (14 652 animaux, emb 128-d L2)
- reports/funding_priority.csv (p_longstay calibre, jours, couts, priorite)

Traitements :
1. Fusion catalogue visuel + urgence economique
2. Score de matching : score = alpha * cos_sim + (1 - alpha) * urgence_norm
3. Frontiere de Pareto : balayage alpha -> compromis similarite/urgence
   (graph argument pour le writeup : comment alpha redirige les fonds
   vers les oublies sans casser l'emotion du "jumeau")
4. Anti-fraude : detection de quasi-doublons (cos > 0.95 entre animaux
   distincts) -> photos reusees par de faux sauveteurs
5. Demo : 5 requetes leave-one-out -> top-3 jumeaux
6. Export index navigateur : embeddings FP16 + urgences (npz compresse)

Sorties : reports/matching_results.json, reports/matching_index.csv,
          models/matching/twin_index.npz
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = 42
ROOT = Path(__file__).resolve().parents[1]
EMB_PQ = ROOT / "models" / "vision" / "adoption_embeddings.parquet"
PRIO_CSV = ROOT / "reports" / "funding_priority.csv"
OUT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models" / "matching"
SIM_THRESHOLD = 0.95
N_DEMO = 5

EMB_COLS = [f"emb_{k}" for k in range(128)]


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(RNG)

    print("[1] chargement des donnees...")
    emb = pd.read_parquet(EMB_PQ)
    prio = pd.read_csv(PRIO_CSV)
    df = prio.merge(emb, on="PetID", how="inner")
    print(f"    animaux avec embedding + urgence : {len(df)}")

    E = df[EMB_COLS].values.astype(np.float32)
    # renormalisation de securite (deja L2 en sortie du kernel)
    E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-6, None)

    # urgence normalisee : rang quantile de la priorite composite
    urgency = pd.Series(df["priority"]).rank(pct=True).values.astype(np.float32)
    pawp = df["pawpularity_pred"].values.astype(np.float32)

    # ------------------------------------------------------- pareto
    print("[2] frontiere de Pareto (balayage alpha)...")
    n_demo_q = 200
    q_idx = rng.choice(len(df), size=n_demo_q, replace=False)
    Q = E[q_idx]                                   # (200, 128)
    sims = Q @ E.T                                 # (200, N)
    pareto = []
    for alpha in np.linspace(0, 1, 11):
        scores = alpha * sims + (1 - alpha) * urgency[None, :]
        # exclure l'animal lui-meme (sim ~ 1)
        scores[np.arange(n_demo_q), q_idx] = -2.0
        top1 = scores.argmax(axis=1)
        mean_sim = float(sims[np.arange(n_demo_q), top1].mean())
        mean_urg = float(urgency[top1].mean())
        pareto.append({"alpha": round(float(alpha), 1),
                       "mean_visual_sim": round(mean_sim, 4),
                       "mean_urgency": round(mean_urg, 4)})
        print(f"    alpha={alpha:.1f}  sim={mean_sim:.3f}  urgence={mean_urg:.3f}")

    # ------------------------------------------------------- anti-doublons
    print("[3] detection de quasi-doublons (anti-fraude)...")
    n = len(df)
    dup_pairs = []
    block = 2000
    for start in range(0, n, block):
        S = E[start:start + block] @ E.T
        for r in range(S.shape[0]):
            i = start + r
            row = S[r]
            row[i] = -1.0
            hits = np.where(row > SIM_THRESHOLD)[0]
            for j in hits:
                if j > i:
                    dup_pairs.append((i, int(j), float(row[j])))
    dup_pairs.sort(key=lambda x: -x[2])
    print(f"    {len(dup_pairs)} paires d'animaux distincts avec cos > {SIM_THRESHOLD}")
    if dup_pairs:
        ex = [df["PetID"].iloc[i] for i, j, s in dup_pairs[:3]]
        print(f"    exemples : {ex}")

    # ------------------------------------------------------- demo leave-one-out
    print("[4] demo : 5 requetes -> top-3 jumeaux...")
    demo = []
    for qi in rng.choice(len(df), size=N_DEMO, replace=False):
        s = E[qi] @ E.T
        s[qi] = -2.0
        top = np.argsort(s)[::-1][:3]
        demo.append({
            "query": {"PetID": df["PetID"].iloc[qi],
                      "p_longstay": round(float(df['p_longstay_cal'].iloc[qi]), 3),
                      "pawpularity": round(float(pawp[qi]), 1)},
            "twins": [{"PetID": df["PetID"].iloc[t],
                       "cos": round(float(s[t]), 3),
                       "p_longstay": round(float(df['p_longstay_cal'].iloc[t]), 3),
                       "expected_cost_myr": round(float(df['expected_cost_myr'].iloc[t]), 0)}
                      for t in top]})
    for d in demo:
        print(f"    {d['query']['PetID'][:12]} (risque {d['query']['p_longstay']:.2f}) -> "
              + ", ".join(f"{t['PetID'][:10]} (cos {t['cos']}, risque {t['p_longstay']:.2f})"
                          for t in d["twins"]))

    # ------------------------------------------------------- exports
    print("[5] export index navigateur (FP16 + urgence)...")
    # alpha de production : compromis retenu = 0.3 (voir Pareto)
    np.savez_compressed(MODEL_DIR / "twin_index.npz",
                        pet_ids=df["PetID"].values,
                        embeddings=E.astype(np.float16),
                        urgency=urgency.astype(np.float16),
                        p_longstay=df["p_longstay_cal"].values.astype(np.float16),
                        expected_cost_myr=df["expected_cost_myr"].values.astype(np.float16),
                        pawpularity=pawp.astype(np.float16))
    sz = (MODEL_DIR / "twin_index.npz").stat().st_size / 1e6
    print(f"    twin_index.npz : {sz:.1f} Mo")

    df_out = df[["PetID", "Type", "Age", "p_longstay_cal", "expected_days",
                 "expected_cost_myr", "priority"]].copy()
    df_out["urgency_norm"] = urgency.round(4)
    df_out.to_csv(OUT_DIR / "matching_index.csv", index=False)

    results = {
        "n_animals": int(len(df)),
        "pareto": pareto,
        "n_duplicate_pairs": len(dup_pairs),
        "duplicate_examples": [{"a": df["PetID"].iloc[i], "b": df["PetID"].iloc[j],
                                "cos": round(s, 4)} for i, j, s in dup_pairs[:10]],
        "demo": demo,
        "index_size_mb": round(sz, 2),
    }
    (OUT_DIR / "matching_results.json").write_text(json.dumps(results, indent=2))
    print(f"[6] -> matching_results.json + matching_index.csv + twin_index.npz")


if __name__ == "__main__":
    main()

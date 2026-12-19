# TwinPaws 🐾 — AI Fur Good (Kaggle × PetFinder.my)

> **The photo of *your* pet funds its *twin* left behind in a shelter.**
> Upload a photo of your dog or cat → our AI audits it live **in your browser**
> → you unlock a collectible **Paw-Card** that funds the visually closest,
> most at-risk shelter animal in Malaysia.

**🔴 Live demo: [https://twinpaws.pages.dev](https://twinpaws.pages.dev)**
**📓 Public notebook: [ai-fur-good-twinpaws-full-pipeline](https://www.kaggle.com/code/ecilsi/ai-fur-good-twinpaws-full-pipeline)**

Built for the [PetFinder.my — AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon (US$50,000 prize pool).

---

## Why it wins on the rubric

| Rubric criterion | What we do | Evidence |
|---|---|---|
| **Data Science & Modeling (30%)** | Long-stay risk model (tabular + text TF-IDF/SVD + sentiment + Google Vision metadata), leakage-free validation, calibrated probabilities | AUC **0.772** (GroupKFold by rescuer) vs **0.832** with a random split → we **document the +0.061 leakage gap**. Calibrated AUC 0.777, Brier 0.162, decile-level calibration ≤ 0.03 |
| **Impact & Viability (30%)** | Funding is routed by predicted urgency, with anti-fraud photo screening | Out-of-sample simulation: **+22.3% shelter days covered** vs random allocation; **88%** of sponsored animals are true long-stays (base rate 28%) |
| **Functionality & UX (20%)** | Works on *new* inputs, both donor and shelter flows, edge-case guards | Live demo handles fresh photos, non-animal images, duplicates; 3 tabs (donor / shelter / transparency) |
| **Operating Cost (10%)** | **100% in-browser inference** (ONNX Runtime WASM), static hosting | **< US$1 / month per 1,000 active users** vs 115–184 US$ expected revenue → margin > 99% |
| **Writeup & Demo (10%)** | Honest "real vs simulated" table, 3-min video | See writeup |

## Architecture

```
Donor flow (browser, zero backend):
  photo upload ──► MobileNetV3-small multi-task ONNX (6.4 MB FP32, WASM)
                     ├─ Pawpularity score /100 + 12 composition flags + advice
                     └─ 128-d embedding (L2)
                        ──► Twin matching: 0.3·cosine + 0.7·urgency (Pareto-validated)
                        ──► sandbox payment (FPX / Touch'n Go / card) ──► receipt (85/10/5)

Shelter flow:
  form (14 fields) + photo ──► LightGBM→ONNX (0.18 ms) risk score
                              + duplicate check (cosine > 0.95 → human review)
```

All models run **client-side** — no GPU server, no paid API, nothing sleeps,
nothing to exploit. Hosting is a static CDN.

## Key numbers (all reproducible from the notebook)

- **14,993** labeled pet profiles + **9,912** Pawpularity photos + **58,311** image metadata files
- Long-stay (AdoptionSpeed == 4) base rate: **28.0%**, 5,595 rescuers
- Vision model: RMSE 20.7, INT8 export **1.8 MB**, native CPU latency **27 ms/image**
- Refuge model: form-only AUC 0.714 (documented limitation: no text features), ONNX parity **exact** (gap 0.00000), 0.18 ms/score
- Matching Pareto at α = 0.3: **99% of max urgency** captured at visual similarity 0.837
- 36,824 near-duplicate photo pairs detected (litters / reposts) → human-review policy, no auto-ban

## Economic model (documented assumptions)

- Food: **4 MYR/day** (Malaysian shelter range 3–5), sterilization one-off **120 MYR**
- Expected shelter days: probability-weighted over official AdoptionSpeed intervals {1, 7, 30, 90, 180}
- Paw-Card: **10 MYR (~US$2.30)** → 85% shelter / 10% gateway (simulated) / 5% hosting
- **Real vs simulated**: payment processing is sandboxed; everything else is real

## Run it locally

```bash
# web app (Node 18+)
cd web
npm install
npm run build
npm run preview   # → http://127.0.0.1:8080

# pipeline (Python 3.11+, see notebook/ for the full Kaggle version)
pip install lightgbm scikit-learn pandas numpy
python src/matching_engine.py
```

The Kaggle notebook regenerates **everything** (models, embeddings, priority index)
in one ~33-minute GPU run.

## Repository layout

```
web/          TwinPaws app (Vite + React + onnxruntime-web, self-hosted WASM)
  public/models/   vision FP32/INT8 + refuge ONNX
  public/data/     twin index (petIds, urgency, embeddings)
  public/img/      demo pool photos (150 most urgent + 150 random)
src/          pipeline scripts (validation, features, economics, matching, export)
notebook/     the public Kaggle notebook script (single-file, end-to-end)
```

## Licenses & ethics

- Code: **MIT**. Documentation: CC BY 4.0 (see writeup).
- No scraping of PetFinder.my — only the official competition datasets.
- Payments are simulated (sandbox); winning entries are released under open source per competition rules.

## Team

Solo developer + AI copilot (Claude-class agent harness), G: drive, lots of coffee ☕

---
*Built for the PetFinder.my — AI Fur Good hackathon, Dec 2026 – Feb 2027.*

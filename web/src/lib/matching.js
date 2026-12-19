// Index de matching "Jumeaux" — chargé une fois, tenu en mémoire
// emb_f32.bin : N x 128 float32 (ordre identique à index.json)
const DIM = 128;
const ALPHA = 0.3; // compromis Pareto validé en S4 (98,7% d'urgence captée)

let index = null;   // { petIds, urgency, pLongstay, expectedDays, expectedCostMyr, type, age }
let embeddings = null; // Float32Array (N * DIM)
let N = 0;

export async function loadIndex() {
  if (index) return index;
  const [meta, buf] = await Promise.all([
    fetch("/data/index.json").then((r) => r.json()),
    fetch("/data/emb_f32.bin").then((r) => r.arrayBuffer()),
  ]);
  index = meta;
  embeddings = new Float32Array(buf);
  N = meta.petIds.length;
  if (embeddings.length !== N * DIM) throw new Error("index/bin incohérents");
  return index;
}

// Anti-fraude : plus proche voisin dans le catalogue (photos quasi identiques)
export function checkDuplicate(embedding, threshold = 0.95) {
  let best = -2, bestId = null;
  for (let i = 0; i < N; i++) {
    let dot = 0;
    const off = i * DIM;
    for (let d = 0; d < DIM; d++) dot += embedding[d] * embeddings[off + d];
    if (dot > best) { best = dot; bestId = index.petIds[i]; }
  }
  return { cos: +best.toFixed(3), petId: bestId, flagged: best > threshold };
}

// score = alpha * cos_sim + (1 - alpha) * urgence  (hors soi-même)
export function findTwins(embedding, k = 3) {
  const scores = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let dot = 0;
    const off = i * DIM;
    for (let d = 0; d < DIM; d++) dot += embedding[d] * embeddings[off + d];
    // garde-fou anti auto-match (photo déjà dans le catalogue)
    if (dot > 0.999) { scores[i] = -2; continue; }
    scores[i] = ALPHA * dot + (1 - ALPHA) * index.urgency[i];
  }
  const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
  return order.slice(0, k).map((i) => ({
    petId: index.petIds[i],
    cos: +((scores[i] - (1 - ALPHA) * index.urgency[i]) / ALPHA).toFixed(3),
    urgency: index.urgency[i],
    pLongstay: index.pLongstay[i],
    expectedDays: index.expectedDays[i],
    expectedCostMyr: index.expectedCostMyr[i],
    type: index.type[i],
    age: index.age[i],
    img: `/img/${index.petIds[i]}.jpg`,
  }));
}

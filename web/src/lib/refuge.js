// Score refuge — LightGBM multiclasse converti en ONNX, tourne dans le navigateur
const FEATURES = ["Type", "Age", "Breed1", "Breed2", "Gender", "MaturitySize",
  "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
  "Quantity", "Fee", "State"];
const DAYS_MAP = [1, 7, 30, 90, 180];
const FOOD_MYR_PER_DAY = 4.0;
const STERILIZATION_MYR = 120.0;

let session = null;

export async function loadRefugeModel() {
  if (session) return session;
  session = await ort.InferenceSession.create("/models/refuge.onnx",
    { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  return session;
}

export async function scoreRefugeEntry(form) {
  await loadRefugeModel();
  const values = FEATURES.map((f) => Number(form[f]) || 0);
  const t = new ort.Tensor("float32", Float32Array.from(values), [1, FEATURES.length]);
  const outs = await session.run({ input: t });
  // avec zipmap=False : sortie "probabilities" [1, 5]
  const probs = Object.values(outs).find((o) => o.dims?.length === 2).data;
  const pLongstay = probs[4];
  const expectedDays = probs.reduce((s, p, i) => s + p * DAYS_MAP[i], 0);
  const cost = expectedDays * FOOD_MYR_PER_DAY +
    (Number(form.Sterilized) === 1 ? 0 : STERILIZATION_MYR);
  return {
    pLongstay,
    expectedDays,
    expectedCostMyr: Math.round(cost),
    speedPred: probs.indexOf(Math.max(...probs)),
  };
}



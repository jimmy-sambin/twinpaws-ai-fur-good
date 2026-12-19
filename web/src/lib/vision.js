// Inférence vision 100% navigateur (ONNX Runtime Web, WASM)
// Modèle : vision_model_int8.onnx (MobileNetV3 multi-tâches, 1,8 Mo)
// Sorties : score Pawpularity (0-100), 12 flags, embedding 128-d L2
import * as ort from "onnxruntime-web";

const IMG_SIZE = 224;
const FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action",
  "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"];
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let session = null;

export async function loadModel(onProgress) {
  if (session) return session;
  ort.env.wasm.numThreads = 1; // simplicite cross-browser
  ort.env.wasm.wasmPaths = "/ort/"; // self-hosted, zero dependance CDN
  onProgress?.("Chargement du modèle IA (6,4 Mo)…");
  // FP32 : compatible avec tous les builds WASM (l'INT8/ConvInteger n'est
  // pas supporté par onnxruntime-web 1.19, requis pour la limite 25 Mo de Pages)
  session = await ort.InferenceSession.create("/models/vision_model_fp32.onnx",
    { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  onProgress?.("Modèle prêt.");
  return session;
}

// Prétraitement identique à l'entraînement (resize 224, normalize ImageNet)
export async function preprocess(file) {
  const img = await createImageBitmap(file, { resizeWidth: IMG_SIZE, resizeHeight: IMG_SIZE });
  const canvas = new OffscreenCanvas(IMG_SIZE, IMG_SIZE);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const data = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
  const tensor = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  for (let i = 0, px = 0; i < data.length; i += 4, px++) {
    tensor[px] = (data[i] / 255 - MEAN[0]) / STD[0];
    tensor[IMG_SIZE * IMG_SIZE + px] = (data[i + 1] / 255 - MEAN[1]) / STD[1];
    tensor[2 * IMG_SIZE * IMG_SIZE + px] = (data[i + 2] / 255 - MEAN[2]) / STD[2];
  }
  return new ort.Tensor("float32", tensor, [1, 3, IMG_SIZE, IMG_SIZE]);
}

export async function analyze(file) {
  await loadModel();
  const input = await preprocess(file);
  const t0 = performance.now();
  const { score, flags, emb } = await session.run({ input });
  const latencyMs = Math.round(performance.now() - t0);

  const pawpularity = Math.max(0, Math.min(100, Math.round(score.data[0])));
  const flagValues = Object.fromEntries(FLAGS.map((f, i) => [f, flags.data[i]]));
  // normalisation L2 de l'embedding
  let norm = 0;
  for (let i = 0; i < emb.data.length; i++) norm += emb.data[i] * emb.data[i];
  norm = Math.sqrt(norm) || 1;
  const embedding = Float32Array.from(emb.data, (v) => v / norm);

  // Garde-fou "est-ce un animal ?" : visage/yeux/sujet quasi absents
  const animalEvidence = Math.max(flagValues["Face"], flagValues["Eyes"],
    flagValues["Subject Focus"]);
  const looksLikeAnimal = animalEvidence > 0.2;

  return { pawpularity, flags: flagValues, embedding, latencyMs, looksLikeAnimal };
}

export function advices(flags) {
  const tips = [];
  if (flags["Eyes"] < 0.5) tips.push("Cadrez les yeux de votre animal bien en évidence 👀");
  if (flags["Blur"] > 0.5) tips.push("Photo un peu floue — stabilisez le téléphone 📸");
  if (flags["Near"] < 0.5) tips.push("Rapprochez-vous de votre animal");
  if (flags["Face"] < 0.5) tips.push("Le visage n'est pas assez visible");
  if (flags["Group"] > 0.5) tips.push("Plusieurs animaux : isolez celui que vous présentez");
  if (flags["Occlusion"] > 0.5) tips.push("Quelque chose cache votre animal");
  if (!tips.length) tips.push("Excellente photo ! Rien à améliorer 🌟");
  return tips;
}

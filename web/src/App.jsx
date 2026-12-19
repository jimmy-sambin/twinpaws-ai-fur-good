import React, { useEffect, useState, useCallback } from "react";
import { analyze, advices, loadModel } from "./lib/vision.js";
import { loadIndex, findTwins, checkDuplicate } from "./lib/matching.js";
import { scoreRefugeEntry } from "./lib/refuge.js";

const SAMPLES = []; // rempli après chargement de l'index (photos du pool)

export default function App() {
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState("Initialisation…");
  const [analyzing, setAnalyzing] = useState(false);
  const [photoUrl, setPhotoUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [twins, setTwins] = useState(null);
  const [payFor, setPayFor] = useState(null);   // twin sélectionné
  const [paid, setPaid] = useState(null);       // reçu
  const [tab, setTab] = useState("donor");

  useEffect(() => {
    (async () => {
      try {
        await loadIndex();
        await loadModel((s) => setStatus(s));
        setReady(true);
        setStatus("Prêt — chargez une photo de votre animal 🐾");
      } catch (e) {
        setStatus("Erreur de chargement : " + e.message);
      }
    })();
  }, []);

  const run = useCallback(async (file) => {
    if (!file || !ready) return;
    setAnalyzing(true);
    setResult(null);
    setTwins(null);
    setPaid(null);
    setPhotoUrl(URL.createObjectURL(file));
    try {
      const r = await analyze(file);
      setResult(r);
      if (r.looksLikeAnimal) setTwins(findTwins(r.embedding, 3));
    } catch (e) {
      setStatus("Erreur d'analyse : " + e.message);
    } finally {
      setAnalyzing(false);
    }
  }, [ready]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    run(e.dataTransfer.files?.[0]);
  }, [run]);

  const sample = useCallback(async () => {
    // tire une photo du pool de démo et la soumet (nouvelle entrée pour le modèle)
    const idx = await fetch("/data/index.json").then((r) => r.json());
    const pet = idx.petIds[Math.floor(Math.random() * idx.petIds.length)];
    const blob = await fetch(`/img/${pet}.jpg`).then((r) => r.blob());
    run(new File([blob], `${pet}.jpg`, { type: "image/jpeg" }));
  }, [run]);

  return (
    <div className="page" onDrop={onDrop} onDragOver={(e) => e.preventDefault()}>
      <nav className="tabs">
        <button className={tab === "donor" ? "tab active" : "tab"} onClick={() => setTab("donor")}>👤 J'ai un animal</button>
        <button className={tab === "shelter" ? "tab active" : "tab"} onClick={() => setTab("shelter")}>🏠 Je suis un refuge</button>
        <button className={tab === "transparency" ? "tab active" : "tab"} onClick={() => setTab("transparency")}>🔍 Transparence</button>
      </nav>

      <header className="hero">
        <h1>TwinPaws 🐾</h1>
        <p className="tagline">
          La photo de <b>votre</b> animal finance son <b>jumeau</b> oublié en refuge.
        </p>
        <p className="sub">
          Audit photo IA en direct dans votre navigateur — aucune donnée envoyée, coût
          d'inférence quasi nul pour les refuges.
        </p>
      </header>

      {!ready && <div className="banner loading">{status}</div>}

      {tab === "shelter" && <RefugeTab ready={ready} />}
      {tab === "transparency" && <TransparencyTab />}

      {tab === "donor" && (<>
      <section className="upload">
        <label className="dropzone">
          <input type="file" accept="image/*" hidden
            onChange={(e) => run(e.target.files?.[0])} />
          <span className="big">📷</span>
          <span>{ready ? "Déposez ou choisissez une photo" : "Chargement du modèle…"}</span>
          <small>JPG / PNG — le modèle tourne localement (WASM, ~30 ms)</small>
        </label>
        <button className="ghost" onClick={sample} disabled={!ready}>
          🎲 Essayer avec une photo exemple
        </button>
      </section>

      {photoUrl && (
        <section className="grid">
          <div className="card photo-card">
            <img src={photoUrl} alt="photo analysée" />
          </div>

          <div className="card">
            <h2>Audit photo IA</h2>
            {analyzing && <p className="muted">Analyse en cours…</p>}
            {result && (
              <>
                <div className="score-row">
                  <div className="gauge">
                    <span className="score">{result.pawpularity}</span>
                    <span className="of">/ 100</span>
                  </div>
                  <div className="latency">inférence locale : <b>{result.latencyMs} ms</b></div>
                </div>
                <ul className="tips">
                  {advices(result.flags).map((t) => <li key={t}>{t}</li>)}
                </ul>
              </>
            )}
            {result && !result.looksLikeAnimal && (
              <div className="banner warn">
                On dirait que ce n'est pas un chien ou un chat — essayez une autre photo ! 🐶🐱
              </div>
            )}
          </div>
        </section>
      )}

      {tab === "donor" && twins && (
        <section>
          <h2 className="section-title">
            Vos jumeaux de refuge — 3 animaux qui vous ressemblent et ont besoin de vous
          </h2>
          <div className="twins">
            {twins.map((t) => (
              <div className="card twin" key={t.petId}>
                <img src={t.img} alt="jumeau de refuge"
                  onError={(e) => { e.target.style.display = "none"; }} />
                <div className="twin-body">
                  <div className="risk">
                    <span className="risk-num">{Math.round(t.pLongstay * 100)}%</span>
                    <span className="risk-label">de risque d'attente &gt; 100 jours</span>
                  </div>
                  <ul className="facts">
                    <li>{t.type === 1 ? "🐶 Chien" : "🐱 Chat"} · {t.age} mois</li>
                    <li>Survie estimée : <b>{t.expectedCostMyr} MYR</b></li>
                    <li>Similarité visuelle : {Math.round(t.cos * 100)}%</li>
                  </ul>
                  <button className="cta" onClick={() => setPayFor(t)}>
                    💛 Parrainer ce jumeau — 10 MYR
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === "donor" && payFor && !paid && (
        <Payment twin={payFor} onDone={setPaid} onCancel={() => setPayFor(null)} />
      )}
      {tab === "donor" && paid && <Receipt receipt={paid} onClose={() => { setPaid(null); setPayFor(null); }} />}
      </>)}

      <footer className="footer">
        <p>
          🔒 Paiement <b>sandbox simulé</b> (aucun débit réel) · Transparence : 85 % au refuge,
          frais passerelle 10 %, hébergement 5 % ·
          Pool de démo : 150 animaux les plus urgents + 150 aléatoires.
        </p>
      </footer>
    </div>
  );
}

function RefugeTab({ ready }) {
  const [form, setForm] = useState({
    Type: 1, Age: 12, Breed1: 307, Breed2: 0, Gender: 1, MaturitySize: 2,
    FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1,
    Quantity: 1, Fee: 0, State: 14,
  });
  const [file, setFile] = useState(null);
  const [photoUrl, setPhotoUrl] = useState(null);
  const [vision, setVision] = useState(null);
  const [result, setResult] = useState(null);
  const [dup, setDup] = useState(null);
  const [busy, setBusy] = useState(false);

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const submit = async () => {
    if (!file) return;
    setBusy(true);
    setResult(null);
    setDup(null);
    try {
      const v = await analyze(file);
      setVision(v);
      const s = await scoreRefugeEntry(form);
      const d = checkDuplicate(v.embedding);
      setResult({ ...s, pawpularity: v.pawpularity, latencyMs: v.latencyMs });
      setDup(d);
    } catch (e) {
      alert("Erreur : " + e.message);
    } finally {
      setBusy(false);
    }
  };

  const sel = (label, k, options) => (
    <label className="field">
      <span>{label}</span>
      <select value={form[k]} onChange={set(k)}>
        {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
    </label>
  );

  return (
    <section className="refuge">
      <div className="card">
        <h2>Soumettre une nouvelle fiche refuge</h2>
        <p className="muted">Score de risque calculé dans votre navigateur (ONNX, 0,24 ms) —</p>
        <div className="form-grid">
          {sel("Espèce", "Type", [[1, "Chien"], [2, "Chat"]])}
          <label className="field"><span>Âge (mois)</span>
            <input type="number" min="0" max="300" value={form.Age} onChange={set("Age")} /></label>
          {sel("Race principale", "Breed1", [[307, "Croisé / Mixed"], [265, "Chat tigré (DSH)"],
            [266, "Chat à poils longs"], [178, "Yorkshire Terrier"], [179, "Shih Tzu"],
            [302, "Autre"]])}
          {sel("Sexe", "Gender", [[1, "Femelle"], [2, "Mâle"], [3, "Groupe mixte"]])}
          {sel("Taille", "MaturitySize", [[1, "Mini"], [2, "Petite"], [3, "Moyenne"], [4, "Grande"]])}
          {sel("Poil", "FurLength", [[1, "Court"], [2, "Moyen"], [3, "Long"]])}
          {sel("Vacciné", "Vaccinated", [[1, "Oui"], [2, "Non"], [3, "Inconnu"]])}
          {sel("Vermifugé", "Dewormed", [[1, "Oui"], [2, "Non"], [3, "Inconnu"]])}
          {sel("Stérilisé", "Sterilized", [[1, "Oui"], [2, "Non"], [3, "Inconnu"]])}
          {sel("Santé", "Health", [[1, "Bonne"], [2, "À surveiller"], [3, "Grave"]])}
          <label className="field"><span>Nombre d'animaux</span>
            <input type="number" min="1" max="20" value={form.Quantity} onChange={set("Quantity")} /></label>
          <label className="field"><span>Frais d'adoption (MYR)</span>
            <input type="number" min="0" value={form.Fee} onChange={set("Fee")} /></label>
          {sel("État (Malaisie)", "State", [[14, "Selangor"], [16, "Kuala Lumpur"],
            [4, "Johor"], [13, "Penang"], [10, "Perak"], [12, "Kedah"]])}
        </div>
        <div className="upload-row">
          <label className="dropzone small">
            <input type="file" accept="image/*" hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) { setFile(f); setPhotoUrl(URL.createObjectURL(f)); }
              }} />
            <span>{photoUrl ? "✅ Photo chargée" : "📷 Photo de l'animal"}</span>
          </label>
          {photoUrl && <img className="thumb" src={photoUrl} alt="fiche" />}
        </div>
        <button className="cta" onClick={submit} disabled={!ready || !file || busy}>
          {busy ? "⏳ Analyse…" : "🧮 Évaluer le risque de cette fiche"}
        </button>

        {result && (
          <div className="refuge-result">
            <div className="risk">
              <span className="risk-num">{Math.round(result.pLongstay * 100)}%</span>
              <span className="risk-label">de risque d'attente &gt; 100 jours</span>
            </div>
            <ul className="facts">
              <li>Durée de refuge attendue : <b>{Math.round(result.expectedDays)} jours</b></li>
              <li>Déficit de survie estimé : <b>{result.expectedCostMyr} MYR</b></li>
              <li>Qualité photo (Pawpularity) : <b>{result.pawpularity}/100</b> — inférence {result.latencyMs} ms</li>
            </ul>
            {dup && dup.flagged && (
              <div className="banner warn">⚠️ Photo quasi identique déjà dans le catalogue
                ({Math.round(dup.cos * 100)} % de similitude avec {dup.petId.slice(0, 8)}…) —
                <b> revue humaine requise</b> avant mise en ligne.</div>
            )}
            {dup && !dup.flagged && (
              <div className="banner ok">✅ Aucune photo similaire dans le catalogue
                (max {Math.round(dup.cos * 100)} %) — fiche acceptée pour le pool de parrainage.</div>
            )}
          </div>
        )}
      </div>
    </section>
  );}

function TransparencyTab() {
  return (
    <section className="transparency">
      <div className="card">
        <h2>💰 Unit economics (par 1 000 utilisateurs actifs/mois)</h2>
        <table className="receipt-table">
          <tbody>
            <tr><td>Hébergement (statique, Cloudflare Pages)</td><td>0 $</td></tr>
            <tr><td>Inférence IA (100 % navigateur, WASM)</td><td>0 $</td></tr>
            <tr><td>Index jumeaux (CDN, 3,6 Mo / visiteur)</td><td>~0,15 $</td></tr>
            <tr><td>Total coût</td><td><b>&lt; 1 $</b></td></tr>
            <tr><td>Revenus attendus (5-8 % × 2,30 $)</td><td><b>115-184 $</b></td></tr>
            <tr><td>Marge</td><td className="ok-text"><b>&gt; 99 %</b></td></tr>
          </tbody>
        </table>
      </div>
      <div className="card">
        <h2>🧮 Impact mesuré (validation hors-échantillon)</h2>
        <ul className="tips">
          <li>Simulation de parrainage : <b>+22 % de jours de refuge couverts</b> vs allocation aléatoire</li>
          <li><b>88 %</b> des animaux financés sont de vrais long-stay (base : 28 %)</li>
          <li>Modèle visuel : AUC long-stay 0,78 (calibrée), validation GroupKFold par sauveteur</li>
          <li>Modèle refuge (formulaire) : AUC 0,71 — limites documentées, pas de texte ni d'historique</li>
          <li>Compromis Pareto α = 0,3 : 98,7 % de l'urgence captée à similarité visuelle 0,76</li>
        </ul>
      </div>
      <div className="card">
        <h2>🛡️ Lutte anti-abus</h2>
        <ul className="tips">
          <li>Détection de photos quasi identiques (cosinus &gt; 0,95) : 3 766 paires connues</li>
          <li>Politique : <b>revue humaine</b>, pas de blocage automatique (les portées légitimes partagent des photos proches)</li>
          <li>Paiement sandbox : hooks FPX / Touch 'n Go / carte simulés, aucun débit réel</li>
          <li>Aucun scraping de PetFinder.my — uniquement les datasets officiels du concours</li>
        </ul>
      </div>
    </section>
  );}

function Payment({ twin, onDone, onCancel }) {
  const [phase, setPhase] = useState("choose"); // choose | processing
  const pay = () => {
    setPhase("processing");
    setTimeout(() => {
      onDone({
        twin,
        amountMyr: 10,
        split: { refuge: 8.5, passerelle: 1.0, hebergement: 0.5 },
        ref: "TP-" + Math.random().toString(36).slice(2, 8).toUpperCase(),
      });
    }, 1800);
  };
  return (
    <div className="modal-back" onClick={onCancel}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        {phase === "choose" ? (
          <>
            <h2>Parrainer le jumeau {twin.petId.slice(0, 8)}…</h2>
            <p>10 MYR ≈ 2,30 $ — 30 jours de nourriture</p>
            <div className="pay-methods">
              <button onClick={pay}>🏦 FPX (banque en ligne)</button>
              <button onClick={pay}>📱 Touch 'n Go eWallet</button>
              <button onClick={pay}>💳 Carte bancaire</button>
            </div>
            <p className="muted">Paiement sandbox simulé — aucun débit réel.</p>
            <button className="ghost" onClick={onCancel}>Annuler</button>
          </>
        ) : (
          <h2>⏳ Traitement sandbox…</h2>
        )}
      </div>
    </div>
  );
}

function Receipt({ receipt, onClose }) {
  const { twin, amountMyr, split, ref } = receipt;
  return (
    <div className="modal-back">
      <div className="modal">
        <h2>✅ Merci ! Reçu {ref}</h2>
        <img className="receipt-img" src={twin.img} alt="jumeau parrainé" />
        <p><b>{amountMyr} MYR</b> pour {twin.expectedDays} jours de survie en plus.</p>
        <table className="receipt-table">
          <tbody>
            <tr><td>Refuge / sauveteur</td><td>{split.refuge} MYR</td></tr>
            <tr><td>Frais passerelle (simulés)</td><td>{split.passerelle} MYR</td></tr>
            <tr><td>Hébergement & IA</td><td>{split.hebergement} MYR</td></tr>
          </tbody>
        </table>
        <button className="cta" onClick={onClose}>Fermer</button>
      </div>
    </div>
  );
}

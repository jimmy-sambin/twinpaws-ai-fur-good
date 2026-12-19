import React, { useEffect, useState, useCallback } from "react";
import { analyze, advices, loadModel } from "./lib/vision.js";
import { loadIndex, findTwins, checkDuplicate } from "./lib/matching.js";
import { scoreRefugeEntry } from "./lib/refuge.js";

export default function App() {
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState("Loading…");
  const [analyzing, setAnalyzing] = useState(false);
  const [photoUrl, setPhotoUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [twins, setTwins] = useState(null);
  const [payFor, setPayFor] = useState(null);   // selected twin
  const [paid, setPaid] = useState(null);       // receipt
  const [tab, setTab] = useState("donor");

  useEffect(() => {
    (async () => {
      try {
        await loadIndex();
        await loadModel((s) => setStatus(s));
        setReady(true);
        setStatus("Ready — upload a photo of your pet 🐾");
      } catch (e) {
        setStatus("Loading error: " + e.message);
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
      setStatus("Analysis error: " + e.message);
    } finally {
      setAnalyzing(false);
    }
  }, [ready]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    run(e.dataTransfer.files?.[0]);
  }, [run]);

  const sample = useCallback(async () => {
    const idx = await fetch("/data/index.json").then((r) => r.json());
    const pet = idx.petIds[Math.floor(Math.random() * idx.petIds.length)];
    const blob = await fetch(`/img/${pet}.jpg`).then((r) => r.blob());
    run(new File([blob], `${pet}.jpg`, { type: "image/jpeg" }));
  }, [run]);

  return (
    <div className="page" onDrop={onDrop} onDragOver={(e) => e.preventDefault()}>
      <nav className="tabs">
        <button className={tab === "donor" ? "tab active" : "tab"} onClick={() => setTab("donor")}>👤 I have a pet</button>
        <button className={tab === "shelter" ? "tab active" : "tab"} onClick={() => setTab("shelter")}>🏠 I'm a shelter</button>
        <button className={tab === "transparency" ? "tab active" : "tab"} onClick={() => setTab("transparency")}>🔍 Transparency</button>
      </nav>

      <header className="hero">
        <h1>TwinPaws 🐾</h1>
        <p className="tagline">
          The photo of <b>your</b> pet funds its <b>twin</b> left behind in a shelter.
        </p>
        <p className="sub">
          AI photo audit live in your browser — no data leaves your device, and
          inference costs shelters next to nothing.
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
          <span>{ready ? "Drop or choose a photo" : "Loading the model…"}</span>
          <small>JPG / PNG — the model runs locally (WASM, ~60 ms)</small>
        </label>
        <button className="ghost" onClick={sample} disabled={!ready}>
          🎲 Try a sample photo
        </button>
      </section>

      {photoUrl && (
        <section className="grid">
          <div className="card photo-card">
            <img src={photoUrl} alt="analyzed photo" />
          </div>

          <div className="card">
            <h2>AI photo audit</h2>
            {analyzing && <p className="muted">Analyzing…</p>}
            {result && (
              <>
                <div className="score-row">
                  <div className="gauge">
                    <span className="score">{result.pawpularity}</span>
                    <span className="of">/ 100</span>
                  </div>
                  <div className="latency">local inference: <b>{result.latencyMs} ms</b></div>
                </div>
                <ul className="tips">
                  {advices(result.flags).map((t) => <li key={t}>{t}</li>)}
                </ul>
              </>
            )}
            {result && !result.looksLikeAnimal && (
              <div className="banner warn">
                This doesn't look like a dog or a cat — try another photo! 🐶🐱
              </div>
            )}
          </div>
        </section>
      )}

      {twins && (
        <section>
          <h2 className="section-title">
            Your shelter twins — 3 animals who look like yours and need you
          </h2>
          <div className="twins">
            {twins.map((t) => (
              <div className="card twin" key={t.petId}>
                <img src={t.img} alt="shelter twin"
                  onError={(e) => { e.target.style.display = "none"; }} />
                <div className="twin-body">
                  <div className="risk">
                    <span className="risk-num">{Math.round(t.pLongstay * 100)}%</span>
                    <span className="risk-label">risk of waiting &gt; 100 days</span>
                  </div>
                  <ul className="facts">
                    <li>{t.type === 1 ? "🐶 Dog" : "🐱 Cat"} · {t.age} months</li>
                    <li>Survival cost: <b>{t.expectedCostMyr} MYR</b></li>
                    <li>Visual similarity: {Math.round(t.cos * 100)}%</li>
                  </ul>
                  <button className="cta" onClick={() => setPayFor(t)}>
                    💛 Sponsor this twin — 10 MYR
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {payFor && !paid && (
        <Payment twin={payFor} onDone={setPaid} onCancel={() => setPayFor(null)} />
      )}
      {paid && <Receipt receipt={paid} onClose={() => { setPaid(null); setPayFor(null); }} />}
      </>)}

      <footer className="footer">
        <p>
          🔒 Sandbox payment (no real charge) · Transparency: 85% to the shelter,
          10% gateway fee, 5% hosting · Demo pool: 150 most-urgent + 150 random animals.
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
      alert("Error: " + e.message);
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
        <h2>Submit a new shelter listing</h2>
        <p className="muted">Risk score computed in your browser (ONNX, 0.18 ms) —</p>
        <div className="form-grid">
          {sel("Species", "Type", [[1, "Dog"], [2, "Cat"]])}
          <label className="field"><span>Age (months)</span>
            <input type="number" min="0" max="300" value={form.Age} onChange={set("Age")} /></label>
          {sel("Main breed", "Breed1", [[307, "Mixed breed"], [265, "Tabby cat (DSH)"],
            [266, "Long-haired cat"], [178, "Yorkshire Terrier"], [179, "Shih Tzu"],
            [302, "Other"]])}
          {sel("Gender", "Gender", [[1, "Female"], [2, "Male"], [3, "Mixed group"]])}
          {sel("Size", "MaturitySize", [[1, "Mini"], [2, "Small"], [3, "Medium"], [4, "Large"]])}
          {sel("Fur", "FurLength", [[1, "Short"], [2, "Medium"], [3, "Long"]])}
          {sel("Vaccinated", "Vaccinated", [[1, "Yes"], [2, "No"], [3, "Unknown"]])}
          {sel("Dewormed", "Dewormed", [[1, "Yes"], [2, "No"], [3, "Unknown"]])}
          {sel("Sterilized", "Sterilized", [[1, "Yes"], [2, "No"], [3, "Unknown"]])}
          {sel("Health", "Health", [[1, "Good"], [2, "Needs care"], [3, "Serious"]])}
          <label className="field"><span>Number of animals</span>
            <input type="number" min="1" max="20" value={form.Quantity} onChange={set("Quantity")} /></label>
          <label className="field"><span>Adoption fee (MYR)</span>
            <input type="number" min="0" value={form.Fee} onChange={set("Fee")} /></label>
          {sel("State (Malaysia)", "State", [[14, "Selangor"], [16, "Kuala Lumpur"],
            [4, "Johor"], [13, "Penang"], [10, "Perak"], [12, "Kedah"]])}
        </div>
        <div className="upload-row">
          <label className="dropzone small">
            <input type="file" accept="image/*" hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) { setFile(f); setPhotoUrl(URL.createObjectURL(f)); }
              }} />
            <span>{photoUrl ? "✅ Photo loaded" : "📷 Pet photo"}</span>
          </label>
          {photoUrl && <img className="thumb" src={photoUrl} alt="listing" />}
        </div>
        <button className="cta" onClick={submit} disabled={!ready || !file || busy}>
          {busy ? "⏳ Scoring…" : "🧮 Score this listing"}
        </button>

        {result && (
          <div className="refuge-result">
            <div className="risk">
              <span className="risk-num">{Math.round(result.pLongstay * 100)}%</span>
              <span className="risk-label">risk of waiting &gt; 100 days</span>
            </div>
            <ul className="facts">
              <li>Expected shelter stay: <b>{Math.round(result.expectedDays)} days</b></li>
              <li>Estimated survival deficit: <b>{result.expectedCostMyr} MYR</b></li>
              <li>Photo quality (Pawpularity): <b>{result.pawpularity}/100</b> — inference {result.latencyMs} ms</li>
            </ul>
            {dup && dup.flagged && (
              <div className="banner warn">⚠️ A nearly identical photo already exists in the catalog
                ({Math.round(dup.cos * 100)}% similarity with {dup.petId.slice(0, 8)}…) —
                <b> human review required</b> before listing.</div>
            )}
            {dup && !dup.flagged && (
              <div className="banner ok">✅ No similar photo in the catalog
                (max {Math.round(dup.cos * 100)}%) — listing accepted into the sponsorship pool.</div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function TransparencyTab() {
  return (
    <section className="transparency">
      <div className="card">
        <h2>💰 Unit economics (per 1,000 active users/month)</h2>
        <table className="receipt-table">
          <tbody>
            <tr><td>Hosting (static, Cloudflare Pages)</td><td>US$0</td></tr>
            <tr><td>AI inference (100% in-browser WASM)</td><td>US$0</td></tr>
            <tr><td>Twin index (CDN, ~9 MB/visitor)</td><td>~US$0.15</td></tr>
            <tr><td>Total cost</td><td><b>&lt; US$1</b></td></tr>
            <tr><td>Expected revenue (5–8% × $2.30)</td><td><b>US$115–184</b></td></tr>
            <tr><td>Margin</td><td className="ok-text"><b>&gt; 99%</b></td></tr>
          </tbody>
        </table>
      </div>
      <div className="card">
        <h2>🧮 Measured impact (out-of-sample validation)</h2>
        <ul className="tips">
          <li>Sponsorship simulation: <b>+22% shelter days covered</b> vs random allocation</li>
          <li><b>88%</b> of funded animals are true long-stays (base rate: 28%)</li>
          <li>Vision model: long-stay AUC 0.78 (calibrated), GroupKFold-by-rescuer validation</li>
          <li>Shelter model (form only): AUC 0.71 — documented limits, no text or history features</li>
          <li>Pareto trade-off α = 0.3: 99% of urgency captured at 0.837 visual similarity</li>
        </ul>
      </div>
      <div className="card">
        <h2>🛡️ Anti-abuse</h2>
        <ul className="tips">
          <li>Near-identical photo detection (cosine &gt; 0.95): 36,824 known pairs</li>
          <li>Policy: <b>human review</b>, no auto-ban (legitimate litters share similar photos)</li>
          <li>Sandbox payments: FPX / Touch'n Go / card hooks simulated, no real charge</li>
          <li>No scraping of PetFinder.my — official competition datasets only</li>
        </ul>
      </div>
    </section>
  );
}

function Payment({ twin, onDone, onCancel }) {
  const [phase, setPhase] = useState("choose"); // choose | processing
  const pay = () => {
    setPhase("processing");
    setTimeout(() => {
      onDone({
        twin,
        amountMyr: 10,
        split: { shelter: 8.5, gateway: 1.0, hosting: 0.5 },
        ref: "TP-" + Math.random().toString(36).slice(2, 8).toUpperCase(),
      });
    }, 1800);
  };
  return (
    <div className="modal-back" onClick={onCancel}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        {phase === "choose" ? (
          <>
            <h2>Sponsor twin {twin.petId.slice(0, 8)}…</h2>
            <p>10 MYR ≈ US$2.30 — 30 days of food</p>
            <div className="pay-methods">
              <button onClick={pay}>🏦 FPX (online banking)</button>
              <button onClick={pay}>📱 Touch 'n Go eWallet</button>
              <button onClick={pay}>💳 Card</button>
            </div>
            <p className="muted">Sandbox payment — no real charge.</p>
            <button className="ghost" onClick={onCancel}>Cancel</button>
          </>
        ) : (
          <h2>⏳ Processing (sandbox)…</h2>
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
        <h2>✅ Thank you! Receipt {ref}</h2>
        <img className="receipt-img" src={twin.img} alt="sponsored twin" />
        <p><b>{amountMyr} MYR</b> funds {twin.expectedDays} more days of survival.</p>
        <table className="receipt-table">
          <tbody>
            <tr><td>Shelter / rescuer</td><td>{split.shelter} MYR</td></tr>
            <tr><td>Gateway fee (simulated)</td><td>{split.gateway} MYR</td></tr>
            <tr><td>Hosting &amp; AI</td><td>{split.hosting} MYR</td></tr>
          </tbody>
        </table>
        <button className="cta" onClick={onClose}>Close</button>
      </div>
    </div>
  );
}

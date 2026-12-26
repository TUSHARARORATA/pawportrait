// PawPortrait: all inference runs in the browser. No photo is uploaded anywhere.
const MODEL_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx";
const $ = (id) => document.getElementById(id);
let heads = null, metrics = null, session = null, current = null, paid = false;

const GOOD = { "Eyes": "Show both eyes clearly. Get down to your pet's eye level.",
  "Face": "Make sure the face is visible and facing the camera.",
  "Near": "Get closer so your pet fills most of the frame.",
  "Subject Focus": "Keep your pet as the clear subject. Use a plain background." };
const BAD = { "Blur": "The photo looks blurry. Hold steady and shoot in daylight.",
  "Occlusion": "Something is blocking your pet. Clear the view (cage bars, hands, objects).",
  "Info": "Remove text, logos or frames on the photo.",
  "Collage": "Use one clear photo, not a collage.",
  "Human": "Crop people out so the focus stays on the pet." };

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((b) => b.onclick = () => showTab(b.dataset.tab));
function showTab(t) {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.dataset.tab === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === t));
}

// ---------- load small assets ----------
async function loadJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(u + " " + r.status); return r.json(); }
(async () => {
  try { heads = await loadJSON("heads.json"); } catch (e) { $("status").textContent = "Model heads not found (heads.json)."; }
  try { metrics = await loadJSON("metrics.json"); renderMetrics(); } catch (e) { $("metrics").textContent = "Metrics file not found yet."; }
  try { renderQueue(await loadJSON("demo_pets.json")); } catch (e) { $("queueStats").textContent = "Demo queue not found yet."; }
  renderCosts();
})();

async function getSession() {
  if (session) return session;
  $("status").textContent = "Loading the on-device model (about 89 MB, first time only)…";
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
  session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  return session;
}

// ---------- photo input ----------
$("file").onchange = (e) => e.target.files[0] && setPhoto(URL.createObjectURL(e.target.files[0]));
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); };
drop.ondrop = (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setPhoto(URL.createObjectURL(f)); };
function setPhoto(src) {
  const img = $("preview");
  img.onload = () => { img.hidden = false; $("dropText").hidden = true; $("analyse").disabled = !heads; };
  img.src = src; $("results").hidden = true; $("cardBox").hidden = true; paid = false;
}

// ---------- preprocessing: identical to the Kaggle notebook ----------
// Port of Pillow's bicubic resample (a = -0.5, antialiased when shrinking), so the browser
// sees the same pixels as the notebook. Canvas drawImage scaling differs enough to shift results.
function cubic(x) { x = Math.abs(x); const a = -0.5;
  return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; }
function resamplePass(src, sw, sh, out, horizontal) {
  const inN = horizontal ? sw : sh, scale = inN / out, fs = Math.max(scale, 1), support = 2 * fs;
  const dw = horizontal ? out : sw, dh = horizontal ? sh : out, dst = new Uint8ClampedArray(dw * dh * 3);
  for (let i = 0; i < out; i++) {
    const center = (i + 0.5) * scale, lo = Math.max(Math.trunc(center - support + 0.5), 0);
    const hi = Math.min(Math.trunc(center + support + 0.5), inN), ws = []; let tot = 0;
    for (let j = lo; j < hi; j++) { const v = cubic((j - center + 0.5) / fs); ws.push(v); tot += v; }
    for (let k = 0; k < ws.length; k++) ws[k] /= tot || 1;
    const lines = horizontal ? sh : sw;
    for (let l = 0; l < lines; l++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < ws.length; k++) {
        const p = horizontal ? (l * sw + lo + k) * 3 : ((lo + k) * sw + l) * 3;
        r += src[p] * ws[k]; g += src[p + 1] * ws[k]; b += src[p + 2] * ws[k];
      }
      const q = horizontal ? (l * dw + i) * 3 : (i * dw + l) * 3;
      dst[q] = Math.round(r); dst[q + 1] = Math.round(g); dst[q + 2] = Math.round(b);
    }
  }
  return dst;
}
function toTensor(img) {
  const S = 224, mean = heads.preprocess.mean, std = heads.preprocess.std;
  const w = img.naturalWidth, h = img.naturalHeight, s = S / Math.min(w, h);
  const rw = Math.max(S, Math.round(w * s)), rh = Math.max(S, Math.round(h * s));
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"); g.drawImage(img, 0, 0);
  const rgba = g.getImageData(0, 0, w, h).data, rgb = new Uint8ClampedArray(w * h * 3);
  for (let i = 0; i < w * h; i++) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
  const hp = rw === w ? rgb : resamplePass(rgb, w, h, rw, true);
  const px = rh === h ? hp : resamplePass(hp, rw, h, rh, false);
  const l = Math.floor((rw - S) / 2), t = Math.floor((rh - S) / 2), out = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const p = ((y + t) * rw + x + l) * 3, i = y * S + x;
    for (let k = 0; k < 3; k++) out[k * S * S + i] = (px[p + k] / 255 - mean[k]) / std[k];
  }
  return new ort.Tensor("float32", out, [1, 3, S, S]);
}
const dot = (w, x) => { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * x[i]; return s; };
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

async function embed(img) {
  const sess = await getSession();
  const res = await sess.run({ [sess.inputNames[0]]: toTensor(img) });
  const e = (res.image_embeds || res[sess.outputNames[0]]).data;
  let n = 0; for (const v of e) n += v * v; n = Math.sqrt(n);
  return Array.from(e, (v) => v / n);
}

$("analyse").onclick = async () => {
  $("analyse").disabled = true;
  try {
    const t0 = performance.now();
    const e = await embed($("preview"));
    const appeal = dot(heads.appeal.w, e) + heads.appeal.b;
    const pct = heads.appeal.pct.findIndex((v) => v >= appeal);
    const flags = Object.fromEntries(Object.entries(heads.flags).map(([k, h]) => [k, sigmoid(dot(h.w, e) + h.b)]));
    const slow = sigmoid(dot(heads.slow_photo.w, e) + heads.slow_photo.b);
    current = { appeal, pct: pct < 0 ? 100 : pct, flags, slow };
    $("status").textContent = `Analysed on your device in ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
    renderResults(); drawCard(); $("cardBox").hidden = false;
  } catch (err) { $("status").textContent = "Could not analyse: " + err.message; }
  $("analyse").disabled = false;
};

function renderResults() {
  const r = current; $("results").hidden = false;
  $("pct").textContent = r.pct + "%"; $("pctBar").style.width = r.pct + "%";
  $("riskLine").textContent = r.slow > 0.4 ? "From the photo alone, this pet looks at higher risk of a long wait. A great card matters even more." : "";
  const tips = [];
  for (const [k, t] of Object.entries(GOOD)) if (r.flags[k] !== undefined && r.flags[k] < 0.5) tips.push(t);
  for (const [k, t] of Object.entries(BAD)) if (r.flags[k] !== undefined && r.flags[k] > 0.35) tips.push(t);
  if (!tips.length) tips.push("Nice photo! Clear face, close and in focus. Share the card below.");
  $("tips").innerHTML = tips.map((t) => `<li>${t}</li>`).join("");
  $("flagTable").innerHTML = Object.entries(r.flags).map(([k, v]) => `<tr><td>${k}</td><td>${Math.round(v * 100)}%</td></tr>`).join("");
}

// ---------- fundraising card ----------
function drawCard() {
  const c = $("cardCanvas"), g = c.getContext("2d"), W = c.width, H = c.height, img = $("preview");
  const name = ($("petName").value || "This pet").trim(), shelter = ($("shelterName").value || "a local rescue").trim();
  const link = ($("donate").value || "").trim();
  g.fillStyle = "#fffaf3"; g.fillRect(0, 0, W, H);
  // photo: cover-crop into the top area
  const ph = 860, s = Math.max(W / img.naturalWidth, ph / img.naturalHeight);
  const dw = img.naturalWidth * s, dh = img.naturalHeight * s;
  g.save(); g.beginPath(); g.rect(0, 0, W, ph); g.clip(); g.drawImage(img, (W - dw) / 2, (ph - dh) / 2, dw, dh); g.restore();
  // text column stops short of the QR code (300 px + white margin) when there is one
  const textW = link ? W - 60 - 324 - 60 - 24 : W - 120;
  let fs = 84; g.font = `bold ${fs}px system-ui, sans-serif`;
  while (fs > 48 && g.measureText(`Help ${name}`).width > W - 120) { fs -= 4; g.font = `bold ${fs}px system-ui, sans-serif`; }
  g.fillStyle = "#2b2118"; g.fillText(`Help ${name}`, 60, ph + 110);
  g.font = "38px system-ui, sans-serif"; g.fillStyle = "#7a6a5c";
  const words = `Every donation feeds and treats rescue pets at ${shelter}.`.split(" "), lines = [];
  for (const w of words) { const t = lines.length ? lines[lines.length - 1] + " " + w : w;
    if (lines.length && g.measureText(t).width <= textW) lines[lines.length - 1] = t; else lines.push(w); }
  lines.slice(0, 3).forEach((l, i) => g.fillText(l, 60, ph + 172 + i * 48));
  g.fillStyle = "#e0662f"; g.font = "bold 44px system-ui, sans-serif";
  g.fillText(link ? "Scan to donate →" : "Ask us how to help", 60, ph + 340);
  if (link) {
    const qr = qrcode(0, "M"); qr.addData(link); qr.make();
    const n = qr.getModuleCount(), size = 300, cell = size / n, x0 = W - size - 60, y0 = H - size - 60;
    g.fillStyle = "#fff"; g.fillRect(x0 - 12, y0 - 12, size + 24, size + 24); g.fillStyle = "#000";
    for (let r = 0; r < n; r++) for (let q = 0; q < n; q++) if (qr.isDark(r, q)) g.fillRect(x0 + q * cell, y0 + r * cell, Math.ceil(cell), Math.ceil(cell));
  } else {
    g.font = "30px system-ui"; g.fillStyle = "#7a6a5c"; g.fillText("(add a donation link for a QR code)", W - 560, H - 60);
  }
  if (!paid) {
    g.save(); g.globalAlpha = 0.35; g.fillStyle = "#2b2118"; g.font = "bold 36px system-ui";
    g.fillText("made free with PawPortrait", 60, H - 50); g.restore();
  }
}
["petName", "shelterName", "donate"].forEach((id) => $(id).oninput = () => current && drawCard());

function download(scale) {
  const src = $("cardCanvas"), c = document.createElement("canvas");
  c.width = src.width * scale; c.height = src.height * scale;
  const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(src, 0, 0, c.width, c.height);
  c.toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b);
    a.download = `help-${($("petName").value || "pet").toLowerCase().replace(/\W+/g, "-")}.png`; a.click(); }, "image/png");
}
$("downloadFree").onclick = () => download(0.6);
$("unlock").onclick = () => { $("payShelter").textContent = $("shelterName").value || "the shelter"; $("payDlg").showModal(); };
$("payDlg").onclose = () => {
  const v = $("payDlg").returnValue;
  if (v && v !== "cancel") { paid = true; drawCard(); download(1);
    $("status").textContent = `Thank you! Simulated payment of $${v} recorded for ${$("shelterName").value || "the shelter"}. HD card downloaded.`; }
};

// ---------- shelter queue ----------
function renderQueue(d) {
  const pets = d.pets || [];
  const slow = pets.filter((p) => p.actually_slow).length;
  $("queueStats").textContent = `${pets.length} held-out pets, sorted by predicted risk. In the real records, ${slow} of them (${Math.round(100 * slow / Math.max(1, pets.length))}%) waited more than 100 days.`;
  $("queue").innerHTML = pets.map((p, i) => `
    <div class="pet"><img src="${p.img}" alt="${p.type}" loading="lazy">
      <div class="b"><b>${escapeHtml(p.name)}</b> · ${p.type}, ${p.age_months} mo
        <div class="risk"><div style="width:${Math.round(p.risk * 100)}%"></div></div>
        <span class="small muted">Long-wait risk ${Math.round(p.risk * 100)}% · ${p.photos} photo(s)</span><br>
        <button data-i="${i}" class="mk">Make a card</button></div></div>`).join("");
  document.querySelectorAll(".mk").forEach((b) => b.onclick = () => {
    const p = pets[+b.dataset.i]; $("petName").value = p.name; setPhoto(p.img); showTab("coach"); window.scrollTo(0, 0);
  });
}
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------- metrics + costs ----------
function renderMetrics() {
  const m = metrics, a = m.appeal, s = m.slow_adoption;
  const fl = Object.entries(m.flags).map(([k, v]) => `${k} ${v.auc}`).join(" · ");
  $("metrics").innerHTML = `
    <p><b>Photo appeal</b> (${m.n_pawpularity.toLocaleString()} photos): RMSE ${a.rmse} vs ${a.rmse_mean_baseline} for always guessing the average; rank correlation ${a.spearman}. A modest signal, so we use it to coach, not to judge pets.</p>
    <p><b>Composition flags</b> (AUC): ${fl}</p>
    <p><b>Slow adoption</b> (${m.n_adoption_with_photo.toLocaleString()} pets, folds grouped by rescuer; base rate ${Math.round(m.slow_base_rate * 100)}%): AUC photo-only ${s.photo_only.auc}, profile-only ${s.profile_only.auc}, photo + profile ${s.photo_plus_profile.auc}. The top 10% flagged are ${s.photo_plus_profile.top10pct_lift}× more likely to wait 100+ days.</p>`;
}
function renderCosts() {
  $("costs").innerHTML = `
    <ul>
      <li><b>Hosting:</b> static site on GitHub Pages, $0.</li>
      <li><b>AI inference:</b> runs on the visitor's device, $0 per 1,000 users. The model file is served from the Hugging Face CDN at no cost to the shelter.</li>
      <li><b>Who pays:</b> (1) pet owners and rescuers pay what they want ($1–$5) for an HD card; (2) every card's QR code links to the shelter's own donation page; (3) optional local sponsor slot on cards (simulated in this demo).</li>
      <li><b>Payments:</b> simulated here. In production, a standard payment processor's fees apply to each payment.</li>
    </ul>
    <p class="small muted">Funds-raised estimates in the writeup are stated as assumptions, not measured results.</p>`;
}

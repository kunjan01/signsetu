import { features, MLP, LetterSmoother, translateText, suggest, applySuggestion, loadDict, toDevanagari } from "./core.js?v=6";

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const smoother = new LetterSmoother(9);
let text = "", vision, videoTracker, photoTracker, model, dict = { vocab: {}, names: {}, phrases: {}, skip: new Set() }, lastRun = 0;

function setStatus(msg) { $("status").textContent = msg; }

// MediaPipe draws frames with WebGL; turn its low-level errors into something a visitor can act on.
function explain(e) {
  const msg = (e && e.message) ? e.message : String(e);
  return /activeTexture|webgl|WebGL|getContext/.test(msg)
    ? "this browser can't run the hand tracker because WebGL is off or not supported. Try Chrome or Edge with hardware acceleration turned on."
    : msg;
}

function render() {
  const t = translateText(text, dict);
  $("english").textContent = text;
  $("hindi").textContent = t.hi;
  $("gujarati").textContent = t.gu;
  const box = $("suggestions");
  box.replaceChildren(...suggest(text, dict).map((w) => {
    const b = document.createElement("button");
    b.textContent = w;
    b.onclick = () => { text = applySuggestion(text, w); render(); };
    return b;
  }));
}

function describeSigns(labels) {
  const digits = labels.filter((l) => /^[0-9]$/.test(l)).sort();
  const letters = labels.filter((l) => /^[A-Z]$/.test(l));
  const num = digits.length ? ` and numbers (${digits[0]} to ${digits[digits.length - 1]})` : "";
  return `letters (${letters.length === 26 ? "A to Z" : letters.join(", ")})${num}`;
}

function draw(c, hands, w, h) {
  c.lineWidth = Math.max(2, w / 200);
  for (const pts of hands) {
    c.strokeStyle = "#ffffff";
    for (const [a, b] of CONNECTIONS) {
      c.beginPath(); c.moveTo(pts[a].x * w, pts[a].y * h); c.lineTo(pts[b].x * w, pts[b].y * h); c.stroke();
    }
    c.fillStyle = "#ff7a00";
    for (const p of pts) { c.beginPath(); c.arc(p.x * w, p.y * h, c.lineWidth * 1.6, 0, 2 * Math.PI); c.fill(); }
  }
}

async function makeTracker(mode, preferGPU = true) {
  const opts = (delegate) => ({ baseOptions: { modelAssetPath: HAND_MODEL, delegate }, runningMode: mode, numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  if (preferGPU) {
    try { return await vision.HandLandmarker.createFromOptions(vision.files, opts("GPU")); } catch { /* fall back */ }
  }
  return await vision.HandLandmarker.createFromOptions(vision.files, opts("CPU"));
}

async function init() {
  try {
    const get = (f) => fetch(`${f}?v=6`).then((r) => r.json()); // bump v=6 here and in index.html after an update
    const [mp, m, v, n, p] = await Promise.all([
      import(`${MP}/vision_bundle.mjs`), get("model.json"), get("vocab.json"), get("names.json"), get("phrases.json"),
    ]);
    model = new MLP(m);
    dict = loadDict(v, n, p);
    $("signs").textContent = describeSigns(model.labels);
    $("modelNote").textContent = m.note || "";
    vision = { HandLandmarker: mp.HandLandmarker, files: await mp.FilesetResolver.forVisionTasks(`${MP}/wasm`) };
    videoTracker = await makeTracker("VIDEO");
    setStatus("Ready. Press Start camera.");
  } catch (e) {
    setStatus("Could not load the hand tracker: " + explain(e));
  }
}

async function startCamera() {
  if (!videoTracker) { setStatus("Still loading, try again in a moment."); return; }
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    await video.play();
    $("start").hidden = true;
    setStatus("Show a sign to the camera.");
    requestAnimationFrame(loop);
  } catch (e) {
    setStatus("Camera not available: " + e.message);
  }
}

function loop(now) {
  requestAnimationFrame(loop);
  if (now - lastRun < 66 || video.readyState < 2) return; // about 15 checks a second
  lastRun = now;
  const w = video.videoWidth, h = video.videoHeight;
  if (overlay.width !== w) { overlay.width = w; overlay.height = h; }
  let hands = [];
  try { hands = videoTracker.detectForVideo(video, now).landmarks || []; }
  catch (e) { setStatus("Hand tracking stopped: " + explain(e)); return; }
  ctx.clearRect(0, 0, w, h);
  draw(ctx, hands, w, h);
  if (!hands.length) {
    smoother.update(null);
    $("sign").textContent = "–"; $("conf").textContent = ""; $("hold").style.width = "0%";
    return;
  }
  const [label, conf] = model.predict(features(hands, w / h), 1)[0];
  const accepted = smoother.update(label, conf);
  $("sign").textContent = label;
  $("conf").textContent = `${Math.round(conf * 100)}%`;
  $("hold").style.width = `${smoother.progress * 100}%`;
  if (accepted) { text += accepted; render(); }
}

// Chrome loads its voice list a moment after the page; wait for it (up to 1.5 s) the first time.
function loadVoices() {
  const v = speechSynthesis.getVoices();
  if (v.length) return Promise.resolve(v);
  return new Promise((resolve) => {
    const done = () => resolve(speechSynthesis.getVoices());
    speechSynthesis.addEventListener("voiceschanged", done, { once: true });
    setTimeout(done, 1500);
  });
}

async function speak(str, lang) {
  const note = $("speechNote");
  if (!str) { note.textContent = "Nothing to speak yet."; return; }
  if (!("speechSynthesis" in window)) { note.textContent = "This browser cannot speak text."; return; }
  const voices = await loadVoices();
  const find = (code) => voices.find((v) => v.lang.toLowerCase().startsWith(code));
  let voice = find(lang), text = str, tag = lang === "hi" ? "hi-IN" : "gu-IN";
  note.textContent = "";
  if (!voice && lang === "gu" && find("hi")) {
    // No Gujarati voice: let the Hindi voice read the same words written in Devanagari.
    voice = find("hi"); text = toDevanagari(str); tag = "hi-IN";
    note.textContent = "No Gujarati voice on this device, so the Hindi voice is reading the Gujarati words.";
  } else if (!voice) {
    note.textContent = `No ${lang === "hi" ? "Hindi" : "Gujarati"} voice found on this device, so it may sound wrong. Chrome on Android and Windows usually has one.`;
  }
  const u = new SpeechSynthesisUtterance(text);
  u.lang = tag;
  if (voice) u.voice = voice;
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

async function onPhoto(file, url = null) {
  const out = $("photoResult");
  if (!model) { out.textContent = "Still loading, try again in a moment."; return; }
  if (!file && !url) return;
  out.textContent = "Looking for hands…";
  const timeout = new Promise((_, reject) => setTimeout(() => reject(new Error("the hand tracker took too long")), 30000));
  try {
    await Promise.race([photoCheck(file, url, out), timeout]);
  } catch (e) {
    out.textContent = "Could not check this photo: " + explain(e);
  }
}

async function photoCheck(file, url, out) {
  const img = new Image();
  img.src = url || URL.createObjectURL(file);
  await img.decode();
  photoTracker = photoTracker || await makeTracker("IMAGE", false);
  const c = $("photoCanvas"), pc = c.getContext("2d");
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  pc.drawImage(img, 0, 0);
  const hands = photoTracker.detect(img).landmarks || [];
  draw(pc, hands, c.width, c.height);
  if (!hands.length) { out.textContent = "No hand found in this photo."; return; }
  const top = model.predict(features(hands, c.width / c.height), 3);
  out.textContent = top.map(([l, p]) => `${l}: ${Math.round(p * 100)}%`).join("\n");
}

$("start").onclick = startCamera;
$("space").onclick = () => { if (text && !text.endsWith(" ")) text += " "; render(); };
$("back").onclick = () => { text = text.slice(0, -1); render(); };
$("clear").onclick = () => { text = ""; smoother.reset(); render(); };
$("sayHi").onclick = () => speak($("hindi").textContent, "hi");
$("sayGu").onclick = () => speak($("gujarati").textContent, "gu");
$("holdSlider").oninput = (e) => {
  smoother.setNeed(Number(e.target.value));
  $("holdVal").textContent = `${smoother.need} of the last ${smoother.window}`;
};
$("photoInput").onchange = (e) => onPhoto(e.target.files[0]);
if ("speechSynthesis" in window) speechSynthesis.getVoices(); // start loading the voice list early
async function loadSamples() {
  try {
    const idx = await fetch("samples/index.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); });
    $("sampleGrid").replaceChildren(...idx.signs.map((sign) => {
      const b = document.createElement("button");
      b.className = "sample";
      b.innerHTML = `<img src="samples/${sign}.jpg" alt="ISL sign ${sign}" loading="lazy"><span>${sign}</span>`;
      b.onclick = () => onPhoto(null, `samples/${sign}.jpg`);
      return b;
    }));
    $("sampleCredit").textContent = "Sample photos: " + idx.credit;
    $("samples").hidden = false;
  } catch { /* no samples yet */ }
}

init().then(loadSamples);

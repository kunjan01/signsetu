// SignSetu core logic in the browser. Mirrors src/landmarks.py, src/smoother.py and
// src/translate.py so the browser gives the same answers as the Python app.

export const FEATURE_LEN = 132;
export const FEATURE_VERSION = 1;

// hands: array of up to 2 hands, each an array of 21 {x, y, z} (MediaPipe normalised coords)
export function features(hands, aspect = 1.0) {
  const hs = hands.slice(0, 2).map((pts) => pts.map((p) => [p.x * aspect, p.y, p.z * aspect]));
  hs.sort((a, b) => a[0][0] - b[0][0]);
  const feat = new Float32Array(FEATURE_LEN);
  const sizes = [], wrists = [];
  hs.forEach((p, i) => {
    const w = p[0];
    const rel = p.map((q) => [q[0] - w[0], q[1] - w[1], q[2] - w[2]]);
    let size = 0;
    for (const r of rel) size = Math.max(size, Math.hypot(r[0], r[1]));
    if (!size) size = 1e-6;
    rel.forEach((r, j) => {
      feat[i * 63 + j * 3] = r[0] / size;
      feat[i * 63 + j * 3 + 1] = r[1] / size;
      feat[i * 63 + j * 3 + 2] = r[2] / size;
    });
    feat[126 + i] = 1;
    sizes.push(size); wrists.push(w);
  });
  if (hs.length === 2) {
    for (let k = 0; k < 3; k++) feat[128 + k] = (wrists[1][k] - wrists[0][k]) / sizes[0];
    feat[131] = sizes[1] / sizes[0];
  }
  return feat;
}

export class MLP {
  constructor(m) {
    if (m.feature_version !== FEATURE_VERSION) throw new Error("Model feature version mismatch");
    Object.assign(this, m);
  }
  predict(feat, topK = 3) {
    let h = Array.from(feat, (v, i) => (v - this.mean[i]) / this.scale[i]);
    this.weights.forEach((W, layer) => {
      const b = this.biases[layer], out = b.slice();
      for (let i = 0; i < h.length; i++) {
        const hi = h[i];
        if (hi === 0) continue;
        const row = W[i];
        for (let j = 0; j < out.length; j++) out[j] += hi * row[j];
      }
      h = layer < this.weights.length - 1 ? out.map((v) => Math.max(v, 0)) : out;
    });
    const mx = Math.max(...h), e = h.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v, i) => [this.labels[i], v / s]).sort((a, b) => b[1] - a[1]).slice(0, topK);
  }
}

// Accept a letter when `need` of the last `window` frames agree (default 9 of 12).
export class LetterSmoother {
  constructor(need = 9, window = null, minConf = 0.6, releaseFrames = 3) {
    Object.assign(this, { minConf, releaseFrames });
    this.setNeed(need, window);
    this.reset();
  }
  setNeed(need, window = null) {
    this.need = Math.max(1, need | 0);
    this.window = Math.max(this.need, window || Math.round(this.need * 4 / 3));
  }
  reset() { this.recent = []; this.lastAccepted = null; this.noHand = 0; }
  top() {
    const counts = {};
    for (const l of this.recent) if (l !== null) counts[l] = (counts[l] || 0) + 1;
    let best = null, n = 0;
    for (const [l, c] of Object.entries(counts)) if (c > n) { best = l; n = c; }
    return [best, n];
  }
  get progress() {
    const [l, n] = this.top();
    return l === null || l === this.lastAccepted ? 0 : Math.min(n / this.need, 1);
  }
  update(label, conf = 1) {
    if (label === null) {
      this.noHand++;
      if (this.noHand >= this.releaseFrames) { this.lastAccepted = null; this.recent = []; }
      return null;
    }
    this.noHand = 0;
    this.recent.push(conf >= this.minConf ? label : null);
    if (this.recent.length > this.window) this.recent.splice(0, this.recent.length - this.window);
    const [l, n] = this.top();
    if (l !== null && n >= this.need && l !== this.lastAccepted) {
      this.lastAccepted = l; this.recent = []; return l;
    }
    return null;
  }
}

// --- Hindi and Gujarati -----------------------------------------------------
const CONS = [["ksh","क्ष"],["chh","छ"],["shr","श्र"],["gy","ज्ञ"],["kh","ख"],["gh","घ"],["ch","च"],["jh","झ"],
  ["th","थ"],["dh","ध"],["ph","फ"],["bh","भ"],["sh","श"],["k","क"],["g","ग"],["c","क"],["j","ज"],["t","त"],
  ["d","द"],["n","न"],["p","प"],["f","फ"],["b","ब"],["m","म"],["y","य"],["r","र"],["l","ल"],["v","व"],["w","व"],
  ["s","स"],["h","ह"],["z","ज"],["q","क"],["x","क्स"]];
const VOWELS = [["aa","आ","ा"],["ai","ऐ","ै"],["au","औ","ौ"],["ee","ई","ी"],["ii","ई","ी"],["oo","ऊ","ू"],
  ["uu","ऊ","ू"],["a","अ",""],["i","इ","ि"],["u","उ","ु"],["e","ए","े"],["o","ओ","ो"]];
const match = (w, i, table) => table.find((t) => w.startsWith(t[0], i)) || null;
const LABIALS = ["p", "b", "m", "f"];

export function transliterate(word) {
  const w = word.toLowerCase().replace(/[^a-z]/g, "");
  const out = []; let i = 0, prevC = false;
  while (i < w.length) {
    const v = match(w, i, VOWELS);
    if (v) {
      let sign = v[2];
      if (v[0] === "a" && i === w.length - 1 && i > 0) sign = "ा";
      out.push(prevC ? sign : v[1]); prevC = false; i += v[0].length; continue;
    }
    const c = match(w, i, CONS), nxt = i + c[0].length;
    const beforeCons = nxt < w.length && match(w, nxt, CONS) && !match(w, nxt, VOWELS);
    if ((c[0] === "n" || c[0] === "m") && out.length && !prevC && beforeCons) {
      // n before a consonant, or m before p/b/m/f, becomes a nasal dot; other m keeps its letter
      out.push(c[0] === "n" || LABIALS.some((l) => w.startsWith(l, nxt)) ? "ं" : c[1]);
      i = nxt; continue;
    }
    if (prevC) out.push("्");
    out.push(c[1]); prevC = true; i = nxt;
  }
  return out.join("");
}

export const toGujarati = (s) => Array.from(s, (ch) => {
  const cp = ch.codePointAt(0);
  return cp >= 0x0901 && cp <= 0x096f ? String.fromCodePoint(cp + 0x180) : ch;
}).join("");

// Gujarati script back to Devanagari (the reverse of toGujarati), so a Hindi voice can read Gujarati text.
export const toDevanagari = (s) => Array.from(s, (ch) => {
  const cp = ch.codePointAt(0);
  return cp >= 0x0a81 && cp <= 0x0aef ? String.fromCodePoint(cp - 0x180) : ch;
}).join("");

const digits = (s, zero) => s.replace(/[0-9]/g, (d) => String.fromCodePoint(zero + Number(d)));

// dict = { vocab, names, phrases }, each {word: {hi, gu}} with lower-case keys
export function translateWord(word, dict) {
  const w = word.trim().toLowerCase();
  if (!w) return { hi: "", gu: "", how: "" };
  if (/^[0-9]+$/.test(w)) return { hi: digits(w, 0x0966), gu: digits(w, 0x0ae6), how: "number" };
  if (dict.vocab[w]) return { ...dict.vocab[w], how: "word list" };
  if (dict.names[w]) return { ...dict.names[w], how: "name list" };
  const hi = transliterate(w);
  return { hi, gu: toGujarati(hi), how: "transliterated" };
}

function token(tok, dict) {
  const pieces = (tok.match(/[A-Za-z]+|[0-9]+/g) || [tok]).map((p) => translateWord(p, dict));
  return pieces.length === 1 ? pieces[0]
    : { hi: pieces.map((p) => p.hi).join(""), gu: pieces.map((p) => p.gu).join(""), how: "mixed" };
}

const MAX_PHRASE = 6;
const SLOTS = ["{}", "{name}"];

// Longest phrase at low[i]: [kind, key, n] where kind is "exact" or a slot, or null.
function matchPhrase(low, i, dict) {
  for (let n = Math.min(MAX_PHRASE, low.length - i); n > 0; n--) {
    const key = low.slice(i, i + n).join(" ");
    if (n > 1 && dict.phrases[key]) return ["exact", key, n];
    if (i + n < low.length) {
      for (const slot of SLOTS) if (dict.phrases[`${key} ${slot}`]) return [slot, `${key} ${slot}`, n];
    }
  }
  return null;
}

// How many tokens from j fill a slot: up to the next phrase (and, for {name}, the next known word).
function fill(low, j, slot, dict) {
  let k = j;
  while (k < low.length) {
    if (k > j && matchPhrase(low, k, dict)) break;
    if (slot === "{name}" && k > j && (dict.vocab[low[k]] || dict.skip.has(low[k]))) break;
    k++;
  }
  return k - j;
}

const joinParts = (parts, lang) => parts.map((p) => p[lang]).filter(Boolean).join(" ");

export function translateText(text, dict) {
  const tokens = text.split(/\s+/).filter(Boolean), low = tokens.map((t) => t.toLowerCase()), parts = [];
  for (let i = 0; i < tokens.length;) {
    const hit = matchPhrase(low, i, dict);
    if (hit && hit[0] === "exact") {
      parts.push({ ...dict.phrases[hit[1]], how: "phrase" }); i += hit[2]; continue;
    }
    if (hit) {
      const [slot, key, n] = hit, m = fill(low, i + n, slot, dict);
      const filler = translateText(tokens.slice(i + n, i + n + m).filter((t) => !dict.skip.has(t.toLowerCase())).join(" "), dict);
      if (filler.hi) { // an empty slot ("MY NAME IS THE") falls back to word by word
        const p = dict.phrases[key];
        parts.push({ hi: p.hi.replace(slot, filler.hi), gu: p.gu.replace(slot, filler.gu), how: "phrase" });
        i += n + m; continue;
      }
    }
    if (dict.skip.has(low[i]) && tokens.length > 1) i++; // a lone "A" is kept: it is probably the letter
    else { parts.push(token(tokens[i], dict)); i++; }
  }
  return { hi: joinParts(parts, "hi"), gu: joinParts(parts, "gu"), parts };
}

export function suggest(text, dict, k = 5) {
  if (!text || text.endsWith(" ")) return [];
  const prefix = text.split(/\s+/).filter(Boolean).pop().toLowerCase();
  if (!/^[a-z]+$/.test(prefix)) return [];
  const out = [];
  for (const source of [dict.vocab, dict.names]) {
    for (const w of Object.keys(source)) {
      if (w.startsWith(prefix) && w !== prefix && /^[a-z]+$/.test(w) && !out.includes(w.toUpperCase())) {
        out.push(w.toUpperCase());
        if (out.length === k) return out;
      }
    }
  }
  return out;
}

export function applySuggestion(text, word) {
  const parts = text.split(/\s+/).filter(Boolean);
  const head = parts.length && !text.endsWith(" ") ? text.slice(0, text.length - parts[parts.length - 1].length) : text;
  return head + word.toUpperCase() + " ";
}

export function loadDict(vocab, names, phrases) {
  const clean = (d) => Object.fromEntries(Object.entries(d).filter(([k]) => !k.startsWith("_"))
    .map(([k, v]) => [k.toLowerCase(), v]));
  return { vocab: clean(vocab), names: clean(names), phrases: clean(phrases),
           skip: new Set((phrases._skip || []).map((w) => w.toLowerCase())) };
}

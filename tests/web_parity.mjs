// Usage: node tests/web_parity.mjs cases.json  -> prints JSON results from docs/core.js
import { readFileSync } from "node:fs";
import { features, MLP, LetterSmoother, translateText, suggest, applySuggestion, loadDict, toDevanagari } from "../docs/core.js";
const read = (f) => JSON.parse(readFileSync(new URL(`../docs/${f}`, import.meta.url), "utf8"));
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const model = new MLP(read("model.json"));
const dict = loadDict(read("vocab.json"), read("names.json"), read("phrases.json"));
const smooth = (frames) => {
  const s = new LetterSmoother(9, 12);
  return frames.map(([l, c]) => s.update(l, c));
};
console.log(JSON.stringify({
  features: cases.hands.map((c) => Array.from(features(c.hands, c.aspect))),
  preds: cases.hands.map((c) => model.predict(features(c.hands, c.aspect), 1)[0]),
  text: cases.texts.map((t) => translateText(t, dict)),
  suggest: cases.texts.map((t) => suggest(t, dict)),
  apply: cases.texts.map((t) => applySuggestion(t, "WORD")),
  smooth: cases.frames.map(smooth),
  back: cases.texts.map((t) => { const r = translateText(t, dict); return toDevanagari(r.gu); }),
}));

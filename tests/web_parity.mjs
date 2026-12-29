// Usage: node tests/web_parity.mjs cases.json  -> prints JSON results from docs/core.js
import { readFileSync } from "node:fs";
import { features, MLP, translateText } from "../docs/core.js";
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const model = new MLP(JSON.parse(readFileSync(new URL("../docs/model.json", import.meta.url), "utf8")));
const vocab = JSON.parse(readFileSync(new URL("../docs/vocab.json", import.meta.url), "utf8"));
const out = {
  features: cases.hands.map((c) => Array.from(features(c.hands, c.aspect))),
  preds: cases.hands.map((c) => model.predict(features(c.hands, c.aspect), 1)[0]),
  text: cases.texts.map((t) => translateText(t, vocab)),
};
console.log(JSON.stringify(out));

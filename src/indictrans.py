"""Optional IndicTrans2 wrapper (English -> Hindi, Gujarati).

Off by default. To use it: accept the model's terms at
https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M, log in with
`huggingface-cli login` (or set HF_TOKEN on the Space), install
requirements-indictrans.txt and set SIGNSETU_INDICTRANS=1.
"""
from __future__ import annotations

from functools import lru_cache

MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"


class IndicTranslator:
    def __init__(self):
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, trust_remote_code=True).eval()
        self.ip = IndicProcessor(inference=True)

    def _one(self, text: str, tgt: str) -> str:
        batch = self.ip.preprocess_batch([text], src_lang="eng_Latn", tgt_lang=tgt)
        enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_length=64, num_beams=4)
        dec = self.tok.batch_decode(out, skip_special_tokens=True)
        return self.ip.postprocess_batch(dec, lang=tgt)[0]

    @lru_cache(maxsize=512)
    def translate(self, text: str) -> tuple[str, str]:
        return self._one(text, "hin_Deva"), self._one(text, "guj_Gujr")

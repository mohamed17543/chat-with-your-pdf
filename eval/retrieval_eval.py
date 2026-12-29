"""Compare embedding models on a small Arabic/English retrieval set.

Usage: python eval/retrieval_eval.py MODEL_NAME [MODEL_NAME ...]
"""
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

DATA = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
SETUPS = [("Arabic question, Arabic text", "q_ar", "ar"),
          ("Arabic question, English text", "q_ar", "en"),
          ("English question, English text", "q_en", "en")]


def evaluate(name):
    model = SentenceTransformer(name, device="cpu")
    # E5 models are trained with these prefixes
    q_prefix, p_prefix = ("query: ", "passage: ") if "e5" in name.lower() else ("", "")
    for label, q_key, t_key in SETUPS:
        q = model.encode([q_prefix + d[q_key] for d in DATA], normalize_embeddings=True)
        p = model.encode([p_prefix + d[t_key] for d in DATA], normalize_embeddings=True)
        scores = q @ p.T
        ranks = [int((row > row[i]).sum()) for i, row in enumerate(scores)]
        hit1, hit4 = (sum(r < k for r in ranks) for k in (1, 4))
        print(f"{name} | {label} | hit@1 {hit1}/{len(DATA)} | hit@4 {hit4}/{len(DATA)}", flush=True)


for model_name in sys.argv[1:]:
    evaluate(model_name)

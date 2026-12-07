"""Observed floor of every token on a text dataset.

The model is run over the texts. At every position we record the token with the
largest probability and the entropy of the next-token distribution. Tokens
predicted at least --min-count times are kept. For each kept token we draw the
same number (--min-count) of its predictions at random and take a low quantile
(--quantile) of their entropies. Drawing the same number for every token removes
the bias that frequent tokens reach lower minima by chance.

Usage:
    python observed_floor.py --model gpt2 --dataset wikitext --config wikitext-103-raw-v1 \
        --split validation --out observed.csv
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def collect(model, tok, texts, seq_len: int, device: str) -> dict[int, list[float]]:
    per_token: dict[int, list[float]] = defaultdict(list)
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        logits = model(ids).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)
        top = logits.argmax(-1)
        for t, h in zip(top.tolist(), ent.tolist()):
            per_token[t].append(h)
    return per_token


def observed_floor(per_token, min_count: int, quantile: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t, ents in per_token.items():
        if len(ents) < min_count:
            continue
        sample = rng.choice(np.asarray(ents), size=min_count, replace=False)
        rows.append({"token_id": t, "count": len(ents), "observed_floor": float(np.quantile(sample, quantile))})
    return pd.DataFrame(rows).sort_values("token_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--max-texts", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--quantile", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(device).eval()
    ds = load_dataset(a.dataset, a.config, split=a.split)
    texts = [x for x in ds[a.text_field] if x and x.strip()]
    if a.max_texts:
        texts = texts[:a.max_texts]
    df = observed_floor(collect(model, tok, texts, a.seq_len, device), a.min_count, a.quantile, a.seed)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} tokens predicted at least {a.min_count} times")


if __name__ == "__main__":
    main()

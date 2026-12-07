"""Margin floor of every token, computed from the unembedding matrix alone.

For token t with readout row w_t, the largest margin its logit can open over all
other logits at hidden-state norm r is

    g*_t = max_{||h|| <= r} min_{j != t} (w_t - w_j) . h = r * d_t,
    d_t  = distance from the origin to conv{w_t - w_j : j != t}.

The margin floor is H_2(sigma(g*_t)). Because g*_t is proportional to r, the
order of tokens by the margin floor is the same for every r. d_t is solved over
the full vocabulary with pairwise Frank-Wolfe and a primal-dual certificate.

Usage:
    python margin_floor.py --model gpt2 --tokens tokens.txt --out margin.csv
    python margin_floor.py --model gpt2 --all --out margin.csv
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import torch

READOUT_KEYS = [
    "lm_head.weight", "model.lm_head.weight", "embed_out.weight",
    "language_model.lm_head.weight", "model.language_model.lm_head.weight",
    "model.language_model.embed_tokens.weight", "model.embed_tokens.weight",
    "embed_tokens.weight", "wte.weight", "transformer.wte.weight",
]


def load_readout(model_name: str) -> torch.Tensor:
    """Return the unembedding matrix W (V x d) that the softmax is applied to."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from pathlib import Path

    snap = Path(snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json"]))
    found = {}
    for path in sorted(snap.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in READOUT_KEYS:
                    found[k] = f.get_tensor(k)
    for k in READOUT_KEYS:  # untied output layer first, tied input embedding otherwise
        if k in found:
            return found[k].double()
    raise KeyError(f"no readout matrix found in {model_name}")


@torch.no_grad()
def certified_margin(W: torch.Tensor, tokens: list[int], tol: float = 1e-4, max_iter: int = 3000) -> pd.DataFrame:
    """Solve d_t = min ||w_t - sum_j lam_j w_j|| over the simplex of j != t.

    Each iterate x gives an upper bound ||x|| and, with h = x/||x||, a lower
    bound min_j (w_t - w_j) . h. We stop when they agree to a relative gap tol.
    A positive lower bound also shows that the argmax cone of t is nonempty.
    """
    sq = (W * W).sum(1)
    B = len(tokens)
    t_idx = torch.tensor(tokens)
    wt = W[t_idx]
    d2 = sq[t_idx].unsqueeze(1) + sq.unsqueeze(0) - 2 * (wt @ W.T)
    d2[torch.arange(B), t_idx] = float("inf")
    j0 = d2.argmin(dim=1)                       # start at the nearest row
    nearest = torch.sqrt(d2[torch.arange(B), j0].clamp_min(0))
    lam = [{int(j0[b]): 1.0} for b in range(B)]
    x = wt - W[j0]
    done = torch.zeros(B, dtype=torch.bool)
    ub = torch.full((B,), float("nan"), dtype=W.dtype)
    lb = torch.full((B,), float("nan"), dtype=W.dtype)
    for _ in range(max_iter):
        act = (~done).nonzero().flatten()
        if len(act) == 0:
            break
        xa = x[act]
        lg = xa @ W.T
        lg[torch.arange(len(act)), t_idx[act]] = -float("inf")
        s = lg.argmax(dim=1)
        nrm = xa.norm(dim=1)
        ub[act] = nrm
        lb[act] = ((wt[act] * xa).sum(1) - lg[torch.arange(len(act)), s]) / nrm.clamp_min(1e-30)
        conv = (ub[act] - lb[act]) <= tol * ub[act]
        for k, b in enumerate(act.tolist()):
            if conv[k]:
                done[b] = True
                continue
            sb = int(s[k])
            keys = list(lam[b].keys())
            v = keys[int(lg[k, keys].argmin())]  # away vertex
            if v == sb:
                done[b] = True
                continue
            dvec = W[v] - W[sb]
            gamma = -(float(lg[k, v]) - float(lg[k, sb])) / max(float((dvec * dvec).sum()), 1e-30)
            gamma = min(max(gamma, 0.0), lam[b][v])
            if gamma <= 0:
                done[b] = True
                continue
            x[b] += gamma * dvec
            lam[b][v] -= gamma
            if lam[b][v] <= 1e-12:
                del lam[b][v]
            lam[b][sb] = lam[b].get(sb, 0.0) + gamma
    rel = ((ub - lb) / ub).tolist()
    return pd.DataFrame({
        "token_id": tokens,
        "d": [max(float(v), 0.0) for v in lb],
        "d_upper": ub.tolist(),
        "rel_gap": rel,
        "certified": [bool(done[b]) and float(lb[b]) > 0 for b in range(B)],
        "nearest_row_distance": nearest.tolist(),
    })


def binary_entropy_of_margin(g: np.ndarray) -> np.ndarray:
    """H_2(sigma(g)) in nats, computed stably for large g."""
    from scipy.special import expit
    g = np.asarray(g, dtype=float)
    return np.logaddexp(0.0, -g) + g * expit(-g)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--tokens", help="file with one token id per line")
    ap.add_argument("--all", action="store_true", help="solve every token in the vocabulary")
    ap.add_argument("--radius", type=float, default=1.0,
                    help="hidden-state norm r; it changes the nats value but not the order of tokens")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W = load_readout(a.model)
    if a.all:
        tokens = list(range(W.shape[0]))
    elif a.tokens:
        tokens = [int(l) for l in open(a.tokens) if l.strip()]
    else:
        ap.error("give --tokens or --all")
    parts = [certified_margin(W, tokens[i:i + a.batch], a.tol, a.max_iter) for i in range(0, len(tokens), a.batch)]
    df = pd.concat(parts, ignore_index=True)
    df["margin"] = a.radius * df["d"]
    df["margin_floor"] = binary_entropy_of_margin(df["margin"].values)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} tokens, certified {int(df.certified.sum())}, max rel gap {np.nanmax(df.rel_gap):.1e}")


if __name__ == "__main__":
    main()

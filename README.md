# Argmax Cone Geometry Predicts the Entropy Floor of Language Model Tokens

Code for the AAAI-27 paper by Zihao Fu (The Chinese University of Hong Kong).
The full paper, including the appendix, is in [`paper/argmax_cone_entropy_floor_aaai27.pdf`](paper/argmax_cone_entropy_floor_aaai27.pdf).

## Interactive 3D view

[![Rotating 3D view of Figure 1](docs/rotate.gif)](https://fuzihaofzh.github.io/argmax-cone-entropy-floor/)

**[Open the interactive view](https://fuzihaofzh.github.io/argmax-cone-entropy-floor/)** to rotate and zoom
the argmax cones of Figure 1 in your browser (drag to rotate, scroll to zoom, double-click to reset).

## Motivation

A language model predicts each token from a softmax distribution, and the entropy
of this distribution measures how confident the prediction is. The same token can
be predicted with very different entropies in different contexts. What determines
this entropy? The context only chooses where the final hidden state lies, while
the unembedding matrix fixes the entropy at every final hidden state. The question
is therefore how the unembedding matrix lays out the entropy over the space of
final hidden states, and how low it lets the entropy of each token go.

## Idea

A language model predicts token `t` exactly when its final hidden state falls in the
argmax cone of `t`, the set of hidden states at which `t` has the largest logit.
The lowest entropy the model can reach while predicting `t` (the entropy floor)
(at a fixed hidden-state norm `r`)
is set by the largest margin `g*_t` by which the logit of `t` can exceed all other
logits inside the cone. This margin is reached at the point of the cone farthest
from the neighboring cones. This margin depends only on the unembedding matrix:

    g*_t = r * d_t,   d_t = distance from the origin to conv{w_t - w_j : j != t}

and the margin floor is `H_2(sigma(g*_t))`. Because `g*_t` is proportional to the
hidden-state norm `r`, the order of tokens by the margin floor does not depend on
`r` or on the softmax temperature.

## Usage

```bash
pip install -r requirements.txt

# 1. observed floor: low entropy quantile over the same number of predictions per token
python observed_floor.py --model gpt2-large --dataset wikitext --config wikitext-103-raw-v1 \
    --split validation --out observed.csv
cut -d, -f1 observed.csv | tail -n +2 > tokens.txt

# 2. margin floor from the weights (exact over the full vocabulary, certified)
python margin_floor.py --model gpt2-large --tokens tokens.txt --out margin.csv

# 3. agreement
python evaluate.py --margin margin.csv --observed observed.csv
```

`margin_floor.py` solves `d_t` with pairwise Frank-Wolfe over all competitors and
stops when the primal and dual bounds agree to a relative gap of `1e-4`. A positive
certified `d_t` also shows that the argmax cone of `t` is nonempty. Use `--all` to
solve the whole vocabulary.

## Citation

```bibtex
@inproceedings{fu2027argmax,
  title     = {Argmax Cone Geometry Predicts the Entropy Floor of Language Model Tokens},
  author    = {Fu, Zihao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

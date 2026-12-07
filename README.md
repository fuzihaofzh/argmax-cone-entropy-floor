# Argmax Cone Geometry Predicts the Entropy Floor of Language Model Tokens

Code for the AAAI-27 paper by Zihao Fu (The Chinese University of Hong Kong).
The full paper, including the appendix, is in [`paper/argmax_cone_entropy_floor_aaai27.pdf`](paper/argmax_cone_entropy_floor_aaai27.pdf).

## Interactive 3D view

[![Interactive 3D view of Figure 1](docs/preview.png)](https://fuzihaofzh.github.io/argmax-cone-entropy-floor/)

**[Open the interactive view](https://fuzihaofzh.github.io/argmax-cone-entropy-floor/)** to rotate and zoom
the two cells of Figure 1 in your browser (drag to rotate, scroll to zoom, double-click to reset).

## Idea

A language model predicts token `t` exactly when its hidden state falls in the
argmax cone of `t`, the set of hidden states at which `t` has the largest logit.
The lowest entropy the model can reach while predicting `t` (the entropy floor)
is set by the largest margin `g*_t` by which the logit of `t` can exceed all other
logits inside the cone. This margin depends only on the unembedding matrix:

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

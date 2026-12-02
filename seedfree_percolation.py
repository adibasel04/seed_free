#!/usr/bin/env python3
"""Project 2 - seed-free matching with bootstrap percolation.

1. Structural similarity (same features as Project 1).
2. Pseudo-seeds: the most confident mutual-best structural matches.
3. Percolation from the pseudo-seeds (Project 1's propagate step).
4. Hungarian on whatever percolation does not reach.
Hyperparameters (pseudo-seed fraction, r, weights) are chosen on Train only.
Provided seeds_*.csv files are ignored.
"""
import argparse, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import deanonymization as D

FRACS = [0.02, 0.05, 0.10]
R_VALUES = [2, 3]
W_INDEX = [1, 2, 3, 4, 5]


def pseudo_seeds(S, frac):
    """Top `frac` of mutual-best structural pairs, by similarity."""
    rb, cb = S.argmax(1), S.argmax(0)
    a = np.arange(len(S))
    cand = a[cb[rb] == a]
    if len(cand) == 0:
        return np.zeros((0, 2), int)
    score = S[cand, rb[cand]]
    k = max(1, int(frac * len(S)))
    top = np.argsort(-score)[:k]
    return np.column_stack([cand[top], rb[cand][top]])


def match(inst, S, G, frac, r, wi):
    seeds = pseudo_seeds(S, frac)
    prep = D.prepare_finish(inst, seeds, r, S, G)
    pairs, _ = D.assign(prep, D.WEIGHTS[wi])
    parts = [p for p in (seeds, prep["new"], pairs) if len(p)]
    out = np.vstack(parts) if parts else np.zeros((0, 2), int)
    assert len(set(out[:, 0])) == len(out) and len(set(out[:, 1])) == len(out)
    return out


def score(pairs, gt, n):
    correct = int((gt[pairs[:, 0]] == pairs[:, 1]).sum()) if len(pairs) else 0
    p = correct / len(pairs) if len(pairs) else 0.0
    r = correct / n if n else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, len(pairs) / n if n else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results_p2_percolation")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded = {}
    for split, d in D.find_instances(args.data):
        inst = D.load_instance(d)
        loaded.setdefault(split, []).append((d, inst, *D.precompute(inst)))
    print({k: len(v) for k, v in loaded.items()})

    grid = list(itertools.product(FRACS, R_VALUES, W_INDEX))

    def evaluate(split, cfg):
        rows = []
        for d, inst, S, G in loaded.get(split, []):
            pairs = match(inst, S, G, *cfg)
            rows.append(score(pairs, inst["gt"], len(inst["A"])))
        return np.array(rows)

    print("Selecting hyperparameters on train ...")
    best = max(grid, key=lambda cfg: evaluate("train", cfg)[:, 2].mean())
    print(f"Selected: pseudo-seed fraction={best[0]}, r={best[1]}, "
          f"weights={D.WEIGHTS[best[2]]}")

    for split in ("train", "val"):
        m = evaluate(split, best).mean(0)
        print(f"{split}: precision={m[0]:.4f} recall={m[1]:.4f} "
              f"f1={m[2]:.4f} coverage={m[3]:.4f}")

    for d, inst, S, G in loaded.get("test", []):
        pairs = match(inst, S, G, *best)
        folder = out / "predictions" / d.name
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "node_a": [inst["ids_a"][i] for i in pairs[:, 0]],
            "node_b": [inst["ids_b"][j] for j in pairs[:, 1]],
        }).to_csv(folder / "predictions.csv", index=False)
    print(f"Wrote {len(loaded.get('test', []))} test prediction files to {out}")


if __name__ == "__main__":
    main()

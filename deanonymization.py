#!/usr/bin/env python3
"""
Project 1 - Seed-based Graph De-anonymization

Methods:
  structural  : Hungarian assignment using structural similarity.
  seed_anchor : Hungarian assignment using structural, seed-neighbour,
                and hop-distance-to-seed similarity.
  full        : Seed propagation followed by Hungarian assignment.

Hyperparameters are selected on TRAIN and evaluated on VALIDATION.
"""

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist


SEED_CONFIGS = [
    f"{s}_{p}"
    for s in ("random", "degree")
    for p in ("01", "05", "10")
]

KNOWN_FILES = {
    "nodes_a.csv", "nodes_b.csv", "edges_a.csv", "edges_b.csv"
} | {f"seeds_{c}.csv" for c in SEED_CONFIGS}

R_GRID = [2, 3, 4, None]

WEIGHTS = [
    (0.0, 0.0, 1.0),
    (0.5, 0.3, 0.2),
    (0.4, 0.4, 0.2),
    (0.6, 0.2, 0.2),
    (0.3, 0.5, 0.2),
    (0.45, 0.45, 0.1),
]

TAU_GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)

PRIMARY_CONFIG = "random_05"
STRUCT_W = 0
MAX_ANCHORS = 256
DIST_CAP = 6

# Fixed schema prevents an empty DataFrame from causing KeyError: 'split'.
RESULT_COLUMNS = [
    "split", "instance", "family", "difficulty", "n",
    "config", "strategy", "seed_pct", "method",
    "precision", "unseeded_recall", "f1", "coverage",
    "precision_all", "recall_all", "f1_all", "coverage_all",
    "propagated", "runtime_sec",
]

SUMMARY_COLUMNS = [
    "precision", "unseeded_recall", "f1", "coverage",
    "precision_all", "recall_all", "f1_all",
    "coverage_all", "runtime_sec",
]

_HEADER_RE = re.compile(
    r"(node.*|.*_id|id|source|target|src|dst|from|to|u|v|a|b)"
)


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def read_table(path):
    """Read a CSV with or without a header row."""
    df = pd.read_csv(
        path,
        header=None,
        dtype=str,
        skipinitialspace=True
    )

    if len(df) and all(
        _HEADER_RE.fullmatch(str(x).strip().lower())
        for x in df.iloc[0]
    ):
        df.columns = [
            str(x).strip().lower()
            for x in df.iloc[0]
        ]
        df = df.iloc[1:].reset_index(drop=True)

    return df.apply(lambda c: c.astype(str).str.strip())


def read_pairs(path):
    df = read_table(path)

    if "node_a" in df.columns and "node_b" in df.columns:
        return list(zip(df["node_a"], df["node_b"]))

    if df.shape[1] < 2:
        raise ValueError(f"Expected at least two columns in {path}")

    return list(zip(df.iloc[:, 0], df.iloc[:, 1]))


def adjacency(ids, edge_path):
    idx = {v: i for i, v in enumerate(ids)}
    n = len(ids)

    A = np.zeros((n, n), dtype=np.float32)
    df = read_table(edge_path)

    if len(df):
        u = df.iloc[:, 0].map(idx)
        v = df.iloc[:, 1].map(idx)

        ok = u.notna() & v.notna()
        u = u[ok].astype(int).to_numpy()
        v = v[ok].astype(int).to_numpy()

        keep = u != v

        A[u[keep], v[keep]] = 1
        A[v[keep], u[keep]] = 1

    return A, idx


def find_instances(root):
    root = Path(root)
    out = []

    for p in sorted(root.rglob("nodes_a.csv")):
        d = p.parent
        parts = [x.lower() for x in d.relative_to(root).parts]

        split = None

        for x in parts:
            if "train" in x:
                split = "train"
            elif "val" in x:
                split = "val"
            elif "test" in x:
                split = "test"

        if split is None:
            print(
                f"[warn] Cannot identify split for {d}; skipping",
                file=sys.stderr
            )
            continue

        out.append((split, d))

    return out


def find_gt(d, gt_name=None):
    if gt_name:
        p = d / gt_name
        return p if p.exists() else None

    candidates = [
        p for p in d.glob("*.csv")
        if p.name not in KNOWN_FILES
        and not p.name.lower().startswith("seeds")
    ]

    preferred = [
        p for p in candidates
        if re.search(
            r"truth|gt|map|corr|label|answer",
            p.name.lower()
        )
    ]

    candidates = preferred or candidates

    return candidates[0] if candidates else None


def instance_name(split, d):
    return (
        f"{split}_{d.name}"
        if not d.name.lower().startswith(split)
        else d.name
    )


def read_family(d):
    metadata = d / "metadata.json"

    if not metadata.exists():
        return "unknown", "unknown"

    try:
        meta = json.loads(metadata.read_text())
    except Exception:
        return "unknown", "unknown"

    family = "unknown"

    for key in (
        "family", "graph_family", "graph_type",
        "model", "generator", "type"
    ):
        if key in meta:
            family = str(meta[key])
            break

    return family, str(meta.get("difficulty", "unknown"))


def load_instance(d, gt_name=None):
    ids_a = read_table(d / "nodes_a.csv").iloc[:, 0].tolist()
    ids_b = read_table(d / "nodes_b.csv").iloc[:, 0].tolist()

    A, ia = adjacency(ids_a, d / "edges_a.csv")
    B, ib = adjacency(ids_b, d / "edges_b.csv")

    def to_idx(pairs):
        return np.array(
            [
                (ia[a], ib[b])
                for a, b in pairs
                if a in ia and b in ib
            ],
            dtype=int
        ).reshape(-1, 2)

    seeds = {}

    for config in SEED_CONFIGS:
        seed_path = d / f"seeds_{config}.csv"

        if seed_path.exists():
            seeds[config] = to_idx(read_pairs(seed_path))

    # Fallback: test folders may use a differently named seed file
    # (e.g. seeds.csv). Use it with the primary configuration's parameters.
    if not seeds:
        extra = sorted(d.glob("seeds*.csv"))
        if extra:
            seeds[PRIMARY_CONFIG] = to_idx(read_pairs(extra[0]))

    gt = None
    gt_path = find_gt(d, gt_name)

    if gt_path is not None:
        gp = to_idx(read_pairs(gt_path))
        gt = np.full(len(ids_a), -1, dtype=int)
        gt[gp[:, 0]] = gp[:, 1]

    family, difficulty = read_family(d)

    return {
        "ids_a": ids_a,
        "ids_b": ids_b,
        "A": A,
        "B": B,
        "seeds": seeds,
        "gt": gt,
        "family": family,
        "difficulty": difficulty,
    }


# --------------------------------------------------------------------------
# Similarities
# --------------------------------------------------------------------------

def structural_features(A):
    n = len(A)

    deg = A.sum(1)
    A2 = A @ A

    tri = (A2 * A).sum(1) / 2.0

    with np.errstate(divide="ignore", invalid="ignore"):
        clus = np.where(
            deg > 1,
            2 * tri / (deg * (deg - 1)),
            0.0
        )

        mnd = np.where(
            deg > 0,
            (A @ deg) / deg,
            0.0
        )

    reach2 = A2 > 0
    np.fill_diagonal(reach2, False)

    two_hop = (reach2 & (A == 0)).sum(1)

    nmax = np.zeros(n)
    nmin = np.zeros(n)
    nmed = np.zeros(n)
    nstd = np.zeros(n)

    for i in range(n):
        nb = deg[A[i] > 0]

        if len(nb):
            nmax[i] = nb.max()
            nmin[i] = nb.min()
            nmed[i] = np.median(nb)
            nstd[i] = nb.std()

    F = np.column_stack([
        np.log1p(deg),
        np.log1p(mnd),
        clus,
        np.log1p(two_hop),
        np.log1p(nmax),
        np.log1p(nmin),
        np.log1p(nmed),
        np.log1p(nstd),
        np.log1p(tri),
    ])

    return F.astype(np.float64)


def structural_similarity(FA, FB):
    F = np.vstack([FA, FB])

    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0

    D = cdist(
        (FA - mu) / sd,
        (FB - mu) / sd
    )

    scale = np.median(D) + 1e-9

    return np.exp(-D / scale)


def anchor_similarity(GA, GB, anchors, rows, cols, degA):
    """Compare hop-distance signatures to matched anchor pairs."""
    S = np.zeros((len(rows), len(cols)))

    if len(anchors) == 0 or len(rows) == 0:
        return S

    if len(anchors) > MAX_ANCHORS:
        order = np.argsort(
            -degA[anchors[:, 0]],
            kind="stable"
        )[:MAX_ANCHORS]

        anchors = anchors[order]

    DA = shortest_path(
        GA,
        unweighted=True,
        directed=False,
        indices=anchors[:, 0]
    )[:, rows].T

    DB = shortest_path(
        GB,
        unweighted=True,
        directed=False,
        indices=anchors[:, 1]
    )[:, cols].T

    reach_a = np.isfinite(DA).any(1)
    reach_b = np.isfinite(DB).any(1)

    DA = np.minimum(
        np.nan_to_num(DA, posinf=DIST_CAP),
        DIST_CAP
    )

    DB = np.minimum(
        np.nan_to_num(DB, posinf=DIST_CAP),
        DIST_CAP
    )

    S = np.exp(
        -cdist(DA, DB, "cityblock") / DA.shape[1]
    )

    S[~reach_a, :] = 0.0
    S[:, ~reach_b] = 0.0

    return S


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def propagate(A, B, seeds, r, S_tie):
    """Accept mutual-best unmatched pairs with at least r matched neighbours."""
    n = len(A)

    ma = np.zeros(n, bool)
    mb = np.zeros(n, bool)

    M = np.zeros((n, n), dtype=np.float32)

    if len(seeds):
        ma[seeds[:, 0]] = True
        mb[seeds[:, 1]] = True

        M = A[:, seeds[:, 0]] @ B[seeds[:, 1], :]

    if r is None:
        return np.zeros((0, 2), int), M

    new = []
    ar = np.arange(n)

    while True:
        score = M + 0.01 * S_tie

        score[ma, :] = -1
        score[:, mb] = -1

        rb = score.argmax(1)
        cb = score.argmax(0)

        marks = M[ar, rb]

        ok = (
            (~ma)
            & (~mb[rb])
            & (cb[rb] == ar)
            & (marks >= r)
        )

        if not ok.any():
            break

        cut = max(r, 0.5 * marks[ok].max())
        ok &= marks >= cut

        ca = ar[ok]
        cbb = rb[ok]

        ma[ca] = True
        mb[cbb] = True

        M += A[:, ca] @ B[cbb, :]

        new.append(np.column_stack([ca, cbb]))

    new = (
        np.vstack(new)
        if new
        else np.zeros((0, 2), int)
    )

    return new, M


def prepare_finish(inst, seeds, r, S_struct, G):
    """Propagate, then build score components for unmatched nodes."""
    A = inst["A"]
    B = inst["B"]

    n = len(A)

    new, M = propagate(A, B, seeds, r, S_struct)

    matched = (
        np.vstack([seeds, new])
        if len(seeds)
        else new
    )

    ma = np.zeros(n, bool)
    mb = np.zeros(n, bool)

    if len(matched):
        ma[matched[:, 0]] = True
        mb[matched[:, 1]] = True

    rows = np.where(~ma)[0]
    cols = np.where(~mb)[0]

    degA = A.sum(1)
    degB = B.sum(1)

    Mn = M[np.ix_(rows, cols)] / np.sqrt(
        np.outer(
            np.maximum(degA[rows], 1),
            np.maximum(degB[cols], 1)
        )
    )

    Mn = np.minimum(Mn, 1.0)

    Sa = anchor_similarity(
        G[0], G[1], matched, rows, cols, degA
    )

    Ss = S_struct[np.ix_(rows, cols)]

    return {
        "new": new,
        "rows": rows,
        "cols": cols,
        "Mn": Mn,
        "Sa": Sa,
        "Ss": Ss,
    }


def assign(prep, w):
    rows = prep["rows"]
    cols = prep["cols"]

    if len(rows) == 0 or len(cols) == 0:
        return np.zeros((0, 2), int), np.zeros(0)

    C = (
        w[0] * prep["Mn"]
        + w[1] * prep["Sa"]
        + w[2] * prep["Ss"]
    )

    ri, ci = linear_sum_assignment(-C)

    return np.column_stack([rows[ri], cols[ci]]), C[ri, ci]


def precompute(inst):
    FA = structural_features(inst["A"])
    FB = structural_features(inst["B"])

    S_struct = structural_similarity(FA, FB)

    G = (
        csr_matrix(inst["A"]),
        csr_matrix(inst["B"])
    )

    return S_struct, G


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(n_eval, prop_correct, prop_count, h_scores, h_correct, tau):
    keep = h_scores >= tau

    correct = prop_correct + int(h_correct[keep].sum())
    submitted = prop_count + int(keep.sum())

    precision = correct / submitted if submitted else 0.0
    recall = correct / n_eval if n_eval else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    coverage = submitted / n_eval if n_eval else 0.0

    return precision, recall, f1, coverage


# --------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------

def eval_worker(args):
    """Evaluate every configuration and hyperparameter combination."""
    split, d, gt_name = args

    inst = load_instance(Path(d), gt_name)

    if inst["gt"] is None:
        raise RuntimeError(
            f"No ground truth found in {d}. "
            "Check the ground-truth CSV or use --gt-name."
        )

    t0 = time.perf_counter()

    S_struct, G = precompute(inst)

    t_pre = time.perf_counter() - t0

    gt = inst["gt"]
    out = []

    for config, seeds in inst["seeds"].items():
        n_eval = len(inst["A"]) - len(seeds)

        for r in R_GRID:
            t1 = time.perf_counter()

            prep = prepare_finish(
                inst, seeds, r, S_struct, G
            )

            t_prep = time.perf_counter() - t1

            new = prep["new"]

            pc = (
                int((gt[new[:, 0]] == new[:, 1]).sum())
                if len(new)
                else 0
            )

            for wi, w in enumerate(WEIGHTS):

                if r is not None and wi == STRUCT_W:
                    continue

                t2 = time.perf_counter()

                pairs, scores = assign(prep, w)

                t_asg = time.perf_counter() - t2

                hc = (
                    gt[pairs[:, 0]] == pairs[:, 1]
                    if len(pairs)
                    else np.zeros(0, bool)
                )

                out.append({
                    "config": config,
                    "r": r,
                    "wi": wi,
                    "n_eval": n_eval,
                    "n_seeds": len(seeds),
                    "pc": pc,
                    "pn": len(new),
                    "hs": scores,
                    "hc": hc,
                    "sec": t_pre + t_prep + t_asg,
                })

    return {
        "split": split,
        "name": instance_name(split, Path(d)),
        "family": inst["family"],
        "difficulty": inst["difficulty"],
        "n": len(inst["A"]),
        "res": out,
        # Diagnostic information:
        "seed_configs": list(inst["seeds"].keys()),
    }


def predict_worker(args):
    """Write test predictions using the selected hyperparameters."""
    split, d, params, out_dir, include_seeds = args

    d = Path(d)
    inst = load_instance(d)

    if not inst["seeds"]:
        print(f"[warn] No seed files found in {d}", file=sys.stderr)

    S_struct, G = precompute(inst)

    written = []

    for config, seeds in inst["seeds"].items():

        if config not in params:
            continue

        pr = params[config]

        prep = prepare_finish(
            inst,
            seeds,
            pr["r"],
            S_struct,
            G
        )

        pairs, scores = assign(
            prep,
            WEIGHTS[pr["wi"]]
        )

        pairs = pairs[scores >= pr["tau"]]

        all_pairs = [prep["new"], pairs]

        if include_seeds:
            all_pairs.append(seeds)

        all_pairs = (
            np.vstack([p for p in all_pairs if len(p)])
            if any(len(p) for p in all_pairs)
            else np.zeros((0, 2), int)
        )

        assert len(set(all_pairs[:, 0])) == len(all_pairs)
        assert len(set(all_pairs[:, 1])) == len(all_pairs)

        df = pd.DataFrame({
            "node_a": [
                inst["ids_a"][i]
                for i in all_pairs[:, 0]
            ],
            "node_b": [
                inst["ids_b"][j]
                for j in all_pairs[:, 1]
            ],
        })

        folder = (
            Path(out_dir)
            / "predictions"
            / d.name
        )

        folder.mkdir(parents=True, exist_ok=True)

        path = folder / f"predictions_{config}.csv"

        df.to_csv(path, index=False)

        written.append(str(path))

        if config == PRIMARY_CONFIG:
            df.to_csv(
                folder / "predictions.csv",
                index=False
            )

    return written


def run_parallel(fn, tasks, jobs, label):
    results = []
    t0 = time.time()

    if jobs <= 1:
        for i, task in enumerate(tasks, 1):
            results.append(fn(task))

            print(
                f"  [{label}] {i}/{len(tasks)} "
                f"({time.time() - t0:.0f}s)",
                flush=True
            )

        return results

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futures = [
            ex.submit(fn, task)
            for task in tasks
        ]

        for i, future in enumerate(as_completed(futures), 1):
            results.append(future.result())

            print(
                f"  [{label}] {i}/{len(tasks)} "
                f"({time.time() - t0:.0f}s)",
                flush=True
            )

    return results


# --------------------------------------------------------------------------
# Tuning and reporting
# --------------------------------------------------------------------------

def mean_f1(recs, r, wi, tau):
    vals = [
        metrics(
            x["n_eval"],
            x["pc"],
            x["pn"],
            x["hs"],
            x["hc"],
            tau
        )[2]
        for x in recs
        if x["r"] == r and x["wi"] == wi
    ]

    return np.mean(vals) if vals else -1


def select(train, config):
    recs = [
        x
        for inst in train
        for x in inst["res"]
        if x["config"] == config
    ]

    if not recs:
        raise RuntimeError(
            f"No training evaluation records found for {config}. "
            "Check that the corresponding seeds_*.csv files exist "
            "inside your training instance folders."
        )

    best = {}

    for method in ("structural", "seed_anchor", "full"):
        candidates = []

        for r in R_GRID:
            for wi in range(len(WEIGHTS)):

                if method == "structural":
                    if not (r is None and wi == STRUCT_W):
                        continue

                if method == "seed_anchor":
                    if not (r is None and wi != STRUCT_W):
                        continue

                if method == "full":
                    if r is not None and wi == STRUCT_W:
                        continue

                for tau in TAU_GRID:
                    candidates.append((
                        mean_f1(recs, r, wi, tau),
                        r,
                        wi,
                        float(tau)
                    ))

        f, r, wi, tau = max(
            candidates,
            key=lambda z: z[0]
        )

        if f < 0:
            raise RuntimeError(
                f"Could not select parameters for {config}, {method}."
            )

        best[method] = {
            "r": r,
            "wi": wi,
            "weights": WEIGHTS[wi],
            "tau": tau,
            "train_f1": round(float(f), 4),
        }

    return best


def per_instance_rows(insts, params):
    rows = []

    for inst in insts:
        for config, by_method in params.items():
            for method, pr in by_method.items():

                matched_records = [
                    x for x in inst["res"]
                    if (
                        x["config"] == config
                        and x["r"] == pr["r"]
                        and x["wi"] == pr["wi"]
                    )
                ]

                for x in matched_records:
                    p, rec, f1, cov = metrics(
                        x["n_eval"],
                        x["pc"],
                        x["pn"],
                        x["hs"],
                        x["hc"],
                        pr["tau"]
                    )

                    k = x["n_seeds"]
                    keep = x["hs"] >= pr["tau"]

                    corr = (
                        x["pc"]
                        + int(x["hc"][keep].sum())
                    )

                    submitted = (
                        x["pn"]
                        + int(keep.sum())
                    )

                    n = inst["n"]

                    pa = (
                        (corr + k) / (submitted + k)
                        if submitted + k
                        else 0.0
                    )

                    ra = (corr + k) / n if n else 0.0

                    strategy, pct = config.split("_")

                    rows.append({
                        "split": inst["split"],
                        "instance": inst["name"],
                        "family": inst["family"],
                        "difficulty": inst["difficulty"],
                        "n": n,
                        "config": config,
                        "strategy": strategy,
                        "seed_pct": int(pct),
                        "method": method,
                        "precision": p,
                        "unseeded_recall": rec,
                        "f1": f1,
                        "coverage": cov,
                        "precision_all": pa,
                        "recall_all": ra,
                        "f1_all": (
                            2 * pa * ra / (pa + ra)
                            if pa + ra
                            else 0.0
                        ),
                        "coverage_all": (
                            (submitted + k) / n
                            if n
                            else 0.0
                        ),
                        "propagated": x["pn"],
                        "runtime_sec": round(x["sec"], 3),
                    })

    # IMPORTANT FIX:
    # Always return the complete schema, even if rows is empty.
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def confidence_table(insts, params):
    """Precision by matching stage and assignment score on validation."""
    bins = [
        0, 0.2, 0.4, 0.5, 0.6,
        0.7, 0.8, 0.9, 1.0001
    ]

    rows = []

    for inst in insts:
        for config, by_method in params.items():

            pr = by_method["full"]

            for x in inst["res"]:

                if not (
                    x["config"] == config
                    and x["r"] == pr["r"]
                    and x["wi"] == pr["wi"]
                ):
                    continue

                rows.append({
                    "config": config,
                    "bin": "propagated",
                    "n": x["pn"],
                    "correct": x["pc"],
                })

                b = np.digitize(x["hs"], bins) - 1

                for i in range(len(bins) - 1):
                    mask = b == i

                    if mask.any():
                        label = (
                            f"hungarian {bins[i]:.1f}-"
                            f"{min(bins[i + 1], 1):.1f}"
                        )

                        rows.append({
                            "config": config,
                            "bin": label,
                            "n": int(mask.sum()),
                            "correct": int(
                                x["hc"][mask].sum()
                            ),
                        })

    if not rows:
        return pd.DataFrame(
            columns=[
                "config", "bin", "n",
                "correct", "precision"
            ]
        )

    table = (
        pd.DataFrame(rows)
        .groupby(["config", "bin"])[["n", "correct"]]
        .sum()
        .reset_index()
    )

    table["precision"] = (
        table["correct"]
        / table["n"].where(table["n"] > 0)
    ).round(4)

    return table


def plot_sensitivity(df, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib unavailable; skipping plot.")
        return

    if df.empty:
        return

    v = df[
        (df["split"] == "val")
        & (df["method"] == "full")
    ]

    if v.empty:
        print("[warn] No validation rows; skipping sensitivity plot.")
        return

    fams = sorted(v["family"].unique())

    fig, axes = plt.subplots(
        1,
        len(fams) + 1,
        figsize=(4 * (len(fams) + 1), 3.4),
        sharey=True
    )

    axes = np.atleast_1d(axes)

    for ax, fam in zip(axes, ["all"] + fams):
        s = v if fam == "all" else v[v["family"] == fam]

        for strategy, marker in (
            ("random", "o-"),
            ("degree", "s--")
        ):
            g = (
                s[s["strategy"] == strategy]
                .groupby("seed_pct")["f1"]
                .mean()
            )

            ax.plot(
                g.index,
                g.values,
                marker,
                label=strategy
            )

        ax.set_title(fam)
        ax.set_xlabel("seed %")
        ax.set_xticks([1, 5, 10])
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("validation F1 (full method)")
    axes[0].legend()

    fig.tight_layout()
    fig.savefig(
        Path(out) / "seed_sensitivity.png",
        dpi=150
    )

    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    ap.add_argument(
        "--data",
        required=True,
        help="dataset root folder"
    )

    ap.add_argument(
        "--out",
        default="results",
        help="output folder"
    )

    ap.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1)
    )

    ap.add_argument(
        "--gt-name",
        default=None,
        help="exact ground-truth file name, if auto-detection fails"
    )

    ap.add_argument(
        "--no-seeds-in-output",
        action="store_true",
        help="leave given seed pairs out of test prediction files"
    )

    args = ap.parse_args()

    out = Path(args.out)
    (out / "predictions").mkdir(
        parents=True,
        exist_ok=True
    )

    instances = find_instances(args.data)

    counts = {
        split: sum(
            1 for x in instances
            if x[0] == split
        )
        for split in ("train", "val", "test")
    }

    print(f"Found instances: {counts}")

    if counts["train"] == 0:
        sys.exit("No training instances found.")

    if counts["val"] == 0:
        print(
            "[warn] No validation instances found. "
            "Validation summaries will be empty."
        )

    trval = [
        (split, str(d), args.gt_name)
        for split, d in instances
        if split in ("train", "val")
    ]

    print("Evaluating train/validation instances ...")

    res = run_parallel(
        eval_worker,
        trval,
        args.jobs,
        "eval"
    )

    train = [
        x for x in res
        if x["split"] == "train"
    ]

    val = [
        x for x in res
        if x["split"] == "val"
    ]

    # --------------------------------------------------------------
    # Diagnostic: check whether seed files were actually discovered.
    # --------------------------------------------------------------

    print("\nSeed configuration diagnostics:")

    for split_name, split_data in (
        ("train", train),
        ("val", val)
    ):
        config_counts = {
            config: sum(
                1
                for inst in split_data
                if config in inst["seed_configs"]
            )
            for config in SEED_CONFIGS
        }

        print(f"  {split_name}: {config_counts}")

    available_train_configs = sorted({
        x["config"]
        for inst in train
        for x in inst["res"]
    })

    print(
        "\nSeed configurations with training evaluation records:",
        available_train_configs
    )

    if not available_train_configs:
        sys.exit(
            "\nERROR: No training evaluation records were generated.\n"
            "The most likely cause is that the training folders do not "
            "contain seed files named exactly:\n"
            "  seeds_random_01.csv\n"
            "  seeds_random_05.csv\n"
            "  seeds_random_10.csv\n"
            "  seeds_degree_01.csv\n"
            "  seeds_degree_05.csv\n"
            "  seeds_degree_10.csv\n"
            "Check the seed filenames and their locations."
        )

    # --------------------------------------------------------------
    # Hyperparameter selection.
    # --------------------------------------------------------------

    print("\nSelecting hyperparameters on train ...")

    params = {
        config: select(train, config)
        for config in available_train_configs
    }

    (out / "best_params.json").write_text(
        json.dumps(params, indent=2)
    )

    print(
        f"Selected hyperparameters for "
        f"{len(params)} seed configurations."
    )

    # --------------------------------------------------------------
    # Per-instance results.
    # --------------------------------------------------------------

    df = per_instance_rows(train + val, params)

    print("\nResults DataFrame diagnostics:")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")

    if df.empty:
        sys.exit(
            "\nERROR: No per-instance result rows were generated.\n"
            "Training evaluation records were found, but none matched "
            "the selected hyperparameters when building the report.\n"
            "Check the selected parameters in best_params.json and "
            "the evaluation records."
        )

    df.to_csv(
        out / "results_per_instance.csv",
        index=False
    )

    # --------------------------------------------------------------
    # Summary tables.
    # --------------------------------------------------------------

    summ = (
        df.groupby(
            ["split", "config", "method"]
        )[SUMMARY_COLUMNS]
        .mean()
        .round(4)
        .reset_index()
    )

    summ.to_csv(
        out / "summary_by_config.csv",
        index=False
    )

    vfull = df[
        (df["split"] == "val")
        & (df["method"] == "full")
    ]

    vfull.groupby(
        ["family", "config"]
    )[SUMMARY_COLUMNS].mean().round(4).reset_index().to_csv(
        out / "summary_by_family.csv",
        index=False
    )

    vfull.groupby(
        ["family", "difficulty", "config"]
    )[SUMMARY_COLUMNS].mean().round(4).reset_index().to_csv(
        out / "summary_by_family_difficulty.csv",
        index=False
    )

    vfull.groupby(
        ["n", "config"]
    )[SUMMARY_COLUMNS].mean().round(4).reset_index().to_csv(
        out / "summary_by_size.csv",
        index=False
    )

    confidence_table(
        val,
        params
    ).to_csv(
        out / "confidence_calibration_val.csv",
        index=False
    )

    plot_sensitivity(df, out)

    # --------------------------------------------------------------
    # Print validation results.
    # --------------------------------------------------------------

    pd.set_option("display.width", 140)

    print("\nValidation summary (mean over instances):")

    validation_summary = summ[
        summ["split"] == "val"
    ][
        [
            "config",
            "method",
            "precision",
            "unseeded_recall",
            "f1",
            "coverage",
            "runtime_sec",
        ]
    ]

    if validation_summary.empty:
        print(
            "No validation results available. "
            "Check that validation instances contain matching seed files."
        )
    else:
        print(
            validation_summary.to_string(index=False)
        )

    # --------------------------------------------------------------
    # Test predictions.
    # --------------------------------------------------------------

    test = [
        (
            split,
            str(d),
            {
                config: p["full"]
                for config, p in params.items()
            },
            str(out),
            not args.no_seeds_in_output
        )
        for split, d in instances
        if split == "test"
    ]

    if test:
        print("\nWriting test predictions ...")

        written = run_parallel(
            predict_worker,
            test,
            args.jobs,
            "test"
        )

        print(
            f"Wrote {sum(len(w) for w in written)} "
            f"prediction files to {out / 'predictions'}"
        )

    print(f"\nDone. Results in {out}/")


if __name__ == "__main__":
    main()

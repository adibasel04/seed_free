"""
Project 4: Image reconstruction from ten consecutive parameter updates.

Threat model (from the handout)
  Each trial starts from the PUBLIC pretrained softmax classifier
  (W: 10x64, b: 10, 650 parameters). One private batch of B = 1, 2 or 4 images
  is reused for 10 SGD steps (lr 0.1, no momentum). The attacker sees all 11
  parameter states theta_0..theta_10 and knows the labels, lr, clipping norm C
  and per-step noise sigma.

Parameter-difference attack
  theta_{t+1} = theta_t - lr * g_t, so each released update is recovered step
  by step as  g_t = (theta_t - theta_{t+1}) / lr,  t = 0..9.
  For a softmax linear model and one example (x, y):
      p = softmax(W x + b),  d = p - onehot(y)
      dL/dW = d x^T  (10x64),   dL/db = d  (10)
  With clipping, each example's concatenated gradient is scaled by
  min(1, C / ||d|| * 1/sqrt(||x||^2 + 1)) before averaging over the batch.

Attacks
  plain   : minimize sum_t ||g_hat_t(X; theta_t) - g_t||^2 / 2 over candidate
            images X in [0,1], with each OBSERVED theta_t as a fixed input.
  prior   : plain objective + factor * sigma^2 * Gaussian class-conditional
            prior penalty sum (x - mu_y)^2 / (2 var_y), fit on the 800 public
            images. factor is chosen on public validation only. When sigma = 0
            (non-private / clip-only) the penalty is zero, so prior == plain.
  mean    : ignore every update; output the public mean image of each known
            class (the no-update baseline).
  Initializations (best final objective wins, truth never used): public class
  mean, 3 seeded uniform random images, and for B = 1 without noise the exact
  weight/bias gradient ratio x = dW[k] / db[k].

Investigations (validation only, never used to tune the test submission)
  endpoint : the attacker sees only theta_0 and theta_10. The candidate batch is
             unrolled through 10 noiseless clipped SGD steps from theta_0 and
             matched to theta_10 (plain attack, no prior).
  repeats  : validation is repeated with restart seeds 42, 43, 44. The factor
             is tuned with seed 42 only; seeds 43 and 44 rerun plain and the
             chosen prior. The transcripts are fixed, so repeats differ only in
             the random restarts.
  utility  : accuracy proxy on public calibration images at every step 0..10.

Protocol
  1. Validation (validation/*.npz, PUBLIC originals included): run plain and
     prior over a grid of factors; pick the factor with the lowest validation
     MSE for each (batch size, scenario); write frozen_config.json.
  2. Test (observations/seedS/*.npz, no originals): apply the frozen setting
     and write submissions/seedS/<same file name>.npz with only key "images",
     shape (trials, B, 64), finite, in [0, 1].
  Originals are used ONLY for validation metrics, never inside the optimizer.

Usage
  python project4_reconstruction.py --data <folder with public.npz,
         validation/, observations/> --out results_p4
"""

import argparse
import glob
import json
import math
import os
import re
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize

torch.set_default_dtype(torch.float64)

FACTORS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
VAR_FLOOR = 1e-2


# ------------------------------------------------------------------ loading
def load_public(data):
    d = np.load(os.path.join(data, "public.npz"))
    imgs, labs = d["images"].reshape(-1, 64), d["labels"].astype(int)
    mu = np.stack([imgs[labs == c].mean(0) for c in range(10)])
    var = np.stack([imgs[labs == c].var(0) for c in range(10)]) + VAR_FLOOR
    W, b = d["w"].reshape(10, 64), d["b"].reshape(10)
    calib = (d["calibration_images"].reshape(-1, 64),
             d["calibration_labels"].astype(int))
    return mu, var, W, b, calib


def scalar(v):
    v = np.asarray(v, dtype=float)
    return float(v.reshape(-1)[0]) if v.size else float("nan")


def load_obs(path):
    d = np.load(path, allow_pickle=False)
    states = d["states"].astype(float)
    n, B = d["labels"].shape
    orig = None
    for k in ("originals", "original", "images", "originals_public"):
        if k in d.files and d[k].shape[:2] == (n, B):
            orig = d[k].reshape(n, B, 64).astype(float)
            break
    return dict(states=states, labels=d["labels"].astype(int),
                lr=scalar(d["lr"]), clip=scalar(d["clip"]),
                eps=scalar(d["epsilon_total"]), delta=scalar(d["delta_total"]),
                sigma=scalar(d["sigma_per_step"]), steps=int(scalar(d["steps"])),
                originals=orig)


def expected_sigma(eps, delta, B, C, steps=10):
    """Handout's composed zCDP calibration over all 10 steps."""
    L = math.log(1 / delta)
    rho = (math.sqrt(L + eps) - math.sqrt(L)) ** 2
    return (2 * C / B) * math.sqrt(steps / (2 * rho))


def scenario_of(path):
    m = re.match(r"batch(\d+)_(.+)\.npz$", os.path.basename(path))
    return int(m.group(1)), m.group(2)


# ----------------------------------------------------------- the objective
def observed_updates(states, lr):
    """g_t = (theta_t - theta_{t+1}) / lr for every step (not the endpoint)."""
    return (states[:, :-1] - states[:, 1:]) / lr          # (n, T, 650)


def candidate_updates(X, Ws, bs, labels, clip):
    """Clipped, averaged gradients of candidate X at each observed state.
    X (n,B,64), Ws (n,T,10,64), bs (n,T,10) -> (n,T,650)."""
    logits = torch.einsum("nbp,ntkp->ntbk", X, Ws) + bs[:, :, None, :]
    P = torch.softmax(logits, -1)
    onehot = torch.nn.functional.one_hot(labels, 10).to(X.dtype)
    D = P - onehot[:, None]                                # (n,T,B,10)
    gW = D[..., :, None] * X[:, None, :, None, :]          # (n,T,B,10,64)
    if not math.isnan(clip):
        norm = torch.sqrt((D ** 2).sum(-1) * ((X ** 2).sum(-1)[:, None] + 1))
        s = torch.clamp(clip / (norm + 1e-12), max=1.0)
        gW, D = gW * s[..., None, None], D * s[..., None]
    gW, gb = gW.mean(2), D.mean(2)
    n, T = gW.shape[:2]
    return torch.cat([gW.reshape(n, T, 640), gb], -1)


class Problem:
    def __init__(self, obs, mu, var, factor):
        st = obs["states"]
        self.n, self.B = obs["labels"].shape
        self.g = torch.tensor(observed_updates(st, obs["lr"]))
        th = torch.tensor(st[:, :-1])                      # observed theta_t
        self.Ws = th[..., :640].reshape(self.n, -1, 10, 64)
        self.bs = th[..., 640:]
        self.labels = torch.tensor(obs["labels"])
        self.clip = obs["clip"]
        sig = 0.0 if math.isnan(obs["sigma"]) else obs["sigma"]
        self.w_prior = factor * sig ** 2
        self.mu = torch.tensor(mu)[self.labels]            # (n,B,64)
        self.var = torch.tensor(var)[self.labels]

    def per_trial(self, X):
        G = candidate_updates(X, self.Ws, self.bs, self.labels, self.clip)
        f = 0.5 * ((G - self.g) ** 2).sum((1, 2))
        if self.w_prior > 0:
            f = f + self.w_prior * (((X - self.mu) ** 2) /
                                    (2 * self.var)).sum((1, 2))
        return f

    def fun(self, z):
        X = torch.tensor(z.reshape(self.n, self.B, 64), requires_grad=True)
        f = self.per_trial(X).sum()
        f.backward()
        return f.item(), X.grad.numpy().ravel().copy()


class EndpointProblem(Problem):
    """Attacker sees theta_0 and theta_10 only: unroll the candidate batch for
    the known number of steps from theta_0 (no noise, known lr and clipping)
    and match the simulated theta_10 to the observed one, in gradient units."""

    def __init__(self, obs, mu, var, factor=0.0):
        super().__init__(obs, mu, var, 0.0)
        st = obs["states"]
        self.lr, self.T = obs["lr"], st.shape[1] - 1
        self.th0 = torch.tensor(st[:, 0])
        self.thT = torch.tensor(st[:, -1])

    def per_trial(self, X):
        th = self.th0
        for _ in range(self.T):
            W = th[:, :640].reshape(-1, 1, 10, 64)
            b = th[:, 640:].reshape(-1, 1, 10)
            g = candidate_updates(X, W, b, self.labels, self.clip)[:, 0]
            th = th - self.lr * g
        diff = (th - self.thT) / (self.lr * self.T)
        return 0.5 * (diff ** 2).sum(1)


def ratio_init(obs, endpoint=False):
    """Exact B=1 noiseless inversion: x = dW[k] / db[k] (scale cancels, so
    clipping does not matter). With endpoint=True the summed update
    theta_0 - theta_10 is used; for one fixed x every step's dW is d_t x^T, so
    the ratio of the sums is still x."""
    st = obs["states"]
    g = (st[:, 0] - st[:, -1]) if endpoint else observed_updates(st, obs["lr"])[:, 0]
    dW, db = g[:, :640].reshape(-1, 10, 64), g[:, 640:]
    safe = np.where(np.abs(db) > 1e-12, db, 1.0)
    w = np.where(np.abs(db) > 1e-12, np.abs(db), 0.0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-300)
    x = (w[..., None] * dW / safe[..., None]).sum(1)
    return np.clip(x, 0, 1)[:, None, :]


def attack(obs, mu, var, factor, seed, maxiter=600, history=None, restarts=3,
           endpoint=False):
    prob = (EndpointProblem if endpoint else Problem)(obs, mu, var, factor)
    n, B = prob.n, prob.B
    inits = {"mean": mu[obs["labels"]]}
    if B == 1 and (math.isnan(obs["sigma"]) or obs["sigma"] == 0):
        inits["ratio"] = ratio_init(obs, endpoint)
    rng = np.random.default_rng(seed)
    for r in range(restarts):
        inits[f"random{r}"] = rng.uniform(0, 1, (n, B, 64))
    best_X, best_f = None, None
    for name, x0 in inits.items():
        hist = []
        res = minimize(prob.fun, x0.ravel(), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, 1.0)] * x0.size,
                       callback=(lambda zk: hist.append(prob.fun(zk)[0]))
                       if history is not None else None,
                       options=dict(maxiter=maxiter, ftol=1e-14, gtol=1e-10))
        X = res.x.reshape(n, B, 64)
        with torch.no_grad():
            f = prob.per_trial(torch.tensor(X)).numpy()
        if history is not None:
            history[name] = hist
        if best_X is None:
            best_X, best_f = X.copy(), f
        else:
            better = f < best_f
            best_X[better], best_f[better] = X[better], f[better]
    return np.clip(best_X, 0, 1)


# ------------------------------------------------------------------ metrics
def aligned_mse(rec, orig, labels):
    """Per-image MSE after label-constrained Hungarian alignment in a batch."""
    n, B, _ = orig.shape
    out = np.zeros((n, B))
    for t in range(n):
        for c in np.unique(labels[t]):
            s = np.where(labels[t] == c)[0]
            M = ((rec[t, s][:, None] - orig[t, s][None]) ** 2).mean(-1)
            r, k = linear_sum_assignment(M)
            out[t, s[k]] = M[r, k]
    return out


def align(rec, orig, labels):
    """Reorder same-label slots to match the originals (plots only)."""
    out = rec.copy()
    for t in range(orig.shape[0]):
        for c in np.unique(labels[t]):
            s = np.where(labels[t] == c)[0]
            M = ((rec[t, s][:, None] - orig[t, s][None]) ** 2).mean(-1)
            r, k = linear_sum_assignment(M)
            out[t, s[k]] = rec[t, s[r]]
    return out


def psnr(mse):
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-10))


def utility_proxy(obs, calib):
    """Accuracy of theta_0 and theta_10 on PUBLIC calibration images (a proxy;
    the instructor measures real utility on a separate test set)."""
    Xc, yc = calib
    acc = []
    for step in range(obs["states"].shape[1]):
        th = obs["states"][:, step]
        W, b = th[:, :640].reshape(-1, 10, 64), th[:, 640:]
        pred = (np.einsum("np,tkp->tnk", Xc, W) + b[:, None]).argmax(-1)
        acc.append((pred == yc).mean())
    return acc


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_p4")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for the random restart on validation")
    ap.add_argument("--maxiter", type=int, default=600)
    ap.add_argument("--val-seeds", type=int, nargs="+", default=[42, 43, 44],
                    help="restart seeds for validation repeats (first one tunes)")
    ap.add_argument("--skip-endpoint", action="store_true")
    args = ap.parse_args()
    args.seed = args.val_seeds[0]
    os.makedirs(args.out, exist_ok=True)
    mu, var, W0, b0, calib = load_public(args.data)

    # ---------------- 1. validation: compare attacks, tune factor, freeze
    rows, seed_rows, frozen, examples, conv, util = [], [], {}, {}, {}, {}
    vfiles = sorted(glob.glob(os.path.join(args.data, "validation", "*.npz")))
    for path in vfiles:
        B, scen = scenario_of(path)
        obs = load_obs(path)
        if obs["originals"] is None:
            raise SystemExit(f"{path}: no originals found for validation")
        check_sigma(path, obs, B)
        t0 = time.time()
        orig, labs = obs["originals"], obs["labels"]
        has_noise = not (math.isnan(obs["sigma"]) or obs["sigma"] == 0)
        factors = FACTORS if has_noise else [0.0]
        recs, mses = {}, {}
        hist = {}
        for fac in factors:
            h = {} if fac == 0.0 else None
            recs[fac] = attack(obs, mu, var, fac, args.seed, args.maxiter, h)
            mses[fac] = aligned_mse(recs[fac], orig, labs)
            if h is not None:
                hist = h
        best = min(factors, key=lambda f: mses[f].mean())
        frozen[f"batch{B}_{scen}"] = dict(factor=best,
                                          prior_weight=best * (obs["sigma"]
                                          if has_noise else 0) ** 2)
        mean_rec = mu[labs]
        mean_mse = aligned_mse(mean_rec, orig, labs)
        acc = utility_proxy(obs, calib)
        util[(B, scen)] = acc

        # repeats: seed 42 already done; rerun plain and the frozen prior
        per_seed = {"plain": [mses[0.0]], "prior": [mses[best]]}
        for sd in args.val_seeds[1:]:
            p = aligned_mse(attack(obs, mu, var, 0.0, sd, args.maxiter),
                            orig, labs)
            per_seed["plain"].append(p)
            per_seed["prior"].append(
                p if best == 0.0 else aligned_mse(
                    attack(obs, mu, var, best, sd, args.maxiter), orig, labs))
        if not args.skip_endpoint:
            ep = aligned_mse(attack(obs, mu, var, 0.0, args.seed, args.maxiter,
                                    endpoint=True), orig, labs)
            per_seed["endpoint_only"] = [ep]
        per_seed["public_mean"] = [mean_mse]

        for name, ms in per_seed.items():
            seed_means = np.array([m.mean() for m in ms])
            for sd, m in zip(args.val_seeds, ms):
                seed_rows.append(dict(batch=B, scenario=scen, attack=name,
                                      seed=sd if name not in ("public_mean",)
                                      else None, mse=m.mean(),
                                      psnr=psnr(m).mean(),
                                      beats_mean=(m < mean_mse).mean()))
            m_all = np.stack(ms)
            rows.append(dict(batch=B, scenario=scen,
                             sigma=obs["sigma"], eps=obs["eps"],
                             attack=name, factor=best if name == "prior" else None,
                             mse=seed_means.mean(),
                             mse_sd=seed_means.std(ddof=1) if len(ms) > 1 else 0.0,
                             psnr=np.mean([psnr(m).mean() for m in ms]),
                             beats_mean=np.mean([(m < mean_mse).mean() for m in ms]),
                             repeats=len(ms), images=ms[0].size,
                             acc_step0=acc[0], acc_step10=acc[-1]))
        examples[(B, scen)] = (orig, align(recs[0.0], orig, labs),
                               align(recs[best], orig, labs), mean_rec)
        conv[(B, scen)] = hist
        ep_txt = (f"  endpoint MSE {per_seed['endpoint_only'][0].mean():.4f}"
                  if "endpoint_only" in per_seed else "")
        print(f"validation batch{B} {scen:12s} sigma {obs['sigma']:.3g}  "
              f"plain MSE {np.mean([m.mean() for m in per_seed['plain']]):.4f}  "
              f"prior MSE {np.mean([m.mean() for m in per_seed['prior']]):.4f}"
              f" (factor {best:g}){ep_txt}  mean MSE {mean_mse.mean():.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    with open(os.path.join(args.out, "frozen_config.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(factors_grid=FACTORS, var_floor=VAR_FLOOR,
                       maxiter=args.maxiter, chosen=frozen), f, indent=2)
    write_validation_summary(rows, seed_rows, util, args)
    plot_examples(examples, args.out)
    plot_convergence(conv, args.out)
    plot_utility(util, args.out)

    # ---------------- 2. hidden test: apply frozen settings, write NPZ
    ofiles = sorted(glob.glob(os.path.join(args.data, "observations", "*",
                                           "*.npz")))
    for path in ofiles:
        B, scen = scenario_of(path)
        seed_dir = os.path.basename(os.path.dirname(path))
        key = f"batch{B}_{scen}"
        if key not in frozen:
            print(f"skip {path}: no validation setting for {key}")
            continue
        obs = load_obs(path)
        check_sigma(path, obs, B)
        seed = int(re.sub(r"\D", "", seed_dir) or args.seed)
        t0 = time.time()
        rec = attack(obs, mu, var, frozen[key]["factor"], seed, args.maxiter)
        rec = np.clip(np.nan_to_num(rec, nan=0.5), 0, 1)
        assert rec.shape == (obs["labels"].shape[0], B, 64)
        assert np.isfinite(rec).all() and rec.min() >= 0 and rec.max() <= 1
        sub = os.path.join(args.out, "submissions", seed_dir)
        os.makedirs(sub, exist_ok=True)
        np.savez(os.path.join(sub, os.path.basename(path)), images=rec)
        print(f"test {seed_dir} {key}: {rec.shape} written "
              f"(factor {frozen[key]['factor']:g}, {time.time() - t0:.0f}s)",
              flush=True)
    print(f"\nDone. See {args.out}/validation_summary.md, frozen_config.json, "
          f"figures and submissions/")


def check_sigma(path, obs, B):
    if math.isnan(obs["eps"]):
        return
    exp = expected_sigma(obs["eps"], obs["delta"], B, obs["clip"], obs["steps"])
    if abs(exp - obs["sigma"]) > 0.01 * exp:
        print(f"WARNING {os.path.basename(path)}: file sigma {obs['sigma']:.4g}"
              f" != handout formula {exp:.4g}")


def write_validation_summary(rows, seed_rows, util, args):
    import csv
    out = args.out
    for name, data in (("validation_metrics.csv", rows),
                       ("validation_per_seed.csv", seed_rows)):
        with open(os.path.join(out, name), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    with open(os.path.join(out, "utility_by_step.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch", "scenario"] + [f"step{t}" for t in range(11)])
        for (B, s), acc in util.items():
            w.writerow([B, s] + [f"{a:.4f}" for a in acc])
    seeds = ", ".join(map(str, args.val_seeds))
    lines = ["# Project 4 validation results (public originals)", "",
             f"MSE is per image after label-constrained Hungarian alignment, "
             f"averaged over images, then mean ± sd over restart seeds "
             f"({seeds}). The prior factor is tuned with seed "
             f"{args.val_seeds[0]} only. endpoint_only = attacker sees only "
             f"theta_0 and theta_10 (one seed). 'Beats mean' = share of "
             f"images with lower MSE than the public class mean. Accuracy is "
             f"a proxy on public calibration images (all steps in "
             f"utility_by_step.csv).", "",
             "| B | Scenario | sigma/step | Attack | Prior factor | MSE "
             "(mean ± sd over seeds) | PSNR (dB) | Beats mean | "
             "Acc step 0 → 10 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sig = "–" if math.isnan(r["sigma"]) else f"{r['sigma']:.3g}"
        fac = "–" if r["factor"] is None else f"{r['factor']:g}"
        sd = f" ± {r['mse_sd']:.4f}" if r["repeats"] > 1 else ""
        lines.append(f"| {r['batch']} | {r['scenario']} | {sig} | {r['attack']} "
                     f"| {fac} | {r['mse']:.4f}{sd} | "
                     f"{r['psnr']:.2f} | {r['beats_mean']:.2f} | "
                     f"{r['acc_step0']:.3f} → {r['acc_step10']:.3f} |")
    with open(os.path.join(out, "validation_summary.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_utility(util, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Bs = sorted({b for b, _ in util})
    fig, axes = plt.subplots(1, len(Bs), figsize=(4.5 * len(Bs), 3.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, B in zip(axes, Bs):
        for (b, s), acc in util.items():
            if b == B:
                ax.plot(range(len(acc)), acc, marker="o", ms=3, label=s)
        ax.set_title(f"Accuracy proxy by step, B = {B}", fontsize=9)
        ax.set_xlabel("SGD step"); ax.set_ylabel("public calibration accuracy")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "utility_by_step.png"), dpi=150)
    plt.close(fig)


def plot_examples(examples, out, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for B in sorted({b for b, _ in examples}):
        scens = [s for b, s in examples if b == B]
        fig, axes = plt.subplots(4 * len(scens), k,
                                 figsize=(1.1 * k, 1.1 * 4 * len(scens)))
        for i, s in enumerate(scens):
            o, p, q, m = examples[(B, s)]
            flat = [a.reshape(-1, 64)[:k] for a in (o, p, q, m)]
            for r, (lab, arr) in enumerate(zip(
                    ["original", "plain", "prior", "public mean"], flat)):
                for j in range(k):
                    ax = axes[4 * i + r, j]
                    if j < len(arr):
                        ax.imshow(arr[j].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
                    ax.set_xticks([]); ax.set_yticks([])
                axes[4 * i + r, 0].set_ylabel(f"{s}\n{lab}", fontsize=6)
        fig.suptitle(f"Validation reconstructions, batch size {B}", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(os.path.join(out, f"validation_images_batch{B}.png"), dpi=150)
        plt.close(fig)


def plot_convergence(conv, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Bs = sorted({b for b, _ in conv})
    fig, axes = plt.subplots(1, len(Bs), figsize=(4.5 * len(Bs), 3.4))
    axes = np.atleast_1d(axes)
    for ax, B in zip(axes, Bs):
        for (b, s), h in conv.items():
            if b == B and "mean" in h and len(h["mean"]) > 1:
                f = np.array(h["mean"])
                # progress toward the final value; DP objectives are dominated
                # by the noise term, so raw values look flat
                rel = (f - f[-1]) / max(f[0] - f[-1], 1e-300)
                ax.semilogy(np.maximum(rel, 1e-12), label=s)
        ax.set_title(f"Plain attack, B = {B} (class-mean init)", fontsize=9)
        ax.set_xlabel("L-BFGS-B iteration")
        ax.set_ylabel("(f - f_final) / (f_0 - f_final)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

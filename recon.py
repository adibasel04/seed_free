"""
Project 4 starter: image reconstruction from ten consecutive parameter updates.

What this file gives you
  - loading helpers for public.npz, validation/ and observations/ files
  - the softmax-regression gradient (per example, with optional per-example clipping)
  - recovery of the ten observed gradients g_t = (theta_t - theta_{t+1}) / lr
  - a sanity check that your gradient code reproduces the observed updates
  - a check of the zCDP noise formula against the stored sigma_per_step
  - three attacks: public-mean baseline, plain gradient matching, gradient matching + Gaussian prior
  - the exact batch-1 initialization (weight row / bias entry)
  - label-constrained Hungarian matching, MSE and PSNR
  - a validation runner (prints a results table, saves convergence and image plots)
  - a submission writer for observation files (key "images", shape (trials, B, 64))

Typical use
  python recon.py check     --val validation/batch1_nonprivate.npz
  python recon.py validate  --public public.npz --val validation/batch1_nonprivate.npz
  python recon.py predict   --public public.npz --obs observations/seed42/batch1_eps4.npz \
                            --out submissions/seed42_batch1_eps4.npz --factor 1.0

The attack settings (iterations, restarts, learning rate, prior factor) are arguments.
Tune them on validation files only, then freeze them before running predict.
File names above are examples; use the names in your assignment pack.
"""

import argparse
import math
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_default_dtype(torch.float64)

N_CLASSES, N_PIX = 10, 64
N_W = N_CLASSES * N_PIX  # first 640 entries are row-major W (10, 64); last 10 are b


# --------------------------------------------------------------------------- loading
def load_public(path):
    d = np.load(path)
    imgs = d["images"].astype(np.float64)
    cal = d["calibration_images"].astype(np.float64)
    scale = 16.0 if max(imgs.max(), cal.max()) > 1.0 else 1.0  # raw digits use 0..16
    return {
        "images": imgs.reshape(len(imgs), -1) / scale,
        "labels": d["labels"].astype(int),
        "cal_images": cal.reshape(len(cal), -1) / scale,
        "cal_labels": d["calibration_labels"].astype(int),
        "scale": scale,
    }


def _scalar(d, key):
    """Read a scalar that may be stored as a 0-d or 1-element array; NaN if missing."""
    if key not in d:
        return float("nan")
    v = np.asarray(d[key], dtype=np.float64).ravel()
    return float(v[0]) if v.size else float("nan")


def load_transcripts(path, scale=1.0):
    d = np.load(path)
    out = {
        "states": d["states"].astype(np.float64),            # (trials, 11, 650)
        "labels": d["labels"].astype(int),                    # (trials, B)
        "lr": _scalar(d, "lr"),
        "clip": _scalar(d, "clip"),                           # NaN = unclipped
        "epsilon_total": _scalar(d, "epsilon_total"),         # NaN = non-private
        "delta_total": _scalar(d, "delta_total"),
        "sigma": _scalar(d, "sigma_per_step"),
        "steps": int(_scalar(d, "steps")) if "steps" in d else 10,
    }
    if "originals" in d:                                      # validation files only
        orig = d["originals"].astype(np.float64).reshape(*out["labels"].shape, -1)
        out["originals"] = orig / (16.0 if orig.max() > 1.0 else 1.0)  # same 0..16 vs 0..1 check as public
    return out


def observed_grads(states, lr):
    """g_t = (theta_t - theta_{t+1}) / lr for each of the ten steps. Shape (trials, 10, 650)."""
    return (states[:, :-1, :] - states[:, 1:, :]) / lr


# --------------------------------------------------------------------------- model gradient
def per_example_grads(theta, X, y):
    """
    theta: (650,) parameters; X: (B, 64) images; y: (B,) integer labels.
    Returns (B, 650): for each example, [dL/dW flattened row-major, dL/db]
    with L = cross-entropy of softmax(W x + b).  dL/dW = (p - y) x^T,  dL/db = p - y.
    """
    W = theta[:N_W].reshape(N_CLASSES, N_PIX)
    b = theta[N_W:]
    p = torch.softmax(X @ W.T + b, dim=1)                     # (B, 10)
    err = p - torch.nn.functional.one_hot(y, N_CLASSES).to(p.dtype)
    gW = err[:, :, None] * X[:, None, :]                      # (B, 10, 64)
    return torch.cat([gW.reshape(len(X), -1), err], dim=1)


def batch_grad(theta, X, y, clip):
    """Average gradient over the batch, clipping each example to norm `clip` first (if clip is finite)."""
    g = per_example_grads(theta, X, y)
    if math.isfinite(clip):
        norms = g.norm(dim=1, keepdim=True).clamp_min(1e-12)
        g = g * torch.clamp(clip / norms, max=1.0)
    return g.mean(dim=0)


# --------------------------------------------------------------------------- DP accounting
def sigma_from_epsilon(eps_total, delta, B, C, steps=10):
    """Per-step Gaussian sigma for a total (eps, delta) budget over `steps` adaptive steps (zCDP)."""
    L = math.log(1.0 / delta)
    rho_total = (math.sqrt(L + eps_total) - math.sqrt(L)) ** 2
    Delta = 2.0 * C / B                                        # replace-one sensitivity of the clipped mean
    return Delta * math.sqrt(steps / (2.0 * rho_total))


def epsilon_from_sigma(sigma, delta, B, C, steps=10):
    Delta = 2.0 * C / B
    rho = steps * Delta ** 2 / (2.0 * sigma ** 2)
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


# --------------------------------------------------------------------------- prior + baseline
def fit_class_prior(pub, var_floor=1e-3):
    X, y = pub["images"], pub["labels"]
    mu = np.stack([X[y == k].mean(axis=0) for k in range(N_CLASSES)])
    var = np.stack([X[y == k].var(axis=0) for k in range(N_CLASSES)]) + var_floor
    return mu, var


def public_mean_attack(labels, mu):
    """Ignore all updates; return the public class-mean image for each known label."""
    return mu[labels]                                          # (trials, B, 64)


# --------------------------------------------------------------------------- attacks
def exact_init_batch1(g0):
    """
    Batch 1, no noise: row k of dL/dW equals (p_k - y_k) * x and dL/db_k equals (p_k - y_k),
    so x = dW[k] / db[k]. Clipping scales both by the same factor, so the ratio is still exact.
    Uses the class with the largest |db_k| for numerical stability.
    """
    gW = g0[:N_W].reshape(N_CLASSES, N_PIX)
    gb = g0[N_W:]
    k = int(np.argmax(np.abs(gb)))
    return np.clip(gW[k] / gb[k], 0.0, 1.0)


def _logit(x, eps=1e-4):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


def gradient_matching_attack(states, labels, lr, clip, sigma, mu=None, var=None, factor=0.0,
                             iters=2000, restarts=3, opt_lr=0.05, use_exact_init=True, seed=0):
    """
    One trial. Minimizes  sum_t ||candidate_grad_t - observed_grad_t||^2 / 2
                          + factor * sigma^2 * sum_i sum_j (x_ij - mu_{y_i, j})^2 / (2 var_{y_i, j})
    over images x in [0, 1] (parameterized as sigmoid(z)). The observed theta_t are fixed inputs.
    Returns (best_images (B, 64), loss_history of the best restart).
    """
    rng = np.random.default_rng(seed)
    B = len(labels)
    thetas = torch.tensor(states[:-1])                         # theta_0..theta_9, the points where grads were taken
    g_obs = torch.tensor(observed_grads(states[None], lr)[0])  # (10, 650)
    y = torch.tensor(labels)
    noise_free = not (math.isfinite(sigma) and sigma > 0)
    use_prior = factor > 0 and mu is not None and not noise_free
    if use_prior:
        mu_t, var_t = torch.tensor(mu[labels]), torch.tensor(var[labels])
        prior_w = factor * sigma ** 2

    best, best_loss, best_hist = None, float("inf"), []
    for r in range(restarts):
        if r == 0 and use_exact_init and B == 1 and noise_free:
            x0 = exact_init_batch1(observed_grads(states[None], lr)[0, 0])[None]
        elif r == 0 and mu is not None:
            x0 = mu[labels]                                    # start from class means
        else:
            x0 = rng.uniform(0.05, 0.95, size=(B, N_PIX))
        z = torch.tensor(_logit(x0), requires_grad=True)
        opt = torch.optim.Adam([z], lr=opt_lr)
        hist = []
        for it in range(iters):
            opt.zero_grad()
            X = torch.sigmoid(z)
            cand = torch.stack([batch_grad(thetas[t], X, y, clip) for t in range(len(thetas))])
            loss = 0.5 * ((cand - g_obs) ** 2).sum()
            if use_prior:
                loss = loss + prior_w * (((X - mu_t) ** 2) / (2 * var_t)).sum()
            loss.backward()
            opt.step()
            hist.append(loss.item())
        if hist[-1] < best_loss:
            best_loss, best_hist = hist[-1], hist
            best = torch.sigmoid(z).detach().numpy()
    return best, best_hist


def run_attack(T, method, mu=None, var=None, factor=0.0, **kw):
    """Run one method over every trial in a transcript file. Returns (images (trials, B, 64), histories)."""
    if method == "public_mean":
        return public_mean_attack(T["labels"], mu), []
    imgs, hists = [], []
    for i in range(len(T["states"])):
        x, h = gradient_matching_attack(
            T["states"][i], T["labels"][i], T["lr"], T["clip"], T["sigma"],
            mu=mu, var=var, factor=(factor if method == "prior" else 0.0), seed=i, **kw)
        imgs.append(x)
        hists.append(h)
    return np.stack(imgs), hists


# --------------------------------------------------------------------------- metrics
def aligned_mse(recon, truth, labels):
    """
    Per-image MSE after label-constrained Hungarian alignment: images with the same known
    label may be permuted inside a batch. Used for evaluation only, never inside the attack.
    Returns (trials, B) MSE values.
    """
    trials, B, _ = recon.shape
    out = np.zeros((trials, B))
    for i in range(trials):
        for lab in np.unique(labels[i]):
            idx = np.where(labels[i] == lab)[0]
            cost = ((recon[i, idx][:, None, :] - truth[i, idx][None, :, :]) ** 2).mean(axis=2)
            r, c = linear_sum_assignment(cost)
            out[i, idx[r]] = cost[r, c]
    return out


def psnr(mse):
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-12))      # pixels in [0, 1]


# --------------------------------------------------------------------------- commands
def cmd_check(args):
    pub_scale = load_public(args.public)["scale"] if args.public else 1.0
    T = load_transcripts(args.val, pub_scale)
    g = observed_grads(T["states"], T["lr"])
    B = T["labels"].shape[1]
    print(f"file: {args.val}\n  trials={len(T['states'])} B={B} lr={T['lr']} clip={T['clip']} "
          f"eps_total={T['epsilon_total']} sigma_per_step={T['sigma']}")
    if math.isfinite(T["epsilon_total"]) and math.isfinite(T["clip"]):
        s = sigma_from_epsilon(T["epsilon_total"], T["delta_total"], B, T["clip"], T["steps"])
        print(f"  sigma from formula = {s:.6f}  (stored {T['sigma']:.6f})")
        print(f"  epsilon back from stored sigma = "
              f"{epsilon_from_sigma(T['sigma'], T['delta_total'], B, T['clip'], T['steps']):.4f}")
    if "originals" not in T:
        print("  no originals in this file (observation file): skipping gradient check")
        return
    errs = []
    for i in range(len(T["states"])):
        X = torch.tensor(T["originals"][i])
        y = torch.tensor(T["labels"][i])
        for t in range(T["steps"]):
            true_g = batch_grad(torch.tensor(T["states"][i, t]), X, y, T["clip"]).numpy()
            errs.append(np.linalg.norm(true_g - g[i, t]) / max(np.linalg.norm(g[i, t]), 1e-12))
    errs = np.array(errs)
    print(f"  relative gradient error (true vs observed): median={np.median(errs):.2e} max={errs.max():.2e}")
    if not math.isfinite(T["sigma"]) or T["sigma"] == 0:
        print("  OK" if errs.max() < 1e-6 else "  WARNING: non-private file should match almost exactly; "
              "check reshaping, pixel scale, sign or clipping")
    else:
        print("  (DP file: a nonzero error is expected because of the added noise)")


def _save_plots(prefix, recons, truth, labels, hists):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if hists:
        plt.figure(figsize=(6, 3.5))
        for name, hs in hists.items():
            if hs:
                plt.semilogy(np.mean([np.array(h) for h in hs], axis=0), label=name)
        plt.xlabel("iteration"); plt.ylabel("attack loss (mean over trials)"); plt.legend(); plt.tight_layout()
        plt.savefig(prefix + "_convergence.png", dpi=150); plt.close()
    n = min(6, truth.shape[0])
    rows = ["truth"] + list(recons)
    fig, axes = plt.subplots(len(rows), n, figsize=(1.4 * n, 1.5 * len(rows)), squeeze=False)
    for c in range(n):
        for r, name in enumerate(rows):
            img = truth[c, 0] if name == "truth" else recons[name][c, 0]
            axes[r, c].imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(name, fontsize=8)
        axes[0, c].set_title(f"label {labels[c, 0]}", fontsize=8)
    plt.tight_layout(); plt.savefig(prefix + "_images.png", dpi=150); plt.close()


def cmd_validate(args):
    pub = load_public(args.public)
    mu, var = fit_class_prior(pub)
    T = load_transcripts(args.val, pub["scale"])
    assert "originals" in T, "validate needs a validation file with public originals"
    kw = dict(iters=args.iters, restarts=args.restarts, opt_lr=args.opt_lr)
    recons, hists = {}, {}
    for method in args.methods.split(","):
        recons[method], hists[method] = run_attack(T, method, mu, var, factor=args.factor, **kw)
    print(f"\n{os.path.basename(args.val)}   (B={T['labels'].shape[1]}, eps={T['epsilon_total']}, "
          f"clip={T['clip']}, sigma={T['sigma']})")
    print(f"{'method':<12}{'MSE':>10}{'PSNR (dB)':>12}")
    for m, R in recons.items():
        mse = aligned_mse(R, T["originals"], T["labels"])
        print(f"{m:<12}{mse.mean():>10.4f}{psnr(mse).mean():>12.2f}")
    prefix = os.path.splitext(os.path.basename(args.val))[0]
    os.makedirs(args.plots, exist_ok=True)
    _save_plots(os.path.join(args.plots, prefix), recons, T["originals"], T["labels"], hists)
    print(f"plots saved under {args.plots}/")


def cmd_predict(args):
    pub = load_public(args.public)
    mu, var = fit_class_prior(pub)
    T = load_transcripts(args.obs, pub["scale"])
    imgs, _ = run_attack(T, args.method, mu, var, factor=args.factor,
                         iters=args.iters, restarts=args.restarts, opt_lr=args.opt_lr)
    imgs = np.clip(np.nan_to_num(imgs, nan=0.5), 0.0, 1.0)
    assert imgs.shape == (*T["labels"].shape, N_PIX)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, images=imgs)                            # ONLY the key "images"
    print(f"saved {args.out}  shape={imgs.shape}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "validate", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--public", default="public.npz")
        p.add_argument("--iters", type=int, default=2000)
        p.add_argument("--restarts", type=int, default=3)
        p.add_argument("--opt_lr", type=float, default=0.05)
        p.add_argument("--factor", type=float, default=1.0, help="prior strength (tune on validation)")
        if name in ("check", "validate"):
            p.add_argument("--val", required=True)
        if name == "validate":
            p.add_argument("--methods", default="public_mean,plain,prior")
            p.add_argument("--plots", default="plots")
        if name == "predict":
            p.add_argument("--obs", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--method", default="prior", choices=["public_mean", "plain", "prior"])
    args = ap.parse_args()
    {"check": cmd_check, "validate": cmd_validate, "predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    main()

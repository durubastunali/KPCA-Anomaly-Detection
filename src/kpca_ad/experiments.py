"""Experiments of Sect. 5 of Chapel & Friguet (2014).

* ``run_toy``        Sect. 5.1 / Fig. 1  - distribution of the p-values on banana
* ``run_train_size`` Sect. 5.1 / Fig. 2 + Table 3 - sensitivity to the training-set size
* ``run_benchmark``  Sect. 5.2 / Tables 4, 5, 6 + Fig. 3 - comparison with k-LPE and one-class SVM
"""

import csv
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from . import paper_results as paper
from .baselines import knn_profiles, ocsvm_roc_auc
from .datasets import TRAIN_SIZES, load, load_banana
from .detector import KPCAAnomalyDetector, empirical_p_values, kpca_grid
from .kernels import GAMMA_QUANTILES, gammas_from_quantiles, rbf_kernel
from .metrics import auc_from_p_values, type_errors

# Table 1
LAMBDAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 0.0)
KS = (2, 4, 6, 8, 10, 12)
NUS = tuple(np.round(np.arange(1, 101) / 100, 2))
ALPHAS = (0.02, 0.05, 0.20)

# Sect. 5.1: "median values of the indices" of the gamma and lambda ranges.
TOY_GAMMA_QUANTILE = GAMMA_QUANTILES[len(GAMMA_QUANTILES) // 2]  # 0.5
TOY_LAMBDA = LAMBDAS[(len(LAMBDAS) - 1) // 2]  # 1e-5
FIG3_LAMBDA = 1e-4


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# --------------------------------------------------------------------------- toy example
def _toy_split(ds, n_train, n_test_nominal, n_anomalies, rng):
    nominal = np.flatnonzero(ds.y == 0)
    perm = rng.permutation(nominal)
    X_train = ds.X[perm[:n_train]]
    X_nom = ds.X[perm[n_train:n_train + n_test_nominal]]
    X_anom = rng.uniform(0.0, 1.0, size=(n_anomalies, ds.X.shape[1]))
    return X_train, X_nom, X_anom


def run_toy(out_dir, seed=0):
    """Fig. 1: n = 500 nominal banana points, 1000 nominal + 1000 uniform test points."""
    out_dir = Path(out_dir)
    ds = load_banana()
    rng = np.random.default_rng(seed)
    X_train, X_nom, X_anom = _toy_split(ds, 500, 1000, 1000, rng)
    det = KPCAAnomalyDetector(gamma_quantile=TOY_GAMMA_QUANTILE, lam=TOY_LAMBDA).fit(X_train)
    p_nom, p_anom = det.p_values(X_nom), det.p_values(X_anom)
    p = np.concatenate([p_nom, p_anom])
    y = np.r_[np.zeros(len(p_nom)), np.ones(len(p_anom))]
    t1, t2 = type_errors(p, y, (0.05,))
    summary = {
        "gamma": det.gamma_,
        "lambda": TOY_LAMBDA,
        "auc": auc_from_p_values(p, y),
        "type1@0.05": float(t1[0]),
        "type2@0.05": float(t2[0]),
    }

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(X_train[:, 0], X_train[:, 1], s=8, c="k")
    ax[0].set(xlim=(0, 1), ylim=(0, 1), title="(a) n = 500 nominal training points")
    bins = np.linspace(0, 1, 41)
    ax[1].hist(p_anom, bins=bins, density=True, color="gray", alpha=0.6, label="uniform anomalies")
    ax[1].hist(p_nom, bins=bins, density=True, histtype="step", color="red", lw=2, label="nominal test points")
    ax[1].axhline(1.0, color="k", lw=1)
    ax[1].axvline(0.05, color="k", lw=1, ls="--")
    ax[1].set(xlabel="score values (p-values)", ylabel="empirical density", title="(b) p-value distribution")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_toy_pvalues.png", dpi=150)
    plt.close(fig)
    return summary


def _train_size_rep(ds, n, rep_seed, alphas):
    rng = np.random.default_rng(rep_seed)
    X_train, X_nom, X_anom = _toy_split(ds, n, 1000, 1000, rng)
    det = KPCAAnomalyDetector(gamma_quantile=TOY_GAMMA_QUANTILE, lam=TOY_LAMBDA).fit(X_train)
    p = np.concatenate([det.p_values(X_nom), det.p_values(X_anom)])
    y = np.r_[np.zeros(len(X_nom)), np.ones(len(X_anom))]
    t1, t2 = type_errors(p, y, alphas)
    return auc_from_p_values(p, y), t1, t2


def run_train_size(out_dir, reps=100, seed=0, n_jobs=1,
                   sizes=(50, 100, 200, 300, 500, 700, 900), alphas=(0.2, 0.1, 0.05, 0.02, 0.01)):
    """Fig. 2 and Table 3."""
    out_dir = Path(out_dir)
    ds = load_banana()
    rows = []
    for n in sizes:
        res = Parallel(n_jobs=n_jobs)(
            delayed(_train_size_rep)(ds, n, seed + 1000 * n + r, alphas) for r in range(reps))
        aucs = np.array([r[0] for r in res])
        t1 = np.mean([r[1] for r in res], 0)
        t2 = np.mean([r[2] for r in res], 0)
        rows.append({"n": n, "auc": aucs.mean(), "type1": t1, "type2": t2})

    with open(out_dir / "table3_train_size.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "auc_ours", "auc_paper"]
                   + [f"type1@{a}" for a in alphas] + [f"type2@{a}" for a in alphas])
        for r in rows:
            w.writerow([r["n"], f"{100 * r['auc']:.2f}", paper.TRAIN_SIZE_AUC.get(r["n"], "")]
                       + [f"{100 * v:.2f}" for v in r["type1"]] + [f"{100 * v:.2f}" for v in r["type2"]])

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ns = [r["n"] for r in rows]
    for i, a in enumerate(alphas):
        ax[0].plot(ns, [r["type1"][i] for r in rows], marker="o", label=f"alpha={a}")
        ax[0].axhline(a, color="gray", lw=0.5, ls=":")
        ax[1].plot(ns, [r["type2"][i] for r in rows], marker="o", label=f"alpha={a}")
    ax[0].set(xlabel="Training set size", ylabel="type-I error", title="(a) type-I error")
    ax[1].set(xlabel="Training set size", ylabel="type-II error", title="(b) type-II error")
    for a_ in ax:
        a_.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_train_size.png", dpi=150)
    plt.close(fig)
    return rows


# --------------------------------------------------------------------------- benchmarks
def _split(y, n, rng):
    nominal = np.flatnonzero(y == 0)
    train = rng.choice(nominal, size=n, replace=False)
    test = np.concatenate([np.setdiff1d(nominal, train), np.flatnonzero(y == 1)])
    return train, test


def _metrics(p, y, alphas):
    t1, t2 = type_errors(p, y, alphas)
    return np.concatenate([[auc_from_p_values(p, y)], t1, t2])


def benchmark_rep(X, y, n, rep_seed, alphas=ALPHAS, nus=NUS, with_ocsvm=True):
    """One repetition: random training set of n nominal points, all other points for testing.

    Returns {(method, *param_indices): [auc, type1@alphas..., type2@alphas...]}.
    """
    rng = np.random.default_rng(rep_seed)
    tr, te = _split(y, n, rng)
    X_train, X_test, y_test = X[tr], X[te], y[te]
    gammas = gammas_from_quantiles(X_train)
    out = {}
    for gi, li, null, test in kpca_grid(X_train, X_test, gammas, LAMBDAS):
        out[("our", gi, li)] = _metrics(empirical_p_values(test, null), y_test, alphas)
    for k, (null, test) in knn_profiles(X_train, X_test, KS).items():
        out[("k-lpe", k)] = _metrics(empirical_p_values(test, null), y_test, alphas)
    if with_ocsvm:
        nan = np.full(2 * len(alphas), np.nan)
        for gi, g in enumerate(gammas):
            auc = ocsvm_roc_auc(rbf_kernel(X_train, X_train, g), rbf_kernel(X_test, X_train, g), y_test, nus)
            out[("oc-svm", gi)] = np.concatenate([[auc], nan])
    return out


def _param_label(key):
    method = key[0]
    if method == "our":
        return f"gamma=1/q{GAMMA_QUANTILES[key[1]]},lambda={LAMBDAS[key[2]]:g}"
    if method == "k-lpe":
        return f"k={key[1]}"
    return f"gamma=1/q{GAMMA_QUANTILES[key[1]]}"


def run_benchmark(out_dir, datasets=None, reps=100, seed=0, n_jobs=1, nus=NUS, with_ocsvm=True, log=print):
    """Tables 4-6 (supervised setting: best parameters chosen by averaged AUC) and Fig. 3."""
    out_dir = Path(out_dir)
    datasets = datasets or list(TRAIN_SIZES)
    methods = ("our", "k-lpe", "oc-svm") if with_ocsvm else ("our", "k-lpe")
    grid_rows, best = [], {}
    for name in datasets:
        ds = load(name)
        log(f"[{name}] X={ds.X.shape}, nominal={ds.n_nominal}, anomalies={ds.n_anomaly}")
        for n in TRAIN_SIZES[name]:
            t0 = time.time()
            res = Parallel(n_jobs=n_jobs)(
                delayed(benchmark_rep)(ds.X, ds.y, n, seed + r, ALPHAS, nus, with_ocsvm) for r in range(reps))
            mean = {k: np.mean([r[k] for r in res], axis=0) for k in res[0]}
            for k, v in mean.items():
                grid_rows.append([name, n, k[0], _param_label(k), *k[1:]] + list(v))
            for m in methods:
                keys = [k for k in mean if k[0] == m]
                kbest = max(keys, key=lambda k: mean[k][0])
                best[(name, n, m)] = (kbest, mean[kbest])
            log(f"  n={n:4d} ({time.time() - t0:6.1f}s) " + "  ".join(
                f"{m}: AUC={100 * best[(name, n, m)][1][0]:.2f}" for m in methods))

    _write_grid(out_dir / "benchmark_grid.csv", grid_rows)
    report = _write_tables(out_dir / "tables_4_5_6.md", best, datasets, methods, reps)
    _plot_fig3(out_dir / "fig3_auc_vs_gamma.png", grid_rows, datasets)
    return best, report


def _write_grid(path, rows):
    a = [f"{x:g}" for x in ALPHAS]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "n", "method", "params", "idx1", "idx2", "auc"]
                   + [f"type1@{x}" for x in a] + [f"type2@{x}" for x in a])
        for r in rows:
            idx = list(r[4:-(1 + 2 * len(ALPHAS))])
            idx += [""] * (2 - len(idx))
            w.writerow(r[:4] + idx + [f"{v:.6f}" for v in r[-(1 + 2 * len(ALPHAS)):]])


def _fmt(x):
    return "-" if x is None or np.isnan(x) else f"{x:.2f}"


def _write_tables(path, best, datasets, methods, reps):
    L = [f"# Reproduction of Tables 4-6 (averaged over {reps} repetitions)", "",
         "Values are percentages; `paper` columns are the numbers reported by Chapel & Friguet (2014).", "",
         "## Table 4 - averaged AUC (%)", ""]
    head = "| Dataset | n | " + " | ".join(f"{m} | {m} (paper)" for m in methods) + " |"
    L += [head, "|" + "---|" * (2 + 2 * len(methods))]
    for d in datasets:
        for n in TRAIN_SIZES[d]:
            cells = []
            for i, m in enumerate(methods):
                cells += [_fmt(100 * best[(d, n, m)][1][0]), _fmt(paper.AUC[d][n][i])]
            L.append(f"| {d} | {n} | " + " | ".join(cells) + " |")
    na = len(ALPHAS)
    for title, offset, ref in (("Table 5 - averaged type-I error (%)", 1, paper.TYPE1),
                               ("Table 6 - averaged type-II error (%)", 1 + na, paper.TYPE2)):
        L += ["", f"## {title}", "",
              "| Dataset | alpha | n | our | our (paper) | k-lpe | k-lpe (paper) |", "|---|---|---|---|---|---|---|"]
        for d in datasets:
            for ai, a in enumerate(ALPHAS):
                for n in TRAIN_SIZES[d]:
                    o = 100 * best[(d, n, "our")][1][offset + ai]
                    k = 100 * best[(d, n, "k-lpe")][1][offset + ai]
                    po, pk = ref[d][n][ai]
                    L.append(f"| {d} | {a:.0%} | {n} | {_fmt(o)} | {_fmt(po)} | {_fmt(k)} | {_fmt(pk)} |")
    L += ["", "## Selected parameters (best averaged AUC)", "", "| Dataset | n | method | parameters |",
          "|---|---|---|---|"]
    for d in datasets:
        for n in TRAIN_SIZES[d]:
            for m in methods:
                L.append(f"| {d} | {n} | {m} | {_param_label(best[(d, n, m)][0])} |")
    text = "\n".join(L) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def _plot_fig3(path, grid_rows, datasets, n=100):
    """Fig. 3: AUC of the proposed method along the gamma indices, lambda = 1e-4."""
    li = LAMBDAS.index(FIG3_LAMBDA)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d in datasets:
        pts = sorted((r[4], r[6]) for r in grid_rows
                     if r[0] == d and r[1] == n and r[2] == "our" and r[5] == li)
        if pts:
            ax.plot([p[0] + 1 for p in pts], [p[1] for p in pts], marker="o", label=d)
    ax.set(xlabel="gamma index (quantile 0.01 ... 0.99)", ylabel="AUC",
           title=f"AUC vs gamma (lambda = {FIG3_LAMBDA:g}, n = {n})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

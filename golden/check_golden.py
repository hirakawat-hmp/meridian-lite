"""正解データだけを使い、本家も JAX も使わずに対数密度を計算し直す。

合えば、Rust で必要な入力がそろっていて、数式、事前分布、変数変換の理解も正しいと言える。
"""
import math
import pathlib
import sys

import numpy as np

LOG_2PI = math.log(2 * math.pi)


def normal(x, loc, scale):
    return -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * LOG_2PI


def half_normal(x, scale):
    return normal(x, 0, scale) + math.log(2)


def cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def softplus(u):  # 値、log|ヤコビアン|
    return np.logaddexp(0, u), -np.logaddexp(0, -u)


def exp(u):
    return np.exp(u), u


def interval(lo, hi):
    def f(u):
        ls, lc = -np.logaddexp(0, -u), -np.logaddexp(0, u)
        return lo + (hi - lo) * np.exp(ls), math.log(hi - lo) + ls + lc
    return f


def identity(u):
    return u, np.zeros_like(u)


EC_NORM = math.log(cdf((10 - 0.8) / 0.8) - cdf((0.1 - 0.8) / 0.8))
PRIORS = {  # 変換、事前分布の対数密度
    "knot_values": (identity, lambda v: normal(v, 0, 5)),
    "sigma": (softplus, lambda v: half_normal(v, 5)),
    "tau_g_excl_baseline": (identity, lambda v: normal(v, 0, 5)),
    "alpha_m": (interval(0, 1), lambda v: 0 * v),
    "ec_m": (interval(0.1, 10), lambda v: normal(v, 0.8, 0.8) - EC_NORM),
    "eta_m": (softplus, lambda v: half_normal(v, 1)),
    "beta_gm_dev": (identity, lambda v: normal(v, 0, 1)),
    "roi_m": (exp, lambda v: normal(np.log(v), 0.2, 0.9) - np.log(v)),
    "beta_m": (softplus, lambda v: half_normal(v, 5)),
    "gamma_c": (identity, lambda v: normal(v, 0, 5)),
    "xi_c": (softplus, lambda v: half_normal(v, 5)),
    "gamma_gc_dev": (identity, lambda v: normal(v, 0, 1)),
}


def logp(z, x):
    media, kpi, controls = z["in_media_scaled"], z["in_kpi_scaled"], z["in_controls_scaled"]
    n_geos, n_times = kpi.shape
    p, total, at = {}, 0.0, 0
    for name, size in zip(z["param_names"], z["param_sizes"]):
        if size == 0:
            continue
        transform, prior = PRIORS[str(name)]
        p[name], jac = transform(x[at:at + size])
        total += prior(p[name]).sum() + jac.sum()
        at += size
    lag = int(z["in_max_lag"])
    w = p["alpha_m"][None, :] ** np.arange(lag + 1)[:, None]
    padded = np.concatenate([np.zeros((n_geos, lag, media.shape[2])), media], axis=1)
    a = sum(w[l] * padded[:, lag - l: padded.shape[1] - l] for l in range(lag + 1))[:, -n_times:] / w.sum(0)
    h = a / (a + p["ec_m"])
    dev = p["beta_gm_dev"].reshape(n_geos, -1)
    if "roi_m" in p:
        m = z["in_kpi_stdev"] * z["in_population"][:, None] * np.einsum("gtm,gt->gm", h, z["in_revenue_per_kpi"])
        beta = (np.log(p["roi_m"] * z["in_media_prior_denominator"])
                - np.log((m * np.exp(p["eta_m"] * dev)).sum(0)))
    else:
        beta = p["beta_m"]
    beta_g = np.exp(beta + p["eta_m"] * dev)
    gamma_g = p["gamma_c"] + p["xi_c"] * p["gamma_gc_dev"].reshape(n_geos, -1)
    tau = np.insert(p["tau_g_excl_baseline"], int(z["in_baseline_geo_idx"]), 0)
    mu = p["knot_values"] @ z["in_knot_weights"]
    pred = tau[:, None] + mu + np.einsum("gtm,gm->gt", h, beta_g) + np.einsum("gtc,gc->gt", controls, gamma_g)
    return total + normal(kpi, pred, p["sigma"][0]).sum(), h


failed = False
for case in ["roi", "coef", "roi_small", "coef_small"]:
    z = dict(np.load(pathlib.Path(__file__).parent / "out" / f"{case}.npz"))
    err = herr = 0
    for i, x in enumerate(z["x"]):
        value, h = logp(z, x)
        err = max(err, abs(value - z["logp"][i]) / abs(z["logp"][i]))
        herr = max(herr, np.abs(h - z["media_transformed"][i]).max())
    failed |= not (err < 1e-10 and herr < 1e-10)
    print(f"{case}: 対数密度の相対誤差 {err:.1e}  Adstock+Hill の最大差 {herr:.1e}")
sys.exit(failed)

"""正解データだけを使い、本家も JAX も使わずに対数密度を計算し直す。

合えば、Rust で必要な入力がそろっていて、数式、事前分布、変数変換の理解も正しいと言える。
"""
import math
import pathlib
import sys

import numpy as np

LOG_2PI = math.log(2 * math.pi)
OUT = pathlib.Path(__file__).parent / "out"
# (入力の名前, パラメータの接尾辞)。並びは本家と同じ
KINDS = [("media", "m"), ("rf", "rf"), ("om", "om"), ("orf", "orf")]


def normal(x, loc, scale):
    return -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * LOG_2PI


def half_normal(x, scale):
    return normal(x, 0, scale) + math.log(2)


def log_normal(x, loc, scale):
    return normal(np.log(x), loc, scale) - np.log(x)


def truncated_normal(loc, scale, lo, hi):
    cdf = lambda v: 0.5 * math.erfc((loc - v) / (scale * math.sqrt(2)))
    norm = math.log(cdf(hi) - cdf(lo))
    return lambda v: normal(v, loc, scale) - norm


def softplus(u):  # 値、log|ヤコビアン|
    return np.logaddexp(0, u), -np.logaddexp(0, -u)


def exp(u):
    return np.exp(u), u


def shifted_exp(u):
    return 0.1 + np.exp(u), u


def interval(lo, hi):
    def f(u):
        ls, lc = -np.logaddexp(0, -u), -np.logaddexp(0, u)
        return lo + (hi - lo) * np.exp(ls), math.log(hi - lo) + ls + lc
    return f


def identity(u):
    return u, np.zeros_like(u)


def priors(z):
    """パラメータ名 -> (変換, 事前分布の対数密度)"""
    standard = (identity, lambda v: normal(v, 0, 1))
    wide = (identity, lambda v: normal(v, 0, 5))
    half = lambda scale: (softplus, lambda v: half_normal(v, scale))
    out = {
        "knot_values": wide, "tau_g_excl_baseline": wide, "sigma": half(5),
        "gamma_c": wide, "gamma_n": wide, "xi_c": half(5), "xi_n": half(5),
        "gamma_gc_dev": standard, "gamma_gn_dev": standard,
        "contribution_n": (interval(-1, 1), truncated_normal(0, 0.1, -1, 1)),
    }
    for kind, s in KINDS:
        loc, scale = z.get(f"in_{kind}_roi_prior", (0.2, 0.9))
        rf = s in ("rf", "orf")
        out |= {
            f"alpha_{s}": (interval(0, 1), lambda v: 0 * v),
            f"ec_{s}": (shifted_exp, lambda v: log_normal(v - 0.1, 0.7, 0.4)) if rf
            else (interval(0.1, 10), truncated_normal(0.8, 0.8, 0.1, 10)),
            f"eta_{s}": half(1),
            f"slope_{s}": (exp, lambda v: log_normal(v, 0.7, 0.4)),
            f"beta_g{s}_dev": standard,
            f"roi_{s}": (exp, lambda v, loc=loc, scale=scale: log_normal(v, loc, scale)),
            # Beta(1, 99)
            f"contribution_{s}": (interval(0, 1), lambda v: math.log(99) + 98 * np.log1p(-v)),
            f"beta_{s}": half(5),
        }
    return out


def logp(z, x):
    kpi = z["in_kpi_scaled"]
    n_geos, n_times = kpi.shape
    national = n_geos == 1
    table = priors(z)
    p, total, at = {}, 0.0, 0
    for name, size in zip(z["param_names"], z["param_sizes"]):
        name = str(name)
        if size == 0:  # 固定値。傾きは 1、ほか(全国モデルの eta と xi、空の tau)は 0
            shape = z[f"latent_{name}"].shape[1:]
            p[name] = np.full(shape, 1.0 if name.startswith("slope") else 0.0)
            continue
        transform, prior = table[name]
        p[name], jac = transform(x[at:at + size])
        total += prior(p[name]).sum() + jac.sum()
        at += size
    assert at == len(x)
    lag = int(z["in_max_lag"])
    outcome = z["in_kpi_stdev"] * z["in_population"][:, None] * z.get("in_revenue_per_kpi", np.ones_like(kpi))
    tau = np.insert(p["tau_g_excl_baseline"], int(z["in_baseline_geo_idx"]), 0)
    pred = tau[:, None] + p["knot_values"] @ z["in_knot_weights"]

    def adstock(values, alpha):
        w = alpha[None, :] ** np.arange(lag + 1)[:, None]
        padded = np.concatenate([np.zeros((n_geos, lag, values.shape[2])), values], axis=1)
        a = sum(w[k] * padded[:, lag - k: padded.shape[1] - k] for k in range(lag + 1))
        return a[:, -n_times:] / w.sum(0)

    transformed = {}
    for kind, s in KINDS:
        if f"in_{kind}_scaled" not in z:
            continue
        values = z[f"in_{kind}_scaled"]
        n = values.shape[2]
        hill = z.get(f"in_{kind}_hill", np.ones(n, bool))
        ec, slope = p[f"ec_{s}"], p[f"slope_{s}"]
        curve = lambda v: v**slope / (v**slope + ec**slope)
        if f"in_{kind}_frequency" in z:
            frequency = z[f"in_{kind}_frequency"]
            h = adstock(values * np.where(hill, curve(frequency), frequency), p[f"alpha_{s}"])
        else:
            a = adstock(values, p[f"alpha_{s}"])
            h = np.where(hill, curve(a), a)
        transformed[kind] = h

        dev = p[f"beta_g{s}_dev"].reshape(n_geos, n)
        random = p[f"eta_{s}"] * dev
        treatment = next((k for k in ("roi", "contribution") if f"{k}_{s}" in p), None)
        if treatment:
            name = "media_prior_denominator" if kind == "media" else f"{kind}_prior_denominator"
            incremental = p[f"{treatment}_{s}"] * z[f"in_{name}"]
            per_geo = np.einsum("gtm,gt->gm", h, outcome)
            if national:
                beta = (incremental - (per_geo * random).sum(0)) / per_geo.sum(0)
            else:
                beta = np.log(incremental) - np.log((per_geo * np.exp(random)).sum(0))
        else:
            beta = p[f"beta_{s}"]
        beta_g = beta + random if national else np.exp(beta + random)
        pred = pred + np.einsum("gtm,gm->gt", h, beta_g)

    if "in_controls_scaled" in z:
        gamma_g = p["gamma_c"] + p["xi_c"] * p["gamma_gc_dev"].reshape(n_geos, -1)
        pred = pred + np.einsum("gtc,gc->gt", z["in_controls_scaled"], gamma_g)
    if "in_non_media_normalized" in z:
        values = z["in_non_media_normalized"]
        random = p["xi_n"] * p["gamma_gn_dev"].reshape(n_geos, -1)
        if "contribution_n" in p:
            per_geo = np.einsum("gtn,gt->gn", values - z["in_non_media_baseline"], outcome)
            mean = (p["contribution_n"] * z["in_total_outcome"] - (per_geo * random).sum(0)) / per_geo.sum(0)
        else:
            mean = p["gamma_n"]
        pred = pred + np.einsum("gtn,gn->gt", values, mean + random)
    return total + normal(kpi, pred, p["sigma"].ravel()[0]).sum(), transformed


def main():
    # prep_ は前処理の端の条件で、ここで扱わない事前分布を含む
    cases = sorted(
        path.stem for path in OUT.glob("*.npz")
        if "logp" in np.load(path) and not path.stem.startswith("prep_"))
    assert {"roi", "coef", "roi_small", "coef_small", "all_geo", "all_nat"} <= set(cases), cases
    failed = False
    for case in cases:
        z = dict(np.load(OUT / f"{case}.npz"))
        err = herr = 0.0
        for i, x in enumerate(z["x"]):
            value, transformed = logp(z, x)
            err = max(err, abs(value - z["logp"][i]) / abs(z["logp"][i]))
            for kind, h in transformed.items():
                # 線形(Hill なし)の値は 1 を超えるので、大きさで割る
                want = z[f"{kind}_transformed"][i]
                herr = max(herr, (np.abs(h - want) / np.maximum(1, np.abs(want))).max())
        failed |= not (err < 1e-10 and herr < 1e-10)
        print(f"{case}: 対数密度の相対誤差 {err:.1e}  変換後の値の最大差 {herr:.1e}")
    sys.exit(failed)


main()

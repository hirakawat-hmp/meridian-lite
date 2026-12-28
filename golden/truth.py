"""本家の勾配が桁落ちしている成分を、60桁の十進数で計算し直す。

`tests/golden_model.rs` と `tests/golden_prepare.rs` は、ここに並べた成分だけ本家でなくこの値と比べる
(基準は同じ 1e-8)。どれも裾の点で、大きな値どうしの引き算になる。先に `export.py` で書き出す。
"""
import pathlib
from decimal import Decimal as D, getcontext

import numpy as np

getcontext().prec = 60
OUT = pathlib.Path(__file__).parent / "out"
# (ケース, 点, x の成分)
CASES = [
    ("non_media_geo", 8, 64), ("mixed_geo", 8, 79), ("prep_total", 8, 59),
    ("prep_custom", 9, 73), ("prep_custom", 9, 79),
    ("prep_custom_kpi", 9, 73), ("prep_custom_kpi", 9, 79),
]
KINDS = [("media", "m"), ("rf", "rf"), ("om", "om"), ("orf", "orf")]
dec = np.vectorize(lambda v: D(float(v)), otypes=[object])


def truth(case, i, j):
    z = np.load(OUT / f"{case}.npz")
    at = 0
    for name, size in zip(z["param_names"], z["param_sizes"]):
        if at <= j < at + size:
            param, index = str(name), j - at
            break
        at += size
    latent = {k[7:]: np.array(dec(z[k][i]), object) for k in z.files if k.startswith("latent_")}
    kpi = dec(z["in_kpi_scaled"])
    n_geos, n_times = kpi.shape
    weights, population = dec(z["in_knot_weights"]), dec(z["in_population"])
    # revenue_per_kpi がなければ 1
    revenue = dec(z["in_revenue_per_kpi"] if "in_revenue_per_kpi" in z.files else np.ones(kpi.shape))
    stdev = D(float(z["in_kpi_stdev"]))
    outcome = revenue * population[:, None] * stdev
    lag = int(z["in_max_lag"])

    def transform(kind, s):
        x = dec(z[f"in_{kind}_scaled"])
        lead, n = x.shape[1] - n_times, x.shape[2]
        rf = f"in_{kind}_frequency" in z.files
        frequency = dec(z[f"in_{kind}_frequency"]) if rf else None
        out = np.empty((n_geos, n_times, n), object)
        for m in range(n):
            alpha, ec, slope = (latent[f"{k}_{s}"][m] for k in ("alpha", "ec", "slope"))
            hill = bool(z[f"in_{kind}_hill"][m])

            def curve(v):
                return D(0) if v == 0 else 1 / (1 + (-slope * (v.ln() - ec.ln())).exp())

            w = [alpha**k for k in range(lag + 1)]
            for g in range(n_geos):
                series = [
                    x[g, t, m] * (curve(frequency[g, t, m]) if hill else frequency[g, t, m])
                    if rf else x[g, t, m]
                    for t in range(x.shape[1])
                ]
                for t in range(n_times):
                    v = sum((w[k] * series[lead + t - k] for k in range(lag + 1) if lead + t >= k), D(0)) / sum(w)
                    out[g, t, m] = curve(v) if hill and not rf else v
        return out

    present = [(kind, s) for kind, s in KINDS if f"in_{kind}_scaled" in z.files]

    def loglik():
        tau = list(latent["tau_g_excl_baseline"])
        tau.insert(int(z["in_baseline_geo_idx"]), D(0))
        mu = latent["knot_values"] @ weights
        pred = np.array([[tau[g] + mu[t] for t in range(n_times)] for g in range(n_geos)], object)
        for kind, s in present:
            h = transform(kind, s)
            for m in range(h.shape[2]):
                random = latent[f"eta_{s}"][m] * latent[f"beta_g{s}_dev"][:, m]
                e = np.array([v.exp() for v in random], object)
                treatment = next((k for k in ("roi", "contribution") if f"{k}_{s}" in latent), None)
                if treatment:
                    name = "media_prior_denominator" if kind == "media" else f"{kind}_prior_denominator"
                    total = latent[f"{treatment}_{s}"][m] * D(float(z[f"in_{name}"][m]))
                    mean = total.ln() - ((outcome * h[:, :, m]).sum(1) @ e).ln()
                else:
                    mean = latent[f"beta_{s}"][m]
                pred += (e * mean.exp())[:, None] * h[:, :, m]
        controls = dec(z["in_controls_scaled"])
        for c in range(controls.shape[2]):
            gamma = latent["gamma_c"][c] + latent["xi_c"][c] * latent["gamma_gc_dev"][:, c]
            pred += gamma[:, None] * controls[:, :, c]
        if "in_non_media_normalized" in z.files:
            values, baseline = dec(z["in_non_media_normalized"]), dec(z["in_non_media_baseline"])
            for n in range(values.shape[2]):
                random = latent["xi_n"][n] * latent["gamma_gn_dev"][:, n]
                if "contribution_n" in latent:
                    per_geo = (outcome * (values[:, :, n] - baseline[n])).sum(1)
                    total = latent["contribution_n"][n] * D(float(z["in_total_outcome"]))
                    mean = (total - per_geo @ random) / per_geo.sum()
                else:
                    mean = latent["gamma_n"][n]
                pred += (mean + random)[:, None] * values[:, :, n]
        return -sum((v * v for v in ((kpi - pred) / np.ravel(latent["sigma"])[0]).ravel()), D(0)) / 2

    value = latent[param].ravel()[index]
    flat = latent[param].copy()
    step = D("1e-22")
    side = []
    for sign in (1, -1):
        latent[param] = flat.copy()
        latent[param].flat[index] = value + sign * step
        side.append(loglik())
    likelihood = (side[0] - side[1]) / (2 * step)
    if param.endswith("_dev"):
        return likelihood - value
    if param == "eta_om":
        # eta = softplus(u) で、事前分布は HalfNormal(1)
        u = D(float(z["x"][i][j]))
        slope = 1 / (1 + (-u).exp())
        return (likelihood - value) * slope + (1 - slope)
    if param == "ec_rf":
        # ec = 0.1 + exp(u) で、u の事前分布は Normal(0.7, 0.4)
        u = D(float(z["x"][i][j]))
        return likelihood * u.exp() - (u - D(0.7)) / D(0.4) ** 2
    raise NotImplementedError(param)


for case, i, j in CASES:
    value = truth(case, i, j)
    stock = float(np.load(OUT / f"{case}.npz")["grad"][i][j])
    error = abs(stock - float(value)) / max(abs(float(value)), 1)
    print(f"{case} 点{i} 成分{j}: {float(value)!r}(本家 {stock!r}、相対誤差 {error:.1e})")

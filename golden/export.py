"""本家の対数密度、勾配、途中の値を f64 の npz に書き出す。

点 x は、NUTS が動く変換後(制約なし)の空間のベクトル。並び順は param_names、
各パラメータの大きさは param_sizes にある。

引数はケース名。引数なしなら、全部のケースを別々のプロセスで並列に書き出す。
"""
import pathlib
import subprocess
import sys

import jax
import numpy as np
from common import ALL_TYPES, TYPE_CASES, build_model
from meridian import backend
from meridian.model import posterior_sampler, prior_distribution

CASES = {
    "roi": dict(prior_type="roi"),
    "coef": dict(prior_type="coefficient"),
    "roi_small": dict(prior_type="roi", n_geos=3, n_times=20),
    "coef_small": dict(prior_type="coefficient", n_geos=3, n_times=20),
}

for name, args in TYPE_CASES.items():
    CASES[f"{name}_geo"] = dict(n_geos=4, n_times=40) | args
    CASES[f"{name}_nat"] = dict(n_geos=1, n_times=60) | args
CASES["all_nat"] |= dict(knots=8)
# 時間を測る大きさ
CASES["large"] = dict(n_geos=40, add=ALL_TYPES)

# 種類の名前 -> (パラメータの接尾辞, ModelContext の属性, スケーリング済みの値, RF ならフリークエンシー)
KINDS = {
    "media": ("m", "media_tensors", "media_scaled", None),
    "rf": ("rf", "rf_tensors", "reach_scaled", "frequency"),
    "om": ("om", "organic_media_tensors", "organic_media_scaled", None),
    "orf": ("orf", "organic_rf_tensors", "organic_reach_scaled", "organic_frequency"),
}
SPEC_NAMES = {"media": "media", "rf": "rf", "om": "organic_media", "orf": "organic_rf"}


def inner_prior(prior):
    while isinstance(prior, prior_distribution._BATCH_BROADCAST_BASE_TYPE):
        prior = prior.distribution
    return prior


def treatment_inputs(ctx, eq, latents):
    """広告の種類ごとの入力と、各点の変換後の値。"""
    out = {}
    for kind, (suffix, attr, scaled, frequency) in KINDS.items():
        values = getattr(getattr(ctx, attr), scaled)
        if values is None:
            continue
        saturation = getattr(ctx.saturation_spec, SPEC_NAMES[kind])
        args = dict(
            alpha=latents[f"alpha_{suffix}"], ec=latents[f"ec_{suffix}"],
            slope=latents[f"slope_{suffix}"], saturation_spec=saturation,
            decay_functions=getattr(ctx.adstock_decay_spec, SPEC_NAMES[kind]),
        )
        if frequency:
            raw = getattr(getattr(ctx, attr), frequency)
            out[f"in_{kind}_frequency"] = raw
            out[f"{kind}_transformed"] = eq.adstock_hill_rf(reach=values, frequency=raw, **args)
        else:
            out[f"{kind}_transformed"] = eq.adstock_hill_media(media=values, **args)
        out[f"in_{kind}_scaled"] = values
        n = values.shape[-1]
        out[f"in_{kind}_hill"] = np.broadcast_to(np.atleast_1d(saturation) == "hill", (n,))
        # ROI か貢献度に置くとき、掛けると増分の合計になる量
        name = "media_prior_denominator" if kind == "media" else f"{kind}_prior_denominator"
        if f"roi_{suffix}" in latents:
            out[f"in_{name}"] = getattr(ctx, attr).prior_denominator
            prior = inner_prior(getattr(ctx.prior_broadcast, f"roi_{suffix}"))
            out[f"in_{kind}_roi_prior"] = np.array(
                [np.ravel(prior.loc)[0], np.ravel(prior.scale)[0]])
        elif f"contribution_{suffix}" in latents:
            out[f"in_{name}"] = np.full(n, ctx.total_outcome, np.float64)
    if ctx.non_media_treatments is not None:
        out["in_non_media_normalized"] = ctx.non_media_treatments_normalized
        out["in_non_media_baseline"] = ctx.non_media_transformer.forward(
            eq.compute_non_media_treatments_baseline(), apply_population_scaling=False)
        out["in_total_outcome"] = ctx.total_outcome
    return out


def main(case):
    assert jax.config.jax_enable_x64, "f64 で動いていない"
    mmm = build_model(**CASES[case])
    ctx = mmm.model_context
    sampler = posterior_sampler.PosteriorMCMCSampler(model_context=ctx)
    joint = sampler._get_joint_dist_sampling()
    setup = backend._flat_nuts_setup(joint, 1, current_state=None, seed=jax.random.PRNGKey(0))
    dim = setup.initial_state.shape[-1]

    def logp(x):
        return setup.target.log_prob([x])

    # 0、本家の初期値と同じ範囲、狭い範囲、裾の順
    rng = np.random.default_rng(0)
    x = np.concatenate([
        np.zeros((1, dim)),
        rng.uniform(-2, 2, (4, dim)),
        rng.normal(0, 0.3, (3, dim)),
        rng.uniform(-6, 6, (2, dim)),
    ])
    value, grad = jax.vmap(jax.value_and_grad(logp))(x)

    # 勾配そのものも、対数密度の中心差分で確かめる
    d = rng.normal(size=dim)
    d /= np.linalg.norm(d)
    h = 1e-5
    numeric = (jax.vmap(logp)(x + h * d) - jax.vmap(logp)(x - h * d)) / (2 * h)
    exact = np.asarray(grad) @ d
    fd_error = np.abs(numeric - exact) / np.maximum(1, np.abs(exact))

    latents = setup.bijector.forward(x)._asdict()
    full = sampler._get_joint_dist_unpinned()

    def reconstruct(one):
        values = {**one, "y": ctx.kpi_scaled}
        return full.sample(value=full._model_unflatten(
            [values.get(n) for n in full._flat_resolve_names()]), seed=jax.random.PRNGKey(0))._asdict()

    derived = [reconstruct({k: v[i] for k, v in latents.items()}) for i in range(len(x))]

    out = {
        "x": x, "logp": value, "grad": grad,
        "param_names": np.array(list(latents)),
        # 固定値(Deterministic)は、変換後の空間に残らない
        "param_sizes": np.array([
            0 if isinstance(
                inner_prior(getattr(ctx.prior_broadcast, k, None)), backend.tfd.Deterministic)
            else int(np.prod(v.shape[1:])) for k, v in latents.items()
        ]),
        "in_kpi_scaled": ctx.kpi_scaled,
        "in_controls_scaled": ctx.controls_scaled,
        "in_revenue_per_kpi": ctx.revenue_per_kpi,
        "in_population": ctx.population,
        "in_kpi_stdev": ctx.kpi_transformer.population_scaled_stdev,
        "in_knot_weights": ctx.knot_info.weights,
        "in_baseline_geo_idx": ctx.baseline_geo_idx,
        "in_max_lag": ctx.model_spec.max_lag,
    }
    out |= treatment_inputs(ctx, sampler._model_equations, latents)
    out = {k: v for k, v in out.items() if v is not None}
    out |= {f"latent_{k}": v for k, v in latents.items()}
    for k in derived[0]:
        if k not in latents and k != "y":
            out[f"derived_{k}"] = np.stack([d[k] for d in derived])
    out = {k: np.asarray(v) for k, v in out.items()}
    assert sum(out["param_sizes"]) == dim, (out["param_sizes"], dim)
    bad = [k for k, v in out.items() if v.dtype == np.float32]
    assert not bad, f"f32 が混ざっている: {bad}"
    path = pathlib.Path(__file__).parent / "out" / f"{case}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **out)
    print(f"{case}: dim={dim} points={len(x)} finite={np.isfinite(value).all() and np.isfinite(grad).all()} "
          f"fd_error={fd_error.max():.1e} logp0={float(value[0]):.6f} size={path.stat().st_size / 1e6:.1f}MB")


def all_cases():
    """4つずつ並列に書き出す。"""
    from concurrent.futures import ThreadPoolExecutor

    def run(case):
        return subprocess.run(
            [sys.executable, "-W", "ignore", __file__, case], text=True, capture_output=True)

    failed = []
    with ThreadPoolExecutor(4) as pool:
        for case, result in zip(CASES, pool.map(run, CASES)):
            print(result.stdout.strip() or result.stderr[-2000:], flush=True)
            if result.returncode:
                failed.append(case)
    sys.exit(f"失敗: {failed}" if failed else 0)


if len(sys.argv) > 1:
    main(sys.argv[1])
else:
    all_cases()

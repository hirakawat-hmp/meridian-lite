"""本家の対数密度、勾配、途中の値を f64 の npz に書き出す。

点 x は、NUTS が動く変換後(制約なし)の空間のベクトル。並び順は param_names、
各パラメータの大きさは param_sizes にある。
"""
import pathlib
import sys

import jax
import numpy as np
from common import build_model
from meridian import backend
from meridian.model import posterior_sampler

CASES = {
    "roi": dict(prior_type="roi"),
    "coef": dict(prior_type="coefficient"),
    "roi_small": dict(prior_type="roi", n_geos=3, n_times=20),
    "coef_small": dict(prior_type="coefficient", n_geos=3, n_times=20),
}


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
    eq = sampler._model_equations
    transformed = eq.adstock_hill_media(
        media=ctx.media_tensors.media_scaled,
        alpha=latents["alpha_m"], ec=latents["ec_m"], slope=latents["slope_m"],
        decay_functions=ctx.adstock_decay_spec.media,
        saturation_spec=ctx.saturation_spec.media,
    )

    out = {
        "x": x, "logp": value, "grad": grad,
        "param_names": np.array(list(latents)),
        "param_sizes": np.array([
            0 if k == "slope_m" else int(np.prod(v.shape[1:])) for k, v in latents.items()
        ]),
        "media_transformed": transformed,
        "in_media_scaled": ctx.media_tensors.media_scaled,
        "in_media_prior_denominator": ctx.media_tensors.prior_denominator,
        "in_kpi_scaled": ctx.kpi_scaled,
        "in_controls_scaled": ctx.controls_scaled,
        "in_revenue_per_kpi": ctx.revenue_per_kpi,
        "in_population": ctx.population,
        "in_kpi_stdev": ctx.kpi_transformer.population_scaled_stdev,
        "in_knot_weights": ctx.knot_info.weights,
        "in_baseline_geo_idx": ctx.baseline_geo_idx,
        "in_max_lag": ctx.model_spec.max_lag,
    }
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


main(sys.argv[1])

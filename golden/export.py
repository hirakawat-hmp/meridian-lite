"""本家の対数密度、勾配、途中の値を f64 の npz に書き出す。

点 x は、NUTS が動く変換後(制約なし)の空間のベクトル。並び順は param_names、
各パラメータの大きさは param_sizes にある。

引数はケース名。引数なしなら、全部のケースを別々のプロセスで並列に書き出す。
"""
import dataclasses
import pathlib
import subprocess
import sys

import export_analysis
import export_optimize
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


def skew(df):
    """人口を、地域ごとに大きく偏らせる。"""
    factor = dict(zip(df["geo"].unique(), [1.0, 1e-3, 37.0, 2e4]))
    return df.assign(population=df["population"] * df["geo"].map(factor))


def same_across_geos(df):
    """統制変数の1つを、どの地域も同じ値にする。"""
    column = "sentiment_score_control"
    first = df[df["geo"] == df["geo"].iloc[0]].set_index("time")[column]
    return df.assign(**{column: df["time"].map(first)})


def spend_by_channel(data):
    """費用を、チャネルごとの合計だけにする。"""
    changes = {
        name: getattr(data, name).sum(["geo", "time"])
        for name in ("media_spend", "rf_spend") if getattr(data, name) is not None
    }
    return dataclasses.replace(data, **changes)


def custom_priors():
    """種類ごと、チャネルごとに違う事前分布。"""
    tfd = backend.tfd
    f = lambda *v: np.array(v, np.float64) if len(v) > 1 else np.float64(v[0])
    return prior_distribution.PriorDistribution(
        roi_m=tfd.LogNormal(f(0.1, 0.2, 0.3, 0.4), f(0.5)),
        roi_rf=tfd.Uniform(f(0.1), f(5.0)),
        alpha_m=tfd.Beta(f(2, 3, 2, 5), f(3, 2, 2, 2)),
        alpha_rf=tfd.TruncatedNormal(f(0.5), f(0.2), f(0.0), f(1.0)),
        alpha_om=tfd.Deterministic(f(0.3)),
        ec_m=tfd.TruncatedNormal(f(1.0), f(0.5), f(0.2), f(5.0)),
        ec_rf=tfd.LogNormal(f(0.5), f(0.3)),
        eta_m=tfd.HalfNormal(f(0.5, 0.6, 0.7, 0.8)),
        slope_rf=tfd.Deterministic(f(1.5)),
        contribution_om=tfd.Beta(f(2.0), f(50.0)),
        contribution_n=tfd.TruncatedNormal(f(0.0), f(0.2), f(-1.0), f(1.0)),
        beta_orf=tfd.HalfNormal(f(3.0)),
        knot_values=tfd.Normal(f(0.0), f(2.0)),
        sigma=tfd.HalfNormal(f(2.0)),
        tau_g_excl_baseline=tfd.Normal(f(0.0), f(1.0)),
        gamma_c=tfd.Normal(f(0.0, 0.5), f(1.0)),
        xi_c=tfd.HalfNormal(f(1.0)),
        xi_n=tfd.HalfNormal(f(2.0)),
    )


# 前処理の端の条件。prep_ で始まるケースは、前処理の照合にだけ使う(check_golden.py は読まない)
CUSTOM = dict(
    add=ALL_TYPES, organic_rf_prior_type="coefficient", max_lag=3,
    saturation_spec={"Channel1": "none", "rf1": "none", "organic0": "none"},
    non_media_baseline_values=[9.0, "max"], population_scaled_non_media_channels=["promo"],
)
CASES |= {
    "prep_skew": dict(n_geos=4, n_times=30, add=ALL_TYPES, lead=12, change=skew),
    "prep_knot1": dict(n_geos=3, n_times=25, knots=1),
    "prep_knot_list": dict(
        n_geos=3, n_times=30, knots=[22, 3, 10, 11], baseline_geo=2,
        population_scaled_controls=["sentiment_score_control"]),
    "prep_knot_count": dict(n_geos=1, n_times=40, knots=7),
    "prep_total": dict(n_geos=3, n_times=25, add=("rf",), revenue=False),
    "prep_total_nat": dict(n_geos=1, n_times=25, revenue=False, controls=False),
    "prep_revenue": dict(n_geos=3, n_times=25, revenue=False, kpi_type="revenue"),
    "prep_by_channel": dict(n_geos=3, n_times=25, add=("rf",), lead=4, post=spend_by_channel),
    "prep_same_control": dict(n_geos=3, n_times=25, knots=5, change=same_across_geos),
    "prep_custom": dict(n_geos=3, n_times=25, custom=True, **CUSTOM),
    "prep_custom_kpi": dict(n_geos=3, n_times=25, custom=True, revenue=False, **CUSTOM),
}

# フルファネルの2本。1段目は一部の広告 → 指名検索(organic0)、2段目はすべての広告と指名検索 → KPI


def mediator_as_kpi(df):
    return df.assign(conversions=df["organic0"].where(df["conversions"].notna()))


def some_channels(data):
    """1段目は、Channel0、Channel2、rf1 だけ。"""
    changes = {
        name: getattr(data, name).isel(media_channel=[0, 2]) for name in ("media", "media_spend")}
    changes |= {
        name: getattr(data, name).isel(rf_channel=[1])
        for name in ("reach", "frequency", "rf_spend")}
    return dataclasses.replace(data, **changes)


for suffix, size in (("geo", dict(n_geos=4, n_times=40)), ("nat", dict(n_geos=1, n_times=60))):
    CASES[f"funnel_first_{suffix}"] = size | dict(
        add=("rf",), revenue=False, lead=3, max_lag=4, change=mediator_as_kpi, post=some_channels)
    CASES[f"funnel_second_{suffix}"] = size | dict(
        add=("rf", "organic", "non_media"), lead=3, saturation_spec={"organic0": "none"})
# 全国の、広告だけのモデル(予算最適化の照合に使う)
CASES["roi_nat"] = dict(prior_type="roi", n_geos=1, n_times=60)


def all_zero(df):
    return df.assign(Channel1_impression=0.0)


def constant_control(df):
    return df.assign(sentiment_score_control=3.5)


def check_rejected():
    """本家も受け付けない入力。Rust の側は、tests/golden_prepare.rs で同じ入力がエラーになることを見る。"""
    for change in (all_zero, constant_control):
        try:
            build_model(n_geos=3, n_times=25, change=change)
        except ValueError:
            continue
        raise AssertionError(f"本家が {change.__name__} を受け付けた")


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
            if not isinstance(prior, backend.tfd.LogNormal):
                continue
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


# 事前分布の種類の番号。tests/golden_prepare.rs と同じ並び
PRIOR_KINDS = [
    "normal", "half_normal", "log_normal", "shifted_log_normal", "uniform", "beta",
    "truncated_normal", "fixed",
]


def describe(prior):
    """事前分布を、要素ごとの種類の番号と、4つまでの値にする。"""
    n = int(np.prod(prior.batch_shape))
    dist = inner_prior(prior)
    tfd = backend.tfd
    if type(dist) is tfd.TransformedDistribution:
        kind, values = "shifted_log_normal", [
            dist.distribution.loc, dist.distribution.scale, dist.bijector.shift]
    else:
        kind, names = {
            tfd.Normal: ("normal", ("loc", "scale")),
            tfd.HalfNormal: ("half_normal", ("scale",)),
            tfd.LogNormal: ("log_normal", ("loc", "scale")),
            tfd.Uniform: ("uniform", ("low", "high")),
            tfd.Beta: ("beta", ("concentration1", "concentration0")),
            tfd.TruncatedNormal: ("truncated_normal", ("loc", "scale", "low", "high")),
            tfd.Deterministic: ("fixed", ("loc",)),
        }[type(dist)]
        values = [getattr(dist, name) for name in names]
    params = np.zeros((n, 4))
    for i, v in enumerate(values):
        params[:, i] = np.broadcast_to(np.asarray(v, np.float64), (n,))
    return np.full(n, PRIOR_KINDS.index(kind), np.int64), params


def preprocessing(mmm, args):
    """前処理の照合に使う、生の入力、設定、本家が作った値。"""
    ctx, data, model_spec = mmm.model_context, mmm.input_data, mmm.model_context.model_spec
    out = {
        "raw_kpi": data.kpi.values,
        "raw_population": data.population.values,
        "set_kpi_is_revenue": data.kpi_type == "revenue",
        "out_kpi_mean": ctx.kpi_transformer.population_scaled_mean,
        "out_total_outcome": ctx.total_outcome,
        "out_knot_locations": np.asarray(ctx.knot_info.knot_locations, np.int64),
    }
    for name in ("revenue_per_kpi", "controls", "non_media_treatments"):
        value = getattr(data, name)
        if value is not None:
            out[f"raw_{name}"] = value.values
    raw = {
        "media": ("media", None, "media_spend"), "rf": ("reach", "frequency", "rf_spend"),
        "om": ("organic_media", None, None), "orf": ("organic_reach", "organic_frequency", None),
    }
    for kind, (values, frequency, spend) in raw.items():
        if getattr(data, values) is None:
            continue
        out[f"raw_{kind}"] = getattr(data, values).values
        if frequency:
            out[f"raw_{kind}_frequency"] = getattr(data, frequency).values
        if spend:
            out[f"raw_{kind}_spend"] = getattr(data, spend).values
        _, attr, _, _ = KINDS[kind]
        transformer = getattr(getattr(ctx, attr), f"{values}_transformer")
        out[f"out_{kind}_median"] = transformer.population_scaled_median_m
    for name, transformer in (
        ("controls", ctx.controls_transformer), ("non_media", ctx.non_media_transformer),
    ):
        if transformer is not None:
            out[f"out_{name}_mean"] = transformer._means
            out[f"out_{name}_stdev"] = transformer._stdevs

    # 設定。既定のままのものは書かない
    knots = args.get("knots")
    if isinstance(knots, int):
        out["set_knot_count"] = knots
    elif knots is not None:
        out["set_knot_at"] = np.array(knots, np.int64)
    if model_spec.baseline_geo is not None:
        out["set_baseline_geo"] = model_spec.baseline_geo
    for kind, name in (
        ("media", "effective_media_prior_type"), ("rf", "effective_rf_prior_type"),
        ("om", "organic_media_prior_type"), ("orf", "organic_rf_prior_type"),
        ("n", "non_media_treatments_prior_type"),
    ):
        out[f"set_coefficient_{kind}"] = getattr(model_spec, name) == "coefficient"
    for name in ("control", "non_media"):
        mask = getattr(ctx, f"compiled_{name}_population_scaling_id")
        if mask is not None:
            out[f"set_scaled_{name}"] = np.asarray(mask, bool)
    if ctx.compiled_non_media_baseline_values is not None:
        # (0 なら最小、1 なら最大、2 なら値, 値)
        out["set_baseline"] = np.array([
            [0, 0] if v == "min" else [1, 0] if v == "max" else [2, v]
            for v in ctx.compiled_non_media_baseline_values
        ], np.float64)

    default = prior_distribution.PriorDistribution()
    for field in dataclasses.fields(default):
        given = getattr(model_spec.prior, field.name)
        if not prior_distribution.distributions_are_equal(given, getattr(default, field.name)):
            out[f"raw_prior_{field.name}_kind"], out[f"raw_prior_{field.name}_params"] = (
                describe(given))
    names = [
        "knot_values", "sigma", "tau_g_excl_baseline", "gamma_c", "xi_c", "xi_n",
        "gamma_n" if out["set_coefficient_n"] else "contribution_n",
    ]
    for kind, (suffix, *_) in KINDS.items():
        total = "roi" if kind in ("media", "rf") else "contribution"
        names += [f"{p}_{suffix}" for p in ("alpha", "ec", "eta", "slope")]
        names.append(f"{'beta' if out[f'set_coefficient_{kind}'] else total}_{suffix}")
    for name in names:
        prior = getattr(ctx.prior_broadcast, name)
        if np.prod(prior.batch_shape):
            out[f"out_prior_{name}_kind"], out[f"out_prior_{name}_params"] = describe(prior)
    return out


def setup_model(case):
    """(引数、モデル、サンプラー、NUTS の準備、値を全部求める関数)"""
    args = dict(CASES[case])
    if args.pop("custom", False):
        args["prior"] = custom_priors()
    mmm = build_model(**args)
    ctx = mmm.model_context
    sampler = posterior_sampler.PosteriorMCMCSampler(model_context=ctx)
    joint = sampler._get_joint_dist_sampling()
    setup = backend._flat_nuts_setup(joint, 1, current_state=None, seed=jax.random.PRNGKey(0))
    full = sampler._get_joint_dist_unpinned()

    def reconstruct(one):
        values = {**one, "y": ctx.kpi_scaled}
        return full.sample(value=full._model_unflatten(
            [values.get(n) for n in full._flat_resolve_names()]), seed=jax.random.PRNGKey(0))._asdict()

    return args, mmm, sampler, setup, reconstruct


def fixed_draws(setup, reconstruct):
    """分析の照合に使う固定点。(全部の値、1列に並べた値、並びの名前)"""
    dim = setup.initial_state.shape[-1]
    x = np.random.default_rng(2).normal(0, 0.5, (export_analysis.CHAINS * export_analysis.DRAWS, dim))
    latents = setup.bijector.forward(x)._asdict()
    derived = [reconstruct({k: v[i] for k, v in latents.items()}) for i in range(len(x))]
    everything = {k: np.stack([d[k] for d in derived]) for k in derived[0]}
    everything |= {k: np.asarray(v) for k, v in latents.items()}
    values = np.concatenate([np.asarray(v).reshape(len(x), -1) for v in latents.values()], axis=1)
    return everything, values, list(latents)


def main(case):
    assert jax.config.jax_enable_x64, "f64 で動いていない"
    args, mmm, sampler, setup, reconstruct = setup_model(case)
    ctx = mmm.model_context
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
    out |= preprocessing(mmm, args)
    out = {k: v for k, v in out.items() if v is not None}
    out |= {f"latent_{k}": v for k, v in latents.items()}
    # 全部のパラメータの値を、同時分布の順に1列に並べたもの
    out["out_values"] = np.concatenate(
        [np.asarray(v).reshape(len(x), -1) for v in latents.values()], axis=1)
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

    # 分析の照合。裾の点は係数があふれるので、中心に近い別の固定点を使う
    if case != "large":
        everything, values, names = fixed_draws(setup, reconstruct)
        export_analysis.write(case, mmm, everything, values, names)
        if case in export_optimize.CASES:
            export_optimize.write(case, mmm)
        if case.startswith("funnel_second_"):
            _, first, _, setup1, reconstruct1 = setup_model(case.replace("second", "first"))
            export_analysis.attach(first, fixed_draws(setup1, reconstruct1)[0])
            export_optimize.write_funnel(case.replace("_second", ""), first, mmm)


def all_cases():
    """4つずつ並列に書き出す。"""
    from concurrent.futures import ThreadPoolExecutor

    check_rejected()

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


# export_csv.py が CASES を読み込むので、直接実行したときだけ書き出す
if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        all_cases()

"""本家の PosteriorMCMCSampler を継承し、NUTS の部分だけを Rust に替える。

対応していると確かめた設定だけを Rust で計算し、ほかはすべて本家に回す。
"""
import dataclasses
import threading
import warnings

import arviz as az
import numpy as np
from meridian import backend, constants
from meridian.backend import config
from meridian.model import posterior_sampler, prior_distribution, spec

from . import _native

# 既定値のままでなくてもよい ModelSpec の項目。値の中身は、下の判定か Rust 側の検査で確かめる。
# ここにない項目は、既定値から変わっていれば本家で計算する(本家に項目が増えた場合も同じ)。
_FREE_SPEC_FIELDS = {
    "prior", "max_lag", "adstock_decay_spec", "saturation_spec", "media_prior_type",
    "paid_media_prior_type",
    # 以下は前処理にだけ効き、結果は ModelContext の配列に入っている
    "knots", "enable_aks", "baseline_geo", "population_scaled_controls",
    "control_population_scaling_id",
}

_TFD = backend.tfd
# TFP の分布の種類 -> (Rust での名前, パラメータ)。型が完全に一致するものだけを扱う
_PRIOR_KINDS = {
    _TFD.Normal: ("normal", ("loc", "scale")),
    _TFD.HalfNormal: ("half_normal", ("scale",)),
    _TFD.LogNormal: ("log_normal", ("loc", "scale")),
    _TFD.Uniform: ("uniform", ("low", "high")),
    _TFD.TruncatedNormal: ("truncated_normal", ("loc", "scale", "low", "high")),
    _TFD.Deterministic: ("fixed", ("loc",)),
}

# NUTS の目標採択率。本家の既定と同じ
_TARGET_ACCEPT = 0.85


class _Unsupported(Exception):
    """Rust 版で扱えない。引数は理由の列。"""


def _is_int(value, minimum):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _check_model(ctx):
    """データと ModelSpec が、対応している範囲かを調べる。"""
    reasons = []
    if config.get_backend() is not config.Backend.JAX:
        reasons.append("JAX 以外のバックエンドには対応していません")
    data = ctx.input_data
    if data.media is None:
        reasons.append("広告(media)がないデータには対応していません")
    for attr, name in (
        ("reach", "リーチとフリークエンシー"),
        ("organic_media", "オーガニックの広告"),
        ("organic_reach", "オーガニックのリーチとフリークエンシー"),
        ("non_media_treatments", "広告以外の施策"),
    ):
        if getattr(data, attr) is not None:
            reasons.append(f"{name}には対応していません")
    if ctx.n_geos < 2:
        reasons.append("全国モデル(地域が1つ)には対応していません")

    model_spec = ctx.model_spec
    if type(model_spec) is not spec.ModelSpec:
        reasons.append("ModelSpec を継承したクラスには対応していません")
    for field in dataclasses.fields(model_spec):
        if field.name in _FREE_SPEC_FIELDS:
            continue
        value, default = getattr(model_spec, field.name), field.default
        if value is not default and (default is None or value != default):
            reasons.append(f"ModelSpec の {field.name} は、既定値だけに対応しています")
    if model_spec.effective_media_prior_type not in ("roi", "coefficient"):
        reasons.append(
            f"media_prior_type={model_spec.effective_media_prior_type!r} には対応していません"
            "(roi か coefficient)"
        )
    if reasons:
        raise _Unsupported(*reasons)

    # ここから先の値は、広告があり、上の設定が対応範囲のときだけ作れる
    for label, value, only in (
        ("adstock_decay_spec", ctx.adstock_decay_spec.media, "geometric"),
        ("saturation_spec", ctx.saturation_spec.media, "hill"),
    ):
        if any(v != only for v in np.atleast_1d(value)):
            reasons.append(f"{label} は {only!r} だけに対応しています")
    if reasons:
        raise _Unsupported(*reasons)


def _prior(name, dist, size):
    """事前分布を、要素ごとの (種類, 値) の列にする。"""
    outer = dist
    while isinstance(dist, prior_distribution._BATCH_BROADCAST_BASE_TYPE):
        dist = dist.distribution
    if type(dist) not in _PRIOR_KINDS:
        raise _Unsupported(f"{name} の事前分布 {type(dist).__name__} には対応していません")
    if int(np.prod(outer.batch_shape)) != size:
        raise _Unsupported(f"{name} の事前分布の形 {outer.batch_shape} には対応していません")
    kind, attrs = _PRIOR_KINDS[type(dist)]
    params = [
        np.broadcast_to(np.asarray(getattr(dist, a), np.float64), (size,)) for a in attrs
    ]
    return [(kind, [float(p[i]) for p in params]) for i in range(size)]


def _array(value):
    return np.ascontiguousarray(value, dtype=np.float64)


def _build_model(ctx):
    """ModelContext から Rust のモデルを作る。扱えないときは _Unsupported。"""
    _check_model(ctx)
    n_geos, n_times, n_channels = ctx.n_geos, ctx.n_times, ctx.n_media_channels
    n_controls, n_knots = ctx.n_controls, ctx.knot_info.n_knots
    is_roi = ctx.model_spec.effective_media_prior_type == "roi"
    prior = ctx.prior_broadcast
    effect = constants.ROI_M if is_roi else constants.BETA_M
    specs, reasons = {}, []
    for key, name, size in (
        ("knots", constants.KNOT_VALUES, n_knots),
        ("sigma", constants.SIGMA, 1),
        ("tau", constants.TAU_G_EXCL_BASELINE, n_geos - 1),
        ("alpha", constants.ALPHA_M, n_channels),
        ("ec", constants.EC_M, n_channels),
        ("eta", constants.ETA_M, n_channels),
        ("slope", constants.SLOPE_M, n_channels),
        ("effect", effect, n_channels),
        ("gamma", constants.GAMMA_C, n_controls),
        ("xi", constants.XI_C, n_controls),
    ):
        try:
            # 統制変数がなければ、その事前分布は使わない
            specs[key] = _prior(name, getattr(prior, name), size) if size else []
        except _Unsupported as e:
            reasons.extend(e.args)
    if any(kind != "fixed" for kind, _ in specs.get("slope", [])):
        reasons.append("傾き slope_m は固定値だけに対応しています")
    if reasons:
        raise _Unsupported(*reasons)

    cost = outcome = None
    if is_roi:
        revenue = ctx.revenue_per_kpi
        revenue = np.ones((n_geos, n_times)) if revenue is None else _array(revenue)
        cost = _array(ctx.media_tensors.prior_denominator)
        outcome = _array(
            revenue
            * _array(ctx.population)[:, None]
            * np.float64(ctx.kpi_transformer.population_scaled_stdev)
        )
    controls = (
        _array(ctx.controls_scaled) if n_controls else np.zeros((n_geos, n_times, 0))
    )
    try:
        return _native.Model(
            _array(ctx.kpi_scaled), _array(ctx.media_tensors.media_scaled),
            ctx.model_spec.max_lag, controls, _array(ctx.knot_info.weights),
            int(ctx.baseline_geo_idx), cost, outcome, specs,
        )
    except ValueError as e:
        # 値の範囲など、Rust 側の制限。本家で計算できる可能性があるので回す
        raise _Unsupported(f"Rust 版が受け付けません: {e}") from e


class FastPosteriorSampler(posterior_sampler.PosteriorMCMCSampler):

    fallback = "warn"  # install() が設定する

    def __call__(
        self, n_chains, n_adapt, n_burnin, n_keep, current_state=None,
        init_step_size=None, dual_averaging_kwargs=None, max_tree_depth=10,
        max_energy_diff=500.0, unrolled_leapfrog_steps=1, parallel_iterations=10,
        seed=None, reconstruction_batch_size=constants.DEFAULT_RECONSTRUCTION_BATCH_SIZE,
        *, progress_callback=None, **pins,
    ):
        if reconstruction_batch_size < 1:
            raise ValueError(
                f"reconstruction_batch_size は 1 以上の整数です: {reconstruction_batch_size}"
            )
        reasons = []
        for name, value, default in (
            ("current_state", current_state, None),
            ("init_step_size", init_step_size, None),
            ("dual_averaging_kwargs", dual_averaging_kwargs, None),
            ("max_energy_diff", max_energy_diff, 500.0),
            ("unrolled_leapfrog_steps", unrolled_leapfrog_steps, 1),
        ):
            if value is not default and (default is None or value != default):
                reasons.append(f"引数 {name} は、既定値だけに対応しています")
        if pins:
            reasons.append(f"pins({', '.join(pins)})には対応していません")
        chain_list = [n_chains] if isinstance(n_chains, int) else list(n_chains)
        if not chain_list or not all(_is_int(n, 1) for n in chain_list):
            reasons.append(f"n_chains は 1 以上の整数か、その列です: {n_chains!r}")
        for name, value, minimum in (
            ("n_adapt", n_adapt, 1), ("n_burnin", n_burnin, 0), ("n_keep", n_keep, 1),
            ("max_tree_depth", max_tree_depth, 1),
        ):
            if not _is_int(value, minimum):
                reasons.append(f"{name} は {minimum} 以上の整数だけに対応しています: {value!r}")
        try:
            model = _build_model(self._model_context)
        except _Unsupported as e:
            reasons.extend(e.args)

        if reasons:
            message = "meridian_lite の Rust 版は、この指定に対応していません: " + "、".join(reasons)
            if self.fallback == "error":
                raise NotImplementedError(message)
            warnings.warn(f"{message}。本家の実装で計算します。", stacklevel=3)
            return super().__call__(
                n_chains, n_adapt, n_burnin, n_keep, current_state, init_step_size,
                dual_averaging_kwargs, max_tree_depth, max_energy_diff,
                unrolled_leapfrog_steps, parallel_iterations, seed, reconstruction_batch_size,
                progress_callback=progress_callback, **pins,
            )

        rng = backend.RNGHandler(seed)
        chains = sum(chain_list)
        # 進み具合は、本家の通知の部品をそのまま使う。全チェーンを1まとまりとして扱う
        reporter = posterior_sampler._PosteriorProgressReporter(
            progress_callback,
            n_chain_batches=1, n_adapt=n_adapt, n_burnin=n_burnin, n_keep=n_keep,
            n_reconstruction_batches=posterior_sampler._n_reconstruction_batches(
                chains * n_keep, reconstruction_batch_size
            ),
        )
        latents, trace = self._draw(
            model, chains, n_adapt, n_burnin, n_keep, max_tree_depth,
            rng.get_kernel_seed(), reporter,
        )
        rng = rng.advance_handler()
        return self._to_inference_data(
            latents, trace, rng, reconstruction_batch_size, reporter
        )

    def _draw(
        self, model, n_chains, n_adapt, n_burnin, n_keep, max_tree_depth, seed, reporter
    ):
        """サンプルと記録を、先頭の軸が (chain, draw) の NumPy 配列で返す。"""
        reporter.start_chain_batch(0)
        values, logp, diverging, n_steps, step_size = _run(
            model,
            (n_chains, n_adapt, n_burnin, n_keep, max_tree_depth, _TARGET_ACCEPT, seed),
            reporter,
        )
        # 本家の記録は、第1軸が (バーンイン + 保存) の順なので、その形で発散の数を渡す
        reporter.finish_chain_batch({
            constants.DIVERGING: np.concatenate(
                [np.zeros((n_burnin, n_chains), bool), diverging.T]
            )
        })

        latents, at = {}, 0
        for name, shape in self._latent_shapes():
            size = int(np.prod(shape, dtype=int))
            latents[name] = values[:, :, at : at + size].reshape(n_chains, n_keep, *shape)
            at += size
        if at != values.shape[2]:
            raise RuntimeError(f"パラメータの数が合いません: {at} と {values.shape[2]}")
        dtype = backend.np_float_dtype
        # 本家の trace にある accept_ratio と is_accepted は、Rust の NUTS からは取れないので入れない
        trace = {
            constants.DIVERGING: diverging,
            constants.N_STEPS: n_steps.astype(np.int32),
            constants.STEP_SIZE: step_size.astype(dtype),
            constants.TARGET_LOG_PROBABILITY_TF: logp.astype(dtype),
            "tune": np.zeros_like(diverging),
        }
        return latents, trace

    def _latent_shapes(self):
        """Rust が返すパラメータの、名前と形。並び順は Rust(本家の同時分布)と同じ。"""
        ctx = self._model_context
        g, m, c = ctx.n_geos, ctx.n_media_channels, ctx.n_controls
        is_roi = ctx.model_spec.effective_media_prior_type == "roi"
        shapes = [
            (constants.KNOT_VALUES, (ctx.knot_info.n_knots,)),
            (constants.SIGMA, ()),
            (constants.TAU_G_EXCL_BASELINE, (g - 1,)),
            (constants.ALPHA_M, (m,)),
            (constants.EC_M, (m,)),
            (constants.ETA_M, (m,)),
            (constants.SLOPE_M, (m,)),
            (constants.BETA_GM_DEV, (g, m)),
            (constants.ROI_M if is_roi else constants.BETA_M, (m,)),
        ]
        if c:
            shapes += [
                (constants.GAMMA_C, (c,)),
                (constants.XI_C, (c,)),
                (constants.GAMMA_GC_DEV, (g, c)),
            ]
        return shapes

    def _to_inference_data(self, latents, trace, rng, batch_size, reporter):
        """本家の後処理で残りの値を求め、本家と同じ形にまとめる。"""
        n_chains, n_keep = trace[constants.N_STEPS].shape
        latents = {k: backend.to_tensor(v) for k, v in latents.items()}
        rebuilt = self._reconstruct_posteriors(
            latents=self._prepare_latents_for_reconstruction(latents),
            rng_handler=rng, batch_size=batch_size,
            progress_callback=reporter.finish_reconstruction_batch,
        )
        posterior = az.convert_to_inference_data(
            self._prepare_mcmc_states(latents, rebuilt),
            coords=self._model_context.create_inference_data_coords(n_chains, n_keep),
            dims=self._model_context.create_inference_data_dims(),
        )
        coords = {constants.CHAIN: np.arange(n_chains), constants.DRAW: np.arange(n_keep)}
        stats = {
            name: trace[k] for k, name in constants.SAMPLE_STATS_METRICS.items() if k in trace
        }
        groups = [posterior]
        for group, values in (("trace", trace), ("sample_stats", stats)):
            groups.append(az.convert_to_inference_data(
                values, group=group, coords=coords,
                dims={k: [constants.CHAIN, constants.DRAW] for k in values},
            ))
        return az.concat(*groups)


def _run(model, settings, reporter):
    """Rust の推定を別スレッドで動かし、呼んだ側のスレッドで進み具合と Ctrl-C を見る。"""
    monitor = _native.Monitor()
    done = threading.Event()
    result = {}

    def work():
        try:
            result["draws"] = model.sample(*settings, monitor)
        except BaseException as e:  # 呼んだ側のスレッドで投げ直す
            result["error"] = e
        finally:
            done.set()

    n_chains = settings[0]
    steps = diverged = 0

    def report():
        nonlocal steps, diverged
        on_step = reporter.step_callback
        if on_step is None:
            return
        # 本家は1回ごとに通知する。ここでは、全チェーンの平均が1回進むごとに通知する
        for _ in range(steps, monitor.draws // n_chains):
            total = monitor.divergences
            on_step(total - diverged)
            diverged = total
            steps += 1

    thread = threading.Thread(target=work, name="meridian_lite-nuts")
    thread.start()
    try:
        while not done.wait(0.1):
            report()
        report()
    finally:
        # Ctrl-C などで抜けるときは、Rust 側を止めてから抜ける
        monitor.abort()
        thread.join()
    if "error" in result:
        if isinstance(result["error"], RuntimeError):
            raise posterior_sampler.MCMCSamplingError(str(result["error"])) from result["error"]
        raise result["error"]
    return result["draws"]

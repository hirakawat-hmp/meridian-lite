"""wheel で入れた meridian_lite を、本家と比べて確かめる。

先に wheel を golden/.venv に入れる(golden/README.md)。引数なしで実行すると、
下の確認を別々のプロセスで並列に動かす。`python check_install.py 名前` で1つだけ動かせる。
"""
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import warnings

import jax
import numpy as np
from common import build_model

import meridian_lite
from meridian import backend, constants
from meridian.analysis import analyzer, optimizer
from meridian.model import posterior_sampler, prior_distribution, spec

SMALL = dict(n_geos=5, n_times=60)
ARGS = dict(n_chains=2, n_adapt=100, n_burnin=20, n_keep=30, seed=1)
tfd = backend.tfd


def fit(mmm, **args):
    """推定して、Rust が返した生のパラメータも取り出す。"""
    cls = posterior_sampler.PosteriorMCMCSampler
    original, captured = cls._draw, {}

    def draw(self, *a):
        latents, trace = original(self, *a)
        captured.update(latents)
        return latents, trace

    cls._draw = draw
    try:
        start = time.time()
        mmm.sample_posterior(**(ARGS | args))
        seconds = time.time() - start
    finally:
        cls._draw = original
    assert captured, "Rust の推定が呼ばれていない"
    return captured, seconds


def check_logp(label, mmm, latents):
    """Rust の各サンプルの lp が、同じ値を本家の対数密度に入れたものと合うか。"""
    sampler = meridian_lite._original(model_context=mmm.model_context)
    setup = backend._flat_nuts_setup(
        sampler._get_joint_dist_sampling(), 1, current_state=None, seed=jax.random.PRNGKey(0)
    )
    template = setup.bijector.forward(setup.initial_state)
    assert set(template._asdict()) == set(latents), (list(template._asdict()), list(latents))
    lp = mmm.inference_data.sample_stats.lp.values.ravel()
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in latents.items()}
    x = jax.vmap(lambda one: setup.bijector.inverse(type(template)(**one)))(flat)
    want = np.asarray(jax.vmap(lambda x: setup.target.log_prob([x]))(x))
    assert want.dtype == np.float64 and np.isfinite(want).all()
    error = np.max(np.abs(lp - want) / np.abs(want))
    assert error <= 1e-9, f"{label}: lp の相対誤差 {error:.1e}"
    print(f"{label}: lp の相対誤差 最大 {error:.1e}({len(lp)} サンプル、{x.shape[1]} 次元)")


def structure(group):
    variables = [(k, v.dims, v.shape, str(v.dtype)) for k, v in group.data_vars.items()]
    coords = {k: (str(v.dtype), v.values.tolist()) for k, v in group.coords.items()}
    return variables, coords


def compare_structure(label, stock, ours):
    a, b = stock.inference_data, ours.inference_data
    assert a.groups() == b.groups(), (a.groups(), b.groups())
    for name in ("posterior", "sample_stats"):
        assert structure(a[name]) == structure(b[name]), (
            f"{label} {name}:\n本家 {structure(a[name])[0]}\n自作 {structure(b[name])[0]}"
        )
    missing = sorted(set(a.trace.data_vars) - set(b.trace.data_vars))
    assert missing == ["accept_ratio", "is_accepted"], missing
    for k, v in b.trace.data_vars.items():
        assert (v.dims, v.dtype) == (a.trace[k].dims, a.trace[k].dtype), k
    print(f"{label}: posterior と sample_stats は変数名、順序、次元、座標、dtype が本家と同じ。"
          f"trace にないのは {missing}")


def check_basic():
    """既定の ROI の事前分布。本家と同じ形、lp、進み具合の通知、分析と最適化。"""
    stock = build_model(**SMALL)
    stock.sample_posterior(**ARGS)
    meridian_lite.install(fallback="error")
    ours = build_model(**SMALL)
    seen = []
    latents, seconds = fit(
        ours, n_chains=[1, 1], parallel_iterations=3, progress_callback=seen.append,
        reconstruction_batch_size=25,
    )
    assert type(ours.posterior_sampler_callable).__name__ == "FastPosteriorSampler"
    compare_structure("ROI", stock, ours)
    check_logp("ROI の事前分布", ours, latents)

    last = seen[-1]
    stages = list(dict.fromkeys(s.stage.value for s in seen))
    assert stages == ["adaptation", "burnin", "keep", "reconstruction"], stages
    assert [s.draw for s in seen] == sorted(s.draw for s in seen) and last.draw == last.n_draws
    assert last.reconstruction_batch == last.n_reconstruction_batches == 3
    assert last.n_divergent == int(ours.inference_data.sample_stats.diverging.sum())
    print(f"進み具合の通知: {len(seen)} 回、段階 {stages}。推定 {seconds:.2f} 秒")

    roi = np.asarray(analyzer.Analyzer(
        model_context=ours.model_context, inference_data=ours.inference_data).roi())
    assert roi.shape == (2, 30, 4) and np.isfinite(roi).all()
    optimized = optimizer.BudgetOptimizer(ours).optimize().optimized_data
    assert np.isfinite(optimized.spend.values).all()
    print("Analyzer.roi() と BudgetOptimizer().optimize() が動く。最適化後の費用:",
          optimized.spend.values.round(1))


def dist(cls, *params, name):
    return cls(*[np.asarray(p, np.float64) for p in params], name=name)


def check_priors_roi():
    """ROI の事前分布で、チャネルごとに違う値。"""
    prior = prior_distribution.PriorDistribution(
        roi_m=dist(tfd.LogNormal, [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], name="roi_m"),
        alpha_m=dist(tfd.TruncatedNormal, [0.2, 0.4, 0.6, 0.8], 0.3, 0.0, 1.0, name="alpha_m"),
        ec_m=dist(tfd.TruncatedNormal, [0.5, 0.8, 1.1, 1.4], 0.8, [0.1, 0.2, 0.1, 0.3], 10.0,
                  name="ec_m"),
        eta_m=dist(tfd.HalfNormal, [0.5, 1.0, 1.5, 2.0], name="eta_m"),
        knot_values=dist(tfd.Normal, 0.5, 2.0, name="knot_values"),
        tau_g_excl_baseline=dist(tfd.Normal, [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4],
                                 name="tau_g_excl_baseline"),
        sigma=dist(tfd.HalfNormal, 2.0, name="sigma"),
        gamma_c=dist(tfd.Normal, [0.0, 1.0], [2.0, 3.0], name="gamma_c"),
        xi_c=dist(tfd.HalfNormal, [1.0, 2.0], name="xi_c"),
    )
    meridian_lite.install(fallback="error")
    mmm = build_model(**SMALL, prior=prior, baseline_geo=2, max_lag=3)
    latents, _ = fit(mmm)
    check_logp("独自の ROI の事前分布", mmm, latents)


def check_priors_coef():
    """係数の事前分布で、分布の種類を混ぜ、固定値も使う。"""
    prior = prior_distribution.PriorDistribution(
        beta_m=dist(tfd.HalfNormal, [1.0, 2.0, 3.0, 4.0], name="beta_m"),
        alpha_m=dist(tfd.Deterministic, [0.1, 0.3, 0.5, 0.7], name="alpha_m"),
        ec_m=dist(tfd.LogNormal, [-0.2, 0.0, 0.2, 0.4], 0.5, name="ec_m"),
        eta_m=dist(tfd.Uniform, 0.0, [0.5, 1.0, 1.5, 2.0], name="eta_m"),
        sigma=dist(tfd.LogNormal, -1.0, 0.5, name="sigma"),
        gamma_c=dist(tfd.Uniform, [-2.0, -3.0], [2.0, 3.0], name="gamma_c"),
        xi_c=dist(tfd.Deterministic, [0.1, 0.2], name="xi_c"),
    )
    meridian_lite.install(fallback="error")
    mmm = build_model("coefficient", **SMALL, prior=prior)
    latents, _ = fit(mmm)
    check_logp("係数の独自の事前分布", mmm, latents)

    mmm = build_model("coefficient", **SMALL)
    latents, _ = fit(mmm)
    check_logp("係数の既定の事前分布", mmm, latents)


def check_shapes():
    """ノット数を減らす、統制変数と revenue_per_kpi なし、KPI より前の広告の期間。"""
    args = dict(**SMALL, knots=10, controls=False, revenue=False, lead=6)
    stock = build_model(**args)
    stock.sample_posterior(**ARGS)
    meridian_lite.install(fallback="error")
    ours = build_model(**args)
    latents, _ = fit(ours)
    compare_structure("knots=10、統制変数なし", stock, ours)
    assert ours.model_context.n_media_times == ours.model_context.n_times + 6
    check_logp("knots=10、統制変数と revenue_per_kpi なし、広告だけの期間あり", ours, latents)


def check_fallback():
    """対応していない設定と引数は、理由を警告して本家に回る。"""
    def rf(builder, df):
        df["rf_reach"] = df["Channel0_impression"] / 2
        df["rf_frequency"] = 2.0
        df["rf_spend"] = df["Channel0_spend"]
        return builder.with_reach(
            df, reach_cols=["rf_reach"], frequency_cols=["rf_frequency"],
            rf_spend_cols=["rf_spend"], rf_channels=["rf"],
        )

    def organic(builder, df):
        return builder.with_organic_media(
            df, organic_media_cols=["Channel0_impression"], organic_media_channels=["organic"])

    def non_media(builder, df):
        return builder.with_non_media_treatments(
            df, non_media_treatment_cols=["sentiment_score_control"])

    holdout = np.zeros((5, 60), bool)
    holdout[:, -5:] = True
    period = np.zeros((60, 4), bool)
    period[20:] = True
    times = build_model(**SMALL).input_data.time.values
    prior = prior_distribution.PriorDistribution
    specs = {
        "リーチとフリークエンシー": dict(extra=rf),
        "オーガニック": dict(extra=organic),
        "広告以外の施策": dict(extra=non_media, controls=False),
        "全国モデル": dict(n_geos=1),
        "ホールドアウト": dict(holdout_id=holdout),
        "較正期間": dict(roi_calibration_period=period),
        "changepoints": dict(changepoints={"Channel0": [str(times[30])]}, knots=1),
        "ベースラインの制約": dict(allows_negative_aggregate_baseline=False),
        "地域ごとの sigma": dict(unique_sigma_for_each_geo=True),
        "hill_before_adstock": dict(hill_before_adstock=True),
        "正規の地域効果": dict(media_effects_dist="normal"),
        "幾何減衰以外": dict(adstock_decay_spec="binomial"),
        "一部チャネルだけ Hill なし": dict(saturation_spec={"Channel1": "none"}),
        "mROI": dict(prior_type="mroi"),
        "貢献度": dict(prior_type="contribution"),
        "傾きが固定値でない": dict(
            prior=prior(slope_m=dist(tfd.LogNormal, 0.0, 0.1, name="slope_m"))),
        "対応外の分布": dict(prior=prior(alpha_m=dist(tfd.Beta, 2.0, 2.0, name="alpha_m"))),
        "TruncatedNormal の範囲が無限": dict(prior=prior(ec_m=dist(
            tfd.TruncatedNormal, 0.8, 0.8, 0.1, np.inf, name="ec_m"))),
    }
    calls = {
        "current_state": dict(current_state={"sigma": 1.0}),
        "init_step_size": dict(init_step_size=1),
        "dual_averaging_kwargs": dict(dual_averaging_kwargs={"target_accept_prob": 0.9}),
        "max_energy_diff": dict(max_energy_diff=1000.0),
        "unrolled_leapfrog_steps": dict(unrolled_leapfrog_steps=2),
        "pins": dict(sigma=1.0),
        "n_adapt=0": dict(n_adapt=0),
    }
    base = dict(n_chains=2, n_adapt=10, n_burnin=5, n_keep=5, seed=1)
    meridian_lite.install()
    parent = meridian_lite._original
    real, received = parent.__call__, []
    parent.__call__ = lambda self, *a, **k: received.append((a, k))
    try:
        cases = [(n, dict(SMALL) | s, base) for n, s in specs.items()]
        cases += [(n, SMALL, base | c) for n, c in calls.items()]
        for name, model_args, call_args in cases:
            mmm = build_model(**model_args)
            meridian_lite.install()
            received.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                mmm.posterior_sampler_callable(**call_args)
            messages = [str(w.message) for w in caught if "meridian_lite" in str(w.message)]
            assert len(received) == 1 and len(messages) == 1, (name, received, messages)
            passed_args, passed = received[0]
            for key, value in call_args.items():
                if key in ("n_chains", "n_adapt", "n_burnin", "n_keep"):
                    assert value in passed_args, (name, key)
                elif key in passed:
                    assert passed[key] is value, (name, key)
                else:
                    assert any(value is a or value == a for a in passed_args), (name, key)
            print(f"{name}: {messages[0].split('この指定に対応していません: ')[1]}")

            meridian_lite.install(fallback="error")
            received.clear()
            try:
                mmm.posterior_sampler_callable(**call_args)
            except NotImplementedError:
                assert not received
            else:
                raise AssertionError(f"{name}: fallback='error' で例外にならない")
    finally:
        parent.__call__ = real
    print(f"{len(cases)} 通りすべて、警告つきで本家に回り、fallback='error' では例外")

    # 1つは、本家の推定まで実際に通す
    meridian_lite.install()
    mmm = build_model(**SMALL, holdout_id=holdout)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mmm.sample_posterior(**base)
    assert any("holdout_id" in str(w.message) for w in caught)
    assert mmm.inference_data.posterior.roi_m.shape == (2, 5, 4)
    assert "accept_ratio" in mmm.inference_data.trace  # 本家の記録
    print("ホールドアウトあり: sample_posterior() が本家で最後まで動く")


def check_interrupt():
    """Ctrl-C(SIGINT)で、推定の途中で止まる。"""
    meridian_lite.install(fallback="error")
    mmm = build_model(**SMALL)
    sent = []

    def interrupt(progress):
        if progress.draw >= 50 and not sent:
            sent.append(time.time())
            os.kill(os.getpid(), signal.SIGINT)

    try:
        mmm.sample_posterior(
            n_chains=4, n_adapt=200_000, n_burnin=0, n_keep=10, progress_callback=interrupt)
    except KeyboardInterrupt:
        waited = time.time() - sent[0]
    else:
        raise AssertionError("中断されなかった")
    assert waited < 5 and not any(t.name == "meridian_lite-nuts" for t in threading.enumerate())
    # 通知を使わない場合も同じ
    mmm = build_model(**SMALL)
    threading.Timer(2.0, os.kill, (os.getpid(), signal.SIGINT)).start()
    start = time.time()
    try:
        mmm.sample_posterior(n_chains=4, n_adapt=2_000_000, n_burnin=0, n_keep=10)
    except KeyboardInterrupt:
        total = time.time() - start
    else:
        raise AssertionError("中断されなかった")
    assert total < 15 and not any(t.name == "meridian_lite-nuts" for t in threading.enumerate())
    print(f"Ctrl-C: {waited:.2f} 秒で KeyboardInterrupt。推定のスレッドは残らない"
          f"(通知なしでは開始から {total:.1f} 秒。SIGINT は 2 秒後)")


CHECKS = {
    f.__name__.removeprefix("check_"): f
    for f in (check_basic, check_priors_roi, check_priors_coef, check_shapes, check_fallback,
              check_interrupt)
}


def main():
    if len(sys.argv) > 1:
        # 付属の確認が出す、本家の注意書きは省く
        warnings.filterwarnings("ignore", module="meridian")
        CHECKS[sys.argv[1]]()
        return 0
    start = time.time()
    env = os.environ | {"PYTHONWARNINGS": "ignore", "TF_CPP_MIN_LOG_LEVEL": "3"}
    running = {
        name: subprocess.Popen(
            [sys.executable, __file__, name], env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        for name in CHECKS
    }
    failed = []
    for name, process in running.items():
        output = process.communicate()[0]
        print(f"== {name}\n{output.rstrip()}")
        if process.returncode:
            failed.append(name)
    print(f"{'失敗: ' + ', '.join(failed) if failed else 'すべて成功'}({time.time() - start:.0f} 秒)")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(f"meridian_lite: {pathlib.Path(meridian_lite.__file__).parent}")
    sys.exit(main())

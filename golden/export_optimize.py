"""固定のサンプルから、本家 BudgetOptimizer の結果を out/optimize/*.npz に書き出す。

export.py から呼ぶ。Rust の側は tests/golden_optimize.rs で照合する。

フルファネルは、公式ノートブック Meridian_Full_Funnel.ipynb の合成と同じ計算を、本家の関数だけで
書いた Analyzer(FullFunnel)に通す。本家は、incremental_outcome を差し替えた Analyzer でも、
同じ最適化を使う。
"""
import dataclasses
import pathlib
import warnings

import numpy as np
from meridian import backend, constants
from meridian.analysis import analyzer as analyzer_lib
from meridian.analysis import optimizer as optimizer_lib
from meridian.analysis import tensors
from meridian.model import equations

# 代表的なモデル。地域別と全国の広告だけ、RF あり、全種類入り、Hill なし
CASES = [
    "roi", "roi_small", "roi_nat", "rf_geo", "rf_nat", "all_geo", "all_nat",
    "linear_geo", "linear_nat",
]
MEDIATOR = "organic0"
DATASET = ("spend", "pct_of_spend", "incremental_outcome", "effectiveness", "roi", "mroi", "cpik")
ATTRS = ("budget", "total_incremental_outcome", "total_roi", "total_cpik", "profit")


def settings(mmm, default):
    """(名前, optimize の引数, Rust に渡す値)"""
    data = mmm.input_data
    n = len(data.get_all_paid_channels())
    n_geos, n_times = len(data.geo), len(data.time)
    times = list(data.time.values)
    total = float(default.nonoptimized_data.attrs["budget"])
    roi = 0.9 * float(default.optimized_data.attrs["total_roi"])
    mroi = 0.8 * float(np.median(default.optimized_data.mroi.values[:, 0]))
    lower = np.linspace(0.05, 0.9, n)
    upper = np.linspace(1.1, 0.02, n)
    pct = np.arange(1, n + 1) / np.arange(1, n + 1).sum()
    first, last = 5, n_times - 8
    period = dict(start_date=times[first], end_date=times[last])
    chosen = dict(period)
    selected = dict(times=np.arange(first, last + 1))
    if n_geos > 1:
        geos = [0, n_geos - 1]
        chosen["selected_geos"] = [data.geo.values[g] for g in geos]
        selected["geos"] = np.array(geos)
    out = [
        ("default", {}, {}),
        ("more", dict(budget=total * 1.37), dict(budget=total * 1.37)),
        ("less", dict(budget=total * 0.55), dict(budget=total * 0.55)),
        ("bounds", dict(spend_constraint_lower=list(lower), spend_constraint_upper=list(upper)),
         dict(lower=lower, upper=upper)),
        ("target_roi", dict(fixed_budget=False, target_roi=roi), dict(target_roi=roi)),
        ("target_mroi", dict(fixed_budget=False, target_mroi=mroi), dict(target_mroi=mroi)),
        ("selection", chosen, selected),
        ("kpi", dict(use_kpi=True), dict(kpi=True)),
        ("pct_gtol", dict(pct_of_spend=list(pct), gtol=0.003, confidence_level=0.8),
         dict(pct=pct, gtol=0.003, level=0.8)),
    ]
    if data.rf_channel is not None:
        out += [
            ("historical_frequency", dict(use_optimal_frequency=False),
             dict(optimal_frequency=False)),
            ("max_frequency", dict(max_frequency=2.55), dict(max_frequency=2.55)),
        ]
    return out


def put_result(out, p, result, curves):
    for name, data in (
        ("non", result.nonoptimized_data),
        ("non_freq", result.nonoptimized_data_with_optimal_freq),
        ("opt", result.optimized_data),
    ):
        for key in DATASET:
            out[f"{p}_{name}_{key}"] = data[key].values
        out[f"{p}_{name}_attrs"] = np.array([data.attrs[key] for key in ATTRS], np.float64)
    grid = result.optimization_grid
    out[f"{p}_grid_spend"] = grid.spend_grid.values
    out[f"{p}_grid_incremental"] = grid.incremental_outcome_grid.values
    out[f"{p}_grid_step"] = np.float64(grid.spend_step_size)
    if grid.optimal_frequency is not None:
        out[f"{p}_frequency"] = np.asarray(grid.optimal_frequency, np.float64)
    if curves:
        curve = result.get_response_curves()
        out[f"{p}_multipliers"] = curve.spend_multiplier.values
        out[f"{p}_curve_spend"] = np.asarray(curve["spend"])
        out[f"{p}_curve"] = np.asarray(
            curve["incremental_outcome"].transpose("spend_multiplier", "channel", "metric"))


def optimize(out, mmm, optimizer):
    default = optimizer.optimize()
    specs = settings(mmm, default)
    out["names"] = np.array([name for name, _, _ in specs])
    for i, (name, args, rust) in enumerate(specs):
        p = f"o{i}"
        for key, value in rust.items():
            out[f"{p}_set_{key}"] = np.asarray(value)
        result = default if name == "default" else optimizer.optimize(**args)
        put_result(out, p, result, curves=name in ("default", "selection"))
    rows = out["o0_grid_spend"].shape[0]
    moved = np.abs(default.optimized_data.spend - default.nonoptimized_data.spend).values.max()
    return f"格子 {rows} 行、既定の配分の最大の変化 {moved:.0f}"


def save(name, out):
    out = {k: np.asarray(v) for k, v in out.items()}
    path = pathlib.Path(__file__).parent / "out" / "optimize" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path.stat().st_size / 1e6


def write(case, mmm):
    warnings.filterwarnings("ignore")
    analyzer = analyzer_lib.Analyzer(
        model_context=mmm.model_context, inference_data=mmm.inference_data)
    out = {}
    note = optimize(out, mmm, optimizer_lib.BudgetOptimizer(analyzer=analyzer))
    print(f"{case}: 最適化 {save(case, out):.1f}MB {note}")


class FullFunnel(analyzer_lib.Analyzer):
    """2段目の増分に、指名検索を通る分を足す。"""

    def __init__(self, first, second):
        super().__init__(model_context=second.model_context, inference_data=second.inference_data)
        self.first = analyzer_lib.Analyzer(
            model_context=first.model_context, inference_data=first.inference_data)

    def _mapped(self, new_data):
        """2段目の新しい広告量を、1段目のチャネルの並びにする。"""
        if new_data is None:
            return None
        mine, theirs = self.model_context.input_data, self.first.model_context.input_data
        out = {"time": new_data.time}
        for field, channels in (
            ("media", "media_channel"), ("reach", "rf_channel"), ("frequency", "rf_channel"),
        ):
            value = getattr(new_data, field)
            if value is not None:
                index = [list(getattr(mine, channels).values).index(c)
                         for c in getattr(theirs, channels).values]
                out[field] = backend.concatenate([value[..., i:i + 1] for i in index], axis=-1)
        return tensors.DataTensors(**out)

    def incremental_outcome(
        self, use_posterior=True, new_data=None, non_media_baseline_values=None,
        scaling_factor0=0.0, scaling_factor1=1.0, selected_geos=None, selected_times=None,
        media_selected_times=None, aggregate_geos=True, aggregate_times=True,
        inverse_transform_outcome=True, use_kpi=False, by_reach=True,
        include_non_paid_channels=True, batch_size=constants.DEFAULT_BATCH_SIZE,
    ):
        ctx = self.model_context
        scales = dict(
            scaling_factor0=scaling_factor0, scaling_factor1=scaling_factor1, by_reach=by_reach,
            aggregate_geos=False, aggregate_times=False, batch_size=batch_size)
        direct = np.array(super().incremental_outcome(
            new_data=new_data, use_kpi=True, inverse_transform_outcome=False,
            include_non_paid_channels=include_non_paid_channels, **scales))
        mediator = np.asarray(self.first.incremental_outcome(
            new_data=self._mapped(new_data), use_kpi=True, include_non_paid_channels=False,
            **scales))
        chains, draws, n_geos, n_times, _ = mediator.shape
        info = ctx.get_channel_parameters(MEDIATOR)
        posterior = self.inference_data.posterior
        alpha = posterior["alpha_om"].values[..., info.index]
        beta = posterior["beta_gom"].values[..., info.index]
        scaled = mediator / np.asarray(ctx.get_media_scaling_factor(MEDIATOR))[:, None, None]
        flat = scaled.reshape(chains * draws, n_geos, n_times, -1)
        alphas = np.repeat(alpha.reshape(-1, 1), flat.shape[-1], axis=1)
        through = np.asarray(equations.ModelEquations(ctx).adstock_hill_media(
            media=backend.to_tensor(flat), alpha=backend.to_tensor(alphas),
            ec=backend.to_tensor(np.zeros_like(alphas)),
            slope=backend.to_tensor(np.ones_like(alphas)),
            decay_functions=info.decay_spec, saturation_spec="none", n_times_output=n_times,
        )).reshape(scaled.shape) * beta[..., :, None, None]
        paid = list(ctx.input_data.get_all_paid_channels())
        for i, channel in enumerate(self.first.model_context.input_data.get_all_paid_channels()):
            direct[..., paid.index(channel)] += through[..., i]
        outcome = backend.to_tensor(direct)
        if inverse_transform_outcome:
            revenue = None if new_data is None else new_data.revenue_per_kpi
            outcome = self.inverse_outcome(
                outcome, use_kpi=self._use_kpi(use_kpi),
                revenue_per_kpi=ctx.revenue_per_kpi if revenue is None else revenue)
        return self.filter_and_aggregate_geos_and_times(
            outcome, selected_geos=selected_geos, selected_times=selected_times,
            aggregate_geos=aggregate_geos, aggregate_times=aggregate_times,
            has_media_dim=True, flexible_time_dim=True)


def write_funnel(case, first, second):
    warnings.filterwarnings("ignore")
    an = FullFunnel(first, second)
    plain = analyzer_lib.Analyzer(
        model_context=second.model_context, inference_data=second.inference_data)
    paid = list(second.input_data.get_all_paid_channels())
    out = {
        "mediator": len(paid) + list(second.input_data.organic_media_channel.values).index(MEDIATOR),
        "links": np.array([paid.index(c) for c in first.input_data.get_all_paid_channels()]),
    }
    out["draws"] = an.incremental_outcome(aggregate_geos=False, aggregate_times=False)
    out["indirect_share"] = float(
        1 - np.sum(plain.incremental_outcome(include_non_paid_channels=False))
        / np.sum(an.incremental_outcome(include_non_paid_channels=False)))
    for i, kpi in enumerate((False, True)):
        summary = an.summary_metrics(
            use_kpi=kpi, include_prior=False, include_non_paid_channels=False,
            marginal_roi_by_reach=not kpi)
        for key in ("incremental_outcome", "effectiveness", "roi", "mroi", "cpik", "mcpik"):
            value = summary[key.lower()].sel(distribution="posterior")
            out[f"summary{i}_{key}"] = value.transpose("channel", "metric").values
    freq = an.optimal_freq()
    out["freq_roi"] = freq.roi.transpose("frequency", "rf_channel", "metric").values
    out["freq_optimal"] = freq.optimal_frequency.values
    note = optimize(out, second, optimizer_lib.BudgetOptimizer(analyzer=an))
    share = out["indirect_share"]
    print(f"{case}: 最適化 {save(case, out):.1f}MB {note}、間接の割合 {share:.2f}")

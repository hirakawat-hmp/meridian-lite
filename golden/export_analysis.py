"""固定のサンプル(2チェーン × 5)から、本家 Analyzer の値を out/analysis/*.npz に書き出す。

export.py から呼ぶ。Rust の側は tests/golden_analysis.rs で照合する。
"""
import pathlib
import warnings

import arviz as az
import numpy as np
from meridian import backend, constants
from meridian.analysis import analyzer as analyzer_lib

CHAINS, DRAWS = 2, 5


def selections(mmm):
    """(geos, times, aggregate_geos, aggregate_times, use_kpi, by_reach, level)"""
    data = mmm.input_data
    n_geos, n_times = len(data.geo), len(data.time)
    geos = None if n_geos == 1 else [0, n_geos - 1]
    other = None if n_geos == 1 else list(range(1, n_geos))
    times = list(range(3, n_times - 4))
    kpi = data.revenue_per_kpi is not None and data.kpi_type != "revenue"
    return [
        (None, None, True, True, False, True, 0.9),
        (geos, times, True, True, False, False, 0.8),
        (None, None, False, False, False, True, 0.9),
        (None, times[::2], False, True, kpi, True, 0.9),
        (other, None, True, False, kpi, False, 0.9),
        (None, None, True, True, True, True, 0.9),
    ]


def add_dataset(out, prefix, dataset):
    for name, value in dataset.data_vars.items():
        value = value.transpose(
            *[d for d in ("geo", "time", "channel", "rf_channel") if d in value.dims], ...)
        if "distribution" in value.dims:
            value = value.sel(distribution="posterior")
        out[f"{prefix}_{name.lower()}"] = np.asarray(value)


def table(df, channels, index):
    """縦長の表を、[index][channel][mean, ci_lo, ci_hi] にする。"""
    df = df[(df["distribution"] == "posterior") & df[index].notna()]
    return np.stack([
        df[df["channel"] == c].sort_values(index)[["mean", "ci_lo", "ci_hi"]].to_numpy()
        for c in channels
    ], axis=1)


def attach(mmm, latents):
    """固定のサンプルを、モデルの事後分布にする。"""
    ctx = mmm.model_context
    shape = lambda v: np.asarray(v).reshape(CHAINS, DRAWS, *np.asarray(v).shape[1:])
    posterior = {
        k: shape(v) for k, v in latents.items()
        if k not in constants.UNSAVED_PARAMETERS and k != "y"
    }
    coords = ctx.create_inference_data_coords(CHAINS, DRAWS)
    dims = ctx.create_inference_data_dims()
    mmm.inference_data.extend(az.concat(*[
        az.convert_to_inference_data(posterior, coords=coords, dims=dims, group=group)
        for group in ("posterior", "prior")
    ]))


def write(case, mmm, latents, values, names):
    """latents は、名前 -> [サンプル][形] の値(固定値と、ほかから決まる値を含む)。
    values は、そのうち names の順の値を1列に並べたもの。
    """
    warnings.filterwarnings("ignore")
    ctx, data = mmm.model_context, mmm.input_data
    attach(mmm, latents)
    an = analyzer_lib.Analyzer(model_context=ctx, inference_data=mmm.inference_data)
    geo_names, time_names = list(data.geo.values), list(data.time.values)
    channels = list(data.get_all_channels())
    out = {"values": values}
    # values の中の並び。名前は、キーに入れる
    for i, name in enumerate(names):
        out[f"layout_{i:02}_{name}"] = np.asarray(latents[name])[0].size

    for name, value in an.get_rhat().items():
        out[f"rhat_{name}"] = np.asarray(value)

    ad_channels = [
        c for field in ("media_channel", "rf_channel", "organic_media_channel", "organic_rf_channel")
        if getattr(data, field) is not None for c in getattr(data, field).values
    ]
    adstock = an.adstock_decay()
    out["adstock_lags"] = np.unique(adstock["time_units"])
    out["adstock"] = table(adstock, ad_channels, "time_units")
    hill = an.hill_curves()
    out["hill"] = table(hill, ad_channels, "media_units")
    hill = hill[(hill["distribution"] == "posterior") & hill["media_units"].notna()]
    out["hill_x"] = np.stack(
        [np.sort(hill[hill["channel"] == c]["media_units"]) for c in ad_channels], axis=1)

    specs = selections(mmm)
    out["n_selections"] = len(specs)
    for i, (geos, times, agg_geos, agg_times, kpi, by_reach, level) in enumerate(specs):
        p = f"s{i}"
        if geos is not None:
            out[f"{p}_geos"] = np.array(geos)
        if times is not None:
            out[f"{p}_times"] = np.array(times)
        out[f"{p}_flags"] = np.array([not agg_geos, not agg_times, kpi, by_reach])
        out[f"{p}_level"] = level
        pick = dict(
            selected_geos=None if geos is None else [geo_names[g] for g in geos],
            selected_times=None if times is None else [time_names[t] for t in times],
        )
        keep = dict(aggregate_geos=agg_geos, aggregate_times=agg_times)

        out[f"{p}_draws"] = an.incremental_outcome(**pick, **keep, use_kpi=kpi)
        for kind, include in (("paid", False), ("all", True)):
            add_dataset(out, f"{p}_{kind}", an.summary_metrics(
                **pick, **keep, use_kpi=kpi, confidence_level=level, include_prior=False,
                include_non_paid_channels=include, marginal_roi_by_reach=by_reach))
        base = an.baseline_summary_metrics(**pick, **keep, use_kpi=kpi, confidence_level=level)
        add_dataset(out, f"{p}_base", base)
        if geos is None and times is None:
            eva = an.expected_vs_actual_data(
                **keep, use_kpi=kpi, confidence_level=level)
            for name in ("expected", "baseline"):
                out[f"{p}_eva_{name}"] = np.asarray(eva[name].sel(evaluation_set="All Data"))
            out[f"{p}_eva_actual"] = np.asarray(eva["actual"])
        out[f"{p}_accuracy"] = np.asarray(
            an.predictive_accuracy(**pick, use_kpi=kpi)["value"])
        curve = an.response_curves(
            **pick, use_kpi=kpi, confidence_level=level, by_reach=by_reach)
        out[f"{p}_curve_spend"] = np.asarray(curve["spend"])
        out[f"{p}_curve"] = np.asarray(
            curve["incremental_outcome"].transpose("spend_multiplier", "channel", "metric"))
        out[f"{p}_multipliers"] = np.asarray(curve["spend_multiplier"])
        if ctx.n_rf_channels and i in (0, 1, 3):
            freq = an.optimal_freq(**pick, use_kpi=kpi, confidence_level=level)
            out[f"{p}_freq_grid"] = np.asarray(freq["frequency"])
            out[f"{p}_freq_roi"] = np.asarray(
                freq["roi"].transpose("frequency", "rf_channel", "metric"))
            for name, value in freq.data_vars.items():
                if name.startswith("optim"):
                    out[f"{p}_freq_{name}"] = np.asarray(value)

    out["channels"] = np.array(channels)
    out = {k: np.asarray(v) for k, v in out.items()}
    narrow = sorted(k for k, v in out.items() if v.dtype == np.float32)
    path = pathlib.Path(__file__).parent / "out" / "analysis" / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    print(f"{case}: 分析 {path.stat().st_size / 1e6:.1f}MB f32={narrow[:5]}({len(narrow)} 個)")

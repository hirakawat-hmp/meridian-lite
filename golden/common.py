"""付属の模擬データから本家のモデルを作る。"""
import pathlib

import numpy as np
import pandas as pd
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

CSV = pathlib.Path(__file__).parent / "data" / "geo_media.csv"


# 付属データにない種類。名前は、チャネル名か列名
RF, ORGANIC, ORGANIC_RF = ["rf0", "rf1"], ["organic0", "organic1"], ["orf0"]
NON_MEDIA = ["price", "promo"]
ALL_TYPES = ("rf", "organic", "organic_rf", "non_media")


def synthesize(df):
    """付属データから、ほかの種類の列を作る。乱数の種は固定なので、毎回同じ値になる。"""
    df = df.copy()
    rng = np.random.default_rng(0)
    n = len(df)
    for i, name in enumerate(RF + ORGANIC_RF):
        on = rng.random(n) > 0.1
        df[f"{name}_reach"] = df[f"Channel{i}_impression"] * rng.uniform(0.2, 0.6, n) * on
        df[f"{name}_frequency"] = (1 + rng.gamma(2.0, 1.0, n)) * on
        df[f"{name}_spend"] = df[f"Channel{i}_spend"] * rng.uniform(0.5, 1.5, n)
    for i, name in enumerate(ORGANIC):
        df[name] = df[f"Channel{i + 2}_impression"] * rng.lognormal(-1.0, 0.7, n) * (rng.random(n) > 0.2)
    df["price"] = 10 + rng.normal(0, 1, n)
    df["promo"] = (rng.random(n) > 0.8).astype(float)
    return df


def build_model(prior_type="roi", n_geos=None, n_times=None, *, controls=True, revenue=True,
                lead=0, extra=None, media=True, add=(), kpi_type="non_revenue", change=None,
                post=None, **spec_args):
    """extra は (builder, df) を受けて builder を返す。spec_args は ModelSpec にそのまま渡す。
    lead は、先頭の何期間を広告だけの期間(KPI の期間より前)にするか。
    add は ALL_TYPES のうち足す種類。media=False なら、付属の広告を使わない。
    change は列を作った後の df を、post は組み立てた InputData を、受け取って直すもの。
    n_geos が付属データより多いときは、地域を値をずらして複製する。
    """
    df = pd.read_csv(CSV)
    if n_geos and n_geos > df["geo"].nunique():
        rng = np.random.default_rng(1)
        copies = [df]
        for k in range(1, -(-n_geos // df["geo"].nunique())):
            copy = df.assign(geo=df["geo"] + f"_{k}")
            for column in df.columns.drop(["geo", "time"]):
                if column != "population":
                    copy[column] = df[column] * rng.uniform(0.8, 1.2, len(df))
            copies.append(copy)
        df = pd.concat(copies, ignore_index=True)
    df = synthesize(df)
    if n_geos:
        df = df[df["geo"].isin(df["geo"].unique()[:n_geos])]
    if n_times:
        df = df[df["time"].isin(sorted(df["time"].unique())[:n_times])]
    channels = [f"Channel{i}" for i in range(4)]
    if lead:
        early = df["time"].isin(sorted(df["time"].unique())[:lead])
        df.loc[early, [
            "conversions", "revenue_per_conversion",
            "competitor_activity_score_control", "sentiment_score_control",
            *(f"{c}_spend" for c in [*channels, *RF, *ORGANIC_RF]), *NON_MEDIA,
        ]] = np.nan
    if change:
        df = change(df)
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type=kpi_type,
        default_kpi_column="conversions",
        default_revenue_per_kpi_column="revenue_per_conversion",
    ).with_kpi(df).with_population(df)
    if media:
        builder = builder.with_media(
            df,
            media_cols=[f"{c}_impression" for c in channels],
            media_spend_cols=[f"{c}_spend" for c in channels],
            media_channels=channels,
        )
    if "rf" in add:
        builder = builder.with_reach(
            df, reach_cols=[f"{c}_reach" for c in RF],
            frequency_cols=[f"{c}_frequency" for c in RF],
            rf_spend_cols=[f"{c}_spend" for c in RF], rf_channels=RF,
        )
    if "organic" in add:
        builder = builder.with_organic_media(
            df, organic_media_cols=ORGANIC, organic_media_channels=ORGANIC)
    if "organic_rf" in add:
        builder = builder.with_organic_reach(
            df, organic_reach_cols=[f"{c}_reach" for c in ORGANIC_RF],
            organic_frequency_cols=[f"{c}_frequency" for c in ORGANIC_RF],
            organic_rf_channels=ORGANIC_RF,
        )
    if "non_media" in add:
        builder = builder.with_non_media_treatments(df, non_media_treatment_cols=NON_MEDIA)
    if revenue:
        builder = builder.with_revenue_per_kpi(df)
    if controls:
        builder = builder.with_controls(
            df,
            control_cols=["competitor_activity_score_control", "sentiment_score_control"],
        )
    if extra:
        builder = extra(builder, df)
    model_spec = spec.ModelSpec(media_prior_type=prior_type, **spec_args)
    data = builder.build()
    if post:
        data = post(data)
    return model.Meridian(input_data=data, model_spec=model_spec)


# ほかの種類を足したケース。それぞれ、地域別(_geo)と全国(_nat)を作る。
TYPE_CASES = {
    "all": dict(add=ALL_TYPES, lead=5),
    **{name: dict(add=(name,)) for name in ALL_TYPES},
    # revenue_per_kpi がないと、ROI の事前分布は、成果への貢献から決めたものになる
    "rf": dict(add=("rf",), revenue=False),
    "linear": dict(add=ALL_TYPES, saturation_spec={
        "Channel1": "none", "rf1": "none", "organic0": "none", "orf0": "none"}),
    "rf_only": dict(add=("rf",), media=False),
    # 種類ごとに違う事前分布。広告以外の施策の基準の値と、人口での割り算も指定する
    "mixed": dict(
        add=ALL_TYPES, prior_type="coefficient", rf_prior_type="roi",
        organic_media_prior_type="coefficient", organic_rf_prior_type="contribution",
        non_media_treatments_prior_type="coefficient",
    ),
    "mixed2": dict(
        add=ALL_TYPES, rf_prior_type="coefficient",
        organic_media_prior_type="contribution", organic_rf_prior_type="coefficient",
        non_media_baseline_values={"price": 9.0, "promo": "max"},
        population_scaled_non_media_channels=["promo"],
    ),
}

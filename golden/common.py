"""付属の模擬データから本家のモデルを作る。"""
import pathlib

import numpy as np
import pandas as pd
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

CSV = pathlib.Path(__file__).parent / "data" / "geo_media.csv"


def build_model(prior_type="roi", n_geos=None, n_times=None, *, controls=True, revenue=True,
                lead=0, extra=None, **spec_args):
    """extra は (builder, df) を受けて builder を返す。spec_args は ModelSpec にそのまま渡す。
    lead は、先頭の何期間を広告だけの期間(KPI の期間より前)にするか。
    """
    df = pd.read_csv(CSV)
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
            *(f"{c}_spend" for c in channels),
        ]] = np.nan
    builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
        kpi_type="non_revenue",
        default_kpi_column="conversions",
        default_revenue_per_kpi_column="revenue_per_conversion",
    ).with_kpi(df).with_population(df).with_media(
        df,
        media_cols=[f"{c}_impression" for c in channels],
        media_spend_cols=[f"{c}_spend" for c in channels],
        media_channels=channels,
    )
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
    return model.Meridian(input_data=builder.build(), model_spec=model_spec)

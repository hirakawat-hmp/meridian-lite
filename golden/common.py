"""付属の模擬データから本家のモデルを作る。"""
import pathlib

import pandas as pd
from meridian.data import data_frame_input_data_builder
from meridian.model import model, spec

CSV = pathlib.Path(__file__).parent / "data" / "geo_media.csv"


def build_model(prior_type="roi", n_geos=None, n_times=None):
    df = pd.read_csv(CSV)
    if n_geos:
        df = df[df["geo"].isin(df["geo"].unique()[:n_geos])]
    if n_times:
        df = df[df["time"].isin(sorted(df["time"].unique())[:n_times])]
    channels = [f"Channel{i}" for i in range(4)]
    data = (
        data_frame_input_data_builder.DataFrameInputDataBuilder(
            kpi_type="non_revenue",
            default_kpi_column="conversions",
            default_revenue_per_kpi_column="revenue_per_conversion",
        )
        .with_kpi(df)
        .with_revenue_per_kpi(df)
        .with_population(df)
        .with_controls(
            df,
            control_cols=["competitor_activity_score_control", "sentiment_score_control"],
        )
        .with_media(
            df,
            media_cols=[f"{c}_impression" for c in channels],
            media_spend_cols=[f"{c}_spend" for c in channels],
            media_channels=channels,
        )
        .build()
    )
    return model.Meridian(input_data=data, model_spec=spec.ModelSpec(media_prior_type=prior_type))

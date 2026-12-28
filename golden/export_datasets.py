"""検証とベンチマークで使い回す CSV を out/datasets/ に書き出す。

`.github/workflows/datasets.yml` が、これを GitHub のリリースに置く。大きさ、列、使い方は README.md。
本家のモデルも組み立てるので、本家が受け付けないデータなら、ここで失敗する。
"""
import pathlib

import numpy as np

from common import ALL_TYPES, NON_MEDIA, ORGANIC_RF, RF, build_model

OUT = pathlib.Path(__file__).parent / "out" / "datasets"
# 大きさ: (地域の数, 週の数)
SIZES = {"small": (5, 52), "medium": (20, 156), "large": (40, 156)}
# medium の地域をまとめた、地域のない全国データ
NATIONAL = "medium"
CHANNELS = [*(f"Channel{i}" for i in range(4)), "Search"]
CONTROLS = ["competitor_activity_score_control", "sentiment_score_control", "gqv"]


def add_search(df):
    """検索クエリ量(gqv)と検索広告(Search)を足す。

    検索の需要が、検索広告と KPI の両方を増やす(交絡)。検索広告そのものは KPI を増やさない。
    gqv を統制変数に入れないと、検索広告の効果を大きく見積もる。
    """
    rng = np.random.default_rng(2)
    week = df["time"].rank(method="dense").to_numpy().astype(int) - 1
    # 需要は、年の周期、全国で共通のゆっくりした変動、地域ごとの変動の合計
    drift = np.zeros(week.max() + 1)
    for t in range(1, len(drift)):
        drift[t] = 0.9 * drift[t - 1] + rng.normal(0, 0.3)
    demand = np.exp(0.2 * (np.sin(2 * np.pi * week / 52) + drift[week] + rng.normal(0, 0.5, len(df))))
    population = df["population"].to_numpy()
    gqv = (0.05 * population * demand).round()
    impression = (0.3 * gqv * rng.lognormal(0, 0.3, len(df))).round()
    return df.assign(
        gqv=gqv,
        Search_impression=impression,
        Search_spend=impression * rng.uniform(0.8, 1.2, len(df)),
        conversions=(df["conversions"] + 120 * gqv).round(),
    )


def to_national(df):
    """全地域を1つにまとめる。量は合計、単価は KPI で、統制変数と施策は人口で重みを付けた平均。"""
    keys = df["time"]

    def mean(column, weight):
        return (df[column] * weight).groupby(keys).sum() / weight.groupby(keys).sum()

    averages = {c: mean(c, df["population"]) for c in [*CONTROLS, *NON_MEDIA] if c != "gqv"}
    averages["revenue_per_conversion"] = mean("revenue_per_conversion", df["conversions"])
    for c in RF + ORGANIC_RF:
        averages[f"{c}_frequency"] = mean(f"{c}_frequency", df[f"{c}_reach"])
    return df.groupby("time").sum(numeric_only=True).assign(**averages).reset_index()[
        [c for c in df.columns if c not in ("geo", "population")]]


def write(name, national=False):
    n_geos, n_times = SIZES[name]

    def change(df):
        df = add_search(df)
        assert (df["geo"].nunique(), df["time"].nunique(), len(df)) == (n_geos, n_times, n_geos * n_times)
        if national:
            df = to_national(df)
        df.to_csv(OUT / f"{'national' if national else name}.csv", index=False)
        assert np.isfinite(df.select_dtypes("number")).all(axis=None)
        # 全国の人口は、本家では 1 にする
        return df.assign(population=1.0) if national else df

    def extra(builder, df):
        return builder.with_media(
            df, media_cols=[f"{c}_impression" for c in CHANNELS],
            media_spend_cols=[f"{c}_spend" for c in CHANNELS], media_channels=CHANNELS,
        ).with_controls(df, control_cols=CONTROLS)

    build_model(
        n_geos=n_geos, n_times=n_times, add=ALL_TYPES, change=change, extra=extra, media=False,
        controls=False, control_population_scaling_id=np.array([c == "gqv" for c in CONTROLS]),
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SIZES:
        write(name)
    write(NATIONAL, national=True)

"""効果の正解が分かる、フルファネルの CSV を out/datasets/ に書き出す。構造と列は README.md。

funnel.csv は 20 地域 × 156 週、funnel_national.csv は全地域の合計。正解値は *_truth.csv。
すべて乱数で作り、付属の模擬データは使わない。式は Meridian と同じ形(Adstock → Hill)にする。
"""
import numpy as np
import pandas as pd

from export_datasets import OUT

N_GEOS, N_TIMES, MAX_LAG = 20, 156, 8
REVENUE_PER_CONVERSION = 10_000
# KPI の合計に対する割合、ROI、Adstock の減衰、Hill の半飽和点(0 を除く中央値が 1)
CHANNELS = {
    "TV": dict(direct=0.05, indirect=0.05, roi=1.2, alpha=0.6, ec=1.2),
    "Video": dict(direct=0.04, indirect=0.04, roi=1.8, alpha=0.4, ec=1.0),
    "Display": dict(direct=0.05, indirect=0.0, roi=1.0, alpha=0.3, ec=1.0),
    "GenericSearch": dict(direct=0.07, indirect=0.0, roi=2.5, alpha=0.1, ec=1.5),
}
# 指名検索の量のうち、テレビと動画が増やす割合。残りは広告がなくても起きる
BRAND_FROM_ADS = 0.3
BRAND_ALPHA = 0.2
# 指名ワードの検索広告の費用の、売上に対する割合
BRAND_ADS_COST = 0.02


def adstock(x, alpha):
    weights = alpha ** np.arange(MAX_LAG + 1)
    padded = np.pad(x, ((0, 0), (MAX_LAG, 0)))
    lagged = [padded[:, MAX_LAG - k:padded.shape[1] - k] for k in range(MAX_LAG + 1)]
    return np.tensordot(weights / weights.sum(), lagged, 1)


def generate():
    """`[地域][週]` の表と、正解の {広告: (直接, 間接)} を返す。正解は KPI の件数。"""
    rng = np.random.default_rng(3)
    shape = (N_GEOS, N_TIMES)
    population = np.round(rng.lognormal(13.5, 0.6, (N_GEOS, 1)))
    week = np.arange(N_TIMES)

    # 一般の検索の需要。年の周期、全国で共通のゆっくりした変動、地域ごとの変動
    drift = np.zeros(N_TIMES)
    for t in range(1, N_TIMES):
        drift[t] = 0.9 * drift[t - 1] + rng.normal(0, 0.3)
    demand = np.exp(0.15 * (np.sin(2 * np.pi * week / 52) + drift + rng.normal(0, 0.5, shape)))

    # 人口あたりの広告量。テレビは数週間ずつまとめて出し、動画はその一部が重なる
    def noise(scale):
        return rng.lognormal(0, scale, shape)

    def flights(on, off):
        out = np.zeros(N_TIMES)
        t = int(rng.integers(0, off))
        while t < N_TIMES:
            length = int(rng.integers(on // 2, on + 1))
            out[t:t + length] = rng.uniform(0.5, 1.5)
            t += length + int(rng.integers(off // 2, off + 1))
        return out

    tv = flights(6, 8)
    exposure = {
        "TV": tv * noise(0.4),
        "Video": (0.2 + 0.4 * tv + flights(8, 6)) * noise(0.4),
        "Display": np.exp(0.3 * np.convolve(rng.normal(0, 1, N_TIMES), np.ones(4) / 2, "same")) * noise(0.4),
        # 一般ワードの検索広告は、需要が多い週に増える
        "GenericSearch": demand**2 * noise(0.4),
    }
    exposure = {c: x / np.median(x[x > 0]) for c, x in exposure.items()}

    # 人口あたりの効果の形。大きさは、下で割合に合わせる
    def response(channel):
        p = CHANNELS[channel]
        x = adstock(exposure[channel], p["alpha"])
        return x / (x + p["ec"])

    shapes = {c: response(c) for c in CHANNELS}

    def scaled(values, total):
        """人口をかけ、合計を total にする。"""
        values = population * values
        return values * total / values.sum()

    def by_geo():
        return rng.lognormal(0, 0.2, (N_GEOS, 1))

    total = 0.004 * population.sum() * N_TIMES  # KPI。1人あたり週 0.004 件
    brand_total = 0.02 * population.sum() * N_TIMES  # 指名検索

    indirect_total = sum(p["indirect"] for p in CHANNELS.values())
    brand_ads = {
        c: scaled(shapes[c] * by_geo(), brand_total * BRAND_FROM_ADS * p["indirect"] / indirect_total)
        for c, p in CHANNELS.items() if p["indirect"]
    }
    brand_base = scaled(by_geo() * demand, brand_total * (1 - BRAND_FROM_ADS))
    brand = np.round(np.maximum(brand_base + sum(brand_ads.values()) + 0.05 * brand_base * rng.normal(0, 1, shape), 0))

    # 指名検索1件が増やす KPI。間接の合計が、決めた割合になる
    per_search = indirect_total * total / sum(adstock(b, BRAND_ALPHA).sum() for b in brand_ads.values())
    truth = {}
    for c, p in CHANNELS.items():
        direct = scaled(shapes[c] * by_geo(), total * p["direct"])
        indirect = per_search * adstock(brand_ads[c], BRAND_ALPHA) if c in brand_ads else np.zeros(shape)
        truth[c] = (direct, indirect)
    truth["BrandSearch"] = (np.zeros(shape), np.zeros(shape))
    # 広告によらない指名検索から来る分も、ベースラインに入る
    from_base = per_search * adstock(brand - sum(brand_ads.values()), BRAND_ALPHA)
    ads = sum(d + i for d, i in truth.values())
    other = scaled(by_geo() * (0.5 + 0.5 * demand), total - ads.sum() - from_base.sum())
    baseline = from_base + other
    expected = baseline + ads
    kpi = np.round(expected * (1 + rng.normal(0, 0.04, shape)))
    assert (kpi > 0).all() and (baseline > 0).all()

    columns = {
        "conversions": kpi,
        "revenue_per_conversion": np.full(shape, float(REVENUE_PER_CONVERSION)),
        "population": np.broadcast_to(population, shape),
        "gqv": np.round(0.05 * population * demand),
        "brand_search": brand,
    }
    revenue = total * REVENUE_PER_CONVERSION
    impressions = {c: np.round(3 * population * exposure[c]) for c in CHANNELS}
    cost = {c: revenue * (p["direct"] + p["indirect"]) / p["roi"] for c, p in CHANNELS.items()}
    # 指名ワードの検索広告は、指名検索の量に応じて増えるだけで、KPI を増やさない
    impressions["BrandSearch"] = np.round(0.4 * brand * noise(0.15))
    cost["BrandSearch"] = revenue * BRAND_ADS_COST
    for c, x in impressions.items():
        spend = x * rng.uniform(0.9, 1.1, shape)
        columns[f"{c}_impression"] = x
        columns[f"{c}_spend"] = np.round(spend * cost[c] / spend.sum())
    return columns, truth, baseline


def main():
    columns, truth, baseline = generate()
    geos = [f"Geo{g:02}" for g in range(N_GEOS)]
    times = pd.date_range("2022-01-03", periods=N_TIMES, freq="7D").strftime("%Y-%m-%d")
    index = pd.MultiIndex.from_product([geos, times], names=["geo", "time"])
    data = pd.DataFrame({c: v.ravel() for c, v in columns.items()}, index=index)
    answers = pd.DataFrame(
        {f"{c}_{kind}": v.ravel() for c, pair in truth.items() for kind, v in zip(("direct", "indirect"), pair)}
        | {"baseline": baseline.ravel()}, index=index)

    OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / "funnel.csv")
    answers.to_csv(OUT / "funnel_truth.csv")
    data.groupby("time").sum().assign(revenue_per_conversion=float(REVENUE_PER_CONVERSION)).drop(
        columns="population").to_csv(OUT / "funnel_national.csv")
    answers.groupby("time").sum().to_csv(OUT / "funnel_national_truth.csv")


if __name__ == "__main__":
    main()

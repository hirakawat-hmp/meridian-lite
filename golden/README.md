# golden

本家 Meridian 2.3.0 の環境と、照合に使う正解データの書き出し。

```sh
cd golden
uv sync
uv run python export.py            # 全部のケースを out/*.npz に。4つずつ並列で約3分
uv run python export.py all_geo    # 1つだけ。roi、coef、*_small、large と、common.py の TYPE_CASES の _geo、_nat、前処理の端の条件の prep_*
uv run python export_media.py      # out/media.npz。Adstock と Hill の端の条件
uv run python export_csv.py        # out/all_geo.csv と all_nat.csv。CSV の読み込みの照合に使う
uv run python export_datasets.py   # out/datasets/ に 検証用の CSV。下の「検証用データ」
uv run python check_golden.py      # 正解データを NumPy だけで検算(全部の書き出し後)
uv run python truth.py             # 勾配が桁落ちする成分を、60桁の十進数で計算し直す
uv run python memory.py stock geo  # CSV からレポートまでの最大メモリ。使い方はファイルの先頭
uv run python profile_stock.py     # 本家の勾配の時間と回数。large を付けると、大きいモデルの時間
```

差し替えの確認は、wheel を入れてから実行する。`uv sync` や `--no-sync` のない `uv run` は wheel を消すので、入れた後は `--no-sync` を付ける。

```sh
# golden/ で実行する。Rust を変えたら、この2行をやり直す
uvx maturin build --release -m ../meridian-rs/crates/meridian-py/Cargo.toml -i .venv/bin/python -o ../target/wheels
uv pip install --reinstall --no-deps ../target/wheels/meridian_lite-*.whl
uv run --no-sync python check_install.py          # 全部。約1分半
uv run --no-sync python check_install.py base     # 組ごと(base、geo、nat)。どれも1分以内
uv run --no-sync python check_install.py basic    # 1つだけ(basic、priors_types、fallback、all_geo、rf_nat など)
```

各ケースには生の入力、設定、本家の前処理の値も入る。Rust の前処理と後処理は `tests/golden_prepare.rs` が照合する。

`export.py` は、固定のサンプル(2チェーン × 5)から本家の `Analyzer` で求めた値も `out/analysis/*.npz` に書き出す(`export_analysis.py`。`large` を除く)。Rust の分析は `tests/golden_analysis.rs` が照合する。

代表的なモデルとフルファネルの2本(`funnel_*`)では、本家の予算最適化の結果を `out/optimize/*.npz` にも書き出し(`export_optimize.py`)、`tests/golden_optimize.rs` が照合する。

`data/geo_media.csv` は Meridian に付属する模擬データ(Apache-2.0、https://github.com/google/meridian)。リーチとフリークエンシー、オーガニック、広告以外の施策は付属しないので、`common.py` の `synthesize` が、乱数の種を固定してこのデータから作る。`out/` は git に入れず、上のコマンドで作り直す。

## 検証用データ

ベンチマークなどで使い回す CSV を、`dataset-v1` のようなタグのリリースに置く。Actions の成果物と違い、保持期限がない。

| ファイル | 地域 × 週 | 用途 |
|---|---|---|
| `small.csv` | 5 × 52 | 動作確認だけ。**1年分しかないので、収束の判定やモデルの良し悪しの判断には使わない** |
| `medium.csv` | 20 × 156 | 普段の比較 |
| `large.csv` | 40 × 156 | 重い条件での速さとメモリの比較 |
| `national.csv` | 地域なし × 156 | 地域のデータがない場合。`medium.csv` の全地域をまとめたもの |

列は次のとおり。`national.csv` には `geo` と `population` がない。

| 種類 | 列 |
|---|---|
| 地域、週、人口 | `geo`、`time`、`population` |
| KPI、単価 | `conversions`、`revenue_per_conversion` |
| 広告 | `Channel0`〜`Channel3` と `Search`(検索広告)の `_impression`、`_spend` |
| リーチとフリークエンシー | `rf0`、`rf1` の `_reach`、`_frequency`、`_spend` |
| オーガニック | `organic0`、`organic1` |
| オーガニックのリーチとフリークエンシー | `orf0` の `_reach`、`_frequency`(`orf0_spend` は使わない) |
| 広告以外の施策 | `price`、`promo` |
| 統制変数 | `competitor_activity_score_control`、`sentiment_score_control`、`gqv`(検索クエリ量) |

- `gqv` は検索の需要を表し、`Search` と KPI の両方を増やす。`Search` そのものは KPI を増やさない。`gqv` を統制変数に入れないと、`Search` の効果を大きく見積もる。
- `gqv` は件数なので、人口で割る指定をする(本家は `control_population_scaling_id`、Rust は `population_scaled_controls`)。[公式の説明](https://developers.google.com/meridian/docs/advanced-modeling/paid-search-modeling)に沿う。
- `national.csv` はデータ点が少なく、推定の幅が広い。地域別より精度が落ちる前提で見る。
- KPI が売上でなく、単価も分からない場合を試すときは、`revenue_per_conversion` を指定せずに読む。
- リーチ、オーガニック、広告以外の施策は、KPI に影響しない合成の列。付属の広告の本当の ROI も分からない。推定が正解に近いかは測れない。
- 作るときは、Actions の `datasets` を手動で動かし、版を入れる。同じ版は上書きできない。中身を変えたら版を上げる。
- 使うときは、版を指定して取る。ワークフローでは `GH_TOKEN: ${{ github.token }}` が要る。

```sh
gh release download dataset-v1 --repo hirakawat-hmp/meridian-lite --pattern medium.csv
```

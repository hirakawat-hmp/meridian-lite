# クラスと API の構成

本家 Meridian の公開クラスと、使う側から見た API をまとめる。計算の中身は[モデルの数式](model.md)、[事後分布の推定](sampling.md)、[分析と予算最適化](analysis.md)にある。

## 使う流れ

公式の `demo/Meridian_Getting_Started.ipynb` を縮めたもの。**データを作る → モデルを作る → 推定する → 分析する → 最適化する**の順に、前の結果を次のクラスへ渡す。

```python
# 1. データ
builder = data_frame_input_data_builder.DataFrameInputDataBuilder(
    kpi_type="non_revenue",
    default_kpi_column="conversions",
    default_revenue_per_kpi_column="revenue_per_conversion",
)
data = (
    builder.with_kpi(df)
    .with_revenue_per_kpi(df)
    .with_population(df)
    .with_controls(df, control_cols=[...])
    .with_media(df, media_cols=[...], media_spend_cols=[...], media_channels=[...])
    .build()
)                                                    # InputData

# 2. モデルの設定
prior = prior_distribution.PriorDistribution(roi_m=...)
mmm = model.Meridian(input_data=data, model_spec=spec.ModelSpec(prior=prior))

# 3. 推定。戻り値はなく、結果は mmm.inference_data に入る
mmm.sample_prior(500)
mmm.sample_posterior(n_chains=10, n_adapt=1000, n_burnin=500, n_keep=1000, seed=0)

# 4. 分析
a = analyzer.Analyzer(
    model_context=mmm.model_context,
    inference_data=mmm.inference_data,
)
a.roi()              # (chain, draw, channel) の配列
a.summary_metrics()  # xarray.Dataset

# 5. 予算最適化
result = optimizer.BudgetOptimizer(mmm).optimize()   # OptimizationResults
result.optimized_data                                # xarray.Dataset
```

## クラスの関係

矢印は「上が下を使う」。主なものだけを描いた。`Meridian`、`Analyzer`、Sampler は `ModelContext` も直接使う。`InputData` は Builder が作る。

```mermaid
flowchart TD
  V["図・レポート・診断"] --> A[Analyzer]
  O[BudgetOptimizer] --> A
  M[Meridian] --> PS["PosteriorMCMCSampler<br>PriorDistributionSampler"]
  A --> ME[ModelEquations]
  PS --> ME
  ME --> MC[ModelContext]
  MC --> ID[InputData]
  MC --> MS[ModelSpec]
  MS --> PD[PriorDistribution]
```

**`Meridian` は窓口で、計算の本体ではない。** 前処理は `ModelContext`、数式は `ModelEquations`、推定は `PosteriorMCMCSampler` が受け持つ。`Meridian` にある `adstock_hill_media()` や `calculate_beta_x()` などの計算メソッドは、廃止予定になっている。

`Analyzer` に要るのは `ModelContext` と推定結果だけで、`Meridian` 本体はなくても作れる。

## data: 入力

| クラスと場所 | 役割 |
|---|---|
| `InputData`<br>`data/input_data.py` | 検査済みの入力をまとめた入れ物。中身は xarray |
| `DataFrameInputDataBuilder`<br>`data/data_frame_input_data_builder.py` | DataFrame から組み立てる。公式デモはこれを使う |
| `NDArrayInputDataBuilder`<br>`data/nd_array_input_data_builder.py` | NumPy 配列から組み立てる |
| `CsvDataLoader`、`DataFrameDataLoader`、`XrDatasetDataLoader`<br>`data/load.py` | `load()` で `InputData` を返す、もう1つの読み込み方。列名は `CoordToColumns` で対応づける |

2つの Builder は同じメソッドを持つ。`with_kpi`、`with_population`、`with_revenue_per_kpi`、`with_controls`、`with_media`、`with_reach`、`with_organic_media`、`with_organic_reach`、`with_non_media_treatments`、最後に `build`。

`InputData` の主な項目:

| 項目 | 形 | 必須 |
|---|---|---|
| `kpi` | (地域, 時間) | はい |
| `kpi_type` | `"revenue"` か `"non_revenue"` | はい |
| `population` | (地域) | はい |
| `controls` | (地域, 時間, 統制変数) | |
| `revenue_per_kpi` | (地域, 時間) | |
| `media` | (地域, 広告の時間, チャネル) | |
| `media_spend` | (地域, 時間, チャネル) か (チャネル) | `media` があれば必須 |

ほかに、リーチとフリークエンシー(`reach`、`frequency`、`rf_spend`)、オーガニック(`organic_*`)、広告以外の施策(`non_media_treatments`)がある。

「広告の時間」は KPI の時間より長くてよい。KPI より前の広告も、Adstock で効くため。

## model: モデルと推定

### 使う側が触るもの

| クラスと場所 | 役割 |
|---|---|
| `Meridian`<br>`model/model.py` | 入口。データ、設定、推定結果を持つ |
| `ModelSpec`<br>`model/spec.py` | モデルの設定 |
| `PriorDistribution`<br>`model/prior_distribution.py` | パラメータごとの事前分布 |

`Meridian` の主なメソッド:

| メソッド | すること |
|---|---|
| `sample_prior(n_draws, seed)` | 事前分布から引く |
| `sample_posterior(n_chains, n_adapt, n_burnin, n_keep, seed, ...)` | NUTS で事後分布から引く |
| `review()` | 推定結果の自動点検 |
| `sample_posterior_and_review(...)` | 上の2つを続けて行う |
| `posterior_thinning(...)` | 事後サンプルを間引く |

`ModelSpec` の主な設定:

| 項目 | 既定値 | 意味 |
|---|---|---|
| `prior` | `PriorDistribution()` | 事前分布 |
| `media_effects_dist` | 対数正規 | 地域ごとの広告効果の分布 |
| `media_prior_type` | `None`(ROI として扱う) | 事前分布を ROI、mROI、貢献度、係数のどれに置くか |
| `max_lag` | 8 | Adstock でさかのぼる期間 |
| `hill_before_adstock` | `False` | Hill を先にかけるか |
| `knots` | `None` | 時間変化のノット。数か位置で指定。`None` なら地域別モデルは期間の数、全国モデルは1 |
| `enable_aks` | `False` | ノットの自動選択 |
| `adstock_decay_spec` | 幾何減衰 | 減衰の形 |
| `saturation_spec` | Hill | 飽和の形 |
| `unique_sigma_for_each_geo` | `False` | 誤差の大きさを地域ごとに変えるか |
| `holdout` | `None` | 検証用に除く観測(`HoldoutSpec`)。以前の `holdout_id` は廃止予定 |

`PriorDistribution` は、`roi_m`、`alpha_m`、`ec_m`、`slope_m`、`eta_m`、`gamma_c`、`xi_c`、`knot_values`、`tau_g_excl_baseline`、`sigma` などの項目に確率分布を入れる。末尾は対象を表し、`_m` は広告、`_rf` はリーチとフリークエンシー、`_om` と `_orf` はオーガニック、`_c` は統制変数、`_n` は広告以外の施策。

### 中で動くもの

| クラス・関数と場所 | 役割 |
|---|---|
| `ModelContext`<br>`model/context.py` | 前処理済みの配列、次元の数、ノットなどを計算して持つ |
| `ModelEquations`<br>`model/equations.py` | Adstock と Hill の適用、ROI から係数の逆算 |
| `AdstockTransformer`、`HillTransformer`<br>`model/adstock_hill.py` | 広告の変換。`forward(media)` |
| `MediaTransformer`、`KpiTransformer`、`CenteringAndScalingTransformer`<br>`model/transformers.py` | スケーリング。`forward` と `inverse` |
| `KnotInfo`、`get_knot_info()`<br>`model/knots.py` | ノットの位置と重み |
| `PriorDistributionSampler`、`PosteriorMCMCSampler`<br>`model/prior_sampler.py`、`model/posterior_sampler.py` | サンプリング。インスタンスを関数のように呼ぶ |

### 推定結果: `inference_data`

ArviZ の `InferenceData`。`prior`、`posterior`、`trace`、`sample_stats` のグループに分かれる。どのパラメータも先頭の軸は (chain, draw) で、その後ろに次の軸が付く。

| パラメータ | 後ろの軸 |
|---|---|
| `mu_t` | 時間 |
| `knot_values` | ノット |
| `tau_g` | 地域 |
| `beta_gm` | 地域, チャネル |
| `gamma_gc` | 地域, 統制変数 |
| `roi_m`、`alpha_m`、`ec_m` など | チャネル |
| `sigma` | なし。地域ごとの設定なら地域 |

## analysis: 分析と最適化

### `Analyzer`(`analysis/analyzer.py`)

**分析の数字はほぼすべてここで計算される。** 図、レポート、最適化もこれを呼ぶ。

| メソッド | 返すもの |
|---|---|
| `expected_outcome` | 期待される成果 |
| `incremental_outcome` | 広告による増分。ほかの指標の土台 |
| `roi`、`marginal_roi`、`cpik` | ROI、追加費用あたりの ROI、増分 KPI あたりの費用 |
| `summary_metrics` | チャネル別の指標一覧。平均、中央値、信用区間 |
| `baseline_summary_metrics` | 広告がなかった場合の成果 |
| `response_curves` | 費用を変えたときの増分 |
| `adstock_decay`、`hill_curves` | 減衰と飽和の曲線 |
| `optimal_freq` | ROI が最大になるフリークエンシー |
| `expected_vs_actual_data`、`predictive_accuracy` | 予測と実績、R²、MAPE、wMAPE |
| `get_rhat`、`rhat_summary` | 収束の指標 |

多くのメソッドで共通の引数:

| 引数 | 意味 |
|---|---|
| `use_posterior` | `False` なら事前分布のサンプルで計算する |
| `selected_geos`、`selected_times` | 対象の地域と期間 |
| `aggregate_geos`、`aggregate_times` | 合計するか、内訳を残すか |
| `use_kpi` | 売上ではなく KPI で計算する |
| `new_data` | 学習データの代わりに使う広告量や費用(`DataTensors`) |
| `confidence_level` | 信用区間の幅。既定は 0.9 |
| `batch_size` | 一度に処理するサンプル数。既定は 100 |

戻り値は2種類ある。`roi` や `incremental_outcome` は**サンプルごとの配列**、`summary_metrics` や `response_curves` は**集計済みの表**を返す。

### `BudgetOptimizer`(`analysis/optimizer.py`)

`optimize()` の主な引数:

| 引数 | 意味 |
|---|---|
| `fixed_budget` | `True`(既定)なら総額を固定して配分だけ変える |
| `budget` | 総額 |
| `target_roi`、`target_mroi` | 総額を固定しないときの目標 |
| `spend_constraint_lower`、`spend_constraint_upper` | チャネルごとの増減の幅 |
| `start_date`、`end_date`、`selected_geos` | 対象の期間と地域 |
| `gtol` | 費用の刻みの細かさ。既定は 0.0001 |

処理は2段階。`create_optimization_grid()` が費用と増分の表 `OptimizationGrid` を作り、その表の上で配分を探す。表は使い回せる。

戻り値の `OptimizationResults` は、`nonoptimized_data`(最適化前)、`optimized_data`(最適化後)と、図や HTML を出すメソッドを持つ。

### 表示と診断

| クラスと場所 | 役割 |
|---|---|
| `ModelDiagnostics`、`ModelFit`、`MediaSummary`、`MediaEffects`、`ReachAndFrequency`<br>`analysis/visualizer.py` | Altair の図 |
| `Summarizer`<br>`analysis/summarizer.py` | 結果の HTML レポート |
| `ModelReviewer`<br>`analysis/review/reviewer.py` | 収束、ベースライン、当てはまりなどの自動点検。`run()` が `ReviewSummary` を返す |

## そのほか

| 部品 | 主な API | 役割 |
|---|---|---|
| `schema/serde/meridian_serde.py` | `save_meridian`、`load_meridian` | モデルの保存と読み込み。`model.py` の `save_mmm`、`load_mmm` は廃止予定 |
| `model/eda/` | `MeridianEDA` | 推定前のデータ点検 |
| `model/calibration/` | `CalibrationBuilder` | 実験結果から事前分布を作る |
| `analysis/multi_model_optimizer.py` | `MultiModelBudgetOptimizer` | 複数のモデルをまたぐ最適化 |
| `mlflow/` | `autolog` | MLflow への記録 |
| `backend/` | | TensorFlow と JAX の切り替え |

## meridian-lite との対応(案)

最初に差し替えるのは `PosteriorMCMCSampler` だけで、ほかは本家をそのまま使う。詳しくは[設計](../design.md)を見る。

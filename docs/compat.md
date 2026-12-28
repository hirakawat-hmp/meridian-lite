# 互換版

**状態: 設計だけ。v0.1.0 の後に作り始める。** 本家 Meridian 2.3.0 と同じ import、クラス、引数で書いたコードを、本家なしで動かす。

## 決まったこと(2026-12-28)

- **本家のコードは同梱しない。** 計算は Rust で自作する。
- 最初は `load`、`spec`、`model`、`analyzer`、`optimizer` の、よく使う部分だけにする。`tensors` や `equations` のような配列を扱う部分も、Rust で計算して NumPy の配列で返せる範囲は対象にする。
- 図、診断、`schema` は後から足す。
- 本家は、テストで値を照合する相手としてだけ使う。

ここから下は案。作りながら見直す。

## 書き方

```python
import meridian_lite.compat as meridian   # この行だけ替える

from meridian.data import load            # ここから下は、本家のときと同じ
from meridian.model import model, spec
from meridian.analysis import analyzer, optimizer
```

- `meridian_lite.compat` を読み込むと、それ以降の `meridian` と `meridian.*` の import を、`meridian_lite.compat` の中の同じ階層に向ける。`import meridian_lite` だけでは何も変えない。
- 本家が先に読み込まれていたら、混ざらないようエラーにする。`install()` とは同時に使えない。
- まだない階層やクラスは、本家を探しに行かず、「未対応」とわかるエラーにする。
- wheel に最上位の `meridian/` を入れない。試すと、pip は警告なしで本家のファイルを上書きし、こちらを消すと本家も動かなくなった。

小さな例で、本家が入った環境と入っていない環境の両方で、この向け替えが動くことを確かめた。

## 分担

| 場所 | すること |
|---|---|
| `meridian-core` | 計算と判定のすべて。足りない計算もここに足す |
| `meridian-py` | 前処理した値、分析、予算最適化を、NumPy の配列で受け渡す |
| `meridian_lite/compat/`(Python) | 本家と同じ名前のクラス、引数の確認、`xarray.Dataset` と `DataFrame` の組み立て |

- NumPy、pandas、xarray、ArviZ は計算に使わない。[利用者に返すときだけ](#numpypandasxarray-の扱い)読み込む。
- 事前分布は、`backend.tfd.LogNormal(0.2, 0.9)` の形で書ける小さなクラスを自作する。TensorFlow Probability の分布を渡されたら、種類とパラメータだけを読み取る。こちらからは読み込まない。

## NumPy、pandas、xarray の扱い

**受け取る側は読み込まず、返す側は必要なときだけ本物を読み込む。** 中では Rust の値のまま持つ。CSV を渡して、推定、最適化、HTML のレポートまで進む使い方なら、3つともなくてよい形にする。

**本家での使われ方**(2.3.0。`load`、`spec`、`model`、`analyzer`、`optimizer` から import をたどった 34 ファイル。`backend`、図、診断、`schema`、`eda` は除く。2026-12-28)

| ライブラリ | 関数の種類 | 書かれた箇所 | 主な使い道 |
|---|--:|--:|---|
| NumPy | 88 | 609 | 計算。Rust で済ませるので要らない |
| pandas | 10 | 24 | 入力の並べ替えと、表の組み立て |
| xarray | 5 | 29 | `DataArray` と `Dataset` の組み立てと結合 |
| ArviZ | 3 | 6 | `InferenceData` の組み立て |

- `np.sum` のように、ライブラリの名前から呼ぶものだけの数。`df.groupby()` のように、値から呼ぶものは含まない。
- 値から呼ぶものは、データ作成から最適化までを動かして記録した。通った範囲で、pandas が 39 種類、xarray が 54 種類。大半は、入力の並べ替えと途中の計算で、Rust で済ませれば要らない。

**利用者との境目に出る型**(上の公開クラスの、メソッドと属性の戻り値の数)

| 型 | 数 | 例 |
|---|--:|---|
| 配列(`backend.Tensor`、`np.ndarray`) | 38 | `roi`、`incremental_outcome`、`mmm.kpi` |
| `xr.DataArray` | 16 | `input_data.geo`、`get_aggregated_spend` |
| `xr.Dataset` | 15 | `summary_metrics`、`response_curves`、`optimized_data` |
| `pd.DataFrame` | 3 | `rhat_summary`、`adstock_decay`、`hill_curves` |
| `az.InferenceData` | 2 | `mmm.inference_data` |

- 公式ノートブック3つのコードが、返ってきた xarray の値に直接していたのは、`.values` と `.shape` だけだった。例が少ないので、`.sel()` や `.to_dataframe()` を使わないとは言えない。
- 引数で受け取るのは、`DataFrame`、`DataArray`、配列。

**受け取る側:** 渡されたオブジェクト自身の `.to_numpy()` や `.values` を呼び、中のメモリを直接読む。こちらからは何も import しない。試作では、整数、小数、欠損、日付、文字、カテゴリの列と `DataArray` を、正しく取り出せた。3,120 行 × 40 列で約 1 ミリ秒(CSV に書き出して渡すと 115 ミリ秒。クラウドの Linux、1回)。

**返す側の3案**

| 案 | 増える大きさ | 判断 |
|---|---|---|
| 最初から本物に依存する | 全員に約 110 MB | 使わない人にも入る |
| 絞った型を自作する | ほぼ 0 | 採らない。`.sel()`、計算、結合、図のライブラリへの受け渡しなど、範囲の外で止まる。型の判定(`isinstance`)にも通らない |
| **必要なときだけ本物を読み込む** | 使う人だけ | **採る。** 返す値は本物なので、今までのコードが止まらない |

- 配列を返すときは NumPy、表は pandas、`Dataset` と `DataArray` は xarray、`mmm.inference_data` は ArviZ を、その場で読み込む。入っていなければ、入れ方を示してエラーにする。
- `DataFrame` を渡す人の環境には、NumPy と pandas がもうある。足すのは xarray だけで、増えるのは約 8 MB。何もない環境に xarray を入れると、pandas と NumPy も付いてきて約 110 MB になる。ArviZ も入れると約 310 MB(どれも Linux x86-64)。
- 全部をまとめて入れたい人のために、`pip install meridian-lite[compat]` で xarray まで入るようにする。何も付けなければ、依存は 0 のまま。
- `optimize()` の結果なども、表を読まれるまでは組み立てない。

## 最初に対応する範囲

本家の公式ノートブック3つ([Getting Started](https://github.com/google/meridian/blob/main/demo/Meridian_Getting_Started.ipynb)、[RF Demo](https://github.com/google/meridian/blob/main/demo/Meridian_RF_Demo.ipynb)、[Full Funnel](https://github.com/google/meridian/blob/main/demo/Meridian_Full_Funnel.ipynb))で使われているものを基準に選んだ。

| 本家のモジュール | 対応する | 最初はエラーにする |
|---|---|---|
| `data.load` | `CoordToColumns`、`DataFrameDataLoader`、`CsvDataLoader` | `XrDatasetDataLoader` |
| `data.data_frame_input_data_builder` | `with_*` の全部と `build` | |
| `data.input_data` | `InputData` の項目、座標、チャネル名、`get_total_spend` などの集計 | 較正用の引数の組み立て(`get_*_argument_builder`) |
| `model.prior_distribution` | Rust が扱える分布。`lognormal_dist_from_mean_std`、`lognormal_dist_from_range` | mROI、有料の広告の貢献度、`zeta_*` |
| `model.spec` | `knots`、`max_lag`、`baseline_geo`、`saturation_spec`、`*_prior_type`(ROI と係数。オーガニックと施策は貢献度も)、人口での調整、`non_media_baseline_values`、`enable_aks`(段階 C6 から) | 較正、ホールドアウト、変化点、`hill_before_adstock`、幾何減衰以外、ベースラインの制約 |
| `model.model` | `Meridian` の `sample_prior`、`sample_posterior`、`inference_data`、入力と件数の属性。`save_mmm`、`load_mmm`(独自の形式) | `review`、`posterior_thinning`、`eda_*`、本家が保存したファイル |
| `analysis.analyzer` | `incremental_outcome`、`expected_outcome`、`roi`、`marginal_roi`、`cpik`、`summary_metrics`、`baseline_summary_metrics`、`expected_vs_actual_data`、`predictive_accuracy`、`response_curves`、`optimal_freq`、`adstock_decay`、`hill_curves`、`get_rhat`、`rhat_summary`、`negative_baseline_probability` | |
| `analysis.optimizer` | `BudgetOptimizer.optimize` の予算固定、目標 ROI、目標 mROI。`OptimizationResults` の表。`output_optimization_summary`(中身は Rust のレポート) | `create_optimization_grid`、`plot_*` |
| `constants` | 上で使う名前 | 図の色や大きさ |

**引数の扱い**

- 引数の名前、順番、既定値は本家にそろえる。
- 結果を変えない引数(`batch_size`、`parallel_iterations`、`unrolled_leapfrog_steps`)は受け取り、何もしない。
- 結果を変える引数で未対応のもの(`current_state`、`dual_averaging_kwargs` など)は、既定値以外ならエラーにする。黙って無視しない。
- エラーは `NotImplementedError` で、何が未対応かと、代わりにできることを書く。

**本家と違うところ**

- 同じ `seed` でも、サンプルは一致しない。
- 配列は `jax.Array` でなく `numpy.ndarray`。JAX や TensorFlow の関数を直接使うコードは、その部分を書き換えないと、軽さの目的を果たせない。

## 今の Rust に足りないもの

| 足りないもの | 使う所 | 段階 |
|---|---|---|
| 本家と同じ形の事後分布を受け取り、分析に渡す入口 | 同じサンプルでの照合 | C3 |
| 事前分布からのサンプルと、それを使う分析 | `sample_prior`、`use_posterior=False`、`summary_metrics` の事前分布の列 | C4 |
| 施策の基準値の差し替え、広告量を変える期間の選択(`media_selected_times`) | `incremental_outcome` など | C4 |
| 推定に使ったのとは別のデータでの計算 | `new_data`(Getting Started の仮の予算の例) | C6 |
| ノットの自動選択 | `enable_aks`(Getting Started で使う) | C6 |

広告量の倍率(`scaling_factor0`、`scaling_factor1`)と、ベースラインが負になる確率は、今ある計算の結果から出せる。

## 作る順番

前の段階の完了条件を満たしてから進む。段階ごとに PR を分ける。

| 段階 | 作るもの | 完了条件 |
|---|---|---|
| C1 | import の向け替え、引数を照合する仕組み、`constants` | 本家のある環境とない環境で、上の書き方が動く。未対応のものはエラーになる |
| C2 | `InputData`、`load`、`DataFrameInputDataBuilder` | 同じ表から、本家と同じ値、次元、座標になる。CSV を渡すだけなら、NumPy、pandas、xarray のない環境でも動く。CSV の入口と同じ推定結果になる |
| C3 | `PriorDistribution`、`ModelSpec`、`Meridian`、`sample_posterior` | 前処理の値が本家と合う。`posterior` の変数名、次元、座標、型が本家と同じ |
| C4 | `sample_prior` と `Analyzer` | 同じサンプルから、本家と同じ値、同じ形の表が出る |
| C5 | `BudgetOptimizer` と `OptimizationResults` | 本家と配分が完全に一致する。RF Demo の、図、本家のレポート、`meridian_serde` を除く部分が、書き方を変えずに動く |
| C6 | `tensors.DataTensors` と `new_data`、`enable_aks` | Getting Started の、同じ範囲が動く |
| C7 | `tensors`、`equations`、`backend` のうち Full Funnel が使う部分 | Full Funnel の `AnalyzerFullFunnel` が動き、合成した ROI と配分が本家と合う |
| 後で | `visualizer`、`summarizer`、`reviewer`、`schema`、`formatter`、`date_range_bucketing` | そのとき決める |

- **C5 までで一度公開する。** データの読み込みから予算最適化までが、本家と同じ書き方で一通り動くため。
- **C7 は形が違う。** Full Funnel のノートブックは `Analyzer` を継承し、内部のメソッドを上書きする。標準の `Analyzer` なら計算を丸ごと Rust に渡し、継承したクラスなら上書きされたメソッドを呼ぶ、という分け方が要る。後者は遅くなる見込みなので、C7 の最初に小さく試す。合成そのものは Rust にある([フルファネル](roadmap.md#フルファネル))ので、専用の入口を案内する手もある。

## 本家との照合

普段のテストでは本家を動かさない。今の `golden/` と同じく、本家で一度だけ作り、リリースに置いて使い回す。

1. **形の照合。** 本家の公開クラスと関数の、引数の名前、順番、既定値を JSON に書き出す。対応したものは完全に一致することを、対応していないものはエラーになることをテストする。
2. **値の照合。** 本家で推定した小さなサンプルと、それを渡した各メソッドの戻り値を保存する。互換版に同じサンプルを渡し、値、変数名、次元、座標、型を比べる。許す誤差は、対応する Rust のテストと同じにする(分析は相対誤差 1e-9、配分は完全一致)。
3. **流れの照合。** ノートブックを縮めたスクリプトを、本家のない環境で最初から最後まで動かす。推定の値は、サンプルが一致しないので、計算誤差の範囲かで見る。
4. **データ。** 今の正解データと同じく、地域別と全国、全種類入りで確かめる。

本家の新しい版が出たら、1 の JSON を作り直して差を見る。増えた引数と変わった既定値がそのまま一覧になるので、追う範囲を決められる。

**写さないための決まり:** 本家のソースから、コード、説明文、エラー文を写さない。そろえるのは、名前、引数、既定値、戻り値の形と値だけにする。

## 未決のこと

- `new_data` と `enable_aks` を、C5 までに早めるか。Getting Started をそのまま動かすには両方が要る。
- 図をどの形で出すか。本家は Altair の図を返し、今の Rust 版は SVG の入った HTML を作る。

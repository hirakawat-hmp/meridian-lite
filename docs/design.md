# 設計

**状態: 差し替えも単体版も作成済み。単体版の入口は今はコマンドで、MCP は後で足す。** 決まったことと未決のことは[最後](#決まったことと未決のこと)にまとめる。

## 目的

GPU を使わなくても、CPU だけで十分に速く、軽い MMM を作る。

**最終的には、利用者の PC で動くローカル MCP サーバーとして配る。** どのマシンでも動くことが条件になるので、次を優先する。

- 本家、JAX、TensorFlow を配布物に入れない。
- MCP の形式は、最後に改めて議論して決める。今の案は、`meridian-core` を直接使う Rust の実行ファイル1つ。相手の PC に Python が要らない。
- Python から使う形は、本家なしで動く `fit()` などと、本家と一緒に使う差し替え `install()` の2つ。MCP と Python は、同じ `meridian-core` の別の入口にする。
- 遅い CPU、少ないコア、Windows でも測る。この Mac の数字だけで決めない。

| 目的 | 測り方 | 本家の今の値(Apple M5 Pro、CPU) |
|---|---|---|
| 速い | ① `sample_posterior()` の実行時間<br>② 有効サンプル数(ESS)あたりの時間 | ① 249 秒 ② 5.6 秒(1回だけの計測) |
| 小さい | インストール後の大きさ | 約 2.0 GB(うち TensorFlow が 1.2 GB) |
| メモリが少ない | プロセスの最大メモリ | import だけで 645 MB、推定で 1,077 MB |

- 推定の値は、全体データ、4チェーン × 170回(保存 50 回)のとき。
- ESS は ArviZ の bulk ESS を使い、**全パラメータの中で最小の値**で割る。一番進みの遅いパラメータが、必要な回数を決めるため。
- 実行時間は、コンパイルを含む初回の値で比べる。使う人が待つ時間だから。
- GPU との比較は、この Mac ではできない。NVIDIA の GPU がある環境で、後で測る。

## 2つの使い方

**差し替えだけでは、小ささとメモリの目的は果たせない。** 本家と JAX、TensorFlow を読み込むため。そこで2段階で作った。

| | 差し替え(作成済み) | 単体(作成済み。これが製品) |
|---|---|---|
| 使う人 | Python を書く人 | すべての利用者 |
| 使い方 | `meridian_lite.install()` | Rust の実行ファイル1つ(コマンドと MCP)か、Python の `meridian_lite.fit()` |
| 本家、JAX、TensorFlow | 要る | **要らない** |
| Python | 要る | 実行ファイルは**要らない** |
| 速さ | ○(推定だけ) | ○ |
| 小ささとメモリ | × | ○ |
| 今までの Python コード | そのまま動く | 動かない |

先に差し替えを作ったのは、本家と同じ入力で結果を直接比べられるから。正しさを確かめてから、前処理、後処理、分析、最適化を順に Rust で足して単体にする。

後で困らないよう、次を守る。

- `meridian-core` は本家のことも Python のことも知らない。
- 単体版で未対応の設定は、回す先がないのでエラーにする。
- `import meridian_lite` だけでは本家を読み込まない。読み込むのは `install()` を呼んだとき。

## 差し替えの使い方

今のコードの先頭に2行足すだけで、推定が速い実装に替わる。

```python
import meridian_lite
meridian_lite.install()

from meridian.model import model     # ここから下は今までのコードのまま

mmm = model.Meridian(input_data=data, model_spec=spec)
mmm.sample_posterior(n_chains=10, n_adapt=1000, n_burnin=500, n_keep=1000)
```

`import meridian_lite as meridian` だけでは差し替えにならない。その後に `from meridian.model import model` と書くと、`as` の別名は使われず、本家が読み込まれるため。

## 差し替えるのは1か所

```mermaid
flowchart TD
  U["利用者のコード"] --> M["Meridian<br>(本家)"]
  M --> C["ModelContext: 前処理<br>(本家)"]
  C --> S["推定: NUTS<br>★ meridian-lite"]
  S --> R["後処理: 係数などの復元<br>(本家)"]
  R --> I["inference_data"]
  I --> A["Analyzer・BudgetOptimizer・図<br>(本家)"]
  style S fill:#ffd9a0,stroke:#c60,color:#000
```

`Meridian.sample_posterior()` は、`posterior_sampler.PosteriorMCMCSampler` を作って呼ぶだけになっている。`install()` はこのクラスを、本家を継承した `FastPosteriorSampler` に入れ替える。

- **前処理は最初は書かない。** スケーリング済みの配列やノットの重みを、`ModelContext` から受け取る。
- **後処理も最初は書かない。** `mu_t` や `beta_gm` などを求める処理は、継承した本家のメソッドを使う。時間がかかるようなら Rust に移す。
- **分析と最適化は本家のまま動く。** 速くしたくなったら、同じやり方で差し替える。

## crate の役割

矢印は「上が下を使う」。

```mermaid
flowchart TD
  PY["meridian_lite<br>Python パッケージ"] --> B["meridian-py<br>Python との境目"]
  B --> CORE["meridian-core<br>モデル、NUTS、分析、予算最適化"]
  B --> IO
  B --> REP
  CLI["meridian-cli<br>コマンド meridian-lite"] --> IO["meridian-io<br>CSV とモデルの保存"]
  CLI --> REP["meridian-report<br>HTML レポート"]
  CLI --> CORE
  IO --> CORE
  REP --> IO
  REP --> CORE
```

| 部品 | すること | しないこと |
|---|---|---|
| `meridian_lite`(Python) | 本家なしの入口(`fit()` など)、`install()`、`install()` で対応している設定かの判定、事前分布の読み取り、本家への切り替え | 数値計算 |
| `meridian-py`(Rust) | NumPy 配列と Rust の変換、エラーの変換 | モデルの計算、設定の判定 |
| `meridian-cli`(Rust) | コマンドの引数 | モデルの計算、設定の判定 |
| `meridian-io`(Rust) | CSV と設定ファイルの読み込み、推定したモデルの保存と読み込み | モデルの計算 |
| `meridian-report`(Rust) | 分析と予算最適化の結果を、HTML と文字の表にする | 値の計算 |
| `meridian-core`(Rust) | データの型、前処理、対数密度、勾配、NUTS、分析、予算最適化 | Python、CSV、HTML のことは知らない |

## ディレクトリ

```text
meridian-lite/
├── Cargo.toml               ワークスペース
├── meridian-rs/crates/
│   ├── meridian-core/       モデル、NUTS、分析、予算最適化
│   ├── meridian-io/         CSV の読み込みと、モデルの保存
│   ├── meridian-report/     HTML レポート
│   ├── meridian-cli/        コマンド meridian-lite
│   └── meridian-py/         PyO3 + maturin
│       └── python/meridian_lite/
├── meridian-blood/          速さを比べる実験。配布物には入れない
├── golden/                  本家から正解データを書き出すスクリプト
└── docs/
```

`golden/` には作り直すスクリプトだけを置く。書き出した正解データは git に入れず、リリースに置く。

## 推定を呼んだときの流れ

1. `FastPosteriorSampler` が、設定と引数に対応しているかを確かめる。未対応なら本家で計算する。
2. `ModelContext` の配列と、事前分布の種類と値を取り出す。
3. 配列を f64 で `meridian-py` に渡す。
4. Rust が Python の GIL を離し、チェーンを並列に動かす。
5. パラメータのサンプルと、NUTS の記録(発散、歩幅、勾配の回数、対数密度)を配列で返す。
6. 本家の後処理で残りの値を求め、同じ形の `inference_data` にする。

Python と Rust の行き来は、推定1回につきほぼ1往復にする。例外は進み具合の通知と中断の確認だけ。

## 最初に対応する範囲

リーチとフリークエンシー、オーガニック、広告以外の施策は**実務の MMM に欠かせない**ので、全国モデル、[フルファネル](roadmap.md#フルファネル)に要る「Hill なし」と合わせて対応した。

| 項目 | 対応する | 本家で計算する |
|---|---|---|
| データ | 地域別と全国。広告、リーチとフリークエンシー、オーガニック、広告以外の施策、統制変数 | |
| 事前分布の置き方 | 有料の広告は ROI と係数。オーガニックと施策は貢献度と係数 | 有料の広告の mROI と貢献度 |
| 分布の種類 | 対数正規、正規、半正規、一様、切断正規、ベータ、固定値 | それ以外 |
| 広告の変換 | 幾何減衰、Hill、Hill なし | ほかの減衰、Hill を先にかける設定 |
| 地域効果 | 地域別は対数正規、全国は正規 | 地域別での正規 |
| そのほか | | ホールドアウト、較正期間、時間で変わる広告効果、ベースラインの制約 |
| `sample_posterior` の引数 | チェーン数、各段階の回数、`seed`、`max_tree_depth`、`progress_callback` | `current_state`、`dual_averaging_kwargs` など |

**未対応のときは、理由を警告に出して本家で計算する。** 黙って近い設定に読み替えない。`install(fallback="error")` なら、本家に回さずエラーにする。

## 本家と違うところ

- 同じ `seed` でも、サンプルは一致しない。分布として合うことを確かめる。
- 記録のうち `trace` の採択率(`accept_ratio`、`is_accepted`)は入らない。`sample_stats` は本家と同じ項目がそろう。
- 歩幅はチェーンごとに調整する。本家は全チェーン共通。
- CPU によって、計算の最後の数桁が変わる(AVX2 と FMA を、あれば使うため)。そのため、同じ `seed` でも、違う CPU ではサンプルが一致しないことがある。
- 計算は f64 だけ。本家も既定は f64 なので普段は同じ。本家を f32 に切り替えた場合、受け取る配列は f32 の精度になる。
- 本家の非公開メソッドにも頼るので、更新で壊れうる。確認した版(最初は 2.3.0)以外では、`install()` がエラーにする。

## Blood は比較の実験だけに使う

`meridian-blood` は、対数密度と勾配を Blood で書くとどれくらい速いかを、本家、Rust と比べるためのもの。

- Python 版にも MCP にも入れない。ほかの crate からも使わない。
- 正解データと、測る点は Rust 版と同じにする。
- 速い書き方が見つかったら、Rust に取り込む。M8 で1往復し、[効いた工夫を取り込んだ](roadmap.md#計算の中核のリレー)。Blood のコードは残していない。
- 製品に入れるかは、Blood が v1 になってから考える。

## 決まったことと未決のこと

ユーザーが決めたこと:

- まず Python から使えるようにする(済み)。
- **計算はすべて Rust にする。** 本家の推定だけを差し替える `install()` は残す(2026-12-28)。
- 最初の版 v0.1.0 の前に、本家なしで `pip install` だけで動く Python の入口を作る(2026-12-28)。本家と同じ import で動く形は目指さない。
- Rust は、コアと Python との接続で crate を分ける。
- 目的は、CPU での速さ、小ささ、メモリの少なさ。
- 速さは、実行時間と、有効サンプル数あたりの時間の2つで見る。
- Blood は速さを比べる実験だけに使い、Python 版にも MCP にも入れない。入れるかは v1 になってから考える。

作りながら確かめること:

- NUTS は、まず `nuts-rs` を使う([理由と、調整できるところ](meridian/sampling.md#nuts-は自作するか))。採択率のほかは、必要な記録が取れた。
- 本家の後処理にかかる時間。

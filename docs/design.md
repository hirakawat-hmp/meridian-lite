# 設計

**状態: 案。差し替えの仕組みだけ、仮の中身で動作を確認した。** 決まったことと未決のことは[最後](#決まったことと未決のこと)にまとめる。

## 目的

GPU を使わなくても、CPU だけで十分に速く、軽い MMM を作る。

| 目的 | 測り方 | 本家の今の値(Apple M5 Pro、CPU) |
|---|---|---|
| 速い | ① `sample_posterior()` の実行時間<br>② 有効サンプル数(ESS)あたりの時間 | M5 で測る |
| 小さい | インストール後の大きさ | 約 2.0 GB(うち TensorFlow が 1.2 GB) |
| メモリが少ない | プロセスの最大メモリ | import だけで 645 MB、推定で 1,077 MB |

- 推定の値は、全体データ、4チェーン × 170回(保存 50 回)のとき。
- ESS は ArviZ の bulk ESS を使い、**全パラメータの中で最小の値**で割る。一番進みの遅いパラメータが、必要な回数を決めるため。
- 実行時間は、コンパイルを含む初回の値で比べる。使う人が待つ時間だから。
- GPU との比較は、この Mac ではできない。NVIDIA の GPU がある環境で、後で測る。

## 2つの使い方

**差し替えだけでは、小ささとメモリの目的は果たせない。** 本家と JAX、TensorFlow を読み込むため。そこで2段階で作る。

| | 差し替え(先に作る) | 単体(後で作る) |
|---|---|---|
| 使い方 | `meridian_lite.install()` | `from meridian_lite import ...` |
| 本家、JAX、TensorFlow | 要る | **要らない** |
| 速さ | ○ | ○ |
| 小ささとメモリ | × | ○ |
| 本家との互換 | 高い | 対応した範囲だけ |

先に差し替えを作るのは、本家と同じ入力で結果を直接比べられるから。正しさを確かめてから、前処理と後処理、分析を順に足して単体にする。

後で困らないよう、最初から次を守る。

- `meridian-core` は本家のことを知らない。
- `import meridian_lite` だけでは本家を読み込まない。読み込むのは `install()` を呼んだとき。

## 差し替えの使い方

今のコードの先頭に2行足すだけで、推定が速い実装に替わる。

```python
import meridian_lite
meridian_lite.install()              # backend="blood" も選べる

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
  B --> CORE["meridian-core<br>モデルと NUTS"]
  B -.->|"選んだときだけ"| BL["meridian-blood<br>Blood 版の対数密度と勾配"]
  BL --> CORE
```

| 部品 | すること | しないこと |
|---|---|---|
| `meridian_lite`(Python) | `install()`、対応している設定かの判定、事前分布の読み取り、本家への切り替え | 数値計算 |
| `meridian-py`(Rust) | NumPy 配列と Rust の変換、エラーの変換、バックエンドの選択 | モデルの計算、設定の判定 |
| `meridian-core`(Rust) | データの型、対数密度、勾配、NUTS | Python と Blood のことは知らない |
| `meridian-blood`(Blood + 薄い Rust) | 対数密度と勾配を Blood で計算し、`meridian-core` の約束に合わせて渡す | NUTS、Python との接続 |

**NUTS は、計算の中身が Rust か Blood かを知らない。** 次の約束だけを頼りに動くので、Rust 版と Blood 版を同じ条件で比べられる。

```rust
/// 1つのチェーンが1つ持つ。作業用の配列を中に持てるよう &mut self にする。
pub trait LogDensity: Send {
    /// 変換後(制約なし)の空間での次元
    fn dim(&self) -> usize;
    /// 対数密度を返し、勾配を grad に書く
    fn logp_and_grad(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, DensityError>;
}
```

## ディレクトリ

```text
meridian-lite/
├── Cargo.toml               ワークスペース
├── meridian-rs/crates/
│   ├── meridian-core/       モデルと NUTS
│   └── meridian-py/         PyO3 + maturin
│       └── python/meridian_lite/
├── meridian-blood/          1つの crate
│   ├── build.rs             Blood を静的ライブラリにする
│   ├── src/lib.rs           Blood を呼ぶ薄い Rust
│   └── kern/                Blood のコード
├── golden/                  本家から正解データを書き出すスクリプト
└── docs/
```

`golden/` には作り直すスクリプトだけを置く。書き出した正解データは git に入れない。

## 推定を呼んだときの流れ

1. `FastPosteriorSampler` が、設定と引数に対応しているかを確かめる。未対応なら本家で計算する。
2. `ModelContext` の配列と、事前分布の種類と値を取り出す。
3. 配列を f64 で `meridian-py` に渡す。
4. Rust が Python の GIL を離し、チェーンを並列に動かす。
5. パラメータのサンプルと、NUTS の記録(発散、採択率など)を配列で返す。
6. 本家の後処理で残りの値を求め、同じ形の `inference_data` にする。

Python と Rust の行き来は、推定1回につきほぼ1往復にする。例外は進み具合の通知と中断の確認だけ。

## 最初に対応する範囲

| 項目 | 対応する | 本家で計算する |
|---|---|---|
| データ | 地域別の広告と統制変数 | リーチとフリークエンシー、オーガニック、広告以外の施策 |
| 広告の事前分布 | ROI、係数 | mROI、貢献度 |
| 分布の種類 | 対数正規、正規、半正規、一様、切断正規、固定値 | それ以外 |
| 広告の変換 | 幾何減衰、Hill | ほかの減衰、Hill を先にかける設定 |
| 地域効果 | 対数正規 | 正規 |
| そのほか | | ホールドアウト、較正期間、時間で変わる広告効果、ベースラインの制約 |
| `sample_posterior` の引数 | チェーン数、各段階の回数、`seed`、`max_tree_depth`、`progress_callback` | `current_state`、`dual_averaging_kwargs` など |

**未対応のときは、理由を警告に出して本家で計算する。** 黙って近い設定に読み替えない。`install(fallback="error")` なら、本家に回さずエラーにする。

## 本家と違うところ

- 同じ `seed` でも、サンプルは一致しない。分布として合うことを確かめる。
- 計算は f64 だけ。本家も既定は f64 なので普段は同じ。本家を f32 に切り替えた場合、受け取る配列は f32 の精度になる。
- 本家の非公開メソッドにも頼るので、更新で壊れうる。確認した版(最初は 2.3.0)以外では、`install()` がエラーにする。

## Blood を呼ぶときの決まり

- 境目は数と配列だけにし、構造体は渡さない。
- 呼び出しのたびに失敗の記録を確かめる。Blood は失敗すると 0 を返すため、見落とすと正しい値に見える。
- Rust が作ったスレッドから呼ぶので、開始と終了を Blood の実行部に知らせる。
- 配布用の既定のビルドには Blood を含めない。含める場合も、使う人の環境に Blood は要らない形にする。

## 決まったことと未決のこと

ユーザーが決めたこと:

- まず Python から使えるようにする。
- Rust は、コアと Python との接続で crate を分ける。
- 目的は、CPU での速さ、小ささ、メモリの少なさ。
- 速さは、実行時間と、有効サンプル数あたりの時間の2つで見る。
- `meridian-blood` も作る。

確認が要る案:

| 案 | 理由 |
|---|---|
| 差し替え → 単体の2段階で作る | 正しさを確かめやすい順。小ささとメモリの目的は、単体で果たす |
| Blood の範囲は対数密度と勾配だけ | 言語の差を同じ条件で比べられる。互換性のない更新の影響も狭い |
| Blood から Python への直接の接続は作らない | 手で書く変換が増えるだけで、利点が少ない |
| Blood を 0.0.25 に上げてから書く | コードがない今が一番楽 |

作りながら確かめること:

- NUTS は、まず `nuts-rs` を使う([理由と、調整できるところ](meridian/sampling.md#nuts-は自作するか))。必要な記録が取れるかは M4 で試す。
- 本家の後処理にかかる時間。

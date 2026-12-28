<p align="center">
  <img src="docs/assets/header.svg" alt="meridian-lite: MMM を、GPU なしで速く、軽く。" width="100%">
</p>

<p align="center">
  <a href="https://github.com/hirakawat-hmp/meridian-lite/actions/workflows/test.yml?query=branch%3Amain"><img src="https://github.com/hirakawat-hmp/meridian-lite/actions/workflows/test.yml/badge.svg?branch=main" alt="テストの状態"></a>
  <img src="https://img.shields.io/badge/status-%E9%96%8B%E7%99%BA%E4%B8%AD-f47230" alt="状態: 開発中">
  <img src="https://img.shields.io/badge/Rust-1.101%2B-257de0?logo=rust&logoColor=white" alt="Rust 1.101 以上">
  <img src="https://img.shields.io/badge/Python-3.10%2B-257de0?logo=python&logoColor=white" alt="Python 3.10 以上">
  <a href="https://github.com/google/meridian"><img src="https://img.shields.io/badge/Meridian-2.3.0-257de0" alt="対応する Meridian は 2.3.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-257de0" alt="ライセンス: PolyForm Noncommercial 1.0.0"></a>
</p>

<p align="center">
  <a href="#速さと軽さ">速さと軽さ</a> ・
  <a href="#使ってみる">使ってみる</a> ・
  <a href="#できること">できること</a> ・
  <a href="docs/design.md">設計</a> ・
  <a href="docs/roadmap.md">ロードマップ</a>
</p>

Google の MMM(マーケティング・ミックス・モデリング)ライブラリ [Meridian](https://github.com/google/meridian) 2.3.0 の計算を、Rust で書き直すプロジェクトです。CSV の読み込みから、推定、予算最適化、レポートまでを、GPU なしで速く、少ないメモリで動かします。

Google の公式プロジェクトではありません。以下では、Google の Meridian を「本家」と呼びます。

> [!NOTE]
> 開発中で、配布用のファイルはまだありません。今はソースからビルドして使います。

<table>
  <tr>
    <th width="50%">推定の結果</th>
    <th width="50%">予算最適化</th>
  </tr>
  <tr>
    <td><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/report-results-dark.webp"><img src="docs/assets/report-results-light.webp" alt="推定の結果のレポート。売上の予測と実績の推移と、当てはまりの説明"></picture></td>
    <td><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/report-optimization-dark.webp"><img src="docs/assets/report-optimization-light.webp" alt="予算最適化のレポート。チャネルごとの費用の増減と、配分の割合"></picture></td>
  </tr>
</table>

<p align="center"><sub>Rust だけで作った HTML レポートの一部。データは Meridian 付属の模擬データ。</sub></p>

## 速さと軽さ

**推定の時間**(本家の `sample_posterior()` と、それを差し替えた Rust 版)

| モデル | 本家 | Rust | 倍率 |
|---|--:|--:|--:|
| 地域別(20地域 × 156週) | 808 秒 | **11.5 秒** | 70 倍 |
| 地域別、全種類入り(10地域 × 156週) | 1,508 秒 | **27.5 秒** | 64 倍 |
| 全国、全種類入り(156週) | 43 秒 | **3.4 秒** | 13 倍 |

**最大メモリと大きさ**(CSV などの読み込みからレポートまでを、1つのプロセスで動かしたとき)

| | 本家 | Rust だけの版 | 比 |
|---|--:|--:|--:|
| 最大メモリ: 地域別(20地域) | 2,077 MB | **63 MB** | 33 分の1 |
| 最大メモリ: 地域別、全種類入り(10地域) | 2,674 MB | **101 MB** | 26 分の1 |
| 最大メモリ: 全国、全種類入り | 2,384 MB | **79 MB** | 30 分の1 |
| インストール後の大きさ | 2,710 MB | **1.7 MB** | 約 1,600 分の1 |

<details>
<summary>計測の条件</summary>

- どちらも 2026-12-28 に、GPU のない Linux(4 CPU)で測った。4チェーン、調整 1000・バーンイン 500・保存 1000。「全種類入り」は、リーチとフリークエンシー、オーガニック、広告以外の施策も入れたモデル。
- 推定の時間は GitHub Actions で3回測った中央値。本家のコンパイルを含む。倍率は、同じジョブで続けて測った時間の比の中央値。
- 最大メモリは、同じ仮想マシンで3回測った中央値。本家の「地域別、全種類入り」だけは2回の平均。本家のレポートには事前分布のサンプルが要るので、その分だけ条件が違う。
- 本家の大きさには、Python 本体を含まない。Rust の大きさは、レポートまで作る例の実行ファイルの値。
- 本家を GPU で動かした場合とは比べていない。Windows と Mac では、この比較をしていない。
- 有効サンプル数や収束の比較は[ロードマップ](docs/roadmap.md#座標の組み替え)、測り方は [`golden/benchmark.py`](golden/benchmark.py) と [`golden/memory.py`](golden/memory.py) にある。

</details>

## 使ってみる

[Rust](https://rustup.rs/) 1.101 以上が要ります。

```sh
git clone https://github.com/hirakawat-hmp/meridian-lite.git
cd meridian-lite
```

### Rust だけで、CSV からレポートまで

Python も本家も要りません。付属の模擬データで推定し、`target/report/` に2つの HTML を書き出します。

```sh
cargo run --release -p meridian-report --example report -- golden/data/geo_media.csv target/report
```

`results.html` が推定の結果、`optimization.html` が予算最適化です。

これは動作を見るための例で、読める列の名前は決まっています。自分の CSV を渡すコマンドは、まだありません。

### Python のコードはそのままで、推定だけを速く

本家を使っているコードに2行足すと、`sample_posterior()` の計算が Rust に替わります。分析、最適化、図は本家のまま動きます。

[uv](https://docs.astral.sh/uv/) でビルドし、`google-meridian==2.3.0` が入っている環境に入れます。

```sh
uvx maturin build --release -m meridian-rs/crates/meridian-py/Cargo.toml -o target/wheels
uv pip install target/wheels/meridian_lite-*.whl
```

```python
import meridian_lite
meridian_lite.install()

from meridian.model import model     # ここから下は今までのコードのまま

mmm = model.Meridian(input_data=data, model_spec=spec)
mmm.sample_posterior(n_chains=4, n_adapt=1000, n_burnin=500, n_keep=1000)
```

- 対応していない設定は、理由を警告に出して本家で計算します。`install(fallback="error")` なら、エラーにします。
- 速くなるのは推定だけです。本家を読み込むので、大きさとメモリは減りません。
- 同じ `seed` でも、サンプルは本家と一致しません。ほかの違いは [meridian-rs/README.md](meridian-rs/README.md) にあります。

## できること

| | Python から差し替え | Rust だけ |
|---|---|---|
| 推定(NUTS) | Rust | Rust |
| ROI、貢献度、反応曲線などの分析 | 本家 | Rust |
| 予算最適化 | 本家 | Rust |
| レポート | 本家 | Rust(日本語の HTML) |
| 本家のインストール | 要る | 要らない |
| 入口 | `meridian_lite.install()` | まだない(上の例だけ)。MCP サーバーにする予定 |

- **モデル**: 地域別と全国。有料の広告、リーチとフリークエンシー、オーガニック、広告以外の施策、統制変数。
- **まだ対応していないもの**: ホールドアウト、較正期間、時間で変わる広告効果など。一覧は[設計](docs/design.md#最初に対応する範囲)にあります。

## 本家と合うことの確かめ方

本家で作った正解データと、前処理、対数密度、勾配、分析、予算最適化の値を、プルリクエストごとに自動で照合しています。推定は乱数を使うので、事後平均の差が計算の誤差の範囲に収まるかで比べます。許す誤差と結果は[ロードマップ](docs/roadmap.md)、正解データの作り方は [golden/README.md](golden/README.md) にあります。

## リポジトリの中身

| 場所 | 中身 |
|---|---|
| [`meridian-rs/`](meridian-rs/README.md) | Rust の実装と、Python との接続 |
| [`golden/`](golden/README.md) | 本家の環境、正解データの書き出し、ベンチマーク、検証用データ |
| [`docs/`](docs/index.md) | Meridian の仕組み、設計、ロードマップ |
| [`meridian-blood/`](meridian-blood/README.md) | 別の言語 Blood と速さを比べる実験。製品には入れない |

## ライセンス

ソースコードを公開していますが、**商用利用はできません**。[PolyForm Noncommercial License 1.0.0](LICENSE) のもとで、個人の研究、実験、学習や、教育機関、公的な研究機関などでの非商用の利用ができます。正確な条件は、ライセンスの本文が優先します。

[`golden/data/geo_media.csv`](golden/data/geo_media.csv) は Google の Meridian に付属する模擬データをそのまま置いたもので、このファイルには [Apache License 2.0](golden/data/LICENSE) が適用されます。

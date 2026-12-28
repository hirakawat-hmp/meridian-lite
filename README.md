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
> 開発中です。1.0 までは、版が上がると使い方が変わることがあります。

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

ビルド済みのファイルを[リリース](https://github.com/hirakawat-hmp/meridian-lite/releases/latest)に置いています。Rust は要りません。

| | コマンド | Python 用の wheel |
|---|---|---|
| Linux(Intel、AMD。glibc 2.28 以降) | `meridian-lite-linux-x86_64.tar.gz` | `…manylinux_2_28_x86_64.whl` |
| Mac(Apple Silicon) | `meridian-lite-macos-arm64.tar.gz` | `…macosx_11_0_arm64.whl` |
| Windows(Intel、AMD) | `meridian-lite-windows-x86_64.zip` | `…win_amd64.whl` |

### Rust だけで、CSV からレポートまで

Python も本家も要りません。展開してできる `meridian-lite`(Windows では `meridian-lite.exe`)を、PATH の通った場所に置きます。Mac と Linux では、次のようにも取れます(Linux では `macos-arm64` を `linux-x86_64` に替えます)。

```sh
curl -fL https://github.com/hirakawat-hmp/meridian-lite/releases/latest/download/meridian-lite-macos-arm64.tar.gz | tar -xz
./meridian-lite-macos-arm64/meridian-lite help
```

署名は付けていないので、ブラウザで取ると、Mac と Windows では最初に開くときに警告が出ます。

使うのは4つのコマンドです。

```sh
meridian-lite init data.csv settings.toml               # CSV の列名から、設定ファイルのひな形を作る
meridian-lite fit settings.toml my.model                # 推定して、モデルを保存する
meridian-lite report my.model results.html              # 当てはまり、貢献、ROI
meridian-lite optimize my.model plan.html               # 予算の配分案
```

- **CSV** は、1行が1つの地域の1つの期間(週など)です。`<広告>_impression` と `<広告>_spend`、`<広告>_reach` と `<広告>_frequency` のような列名は、`init` が役割を推測します。
- **`init` の後に、必ず設定ファイルを開いて直します。** 列の役割は推測で、統制変数や広告以外の施策は自分で書きます。書き方はファイルの中のコメントにあります。
- `report` と `optimize` は、結果の表をターミナルにも出します。HTML の名前を省くと、表だけです。
- 期間は `--from 2024-01-01 --to 2024-12-31`、予算は `--budget 100000000`、目標は `--target-roi 2` のように変えられます。一覧は `meridian-lite help` で見られます。
- 前からあるファイルは上書きしません。データは外に送りません。

手元に CSV がなければ、付属の模擬データ [`golden/data/geo_media.csv`](golden/data/geo_media.csv) で試せます。

### Python だけで、CSV からレポートまで

本家は要りません。ほかに入るパッケージもありません。Python 3.10 以上に、自分の OS の wheel を入れます。

```sh
pip install meridian_lite-0.1.0-<自分の OS>.whl
```

```python
import meridian_lite as ml

ml.init("data.csv", "settings.toml")      # 設定ファイルのひな形を作る。開いて、列の役割を直す
model = ml.fit("settings.toml")           # 推定する
model.save("my.model")                    # ml.load("my.model") で読み直せる

print(model.report("results.html"))       # 当てはまり、貢献、ROI
print(model.optimize("plan.html", budget=100_000_000))  # 予算の配分案
```

- 設定ファイルと保存したモデルは、コマンドと同じものです。結果も同じになります。
- pandas の DataFrame も渡せます。`ml.fit("settings.toml", df)`。設定は、同じ形の dict でも書けます。
- `report()` と `optimize()` の戻り値は、`print()` で表、ノートブックではレポートが見られます。`pandas.DataFrame(結果.rows)` で、チャネルごとの値を表にできます。
- 収束していないときは、警告が出ます。`model.converged` でも確かめられます。
- HTML とモデルは、前からあるファイルを置き換えます。`init()` だけは置き換えません。

### 本家のコードはそのままで、推定だけを速く

本家を使っているコードに2行足すと、`sample_posterior()` の計算が Rust に替わります。分析、最適化、図は本家のまま動きます。

同じ wheel を、`google-meridian==2.3.0` が入っている環境に入れます。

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

### 自分でビルドする

[Rust](https://rustup.rs/) 1.101 以上が要ります。wheel には [uv](https://docs.astral.sh/uv/) も使います。

```sh
git clone https://github.com/hirakawat-hmp/meridian-lite.git
cd meridian-lite
cargo build --release -p meridian-cli   # target/release/meridian-lite ができる
uvx maturin build --release -m meridian-rs/crates/meridian-py/Cargo.toml -o target/wheels
```

## できること

| | 本家の推定を差し替え | meridian-lite だけ |
|---|---|---|
| 推定(NUTS) | Rust | Rust |
| ROI、貢献度、反応曲線などの分析 | 本家 | Rust |
| 予算最適化 | 本家 | Rust |
| レポート | 本家 | Rust(日本語の HTML) |
| 本家のインストール | 要る | 要らない |
| 入口 | `meridian_lite.install()` | コマンド `meridian-lite` と、Python の `meridian_lite.fit()`。MCP サーバーも足す予定 |

- **モデル**: 地域別と全国。有料の広告、リーチとフリークエンシー、オーガニック、広告以外の施策、統制変数。
- **まだ対応していないもの**: ホールドアウト、較正期間、時間で変わる広告効果など。一覧は[設計](docs/design.md#最初に対応する範囲)にあります。
- **コマンドと `fit()` ではまだ指定できないもの**: 事前分布(本家の既定値を使います)、フルファネルの合成、チャネルごとの予算の制約。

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

[`golden/data/geo_media.csv`](golden/data/geo_media.csv) は Google の Meridian に付属する模擬データをそのまま置いたもので、このファイルには [Apache License 2.0](golden/LICENSE-geo_media.txt) が適用されます。

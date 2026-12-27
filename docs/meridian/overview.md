# 全体の地図

Meridian は、広告費と売上などの時系列から「どの広告がどれだけ効いたか」をベイズ推定し、予算配分を提案するライブラリ。

## 処理の流れ

```mermaid
flowchart TD
  A["入力データ<br>KPI・広告量・費用・統制変数・人口"] --> B["前処理<br>人口と中央値でそろえる"]
  B --> C["広告の変換<br>Adstock → Hill"]
  P["事前分布<br>ROI など"] --> D
  C --> D["階層ベイズモデル<br>対数事後密度"]
  D <-->|"値と勾配"| E["NUTS<br>事後分布のサンプル"]
  E --> F["分析<br>増分・ROI・応答曲線"]
  F --> G["予算最適化"]
```

NUTS は、対数事後密度とその勾配を何度も計算する。**速さを決めるのはこの部分**で、Rust と Blood を比べる対象もここになる。

## 部品と規模

行数は `*_test.py` と `test_*` を除いた Python の行数で、コメントも含む。

| 部品 | 場所 | 行数 | 役割 | このプロジェクトでは |
|---|---|---:|---|---|
| データ | `data/` | 5,314 | 読み込み、形と値の検査 | 本家を使う |
| モデル | `model/` | 15,091 | 変換、数式、事前分布、推定 | **推定だけを差し替える** |
| 探索的分析 | `model/eda/` | 8,327 | モデル前のデータ点検 | 本家を使う |
| 較正 | `model/calibration/` | 2,708 | 実験結果から事前分布を作る | 本家を使う |
| 分析 | `analysis/` | 19,525 | ROI、最適化、図、レポート | 本家を使う。遅ければ後で移す |
| 診断 | `analysis/review/` | 6,454 | 当てはまりの自動点検 | 本家を使う |
| 保存形式 | `schema/` | 16,141 | protobuf との変換 | 本家を使う |
| 計算基盤 | `backend/` | 2,773 | TensorFlow と JAX の差を吸収 | 推定では使わず、Rust か Blood で書く |

## 読むべきファイル

全部を読む必要はない。中核は次のファイルにある。

| ファイル | 内容 |
|---|---|
| `model/adstock_hill.py` | Adstock と Hill |
| `model/transformers.py` | 広告量、KPI、統制変数のスケーリング |
| `model/knots.py` | 時間変化するベースラインの重み |
| `model/prior_distribution.py` | 事前分布と既定値 |
| `model/equations.py` | ROI から係数を逆算する式 |
| `model/posterior_sampler.py` | 同時分布の定義と NUTS の呼び出し |
| `analysis/analyzer.py` | 増分、ROI、応答曲線 |
| `analysis/optimizer.py` | 予算最適化 |

# Python から使う形

**状態: 土台は単独版の `fit()`、`load()`、`Model`。ここにあるのは、v0.1.0 の後に足すものの設計。**

## 決まったこと(2026-12-28)

- **本家と同じ書き方では動かさない。** 本家なしで動く単独版を育てる。
- **変換はパッケージの外に置く。** 本体は決まった形のデータを受け取り、単純な形で返す。pandas や xarray の形に直すのは、利用者のコードがする。
- 本家のコードは同梱しない。計算は Rust でする。
- 本家は、テストで値を照合する相手としてだけ使う。

本家と一緒に使う `install()` は、別の入口として残す([設計](design.md#差し替えの使い方))。

ここから下は案。作りながら見直す。

## 入力と出力の形

| | 形 | 今 |
|---|---|---|
| 入力: 列の役割とモデルの設定 | TOML のファイルか、同じ形の dict。コマンドと共通 | ある |
| 入力: データ | CSV か、pandas の `DataFrame`。1行が1地域の1期間 | ある |
| 出力: チャネルごとの結果 | `report().rows`、`optimize().rows`。dict のリスト | ある |
| 出力: 期間ごとの実績、予測、ベースライン、チャネルの貢献 | dict のリスト | 足す |
| 出力: 反応曲線 | dict のリスト | 足す |
| 出力: 推定のサンプル | 名前ごとに、次元の名前、大きさ、値の並び | 足す |
| 出力: レポート | HTML と、文字だけの表 | ある |

- **依存するパッケージは 0 のままにする。** numpy、pandas、xarray は import しない。`DataFrame` は、渡されたものに CSV を書き出させて読む。
- 表は、`pd.DataFrame(rows)` でそのまま `DataFrame` になる形にする。
- 推定のサンプルは大きいので、dict のリストにしない。`numpy.asarray()` が写さずに読める形(バッファー)で返す。
- 値の名前は、コマンド、レポート、Python でそろえる。
- 設定できることを増やすときは、設定ファイルに足す。コマンドからも、後で作る MCP からも同じように使えるため。

## 外に置く変換

別のパッケージにはせず、見本のコードとして置く。次の2つで、本家向けに書いたコードの多くを移せる。

```python
import pandas as pd
import xarray as xr


def to_xarray(rows, metrics=("incremental", "roi")):
    """report().rows を、本家の summary_metrics に近い形にする。"""
    table = pd.DataFrame(rows).set_index("channel")
    parts = {"mean": "", "ci_lo": "_low", "ci_hi": "_high"}
    return xr.Dataset(
        {m: (("channel", "metric"), table[[m + p for p in parts.values()]].to_numpy())
         for m in metrics},
        coords={"channel": table.index.to_numpy(), "metric": list(parts)},
    )


def columns_from_coords(c):
    """本家の CoordToColumns と同じ項目の dict を、設定の columns にする。"""
    def name(column):
        return column.rsplit("_", 1)[0]

    same = ("geo", "time", "kpi", "population", "revenue_per_kpi", "controls")
    return {k: c[k] for k in same if c.get(k)} | {
        "media": [{"name": name(i), "impressions": i, "spend": s}
                  for i, s in zip(c.get("media", []), c.get("media_spend", []))],
        "rf": [{"name": name(r), "reach": r, "frequency": f, "spend": s} for r, f, s in
               zip(c.get("reach", []), c.get("frequency", []), c.get("rf_spend", []))],
        "organic_media": [{"name": i, "impressions": i} for i in c.get("organic_media", [])],
        "non_media": c.get("non_media_treatments", []),
    }
```

オーガニックのリーチとフリークエンシーは、この見本では扱わない。

## 本家の公式ノートブックを移すとき

| ノートブック | 状況 |
|---|---|
| [RF Demo](https://github.com/google/meridian/blob/main/demo/Meridian_RF_Demo.ipynb) | データの指定、推定、レポートの呼び出しを書き換えれば、今の単独版で動く。個別の図は HTML レポートで代える |
| [Getting Started](https://github.com/google/meridian/blob/main/demo/Meridian_Getting_Started.ipynb) | ノットの自動選択(`enable_aks`)、別のデータでの予算の試算(`new_data`)、診断カードが未対応 |
| [Full Funnel](https://github.com/google/meridian/blob/main/demo/Meridian_Full_Funnel.ipynb) | 本家の内部のメソッドを上書きしているので、そのままは移せない。[合成の計算](roadmap.md#フルファネル)は Rust にあり、入口を足せば同じ分析ができる |

RF Demo と同じデータの推定、2つのレポート、予算最適化までを、依存を何も入れていない環境で動かして確かめた(2026-12-28、クラウドの Linux、4 CPU、11 秒、1回)。サンプルの回数はノートブックと違う。

## 足す順番

1つずつ PR を分ける。

| 順 | 足すもの | 完了条件 |
|---|---|---|
| 1 | 期間ごとの結果と反応曲線の数値 | HTML レポートの図と同じ値が、dict のリストで取れる |
| 2 | 推定のサンプル | numpy があれば配列になり、なくても取り出せる。事後平均がレポートの値と合う |
| 3 | 設定: 事前分布、`saturation_spec` にあたる「Hill なし」、チャネルごとの予算の制約と配分の中心 | 同じ設定の Rust のテストと、同じ値になる。コマンドからも使える |
| 4 | フルファネルの合成 | 2本の設定から、合成した ROI と予算最適化まで動く。Rust のテストと同じ値になる |
| 5 | ノットの自動選択、別のデータでの試算 | 本家の正解データと照合する。Getting Started の、診断カードを除く分析ができる |

計算は 1〜4 のほとんどが `meridian-core` にあり、主に入口を足す作業になる。5 は計算から作る。

## 採らなかった案

| 案 | 採らなかった理由 |
|---|---|
| 本家と同じ import で動かす | クラス、引数、返す型をすべてそろえ、本家の更新(2026 年だけで 14 回)も追うことになる。返す型に pandas と xarray が要る |
| 本家を同梱し、計算の土台だけを替える | 本家のコードを製品に入れないと決めた。依存も約 0.4 GB 残る |
| pandas や xarray に似た型を自作する | 決めた範囲の外の操作や、図のライブラリへの受け渡しで止まる |

本家 2.3.0 の `load`、`spec`、`model`、`analyzer`、`optimizer` から import をたどった 34 ファイルでは、ライブラリの名前から呼ぶ関数が、NumPy 88 種類(609 か所)、pandas 10 種類(24 か所)、xarray 5 種類(29 か所)だった。NumPy は大半が計算で、Rust で済む。pandas と xarray は、主に入力の整形と、返す表の組み立てに使われている。

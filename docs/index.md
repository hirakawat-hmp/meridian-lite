# meridian-lite

Google の MMM ライブラリ [Meridian](https://github.com/google/meridian) の中核を、Rust で実装するプロジェクト。GPU なしでも速く、軽く動くことを目指す。

## 読む順番

1. [全体の地図](meridian/overview.md): Meridian が何をしていて、どこを作るのか
2. [クラスと API の構成](meridian/api.md): 本家をどう使い、どのクラスが何をするのか
3. [モデルの数式](meridian/model.md): 実装の中心になる計算
4. [設計](design.md): 何をどこに作り、本家とどうつなぐか
5. [ロードマップ](roadmap.md): 作る順番と、各段階の完了条件

## ディレクトリ

| 場所 | 中身 |
|---|---|
| `docs/` | このドキュメント。Markdown が原本 |
| `meridian-rs/` | 中核と、Python との接続 |
| `golden/` | 本家の環境と、照合用の正解データの書き出し |
| `meridian-blood/` | Blood で書くとどれくらい速いかを比べる実験 |

## ドキュメントの見かたと足しかた

```sh
mise trust     # 最初の1回だけ
mise run docs  # http://localhost:3000 が開く。保存すると自動で更新される
```

- ページを足したら `docs/SUMMARY.md` に1行加える。載せないとサイトに出ない。
- 数式は `math`、図は `mermaid` のコードブロックで書く。表示にはネット接続が要る。
- Meridian の説明には、根拠にしたファイル名を添える。対象の版は **v2.3.0 直後のコミット `bd907b3`**(2026-12-18)。
- 調べたことは `docs/research/` に日付つきで置く。

# meridian-lite

Google Meridian 2.3.0(MMM)を Rust で書き直し、GPU なしで速く、軽く動かす。製品は Python も本家も要らない Rust の実行ファイル1つで、入口はローカル MCP になる(形式は未決)。

今の段階と次にすることは [docs/roadmap.md](docs/roadmap.md)、構成と対応範囲は [docs/design.md](docs/design.md) を見る。

## 決まっていること

- 計算と判定は `meridian-core` に書く。`meridian-core` は Python、CSV、HTML のことを知らない。
- 本家の Python コードは写さず、製品にも入れない。本家を使うのは、正解データ作りとベンチマークだけ。
- `meridian_lite.install()`(本家の推定だけを差し替える)は残す。本家のインターフェースを変えない。
- `meridian_lite` のほかの入口(`fit()` など)は、本家なしで動かす。本家と同じ階層の名前(`model`、`analysis`、`data` など)は使わない。
- 本家と値を合わせる。許す誤差を、黙って緩めない。合わないときは原因を調べ、理由をテストに書く。
- 未対応の設定は、近い設定に読み替えず、理由を示してエラーにする。
- Blood は速さを比べる実験だけに使う。
- 速さは、実行時間と、有効サンプル数(ESS)あたりの時間の2つで見る。同じマシンか同じジョブで続けて測ったものどうしだけを、比で比べる。クラウドの仮想マシンでもよいが、秒数そのものでは判断しない。

## 書き方

- 頼まれたことを満たす、いちばん小さい実装にする。使わない設定、抽象、依存を足さない。`unsafe` は使わない。
- 文書、コメント、エラー文は日本語で短く。公開リポジトリなので、利用者の組織、取引、実データが分かることは書かない。
- 結果を文書に書くときは、測った日、マシン、回数と、未確認のことも書く。

## 準備とテスト

Rust 1.101 以上が要る。正解データ(約 50 MB)は git になく、本家で一度作ったものをリリースに置いてある。最初に取る。

```sh
curl -fL "https://github.com/hirakawat-hmp/meridian-lite/releases/download/$(golden/tag.sh)/golden.tar.gz" | tar -xz -C golden
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

- 正解データを作るファイル(`golden/tag.sh` に並ぶもの)を変えたら、コミットして push し、Actions の `golden` をそのブランチで動かしてから、`test` を再実行する。普段の自動テストでは本家を動かさない。
- `meridian-core` の推定か `meridian-py` を変えたら、wheel を作り直して `check_install.py` と `check_standalone.py` も動かす([golden/README.md](golden/README.md))。`&` を付けて動かすと、中断のテストが失敗する。
- レポートを変えたら、`cargo run --release -p meridian-report --example report -- <CSV> <出力先>` で作り、ブラウザで見て確かめる。
- ベンチマークは、Actions の `benchmark` を手動で動かす。普段は Rust だけを測り、倍率が要るときだけ、本家も同じマシンで測る。

## 変更の進め方

- `main` には直接 push できない。`main` から新しいブランチを作り、プルリクエストを squash で取り込む。
- 取り込んだブランチは使い回さない。1つのプルリクエストは、1つの目的に絞る。
- 並行して作業するときは、同じファイルを触らないように分ける。

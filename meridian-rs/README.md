# meridian-rs

モデルと NUTS を持つ `meridian-core` と、Python につなぐ `meridian-py` を置く。`meridian-py` は、Python パッケージ `meridian_lite` になる。本家なしで動く入口([使い方](../README.md#python-だけでcsv-からレポートまで))と、本家 Meridian 2.3.0 の NUTS 推定だけを差し替える `install()` がある。`meridian-io` は、CSV と設定の読み込みと、学習したモデルの保存。`meridian-report` は、推定の結果と予算最適化の、HTML レポートと文字だけの表。`meridian-cli` は、これらをターミナルから使うコマンド `meridian-lite`([使い方](../README.md#rust-だけでcsv-からレポートまで))。[設計](../docs/design.md)と[ロードマップ](../docs/roadmap.md)を見る。

CSV から予算最適化と保存までの例: `cargo run --release -p meridian-io --example optimize`

CSV から2つのレポートまでの例: `cargo run --release -p meridian-report --example report -- <CSV> <出力先>`

## ビルドと使い方

リポジトリの一番上で実行する。Rust と [uv](https://docs.astral.sh/uv/) が要る。

```sh
uvx maturin build --release -m meridian-rs/crates/meridian-py/Cargo.toml -o target/wheels
uv pip install target/wheels/meridian_lite-*.whl    # google-meridian==2.3.0 が入っている環境に入れる
```

```python
import meridian_lite
meridian_lite.install()              # fallback="error" なら、未対応の設定を本家に回さず例外にする

from meridian.model import model     # ここから下は今までのコードのまま
```

対応していない設定は、理由を警告に出して本家で計算する。対応する範囲は[設計](../docs/design.md#最初に対応する範囲)を見る。

本家との違い:

- 同じ `seed` でも、サンプルは一致しない。
- `inference_data.trace` に `accept_ratio` と `is_accepted` がない。
- `n_chains` に列を渡しても分割せず、合計の数のチェーンをまとめて動かす。同時に動くのは CPU の数まで。
- 進み具合の通知は、全チェーンの平均が1回進むごと。`draw` はその平均の回数。

## テスト

```sh
cargo clippy --all-targets -- -D warnings
cargo test                           # 先に golden/ で正解データを作る
```

Python を通した確認は [golden/README.md](../golden/README.md) の `check_install.py`。

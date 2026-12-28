# Blood と Rust の現状

2026-12-27 時点。Blood は変化が速いので、使う前に確かめ直す。

## Rust

- 最新の安定版は [1.101.0](https://github.com/rust-lang/rust/releases/tag/1.101.0)(2026-12-24 公開)。
- 使えそうなクレート: `nuts-rs` 0.19.1、`faer` 0.24.4、`statrs` 0.19.1、`rand_distr` 0.6.0。まだ試していない。

## Blood

[anomalyco/blood](https://github.com/anomalyco/blood)。同名の別言語 `jkindrix/blood` とは無関係。

| 項目 | 内容 |
|---|---|
| 最新版 | 0.0.25(2026-12-27)。手元は 0.0.23 |
| 成熟度 | プレアルファ版。1.0 まで互換性がなく、公式が本番で使わないよう警告 |
| 安全性 | [所有権の検査に既知の穴](https://github.com/anomalyco/blood/blob/HEAD/.github/SECURITY.md)がある |
| 数値計算 | f64 の SIMD は4個幅まで。`pow`、`erf`、正規乱数、基本的な BLAS がある |
| 見当たらないもの | 自動微分、`lgamma`、コレスキー分解 |

2026-12-28 に、0.0.25 で対数密度と勾配を書いた([結果](https://github.com/hirakawat-hmp/meridian-lite/blob/main/meridian-blood/README.md))。Linux のクラウド環境でも動く。既定で AVX2 を使う(x86-64-v3)ので、速さを比べるときは Rust 側もそろえる。

## Rust から Blood を呼べるか

**呼べる。** Blood 0.0.23 で書いた Adstock + Hill を静的ライブラリにし、Rust 1.101.0 から C ABI で呼んだ。200 点の結果は Rust 版と完全に一致した(Apple M5 Pro)。速度は測っていない。

- `package.blood` の `ffi.symbols` に、公開する関数名も書く。ないとビルドで断られる。
- ビルド: `blood build kern --emit staticlib --emit-header kern.h -o libkern.a`
- Blood の `[f64]` は、C 側ではポインタと長さの2つの引数になる。
- 整数のあふれ検査は、最適化したビルドにも残る。速さを比べるときは条件をそろえる。

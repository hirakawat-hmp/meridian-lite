# golden

本家 Meridian 2.3.0 の環境と、照合に使う正解データの書き出し。

```sh
cd golden
uv sync
uv run python export.py            # 全部のケースを out/*.npz に。4つずつ並列で約3分
uv run python export.py all_geo    # 1つだけ。roi、coef、*_small、large と、common.py の TYPE_CASES の _geo、_nat、前処理の端の条件の prep_*
uv run python export_media.py      # out/media.npz。Adstock と Hill の端の条件
uv run python export_csv.py        # out/all_geo.csv と all_nat.csv。CSV の読み込みの照合に使う
uv run python check_golden.py      # 正解データを NumPy だけで検算(全部の書き出し後)
uv run python truth.py             # 勾配が桁落ちする成分を、60桁の十進数で計算し直す
uv run python profile_stock.py     # 本家の勾配の時間と回数。large を付けると、大きいモデルの時間
```

差し替えの確認は、wheel を入れてから実行する。`uv sync` や `--no-sync` のない `uv run` は wheel を消すので、入れた後は `--no-sync` を付ける。

```sh
# golden/ で実行する。Rust を変えたら、この2行をやり直す
uvx maturin build --release -m ../meridian-rs/crates/meridian-py/Cargo.toml -i .venv/bin/python -o ../target/wheels
uv pip install --reinstall --no-deps ../target/wheels/meridian_lite-*.whl
uv run --no-sync python check_install.py          # 全部。約1分半
uv run --no-sync python check_install.py base     # 組ごと(base、geo、nat)。どれも1分以内
uv run --no-sync python check_install.py basic    # 1つだけ(basic、priors_types、fallback、all_geo、rf_nat など)
```

各ケースには生の入力、設定、本家の前処理の値も入る。Rust の前処理と後処理は `tests/golden_prepare.rs` が照合する。

`export.py` は、固定のサンプル(2チェーン × 5)から本家の `Analyzer` で求めた値も `out/analysis/*.npz` に書き出す(`export_analysis.py`。`large` を除く)。Rust の分析は `tests/golden_analysis.rs` が照合する。

代表的なモデルとフルファネルの2本(`funnel_*`)では、本家の予算最適化の結果を `out/optimize/*.npz` にも書き出し(`export_optimize.py`)、`tests/golden_optimize.rs` が照合する。

`data/geo_media.csv` は Meridian に付属する模擬データ(Apache-2.0、https://github.com/google/meridian)。リーチとフリークエンシー、オーガニック、広告以外の施策は付属しないので、`common.py` の `synthesize` が、乱数の種を固定してこのデータから作る。`out/` は git に入れず、上のコマンドで作り直す。

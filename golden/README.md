# golden

本家 Meridian 2.3.0 の環境と、照合に使う正解データの書き出し。

```sh
cd golden
uv sync
uv run python export.py roi        # out/roi.npz。ほかに coef、roi_small、coef_small
uv run python export_media.py      # out/media.npz。Adstock と Hill の端の条件
uv run python check_golden.py      # 正解データを NumPy だけで検算(4種類の書き出し後)
uv run python check_install.py     # 差し替えの確認
uv run python profile_stock.py     # 本家の勾配の時間と回数
```

`data/geo_media.csv` は Meridian に付属する模擬データ(Apache-2.0、https://github.com/google/meridian)。`out/` は git に入れず、上のコマンドで作り直す。

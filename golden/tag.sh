#!/bin/sh
# 今のコミットに合う正解データの、リリースのタグ。作るファイルのどれかが変わると、タグも変わる
cd "$(dirname "$0")" || exit 1
hash=$(git rev-parse HEAD:./export.py HEAD:./export_analysis.py HEAD:./export_optimize.py \
  HEAD:./export_media.py HEAD:./export_csv.py HEAD:./common.py HEAD:./uv.lock HEAD:./data/geo_media.csv) || exit 1
echo "golden-$(echo "$hash" | git hash-object --stdin | cut -c1-12)"

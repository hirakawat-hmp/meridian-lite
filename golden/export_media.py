"""Adstock と Hill の正解を、既定以外の設定や端の条件も含めて書き出す。"""
import pathlib

import numpy as np
from meridian.model import adstock_hill

# 地域、広告の期間、KPI の期間、max_lag
SHAPES = [
    (2, 30, 30, 8),   # 過去の広告がない
    (2, 38, 30, 8),   # 過去の広告がちょうど足りる
    (2, 33, 30, 8),   # 一部だけある
    (2, 45, 30, 8),   # 余分にある
    (1, 5, 5, 8),     # 窓よりデータが短い
    (3, 12, 12, 0),   # 減衰なし
    (1, 1, 1, 8),
]
alpha = np.array([0.0, 0.3, 0.95, 1.0, 0.5, 0.7])
ec = np.array([0.1, 0.8, 3.0, 10.0, 1.0, 0.5])
slope = np.array([1.0, 1.0, 1.0, 1.0, 0.6, 2.7])

rng = np.random.default_rng(0)
out = {"alpha": alpha, "ec": ec, "slope": slope, "n_cases": np.array(len(SHAPES))}
for i, (g, tm, t, lag) in enumerate(SHAPES):
    media = rng.lognormal(0, 1, (g, tm, len(alpha))) * (rng.random((g, tm, len(alpha))) > 0.3)
    a = adstock_hill.AdstockTransformer(alpha=alpha, max_lag=lag, n_times_output=t).forward(media)
    h = np.asarray(adstock_hill.HillTransformer(ec=ec, slope=slope).forward(a))
    assert h.dtype == np.float64 and np.isfinite(h).all()
    out |= {f"media_{i}": media, f"expected_{i}": h, f"dims_{i}": np.array([t, lag])}
path = pathlib.Path(__file__).parent / "out" / "media.npz"
path.parent.mkdir(exist_ok=True)
np.savez(path, **out)
print(f"media: {len(SHAPES)} 通り")

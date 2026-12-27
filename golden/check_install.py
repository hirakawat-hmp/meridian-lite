"""仮の install() が、同じ seed で本家と同じ結果を出し、最適化まで動くことを確かめる。"""
import pathlib
import sys
import time

import numpy as np
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "meridian-rs/crates/meridian-py/python"))
from common import build_model

import meridian_lite
from meridian.analysis import analyzer, optimizer

ARGS = dict(n_chains=2, n_adapt=60, n_burnin=20, n_keep=30, seed=1)


def run():
    mmm = build_model(n_geos=5, n_times=60)
    start = time.time()
    mmm.sample_posterior(**ARGS)
    print(type(mmm.posterior_sampler_callable).__name__, f"{time.time() - start:.1f}s", flush=True)
    return mmm


stock = run()
meridian_lite.install()
ours = run()
meridian_lite.uninstall()

assert type(ours.posterior_sampler_callable).__name__ == "FastPosteriorSampler"
assert stock.inference_data.groups() == ours.inference_data.groups()
for group in stock.inference_data.groups():
    a, b = stock.inference_data[group], ours.inference_data[group]
    xr.testing.assert_equal(a, b)
    assert {k: (v.dtype, v.dims) for k, v in a.items()} == {k: (v.dtype, v.dims) for k, v in b.items()}
print("inference_data: 全グループが本家と完全に一致", stock.inference_data.groups())

roi = [np.asarray(analyzer.Analyzer(model_context=m.model_context, inference_data=m.inference_data).roi())
       for m in (stock, ours)]
np.testing.assert_array_equal(*roi)
opt = [optimizer.BudgetOptimizer(m).optimize().optimized_data for m in (stock, ours)]
xr.testing.assert_equal(*opt)
print("ROI と予算最適化も一致。最適化後の費用:", opt[1].spend.values)

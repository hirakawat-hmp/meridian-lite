"""本家の推定で、勾配1回の時間と回数を測る。

引数に large を付けると、40地域 × 156週に全種類を足したモデルで、勾配1回の時間だけを測る
(点は Rust の examples/bench.rs と同じ。先に `export.py large`)。
"""
import pathlib
import sys
import time

import jax
import numpy as np
from common import ALL_TYPES, build_model
from meridian import backend

large = sys.argv[1:] == ["large"]
mmm = build_model(n_geos=40, add=ALL_TYPES) if large else build_model()
sampler = mmm.posterior_sampler_callable
setup = backend._flat_nuts_setup(sampler._get_joint_dist_sampling(), 1, current_state=None, seed=jax.random.PRNGKey(0))
f = jax.jit(jax.value_and_grad(lambda x: setup.target.log_prob([x])))
x = setup.initial_state[0]
if large:
    x = jax.numpy.asarray(np.load(pathlib.Path(__file__).parent / "out" / "large.npz")["x"][1])
jax.block_until_ready(f(x))
times = []
for _ in range(7):
    t = time.perf_counter()
    for _ in range(300):
        jax.block_until_ready(f(x))
    times.append((time.perf_counter() - t) / 300 * 1e6)
print(f"勾配1回(1チェーン): 最小 {min(times):.0f}us 中央値 {np.median(times):.0f}us"
      f"({x.shape[0]} 次元)", flush=True)
if large:
    sys.exit()

t = time.perf_counter()
mmm.sample_posterior(n_chains=4, n_adapt=150, n_burnin=20, n_keep=50, seed=0)
total = time.perf_counter() - t
steps = mmm.inference_data.sample_stats.n_steps.values
print(f"推定 4チェーン x 220回: {total:.1f}s(コンパイルと後処理を含む) "
      f"1回あたりの勾配計算: 中央値 {np.median(steps):.0f} 最大 {steps.max()} "
      f"発散 {int(mmm.inference_data.sample_stats.diverging.sum())}")

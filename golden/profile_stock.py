"""本家の推定で、勾配1回の時間と回数を測る。"""
import time

import jax
import numpy as np
from common import build_model
from meridian import backend

mmm = build_model()
sampler = mmm.posterior_sampler_callable
setup = backend._flat_nuts_setup(sampler._get_joint_dist_sampling(), 1, current_state=None, seed=jax.random.PRNGKey(0))
f = jax.jit(jax.value_and_grad(lambda x: setup.target.log_prob([x])))
x = setup.initial_state[0]
jax.block_until_ready(f(x))
times = []
for _ in range(7):
    t = time.perf_counter()
    for _ in range(300):
        jax.block_until_ready(f(x))
    times.append((time.perf_counter() - t) / 300 * 1e6)
print(f"勾配1回(1チェーン): 最小 {min(times):.0f}us 中央値 {np.median(times):.0f}us", flush=True)

t = time.perf_counter()
mmm.sample_posterior(n_chains=4, n_adapt=150, n_burnin=20, n_keep=50, seed=0)
total = time.perf_counter() - t
steps = mmm.inference_data.sample_stats.n_steps.values
print(f"推定 4チェーン x 220回: {total:.1f}s(コンパイルと後処理を含む) "
      f"1回あたりの勾配計算: 中央値 {np.median(steps):.0f} 最大 {steps.max()} "
      f"発散 {int(mmm.inference_data.sample_stats.diverging.sum())}")

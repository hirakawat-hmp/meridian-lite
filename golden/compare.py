"""本家と Rust 版の事後分布と速さを、同じデータと同じ回数で比べる。

先に `cargo run --release --example sample -- 1000 500 1000 1` で out/rust.npz を作る。
本家は何分もかかるので out/stock.npz に残し、2回目からはそれを使う。
"""
import pathlib
import time

import arviz as az
import numpy as np

OUT = pathlib.Path(__file__).parent / "out"
golden = np.load(OUT / "roi.npz")
names = [str(n) for n in golden["param_names"]]
rust = np.load(OUT / "rust.npz")
n_keep = rust["values"].shape[1]

stock_path = OUT / "stock.npz"
if not stock_path.exists():
    from common import build_model

    mmm = build_model()
    start = time.perf_counter()
    mmm.sample_posterior(n_chains=4, n_adapt=1000, n_burnin=500, n_keep=n_keep, seed=1)
    seconds = time.perf_counter() - start
    post, stats = mmm.inference_data.posterior, mmm.inference_data.sample_stats
    np.savez(stock_path, seconds=seconds, n_steps=stats.n_steps.values,
             diverging=stats.diverging.values, **{n: post[n].values for n in names if n in post},
             **{f"derived_{n}": post[n].values for n in ("beta_gm", "gamma_gc")})
stock = dict(np.load(stock_path))
assert stock["n_steps"].shape[1] == n_keep, "回数が違う。out/stock.npz を消して作り直す"

r, at = {}, 0
for name in names:
    shape = golden[f"latent_{name}"].shape[1:]
    size = int(np.prod(shape, dtype=int))
    r[name] = rust["values"][:, :, at:at + size].reshape(4, n_keep, *shape)
    at += size
assert at == rust["values"].shape[2]
# z は本家の結果に残らないので、地域ごとの係数にして比べる
s = {n: stock[n] for n in names if n in stock}
s["gamma_gc"] = stock["derived_gamma_gc"]
r["gamma_gc"] = r["gamma_c"][:, :, None] + r["xi_c"][:, :, None] * r["gamma_gc_dev"]
s.pop("slope_m")

worst = {}
for label, draws, seconds, steps in (
    ("本家", s, float(stock["seconds"]), stock["n_steps"]),
    ("Rust", {n: r[n] for n in s}, float(rust["seconds"]), rust["n_steps"]),
):
    data = az.convert_to_dataset(draws)
    ess, rhat = az.ess(data), az.rhat(data)
    low = min(ess, key=lambda n: float(ess[n].min()))
    ess_min = float(ess[low].min())
    print(f"{label}: {seconds:6.1f}s  最小ESS {ess_min:4.0f}({low})  ESSあたり {seconds / ess_min * 1000:6.0f}ms  "
          f"最大R-hat {max(float(rhat[n].max()) for n in rhat):.3f}  勾配の回数 中央値 {np.median(steps):.0f}")
    worst[label] = data, az.mcse(data)

# 平均の差を、サンプル数から決まる誤差(MCSE)で割る。同じ分布なら、ほぼ標準正規に従う
(sd, se), (rd, re) = worst["本家"], worst["Rust"]
z = np.concatenate([
    ((rd[n].mean(("chain", "draw")) - sd[n].mean(("chain", "draw"))) / np.hypot(se[n], re[n])).values.ravel()
    for n in sd
])
print(f"平均の差 / 誤差: {len(z)} 個の標準偏差 {z.std():.2f}(1 前後なら同じ分布) 最大 {np.abs(z).max():.1f}")
for n in ("roi_m", "alpha_m", "ec_m", "sigma"):
    show = lambda d: np.round(np.atleast_1d(d[n].mean(("chain", "draw")).values), 3)
    print(f"  {n}: 本家 {show(sd)} Rust {show(rd)}")

"""本家と Rust 版の推定を、同じデータと同じ回数で比べる。GitHub Actions から使う。

  python benchmark.py run geo stock 1 out.json   1回測る。実装は stock か rust。1回ごとに新しいプロセスで動かす
  python benchmark.py table 結果の場所            集めた JSON を Markdown の表にする

本家の結果がなければ、表では stock.json(2026-12-28 に GitHub Actions の Linux で測った値)を使う。
別のマシンの時間なので倍率は出さず、事後平均だけを比べる。"""
import collections
import json
import os
import pathlib
import platform
import statistics
import sys
import time

MODELS = {
    "geo": ("地域別(20地域 × 156週)", {}),
    "geo_all": ("地域別、全種類入り(10地域 × 156週)", dict(n_geos=10, all_types=True)),
    "national_all": ("全国、全種類入り(156週)", dict(n_geos=1, all_types=True)),
}
SAMPLING = dict(n_chains=4, n_adapt=1000, n_burnin=500, n_keep=1000)


def peak_mb():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def run(name, impl, seed, path):
    import arviz as az
    import numpy as np
    from common import ALL_TYPES, build_model

    if impl == "rust":
        import meridian_lite

        meridian_lite.install(fallback="error")
    args = dict(MODELS[name][1])
    if args.pop("all_types", False):
        args["add"] = ALL_TYPES
    mmm = build_model(**args)
    sampling = SAMPLING | json.loads(os.environ.get("BENCH_SAMPLING", "{}"))
    start = time.perf_counter()
    mmm.sample_posterior(**sampling, seed=int(seed))
    seconds = time.perf_counter() - start
    peak = peak_mb()  # 下の集計の分を含めない

    posterior = mmm.inference_data.posterior
    # 固定値は除く
    posterior = posterior[[n for n in sorted(posterior) if float(posterior[n].std()) > 1e-12]]

    def flat(values):
        return np.concatenate([values[n].values.ravel() for n in posterior])

    # 全国モデルの基準の地域のように、変数の一部だけが固定値のこともある
    free = flat(posterior.std(("chain", "draw"))) > 1e-12
    mean, mcse, ess, rhat = (
        flat(v)[free]
        for v in (posterior.mean(("chain", "draw")), az.mcse(posterior), az.ess(posterior), az.rhat(posterior))
    )
    stats = mmm.inference_data.sample_stats
    result = dict(
        os=os.environ.get("BENCH_OS", platform.platform()), cpus=os.cpu_count(), model=name, impl=impl,
        seed=int(seed), sampling=sampling, seconds=seconds, peak_mb=peak, ess=float(ess.min()),
        rhat=float(rhat.max()), diverging=int(stats.diverging.sum()), steps=int(stats.n_steps.sum()),
        mean=mean.tolist(), mcse=mcse.tolist(),
    )
    pathlib.Path(path).write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k not in ("mean", "mcse")})


def table(folder):
    groups = collections.defaultdict(dict)
    for path in sorted(pathlib.Path(folder).rglob("*.json")):
        r = json.loads(path.read_text())
        groups[r["model"], r["os"]][r["impl"], r["seed"]] = r

    # 本家を測っていないモデルは、保存した値で補う
    saved = {key for key, runs in groups.items() if not any(impl == "stock" for impl, _ in runs)}
    for r in json.loads((pathlib.Path(__file__).parent / "stock.json").read_text()):
        for key in saved:
            if key[0] == r["model"]:
                groups[key]["stock", r["seed"]] = r

    def show(values, digits):
        low, mid, high = min(values), statistics.median(values), max(values)
        return f"{mid:,.{digits}f}({low:,.{digits}f}〜{high:,.{digits}f})"

    print("値は中央値(最小〜最大)。時間は `sample_posterior()` の初回で、本家のコンパイルを含む。倍率は同じジョブどうしの比で、本家が保存した値のときは出さない。")
    print("最大メモリは、どちらも本家の読み込みを含む。収束していない(R-hat が 1.2 以上)回の ESS は当てにならない。\n")
    print("| モデル | マシン | 実装 | 回数 | 時間 秒 | 倍率 | 最小ESS | ESSあたり 秒 | 倍率 | 最大R-hat | 発散 | 最大メモリ MB | 平均のずれ |")
    print("|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for (model, machine), runs in sorted(groups.items()):
        for impl, label in (("stock", "本家"), ("rust", "Rust")):
            rows = [r for (i, _), r in runs.items() if i == impl]
            if not rows:
                continue
            speed = per_ess = shift = ""
            pairs = [(runs["stock", r["seed"]], r) for r in rows if ("stock", r["seed"]) in runs]
            if impl == "stock" and (model, machine) in saved:
                label = "本家(保存した値)"
            elif impl == "rust" and pairs and (model, machine) not in saved:
                speed = show([s["seconds"] / r["seconds"] for s, r in pairs], 1)
                per_ess = show([(s["seconds"] / s["ess"]) / (r["seconds"] / r["ess"]) for s, r in pairs], 1)
            if impl == "rust" and pairs:
                shift = show([
                    statistics.pstdev(
                        (a - b) / (p * p + q * q) ** 0.5
                        for a, b, p, q in zip(s["mean"], r["mean"], s["mcse"], r["mcse"], strict=True))
                    for s, r in pairs], 2)
            print(f"| {MODELS[model][0]} | {machine}({rows[0]['cpus']} CPU) | {label} | {len(rows)} "
                  f"| {show([r['seconds'] for r in rows], 1)} | {speed} | {show([r['ess'] for r in rows], 0)} "
                  f"| {show([r['seconds'] / r['ess'] for r in rows], 3)} | {per_ess} "
                  f"| {show([r['rhat'] for r in rows], 3)} | {show([r['diverging'] for r in rows], 0)} "
                  f"| {show([r['peak_mb'] for r in rows], 0)} | {shift} |")
    print("\n「平均のずれ」は、事後平均の差を計算の誤差(MCSE)で割った値の標準偏差。同じ分布なら 1 前後。")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])

"""CSV から推定し、2つの HTML レポートを作るまでの、プロセス全体の最大メモリを測る。Linux と Mac 用。

  python memory.py csv geo_all       Rust 版に渡す CSV を out/memory/ に書く。geo は付属の CSV を使うので要らない
  python memory.py stock geo [種]    本家
  python memory.py rust geo          Rust 版。先に cargo build --release -p meridian-report --example report

モデルと推定の回数は benchmark.py と同じ。Rust 版の種は 0 に固定。
"""
import pathlib
import resource
import subprocess
import sys
import tempfile

from benchmark import MODELS, SAMPLING, peak_mb

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "out" / "memory"


def build(name, **args):
    from common import ALL_TYPES, build_model

    args |= MODELS[name][1]
    if args.pop("all_types", False):
        args["add"] = ALL_TYPES
    return build_model(**args)


def csv(name):
    OUT.mkdir(parents=True, exist_ok=True)

    def save(df):
        df.to_csv(OUT / f"{name}.csv", index=False)
        return df

    build(name, change=save)


def stock(name, seed="1"):
    from meridian.analysis import optimizer, summarizer

    def show(stage):
        print(f"{name} 本家 種{seed} {stage}まで: {peak_mb():,.0f} MB", flush=True)

    import common  # noqa: F401

    show("読み込み")
    mmm = build(name)
    mmm.sample_prior(500)  # 本家のレポートに要る。回数は公式デモと同じ
    mmm.sample_posterior(**SAMPLING, seed=int(seed))
    show("推定")
    times = mmm.input_data.time.values
    with tempfile.TemporaryDirectory() as folder:
        summarizer.Summarizer(mmm).output_model_results_summary(
            "results.html", folder, times[0], times[-1])
        show("推定の結果のレポート")
        optimizer.BudgetOptimizer(mmm).optimize().output_optimization_summary(
            "optimization.html", folder)
        show("予算最適化のレポート")


def rust(name):
    path = ROOT / "data/geo_media.csv" if name == "geo" else OUT / f"{name}.csv"
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            [ROOT.parent / "target/release/examples/report", path, folder], check=True)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"{name} Rust 全体: {peak / (2**20 if sys.platform == 'darwin' else 2**10):,.0f} MB")


if __name__ == "__main__":
    {"csv": csv, "stock": stock, "rust": rust}[sys.argv[1]](*sys.argv[2:])

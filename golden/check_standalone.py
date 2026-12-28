"""wheel だけを入れた環境で、本家なしの入口(fit から report、optimize まで)を確かめる。

コマンド meridian-lite と同じ結果になることを見る。使い方(本家の入った golden/.venv は使わない):

    uv run --no-project --with ../target/wheels/meridian_lite-*.whl --with pandas \
        python check_standalone.py ../target/release/meridian-lite
"""
import importlib.util
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import pandas as pd

import meridian_lite as ml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

CSV = pathlib.Path(__file__).parent / "data" / "geo_media.csv"
VIEW = dict(start="2021-03-01", end="2021-06-30")


def raises(error, part, f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except error as e:
        assert part in str(e), e
    else:
        raise AssertionError(f"例外にならない: {part}")


def main():
    assert importlib.util.find_spec("meridian") is None, "本家のない環境で動かす"
    command = pathlib.Path(sys.argv[1]).resolve()
    os.chdir(tempfile.mkdtemp())

    def run(*args):
        return subprocess.run([command, *args], check=True, capture_output=True).stdout.decode()

    # 付属の CSV の、先頭の5地域と40週
    full = pd.read_csv(CSV)
    frame = full[full.geo.isin(full.geo.unique()[:5])].groupby("geo").head(40)
    frame = frame.rename(columns=lambda c: c.replace("Channel0", "テレビ"))
    frame.to_csv("data.csv", index=False)

    ml.init("data.csv", "s.toml")
    raises(FileExistsError, "s.toml", ml.init, "data.csv", "s.toml")
    run("init", "data.csv", "command.toml")
    path = pathlib.Path("s.toml")
    text = path.read_text(encoding="utf-8")
    assert text == pathlib.Path("command.toml").read_text(encoding="utf-8")
    for old, new in [("adapt = 1000", "adapt = 100"), ("keep = 1000", "keep = 100")]:
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")

    # ファイル、dict と DataFrame、コマンドのどれでも、同じモデルになる
    warnings.simplefilter("ignore", ml.ConvergenceWarning)
    run("fit", "s.toml", "command")
    ml.fit("s.toml").save("file")
    settings = tomllib.loads(text)
    del settings["csv"]
    frame["time"] = pd.to_datetime(frame["time"])
    model = ml.fit(settings, frame, progress=False)
    model.save(pathlib.Path("frame"))
    expected = pathlib.Path("command").read_bytes()
    for name in ("file", "frame"):
        assert pathlib.Path(name).read_bytes() == expected, name

    model = ml.load("command")
    print(model)
    view = ["--from", VIEW["start"], "--to", VIEW["end"], "--kpi-name", "申込数"]
    report = model.report("r.html", **VIEW, kpi_name="申込数")
    table = run("report", "command", "command-r.html", *view)
    assert table.startswith(str(report)), table
    plan = model.optimize("o.html", **VIEW, kpi_name="申込数", budget=1e6, max_increase=0.5)
    table = run("optimize", "command", "command-o.html", *view,
                "--budget", "1000000", "--max-increase", "0.5")
    assert table.startswith(str(plan)), table
    for name in ("r.html", "o.html"):
        page = pathlib.Path(name).read_text(encoding="utf-8")
        assert page == pathlib.Path(f"command-{name}").read_text(encoding="utf-8"), name
    assert report._repr_html_().startswith("<iframe")

    rows = pd.DataFrame(report.rows).set_index("channel")
    assert list(rows.index) == ["テレビ", "Channel1", "Channel2", "Channel3"]
    spend = frame[frame.time.between(VIEW["start"], VIEW["end"])]["テレビ_spend"].sum()
    assert abs(rows.spend["テレビ"] / spend - 1) < 1e-12
    assert (rows.roi_low < rows.roi).all() and (rows.roi < rows.roi_high).all()
    rows = pd.DataFrame(plan.rows)
    assert abs(rows.optimized_spend.sum() / 1e6 - 1) < 0.01
    print(rows.to_string())

    raises(ValueError, "列「cv」がありません", ml.fit,
           settings | {"columns": settings["columns"] | {"kpi": "cv"}}, frame)
    raises(ValueError, "roi_prior", ml.fit, settings | {"model": {"roi_prior": 1}}, frame)
    raises(ValueError, "csv がありません", ml.fit, settings)
    raises(ModuleNotFoundError, "google-meridian==2.3.0", ml.install)
    raises(ValueError, "どれか1つ", model.optimize, budget=1, target_roi=2)
    raises(ValueError, "YYYY-MM-DD", model.report, start="2021/03/01")
    raises(ValueError, "モデルのファイルではありません", ml.load, "data.csv")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not ml.fit(settings | {"sampling": {"chains": 1, "adapt": 10, "keep": 5}}, frame,
                          progress=False).converged
    assert [w.category for w in caught] == [ml.ConvergenceWarning]

    # Ctrl-C で止まる
    long = settings | {"sampling": {"adapt": 1_000_000}}
    threading.Timer(1.0, lambda: signal.raise_signal(signal.SIGINT)).start()
    start = time.time()
    raises(KeyboardInterrupt, "", ml.fit, long, frame)
    assert time.time() - start < 5
    print("すべて成功")


if __name__ == "__main__":
    main()

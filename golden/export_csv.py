"""meridian-io の照合に使う CSV を out/ に書き出す。中身は、export.py の同じ名前のケースの生の入力。"""
import pathlib

from common import build_model
from export import CASES

OUT = pathlib.Path(__file__).parent / "out"


def write(case):
    def save(df):
        df.to_csv(OUT / f"{case}.csv", index=False)
        return df

    build_model(**CASES[case], change=save)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for case in ("all_geo", "all_nat"):
        write(case)

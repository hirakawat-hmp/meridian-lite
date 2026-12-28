"""本家なしで、データの読み込みからレポートまでを動かす。計算は Rust がする。"""
import html
import json
import os
import sys
import warnings

from . import _native


class ConvergenceWarning(UserWarning):
    """推定が収束していない。結果は使わない。"""


def init(csv, settings):
    """CSV の列名から、設定ファイル(TOML)のひな形を作る。前からあるファイルは上書きしない。

    列の役割は推測なので、必ずファイルを開いて直す。
    """
    text = _native.settings_template(csv, settings)
    with open(settings, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)


def fit(settings, data=None, *, progress=True):
    """推定する。

    Args:
      settings: 設定ファイルの場所か、同じ形の dict。
      data: CSV の場所か、pandas の DataFrame。省くと、設定の csv を読む。
      progress: 進み具合を標準エラー出力に出すか。
    """
    path, text = (None, json.dumps(settings)) if isinstance(settings, dict) else (settings, None)
    if hasattr(data, "to_csv"):
        data = data.to_csv(index=False).encode()
    show = (lambda pct: print(f"推定中 {pct}%", file=sys.stderr, flush=True)) if progress else None
    native, notes = _native.fit(path, text, data, show)
    for note in notes:
        warnings.warn(note, stacklevel=2)
    model = Model(native)
    if not model.converged:
        warnings.warn(
            f"収束していません(最大の R-hat {model.max_rhat:.3f})。この結果は使わず、設定の adapt と"
            " keep を増やすか、データを見直してください",
            ConvergenceWarning,
            stacklevel=2,
        )
    return model


def load(path):
    """Model.save() か、コマンド meridian-lite fit で保存したモデルを読む。"""
    return Model(_native.FittedModel.load(path))


class Model:
    """推定したモデル。fit() か load() で作る。"""

    def __init__(self, native):
        self._native = native
        #: converged は、最大の R-hat が 1.2 未満か
        self.max_rhat, self.converged, self.divergences = native.convergence()

    def __repr__(self):
        return f"<meridian_lite.Model 最大の R-hat {self.max_rhat:.3f}、発散 {self.divergences} 回>"

    def save(self, path):
        """1つのファイルに保存する。前からあるファイルは置き換える。"""
        self._native.save(path)

    def report(self, path=None, *, start=None, end=None, kpi_name="KPI", currency="¥"):
        """当てはまり、貢献、ROI を出す。

        Args:
          path: HTML の保存先。前からあるファイルは置き換える。
          start, end: 見る期間(YYYY-MM-DD、両端を含む)。省くと全期間。
          kpi_name, currency: レポートでの KPI の呼び名と、通貨の記号。
        """
        view = {"start": start, "end": end, "kpi_name": kpi_name, "currency": currency}
        return _finish(self._native.report(view), path)

    def optimize(self, path=None, *, budget=None, target_roi=None, target_mroi=None,
                 max_decrease=None, max_increase=None, start=None, end=None, kpi_name="KPI",
                 currency="¥"):
        """予算の配分案を出す。

        Args:
          budget, target_roi, target_mroi: 期間の合計の予算、全体の ROI の下限、限界 ROI の下限。
            どれか1つだけ。省くと、予算を実績の合計にする。
          max_decrease, max_increase: 各チャネルの費用を減らせる、増やせる割合。0.3 なら 30%。
            省くと、予算固定で 0.3、目標ありで 1。
          ほかは report() と同じ。
        """
        goals = {"budget": budget, "target_roi": target_roi, "target_mroi": target_mroi}
        given = [goal for goal in goals.items() if goal[1] is not None] or [("budget", None)]
        if len(given) > 1:
            raise ValueError("budget、target_roi、target_mroi は、どれか1つにしてください")
        view = {"start": start, "end": end, "kpi_name": kpi_name, "currency": currency}
        return _finish(self._native.optimize(view, given[0], max_decrease, max_increase), path)


class Report:
    """分析か予算最適化の結果。print() で表、ノートブックではレポートを表示する。"""

    def __init__(self, text, page, rows):
        self.text = text
        self.html = page
        #: チャネルごとの dict の列。pandas.DataFrame(rows) で表になる
        self.rows = rows

    def __str__(self):
        return self.text

    def _repr_html_(self):
        # ページの見た目がノートブックに混ざらないよう、枠に入れる
        return (f'<iframe srcdoc="{html.escape(self.html)}" width="100%" height="800"'
                ' style="border:0"></iframe>')


def _finish(result, path):
    report = Report(*result)
    if path is not None:
        with open(os.fspath(path), "w", encoding="utf-8", newline="\n") as file:
            file.write(report.html)
    return report

//! レポートの図の部品。行に並べる図([`Rows`])と、縦横の軸を持つ図([`Plot`])の2つ。
//!
//! SVG は横に伸び縮みさせる(`preserveAspectRatio="none"`)。線と点は
//! `vector-effect` で太さと丸さを保ち、文字はすべて HTML に置く。

use std::fmt::Write;

use crate::fmt_value::{esc, short};

/// 有限な値の範囲。0 を含める。値がなければ `None`
pub(crate) fn extent(values: impl IntoIterator<Item = f64>) -> Option<(f64, f64)> {
    let mut range: Option<(f64, f64)> = None;
    for v in values.into_iter().filter(|v| v.is_finite()) {
        let (low, high) = range.unwrap_or((v, v));
        range = Some((low.min(v), high.max(v)));
    }
    range
}

/// きりのよい目盛りと、それを含む範囲。区切りは `count` 個くらい
fn ticks((low, high): (f64, f64), count: f64) -> ((f64, f64), Vec<f64>) {
    // 桁あふれを避ける
    let (mut low, mut high) = (low.clamp(-1e300, 1e300), high.clamp(-1e300, 1e300));
    if high - low <= high.abs().max(low.abs()) * 1e-9 {
        let pad = if high == 0.0 { 1.0 } else { high.abs() * 0.5 };
        (low, high) = (low - pad, high + pad);
    }
    let raw = (high - low) / count;
    let power = 10f64.powf(raw.log10().floor());
    let step =
        power * [1.0, 2.0, 2.5, 5.0, 10.0].into_iter().find(|m| m * power >= raw).unwrap_or(10.0);
    let first = (low / step + 1e-9).floor();
    let last = (high / step - 1e-9).ceil();
    let values: Vec<f64> =
        (0..=(last - first).clamp(1.0, 20.0) as usize).map(|i| (first + i as f64) * step).collect();
    ((values[0], values[values.len() - 1]), values)
}

/// `range` の中の位置を 0 から 1000 にする。範囲の外は、枠の少し外で止める
fn at(v: f64, (low, high): (f64, f64)) -> f64 {
    ((v - low) / (high - low) * 1000.0).clamp(-50.0, 1050.0)
}

pub(crate) fn legend(items: &[(&str, &str)]) -> String {
    let mut out = String::from("<ul class=\"legend\">");
    for (class, label) in items {
        let _ = write!(out, "<li><i class=\"key {class}\"></i>{}</li>", esc(label));
    }
    out + "</ul>"
}

/// 行の中の1つの印。
pub(crate) enum Mark {
    /// 0 から `value` までの棒。区間があれば、重ねて線で示す
    Bar { class: &'static str, value: f64, interval: Option<(f64, f64)> },
    /// 点と、区間の線。`hollow` なら白抜き
    Dot { class: &'static str, value: f64, low: f64, high: f64, hollow: bool },
}

pub(crate) struct Row {
    pub label: String,
    /// 行の右に出す値(エスケープ前)
    pub text: String,
    pub marks: Vec<Mark>,
}

/// 名前、横の図、値を1行に並べる図。どの行も同じ軸。
pub(crate) struct Rows {
    pub rows: Vec<Row>,
    /// 目盛りの表し方
    pub axis: fn(f64) -> String,
    pub unit: String,
}

impl Rows {
    pub fn render(&self, description: &str) -> String {
        let values = |m: &Mark| match *m {
            Mark::Bar { value, interval, .. } => {
                let (low, high) = interval.unwrap_or((value, value));
                [low.min(value), high.max(value)]
            }
            Mark::Dot { value, high, low, .. } => {
                [if low < 0.0 { low } else { value }, high.max(value)]
            }
        };
        let marks = || self.rows.iter().flat_map(|r| &r.marks);
        let centers = marks().map(|m| match *m {
            Mark::Bar { value, .. } | Mark::Dot { value, .. } => value,
        });
        let Some((_, top)) = extent(centers.chain([0.0])) else { unreachable!("0 がある") };
        let Some((low, high)) = extent(marks().flat_map(values).chain([0.0])) else {
            unreachable!("0 がある")
        };
        // 極端に広い区間で、ほかの値がつぶれないようにする
        let limit = if top > 0.0 { top * 3.0 } else { high };
        let clipped = high > limit;
        let (range, grid) = ticks((low.max(-limit.abs().max(1e-300) * 3.0), high.min(limit)), 4.0);
        let zero = at(0.0, range);
        let mut out =
            format!("<div class=\"rows\" role=\"group\" aria-label=\"{}\">", esc(description));
        for row in &self.rows {
            let n = row.marks.len().max(1);
            let _ = write!(
                out,
                "<div class=\"row\"><div class=\"name\">{}</div><div class=\"val\">{}</div>\
                 <svg class=\"track\" style=\"height:{}px\" viewBox=\"0 0 1000 {}\" preserveAspectRatio=\"none\" role=\"img\" aria-label=\"{} {}\">",
                esc(&row.label),
                esc(&row.text),
                (n * 14).max(18),
                n * 100,
                esc(&row.label),
                esc(&row.text),
            );
            for &v in &grid {
                let x = at(v, range);
                let _ = write!(out, "<path class=\"grid\" d=\"M{x:.1} 0V{}\"/>", n * 100);
            }
            for (i, mark) in row.marks.iter().enumerate() {
                let y = i as f64 * 100.0 + 50.0;
                match *mark {
                    Mark::Bar { class, value, interval } if value.is_finite() => {
                        let x = at(value, range);
                        let (left, width) = (x.min(zero), (x - zero).abs());
                        let _ = write!(
                            out,
                            "<rect class=\"fill {class}\" x=\"{left:.1}\" y=\"{}\" width=\"{width:.1}\" height=\"72\"/>",
                            y - 36.0
                        );
                        if let Some((low, high)) = interval
                            && low.is_finite()
                            && high.is_finite()
                        {
                            let (a, b) = (at(low, range).max(0.0), at(high, range).min(1000.0));
                            let _ = write!(
                                out,
                                "<path class=\"error\" d=\"M{a:.1} {y}H{b:.1}M{a:.1} {}v36M{b:.1} {0}v36\"/>",
                                y - 18.0
                            );
                        }
                    }
                    Mark::Dot { class, value, low, high, hollow } if value.is_finite() => {
                        if low.is_finite() && high.is_finite() {
                            let _ = write!(
                                out,
                                "<path class=\"whisker {class}\" d=\"M{:.1} {y}H{:.1}\"/>",
                                at(low, range).max(0.0),
                                at(high, range).min(1000.0)
                            );
                        }
                        let x = at(value, range);
                        let _ = write!(out, "<path class=\"dot {class}\" d=\"M{x:.1} {y}h0.01\"/>");
                        if hollow {
                            let _ = write!(out, "<path class=\"hole\" d=\"M{x:.1} {y}h0.01\"/>");
                        }
                    }
                    _ => {}
                }
            }
            let _ =
                write!(out, "<path class=\"zero\" d=\"M{zero:.1} 0V{}\"/></svg></div>", n * 100);
        }
        out.push_str("<div class=\"row axis\" aria-hidden=\"true\"><div class=\"track ticks\">");
        let zero_tick = grid.iter().position(|&v| v == 0.0).unwrap_or(0);
        for (i, &v) in grid.iter().enumerate() {
            let mut class = String::from("tick");
            if i == 0 {
                class += " first";
            } else if i + 1 == grid.len() {
                class += " last";
            }
            // 狭い幅では、0 から数えて1つおきに隠す
            if i.abs_diff(zero_tick) % 2 == 1 {
                class += " minor";
            }
            let _ = write!(
                out,
                "<span class=\"{class}\" style=\"left:{:.2}%\">{}</span>",
                at(v, range) / 10.0,
                esc(&(self.axis)(v))
            );
        }
        out.push_str("</div></div>");
        if !self.unit.is_empty() {
            let _ = write!(out, "<p class=\"unit\">軸: {}</p>", esc(&self.unit));
        }
        if clipped {
            out.push_str("<p class=\"unit\">区間が広すぎる行は、軸の右端で切っています。値は表で確かめてください。</p>");
        }
        out + "</div>"
    }
}

/// 縦横の軸を持つ図。座標は、横も縦も 0 から 1000。
pub(crate) struct Plot {
    x: (f64, f64),
    y: (f64, f64),
    y_ticks: Vec<f64>,
    body: String,
}

impl Plot {
    pub fn new(x: (f64, f64), y: (f64, f64)) -> Self {
        let (y, y_ticks) = ticks(y, 5.0);
        let x = if x.1 > x.0 { x } else { (x.0 - 0.5, x.0 + 0.5) };
        let mut plot = Self { x, y, y_ticks, body: String::new() };
        for &v in &plot.y_ticks {
            let class = if v == 0.0 { "zero" } else { "grid" };
            let _ = write!(plot.body, "<path class=\"{class}\" d=\"M0 {:.1}H1000\"/>", plot.py(v));
        }
        plot
    }

    fn px(&self, v: f64) -> f64 {
        at(v, self.x)
    }

    fn py(&self, v: f64) -> f64 {
        1000.0 - at(v, self.y)
    }

    /// 有限でない点で、線を切る
    pub fn line(&mut self, class: &str, points: impl IntoIterator<Item = (f64, f64)>) {
        let mut d = String::new();
        let mut pen = 'M';
        for (x, y) in points {
            if x.is_finite() && y.is_finite() {
                let _ = write!(d, "{pen}{:.1} {:.1}", self.px(x), self.py(y));
                // 1点だけでも見えるように
                if pen == 'M' {
                    d.push_str("h0.01");
                }
                pen = 'L';
            } else {
                pen = 'M';
            }
        }
        let _ = write!(self.body, "<path class=\"line {class}\" d=\"{d}\"/>");
    }

    /// `(x, 下, 上)` の帯
    pub fn band(&mut self, class: &str, points: &[(f64, f64, f64)]) {
        let runs = points.split(|p| !(p.0.is_finite() && p.1.is_finite() && p.2.is_finite()));
        for run in runs.filter(|r| r.len() > 1) {
            let mut d = String::new();
            for (i, p) in run.iter().enumerate() {
                let pen = if i == 0 { 'M' } else { 'L' };
                let _ = write!(d, "{pen}{:.1} {:.1}", self.px(p.0), self.py(p.2));
            }
            for p in run.iter().rev() {
                let _ = write!(d, "L{:.1} {:.1}", self.px(p.0), self.py(p.1));
            }
            let _ = write!(self.body, "<path class=\"band {class}\" d=\"{d}Z\"/>");
        }
    }

    /// `x` を中心にした、幅 `width` の積み上げの1区画
    pub fn block(&mut self, class: &str, x: f64, width: f64, from: f64, to: f64, title: &str) {
        if !(from.is_finite() && to.is_finite()) {
            return;
        }
        let (a, b) = (self.py(from), self.py(to));
        let _ = write!(
            self.body,
            "<rect class=\"fill stack {class}\" x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"><title>{}</title></rect>",
            self.px(x - width / 2.0),
            a.min(b),
            self.px(x + width / 2.0) - self.px(x - width / 2.0),
            (a - b).abs(),
            esc(title)
        );
    }

    pub fn marker(&mut self, class: &str, x: f64, y: f64, hollow: bool, title: &str) {
        if !(x.is_finite() && y.is_finite()) {
            return;
        }
        let (x, y) = (self.px(x), self.py(y));
        let _ = write!(
            self.body,
            "<g><title>{}</title><path class=\"dot big {class}\" d=\"M{x:.1} {y:.1}h0.01\"/>",
            esc(title)
        );
        if hollow {
            let _ = write!(self.body, "<path class=\"hole\" d=\"M{x:.1} {y:.1}h0.01\"/>");
        }
        self.body.push_str("</g>");
    }

    pub fn vertical(&mut self, x: f64) {
        if x.is_finite() {
            let _ = write!(self.body, "<path class=\"guide\" d=\"M{:.1} 0V1000\"/>", self.px(x));
        }
    }

    /// マウスを重ねると値が出る、透明な帯
    pub fn hover(&mut self, x: f64, width: f64, title: &str) {
        let _ = write!(
            self.body,
            "<rect class=\"hover\" x=\"{:.1}\" y=\"0\" width=\"{:.1}\" height=\"1000\"><title>{}</title></rect>",
            self.px(x - width / 2.0),
            self.px(x + width / 2.0) - self.px(x - width / 2.0),
            esc(title)
        );
    }

    /// `x_labels` は `(位置, 文字)`。`y_unit` は目盛りの前に付ける通貨の記号
    pub fn render(
        self,
        description: &str,
        y_unit: &str,
        x_labels: &[(f64, String)],
        tall: bool,
    ) -> String {
        let height = if tall { "tall" } else { "small" };
        let mut out =
            format!("<div class=\"plot {height}\"><div class=\"ylabels\" aria-hidden=\"true\">");
        let label = |v: f64| crate::fmt_value::with_unit(y_unit, short(v));
        // 幅を決めるための、見えない一番長い目盛り
        let longest = self.y_ticks.iter().map(|&v| label(v)).max_by_key(|s| s.chars().count());
        let _ = write!(out, "<span class=\"size\">{}</span>", esc(&longest.unwrap_or_default()));
        for &v in &self.y_ticks {
            let _ = write!(
                out,
                "<span style=\"top:{:.2}%\">{}</span>",
                self.py(v) / 10.0,
                esc(&label(v))
            );
        }
        let _ = write!(
            out,
            "</div><svg viewBox=\"0 0 1000 1000\" preserveAspectRatio=\"none\" role=\"img\" aria-label=\"{}\">{}</svg>\
             <div class=\"xlabels{}\" aria-hidden=\"true\">",
            esc(description),
            self.body,
            if x_labels.len() > 3 { " many" } else { "" }
        );
        for (x, text) in x_labels {
            let left = self.px(*x) / 10.0;
            // 端の文字は、枠の内側にそろえる
            let edge = if left < 8.0 {
                "first"
            } else if left > 92.0 {
                "last"
            } else {
                "mid"
            };
            let _ = write!(
                out,
                "<span class=\"{edge}\" style=\"left:{left:.2}%\">{}</span>",
                esc(text)
            );
        }
        out + "</div></div>"
    }
}

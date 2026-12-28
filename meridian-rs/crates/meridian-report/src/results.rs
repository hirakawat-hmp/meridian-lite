//! 推定の結果のレポート。

use std::fmt::Write;

use meridian_core::{Analysis, Selection, Stats, Summary, SummaryOptions};
use meridian_io::Dataset;

use crate::{
    Error, Settings,
    chart::{Mark, Plot, Row, Rows, extent, legend},
    check,
    fmt_value::{esc, num, pct, short},
    page::{self, CREDIBLE, Terms, figure, interval_cells, leader, range, section, table, values},
};

const LEVEL: f64 = 0.9;
/// 色を分けるチャネルの数。ほかは「その他」にまとめる
const COLORS: [&str; 8] = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"];

/// 値の表の1組。(見出し、チャネルごとの (代表の値, 区間)、費用の単位か)
type Column<'a> = (&'a str, Vec<(f64, Stats)>, bool);

struct Report<'a> {
    terms: Terms<'a>,
    analysis: &'a Analysis<'a>,
    selection: Selection<'a>,
    /// すべてのチャネルの名前
    names: Vec<&'a str>,
    n_paid: usize,
    /// フルファネルの指名検索。ほかのチャネルの値に一部が含まれるので、内訳には並べない
    mediator: Option<usize>,
}

/// 推定の結果の HTML を作る。
pub fn results_report(
    data: &Dataset,
    analysis: &Analysis,
    settings: &Settings,
) -> Result<String, Error> {
    check(data, analysis)?;
    let terms = Terms::new(data, *settings, false);
    let selection =
        Selection { times: settings.times, kpi: !terms.revenue, ..Selection::default() };
    let report = Report {
        terms,
        analysis,
        selection,
        names: data.channels(),
        n_paid: analysis.n_paid(),
        mediator: analysis.funnel_stage().map(|f| f.0),
    };
    let paid = analysis.summary(&selection, &SummaryOptions::default())?;
    let (warning, note) = page::convergence(analysis);
    let body = [
        warning,
        note,
        report.fit(data)?,
        report.contribution(data, &paid)?,
        report.roi(&paid),
        report.curves(&paid)?,
    ]
    .concat();
    let subtitle = format!(
        "期間: {} / 地域: {} / 有料の広告: {} チャネル / 値は推定で、幅は 90% 区間",
        page::period(data, settings.times),
        if data.geos.len() > 1 {
            format!("{} 地域の合計", data.geos.len())
        } else {
            "全国".into()
        },
        report.n_paid,
    );
    Ok(page::page(settings.title.unwrap_or("推定の結果"), &subtitle, &body))
}

/// 期間のまとまり。四半期が4つ以上なら四半期、ほかは期間ごと
struct Periods {
    labels: Vec<String>,
    /// それぞれに含まれる、選んだ期間の中の番号
    members: Vec<Vec<usize>>,
    quarterly: bool,
    /// 途中で始まる(終わる)四半期があるか
    partial: bool,
}

fn periods(dates: &[&String]) -> Periods {
    let quarter = |d: &str| {
        let month: usize = d.get(5..7).and_then(|m| m.parse().ok()).unwrap_or(1);
        format!("{} Q{}", d.get(..4).unwrap_or(d), (month.max(1) - 1) / 3 + 1)
    };
    let mut labels: Vec<String> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, d) in dates.iter().enumerate() {
        let q = quarter(d);
        match members.last_mut() {
            Some(last) if labels.last() == Some(&q) => last.push(i),
            _ => {
                labels.push(q);
                members.push(vec![i]);
            }
        }
    }
    if labels.len() < 4 {
        return Periods {
            labels: dates.iter().map(|d| d.to_string()).collect(),
            members: (0..dates.len()).map(|i| vec![i]).collect(),
            quarterly: false,
            partial: false,
        };
    }
    // 端の四半期の期間の数が、間の最少より少なければ、途中からのもの
    let full = members[1..members.len() - 1].iter().map(Vec::len).min().unwrap_or(0);
    let mut partial = false;
    for i in [0, members.len() - 1] {
        if members[i].len() < full {
            labels[i].push('*');
            partial = true;
        }
    }
    Periods { labels, members, quarterly: true, partial }
}

/// x 軸の文字を、多くても5つにする
fn thinned(labels: &[String]) -> Vec<(f64, String)> {
    let step = labels.len().div_ceil(5).max(1);
    (0..labels.len()).step_by(step).map(|i| (i as f64, labels[i].clone())).collect()
}

impl Report<'_> {
    fn fit(&self, data: &Dataset) -> Result<String, Error> {
        let t = &self.terms;
        let sel = Selection { by_time: true, ..self.selection };
        let series = self.analysis.expected_vs_actual(&sel, LEVEL)?;
        let accuracy = self.analysis.accuracy(&self.selection)?;
        let dates = self.dates(data);
        let n = dates.len();
        let all = (0..n).flat_map(|i| {
            let (e, b) = (series.expected[i], series.baseline[i]);
            [series.actual[i], e.low, e.high, b.low, b.high]
        });
        let chart = match extent(all) {
            None => "<p class=\"note\">値がないため、図を描けません。</p>".into(),
            Some(y) => {
                let mut plot = Plot::new((0.0, n.saturating_sub(1) as f64), y);
                let band = |s: &[Stats]| -> Vec<(f64, f64, f64)> {
                    s.iter().enumerate().map(|(i, s)| (i as f64, s.low, s.high)).collect()
                };
                let line = |v: Vec<f64>| v.into_iter().enumerate().map(|(i, v)| (i as f64, v));
                plot.band("c2", &band(&series.baseline));
                plot.band("c1", &band(&series.expected));
                plot.line("c2 dashed", line(series.baseline.iter().map(|s| s.mean).collect()));
                plot.line("c1", line(series.expected.iter().map(|s| s.mean).collect()));
                plot.line("cink thin", line(series.actual.clone()));
                for (i, date) in dates.iter().enumerate() {
                    let title = format!(
                        "{date}\n実績 {}\n予測 {}({})\nベースライン {}({})",
                        t.amount(series.actual[i]),
                        t.amount(series.expected[i].mean),
                        range(&series.expected[i], |v| t.amount(v)),
                        t.amount(series.baseline[i].mean),
                        range(&series.baseline[i], |v| t.amount(v)),
                    );
                    plot.hover(i as f64, 1.0, &title);
                }
                let labels: Vec<String> = dates.iter().map(|d| d.to_string()).collect();
                plot.render(
                    &format!(
                        "{}の実績、予測、ベースラインの推移。値は下の表にあります。",
                        t.outcome()
                    ),
                    t.unit(),
                    &thinned(&labels),
                    true,
                )
            }
        };
        let keys = legend(&[
            ("cink line-key", "実績"),
            ("c1 line-key", "予測(帯は 90% 区間)"),
            ("c2 line-key dashed", "ベースライン(帯は 90% 区間)"),
        ]);
        let head =
            ["日付", "実績", "予測", "予測の下限", "予測の上限", "ベースライン", "下限", "上限"];
        let rows: Vec<_> = (0..n)
            .map(|i| {
                let (e, b) = (series.expected[i], series.baseline[i]);
                let mut row = vec![dates[i].to_string(), t.exact(series.actual[i])];
                row.extend(interval_cells(e.mean, &e, |v| t.exact(v)));
                row.extend(interval_cells(b.mean, &b, |v| t.exact(v)));
                row
            })
            .collect();
        let r2 = |v: f64| if v.is_finite() { format!("{v:.3}") } else { "—".into() };
        let fit_row = |name: &str, f: meridian_core::Fit| {
            vec![name.to_string(), r2(f.r_squared), pct(f.mape * 100.0), pct(f.wmape * 100.0)]
        };
        let mut fits = vec![fit_row("全体(期間ごとの合計)", accuracy.national)];
        fits.extend(accuracy.geo.map(|f| fit_row("地域 × 期間", f)));
        let fit_head = ["単位", "R²", "MAPE", "wMAPE"].map(String::from);
        let f = accuracy.national;
        let lead = if f.r_squared.is_finite() && f.wmape.is_finite() {
            let judge = if f.r_squared >= 0.8 {
                "実績の上下をよく追えています"
            } else if f.r_squared >= 0.5 {
                "実績の上下をある程度追えています"
            } else {
                "実績の上下はあまり追えていません"
            };
            format!(
                "予測は{judge}(R² {}、ずれは平均して実績の約 {})。当てはまりがよくても、広告の効果の見積もりが正しいとは限りません。",
                r2(f.r_squared),
                pct(f.wmape * 100.0)
            )
        } else {
            "当てはまりの指標は計算できませんでした。".into()
        };
        let body = figure(
            &format!("予測と実績の推移({})", t.outcome()),
            "",
            &[keys, chart, values("推移", table("t-fit-series", &head.map(String::from), &rows))]
                .concat(),
        ) + &figure("当てはまりの指標", "", &table("t-fit", &fit_head, &fits));
        Ok(section(
            "モデルの当てはまり",
            &lead,
            &[
                ("ベースライン", "有料の広告などがなかった場合に見込まれる成果。"),
                ("R²", "実績の動きのうち、予測で説明できる割合。1 に近いほどよい。"),
                (
                    "MAPE / wMAPE",
                    "予測と実績のずれの割合の平均。wMAPE は大きい値の期間ほど重く数える。小さいほどよい。",
                ),
                CREDIBLE,
            ],
            &body,
        ))
    }

    fn dates<'d>(&self, data: &'d Dataset) -> Vec<&'d String> {
        let all = data.times();
        let mut times: Vec<usize> =
            self.selection.times.map_or_else(|| (0..all.len()).collect(), <[usize]>::to_vec);
        times.sort_unstable();
        times.dedup();
        times.into_iter().map(|i| &all[i]).collect()
    }

    /// 内訳に並べるチャネル
    fn listed(&self) -> Vec<usize> {
        (0..self.names.len()).filter(|&c| Some(c) != self.mediator).collect()
    }

    fn contribution(&self, data: &Dataset, paid: &Summary) -> Result<String, Error> {
        let t = &self.terms;
        let outcome = t.outcome();
        let options = SummaryOptions { non_paid: true, ..SummaryOptions::default() };
        let total = self.analysis.summary(&self.selection, &options)?;
        let base = self.analysis.baseline_summary(&self.selection, LEVEL)?;
        let (base_value, base_pct) = (base.outcome[0], base.pct_of_contribution[0]);
        let listed = self.listed();
        // ベースラインと、チャネルの内訳
        let share = |c: usize| total.pct_of_contribution.get(c).map_or(f64::NAN, |s| s.mean);
        let mut order = listed.clone();
        order.sort_by(|&a, &b| total.incremental[b].mean.total_cmp(&total.incremental[a].mean));
        let has_share = self.mediator.is_none();
        let text = |value: f64, share: f64| {
            if has_share { format!("{}({})", t.amount(value), pct(share)) } else { t.amount(value) }
        };
        let bar = |class, s: Stats| {
            vec![Mark::Bar { class, value: s.mean, interval: Some((s.low, s.high)) }]
        };
        let mut rows = vec![Row {
            label: "ベースライン".into(),
            text: text(base_value.mean, base_pct.mean),
            marks: bar("cbase", base_value),
        }];
        rows.extend(order.iter().map(|&c| Row {
            label: self.names[c].into(),
            text: text(total.incremental[c].mean, share(c)),
            marks: bar("c1", total.incremental[c]),
        }));
        let breakdown =
            Rows {
                rows, axis: short, unit: format!("{outcome}(棒は推定の平均、線は 90% 区間)")
            };
        let head = ["項目", "推定の平均", "下限", "上限", "全体に占める割合", "下限", "上限"];
        let cells = |name: &str, v: Stats, p: Option<&Stats>| {
            let mut row = vec![name.to_string()];
            row.extend(interval_cells(v.mean, &v, |v| t.exact(v)));
            let p = p.copied().unwrap_or(Stats {
                mean: f64::NAN,
                median: f64::NAN,
                low: f64::NAN,
                high: f64::NAN,
            });
            row.extend(interval_cells(p.mean, &p, pct));
            row
        };
        let mut breakdown_rows = vec![cells("ベースライン", base_value, Some(&base_pct))];
        breakdown_rows.extend(order.iter().map(|&c| {
            cells(self.names[c], total.incremental[c], total.pct_of_contribution.get(c))
        }));
        let mediator_note = match self.mediator {
            Some(m) => format!(
                "各広告の値は「{}」を経由した分を含みます。二重に数えないよう、「{}」の行は内訳に並べていません(そのため内訳の合計は全体に届きません)。",
                self.names[m], self.names[m]
            ),
            None => String::new(),
        };
        let breakdown = figure(
            "ベースラインとチャネル別の内訳",
            &mediator_note,
            &[
                breakdown.render("ベースラインとチャネル別の成果"),
                values("内訳", table("t-contribution", &head.map(String::from), &breakdown_rows)),
            ]
            .concat(),
        );

        // 全体に占める割合
        let rest = 100.0 - base_pct.mean;
        let mut whole = format!(
            "<div class=\"tiles\"><div class=\"tile\"><div class=\"label\">ベースライン</div><div class=\"value\">{}</div><div class=\"sub\">90% 区間 {}</div></div>\
             <div class=\"tile\"><div class=\"label\">広告などの分</div><div class=\"value\">{}</div><div class=\"sub\">90% 区間 {}</div></div></div>",
            esc(&pct(base_pct.mean)),
            esc(&range(&base_pct, pct)),
            esc(&pct(rest)),
            esc(&range(
                &Stats { low: 100.0 - base_pct.high, high: 100.0 - base_pct.low, ..base_pct },
                pct
            )),
        );
        if (0.0..=100.0).contains(&rest) {
            let _ = write!(
                whole,
                "<div class=\"share\" role=\"img\" aria-label=\"ベースライン {b}、広告などの分 {r}\"><span class=\"cbase\" style=\"flex:{:.3}\"></span><span class=\"c1\" style=\"flex:{:.3}\"></span></div>",
                base_pct.mean,
                rest,
                b = pct(base_pct.mean),
                r = pct(rest),
            );
            whole.push_str(&legend(&[("cbase", "ベースライン"), ("c1", "広告などの分")]));
        }
        let whole = figure("全体に占める割合", "", &whole);

        // 費用と成果の割合
        let n = self.n_paid;
        let outcome_share = |c: usize| paid.incremental[c].mean / paid.incremental[n].mean * 100.0;
        let mut by_spend: Vec<usize> = (0..n).collect();
        by_spend.sort_by(|&a, &b| paid.spend[b].total_cmp(&paid.spend[a]));
        let rows = by_spend
            .iter()
            .map(|&c| Row {
                label: self.names[c].into(),
                text: {
                    let tail = if t.revenue {
                        format!("ROI {}", num(paid.roi[c].mean))
                    } else {
                        format!("CPIK {}", t.money(paid.cpik[c].median))
                    };
                    format!(
                        "費用 {} / 成果 {}\n{tail}",
                        pct(paid.pct_of_spend[c]),
                        pct(outcome_share(c))
                    )
                },
                marks: vec![
                    Mark::Bar { class: "cother", value: paid.pct_of_spend[c], interval: None },
                    Mark::Bar { class: "c1", value: outcome_share(c), interval: None },
                ],
            })
            .collect();
        let compare = Rows { rows, axis: |v| format!("{}%", short(v)), unit: String::new() };
        let head = ["チャネル", "費用", "費用の割合", "広告の成果", "成果の割合"];
        let compare_rows: Vec<_> = by_spend
            .iter()
            .map(|&c| {
                vec![
                    self.names[c].to_string(),
                    t.cost(paid.spend[c]),
                    pct(paid.pct_of_spend[c]),
                    t.exact(paid.incremental[c].mean),
                    pct(outcome_share(c)),
                ]
            })
            .collect();
        let compare = figure(
            "費用と成果の割合の比較",
            "有料の広告の合計をそれぞれ 100% としたときの割合。成果の棒のほうが長ければ、費用のわりに成果が大きいという推定です(幅は下の節を参照)。",
            &[
                legend(&[("cother", "費用の割合"), ("c1", "成果の割合")]),
                compare.render("費用の割合と成果の割合"),
                values("費用と成果", table("t-share", &head.map(String::from), &compare_rows)),
            ]
            .concat(),
        );

        let (over_time, ranking) = self.over_time(data)?;

        let names: Vec<(&str, f64, Stats)> = listed
            .iter()
            .map(|&c| (self.names[c], total.incremental[c].mean, total.incremental[c]))
            .collect();
        let lead = format!(
            "{outcome}のうち約 {} はベースラインで、残りの約 {} が広告などによるものと推定されます。{}",
            pct(base_pct.mean),
            pct(rest),
            leader("チャネルの中で貢献", &names, false, |v| t.amount(v))
        );
        Ok(section(
            "チャネルの貢献",
            &lead,
            &[
                (
                    "貢献(増分)",
                    "そのチャネルがなかった場合と比べて、増えたと推定される成果。負の値は、減らしたという推定。",
                ),
                ("ベースライン", "広告などがなくても見込まれる成果。"),
            ],
            &[whole, breakdown, compare, over_time, ranking].concat(),
        ))
    }

    /// 時間ごとの貢献と、順位
    fn over_time(&self, data: &Dataset) -> Result<(String, String), Error> {
        let t = &self.terms;
        let sel = Selection { by_time: true, ..self.selection };
        let options = SummaryOptions { non_paid: true, ..SummaryOptions::default() };
        let series = self.analysis.summary(&sel, &options)?;
        let baseline = self.analysis.expected_vs_actual(&sel, LEVEL)?.baseline;
        let dates = self.dates(data);
        let periods = periods(&dates);
        let width = series.shape[2];
        let base: Vec<f64> =
            periods.members.iter().map(|m| m.iter().map(|&i| baseline[i].mean).sum()).collect();
        let value: Vec<Vec<f64>> = (0..self.names.len())
            .map(|c| {
                let at = |i: &usize| series.incremental[i * width + c].mean;
                periods.members.iter().map(|m| m.iter().map(at).sum()).collect()
            })
            .collect();
        let listed = self.listed();
        let size =
            |c: usize| value[c].iter().filter(|v| v.is_finite()).map(|v| v.abs()).sum::<f64>();
        let mut order = listed.clone();
        order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
        // 色はチャネルの並び順に割り当てる。多いときは、大きい7つ以外をまとめる
        let kept = if listed.len() > COLORS.len() { COLORS.len() - 1 } else { listed.len() };
        let mut shown: Vec<usize> = order[..kept].to_vec();
        shown.sort_unstable();
        let rest: Vec<usize> = listed.iter().copied().filter(|c| !shown.contains(c)).collect();
        let mut layers: Vec<(&str, String, Vec<f64>)> =
            vec![("cbase", "ベースライン".into(), base.clone())];
        layers.extend(
            shown
                .iter()
                .zip(COLORS)
                .map(|(&c, color)| (color, self.names[c].to_string(), value[c].clone())),
        );
        if !rest.is_empty() {
            let sum = (0..periods.labels.len()).map(|p| rest.iter().map(|&c| value[c][p]).sum());
            layers.push(("cother", format!("その他({} チャネル)", rest.len()), sum.collect()));
        }
        let n = periods.labels.len();
        let (mut up, mut down) = (vec![0.0; n], vec![0.0; n]);
        for (_, _, v) in &layers {
            for (i, v) in v.iter().enumerate().filter(|v| v.1.is_finite()) {
                if *v >= 0.0 { up[i] += v } else { down[i] += v }
            }
        }
        let y = extent(up.iter().chain(&down).copied().chain([0.0])).unwrap_or((0.0, 1.0));
        let mut plot = Plot::new((-0.5, n as f64 - 0.5), y);
        let (mut up, mut down) = (vec![0.0; n], vec![0.0; n]);
        for (class, name, v) in &layers {
            for (i, &v) in v.iter().enumerate().filter(|v| v.1.is_finite()) {
                let from = if v >= 0.0 { &mut up[i] } else { &mut down[i] };
                let title = format!("{} {name}: {}", periods.labels[i], t.amount(v));
                plot.block(class, i as f64, 0.72, *from, *from + v, &title);
                *from += v;
            }
        }
        let unit = if periods.quarterly { "四半期" } else { "期間" };
        let note = if periods.partial {
            "* の四半期は、期間の途中で始まる(終わる)ため、値が小さく出ます。値は推定の平均です。"
        } else {
            "値は推定の平均です。"
        };
        let keys: Vec<(&str, &str)> = layers.iter().map(|l| (l.0, l.1.as_str())).collect();
        let mut head = vec![unit.to_string(), "ベースライン".into()];
        head.extend(listed.iter().map(|&c| self.names[c].to_string()));
        let rows: Vec<_> = (0..n)
            .map(|i| {
                let mut row = vec![periods.labels[i].clone(), t.exact(base[i])];
                row.extend(listed.iter().map(|&c| t.exact(value[c][i])));
                row
            })
            .collect();
        let over_time = figure(
            &format!("{unit}ごとの貢献"),
            note,
            &[
                legend(&keys),
                plot.render(
                    &format!("{unit}ごとの、ベースラインとチャネル別の成果の積み上げ。値は下の表にあります。"),
                    t.unit(),
                    &thinned(&periods.labels),
                    true,
                ),
                values("時間ごとの貢献", table("t-time", &head, &rows)),
            ]
            .concat(),
        );

        // 順位の表
        let mut ranks = vec![vec![None; n]; self.names.len()];
        for p in 0..n {
            let mut at: Vec<usize> =
                listed.iter().copied().filter(|&c| value[c][p].is_finite()).collect();
            at.sort_by(|&a, &b| value[b][p].total_cmp(&value[a][p]));
            for (rank, c) in at.into_iter().enumerate() {
                ranks[c][p] = Some(rank + 1);
            }
        }
        let mut html = String::from(
            "<div class=\"scroll\"><table class=\"ranks\" id=\"t-rank\"><thead><tr><th scope=\"col\">チャネル</th>",
        );
        for label in &periods.labels {
            let _ = write!(html, "<th scope=\"col\">{}</th>", esc(&label.replace(' ', "\n")));
        }
        html.push_str("</tr></thead><tbody>");
        // 行は、期間全体の貢献が大きい順
        let sum = |c: usize| value[c].iter().filter(|v| v.is_finite()).sum::<f64>();
        order.sort_by(|&a, &b| sum(b).total_cmp(&sum(a)));
        for &c in &order {
            let _ = write!(html, "<tr><th scope=\"row\">{}</th>", esc(self.names[c]));
            for (p, rank) in ranks[c].iter().enumerate() {
                match rank {
                    Some(r) => {
                        let strength = 1.0 - (*r - 1) as f64 / listed.len().max(2) as f64;
                        let _ = write!(
                            html,
                            "<td style=\"--a:{:.2}\" title=\"{}\">{r}</td>",
                            0.5 * strength * strength,
                            esc(&t.amount(value[c][p]))
                        );
                    }
                    None => html.push_str("<td>—</td>"),
                }
            }
            html.push_str("</tr>");
        }
        html.push_str("</tbody></table></div>");
        let ranking = figure(
            &format!("{unit}ごとの貢献の順位"),
            "数字は順位(1 がいちばん大きい)。色が濃いほど上位。推定の平均で並べているため、僅差の順位は入れ替わりえます。",
            &html,
        );
        Ok((over_time, ranking))
    }

    fn roi(&self, paid: &Summary) -> String {
        let t = &self.terms;
        let names = &self.names[..self.n_paid];
        let n = names.len();
        // 図の行。`(代表の値, 区間)` をチャネルごとに1つか2つ
        let chart = |series: &[(&'static str, Vec<(f64, Stats)>)],
                     lowest_first: bool,
                     f: &dyn Fn(f64) -> String,
                     axis: fn(f64) -> String,
                     unit: String,
                     description: &str| {
            let mut order: Vec<usize> = (0..n).collect();
            let key = |c: usize| {
                let v = series[0].1[c].0;
                if v.is_finite() { if lowest_first { v } else { -v } } else { f64::INFINITY }
            };
            order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
            let rows = order
                .iter()
                .map(|&c| Row {
                    label: names[c].into(),
                    text: series
                        .iter()
                        .map(|(_, v)| format!("{}({})", f(v[c].0), range(&v[c].1, f)))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    marks: series
                        .iter()
                        .enumerate()
                        .map(|(i, (class, v))| Mark::Dot {
                            class,
                            value: v[c].0,
                            low: v[c].1.low,
                            high: v[c].1.high,
                            hollow: i == 1,
                        })
                        .collect(),
                })
                .collect();
            Rows { rows, axis, unit }.render(description)
        };
        let means =
            |s: &[Stats]| -> Vec<(f64, Stats)> { s[..n].iter().map(|s| (s.mean, *s)).collect() };
        let medians =
            |s: &[Stats]| -> Vec<(f64, Stats)> { s[..n].iter().map(|s| (s.median, *s)).collect() };
        let kpi = self.terms.settings.kpi_name;
        let money = |v: f64| t.money(v);
        let ratio = |v: f64| num(v);
        // 広告量 1000 あたり
        let thousand: Vec<(f64, Stats)> = paid.effectiveness[..n]
            .iter()
            .map(|s| {
                let s = Stats {
                    mean: s.mean * 1000.0,
                    median: s.median * 1000.0,
                    low: s.low * 1000.0,
                    high: s.high * 1000.0,
                };
                (s.mean, s)
            })
            .collect();
        let cpik = medians(&paid.cpik);
        let mut body = String::new();
        let lead;
        if t.revenue {
            let roi = means(&paid.roi);
            let mroi = means(&paid.mroi);
            let named: Vec<_> = (0..n).map(|c| (names[c], roi[c].0, roi[c].1)).collect();
            let low: Vec<&str> = (0..n).filter(|&c| roi[c].1.low < 1.0).map(|c| names[c]).collect();
            let caution = match low.len() {
                0 => String::new(),
                1 => format!(
                    "「{}」は区間の下限が 1 未満で、費用を回収できていない可能性があります。",
                    low[0]
                ),
                k => format!(
                    "{k} チャネルは区間の下限が 1 未満で、費用を回収できていない可能性があります。"
                ),
            };
            lead = leader("ROI ", &named, false, ratio) + &caution;
            body += &figure(
                "チャネル別の ROI",
                "点は推定の平均、線は 90% 区間。",
                &chart(
                    &[("c1", roi.clone())],
                    false,
                    &ratio,
                    short,
                    "ROI(増分の売上 ÷ 費用)".into(),
                    "チャネル別の ROI",
                ),
            );
            body += &figure(
                "ROI と限界 ROI",
                "限界 ROI が低いチャネルは、いまより費用を増やしても伸びにくいという推定です。",
                &[
                    legend(&[("c1 round", "ROI"), ("c2 ring", "限界 ROI")]),
                    chart(
                        &[("c1", roi), ("c2", mroi)],
                        false,
                        &ratio,
                        short,
                        String::new(),
                        "ROI と限界 ROI",
                    ),
                ]
                .concat(),
            );
        } else {
            let named: Vec<_> = (0..n).map(|c| (names[c], cpik[c].0, cpik[c].1)).collect();
            lead = leader("CPIK ", &named, true, money)
                + &format!(
                    "売上がわからないため、費用の効率は「{kpi}」1 あたりの費用(CPIK)で比べます。"
                );
        }
        body += &figure(
            &format!("チャネル別の {}", t.cpik_name()),
            "点は推定の中央値、線は 90% 区間。低いほど効率がよい。成果がほぼ 0 のチャネルは、区間がとても広くなります。",
            &chart(
                &[("c1", cpik.clone())],
                true,
                &money,
                short,
                "費用".into(),
                "チャネル別の CPIK",
            ),
        );
        if !t.revenue {
            body += &figure(
                "CPIK と限界 CPIK",
                "限界 CPIK は、追加の費用で成果を 1 増やすのにかかる費用(中央値)。",
                &[
                    legend(&[("c1 round", "CPIK"), ("c2 ring", "限界 CPIK")]),
                    chart(
                        &[("c1", cpik.clone()), ("c2", medians(&paid.mcpik))],
                        true,
                        &money,
                        short,
                        String::new(),
                        "CPIK と限界 CPIK",
                    ),
                ]
                .concat(),
            );
        }
        let ratio_name = if t.revenue { "ROI" } else { "CPIK(中央値)" };
        let with_ratio = |c: usize| {
            if t.revenue {
                format!("ROI {}", num(paid.roi[c].mean))
            } else {
                format!("CPIK {}", t.money(cpik[c].0))
            }
        };
        // effectiveness の図。右の文字に、ROI(CPIK)も並べる
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| thousand[b].0.total_cmp(&thousand[a].0));
        let rows = order
            .iter()
            .map(|&c| Row {
                label: names[c].into(),
                text: format!("{} / {}", t.amount(thousand[c].0), with_ratio(c)),
                marks: vec![Mark::Dot {
                    class: "c1",
                    value: thousand[c].0,
                    low: thousand[c].1.low,
                    high: thousand[c].1.high,
                    hollow: false,
                }],
            })
            .collect();
        let effect =
            Rows {
                rows, axis: short, unit: format!("広告量 1,000 あたりの{}の増分", t.outcome())
            };
        body += &figure(
            &format!("effectiveness と {ratio_name}"),
            "effectiveness が高くても、広告の単価が高ければ効率は下がります。右の数字を見比べてください。",
            &effect.render("チャネル別の effectiveness"),
        );

        // 値の表
        let mut head = vec!["チャネル".to_string(), "費用".into()];
        let mut columns: Vec<Column> = Vec::new();
        if t.revenue {
            columns.push(("ROI", means(&paid.roi), false));
            columns.push(("限界 ROI", means(&paid.mroi), false));
        }
        columns.push(("CPIK(中央値)", cpik, true));
        if !t.revenue {
            columns.push(("限界 CPIK(中央値)", medians(&paid.mcpik), true));
        }
        columns.push(("effectiveness(広告量 1,000 あたり)", thousand, false));
        for c in &columns {
            head.extend([c.0.to_string(), "下限".into(), "上限".into()]);
        }
        let last = columns.len() - 1;
        let rows: Vec<_> = (0..n)
            .map(|c| {
                let mut row = vec![names[c].to_string(), t.cost(paid.spend[c])];
                for (i, (_, v, is_money)) in columns.iter().enumerate() {
                    let f = |x: f64| {
                        if *is_money {
                            t.cost(x)
                        } else if i == last {
                            t.exact(x)
                        } else {
                            num(x)
                        }
                    };
                    row.extend(interval_cells(v[c].0, &v[c].1, f));
                }
                row
            })
            .collect();
        let title = if t.revenue { "ROI と費用の指標" } else { "費用の指標" };
        body += &values(title, table("t-roi", &head, &rows));

        let cpik_term = format!("「{kpi}」を 1 増やすのにかかった費用。低いほどよい。");
        let mut terms = vec![("CPIK", cpik_term.as_str())];
        if t.revenue {
            terms.insert(0, ("ROI", "費用 1 あたりの増分の売上。1 を超えれば、費用より多くの売上が増えたという推定。"));
            terms.insert(
                1,
                ("限界 ROI", "いまの費用にさらに少し足したとき、足した費用 1 あたりに増える売上。"),
            );
        }
        terms.push(("effectiveness", "広告量(表示回数など)1,000 あたりの増分。"));
        terms.push(CREDIBLE);
        section(if t.revenue { "ROI" } else { "費用の効率" }, &lead, &terms, &body)
    }

    fn curves(&self, paid: &Summary) -> Result<String, Error> {
        let t = &self.terms;
        let n = self.n_paid;
        let multipliers: Vec<f64> = (0..=20).map(|i| i as f64 * 0.1).collect();
        let curves = self.analysis.response_curves(&self.selection, &multipliers, true, LEVEL)?;
        let at = |i: usize, c: usize| (curves.spend[i * n + c], curves.incremental[i * n + c]);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| paid.spend[b].total_cmp(&paid.spend[a]));
        let mut panels = String::from("<div class=\"panels\">");
        for &c in &order {
            let name = self.names[c];
            let points: Vec<_> = (0..multipliers.len()).map(|i| at(i, c)).collect();
            let x_max = points.last().map_or(0.0, |p| p.0);
            let y = extent(points.iter().flat_map(|p| [p.1.low, p.1.high, p.1.mean, 0.0]));
            let _ = write!(panels, "<div class=\"panel\"><h3>{}</h3>", esc(name));
            match y {
                Some(y) if x_max > 0.0 && x_max.is_finite() => {
                    let mut plot = Plot::new((0.0, x_max), y);
                    let band: Vec<_> = points.iter().map(|p| (p.0, p.1.low, p.1.high)).collect();
                    plot.band("c1", &band);
                    plot.line("c1", points.iter().map(|p| (p.0, p.1.mean)));
                    let now = at(10, c);
                    plot.vertical(now.0);
                    plot.marker(
                        "cink",
                        now.0,
                        now.1.mean,
                        false,
                        &format!("いまの費用 {}: {}", t.money(now.0), t.amount(now.1.mean)),
                    );
                    let labels = [
                        (0.0, t.money(0.0)),
                        (now.0, format!("いま {}", t.money(now.0))),
                        (x_max, t.money(x_max)),
                    ];
                    panels.push_str(&plot.render(
                        &format!("{name} の反応曲線。横軸は費用、縦軸は増分の{}。", t.outcome()),
                        t.unit(),
                        &labels,
                        false,
                    ));
                }
                _ => {
                    panels.push_str("<p class=\"note\">この期間の費用がないため、描けません。</p>")
                }
            }
            panels.push_str("</div>");
        }
        panels.push_str("</div>");
        let head = ["チャネル", "費用の倍率", "費用", "増分の平均", "下限", "上限"];
        let rows: Vec<_> = order
            .iter()
            .flat_map(|&c| [0, 5, 10, 15, 20].map(|i| (c, i)))
            .map(|(c, i)| {
                let (spend, s) = at(i, c);
                let mut row = vec![
                    self.names[c].to_string(),
                    format!("{:.1} 倍", multipliers[i]),
                    t.cost(spend),
                ];
                row.extend(interval_cells(s.mean, &s, |v| t.exact(v)));
                row
            })
            .collect();
        let mut body = figure(
            &format!("反応曲線(費用と増分の{})", t.outcome()),
            "線は推定の平均、帯は 90% 区間、点はいまの費用。曲線が寝ている所では、費用を足しても伸びにくい。軸の大きさはチャネルごとに違います。実績から離れた金額ほど不確かです。",
            &[panels, values("反応曲線", table("t-curves", &head.map(String::from), &rows))]
                .concat(),
        );
        // 「いまから増やすなら」は、限界の指標で言う
        let named: Vec<_> = (0..n)
            .map(|c| {
                let s = if t.revenue { paid.mroi[c] } else { paid.mcpik[c] };
                (self.names[c], if t.revenue { s.mean } else { s.median }, s)
            })
            .collect();
        let mut lead = if t.revenue {
            leader("いまの費用に少し足したときの効き目(限界 ROI)", &named, false, num)
        } else {
            leader("いまの費用に少し足すときの費用の効率(限界 CPIK)", &named, true, |v| t.money(v))
        };

        // RF がないか、調べられる回数の幅がないときは、節に載せない
        if let Ok(found) = self.analysis.optimal_frequency(&self.selection, LEVEL) {
            let first = self.n_paid - found.optimal.len();
            let n_rf = found.optimal.len();
            let mut panels = String::from("<div class=\"panels\">");
            let label = if t.revenue {
                "ROI".to_string()
            } else {
                format!("費用 1,000 あたりの{}", t.settings.kpi_name)
            };
            let scale = if t.revenue { 1.0 } else { 1000.0 };
            let mut rows = Vec::new();
            for m in 0..n_rf {
                let name = self.names[first + m];
                let points: Vec<(f64, Stats)> = found
                    .grid
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| (f, found.roi[i * n_rf + m]))
                    .collect();
                let best = found.grid.iter().position(|&f| f == found.optimal[m]).unwrap_or(0);
                let at_best = points[best].1;
                let y =
                    extent(points.iter().flat_map(|p| [p.1.low, p.1.high, p.1.mean]).chain([0.0]));
                let _ = write!(panels, "<div class=\"panel\"><h3>{}</h3>", esc(name));
                let summary = if at_best.mean.is_finite() {
                    format!("平均が最大: {:.1} 回", found.optimal[m])
                } else {
                    "値がないため、最適な回数は出せません".into()
                };
                let _ = write!(panels, "<p class=\"note\">{}</p>", esc(&summary));
                if let (Some(y), true) = (y, at_best.mean.is_finite()) {
                    let (lo, hi) = (found.grid[0], found.grid[found.grid.len() - 1]);
                    let mut plot = Plot::new((lo, hi), (y.0 * scale, y.1 * scale));
                    let band: Vec<_> =
                        points.iter().map(|p| (p.0, p.1.low * scale, p.1.high * scale)).collect();
                    plot.band("c1", &band);
                    plot.line("c1", points.iter().map(|p| (p.0, p.1.mean * scale)));
                    plot.vertical(found.optimal[m]);
                    plot.marker("cink", found.optimal[m], at_best.mean * scale, false, &summary);
                    let labels = [(lo, format!("{lo:.1} 回")), (hi, format!("{hi:.1} 回"))];
                    panels.push_str(&plot.render(
                        &format!("{name} のフリークエンシーと{label}の関係。{summary}"),
                        "",
                        &labels,
                        false,
                    ));
                }
                panels.push_str("</div>");
                let mut row = vec![name.to_string(), format!("{:.1} 回", found.optimal[m])];
                row.extend(interval_cells(
                    at_best.mean * scale,
                    &Stats { low: at_best.low * scale, high: at_best.high * scale, ..at_best },
                    num,
                ));
                rows.push(row);
            }
            panels.push_str("</div>");
            let head = [
                "チャネル".to_string(),
                "最適なフリークエンシー".into(),
                format!("そのときの{label}"),
                "下限".into(),
                "上限".into(),
            ];
            body += &figure(
                &format!("リーチとフリークエンシー: 回数と{label}"),
                "同じ広告量で、1人に見せる回数(フリークエンシー)を変えた場合の推定。区間が広いため、最適な回数は目安です。",
                &[panels, table("t-frequency", &head, &rows)].concat(),
            );
            lead += &format!(
                "「{}」を1人に見せる回数は、{:.1} 回前後が目安です。",
                self.names[first], found.optimal[0]
            );
        }
        Ok(section(
            "反応曲線",
            &lead,
            &[("反応曲線", "費用を変えたとき、そのチャネルの増分がどう変わるかの推定。")],
            &body,
        ))
    }
}

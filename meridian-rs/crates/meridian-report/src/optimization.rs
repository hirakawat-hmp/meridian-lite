//! 予算最適化のレポート。期間、地域、条件は、[`Optimization`] に記録されたものを使う。

use std::fmt::Write;

use meridian_core::{Analysis, Optimization, Scenario, Selection};
use meridian_io::Dataset;

use crate::{
    Error, Settings,
    chart::{Mark, Plot, Row, Rows, extent, legend},
    check,
    fmt_value::{esc, num, pct, short, signed},
    page::{self, CREDIBLE, Terms, figure, range, section, table, values},
};

/// 反応曲線の点の数
const POINTS: usize = 40;

/// 予算最適化の HTML を作る。`analysis` は、`result` を求めたもの。
pub fn optimization_report(
    data: &Dataset,
    analysis: &Analysis,
    result: &Optimization,
    settings: &Settings,
) -> Result<String, Error> {
    check(data, analysis)?;
    let names = data.paid_channels();
    let n = names.len();
    let in_range = result.times.iter().all(|&t| t < data.n_times);
    if result.optimized.spend.len() != n || !in_range {
        return Err(Error("最適化の結果が、データと合いません".into()));
    }
    let t = Terms::new(data, *settings, result.kpi);
    let (before, after) = (&result.nonoptimized, &result.optimized);
    // RF は、最適なフリークエンシーにした場合を、曲線の上の「前」の点にする
    let base = result.nonoptimized_at_optimal_frequency.as_ref().unwrap_or(before);

    // 条件と結果
    let (kind, condition) = match result.scenario {
        Scenario::FixedBudget(_) => ("予算を固定して、配分を変える", String::new()),
        Scenario::TargetRoi(v) if t.revenue => {
            ("目標の ROI を保てる範囲で、予算を決める", format!("目標: 全体の ROI {} 以上", num(v)))
        }
        Scenario::TargetRoi(v) => (
            "目標の CPIK を保てる範囲で、予算を決める",
            format!("目標: 全体の CPIK {} 以下", t.cost(1.0 / v)),
        ),
        Scenario::TargetMroi(v) if t.revenue => {
            ("目標の限界 ROI まで、費用を増やす", format!("目標: 限界 ROI {} 以上", num(v)))
        }
        Scenario::TargetMroi(v) => (
            "目標の限界 CPIK まで、費用を増やす",
            format!("目標: 限界 CPIK {} 以下", t.cost(1.0 / v)),
        ),
    };
    let gain = after.total_incremental - before.total_incremental;
    let budget_change = after.budget - before.budget;
    let ratio_of = |part: f64, whole: f64| part / whole.abs() * 100.0;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| after.spend[b].total_cmp(&after.spend[a]));
    let change = |c: usize| after.spend[c] - before.spend[c];
    let grown =
        (0..n).max_by(|&a, &b| change(a).total_cmp(&change(b))).filter(|&c| change(c) > 0.0);
    let shrunk =
        (0..n).min_by(|&a, &b| change(a).total_cmp(&change(b))).filter(|&c| change(c) < 0.0);
    let moves = match (grown, shrunk) {
        (Some(g), Some(s)) => {
            format!("主に「{}」を増やし、「{}」を減らす案です。", names[g], names[s])
        }
        (Some(g), None) => format!("主に「{}」を増やす案です。", names[g]),
        (None, Some(s)) => format!("主に「{}」を減らす案です。", names[s]),
        (None, None) => "配分は変わりません。".into(),
    };
    let headline = if !gain.is_finite() {
        "増分は計算できませんでした。".to_string()
    } else {
        let budget = if matches!(result.scenario, Scenario::FixedBudget(_)) {
            "同じ予算のまま配分を変えると".to_string()
        } else {
            format!("予算を {} にすると", signed(budget_change, t.money(budget_change)))
        };
        let direction = if gain >= 0.0 { "増える" } else { "減る" };
        format!(
            "{budget}、広告による{}は約 {}({})から約 {}へと、{} {direction}見込みです。",
            t.outcome(),
            t.amount(before.total_incremental),
            "推定の平均",
            t.amount(after.total_incremental),
            t.amount(gain.abs()),
        )
    };
    let tile = |label: &str, value: String, sub: String| {
        format!(
            "<div class=\"tile\"><div class=\"label\">{}</div><div class=\"value\">{}</div><div class=\"sub\">{}</div></div>",
            esc(label),
            esc(&value),
            esc(&sub)
        )
    };
    let mut tiles = String::from("<div class=\"tiles\">");
    tiles += &tile(
        "予算(最適化後)",
        t.money(after.budget),
        format!(
            "前 {} / 差 {}",
            t.money(before.budget),
            signed(budget_change, t.money(budget_change))
        ),
    );
    if t.revenue {
        let d = after.total_roi - before.total_roi;
        tiles += &tile(
            "全体の ROI(最適化後)",
            num(after.total_roi),
            format!("前 {} / 差 {}", num(before.total_roi), signed(d, num(d))),
        );
    } else {
        let d = after.total_cpik - before.total_cpik;
        tiles += &tile(
            &format!("全体の {}(最適化後)", t.cpik_name()),
            t.money(after.total_cpik),
            format!("前 {} / 差 {}", t.money(before.total_cpik), signed(d, t.money(d))),
        );
    }
    tiles += &tile(
        &format!("増分の{}(最適化後)", t.outcome()),
        t.amount(after.total_incremental),
        format!(
            "前 {} / 差 {}({})",
            t.amount(before.total_incremental),
            signed(gain, t.amount(gain)),
            signed(gain, pct(ratio_of(gain, before.total_incremental)))
        ),
    );
    tiles.push_str("</div>");
    let efficiency = if t.revenue { "全体の ROI" } else { "全体の CPIK" };
    let total_efficiency = |a: &meridian_core::Allocation| {
        if t.revenue { num(a.total_roi) } else { t.cost(a.total_cpik) }
    };
    let summary_rows: Vec<Vec<String>> = vec![
        vec!["予算".into(), t.cost(before.budget), t.cost(after.budget)],
        vec![efficiency.into(), total_efficiency(before), total_efficiency(after)],
        vec![
            format!("増分の{}", t.outcome()),
            t.exact(before.total_incremental),
            t.exact(after.total_incremental),
        ],
    ];
    let mut conditions = format!(
        "期間: {} / 地域: {} / 方法: {kind}",
        page::period(data, Some(&result.times)),
        match result.geos.len() {
            k if k == data.geos.len() && k == 1 => "全国".into(),
            k if k == data.geos.len() => format!("{k} 地域の合計"),
            k => format!("{k} 地域を選択"),
        }
    );
    if !condition.is_empty() {
        let _ = write!(conditions, " / {condition}");
    }
    let mut body = format!("<p>{}</p>", esc(&conditions));
    body += &tiles;
    body += &values(
        "最適化の前後",
        table("t-summary", &["項目".into(), "最適化前".into(), "最適化後".into()], &summary_rows),
    );
    if let (Some(at), Some(frequency)) =
        (&result.nonoptimized_at_optimal_frequency, &result.optimal_frequency)
    {
        let part = at.total_incremental - before.total_incremental;
        let first = n - frequency.len();
        let list: Vec<String> = frequency
            .iter()
            .enumerate()
            .map(|(m, f)| format!("「{}」{f:.1} 回", names[first + m]))
            .collect();
        let _ = write!(
            body,
            "<p class=\"note\">{}</p>",
            esc(&format!(
                "この案は、リーチとフリークエンシーの広告の回数を {} にする前提です。増分の差のうち {} は、回数を変えることによる分です(費用の配分を変えなくても見込まれる分)。",
                list.join("、"),
                signed(part, t.amount(part))
            ))
        );
    }
    body += "<p class=\"note\">合計の値は推定の平均どうしの比較で、幅は出していません。過去のデータにもとづく見込みなので、実際の増え方は違うことがあります。小さな差は、差がないのと同じと考えてください。</p>";
    let ratio_term: (&str, &str) = if t.revenue {
        ("ROI", "費用 1 あたりの増分の売上。")
    } else {
        ("CPIK", "KPI を 1 増やすのにかかる費用。低いほどよい。")
    };
    let mut html = section(
        "条件と結果",
        &headline,
        &[("増分", "広告がなかった場合と比べて増える成果。"), ratio_term],
        &body,
    );

    // 予算の配分案
    let delta = |values: &dyn Fn(usize) -> f64, text: &dyn Fn(usize) -> String| {
        let rows = order
            .iter()
            .map(|&c| Row {
                label: names[c].into(),
                text: text(c),
                marks: vec![Mark::Bar {
                    class: if values(c) < 0.0 { "cdown" } else { "cup" },
                    value: values(c),
                    interval: None,
                }],
            })
            .collect();
        Rows { rows, axis: short, unit: String::new() }
    };
    let updown = legend(&[("cup", "増える(右向き、+)"), ("cdown", "減る(左向き、-)")]);
    let spend_delta = delta(&change, &|c| {
        format!(
            "{}({})",
            signed(change(c), t.money(change(c))),
            signed(change(c), pct(ratio_of(change(c), before.spend[c])))
        )
    });
    let mut body = figure(
        "チャネルごとの費用の増減",
        "括弧は、最適化前の費用に対する割合。",
        &[updown.clone(), spend_delta.render("チャネルごとの費用の増減")].concat(),
    );
    let share_rows = order
        .iter()
        .map(|&c| Row {
            label: names[c].into(),
            text: format!(
                "{} → {}",
                pct(before.pct_of_spend[c] * 100.0),
                pct(after.pct_of_spend[c] * 100.0)
            ),
            marks: vec![
                Mark::Bar {
                    class: "cother",
                    value: before.pct_of_spend[c] * 100.0,
                    interval: None,
                },
                Mark::Bar { class: "c1", value: after.pct_of_spend[c] * 100.0, interval: None },
            ],
        })
        .collect();
    let shares = Rows { rows: share_rows, axis: |v| format!("{}%", short(v)), unit: String::new() };
    body += &figure(
        "配分の割合",
        "",
        &[legend(&[("cother", "最適化前"), ("c1", "最適化後")]), shares.render("費用の配分の割合")]
            .concat(),
    );
    let increment = |c: usize| after.incremental[c].mean - before.incremental[c].mean;
    let outcome_delta = delta(&increment, &|c| signed(increment(c), t.amount(increment(c))));
    body += &figure(
        &format!("増分の{}の変化", t.outcome()),
        &format!(
            "全体では {} → {}(差 {})。チャネルごとの値は推定の平均です。",
            t.amount(before.total_incremental),
            t.amount(after.total_incremental),
            signed(gain, t.amount(gain))
        ),
        &[updown, outcome_delta.render("チャネルごとの増分の変化")].concat(),
    );
    let ratio_name = if t.revenue { "ROI" } else { "CPIK(中央値)" };
    let head: Vec<String> = [
        "チャネル",
        "費用(前)",
        "割合(前)",
        "費用(後)",
        "割合(後)",
        "費用の増減",
        "増分(前)",
        "増分(後)",
    ]
    .into_iter()
    .map(String::from)
    .chain([format!("{ratio_name}(後)"), "下限".into(), "上限".into()])
    .collect();
    let rows: Vec<Vec<String>> = order
        .iter()
        .map(|&c| {
            let (s, value) = if t.revenue {
                (after.roi[c], after.roi[c].mean)
            } else {
                (after.cpik[c], after.cpik[c].median)
            };
            let f = |v: f64| if t.revenue { num(v) } else { t.cost(v) };
            vec![
                names[c].to_string(),
                t.cost(before.spend[c]),
                pct(before.pct_of_spend[c] * 100.0),
                t.cost(after.spend[c]),
                pct(after.pct_of_spend[c] * 100.0),
                signed(change(c), t.cost(change(c))),
                t.exact(before.incremental[c].mean),
                t.exact(after.incremental[c].mean),
                f(value),
                f(s.low),
                f(s.high),
            ]
        })
        .collect();
    body += &figure("配分の表", "下限と上限は 90% 区間。", &table("t-allocation", &head, &rows));
    html += &section("予算の配分案", &moves, &[CREDIBLE], &body);

    // 反応曲線
    let sel = Selection {
        geos: Some(&result.geos),
        times: Some(&result.times),
        kpi: result.kpi,
        frequency: result.curve_frequency.as_deref(),
        ..Selection::default()
    };
    let top = result.curve_multipliers.iter().copied().fold(0.0, f64::max);
    let multipliers: Vec<f64> = (0..=POINTS).map(|i| top * i as f64 / POINTS as f64).collect();
    let curves = analysis.response_curves(&sel, &multipliers, true, 0.9)?;
    let history = analysis.spend(&sel)?;
    let mut panels = String::from("<div class=\"panels\">");
    for &c in &order {
        let name = names[c];
        let points: Vec<_> = (0..=POINTS)
            .map(|i| (curves.spend[i * n + c], curves.incremental[i * n + c]))
            .collect();
        // 上限と配分案が入るところまで描く
        let reach = [result.spend_upper[c], after.spend[c], base.spend[c], history[c]]
            .into_iter()
            .fold(0.0, f64::max)
            * 1.3;
        // 描く最後の点を、横軸の端にする
        let x_max = points.iter().map(|p| p.0).find(|&x| x >= reach).unwrap_or(points[POINTS].0);
        let shown = || points.iter().filter(|p| p.0 <= x_max);
        let y = extent(
            shown()
                .flat_map(|p| [p.1.low, p.1.high, p.1.mean, 0.0])
                .chain([base.incremental[c].mean, after.incremental[c].mean]),
        );
        let _ = write!(panels, "<div class=\"panel\"><h3>{}</h3>", esc(name));
        match y {
            Some(y) if x_max > 0.0 && x_max.is_finite() && history[c] > 0.0 => {
                let note =
                    format!("費用 {} → {}", t.money(before.spend[c]), t.money(after.spend[c]));
                let _ = write!(panels, "<p class=\"note\">{}</p>", esc(&note));
                let mut plot = Plot::new((0.0, x_max), y);
                let band: Vec<_> = shown().map(|p| (p.0, p.1.low, p.1.high)).collect();
                plot.band("c1", &band);
                // 動かせる範囲は実線、その外は点線
                let (lower, upper) = (result.spend_lower[c], result.spend_upper[c]);
                plot.line("c1 dashed thin", shown().map(|p| (p.0, p.1.mean)));
                plot.line(
                    "c1",
                    shown().filter(|p| p.0 >= lower && p.0 <= upper).map(|p| (p.0, p.1.mean)),
                );
                let title = |label: &str, a: &meridian_core::Allocation| {
                    format!(
                        "{label}: 費用 {}、増分 {}({})",
                        t.money(a.spend[c]),
                        t.amount(a.incremental[c].mean),
                        range(&a.incremental[c], |v| t.amount(v))
                    )
                };
                plot.marker(
                    "cink",
                    base.spend[c],
                    base.incremental[c].mean,
                    true,
                    &title("最適化前", base),
                );
                plot.marker(
                    "c2",
                    after.spend[c],
                    after.incremental[c].mean,
                    false,
                    &title("最適化後", after),
                );
                let labels = [(0.0, t.money(0.0)), (x_max, t.money(x_max))];
                panels.push_str(&plot.render(
                    &format!("{name} の反応曲線。{}。", title("最適化後", after)),
                    t.unit(),
                    &labels,
                    false,
                ));
            }
            _ => panels.push_str("<p class=\"note\">この期間の費用がないため、描けません。</p>"),
        }
        panels.push_str("</div>");
    }
    panels.push_str("</div>");
    let head = ["チャネル", "点", "費用", "増分の平均", "下限", "上限"].map(String::from);
    let rows: Vec<Vec<String>> = order
        .iter()
        .flat_map(|&c| [("最適化前", base), ("最適化後", after)].map(|a| (c, a)))
        .map(|(c, (label, a))| {
            let s = a.incremental[c];
            vec![
                names[c].to_string(),
                label.into(),
                t.cost(a.spend[c]),
                t.exact(s.mean),
                t.exact(s.low),
                t.exact(s.high),
            ]
        })
        .collect();
    let mut note = String::from(
        "帯は 90% 区間。実線は今回の条件で動かせる費用の範囲、点線はその外。軸の大きさはチャネルごとに違います。",
    );
    if result.optimal_frequency.is_some() {
        note += "リーチとフリークエンシーの広告は、最適な回数にした場合の曲線と点です。";
    }
    let body = figure(
        &format!("費用と増分の{}", t.outcome()),
        &note,
        &[
            legend(&[("cink ring", "最適化前"), ("c2 round", "最適化後")]),
            panels,
            values("曲線の上の点", table("t-points", &head, &rows)),
        ]
        .concat(),
    );
    // 上限と下限に張り付いた数
    let step = result.grid.step;
    let at_limit = (0..n)
        .filter(|&c| {
            after.spend[c] >= result.spend_upper[c] - step
                || after.spend[c] <= result.spend_lower[c] + step
        })
        .filter(|&c| history[c] > 0.0)
        .count();
    let lead = if at_limit > 0 {
        format!(
            "{n} チャネル中 {at_limit} チャネルは、配分案が費用の上限か下限に達しています。範囲を変えると、案も変わります。"
        )
    } else {
        "どのチャネルも、配分案は費用の上限と下限の内側にあります。".into()
    };
    html += &section(
        "反応曲線",
        &lead,
        &[(
            "反応曲線",
            "費用を変えたとき、そのチャネルの増分がどう変わるかの推定。曲線が寝ている所では伸びにくい。",
        )],
        &body,
    );

    let (warning, note) = page::convergence(analysis);
    Ok(page::page(
        settings.title.unwrap_or("予算最適化"),
        "過去の実績から推定したモデルにもとづく、費用の配分の案です。",
        &[warning, note, html].concat(),
    ))
}

//! ターミナルなどに出す、文字だけの表。

use meridian_core::{
    Analysis, Fit, Optimization, Overview, Rhat, Selection, Stats, SummaryOptions,
};
use meridian_io::Dataset;

use crate::{Error, Settings, num, pct};

/// 全角を2文字分と数えた幅
fn width(text: &str) -> usize {
    let wide =
        |c: char| matches!(c, '\u{1100}'..='\u{ff60}' | '\u{ffe0}'..='\u{ffe6}' | '\u{20000}'..);
    text.chars().map(|c| 1 + usize::from(wide(c))).sum()
}

/// 1列目は左、ほかは右にそろえる
fn table(rows: &[Vec<String>]) -> String {
    let mut widths = vec![0; rows[0].len()];
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = width(cell).max(*w);
        }
    }
    let mut out = String::new();
    for row in rows {
        let mut line = String::new();
        for (i, (w, cell)) in widths.iter().zip(row).enumerate() {
            let space = " ".repeat(w - width(cell));
            line += &if i == 0 { format!("{cell}{space}") } else { format!("  {space}{cell}") };
        }
        out += line.trim_end();
        out.push('\n');
    }
    out
}

fn cells(texts: &[&str]) -> Vec<String> {
    texts.iter().map(|t| (*t).to_owned()).collect()
}

fn range(s: &Stats) -> String {
    format!("{} 〜 {}", num(s.low), num(s.high))
}

/// 売上がわかるか。わからなければ、レポートと同じく KPI と CPIK で見る
fn has_revenue(data: &Dataset) -> bool {
    data.kpi_is_revenue || data.revenue_per_kpi.is_some()
}

/// 収束の確認。結果の前に、必ず出す
pub fn convergence(analysis: &Analysis) -> String {
    let rhat = analysis.rhat().max();
    let verdict = if rhat < Rhat::LIMIT {
        ""
    } else if rhat >= Rhat::LIMIT {
        "⚠ 収束していません。この結果は使わず、設定の adapt と keep を増やすか、データを見直してください。\n"
    } else {
        "⚠ 収束を確認できません。チェーンを2本以上にして、推定し直してください。\n"
    };
    format!(
        "{verdict}収束の目安: 最大の R-hat {rhat:.3}({} 未満が必要)、発散 {} 回\n",
        Rhat::LIMIT,
        analysis.divergences()
    )
}

/// 見た期間と、収束の確認
fn heading(data: &Dataset, analysis: &Analysis, settings: &Settings) -> String {
    let times: Vec<&String> = match settings.times {
        Some(times) => times.iter().map(|&t| &data.times()[t]).collect(),
        None => data.times().iter().collect(),
    };
    let period = match times.as_slice() {
        [first, .., last] => format!("{first} 〜 {last}"),
        [only] => format!("{only} 〜 {only}"),
        [] => String::new(),
    };
    format!("期間: {period}({} 期間)\n{}\n", times.len(), convergence(analysis))
}

/// 当てはまりと、チャネルごとの貢献と ROI
pub fn results_text(
    data: &Dataset,
    analysis: &Analysis,
    settings: &Settings,
) -> Result<String, Error> {
    let revenue = has_revenue(data);
    let selection = Selection { times: settings.times, ..Selection::default() };
    let summary = |non_paid| {
        analysis.summary(&selection, &SummaryOptions { non_paid, ..SummaryOptions::default() })
    };
    let (all, paid) = (summary(true)?, summary(false)?);
    let Overview { baseline, accuracy, .. } = analysis.overview(&selection, 0.9)?;
    let baseline = baseline.pct_of_contribution[0];

    let mut out = heading(data, analysis, settings);
    let mut fit = |name: &str, f: &Fit| {
        out += &format!(
            "当てはまり({name}): R² {:.3}、MAPE {}、wMAPE {}\n",
            f.r_squared,
            pct(f.mape * 100.0),
            pct(f.wmape * 100.0)
        );
    };
    fit("全体", &accuracy.national);
    if let Some(geo) = &accuracy.geo {
        fit("地域ごと", geo);
    }
    out += &format!(
        "ベースライン: {}の {}\n\n",
        if revenue { "売上" } else { settings.kpi_name },
        pct(baseline.mean)
    );

    let mut rows = vec![cells(&["チャネル", "費用", "増分", "貢献度"])];
    rows[0].extend(if revenue {
        cells(&["ROI", "ROI の 90% 区間", "限界 ROI"])
    } else {
        cells(&["CPIK", "CPIK の 90% 区間", "限界 CPIK"])
    });
    for (i, name) in data.channels().into_iter().enumerate() {
        let mut row = vec![name.to_owned()];
        row.push(if i < analysis.n_paid() { num(paid.spend[i]) } else { String::new() });
        row.extend([num(all.incremental[i].mean), pct(all.pct_of_contribution[i].mean)]);
        row.extend(if i >= analysis.n_paid() {
            cells(&["", "", ""])
        } else if revenue {
            vec![num(paid.roi[i].mean), range(&paid.roi[i]), num(paid.mroi[i].mean)]
        } else {
            vec![num(paid.cpik[i].median), range(&paid.cpik[i]), num(paid.mcpik[i].median)]
        });
        rows.push(row);
    }
    out += &table(&rows);
    out += if revenue {
        "\n増分は、広告や施策で増えた売上。値は平均。90% 区間が重なるチャネルは、差があるとは言い切れない。\n"
    } else {
        "\n増分は、広告や施策で増えた KPI の数。CPIK は、KPI を 1 増やすのにかかる費用で、値は中央値。\n"
    };
    Ok(out)
}

/// 予算の配分案
pub fn optimization_text(
    data: &Dataset,
    analysis: &Analysis,
    best: &Optimization,
    settings: &Settings,
) -> String {
    let revenue = has_revenue(data);
    let (before, after) = (&best.nonoptimized, &best.optimized);
    let change = |from: f64, to: f64| format!("{:+.1}%", (to / from - 1.0) * 100.0);
    let ratio = if revenue { "ROI(案)" } else { "CPIK(案)" };
    let mut rows =
        vec![cells(&["チャネル", "費用(前)", "費用(案)", "増減", "増分(前)", "増分(案)", ratio])];
    for (i, name) in data.paid_channels().into_iter().enumerate() {
        rows.push(vec![
            name.to_owned(),
            num(before.spend[i]),
            num(after.spend[i]),
            change(before.spend[i], after.spend[i]),
            num(before.incremental[i].mean),
            num(after.incremental[i].mean),
            num(if revenue { after.roi[i].mean } else { after.cpik[i].median }),
        ]);
    }
    rows.push(vec![
        "合計".into(),
        num(before.budget),
        num(after.budget),
        change(before.budget, after.budget),
        num(before.total_incremental),
        num(after.total_incremental),
        num(if revenue { after.total_roi } else { after.total_cpik }),
    ]);
    let mut out = heading(data, analysis, settings) + &table(&rows);
    if let Some(frequency) = &best.optimal_frequency {
        let each = data.rf.names.iter().zip(frequency).map(|(n, f)| format!("{n} {}", num(*f)));
        out += &format!(
            "\n案は、次のフリークエンシーで配信する前提: {}\n",
            each.collect::<Vec<_>>().join("、")
        );
    }
    out + &format!(
        "\n「前」は、最適化せず、予算を実績の割合で分けた場合。費用は、きりのよい額に丸めている。\n増分は、広告で増えた{}の見込み。\n",
        if revenue { "売上" } else { settings.kpi_name }
    )
}

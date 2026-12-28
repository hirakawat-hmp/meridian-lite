//! 計算の結果を、読みやすい JSON にする。

use meridian_core::{Accuracy, Allocation, Analysis, Fit, Optimization, Rhat, Stats, Summary};
use serde_json::{Value, json};

/// 有効数字を6桁にする。有限でない値は null
pub fn number(value: f64) -> Value {
    json!(format!("{value:.5e}").parse::<f64>().ok().filter(|v| v.is_finite()))
}

/// 平均と 90% 区間
fn stats(s: &Stats) -> Value {
    json!({ "mean": number(s.mean), "low": number(s.low), "high": number(s.high) })
}

pub fn convergence(analysis: &Analysis) -> Value {
    let rhat = analysis.rhat().max();
    json!({
        "converged": rhat < Rhat::LIMIT,
        "max_rhat": number(rhat),
        "divergences": analysis.divergences(),
    })
}

/// 成果の単位。売上がわからないデータでは、KPI の数
pub fn outcome(data: &meridian_io::Dataset) -> &'static str {
    if data.kpi_is_revenue || data.revenue_per_kpi.is_some() { "revenue" } else { "kpi" }
}

pub fn accuracy(a: &Accuracy) -> Value {
    let fit = |f: &Fit| {
        json!({
            "r_squared": number(f.r_squared),
            "mape": number(f.mape),
            "wmape": number(f.wmape),
        })
    };
    json!({ "national": fit(&a.national), "by_geo": a.geo.as_ref().map(fit) })
}

/// `all` は全チャネル、`paid` は有料の広告だけの要約。有料の広告は、どちらでも先頭に並ぶ。
pub fn channels(names: &[&str], all: &Summary, paid: &Summary) -> Vec<Value> {
    // 要約の最後の行は合計
    let n_paid = paid.spend.len() - 1;
    let rows = names.iter().enumerate().map(|(i, name)| {
        let mut row = json!({
            "name": name,
            "incremental_outcome": stats(&all.incremental[i]),
            "contribution_percent": stats(&all.pct_of_contribution[i]),
        });
        if i < n_paid {
            row["spend"] = number(paid.spend[i]);
            row["spend_percent"] = number(paid.pct_of_spend[i]);
            row["roi"] = stats(&paid.roi[i]);
            row["marginal_roi"] = stats(&paid.mroi[i]);
            row["cost_per_incremental_kpi"] = stats(&paid.cpik[i]);
        }
        row
    });
    rows.collect()
}

pub fn optimization(names: &[&str], best: &Optimization) -> Value {
    let (before, after) = (&best.nonoptimized, &best.optimized);
    let total = |a: &Allocation| {
        json!({
            "budget": number(a.budget),
            "incremental_outcome": number(a.total_incremental),
            "roi": number(a.total_roi),
        })
    };
    let channels = names.iter().enumerate().map(|(i, name)| {
        json!({
            "name": name,
            "spend_before": number(before.spend[i]),
            "spend_after": number(after.spend[i]),
            "spend_lower_limit": number(best.spend_lower[i]),
            "spend_upper_limit": number(best.spend_upper[i]),
            "incremental_outcome_before": stats(&before.incremental[i]),
            "incremental_outcome_after": stats(&after.incremental[i]),
            "roi_after": stats(&after.roi[i]),
        })
    });
    json!({
        "before": total(before),
        "after": total(after),
        "channels": channels.collect::<Vec<_>>(),
        "optimal_frequency": best
            .optimal_frequency
            .as_ref()
            .map(|f| f.iter().copied().map(number).collect::<Vec<_>>()),
    })
}

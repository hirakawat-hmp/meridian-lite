//! 予算最適化とフルファネルの合成が、同じサンプルの本家に合うことを確かめる。
//!
//! 配分と格子の費用は完全一致、指標と格子の増分は相対誤差 1e-9 以下。

mod common;

use common::Case;
use meridian_core::{
    Allocation, Analysis, ChainDraws, OptimizeOptions, Scenario, Selection, Stats, SummaryOptions,
};
use ndarray::IxDyn;

const TOLERANCE: f64 = 1e-9;
const CHAINS: usize = 2;
const CASES: [&str; 9] = [
    "roi",
    "roi_small",
    "roi_nat",
    "rf_geo",
    "rf_nat",
    "all_geo",
    "all_nat",
    "linear_geo",
    "linear_nat",
];

#[derive(Default)]
struct Report {
    /// 指標と格子の増分の、最大の相対誤差
    worst: f64,
    failed: Vec<String>,
}

impl Report {
    fn check(&mut self, what: &str, got: &[f64], want: &[f64], limit: f64) {
        assert_eq!(got.len(), want.len(), "{what} の長さ");
        let mut worst = 0.0f64;
        for (&got, &want) in got.iter().zip(want) {
            let e = if got == want || (got.is_nan() && want.is_nan()) {
                0.0
            } else if got.is_finite() && want.is_finite() {
                (got - want).abs() / want.abs()
            } else {
                f64::INFINITY
            };
            worst = worst.max(e);
        }
        if limit > 0.0 {
            self.worst = self.worst.max(worst);
        }
        if worst > limit {
            self.failed.push(format!("{what}: {worst:e}"));
        }
    }

    fn close(&mut self, what: &str, got: &[f64], want: &[f64]) {
        self.check(what, got, want, TOLERANCE);
    }
}

fn floats(z: &mut Case, key: &str) -> Vec<f64> {
    assert!(z.has(key), "{key} がない");
    z.floats(key)
}

fn four(stats: &[Stats]) -> Vec<f64> {
    stats.iter().flat_map(|s| [s.mean, s.median, s.low, s.high]).collect()
}

fn chains(name: &str) -> Vec<ChainDraws> {
    let values = floats(&mut Case::open(&format!("analysis/{name}")), "values");
    values
        .chunks(values.len() / CHAINS)
        .map(|v| ChainDraws { values: v.to_vec(), ..Default::default() })
        .collect()
}

fn check_allocation(r: &mut Report, what: &str, z: &mut Case, prefix: &str, got: &Allocation) {
    let want = |z: &mut Case, key: &str| floats(z, &format!("{prefix}_{key}"));
    r.check(&format!("{what} 配分"), &got.spend, &want(z, "spend"), 0.0);
    for (key, values) in [
        ("pct_of_spend", got.pct_of_spend.clone()),
        ("incremental_outcome", four(&got.incremental)),
        ("effectiveness", four(&got.effectiveness)),
        ("roi", four(&got.roi)),
        ("mroi", four(&got.mroi)),
        ("cpik", four(&got.cpik)),
        (
            "attrs",
            vec![got.budget, got.total_incremental, got.total_roi, got.total_cpik, got.profit],
        ),
    ] {
        r.close(&format!("{what} {key}"), &values, &want(z, key));
    }
}

/// `golden` の設定を1つずつ最適化して比べる。`hill` は、有料の RF のチャネルが Hill を使うか
fn check_settings(
    r: &mut Report,
    case: &str,
    z: &mut Case,
    analysis: &Analysis,
    hill: &[bool],
) -> usize {
    let names = z.z.names().iter().filter(|n| n.ends_with("_grid_spend")).count();
    for i in 0..names {
        let p = format!("o{i}");
        let what = format!("{case} {p}");
        let set = |key: &str| format!("{p}_set_{key}");
        let number = |z: &mut Case, key: &str| z.floats(&set(key)).first().copied();
        let geos = z.has(&set("geos")).then(|| z.ints(&set("geos")));
        let times = z.has(&set("times")).then(|| z.ints(&set("times")));
        let pct = z.has(&set("pct")).then(|| z.floats(&set("pct")));
        let lower = z.floats(&set("lower"));
        let upper = z.floats(&set("upper"));
        let kpi = z.has(&set("kpi")) && z.flag(&set("kpi"));
        let scenario = match (number(z, "target_roi"), number(z, "target_mroi")) {
            (Some(v), _) => Scenario::TargetRoi(v),
            (_, Some(v)) => Scenario::TargetMroi(v),
            _ => Scenario::FixedBudget(number(z, "budget")),
        };
        let default = OptimizeOptions::default();
        let options = OptimizeOptions {
            scenario,
            selection: Selection {
                geos: geos.as_deref(),
                times: times.as_deref(),
                kpi,
                ..Default::default()
            },
            pct_of_spend: pct.as_deref(),
            spend_constraint_lower: &lower,
            spend_constraint_upper: &upper,
            gtol: number(z, "gtol").unwrap_or(default.gtol),
            use_optimal_frequency: !z.has(&set("optimal_frequency")),
            max_frequency: number(z, "max_frequency"),
            level: number(z, "level").unwrap_or(default.level),
        };
        let got = analysis.optimize(&options).unwrap();

        check_allocation(r, &format!("{what} non"), z, &format!("{p}_non"), &got.nonoptimized);
        let at_optimal =
            got.nonoptimized_at_optimal_frequency.as_ref().unwrap_or(&got.nonoptimized);
        check_allocation(r, &format!("{what} non_freq"), z, &format!("{p}_non_freq"), at_optimal);
        check_allocation(r, &format!("{what} opt"), z, &format!("{p}_opt"), &got.optimized);

        let grid = &got.grid;
        r.check(
            &format!("{what} 格子の費用"),
            &grid.spend,
            &floats(z, &format!("{p}_grid_spend")),
            0.0,
        );
        r.close(
            &format!("{what} 格子の増分"),
            &grid.incremental,
            &floats(z, &format!("{p}_grid_incremental")),
        );
        r.check(&format!("{what} 刻み"), &[grid.step], &floats(z, &format!("{p}_grid_step")), 0.0);
        // 選び方は本家と同じで、ROI の平均が最大の値(同点なら最小)。Hill のないチャネルは ROI が
        // どの値でも同じなので、本家の選ぶ値は丸め誤差で決まる(golden_analysis.rs と同じ)
        let mut want = z.floats(&format!("{p}_frequency"));
        let frequency = got.optimal_frequency.as_deref().unwrap_or_default();
        for (m, want) in want.iter_mut().enumerate() {
            if !hill[m] {
                *want = frequency[m];
            }
        }
        r.check(&format!("{what} フリークエンシー"), frequency, &want, 0.0);

        if z.has(&format!("{p}_curve")) {
            let sel = Selection { frequency: got.curve_frequency.as_deref(), ..options.selection };
            let curve = analysis.response_curves(&sel, &got.curve_multipliers, true, 0.9).unwrap();
            r.close(
                &format!("{what} 曲線の倍率"),
                &got.curve_multipliers,
                &floats(z, &format!("{p}_multipliers")),
            );
            r.close(
                &format!("{what} 曲線の費用"),
                &curve.spend,
                &floats(z, &format!("{p}_curve_spend")),
            );
            let values: Vec<f64> =
                curve.incremental.iter().flat_map(|s| [s.mean, s.low, s.high]).collect();
            r.close(&format!("{what} 曲線"), &values, &floats(z, &format!("{p}_curve")));
        }
    }
    names
}

#[test]
fn optimization_matches_meridian() {
    let mut r = Report::default();
    for case in CASES {
        let prepared = Case::open(case).prepare();
        let chains = chains(case);
        let analysis = Analysis::new(&prepared, &chains).unwrap();
        let mut z = Case::open(&format!("optimize/{case}"));
        let hill = Case::open(case).flags("in_rf_hill");
        let before = r.failed.len();
        let n = check_settings(&mut r, case, &mut z, &analysis, &hill);
        println!("{case}: 設定 {n} 個、失敗 {}", r.failed.len() - before);
    }
    println!("指標と格子の最大の相対誤差 {:.1e}", r.worst);
    assert!(r.failed.is_empty(), "{} 件:\n{}", r.failed.len(), r.failed.join("\n"));
}

#[test]
fn full_funnel_matches_meridian() {
    let mut r = Report::default();
    for suffix in ["geo", "nat"] {
        let load = |which: &str| format!("funnel_{which}_{suffix}");
        let (first, second) = (load("first"), load("second"));
        let (data1, data2) = (Case::open(&first).prepare(), Case::open(&second).prepare());
        let (chains1, chains2) = (chains(&first), chains(&second));
        let hill = Case::open(&second).flags("in_rf_hill");
        let first = Analysis::new(&data1, &chains1).unwrap();
        let mut z = Case::open(&format!("optimize/funnel_{suffix}"));
        let mediator = z.int("mediator").unwrap();
        let links = z.ints("links");
        let analysis = Analysis::new(&data2, &chains2)
            .unwrap()
            .with_mediator(&first, mediator, &links)
            .unwrap();
        let case = format!("funnel_{suffix}");

        let by = Selection { by_geo: true, by_time: true, ..Default::default() };
        let ones = vec![vec![1.0; analysis.n_ad_channels()]];
        let draws = analysis.incremental(&by, &ones, true).unwrap();
        let want: Vec<f64> = z.z.get::<f64, IxDyn>("draws").iter().copied().collect();
        r.close(&format!("{case} 増分"), &draws[0].values, &want);

        for (i, kpi) in [false, true].into_iter().enumerate() {
            let sel = Selection { kpi, ..Default::default() };
            let options = SummaryOptions { marginal_by_reach: !kpi, ..Default::default() };
            let got = analysis.summary(&sel, &options).unwrap();
            assert!(got.pct_of_contribution.is_empty());
            for (key, values) in [
                ("incremental_outcome", &got.incremental),
                ("effectiveness", &got.effectiveness),
                ("roi", &got.roi),
                ("mroi", &got.mroi),
                ("cpik", &got.cpik),
                ("mcpik", &got.mcpik),
            ] {
                let name = format!("summary{i}_{key}");
                r.close(&format!("{case} {name}"), &four(values), &floats(&mut z, &name));
            }
        }

        let freq = analysis.optimal_frequency(&Selection::default(), 0.9).unwrap();
        r.close(&format!("{case} freq_roi"), &four(&freq.roi), &floats(&mut z, "freq_roi"));
        r.check(&format!("{case} 最適値"), &freq.optimal, &floats(&mut z, "freq_optimal"), 0.0);

        let n = check_settings(&mut r, &case, &mut z, &analysis, &hill);
        println!("{case}: 設定 {n} 個、間接の割合 {:.3}", floats(&mut z, "indirect_share")[0]);
    }
    println!("指標と格子の最大の相対誤差 {:.1e}", r.worst);
    assert!(r.failed.is_empty(), "{} 件:\n{}", r.failed.len(), r.failed.join("\n"));
}

#[test]
fn rejects_mismatched_funnel() {
    let (data1, data2) =
        (Case::open("funnel_first_nat").prepare(), Case::open("funnel_second_nat").prepare());
    let (chains1, chains2) = (chains("funnel_first_nat"), chains("funnel_second_nat"));
    let first = Analysis::new(&data1, &chains1).unwrap();
    let second = || Analysis::new(&data2, &chains2).unwrap();
    let message = |mediator, links: &[usize]| {
        second().with_mediator(&first, mediator, links).err().unwrap().to_string()
    };
    assert!(message(0, &[0, 2, 5]).contains("オーガニック"));
    assert!(message(7, &[0, 2, 5]).contains("Hill"));
    assert!(message(6, &[0, 2]).contains("数"));
    assert!(message(6, &[0, 0, 5]).contains("重なって"));
    assert!(message(6, &[1, 2, 5]).contains("広告量"));
    assert!(message(6, &[0, 2, 3]).contains("種類"));
    let geo = Case::open("funnel_second_geo").prepare();
    let chains_geo = chains("funnel_second_geo");
    let other = Analysis::new(&geo, &chains_geo).unwrap();
    let error = other.with_mediator(&first, 6, &[0, 2, 5]).err().unwrap();
    assert!(error.to_string().contains("地域の数"), "{error}");
}

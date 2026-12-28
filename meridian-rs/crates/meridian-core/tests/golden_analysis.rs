//! 分析の値が、同じサンプルの本家 `Analyzer` に合うことを確かめる。

mod common;

use std::collections::BTreeMap;

use common::{Case, PREP, cases};
use meridian_core::{
    Analysis, BaselineSummary, ChainDraws, ExpectedVsActual, Selection, Stats, Summary,
    SummaryOptions,
};
use ndarray::{Array0, IxDyn};

const TOLERANCE: f64 = 1e-9;
const CHAINS: usize = 2;
/// `prep_skew`(人口の差が 2000万倍)の施策 `price` だけの基準。
///
/// 貢献度から解く地域の係数 `平均 + ξ z` が、最大の地域で打ち消し合う。`ξ z` に地域の増分を掛けた値は、
/// 合計の 1.7億倍まであり、f64 では 1e-8 前後までしか決まらない。本家も 60桁の値との差が 5e-9 ある。
/// 全地域・全期間の合計は `貢献度 × 成果の合計` になるので、`check_truth` でその値と比べる
const ILL_CONDITIONED: f64 = 5e-8;

/// その値の基準
fn tolerance(case: &str, key: &str, i: usize) -> f64 {
    // `price` は 11 チャネルの 10 番目で、次の次が合計
    let price_or_total = |channel: usize| channel == 9 || channel == 11;
    let skewed = case == "prep_skew"
        && match quantity(key).as_str() {
            "draws" => i % 11 == 9,
            "all_incremental_outcome" | "all_pct_of_contribution" | "all_effectiveness" => {
                price_or_total(i / 4)
            }
            _ => false,
        };
    if skewed { ILL_CONDITIONED } else { TOLERANCE }
}

/// 量ごとの最大の誤差と、基準を超えた所
#[derive(Default)]
struct Report {
    worst: BTreeMap<String, f64>,
    failed: Vec<String>,
}

impl Report {
    /// 相対誤差。`floor` より小さい値は、`floor` に対する誤差にする。非有限の値は同じであること
    fn close(&mut self, case: &str, key: &str, got: &[f64], want: &[f64], floor: f64) {
        assert_eq!(got.len(), want.len(), "{case} {key} の長さ");
        let name = quantity(key);
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            let e = if got == want || (got.is_nan() && want.is_nan()) {
                0.0
            } else if got.is_finite() && want.is_finite() {
                (got - want).abs() / want.abs().max(floor)
            } else {
                f64::INFINITY
            };
            let limit = tolerance(case, key, i);
            // 基準の違う値は、分けて数える
            let name = if limit == TOLERANCE { name.clone() } else { format!("{case} {name}") };
            let worst = self.worst.entry(name).or_default();
            *worst = worst.max(e);
            if e > limit {
                self.failed.push(format!("{case} {key}[{i}]: {got:e} != {want:e} ({e:.1e})"));
                return;
            }
        }
    }
}

/// 選び方の番号を除いた、量の名前
fn quantity(key: &str) -> String {
    let key = match key.split_once('_') {
        Some((s, rest)) if s.starts_with('s') && s[1..].parse::<usize>().is_ok() => rest,
        _ => key,
    };
    if key.starts_with("rhat_") { "rhat".into() } else { key.into() }
}

fn floats(z: &mut Case, key: &str) -> Vec<f64> {
    assert!(z.has(key), "{key} がありません");
    z.z.get::<f64, IxDyn>(key).iter().copied().collect()
}

/// `[平均, 中央値, 下限, 上限]` の並び
fn four(stats: &[Stats]) -> Vec<f64> {
    stats.iter().flat_map(|s| [s.mean, s.median, s.low, s.high]).collect()
}

/// `[平均, 下限, 上限]` の並び
fn three(stats: &[Stats]) -> Vec<f64> {
    stats.iter().flat_map(|s| [s.mean, s.low, s.high]).collect()
}

/// 本家にある指標と、こちらで出す指標がそろっていることも確かめる
fn check_summary(r: &mut Report, case: &str, want: &mut Case, prefix: &str, got: &Summary) {
    let stats = [
        ("incremental_outcome", &got.incremental),
        ("pct_of_contribution", &got.pct_of_contribution),
        ("effectiveness", &got.effectiveness),
        ("roi", &got.roi),
        ("mroi", &got.mroi),
        ("cpik", &got.cpik),
        ("mcpik", &got.mcpik),
    ];
    for (name, values) in stats {
        let key = format!("{prefix}_{name}");
        if want.has(&key) {
            r.close(case, &key, &four(values), &floats(want, &key), 0.0);
        } else {
            assert!(values.is_empty(), "{case} {key} は本家にない");
        }
    }
    let inputs = [
        ("impressions", &got.impressions),
        ("pct_of_impressions", &got.pct_of_impressions),
        ("spend", &got.spend),
        ("pct_of_spend", &got.pct_of_spend),
        ("cpm", &got.cpm),
    ];
    for (name, values) in inputs {
        let key = format!("{prefix}_{name}");
        if want.has(&key) {
            r.close(case, &key, values, &floats(want, &key), 0.0);
        } else {
            assert!(values.is_empty(), "{case} {key} は本家にない");
        }
    }
}

fn check_case(name: &str, r: &mut Report) {
    let prepared = Case::open(name).prepare();
    let mut z = Case::open(&format!("analysis/{name}"));
    let values = floats(&mut z, "values");
    let chains: Vec<ChainDraws> = values
        .chunks(values.len() / CHAINS)
        .map(|v| ChainDraws { values: v.to_vec(), ..Default::default() })
        .collect();
    let a = Analysis::new(&prepared, &chains).unwrap();
    let ones = [vec![1.0; a.n_ad_channels()]];
    // 本家に中央値のないものを含め、R-hat、曲線
    check_rhat(r, name, &mut z, &a, &chains);
    let decay = a.adstock_decay(0.9);
    r.close(name, "adstock_lags", &decay.lags, &floats(&mut z, "adstock_lags"), 0.0);
    r.close(name, "adstock", &three(&decay.effect), &floats(&mut z, "adstock"), 0.0);
    let hill = a.hill_curves(0.9);
    r.close(name, "hill_x", &hill.x, &floats(&mut z, "hill_x"), 0.0);
    r.close(name, "hill", &three(&hill.saturation), &floats(&mut z, "hill"), 0.0);

    let n: Array0<i64> = z.z.get("n_selections");
    for i in 0..n.into_scalar() {
        let p = format!("s{i}");
        let geos = z.has(&format!("{p}_geos")).then(|| z.ints(&format!("{p}_geos")));
        let times = z.has(&format!("{p}_times")).then(|| z.ints(&format!("{p}_times")));
        let [by_geo, by_time, kpi, by_reach] = z.flags(&format!("{p}_flags"))[..] else { panic!() };
        let level: Array0<f64> = z.z.get(&format!("{p}_level"));
        let level = level.into_scalar();
        let sel = Selection {
            geos: geos.as_deref(),
            times: times.as_deref(),
            by_geo,
            by_time,
            kpi,
            frequency: None,
        };

        let key = format!("{p}_draws");
        let draws = a.incremental(&sel, &ones, true).unwrap().remove(0);
        r.close(name, &key, &draws.values, &floats(&mut z, &key), 0.0);

        for (kind, non_paid) in [("paid", false), ("all", true)] {
            let options = SummaryOptions {
                non_paid,
                marginal_by_reach: by_reach,
                level,
                ..Default::default()
            };
            let got = a.summary(&sel, &options).unwrap();
            check_summary(r, name, &mut z, &format!("{p}_{kind}"), &got);
        }

        let base = a.baseline_summary(&sel, level).unwrap();
        for (key, got) in [
            ("baseline_outcome", &base.outcome),
            ("pct_of_contribution", &base.pct_of_contribution),
        ] {
            let key = format!("{p}_base_{key}");
            r.close(name, &key, &four(got), &floats(&mut z, &key), 0.0);
        }

        if z.has(&format!("{p}_eva_actual")) {
            let eva = a.expected_vs_actual(&sel, level).unwrap();
            let key = format!("{p}_eva_expected");
            r.close(name, &key, &three(&eva.expected), &floats(&mut z, &key), 0.0);
            let key = format!("{p}_eva_baseline");
            r.close(name, &key, &three(&eva.baseline), &floats(&mut z, &key), 0.0);
            let key = format!("{p}_eva_actual");
            r.close(name, &key, &eva.actual, &floats(&mut z, &key), 0.0);
        }

        let accuracy = a.accuracy(&sel).unwrap();
        let fits: Vec<_> = accuracy.geo.into_iter().chain([accuracy.national]).collect();
        let got: Vec<f64> = (0..3)
            .flat_map(|m| fits.iter().map(move |f| [f.r_squared, f.mape, f.wmape][m]))
            .collect();
        let key = format!("{p}_accuracy");
        // R² は 1 から引いて作るので、0 の近くは 1 に対する誤差で見る
        r.close(name, &key, &got, &floats(&mut z, &key), 1.0);

        // まとめて求めても、1つずつ求めた値と同じ
        let got = a.overview(&sel, level).unwrap();
        let whole = Selection { by_geo: false, by_time: false, ..sel };
        let base = a.baseline_summary(&whole, level).unwrap();
        let series = a.expected_vs_actual(&Selection { by_time: true, ..whole }, level).unwrap();
        let parts = |series: &ExpectedVsActual, base: &BaselineSummary| {
            let stats = [&series.expected, &series.baseline, &base.outcome];
            let stats = stats.into_iter().chain([&base.pct_of_contribution]);
            [stats.flat_map(|s| four(s)).collect(), series.actual.clone()].concat()
        };
        let want = parts(&series, &base);
        r.close(name, "overview", &parts(&got.series, &got.baseline), &want, 0.0);
        assert_eq!(got.accuracy.national, accuracy.national, "{name} {p}");
        assert_eq!(got.accuracy.geo, accuracy.geo, "{name} {p}");

        let multipliers = floats(&mut z, &format!("{p}_multipliers"));
        let curves = a.response_curves(&sel, &multipliers, by_reach, level).unwrap();
        let key = format!("{p}_curve_spend");
        r.close(name, &key, &curves.spend, &floats(&mut z, &key), 0.0);
        let key = format!("{p}_curve");
        r.close(name, &key, &three(&curves.incremental), &floats(&mut z, &key), 0.0);

        if z.has(&format!("{p}_freq_grid")) {
            let sel = Selection { by_geo: false, by_time: false, ..sel };
            check_frequency(r, name, &mut z, &a, &sel, &p, level);
        }
    }
}

fn check_frequency(
    r: &mut Report,
    name: &str,
    z: &mut Case,
    a: &Analysis,
    sel: &Selection,
    p: &str,
    level: f64,
) {
    let got = a.optimal_frequency(sel, level).unwrap();
    let key = format!("{p}_freq_grid");
    assert_eq!(got.grid, floats(z, &key), "{name} {key}");
    let key = format!("{p}_freq_roi");
    r.close(name, &key, &four(&got.roi), &floats(z, &key), 0.0);

    // Hill のないチャネルは ROI がどの値でも同じで、本家の選ぶ値は丸め誤差で決まる
    let want = floats(z, &format!("{p}_freq_optimal_frequency"));
    let paid = a.n_paid();
    let rf = got.optimal.len();
    let n_media = paid - rf;
    let saturated = z_hill(name);
    let mut frequency = got.optimal.clone();
    for m in 0..rf {
        if saturated[m] {
            assert_eq!(got.optimal[m], want[m], "{name} {p} 最適なフリークエンシー");
        } else {
            frequency[m] = want[m];
        }
    }

    let sel = Selection { frequency: Some(&frequency), ..*sel };
    let summary = |by_reach| {
        // 本家の `optimized_*` は、`confidence_level` を渡しても、区間の幅が既定の 0.9 のまま
        let options = SummaryOptions { marginal_by_reach: by_reach, ..Default::default() };
        a.summary(&sel, &options).unwrap()
    };
    let (by_reach, by_frequency) = (summary(true), summary(false));
    let rows = paid + 1;
    for (key, stats) in [
        ("optimized_incremental_outcome", &by_reach.incremental),
        ("optimized_roi", &by_reach.roi),
        ("optimized_effectiveness", &by_reach.effectiveness),
        ("optimized_mroi_by_reach", &by_reach.mroi),
        ("optimized_mroi_by_frequency", &by_frequency.mroi),
        ("optimized_cpik", &by_reach.cpik),
    ] {
        assert_eq!(stats.len(), rows);
        let key = format!("{p}_freq_{key}");
        r.close(name, &key, &four(&stats[n_media..paid]), &floats(z, &key), 0.0);
    }
}

/// 有料の RF のチャネルが Hill を使うか
fn z_hill(name: &str) -> Vec<bool> {
    Case::open(name).flags("in_rf_hill")
}

/// 本家の posterior の変数ごとに照合する
fn check_rhat(r: &mut Report, name: &str, z: &mut Case, a: &Analysis, chains: &[ChainDraws]) {
    let rhat = a.rhat();
    let inputs = Case::open(name);
    // `layout_<番号>_<名前>` が、値の並びの中の順と大きさ
    let mut layout: Vec<String> =
        z.keys.iter().filter(|k| k.starts_with("layout_")).cloned().collect();
    layout.sort();
    let mut at = 0;
    let (mut by_name, mut fixed) = (BTreeMap::new(), BTreeMap::new());
    for key in layout {
        let size: Array0<i64> = z.z.get(&key);
        let size = size.into_scalar() as usize;
        let name = key.splitn(3, '_').nth(2).unwrap().to_owned();
        let width = rhat.values.len();
        let constant: Vec<bool> = (at..at + size)
            .map(|p| {
                let mut values = chains.iter().flat_map(|c| c.values.chunks(width).map(|v| v[p]));
                let first = values.next().unwrap();
                values.all(|v| v == first)
            })
            .collect();
        fixed.insert(name.clone(), constant);
        by_name.insert(name, rhat.values[at..at + size].to_vec());
        at += size;
    }
    assert_eq!(at, rhat.values.len());
    let d = &rhat.derived;
    let mut kinds = 0;
    for (kind, suffix, beta_g) in
        [("media", "m", "gm"), ("rf", "rf", "grf"), ("om", "om", "gom"), ("orf", "orf", "gorf")]
    {
        if inputs.has(&format!("raw_{kind}")) {
            by_name.insert(format!("beta_{suffix}"), d.beta[kinds].clone());
            by_name.insert(format!("beta_{beta_g}"), d.beta_g[kinds].clone());
            kinds += 1;
        }
    }
    by_name.insert("tau_g".into(), d.tau_g.clone());
    by_name.insert("mu_t".into(), d.mu_t.clone());
    by_name.insert("gamma_gc".into(), d.gamma_gc.clone());
    by_name.insert("gamma_n".into(), d.gamma_n.clone());
    by_name.insert("gamma_gn".into(), d.gamma_gn.clone());

    let wanted: Vec<String> = z.keys.iter().filter(|k| k.starts_with("rhat_")).cloned().collect();
    for key in wanted {
        let got = &by_name[&key["rhat_".len()..]];
        // R-hat は 1 の近くの値。チェーン内の分散が小さいと大きくなる
        let mut want = floats(z, &key);
        // 固定値は NaN にする。本家は、平均の丸め誤差だけで決まる値(0.8)を出すことがある
        if let Some(constant) = fixed.get(&key["rhat_".len()..]) {
            want.iter_mut().zip(constant).for_each(|(w, &c)| *w = if c { f64::NAN } else { *w });
        }
        r.close(name, &key, got, &want, 1.0);
    }
}

/// `prep_skew` の施策の、全地域・全期間の増分は、`貢献度 × 成果の合計` と一致する
fn check_truth() {
    let name = "prep_skew";
    let prepared = Case::open(name).prepare();
    let mut z = Case::open(&format!("analysis/{name}"));
    let values = floats(&mut z, "values");
    let chains: Vec<ChainDraws> = values
        .chunks(values.len() / CHAINS)
        .map(|v| ChainDraws { values: v.to_vec(), ..Default::default() })
        .collect();
    let a = Analysis::new(&prepared, &chains).unwrap();
    let ones = [vec![1.0; a.n_ad_channels()]];
    let draws = a.incremental(&Selection::default(), &ones, true).unwrap().remove(0);
    // 施策の貢献度は、値の並びの最後にある
    let width = values.len() / draws.shape[0];
    for (values, inc) in values.chunks(width).zip(draws.values.chunks(draws.shape[3])) {
        for (c, got) in values[width - 2..].iter().zip(&inc[9..]) {
            let want = c * prepared.total_outcome;
            assert!(((got - want) / want).abs() <= ILL_CONDITIONED, "{got:e} != {want:e}");
        }
    }
}

#[test]
fn rejects_bad_selection() {
    let prepared = Case::open("roi_small").prepare();
    let width = prepared.model().unwrap().n_values();
    let chains = [ChainDraws { values: vec![0.5; 2 * width], ..Default::default() }];
    let a = Analysis::new(&prepared, &chains).unwrap();
    for sel in [
        Selection { geos: Some(&[3]), ..Default::default() },
        Selection { times: Some(&[]), ..Default::default() },
        Selection { frequency: Some(&[2.0]), ..Default::default() },
    ] {
        assert!(a.summary(&sel, &SummaryOptions::default()).is_err(), "{sel:?}");
    }
    assert!(a.incremental(&Selection::default(), &[vec![1.0]], true).is_err());
    assert!(a.optimal_frequency(&Selection::default(), 0.9).is_err());
    let short = [ChainDraws { values: vec![0.5; width + 1], ..Default::default() }];
    assert!(Analysis::new(&prepared, &short).is_err());
}

#[test]
fn matches_meridian_analyzer() {
    check_truth();
    let mut r = Report::default();
    let mut names = cases();
    names.extend(PREP.map(|n| format!("prep_{n}")));
    names.retain(|n| n != "large");
    for name in &names {
        check_case(name, &mut r);
    }
    for (quantity, worst) in &r.worst {
        println!("{quantity}: {worst:.1e}");
    }
    assert!(r.failed.is_empty(), "{} 件\n{}", r.failed.len(), r.failed.join("\n"));
}

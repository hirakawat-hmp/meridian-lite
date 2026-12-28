//! 生の入力と設定から作った値、モデル、後処理が、本家に合うことを確かめる。

mod common;

use common::{Case, KINDS, PREP, cases};
use meridian_core::{Channels, Data, Knots, Posterior, Prepared, PreparedChannels, Prior, Spec};
use ndarray::{Array1, Array2, ArrayD, Axis};

/// 本家の勾配が桁落ちしている成分の (ケース, 点, 成分, 真の値, 許す相対誤差)。
/// 真の値は `golden/truth.py` で 60桁で計算し直したもの。
/// 許す誤差が 1e-8 でない2つは、裾の点のオーガニックの eta で、Rust の勾配も本家と同じく桁落ちする
/// (相対誤差は Rust 7e-7、本家 4e-7 以下)。前処理ではなく `Model` の勾配の限界
#[rustfmt::skip]
const STOCK_IS_WRONG: [(&str, usize, usize, f64, f64); 7] = [
    ("non_media_geo", 8, 64, -2.7383253893777475, 1e-8),
    ("mixed_geo", 8, 79, -19.961358812366473, 1e-8),
    ("prep_total", 8, 59, -18.602023968123206, 1e-8),
    ("prep_custom", 9, 73, -487.448592939296, 1e-6),
    ("prep_custom", 9, 79, -309.9271102959732, 1e-8),
    ("prep_custom_kpi", 9, 73, -487.0894398331987, 1e-6),
    ("prep_custom_kpi", 9, 79, -309.68772759166797, 1e-8),
];

fn all_cases() -> Vec<String> {
    let mut names = cases();
    names.extend(PREP.map(|n| format!("prep_{n}")));
    names
}

/// 相対誤差。`floor` より小さい値は、`floor` に対する誤差にする
fn error(got: f64, want: f64, floor: f64) -> f64 {
    if got == want { 0.0 } else { (got - want).abs() / want.abs().max(floor) }
}

/// 全要素が 1e-10 以下で合うことを確かめ、最大の誤差を `worst` に残す
fn close(what: &str, got: &[f64], want: &[f64], floor: f64, worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{what} の長さ");
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        let e = error(got, want, floor);
        assert!(e <= 1e-10, "{what}[{i}]: {got:e} != {want:e}");
        *worst = worst.max(e);
    }
}

/// 標準化した値と、標準偏差 1 の尺度の値は、0 の近くに分布する。引き算で作るので、
/// 0 の近くの相対誤差には意味がなく、1 に対する誤差(絶対誤差 1e-10)で比べる
const UNIT: f64 = 1.0;
/// 正の値は、大きさによらず相対誤差で比べる
const RELATIVE: f64 = 0.0;

fn check_priors(case: &mut Case, name: &str, got: &[Prior], worst: &mut f64) {
    let want = case.priors("out", name);
    assert_eq!(got.len(), want.len(), "{name} の事前分布の数");
    let params = |p: &Prior| match *p {
        Prior::Normal { loc, scale } | Prior::LogNormal { loc, scale } => vec![loc, scale],
        Prior::HalfNormal { scale } => vec![scale],
        Prior::ShiftedLogNormal { loc, scale, shift } => vec![loc, scale, shift],
        Prior::Uniform { low, high } => vec![low, high],
        Prior::Beta { a, b } => vec![a, b],
        Prior::TruncatedNormal { loc, scale, low, high } => vec![loc, scale, low, high],
        Prior::Fixed(v) => vec![v],
    };
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(std::mem::discriminant(got), std::mem::discriminant(want), "{name}: {got:?}");
        // 全体の貢献度から決める ROI の事前分布は、loc が 0 の近くにもなるので、1 を下限にする
        close(name, &params(got), &params(want), UNIT, worst);
    }
}

fn check_prepared(case: &mut Case, p: &Prepared, worst: &mut f64) {
    close("kpi_scaled", &p.kpi_scaled, &case.floats("in_kpi_scaled"), UNIT, worst);
    close("kpi_mean", &[p.kpi_mean], &case.floats("out_kpi_mean"), RELATIVE, worst);
    close("kpi_stdev", &[p.kpi_stdev], &case.floats("in_kpi_stdev"), RELATIVE, worst);
    close("total_outcome", &[p.total_outcome], &case.floats("out_total_outcome"), RELATIVE, worst);
    if case.has("in_revenue_per_kpi") {
        let want = case.floats("in_revenue_per_kpi");
        close("revenue_per_kpi", &p.revenue_per_kpi, &want, RELATIVE, worst);
    }
    close("controls", &p.controls.values, &case.floats("in_controls_scaled"), UNIT, worst);
    close("controls の平均", &p.controls.means, &case.floats("out_controls_mean"), UNIT, worst);
    let want = case.floats("out_controls_stdev");
    close("controls の標準偏差", &p.controls.stdevs, &want, RELATIVE, worst);
    if let Some(n) = &p.non_media {
        let want = case.floats("in_non_media_normalized");
        close("non_media", &n.scaled.values, &want, UNIT, worst);
        close("基準の値", &n.baseline, &case.floats("in_non_media_baseline"), UNIT, worst);
        let want = case.floats("out_non_media_mean");
        close("non_media の平均", &n.scaled.means, &want, UNIT, worst);
        let want = case.floats("out_non_media_stdev");
        close("non_media の標準偏差", &n.scaled.stdevs, &want, RELATIVE, worst);
    } else {
        assert!(!case.has("in_non_media_normalized"));
    }
    assert_eq!(p.knot_locations, case.ints("out_knot_locations"));
    close("knot_weights", &p.knot_weights, &case.floats("in_knot_weights"), UNIT, worst);
    assert_eq!(p.baseline_geo, case.int("in_baseline_geo_idx").unwrap());

    let all = [&p.media, &p.rf, &p.organic_media, &p.organic_rf];
    for ((kind, s), c) in KINDS.iter().zip(all) {
        let Some(c): &Option<PreparedChannels> = c else {
            assert!(!case.has(&format!("raw_{kind}")));
            continue;
        };
        let want = case.floats(&format!("in_{kind}_scaled"));
        close(&format!("{kind} のスケーリング"), &c.scaled, &want, RELATIVE, worst);
        close(
            &format!("{kind} の中央値"),
            &c.median,
            &case.floats(&format!("out_{kind}_median")),
            RELATIVE,
            worst,
        );
        assert_eq!(c.frequency, case.floats(&format!("in_{kind}_frequency")));
        assert_eq!(c.hill, case.flags(&format!("in_{kind}_hill")));
        if let Some(total) = &c.total {
            let name = if *kind == "media" { "media_prior" } else { &format!("{kind}_prior") };
            let want = case.floats(&format!("in_{name}_denominator"));
            close(&format!("{kind} の分母"), total, &want, RELATIVE, worst);
        }
        check_priors(case, &format!("alpha_{s}"), &c.alpha, worst);
        check_priors(case, &format!("ec_{s}"), &c.ec, worst);
        check_priors(case, &format!("eta_{s}"), &c.eta, worst);
        check_priors(case, &format!("slope_{s}"), &c.slope, worst);
        let effect = ["roi", "contribution", "beta"]
            .into_iter()
            .map(|p| format!("{p}_{s}"))
            .find(|name| case.has(&format!("out_prior_{name}_kind")))
            .unwrap();
        assert_eq!(c.total.is_none(), effect.starts_with("beta"), "{effect}");
        check_priors(case, &effect, &c.effect, worst);
    }

    let priors = &p.priors;
    check_priors(case, "knot_values", &priors.knots, worst);
    check_priors(case, "sigma", &[priors.sigma], worst);
    check_priors(case, "tau_g_excl_baseline", &priors.tau, worst);
    check_priors(case, "gamma_c", &priors.gamma, worst);
    check_priors(case, "xi_c", &priors.xi, worst);
    if let Some(n) = &p.non_media {
        let name = if n.coefficient { "gamma_n" } else { "contribution_n" };
        check_priors(case, name, &n.effect, worst);
        check_priors(case, "xi_n", &n.xi, worst);
    }
}

#[test]
fn preprocessing_matches_meridian() {
    for name in all_cases() {
        let mut case = Case::open(&name);
        let prepared = case.prepare();
        let mut worst = 0.0;
        check_prepared(&mut case, &prepared, &mut worst);

        // 作ったモデルの対数密度と勾配も合う
        let model = prepared.model().unwrap();
        let x: Array2<f64> = case.z.get("x");
        let logp: Array1<f64> = case.z.get("logp");
        let grad: Array2<f64> = case.z.get("grad");
        assert_eq!(model.dim(), x.ncols(), "{name}");
        let mut ws = model.workspace();
        let mut got = vec![0.0; model.dim()];
        let (mut worst_logp, mut worst_grad) = (0.0_f64, 0.0_f64);
        for (i, x) in x.rows().into_iter().enumerate() {
            let value = model.logp_and_grad(&mut ws, x.as_slice().unwrap(), &mut got);
            worst_logp = worst_logp.max(error(value, logp[i], RELATIVE));
            for (j, (&got, &want)) in got.iter().zip(grad.row(i)).enumerate() {
                let truth =
                    STOCK_IS_WRONG.iter().find(|e| (e.0, e.1, e.2) == (name.as_str(), i, j));
                let (want, limit) = truth.map_or((want, 1e-8), |e| (e.3, e.4));
                let e = error(got, want, UNIT);
                assert!(e <= limit, "{name} 点{i} 勾配{j}: {got} != {want}");
                if limit == 1e-8 {
                    worst_grad = worst_grad.max(e);
                }
            }
        }
        println!("{name}: 前処理 {worst:.1e} 対数密度 {worst_logp:.1e} 勾配 {worst_grad:.1e}");
        assert!(worst_logp <= 1e-10, "{name}");
    }
}

#[test]
fn posterior_matches_meridian() {
    for name in all_cases() {
        let mut case = Case::open(&name);
        let model = case.prepare().model().unwrap();
        let values: Array2<f64> = case.z.get("out_values");
        let x: Array2<f64> = case.z.get("x");
        assert_eq!(model.n_values(), values.ncols(), "{name}");
        let derived: Vec<(String, ArrayD<f64>)> = case
            .keys
            .clone()
            .into_iter()
            .filter_map(|k| Some((k.strip_prefix("derived_")?.to_owned(), case.z.get(&k))))
            .collect();
        let mut ws = model.workspace();
        let mut constrained = vec![0.0; model.n_values()];
        let (mut worst, mut worst_values) = (0.0, 0.0);
        for (i, values) in values.rows().into_iter().enumerate() {
            let values = values.as_slice().unwrap();
            model.constrain(x.row(i).as_slice().unwrap(), &mut constrained);
            // 値そのものは、切断の下限が 0 のものや、0 の近くの係数があるので、1 を下限にする
            close(&format!("{name} 点{i} 値"), &constrained, values, UNIT, &mut worst_values);
            let p = model.posterior(&mut ws, values);
            let mut n_checked = 0;
            for (key, want) in &derived {
                let want: Vec<f64> = want.index_axis(Axis(0), i).iter().copied().collect();
                let (got, floor) = field(&p, &case, key);
                close(&format!("{name} 点{i} {key}"), got, &want, floor, &mut worst);
                n_checked += 1;
            }
            assert!(n_checked >= 3, "{name}");
        }
        println!("{name}: 後処理 {worst:.1e} 値 {worst_values:.1e}");
    }
}

/// 本家の名前の値と、比べるときの下限
fn field<'a>(p: &'a Posterior, case: &Case, key: &str) -> (&'a [f64], f64) {
    // 広告の種類の番号は、ある種類だけを数える
    let present: Vec<&str> = KINDS
        .iter()
        .filter(|(kind, _)| case.has(&format!("raw_{kind}")))
        .map(|(_, s)| *s)
        .collect();
    let at = |s: &str| present.iter().position(|p| *p == s).unwrap();
    match key {
        // 和で作る値は、打ち消し合って 0 の近くになる。標準化した KPI の尺度なので、1 を下限にする
        "tau_g" => (&p.tau_g, UNIT),
        "mu_t" => (&p.mu_t, UNIT),
        "gamma_gc" => (&p.gamma_gc, UNIT),
        "gamma_n" => (&p.gamma_n, UNIT),
        "gamma_gn" => (&p.gamma_gn, UNIT),
        _ => {
            let kind = key.strip_prefix("beta_").unwrap();
            match kind.strip_prefix('g') {
                // 対数正規では正の値(exp)なので相対誤差。全国モデルの正規は、0 の近くもある
                Some(s) => {
                    let values = &p.beta_g[at(s)];
                    let positive = p.tau_g.len() > 1;
                    (values, if positive { RELATIVE } else { UNIT })
                }
                // 係数の平均は、対数なので 0 の近くもある
                None => (&p.beta[at(kind)], UNIT),
            }
        }
    }
}

#[test]
fn rejects_what_it_cannot_handle() {
    let mut case = Case::open("prep_knot1");
    let population = case.floats("raw_population");
    let kpi = case.floats("raw_kpi");
    let values = case.floats("raw_media");
    let spend = case.floats("raw_media_spend");
    let controls = case.floats("raw_controls");
    let n_times = kpi.len() / population.len();
    let data = Data {
        n_times,
        n_media_times: n_times,
        kpi: &kpi,
        population: &population,
        revenue_per_kpi: None,
        media: Some(Channels { values: &values, frequency: &[], spend: &spend }),
        controls: &controls,
        ..Data::default()
    };
    let ok = Spec::default();
    // 売上がわからなくても、既定の ROI なら全体の貢献度から決まる
    Prepared::new(&data, &ok).unwrap().model().unwrap();
    let message = |data: &Data, spec: &Spec| Prepared::new(data, spec).unwrap_err().to_string();
    let with = |change: &dyn Fn(&mut Spec)| {
        let mut spec = ok.clone();
        change(&mut spec);
        message(&data, &spec)
    };

    // 値が全部 0 の広告と、定数の統制変数。本家もエラーにする(golden/export.py で確かめる)
    let zero: Vec<f64> =
        values.iter().enumerate().map(|(i, v)| if i % 4 == 1 { 0.0 } else { *v }).collect();
    let media = Some(Channels { values: &zero, frequency: &[], spend: &spend });
    assert!(message(&Data { media, ..data }, &ok).contains("すべて 0"));
    let constant: Vec<f64> =
        controls.iter().enumerate().map(|(i, v)| if i % 2 == 1 { 3.5 } else { *v }).collect();
    assert!(message(&Data { controls: &constant, ..data }, &ok).contains("時間で値が変わりません"));

    assert!(with(&|s| s.knots = Knots::Automatic).contains("enable_aks"));
    assert!(with(&|s| s.knots = Knots::Count(n_times + 1)).contains("ノットの数"));
    assert!(with(&|s| s.knots = Knots::At(vec![0, 0])).contains("重複"));
    assert!(with(&|s| s.knots = Knots::At(vec![n_times])).contains("ノットの位置"));
    assert!(with(&|s| s.baseline_geo = Some(3)).contains("基準の地域"));
    let normal = Prior::Normal { loc: 0.0, scale: 1.0 };
    assert!(with(&|s| s.media.effect = vec![normal]).contains("roi"));
    assert!(with(&|s| s.media.slope = vec![normal]).contains("slope"));
    let slope = Prior::LogNormal { loc: 0.0, scale: 1.0 };
    assert!(with(&|s| s.media.slope = vec![slope]).contains("固定値"));
    assert!(with(&|s| s.media.alpha = vec![Prior::Fixed(1.0)]).contains("alpha"));
    assert!(with(&|s| s.media.alpha = vec![normal; 2]).contains("長さ"));
    assert!(with(&|s| s.xi_c = vec![normal]).contains("xi_c"));
    let flat = vec![1.0; kpi.len()];
    let flat_kpi = vec![0.0; kpi.len()];
    assert!(
        message(&Data { kpi: &flat_kpi, revenue_per_kpi: Some(&flat), ..data }, &ok)
            .contains("KPI が一定")
    );
    assert!(message(&Data { population: &[0.0, 1.0, 1.0], ..data }, &ok).contains("人口"));
    assert!(message(&Data { media: None, ..data }, &ok).contains("有料の広告"));
    let no_spend = vec![0.0; spend.len()];
    let media = Some(Channels { values: &values, frequency: &[], spend: &no_spend });
    assert!(message(&Data { media, ..data }, &ok).contains("費用の合計が 0"));
    // 売上が KPI そのものなら、revenue_per_kpi は使わない
    let doubled = vec![2.0; kpi.len()];
    let revenue = Data { kpi_is_revenue: true, revenue_per_kpi: Some(&doubled), ..data };
    assert!(Prepared::new(&revenue, &ok).unwrap().revenue_per_kpi.iter().all(|v| *v == 1.0));
}

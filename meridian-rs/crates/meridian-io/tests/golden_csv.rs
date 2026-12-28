//! CSV から作った前処理の値が、本家で同じデータから作った値に合うことを確かめる。

mod columns;
#[path = "../../meridian-core/tests/common/mod.rs"]
mod common;

use common::Case;
use meridian_core::{Knots, Prepared, Spec};
use meridian_io::{Columns, Dataset};
use ndarray::{Array1, Array2};

/// 相対誤差が 1e-10 以下。`floor` より小さい値は、`floor` に対する誤差にする
fn close(what: &str, got: &[f64], want: &[f64], floor: f64, worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{what} の長さ");
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        let e = if got == want { 0.0 } else { (got - want).abs() / want.abs().max(floor) };
        assert!(e <= 1e-10, "{what}[{i}]: {got:e} != {want:e}");
        *worst = worst.max(e);
    }
}

fn check(name: &str, data: &Dataset, spec: &Spec) {
    let mut case = Case::open(name);
    let p: Prepared = data.prepare(spec).unwrap();
    let mut worst = 0.0;
    let w = &mut worst;
    // 標準化した値は 0 の近くに分布するので、絶対誤差にする
    let (unit, relative) = (1.0, 0.0);

    close("population", &data.population, &case.floats("raw_population"), relative, w);
    close("kpi", &data.kpi, &case.floats("raw_kpi"), relative, w);
    let raw_non_media = case.floats("raw_non_media_treatments");
    close("non_media の生の値", &data.non_media.values, &raw_non_media, relative, w);
    close("controls の生の値", &data.controls.values, &case.floats("raw_controls"), relative, w);

    close("kpi_scaled", &p.kpi_scaled, &case.floats("in_kpi_scaled"), unit, w);
    close("kpi_mean", &[p.kpi_mean], &case.floats("out_kpi_mean"), relative, w);
    close("kpi_stdev", &[p.kpi_stdev], &case.floats("in_kpi_stdev"), relative, w);
    close("total_outcome", &[p.total_outcome], &case.floats("out_total_outcome"), relative, w);
    let revenue = case.floats("in_revenue_per_kpi");
    close("revenue_per_kpi", &p.revenue_per_kpi, &revenue, relative, w);
    close("controls", &p.controls.values, &case.floats("in_controls_scaled"), unit, w);
    close("controls の平均", &p.controls.means, &case.floats("out_controls_mean"), unit, w);
    let stdev = case.floats("out_controls_stdev");
    close("controls の標準偏差", &p.controls.stdevs, &stdev, relative, w);
    assert_eq!(p.non_media.is_some(), case.has("in_non_media_normalized"));
    if let Some(n) = &p.non_media {
        let want = case.floats("in_non_media_normalized");
        close("non_media", &n.scaled.values, &want, unit, w);
        close("基準の値", &n.baseline, &case.floats("in_non_media_baseline"), unit, w);
    }
    assert_eq!(p.knot_locations, case.ints("out_knot_locations"));
    close("knot_weights", &p.knot_weights, &case.floats("in_knot_weights"), unit, w);
    assert_eq!(p.baseline_geo, case.int("in_baseline_geo_idx").unwrap());

    let kinds = [
        ("media", &p.media, &data.media, "media_prior"),
        ("rf", &p.rf, &data.rf, "rf_prior"),
        ("om", &p.organic_media, &data.organic_media, "om_prior"),
        ("orf", &p.organic_rf, &data.organic_rf, "orf_prior"),
    ];
    for (kind, c, raw, prior) in kinds {
        assert_eq!(c.is_some(), case.has(&format!("raw_{kind}")), "{kind}");
        let Some(c) = c else { continue };
        close(kind, &raw.values, &case.floats(&format!("raw_{kind}")), relative, w);
        let spend = case.floats(&format!("raw_{kind}_spend"));
        close(&format!("{kind} の費用"), &raw.spend, &spend, relative, w);
        let want = case.floats(&format!("in_{kind}_scaled"));
        close(&format!("{kind} のスケーリング"), &c.scaled, &want, relative, w);
        let want = case.floats(&format!("out_{kind}_median"));
        close(&format!("{kind} の中央値"), &c.median, &want, relative, w);
        let want = case.floats(&format!("in_{kind}_frequency"));
        close(&format!("{kind} のフリークエンシー"), &c.frequency, &want, relative, w);
        if let Some(total) = &c.total {
            let want = case.floats(&format!("in_{prior}_denominator"));
            close(&format!("{kind} の分母"), total, &want, relative, w);
        }
    }

    // 事前分布は、本家と照合済みの作り方と同じ。モデルの対数密度も合う
    let reference = case.prepare();
    assert_eq!(format!("{:?}", p.priors), format!("{:?}", reference.priors));
    let model = p.model().unwrap();
    let x: Array2<f64> = case.z.get("x");
    let logp: Array1<f64> = case.z.get("logp");
    let mut ws = model.workspace();
    let mut grad = vec![0.0; model.dim()];
    for (i, x) in x.rows().into_iter().enumerate() {
        let got = model.logp_and_grad(&mut ws, x.as_slice().unwrap(), &mut grad);
        close("対数密度", &[got], &[logp[i]], relative, w);
    }
    println!("{name}: 最大の誤差 {worst:.1e}");
}

fn generated(name: &str) -> Vec<u8> {
    let path = format!("{}/../../../golden/out/{name}.csv", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| {
        panic!("{path}: {e}。golden/README.md の export_csv.py で作ってください")
    })
}

fn read(bytes: &[u8], columns: &Columns) -> Dataset {
    Dataset::parse_csv(bytes, columns).unwrap()
}

/// 行を逆の順にする
fn reversed(bytes: &[u8]) -> Vec<u8> {
    let text = std::str::from_utf8(bytes).unwrap();
    let mut lines: Vec<&str> = text.lines().collect();
    lines[1..].reverse();
    lines.join("\r\n").into_bytes()
}

#[test]
fn bundled_csv() {
    let data = Dataset::read_csv(columns::BUNDLED, &columns::bundled()).unwrap();
    assert!(data.warnings.is_empty());
    assert_eq!((data.geos.len(), data.n_times, data.dates.len()), (20, 156, 156));
    check("roi", &data, &Spec::default());
}

#[test]
fn all_types_by_geo() {
    let bytes = generated("all_geo");
    let data = read(&bytes, &columns::all_types());
    assert_eq!((data.geos.len(), data.n_times, data.dates.len()), (4, 35, 40));
    assert_eq!(data, read(&reversed(&bytes), &columns::all_types()));
    check("all_geo", &data, &Spec::default());
}

#[test]
fn all_types_national() {
    let bytes = generated("all_nat");
    let with_geo = read(&bytes, &columns::all_types());
    assert_eq!(with_geo.population, [1.0]);
    // 地域と人口の列がなくても、同じ
    let columns = Columns { geo: None, population: None, ..columns::all_types() };
    let data = read(&bytes, &columns);
    assert_eq!(data.kpi, with_geo.kpi);
    let spec = Spec { knots: Knots::Count(8), ..Spec::default() };
    check("all_nat", &data, &spec);
    check("all_nat", &with_geo, &spec);
}

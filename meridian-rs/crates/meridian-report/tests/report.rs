//! レポートの値が分析の結果と合うこと、外部を読み込まないこと、端の条件で崩れないこと。
//! `REPORT_OUT_DIR` を指定すると、作った HTML を書き出す。

use meridian_core::{
    Analysis, ChainDraws, Monitor, OptimizeOptions, Prepared, Scenario, Selection, Settings, Spec,
    SummaryOptions, sample,
};
use meridian_io::{Dataset, Series};
use meridian_report::{optimization_report, results_report};

/// 作るデータの形
#[derive(Clone, Copy)]
struct Shape {
    geos: usize,
    times: usize,
    media: usize,
    rf: usize,
    other: usize,
    revenue: bool,
}

const SMALL: Shape = Shape { geos: 3, times: 60, media: 4, rf: 0, other: 0, revenue: true };

fn dataset(shape: Shape) -> Dataset {
    let mut state = 7u64;
    let mut random = move |low: f64, high: f64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        low + (high - low) * (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let Shape { geos, times, media, rf, other, revenue } = shape;
    let cells = geos * times;
    let mut values =
        |n: usize, low: f64, high: f64| -> Vec<f64> { (0..n).map(|_| random(low, high)).collect() };
    let names = |kind: &str, n: usize| (0..n).map(|i| format!("{kind}{i}")).collect::<Vec<_>>();
    let ad = |kind: &str, n: usize, values: Vec<f64>, frequency: Vec<f64>, spend: Vec<f64>| {
        Series { names: names(kind, n), values, frequency, spend }
    };
    let plain = |kind: &str, v: Vec<f64>, n: usize| ad(kind, n, v, Vec::new(), Vec::new());
    let media_values = values(cells * media, 100.0, 1000.0);
    let media_spend = values(cells * media, 10.0, 100.0);
    let reach = values(cells * rf, 100.0, 1000.0);
    let frequency = values(cells * rf, 1.0, 5.0);
    let rf_spend = values(cells * rf, 10.0, 100.0);
    let organic = values(cells * other, 100.0, 1000.0);
    let organic_reach = values(cells * other, 100.0, 1000.0);
    let organic_frequency = values(cells * other, 1.0, 5.0);
    let non_media = values(cells * other, 0.0, 1.0);
    let controls = values(cells, -1.0, 1.0);
    let noise = values(cells, 800.0, 1200.0);
    // 施策が大きい週ほど KPI を小さくして、負の貢献が出るようにする
    let kpi = (0..cells)
        .map(|i| {
            let ads: f64 = (0..media).map(|m| media_values[i * media + m]).sum();
            let penalty = if other > 0 { non_media[i * other] * 600.0 } else { 0.0 };
            noise[i] + ads / media as f64 - penalty
        })
        .collect();
    Dataset {
        geos: names("地域", geos),
        dates: (0..times)
            .map(|i| format!("{}-{:02}-{:02}", 2021 + i / 48, i / 4 % 12 + 1, i % 4 * 7 + 1))
            .collect(),
        n_times: times,
        kpi,
        kpi_is_revenue: false,
        revenue_per_kpi: revenue.then(|| vec![3.0; cells]),
        population: (0..geos).map(|g| 1000.0 * (g + 1) as f64).collect(),
        media: ad("広告", media, media_values, Vec::new(), media_spend),
        rf: ad("動画", rf, reach, frequency, rf_spend),
        organic_media: plain("自然", organic, other),
        organic_rf: ad("投稿", other, organic_reach, organic_frequency, Vec::new()),
        non_media: plain("施策", non_media, other),
        controls: plain("統制", controls, 1),
        warnings: Vec::new(),
    }
}

fn fit(data: &Dataset, spec: &Spec) -> (Prepared, Vec<ChainDraws>) {
    let prepared = data.prepare(spec).unwrap();
    let settings = Settings {
        n_chains: 2,
        n_adapt: 100,
        n_burnin: 20,
        n_keep: 30,
        max_tree_depth: 7,
        target_accept: 0.8,
        seed: 3,
    };
    let chains = sample(&prepared.model().unwrap(), &settings, &Monitor::default()).unwrap();
    (prepared, chains)
}

/// 2つのレポートを作り、どのレポートにも求めることを確かめる
fn reports(
    name: &str,
    data: &Dataset,
    analysis: &Analysis,
    times: Option<&[usize]>,
    options: &OptimizeOptions,
) -> (String, String) {
    let settings = meridian_report::Settings { times, ..Default::default() };
    let results = results_report(data, analysis, &settings).unwrap();
    let best = analysis.optimize(options).unwrap();
    let optimization = optimization_report(data, analysis, &best, &settings).unwrap();
    for (kind, html) in [("results", &results), ("optimization", &optimization)] {
        if let Some(dir) = std::env::var_os("REPORT_OUT_DIR") {
            std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{kind}.html")), html)
                .unwrap();
        }
        for bad in ["NaN", ">inf", "-inf", "inf〜", "〜inf", "infinity"] {
            assert!(!html.contains(bad), "{name} {kind}: {bad}");
        }
        for external in
            ["http:", "https:", "//cdn", "url(", "@import", "<link", "<script", "<img", "<iframe"]
        {
            assert!(!html.contains(external), "{name} {kind}: {external}");
        }
        assert!(!html.contains(" src=") && !html.contains(" href="), "{name} {kind}");
        for tag in ["section", "svg", "table", "div", "figure", "details"] {
            let open = html.matches(&format!("<{tag} ")).count()
                + html.matches(&format!("<{tag}>")).count();
            assert_eq!(open, html.matches(&format!("</{tag}>")).count(), "{name} {kind} {tag}");
        }
    }
    (results, optimization)
}

/// 表の本体。`[行][列]`
fn table(html: &str, id: &str) -> Vec<Vec<String>> {
    let start = html.find(&format!("id=\"{id}\"")).unwrap_or_else(|| panic!("表 {id}"));
    let body = &html[start..start + html[start..].find("</table>").unwrap()];
    let body = &body[body.find("<tbody>").unwrap()..];
    body.split("<tr>")
        .skip(1)
        .map(|row| {
            row.split("</t")
                .filter_map(|cell| {
                    let open = cell.rfind("<th").into_iter().chain(cell.rfind("<td")).max()?;
                    let text = &cell[open..];
                    Some(text[text.find('>')? + 1..].to_string())
                })
                .collect()
        })
        .collect()
}

/// 表の数が、表示の桁の丸めの範囲で `value` と合うか
fn same(cell: &str, value: f64) {
    if !value.is_finite() {
        assert_eq!(cell, "—");
        return;
    }
    let text: String = cell.chars().filter(|c| !"¥,%+ 回".contains(*c)).collect();
    let shown: f64 = text.parse().unwrap_or_else(|_| panic!("数でない: {cell} ({value})"));
    let decimals = text.split_once('.').map_or(0, |(_, f)| f.len());
    let tolerance = 0.5 * 10f64.powi(-(decimals as i32)) + 1e-9 * value.abs();
    assert!((shown - value).abs() <= tolerance, "{cell} != {value}");
}

#[test]
fn values_match_analysis() {
    let data = dataset(Shape { rf: 1, other: 1, ..SMALL });
    let (prepared, chains) = fit(&data, &Spec::default());
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let times: Vec<usize> = (4..56).collect();
    let sel = Selection { times: Some(&times), ..Selection::default() };
    let options = OptimizeOptions { selection: sel, ..OptimizeOptions::default() };
    let (results, optimization) = reports("values", &data, &analysis, Some(&times), &options);

    let paid = analysis.summary(&sel, &SummaryOptions::default()).unwrap();
    let rows = table(&results, "t-roi");
    assert_eq!(rows.len(), 5);
    for (c, row) in rows.iter().enumerate() {
        assert_eq!(row[0], data.paid_channels()[c]);
        same(&row[1], paid.spend[c]);
        for (at, stats) in [(2, paid.roi[c]), (5, paid.mroi[c])] {
            same(&row[at], stats.mean);
            same(&row[at + 1], stats.low);
            same(&row[at + 2], stats.high);
        }
        same(&row[8], paid.cpik[c].median);
        same(&row[11], paid.effectiveness[c].mean * 1000.0);
    }

    let all = SummaryOptions { non_paid: true, ..SummaryOptions::default() };
    let total = analysis.summary(&sel, &all).unwrap();
    let names = data.channels();
    let rows = table(&results, "t-contribution");
    assert_eq!(rows.len(), names.len() + 1);
    let base = analysis.baseline_summary(&sel, 0.9).unwrap();
    same(&rows[0][1], base.outcome[0].mean);
    same(&rows[0][4], base.pct_of_contribution[0].mean);
    for row in &rows[1..] {
        let c = names.iter().position(|n| *n == row[0]).unwrap();
        same(&row[1], total.incremental[c].mean);
        same(&row[2], total.incremental[c].low);
        same(&row[4], total.pct_of_contribution[c].mean);
    }
    // 時間ごとの貢献の合計は、期間全体の貢献と同じ
    let rows = table(&results, "t-time");
    for c in 0..names.len() {
        let sum: f64 =
            rows.iter().map(|r| r[c + 2].replace(['¥', ','], "").parse::<f64>().unwrap()).sum();
        let expected = total.incremental[c].mean;
        assert!((sum - expected).abs() <= rows.len() as f64 * 0.5 + 1e-6 * expected.abs());
    }

    let accuracy = analysis.accuracy(&sel).unwrap();
    same(&table(&results, "t-fit")[0][1], accuracy.national.r_squared);
    same(&table(&results, "t-fit")[1][2], accuracy.geo.unwrap().mape * 100.0);

    let best = analysis.optimize(&options).unwrap();
    let summary = table(&optimization, "t-summary");
    for (column, a) in [(1, &best.nonoptimized), (2, &best.optimized)] {
        same(&summary[0][column], a.budget);
        same(&summary[1][column], a.total_roi);
        same(&summary[2][column], a.total_incremental);
    }
    for row in table(&optimization, "t-allocation") {
        let c = data.paid_channels().iter().position(|n| *n == row[0]).unwrap();
        same(&row[1], best.nonoptimized.spend[c]);
        same(&row[2], best.nonoptimized.pct_of_spend[c] * 100.0);
        same(&row[3], best.optimized.spend[c]);
        same(&row[6], best.nonoptimized.incremental[c].mean);
        same(&row[7], best.optimized.incremental[c].mean);
        same(&row[8], best.optimized.roi[c].mean);
        same(&row[10], best.optimized.roi[c].high);
    }
    assert!(results.contains("収束の目安") && optimization.contains("条件と結果"));
}

#[test]
fn channel_counts_and_national() {
    for (name, shape) in [
        ("one", Shape { media: 1, ..SMALL }),
        ("national", Shape { geos: 1, ..SMALL }),
        ("fifteen", Shape { media: 9, rf: 3, other: 1, ..SMALL }),
        ("short", Shape { times: 12, rf: 1, ..SMALL }),
    ] {
        let mut data = dataset(shape);
        if name == "fifteen" {
            for (i, n) in data.media.names.iter_mut().enumerate() {
                *n = format!(
                    "とても長い名前の広告チャネル、地域の新聞の折り込みと駅前の看板その{i}"
                );
            }
            data.rf.names[0] = "VeryLongChannelNameWithoutAnySpacesOrBreaksAtAll".into();
        }
        let (prepared, chains) = fit(&data, &Spec::default());
        let analysis = Analysis::new(&prepared, &chains).unwrap();
        let (results, _) = reports(name, &data, &analysis, None, &OptimizeOptions::default());
        assert_eq!(table(&results, "t-roi").len(), data.paid_channels().len());
        assert_eq!(table(&results, "t-rank").len(), data.channels().len());
        assert_eq!(results.contains("その他("), data.channels().len() > 8, "{name}");
    }
}

#[test]
fn names_are_escaped() {
    let mut data = dataset(SMALL);
    let hostile = "<script>alert(1)</script>";
    data.media.names[0] = hostile.into();
    data.media.names[1] = "\"'><img onerror=x>&amp;".into();
    let (prepared, chains) = fit(&data, &Spec::default());
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let settings = meridian_report::Settings {
        title: Some("</title><script>t</script>"),
        currency: "<b>",
        kpi_name: "<i>",
        times: None,
    };
    let best = analysis.optimize(&OptimizeOptions::default()).unwrap();
    for html in [
        results_report(&data, &analysis, &settings).unwrap(),
        optimization_report(&data, &analysis, &best, &settings).unwrap(),
    ] {
        for raw in ["<script", "<img", "<b>", "<i>t"] {
            assert!(!html.contains(raw), "{raw}");
        }
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("&quot;&#39;&gt;&lt;img onerror=x&gt;&amp;amp;"));
    }
}

#[test]
fn kpi_without_revenue() {
    let data = dataset(Shape { revenue: false, rf: 1, ..SMALL });
    let (prepared, chains) = fit(&data, &Spec::default());
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let options =
        OptimizeOptions { scenario: Scenario::TargetRoi(0.01), ..OptimizeOptions::default() };
    let (results, optimization) = reports("kpi", &data, &analysis, None, &options);
    for html in [&results, &optimization] {
        assert!(html.contains("CPIK"));
        for word in ["ROI", "増分の売上", "(売上)"] {
            let at = html.find(word).map(|i| html[i..].chars().take(60).collect::<String>());
            assert_eq!(at, None, "{word}");
        }
    }
    let sel = Selection { kpi: true, ..Selection::default() };
    let paid = analysis.summary(&sel, &SummaryOptions::default()).unwrap();
    let rows = table(&results, "t-roi");
    same(&rows[0][2], paid.cpik[0].median);
    same(&rows[0][5], paid.mcpik[0].median);
    let best = analysis.optimize(&options).unwrap();
    same(&table(&optimization, "t-summary")[1][2], best.optimized.total_cpik);
}

/// 選んだ期間に費用がないチャネル、負の貢献、収束していないサンプル、値がないサンプル
#[test]
fn broken_values() {
    let shape = Shape { rf: 1, other: 1, ..SMALL };
    let mut data = dataset(shape);
    let n = data.media.names.len();
    for i in 0..data.kpi.len() {
        if i % shape.times >= 40 {
            data.media.spend[i * n + 1] = 0.0;
            data.media.values[i * n + 1] = 0.0;
        }
    }
    let (prepared, mut chains) = fit(&data, &Spec::default());
    let times: Vec<usize> = (48..60).collect();
    let sel = Selection { times: Some(&times), ..Selection::default() };
    let options = OptimizeOptions { selection: sel, ..OptimizeOptions::default() };
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let (results, _) = reports("zero", &data, &analysis, Some(&times), &options);
    assert!(results.contains("この期間の費用がないため"));
    let row = &table(&results, "t-roi")[1];
    assert_eq!((row[1].as_str(), row[2].as_str()), ("¥0", "—"));

    // 2本目のチェーンをずらすと、R-hat が大きくなる
    let shifted: Vec<f64> = chains[1].values.iter().map(|v| v + 0.5).collect();
    let original = std::mem::replace(&mut chains[1].values, shifted);
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let (results, _) = reports("diverged", &data, &analysis, None, &OptimizeOptions::default());
    assert!(results.contains("この結果は信用しないでください"));

    for (name, value) in [("nan", f64::NAN), ("infinite", f64::INFINITY)] {
        chains[1].values = original.iter().map(|_| value).collect();
        let analysis = Analysis::new(&prepared, &chains).unwrap();
        let settings = meridian_report::Settings::default();
        let results = results_report(&data, &analysis, &settings).unwrap();
        let best = analysis.optimize(&OptimizeOptions::default()).unwrap();
        let optimization = optimization_report(&data, &analysis, &best, &settings).unwrap();
        for html in [&results, &optimization] {
            for bad in ["NaN", ">inf", "-inf", "inf〜", "〜inf"] {
                assert!(!html.contains(bad), "{name}: {bad}");
            }
        }
    }
}

#[test]
fn full_funnel() {
    let mut second = dataset(Shape { other: 1, ..SMALL });
    second.organic_media.names[0] = "指名検索".into();
    let mut spec = Spec::default();
    spec.organic_media.hill = vec![false];
    // 1段目は、先頭の2つの広告 → 指名検索の量
    let mut first = dataset(SMALL);
    let pick = |v: &[f64]| -> Vec<f64> {
        v.as_chunks::<4>().0.iter().flat_map(|r| r[..2].to_vec()).collect()
    };
    first.media = Series {
        names: second.media.names[..2].to_vec(),
        values: pick(&second.media.values),
        frequency: Vec::new(),
        spend: pick(&second.media.spend),
    };
    first.kpi = second.organic_media.values.clone();
    first.revenue_per_kpi = None;
    let (first_prepared, first_chains) = fit(&first, &Spec::default());
    let (prepared, chains) = fit(&second, &spec);
    let upstream = Analysis::new(&first_prepared, &first_chains).unwrap();
    let analysis = Analysis::new(&prepared, &chains).unwrap();
    let analysis = analysis.with_mediator(&upstream, 4, &[0, 1]).unwrap();
    let (results, _) = reports("funnel", &second, &analysis, None, &OptimizeOptions::default());
    assert!(results.contains("「指名検索」を経由した分を含みます"));
    let rows = table(&results, "t-contribution");
    assert!(rows.iter().all(|r| r[0] != "指名検索" && r[4] == "—" || r[0] == "ベースライン"));
}

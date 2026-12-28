//! CSV から推定し、2つのレポートを書き出す。引数は CSV と出力先のディレクトリ。
//! 省くと、付属のデータと、一時ディレクトリを使う。列は、付属データと全種類入りの CSV の形。

use std::{error::Error, path::PathBuf, time::Instant};

use meridian_core::{Monitor, OptimizeOptions, Settings, Spec, sample};
use meridian_io::{Columns, Dataset, OrganicColumns, OrganicRfColumns, PaidColumns, RfColumns};
use meridian_report::{optimization_report, results_report};

fn columns(all_types: bool) -> Columns {
    let paid = |name: String| PaidColumns {
        impressions: format!("{name}_impression"),
        spend: format!("{name}_spend"),
        name,
    };
    let mut columns = Columns {
        geo: Some("geo".into()),
        time: "time".into(),
        kpi: "conversions".into(),
        revenue_per_kpi: Some("revenue_per_conversion".into()),
        population: Some("population".into()),
        media: (0..4).map(|i| paid(format!("Channel{i}"))).collect(),
        controls: vec![
            "competitor_activity_score_control".into(),
            "sentiment_score_control".into(),
        ],
        ..Columns::default()
    };
    if all_types {
        columns.rf = ["rf0", "rf1"]
            .map(|n| RfColumns {
                name: n.into(),
                reach: format!("{n}_reach"),
                frequency: format!("{n}_frequency"),
                spend: format!("{n}_spend"),
            })
            .into();
        columns.organic_media = ["organic0", "organic1"]
            .map(|n| OrganicColumns { name: n.into(), impressions: n.into() })
            .into();
        columns.organic_rf = vec![OrganicRfColumns {
            name: "orf0".into(),
            reach: "orf0_reach".into(),
            frequency: "orf0_frequency".into(),
        }];
        columns.non_media = vec!["price".into(), "promo".into()];
    }
    columns
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let csv = args.next().unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../golden/data/geo_media.csv").into()
    });
    let out = args.next().unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&out)?;
    let header = std::fs::read_to_string(&csv)?.lines().next().unwrap_or("").to_string();

    let data = Dataset::read_csv(&csv, &columns(header.contains("rf0_reach")))?;
    let prepared = data.prepare(&Spec::default())?;
    let settings = Settings {
        n_chains: 4,
        n_adapt: 1000,
        n_burnin: 500,
        n_keep: 1000,
        max_tree_depth: 10,
        target_accept: 0.85,
        seed: 0,
    };
    let chains = sample(&prepared.model()?, &settings, &Monitor::default())?;
    let analysis = meridian_core::Analysis::new(&prepared, &chains)?;

    let display = meridian_report::Settings { kpi_name: "成約数", ..Default::default() };
    let write = |name: &str, time: Instant, html: String| -> std::io::Result<()> {
        let path = out.join(name);
        println!(
            "{}: {:.2} 秒、{} バイト",
            path.display(),
            time.elapsed().as_secs_f64(),
            html.len()
        );
        std::fs::write(path, html)
    };
    let time = Instant::now();
    write("results.html", time, results_report(&data, &analysis, &display)?)?;
    let time = Instant::now();
    let best = analysis.optimize(&OptimizeOptions::default())?;
    write("optimization.html", time, optimization_report(&data, &analysis, &best, &display)?)?;
    Ok(())
}

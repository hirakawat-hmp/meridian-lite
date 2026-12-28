//! CSV から推定し、予算を最適化して、モデルを保存する。
//! 引数は CSV と保存先。省くと、付属のデータと、一時ディレクトリを使う。

use std::{error::Error, path::PathBuf, time::Instant};

use meridian_core::{Monitor, OptimizeOptions, Settings, Spec, sample};
use meridian_io::{Columns, Dataset, FittedModel, PaidColumns};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let csv = args.next().unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../golden/data/geo_media.csv").into()
    });
    let out = args.next().unwrap_or_else(|| std::env::temp_dir().join("meridian-model.bin"));
    let mut time = Instant::now();
    let mut lap = |what: &str| {
        println!("{what}: {:.2} 秒", time.elapsed().as_secs_f64());
        time = Instant::now();
    };

    let columns = Columns {
        geo: Some("geo".into()),
        time: "time".into(),
        kpi: "conversions".into(),
        revenue_per_kpi: Some("revenue_per_conversion".into()),
        population: Some("population".into()),
        media: (0..4)
            .map(|i| PaidColumns {
                name: format!("Channel{i}"),
                impressions: format!("Channel{i}_impression"),
                spend: format!("Channel{i}_spend"),
            })
            .collect(),
        controls: vec![
            "competitor_activity_score_control".into(),
            "sentiment_score_control".into(),
        ],
        ..Columns::default()
    };
    let data = Dataset::read_csv(&csv, &columns)?;
    data.warnings.iter().for_each(|w| println!("注意: {w}"));
    let spec = Spec::default();
    let model = data.prepare(&spec)?.model()?;
    lap("読み込みと前処理");

    let settings = Settings {
        n_chains: 4,
        n_adapt: 1000,
        n_burnin: 500,
        n_keep: 1000,
        max_tree_depth: 10,
        target_accept: 0.85,
        seed: 0,
    };
    let chains = sample(&model, &settings, &Monitor::default())?;
    let fitted = FittedModel::new(data, spec, chains)?;
    lap("推定");

    let best = fitted.analysis()?.optimize(&OptimizeOptions::default())?.optimized;
    for (name, spend) in fitted.data().paid_channels().iter().zip(&best.spend) {
        println!("  {name}: {spend:.0}");
    }
    println!("  ROI: {:.3}", best.total_roi);
    lap("分析と予算最適化");

    fitted.save(&out)?;
    lap("保存");
    let loaded = FittedModel::load(&out)?;
    lap("読み直し");
    let again = loaded.analysis()?.optimize(&OptimizeOptions::default())?.optimized;
    assert_eq!(again.spend, best.spend);
    lap("読み直し後の分析と予算最適化");
    println!("{}: {} バイト", out.display(), std::fs::metadata(&out)?.len());
    Ok(())
}

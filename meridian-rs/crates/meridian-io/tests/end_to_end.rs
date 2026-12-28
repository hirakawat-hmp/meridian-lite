//! CSV から推定、分析、予算最適化、保存、読み直しまでを通す。

mod columns;

use meridian_core::{
    Analysis, ChainDraws, Monitor, OptimizeOptions, Prior, Selection, Settings, Spec,
    SummaryOptions, sample,
};
use meridian_io::{Columns, Dataset, FittedModel, OrganicColumns, funnel_links, per_channel};

/// 付属の CSV の、先頭の5地域と40週
fn small() -> Vec<u8> {
    let text = std::fs::read_to_string(columns::BUNDLED).unwrap();
    let mut lines = text.lines();
    let mut out = vec![lines.next().unwrap()];
    out.extend(lines.collect::<Vec<_>>().chunks(156).take(5).flat_map(|geo| &geo[..40]));
    out.join("\n").into_bytes()
}

fn fit(data: Dataset, spec: Spec) -> FittedModel {
    let model = data.prepare(&spec).unwrap().model().unwrap();
    let settings = Settings {
        n_chains: 2,
        n_adapt: 100,
        n_burnin: 20,
        n_keep: 30,
        max_tree_depth: 8,
        target_accept: 0.8,
        seed: 1,
    };
    let chains = sample(&model, &settings, &Monitor::default()).unwrap();
    FittedModel::new(data, spec, chains).unwrap()
}

/// 分析と予算最適化の結果。`Debug` の出力は、f64 の値を1ビットまで区別する
fn results(model: &FittedModel, analysis: &Analysis) -> String {
    let data = model.data();
    let geos = data.geo_indices(&["Geo10", "Geo0"]).unwrap();
    let times = data.times_between("2021-03-01", "2021-06-30").unwrap();
    let selection = Selection { geos: Some(&geos), times: Some(&times), ..Selection::default() };
    let paid = data.paid_channels();
    let upper = per_channel(&paid, 0.3, &[("Channel1", 0.5)]).unwrap();
    let options =
        OptimizeOptions { selection, spend_constraint_upper: &upper, ..OptimizeOptions::default() };
    format!(
        "{:?}\n{:?}\n{:?}",
        analysis.summary(&selection, &SummaryOptions::default()).unwrap(),
        analysis.accuracy(&Selection::default()).unwrap(),
        analysis.optimize(&options).unwrap(),
    )
}

fn bits(chains: &[ChainDraws]) -> Vec<u64> {
    chains.iter().flat_map(|c| c.values.iter().chain(&c.logp).map(|v| v.to_bits())).collect()
}

fn reload(model: &FittedModel, name: &str) -> FittedModel {
    let path = std::env::temp_dir().join(format!("meridian-io-{}-{name}", std::process::id()));
    model.save(&path).unwrap();
    let loaded = FittedModel::load(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(loaded.data(), model.data());
    assert_eq!(bits(loaded.chains()), bits(model.chains()));
    loaded
}

#[test]
fn csv_to_optimization_and_back() {
    let data = Dataset::parse_csv(&small(), &columns::bundled()).unwrap();
    assert_eq!(data.geos, ["Geo0", "Geo1", "Geo10", "Geo11", "Geo12"]);
    let mut spec = Spec::default();
    let roi = Prior::LogNormal { loc: 0.2, scale: 0.9 };
    let narrow = Prior::LogNormal { loc: 0.0, scale: 0.5 };
    spec.media.effect = per_channel(&data.media.names, roi, &[("Channel2", narrow)]).unwrap();
    let model = fit(data, spec);
    let before = results(&model, &model.analysis().unwrap());
    let loaded = reload(&model, "single");
    assert_eq!(before, results(&loaded, &loaded.analysis().unwrap()));
}

#[test]
fn full_funnel_by_name() {
    let bytes = small();
    // 1段目は、認知の広告 → 指名検索の量。2段目は、指名検索を Hill のないオーガニックにする
    let first = Columns {
        kpi: "Channel3_impression".into(),
        revenue_per_kpi: None,
        media: vec![columns::paid("Channel2"), columns::paid("Channel0")],
        ..columns::bundled()
    };
    let second = Columns {
        media: (0..3).map(|i| columns::paid(&format!("Channel{i}"))).collect(),
        organic_media: vec![OrganicColumns {
            name: "search".into(),
            impressions: "Channel3_impression".into(),
        }],
        ..columns::bundled()
    };
    let first = fit(Dataset::parse_csv(&bytes, &first).unwrap(), Spec::default());
    let data = Dataset::parse_csv(&bytes, &second).unwrap();
    let mut spec = Spec::default();
    spec.organic_media.hill =
        per_channel(&data.organic_media.names, true, &[("search", false)]).unwrap();
    let second = fit(data, spec);

    let combined = |first: &FittedModel, second: &FittedModel| {
        let (mediator, links) = funnel_links(first.data(), second.data(), "search").unwrap();
        assert_eq!((mediator, &links), (3, &vec![2, 0]));
        let upstream = first.analysis().unwrap();
        let analysis = second.analysis().unwrap().with_mediator(&upstream, mediator, &links);
        results(second, &analysis.unwrap())
    };
    let before = combined(&first, &second);
    let loaded = (reload(&first, "first"), reload(&second, "second"));
    assert_eq!(before, combined(&loaded.0, &loaded.1));
    assert_ne!(before, results(&second, &second.analysis().unwrap()));
}

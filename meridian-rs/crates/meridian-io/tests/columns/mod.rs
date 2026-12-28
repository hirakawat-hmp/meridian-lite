//! 付属の CSV と、`golden/export_csv.py` の CSV の列の対応。

use meridian_io::{Columns, OrganicColumns, OrganicRfColumns, PaidColumns, RfColumns};

#[allow(dead_code)]
pub const BUNDLED: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../../golden/data/geo_media.csv");

#[allow(dead_code)]
pub fn paid(name: &str) -> PaidColumns {
    PaidColumns {
        name: name.into(),
        impressions: format!("{name}_impression"),
        spend: format!("{name}_spend"),
    }
}

/// 付属の CSV の列
pub fn bundled() -> Columns {
    Columns {
        geo: Some("geo".into()),
        time: "time".into(),
        kpi: "conversions".into(),
        revenue_per_kpi: Some("revenue_per_conversion".into()),
        population: Some("population".into()),
        media: (0..4).map(|i| paid(&format!("Channel{i}"))).collect(),
        controls: vec![
            "competitor_activity_score_control".into(),
            "sentiment_score_control".into(),
        ],
        ..Columns::default()
    }
}

/// 全種類入りの CSV の列
#[allow(dead_code)]
pub fn all_types() -> Columns {
    let rf = |name: &str| RfColumns {
        name: name.into(),
        reach: format!("{name}_reach"),
        frequency: format!("{name}_frequency"),
        spend: format!("{name}_spend"),
    };
    Columns {
        rf: vec![rf("rf0"), rf("rf1")],
        organic_media: ["organic0", "organic1"]
            .map(|n| OrganicColumns { name: n.into(), impressions: n.into() })
            .into(),
        organic_rf: vec![OrganicRfColumns {
            name: "orf0".into(),
            reach: "orf0_reach".into(),
            frequency: "orf0_frequency".into(),
        }],
        non_media: vec!["price".into(), "promo".into()],
        ..bundled()
    }
}

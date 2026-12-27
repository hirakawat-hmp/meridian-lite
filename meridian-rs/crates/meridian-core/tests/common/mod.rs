//! 本家から書き出した正解データを読む。

use std::fs::File;

use ndarray::{Array, Dimension, OwnedRepr};
use ndarray_npy::{NpzReader, ReadableElement};

pub struct Golden(NpzReader<File>);

impl Golden {
    pub fn open(name: &str) -> Self {
        let path = format!("{}/../../../golden/out/{name}.npz", env!("CARGO_MANIFEST_DIR"));
        let file = File::open(&path)
            .unwrap_or_else(|e| panic!("{path}: {e}。golden/README.md の手順で作ってください"));
        Self(NpzReader::new(file).unwrap())
    }

    pub fn names(&mut self) -> Vec<String> {
        let names = self.0.names().unwrap();
        names.into_iter().map(|n| n.trim_end_matches(".npy").to_owned()).collect()
    }

    pub fn get<T: ReadableElement + Clone, D: Dimension>(&mut self, key: &str) -> Array<T, D> {
        self.0
            .by_name::<OwnedRepr<T>, D>(key)
            .unwrap_or_else(|e| panic!("{key}: {e}"))
            .as_standard_layout()
            .into_owned()
    }
}

/// 地域別と全国のモデルで確かめるケース
#[allow(dead_code)]
pub const TYPE_CASES: [&str; 10] = [
    "all",
    "rf",
    "organic",
    "organic_rf",
    "non_media",
    "linear",
    "rf_only",
    "mixed",
    "mixed2",
    "large",
];

/// 正解データの名前をすべて並べる
#[allow(dead_code)]
pub fn cases() -> Vec<String> {
    let mut names: Vec<String> =
        ["roi", "coef", "roi_small", "coef_small"].map(String::from).into();
    for case in TYPE_CASES {
        if case == "large" {
            names.push(case.into());
        } else {
            names.extend([format!("{case}_geo"), format!("{case}_nat")]);
        }
    }
    names
}

/// 広告の種類。(入力の名前, パラメータの接尾辞)。並びは本家と同じ
#[allow(dead_code)]
pub const KINDS: [(&str, &str); 4] = [("media", "m"), ("rf", "rf"), ("om", "om"), ("orf", "orf")];

/// 正解データから、1種類分の入力を作る。その種類がなければ `None`。
#[allow(dead_code)]
pub fn media(z: &mut Golden, kind: &str) -> Option<meridian_core::Media> {
    use meridian_core::Media;
    use ndarray::{Array0, Array1, Array2, Array3};

    if !z.names().iter().any(|n| *n == format!("in_{kind}_scaled")) {
        return None;
    }
    let values: Array3<f64> = z.get(&format!("in_{kind}_scaled"));
    let kpi: Array2<f64> = z.get("in_kpi_scaled");
    let max_lag: Array0<i64> = z.get("in_max_lag");
    let max_lag = max_lag.into_scalar() as usize;
    // 既存の4種類の正解データには、Hill の指定がない
    let hill: Vec<bool> = if z.names().iter().any(|n| *n == format!("in_{kind}_hill")) {
        z.get::<bool, ndarray::Ix1>(&format!("in_{kind}_hill")).to_vec()
    } else {
        Array1::from_elem(values.dim().2, true).to_vec()
    };
    let (shape, n_times) = (values.dim().into(), kpi.dim().1);
    let values = values.as_slice().unwrap();
    Some(if kind == "rf" || kind == "orf" {
        let frequency: Array3<f64> = z.get(&format!("in_{kind}_frequency"));
        let frequency = frequency.as_slice().unwrap();
        Media::reach_frequency(values, frequency, &hill, shape, n_times, max_lag).unwrap()
    } else {
        Media::new(values, shape, n_times, max_lag).unwrap().with_saturation(&hill).unwrap()
    })
}

/// 正解データと同じ、既定の事前分布のモデル
#[allow(dead_code)]
pub fn build_model(z: &mut Golden) -> meridian_core::Model {
    use meridian_core::{Inputs, Model, NonMedia, Prior, Priors, Treatment};
    use ndarray::{Array0, Array1, Array2, Array3};

    let names: Vec<String> = z.names();
    let has = |name: &str| names.iter().any(|n| n == name);
    let kpi: Array2<f64> = z.get("in_kpi_scaled");
    let weights: Array2<f64> = z.get("in_knot_weights");
    let baseline: Array0<i64> = z.get("in_baseline_geo_idx");
    let (n_geos, n_times) = kpi.dim();
    let controls: Array3<f64> = if has("in_controls_scaled") {
        z.get("in_controls_scaled")
    } else {
        Array3::zeros((n_geos, n_times, 0))
    };
    let n_controls = controls.dim().2;
    let normal = Prior::Normal { loc: 0.0, scale: 5.0 };
    let half = |scale| Prior::HalfNormal { scale };
    // 全国モデルでは、地域差の幅は 0 に固定される
    let spread = |scale| if n_geos == 1 { Prior::Fixed(0.0) } else { half(scale) };

    let outcome: Option<Array2<f64>> = has("in_revenue_per_kpi").then(|| {
        let population: Array1<f64> = z.get("in_population");
        let revenue: Array2<f64> = z.get("in_revenue_per_kpi");
        let stdev: Array0<f64> = z.get("in_kpi_stdev");
        revenue * population.insert_axis(ndarray::Axis(1)) * stdev.into_scalar()
    });
    // revenue_per_kpi がなければ 1 とする
    let outcome = outcome.unwrap_or_else(|| {
        let population: Array1<f64> = z.get("in_population");
        let stdev: Array0<f64> = z.get("in_kpi_stdev");
        let stdev = stdev.into_scalar();
        Array2::from_shape_fn((n_geos, n_times), |(g, _)| population[g] * stdev)
    });

    let totals: Vec<Option<Array1<f64>>> = KINDS
        .iter()
        .map(|(kind, _)| {
            let name = format!("in_{kind}_prior_denominator");
            has(&name).then(|| z.get(&name))
        })
        .collect();
    let mut treatments = Vec::new();
    for ((kind, suffix), total) in KINDS.iter().zip(&totals) {
        let Some(media) = media(z, kind) else { continue };
        let n = media.dims()[2];
        let rf = media.is_reach_frequency();
        let effect = if has(&format!("latent_roi_{suffix}")) {
            // 古い正解データは、既定の値
            let name = format!("in_{kind}_roi_prior");
            let [loc, scale] = if has(&name) {
                let v: Array1<f64> = z.get(&name);
                [v[0], v[1]]
            } else {
                [0.2, 0.9]
            };
            Prior::LogNormal { loc, scale }
        } else if has(&format!("latent_contribution_{suffix}")) {
            Prior::Beta { a: 1.0, b: 99.0 }
        } else {
            half(5.0)
        };
        let (ec, slope) = if rf {
            (
                Prior::ShiftedLogNormal { loc: 0.7, scale: 0.4, shift: 0.1 },
                Prior::LogNormal { loc: 0.7, scale: 0.4 },
            )
        } else {
            (
                Prior::TruncatedNormal { loc: 0.8, scale: 0.8, low: 0.1, high: 10.0 },
                Prior::Fixed(1.0),
            )
        };
        treatments.push(Treatment {
            media,
            total: total.as_ref().map(|t| t.as_slice().unwrap()),
            alpha: vec![Prior::Uniform { low: 0.0, high: 1.0 }; n],
            ec: vec![ec; n],
            eta: vec![spread(1.0); n],
            slope: vec![slope; n],
            effect: vec![effect; n],
        });
    }

    let non_media: Option<(Array3<f64>, Array1<f64>, f64)> =
        has("in_non_media_normalized").then(|| {
            let total: Array0<f64> = z.get("in_total_outcome");
            (z.get("in_non_media_normalized"), z.get("in_non_media_baseline"), total.into_scalar())
        });
    let by_contribution = has("latent_contribution_n");
    let non_media = non_media.as_ref().map(|(values, baseline, total)| {
        let n = values.dim().2;
        let effect = if by_contribution {
            Prior::TruncatedNormal { loc: 0.0, scale: 0.1, low: -1.0, high: 1.0 }
        } else {
            normal
        };
        NonMedia {
            values: values.as_slice().unwrap(),
            contribution: by_contribution.then(|| (baseline.as_slice().unwrap(), *total)),
            effect: vec![effect; n],
            xi: vec![spread(5.0); n],
        }
    });

    Model::new(Inputs {
        kpi: kpi.as_slice().unwrap(),
        treatments,
        controls: controls.as_slice().unwrap(),
        non_media,
        knot_weights: weights.as_slice().unwrap(),
        baseline_geo: baseline.into_scalar() as usize,
        outcome_per_kpi: Some(outcome.as_slice().unwrap()),
        priors: Priors {
            knots: vec![normal; weights.dim().0],
            sigma: half(5.0),
            tau: vec![normal; n_geos - 1],
            gamma: vec![normal; n_controls],
            xi: vec![spread(5.0); n_controls],
        },
    })
    .unwrap()
}

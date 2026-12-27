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

/// 正解データと同じ、既定の事前分布のモデル
#[allow(dead_code)]
pub fn build_model(z: &mut Golden) -> meridian_core::Model {
    use meridian_core::{Inputs, Media, Model, Prior, Priors, Roi};
    use ndarray::{Array0, Array1, Array2, Array3};

    let media: Array3<f64> = z.get("in_media_scaled");
    let kpi: Array2<f64> = z.get("in_kpi_scaled");
    let controls: Array3<f64> = z.get("in_controls_scaled");
    let weights: Array2<f64> = z.get("in_knot_weights");
    let baseline: Array0<i64> = z.get("in_baseline_geo_idx");
    let max_lag: Array0<i64> = z.get("in_max_lag");
    let names: Vec<String> = z.names();
    let is_roi = names.iter().any(|n| n == "latent_roi_m");
    let (n_geos, n_times) = kpi.dim();
    let (n_channels, n_controls) = (media.dim().2, controls.dim().2);
    let roi: Option<(Array1<f64>, Array2<f64>)> = is_roi.then(|| {
        let population: Array1<f64> = z.get("in_population");
        let revenue: Array2<f64> = z.get("in_revenue_per_kpi");
        let stdev: Array0<f64> = z.get("in_kpi_stdev");
        let outcome = revenue * population.insert_axis(ndarray::Axis(1)) * stdev.into_scalar();
        (z.get("in_media_prior_denominator"), outcome)
    });
    let normal = Prior::Normal { loc: 0.0, scale: 5.0 };
    let half = |scale| Prior::HalfNormal { scale };
    Model::new(Inputs {
        kpi: kpi.as_slice().unwrap(),
        media: Media::new(
            media.as_slice().unwrap(),
            media.dim().into(),
            n_times,
            max_lag.into_scalar() as usize,
        )
        .unwrap(),
        controls: controls.as_slice().unwrap(),
        knot_weights: weights.as_slice().unwrap(),
        baseline_geo: baseline.into_scalar() as usize,
        roi: roi.as_ref().map(|(cost, outcome)| Roi {
            cost: cost.as_slice().unwrap(),
            outcome_per_kpi: outcome.as_slice().unwrap(),
        }),
        priors: Priors {
            knots: vec![normal; weights.dim().0],
            sigma: half(5.0),
            tau: vec![normal; n_geos - 1],
            alpha: vec![Prior::Uniform { low: 0.0, high: 1.0 }; n_channels],
            ec: vec![
                Prior::TruncatedNormal { loc: 0.8, scale: 0.8, low: 0.1, high: 10.0 };
                n_channels
            ],
            eta: vec![half(1.0); n_channels],
            slope: vec![Prior::Fixed(1.0); n_channels],
            effect: vec![
                if is_roi { Prior::LogNormal { loc: 0.2, scale: 0.9 } } else { half(5.0) };
                n_channels
            ],
            gamma: vec![normal; n_controls],
            xi: vec![half(5.0); n_controls],
        },
    })
    .unwrap()
}

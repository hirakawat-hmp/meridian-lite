//! 本家から書き出した正解データを読む。

use std::fs::File;

use meridian_core::{Baseline, ChannelSpec, Channels, Data, Knots, Prepared, Prior, Spec};
use ndarray::{Array, Array0, Array2, Dimension, IxDyn, OwnedRepr};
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
    use ndarray::{Array1, Array3};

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
    use ndarray::{Array1, Array3};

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

/// 前処理の端の条件。`golden/export.py` の `prep_` で始まるケース
#[allow(dead_code)]
pub const PREP: [&str; 11] = [
    "skew",
    "knot1",
    "knot_list",
    "knot_count",
    "total",
    "total_nat",
    "revenue",
    "by_channel",
    "same_control",
    "custom",
    "custom_kpi",
];

/// 正解データの1ケース
#[allow(dead_code)]
pub struct Case {
    pub z: Golden,
    pub keys: Vec<String>,
}

#[allow(dead_code)]
impl Case {
    pub fn open(name: &str) -> Self {
        let mut z = Golden::open(name);
        let keys = z.names();
        Self { z, keys }
    }

    pub fn has(&self, key: &str) -> bool {
        self.keys.iter().any(|k| k == key)
    }

    /// 平らな列。なければ空
    pub fn floats(&mut self, key: &str) -> Vec<f64> {
        if !self.has(key) {
            return Vec::new();
        }
        self.z.get::<f64, IxDyn>(key).iter().copied().collect()
    }

    pub fn int(&mut self, key: &str) -> Option<usize> {
        self.has(key).then(|| self.z.get::<i64, ndarray::Ix0>(key).into_scalar() as usize)
    }

    pub fn ints(&mut self, key: &str) -> Vec<usize> {
        self.z.get::<i64, ndarray::Ix1>(key).iter().map(|&v| v as usize).collect()
    }

    pub fn flag(&mut self, key: &str) -> bool {
        let value: Array0<bool> = self.z.get(key);
        value.into_scalar()
    }

    pub fn flags(&mut self, key: &str) -> Vec<bool> {
        if !self.has(key) {
            return Vec::new();
        }
        self.z.get::<bool, ndarray::Ix1>(key).to_vec()
    }

    /// `{prefix}_prior_{name}` の事前分布。なければ空
    pub fn priors(&mut self, prefix: &str, name: &str) -> Vec<Prior> {
        let kind = format!("{prefix}_prior_{name}_kind");
        if !self.has(&kind) {
            return Vec::new();
        }
        let kinds = self.ints(&kind);
        let params: Array2<f64> = self.z.get(&format!("{prefix}_prior_{name}_params"));
        kinds
            .iter()
            .zip(params.rows())
            .map(|(&kind, p)| {
                let [a, b, c, d] = [p[0], p[1], p[2], p[3]];
                // 並びは golden/export.py の PRIOR_KINDS
                match kind {
                    0 => Prior::Normal { loc: a, scale: b },
                    1 => Prior::HalfNormal { scale: a },
                    2 => Prior::LogNormal { loc: a, scale: b },
                    3 => Prior::ShiftedLogNormal { loc: a, scale: b, shift: c },
                    4 => Prior::Uniform { low: a, high: b },
                    5 => Prior::Beta { a, b },
                    6 => Prior::TruncatedNormal { loc: a, scale: b, low: c, high: d },
                    7 => Prior::Fixed(a),
                    _ => panic!("{kind}"),
                }
            })
            .collect()
    }

    /// 生の入力と設定から前処理をする
    pub fn prepare(&mut self) -> Prepared {
        let population = self.floats("raw_population");
        let n_geos = population.len();
        let kpi = self.floats("raw_kpi");
        let n_times = kpi.len() / n_geos;
        let shape = |case: &mut Self, key: &str| {
            case.has(key).then(|| case.z.get::<f64, IxDyn>(key).shape()[1])
        };
        let n_media_times = shape(self, "raw_media").or_else(|| shape(self, "raw_rf")).unwrap();
        let raw: Vec<[Vec<f64>; 3]> = KINDS
            .iter()
            .map(|(kind, _)| {
                ["", "_frequency", "_spend"].map(|p| self.floats(&format!("raw_{kind}{p}")))
            })
            .collect();
        let channels: Vec<Option<Channels>> = raw
            .iter()
            .map(|[values, frequency, spend]| {
                (!values.is_empty()).then_some(Channels { values, frequency, spend })
            })
            .collect();
        let revenue = self.floats("raw_revenue_per_kpi");
        let non_media = self.floats("raw_non_media_treatments");
        let controls = self.floats("raw_controls");
        let data = Data {
            n_times,
            n_media_times,
            kpi: &kpi,
            kpi_is_revenue: self.flag("set_kpi_is_revenue"),
            revenue_per_kpi: self.has("raw_revenue_per_kpi").then_some(&revenue[..]),
            population: &population,
            media: channels[0],
            rf: channels[1],
            organic_media: channels[2],
            organic_rf: channels[3],
            non_media: &non_media,
            controls: &controls,
        };

        let mut spec = Spec {
            max_lag: self.int("in_max_lag").unwrap(),
            baseline_geo: self.int("set_baseline_geo"),
            population_scaled_controls: self.flags("set_scaled_control"),
            knot_values: self.priors("raw", "knot_values"),
            sigma: self.priors("raw", "sigma").first().copied(),
            tau: self.priors("raw", "tau_g_excl_baseline"),
            gamma_c: self.priors("raw", "gamma_c"),
            xi_c: self.priors("raw", "xi_c"),
            ..Spec::default()
        };
        if let Some(n) = self.int("set_knot_count") {
            spec.knots = Knots::Count(n);
        }
        if self.has("set_knot_at") {
            spec.knots = Knots::At(self.ints("set_knot_at"));
        }
        let channel = |case: &mut Self, kind: &str, s: &str| {
            let total = if kind == "media" || kind == "rf" { "roi" } else { "contribution" };
            ChannelSpec {
                coefficient: case.flag(&format!("set_coefficient_{kind}")),
                hill: case.flags(&format!("in_{kind}_hill")),
                alpha: case.priors("raw", &format!("alpha_{s}")),
                ec: case.priors("raw", &format!("ec_{s}")),
                eta: case.priors("raw", &format!("eta_{s}")),
                slope: case.priors("raw", &format!("slope_{s}")),
                effect: case.priors("raw", &format!("{total}_{s}")),
                beta: case.priors("raw", &format!("beta_{s}")),
            }
        };
        let [media, rf, om, orf] = KINDS.map(|(kind, s)| channel(self, kind, s));
        (spec.media, spec.rf, spec.organic_media, spec.organic_rf) = (media, rf, om, orf);
        let n = &mut spec.non_media;
        n.coefficient = self.flag("set_coefficient_n");
        n.population_scaled = self.flags("set_scaled_non_media");
        n.contribution = self.priors("raw", "contribution_n");
        n.gamma = self.priors("raw", "gamma_n");
        n.xi = self.priors("raw", "xi_n");
        n.baseline = self
            .floats("set_baseline")
            .chunks(2)
            .map(|b| match b[0] as usize {
                0 => Baseline::Min,
                1 => Baseline::Max,
                _ => Baseline::Value(b[1]),
            })
            .collect();
        Prepared::new(&data, &spec).unwrap()
    }
}

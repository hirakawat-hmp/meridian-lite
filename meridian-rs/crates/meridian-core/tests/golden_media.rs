//! 本家の Adstock と Hill に合うことを確かめる。正解は `golden/README.md` の手順で作る。

use std::fs::File;

use meridian_core::{ChannelParams, Media};
use ndarray::{Array, Array0, Array1, Array2, Array3, Dimension, Ix4, OwnedRepr};
use ndarray_npy::{NpzReader, ReadableElement};

const TOLERANCE: f64 = 1e-10;

struct Golden(NpzReader<File>);

impl Golden {
    fn open(name: &str) -> Self {
        let path = format!(
            "{}/../../../golden/out/{name}.npz",
            env!("CARGO_MANIFEST_DIR")
        );
        let file = File::open(&path)
            .unwrap_or_else(|e| panic!("{path}: {e}。golden/README.md の手順で作ってください"));
        Self(NpzReader::new(file).unwrap())
    }

    fn get<T: ReadableElement + Clone, D: Dimension>(&mut self, key: &str) -> Array<T, D> {
        self.0
            .by_name::<OwnedRepr<T>, D>(key)
            .unwrap_or_else(|e| panic!("{key}: {e}"))
            .as_standard_layout()
            .into_owned()
    }
}

/// 最大の相対誤差。`expected` は [地域][時間][チャネル]。
fn check(media: &Media, params: &[ChannelParams], expected: &Array3<f64>) -> f64 {
    let (g_len, t_len, m_len) = expected.dim();
    let mut out = vec![f64::NAN; media.output_len()];
    media.adstock_hill(params, &mut out);
    let mut worst = 0.0_f64;
    for ((g, t, m), &want) in expected.indexed_iter() {
        let got = out[(m * g_len + g) * t_len + t];
        let error = if want == 0.0 {
            got.abs()
        } else {
            ((got - want) / want).abs()
        };
        assert!(
            error <= TOLERANCE,
            "g={g} t={t} m={m}/{m_len}: {got} != {want}"
        );
        worst = worst.max(error);
    }
    worst
}

fn params(alpha: &[f64], ec: &[f64], slope: &[f64]) -> Vec<ChannelParams> {
    alpha
        .iter()
        .zip(ec)
        .zip(slope)
        .map(|((&alpha, &ec), &slope)| ChannelParams { alpha, ec, slope })
        .collect()
}

#[test]
fn matches_meridian_on_edge_cases() {
    let mut z = Golden::open("media");
    let [alpha, ec, slope] =
        ["alpha", "ec", "slope"].map(|k| z.get::<f64, ndarray::Ix1>(k).to_vec());
    let params = params(&alpha, &ec, &slope);
    let n_cases: Array0<i64> = z.get("n_cases");
    for i in 0..n_cases.into_scalar() {
        let media: Array3<f64> = z.get(&format!("media_{i}"));
        let expected: Array3<f64> = z.get(&format!("expected_{i}"));
        let dims: Array1<i64> = z.get(&format!("dims_{i}"));
        let shape = media.dim().into();
        let media = Media::new(
            media.as_slice().unwrap(),
            shape,
            dims[0] as usize,
            dims[1] as usize,
        )
        .unwrap();
        println!("case {i}: {:.1e}", check(&media, &params, &expected));
    }
}

#[test]
fn matches_meridian_on_sample_data() {
    for name in ["roi", "coef", "roi_small", "coef_small"] {
        let mut z = Golden::open(name);
        let values: Array3<f64> = z.get("in_media_scaled");
        let max_lag: Array0<i64> = z.get("in_max_lag");
        let [alpha, ec, slope]: [Array2<f64>; 3] =
            ["latent_alpha_m", "latent_ec_m", "latent_slope_m"].map(|k| z.get(k));
        let expected: Array<f64, Ix4> = z.get("media_transformed");
        let n_times = expected.dim().2;
        let media = Media::new(
            values.as_slice().unwrap(),
            values.dim().into(),
            n_times,
            max_lag.into_scalar() as usize,
        )
        .unwrap();
        let mut worst = 0.0_f64;
        for (i, want) in expected.outer_iter().enumerate() {
            let row = |a: &Array2<f64>| a.row(i).to_vec();
            worst = worst.max(check(
                &media,
                &params(&row(&alpha), &row(&ec), &row(&slope)),
                &want.to_owned(),
            ));
        }
        println!("{name}: {worst:.1e}");
    }
}

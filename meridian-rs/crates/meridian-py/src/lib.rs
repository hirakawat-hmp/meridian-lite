//! `meridian-core` と Python の境目。NumPy 配列と Rust の変換、エラーの変換だけをする。

use std::{collections::HashMap, sync::atomic::Ordering::Relaxed};

use meridian_core::{Inputs, Media, ModelError, Prior, Priors, Roi, SampleError, Settings};
use numpy::{
    Element, IntoPyArray, PyArray2, PyArray3, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods, ndarray,
};
use pyo3::{
    exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyValueError},
    prelude::*,
};

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// 形が `shape` で行優先の f64 配列を、平らな列として読む。f64 でない配列は PyO3 が `TypeError` にする。
fn slice<'a, T: Element, D: ndarray::Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
    shape: &[usize],
    name: &str,
) -> PyResult<&'a [T]> {
    if array.shape() != shape {
        return Err(value_error(format!(
            "{name} の形が {:?} です({shape:?} が必要)",
            array.shape()
        )));
    }
    if !array.is_c_contiguous() {
        return Err(value_error(format!("{name} が行優先の連続した配列ではありません")));
    }
    array.as_slice().map_err(value_error)
}

/// 事前分布1要素分。(種類, 値の並び)
type Spec = (String, Vec<f64>);

fn prior((kind, params): &Spec) -> PyResult<Prior> {
    Ok(match (kind.as_str(), params.as_slice()) {
        ("normal", &[loc, scale]) => Prior::Normal { loc, scale },
        ("half_normal", &[scale]) => Prior::HalfNormal { scale },
        ("log_normal", &[loc, scale]) => Prior::LogNormal { loc, scale },
        ("uniform", &[low, high]) => Prior::Uniform { low, high },
        ("truncated_normal", &[loc, scale, low, high]) => {
            Prior::TruncatedNormal { loc, scale, low, high }
        }
        ("fixed", &[value]) => Prior::Fixed(value),
        _ => return Err(value_error(format!("事前分布の指定が不正です: {kind} {params:?}"))),
    })
}

fn priors(mut specs: HashMap<String, Vec<Spec>>) -> PyResult<Priors> {
    let mut take = |name: &str| -> PyResult<Vec<Prior>> {
        let specs = specs
            .remove(name)
            .ok_or_else(|| value_error(format!("事前分布 {name} がありません")))?;
        specs.iter().map(prior).collect()
    };
    let sigma = match take("sigma")?[..] {
        [sigma] => sigma,
        _ => return Err(value_error("sigma の事前分布は1つだけです")),
    };
    Ok(Priors {
        sigma,
        knots: take("knots")?,
        tau: take("tau")?,
        alpha: take("alpha")?,
        ec: take("ec")?,
        eta: take("eta")?,
        slope: take("slope")?,
        effect: take("effect")?,
        gamma: take("gamma")?,
        xi: take("xi")?,
    })
}

#[pyclass(frozen)]
struct Model(meridian_core::Model);

/// 推定の進み具合を見て、止めるための口
#[pyclass(frozen)]
#[derive(Default)]
struct Monitor(meridian_core::Monitor);

#[pymethods]
impl Monitor {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn draws(&self) -> usize {
        self.0.draws.load(Relaxed)
    }

    #[getter]
    fn divergences(&self) -> usize {
        self.0.divergences.load(Relaxed)
    }

    fn abort(&self) {
        self.0.abort.store(true, Relaxed);
    }
}

/// (値 `[チェーン, サンプル, パラメータ]`, 対数密度, 発散, 勾配の回数, 歩幅)
type Draws<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray2<u64>>,
    Bound<'py, PyArray2<f64>>,
);

#[pymethods]
impl Model {
    /// 配列の並びは `meridian_core::Inputs` と同じ。`media` は `[地域][広告の時間][チャネル]`。
    #[new]
    #[pyo3(signature = (kpi, media, max_lag, controls, knot_weights, baseline_geo, cost, outcome_per_kpi, prior_specs))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kpi: PyReadonlyArray2<'_, f64>,
        media: PyReadonlyArray3<'_, f64>,
        max_lag: usize,
        controls: PyReadonlyArray3<'_, f64>,
        knot_weights: PyReadonlyArray2<'_, f64>,
        baseline_geo: usize,
        cost: Option<PyReadonlyArray1<'_, f64>>,
        outcome_per_kpi: Option<PyReadonlyArray2<'_, f64>>,
        prior_specs: HashMap<String, Vec<Spec>>,
    ) -> PyResult<Self> {
        let priors = priors(prior_specs)?;
        let &[n_geos, n_times] = kpi.shape() else { unreachable!("2次元の配列") };
        let &[_, n_media_times, n_channels] = media.shape() else {
            unreachable!("3次元の配列")
        };
        let values = slice(&media, &[n_geos, n_media_times, n_channels], "media")?;
        let media = Media::new(values, [n_geos, n_media_times, n_channels], n_times, max_lag)
            .map_err(value_error)?;
        let roi = match (&cost, &outcome_per_kpi) {
            (Some(cost), Some(outcome)) => Some(Roi {
                cost: slice(cost, &[n_channels], "cost")?,
                outcome_per_kpi: slice(outcome, &[n_geos, n_times], "outcome_per_kpi")?,
            }),
            (None, None) => None,
            _ => return Err(value_error("cost と outcome_per_kpi は両方指定するか、両方省きます")),
        };
        let inputs = Inputs {
            kpi: slice(&kpi, &[n_geos, n_times], "kpi")?,
            media,
            controls: slice(&controls, &[n_geos, n_times, priors.gamma.len()], "controls")?,
            knot_weights: slice(&knot_weights, &[priors.knots.len(), n_times], "knot_weights")?,
            baseline_geo,
            roi,
            priors,
        };
        let model = meridian_core::Model::new(inputs).map_err(|e: ModelError| value_error(e))?;
        Ok(Self(model))
    }

    #[allow(clippy::too_many_arguments)]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        n_chains: usize,
        n_adapt: usize,
        n_burnin: usize,
        n_keep: usize,
        max_tree_depth: u64,
        target_accept: f64,
        seed: u64,
        monitor: &Monitor,
    ) -> PyResult<Draws<'py>> {
        if n_chains == 0 || n_adapt == 0 || n_keep == 0 || max_tree_depth == 0 {
            return Err(value_error("n_chains、n_adapt、n_keep、max_tree_depth は 1 以上です"));
        }
        let settings =
            Settings { n_chains, n_adapt, n_burnin, n_keep, max_tree_depth, target_accept, seed };
        let (model, monitor) = (&self.0, &monitor.0);
        // 推定中は GIL を離し、Python 側が進み具合と Ctrl-C を見られるようにする
        let chains = py.detach(|| meridian_core::sample(model, &settings, monitor)).map_err(
            |e| match e {
                SampleError::Aborted => PyKeyboardInterrupt::new_err(e.to_string()),
                e => PyRuntimeError::new_err(e.to_string()),
            },
        )?;

        let shape = (n_chains, n_keep);
        let (mut values, mut logp) = (Vec::new(), Vec::new());
        let (mut diverging, mut n_steps, mut step_size) = (Vec::new(), Vec::new(), Vec::new());
        for c in chains {
            values.extend(c.values);
            logp.extend(c.logp);
            diverging.extend(c.diverging);
            n_steps.extend(c.n_steps);
            step_size.extend(c.step_size);
        }
        let values = ndarray::Array3::from_shape_vec((n_chains, n_keep, model.n_values()), values)
            .map_err(value_error)?;
        fn matrix<T: Element>(
            py: Python<'_>,
            shape: (usize, usize),
            v: Vec<T>,
        ) -> PyResult<Bound<'_, PyArray2<T>>> {
            Ok(ndarray::Array2::from_shape_vec(shape, v).map_err(value_error)?.into_pyarray(py))
        }
        Ok((
            values.into_pyarray(py),
            matrix(py, shape, logp)?,
            matrix(py, shape, diverging)?,
            matrix(py, shape, n_steps)?,
            matrix(py, shape, step_size)?,
        ))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_class::<Monitor>()
}

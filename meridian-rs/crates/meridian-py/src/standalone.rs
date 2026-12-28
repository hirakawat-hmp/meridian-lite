//! 本家なしで、CSV から推定、分析、予算最適化、レポートまでを動かす入口。

use std::{fmt::Display, path::PathBuf, sync::atomic::Ordering::Relaxed, thread, time::Duration};

use meridian_core::{
    Monitor, OptimizeOptions, Rhat, SampleError, Scenario, Selection, Stats, SummaryOptions, sample,
};
use meridian_io::{Dataset, FittedModel, Settings, template};
use meridian_report::{optimization_report, optimization_text, results_report, results_text};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};

use crate::value_error;

/// 設定ファイルのひな形
#[pyfunction]
pub fn settings_template(csv: PathBuf, out: PathBuf) -> PyResult<String> {
    template(&csv, &out).map_err(value_error)
}

#[derive(FromPyObject)]
pub enum Source {
    /// CSV の中身
    Bytes(Vec<u8>),
    Path(PathBuf),
}

/// 推定する。戻り値は、モデルと、データを読んだときの注意。
///
/// `settings` は設定ファイルの場所、`json` は同じ形の JSON で、どちらか1つ。`progress` は、
/// 1割進むごとに、進んだ割合(%)で呼ぶ。
#[pyfunction]
pub fn fit(
    py: Python<'_>,
    settings: Option<PathBuf>,
    json: Option<&str>,
    data: Option<Source>,
    progress: Option<Py<PyAny>>,
) -> PyResult<(Fitted, Vec<String>)> {
    let settings = match (&settings, json) {
        (Some(path), None) => Settings::read(path),
        (None, Some(json)) => Settings::from_json(json),
        _ => return Err(value_error("settings と json は、どちらか1つにしてください")),
    }
    .map_err(value_error)?;
    let data = match data {
        None => settings.read_csv(),
        Some(Source::Path(path)) => Dataset::read_csv(path, &settings.columns),
        Some(Source::Bytes(bytes)) => Dataset::parse_csv(&bytes, &settings.columns),
    }
    .map_err(value_error)?;
    let warnings = data.warnings.clone();
    let spec = settings.model.spec(&data).map_err(value_error)?;
    let sampling = settings.sampling.settings().map_err(value_error)?;
    let model = data.prepare(&spec).map_err(value_error)?.model().map_err(value_error)?;

    let monitor = Monitor::default();
    let total = sampling.n_chains * (sampling.n_adapt + sampling.n_burnin + sampling.n_keep);
    let chains = thread::scope(|scope| {
        let work = scope.spawn(|| sample(&model, &sampling, &monitor));
        let mut shown = 0;
        // Ctrl-C か、`progress` の例外。推定を止めてから返す
        let mut stopped = Ok(());
        while !work.is_finished() {
            py.detach(|| thread::sleep(Duration::from_millis(50)));
            if stopped.is_err() {
                continue;
            }
            stopped = py.check_signals();
            let tenth = monitor.draws.load(Relaxed) * 10 / total;
            if let (Ok(()), Some(progress)) = (&stopped, &progress)
                && tenth > shown
            {
                shown = tenth;
                stopped = progress.call1(py, (tenth * 10,)).map(drop);
            }
            if stopped.is_err() {
                monitor.abort.store(true, Relaxed);
            }
        }
        let result = work.join();
        stopped?;
        result
            .map_err(|_| PyRuntimeError::new_err("推定の途中で、内部のエラーが起きました"))?
            .map_err(|e: SampleError| PyRuntimeError::new_err(e.to_string()))
    })?;
    Ok((Fitted(FittedModel::new(data, spec, chains).map_err(value_error)?), warnings))
}

/// 見る期間と、レポートでの呼び方
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub struct View {
    start: Option<String>,
    end: Option<String>,
    kpi_name: String,
    currency: String,
}

/// (文字だけの表, HTML, チャネルごとの値)
type Report<'py> = (String, String, Vec<Bound<'py, PyDict>>);

#[pyclass(frozen, name = "FittedModel")]
pub struct Fitted(FittedModel);

impl Fitted {
    fn times(&self, view: &View) -> PyResult<Vec<usize>> {
        let data = self.0.data();
        let (Some(first), Some(last)) = (data.times().first(), data.times().last()) else {
            return Err(value_error("期間がありません"));
        };
        let start = view.start.as_ref().unwrap_or(first);
        data.times_between(start, view.end.as_ref().unwrap_or(last)).map_err(value_error)
    }
}

fn revenue(data: &Dataset) -> bool {
    data.kpi_is_revenue || data.revenue_per_kpi.is_some()
}

/// 名前を付けて、平均と 90% 区間を入れる
fn set_mean(row: &Bound<'_, PyDict>, name: &str, s: &Stats) -> PyResult<()> {
    row.set_item(name, s.mean)?;
    row.set_item(format!("{name}_low"), s.low)?;
    row.set_item(format!("{name}_high"), s.high)
}

fn text<T>(result: Result<T, impl Display>) -> Result<T, String> {
    result.map_err(|e| e.to_string())
}

#[pymethods]
impl Fitted {
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        FittedModel::load(path).map(Self).map_err(value_error)
    }

    fn save(&self, path: PathBuf) -> PyResult<()> {
        self.0.save(path).map_err(value_error)
    }

    /// (最大の R-hat, 収束しているか, 発散の回数)
    fn convergence(&self) -> PyResult<(f64, bool, usize)> {
        let analysis = self.0.analysis().map_err(value_error)?;
        let rhat = analysis.rhat().max();
        Ok((rhat, rhat < Rhat::LIMIT, analysis.divergences()))
    }

    fn report<'py>(&self, py: Python<'py>, view: View) -> PyResult<Report<'py>> {
        let data = self.0.data();
        let times = self.times(&view)?;
        let settings = meridian_report::Settings {
            title: None,
            times: Some(&times),
            kpi_name: &view.kpi_name,
            currency: &view.currency,
        };
        let (table, html, all, paid, n_paid) = py
            .detach(|| {
                let analysis = text(self.0.analysis())?;
                let selection = Selection { times: Some(&times), ..Selection::default() };
                let summary = |non_paid| {
                    let options = SummaryOptions { non_paid, ..SummaryOptions::default() };
                    text(analysis.summary(&selection, &options))
                };
                Ok((
                    text(results_text(data, &analysis, &settings))?,
                    text(results_report(data, &analysis, &settings))?,
                    summary(true)?,
                    summary(false)?,
                    analysis.n_paid(),
                ))
            })
            .map_err(|e: String| value_error(e))?;

        let mut rows = Vec::new();
        for (i, name) in data.channels().into_iter().enumerate() {
            let row = PyDict::new(py);
            let is_paid = i < n_paid;
            let nan = Stats { mean: f64::NAN, median: f64::NAN, low: f64::NAN, high: f64::NAN };
            let stats = |of: &[Stats]| if is_paid { of[i] } else { nan };
            row.set_item("channel", name)?;
            row.set_item("spend", if is_paid { paid.spend[i] } else { f64::NAN })?;
            set_mean(&row, "incremental", &all.incremental[i])?;
            row.set_item("contribution_pct", all.pct_of_contribution[i].mean)?;
            if revenue(data) {
                set_mean(&row, "roi", &stats(&paid.roi))?;
                row.set_item("mroi", stats(&paid.mroi).mean)?;
            } else {
                // 増分が 0 に近いサンプルで平均が大きく振れるので、中央値で見る
                let cpik = stats(&paid.cpik);
                set_mean(&row, "cpik", &Stats { mean: cpik.median, ..cpik })?;
                row.set_item("mcpik", stats(&paid.mcpik).median)?;
            }
            rows.push(row);
        }
        Ok((table, html, rows))
    }

    /// `goal` は、budget、target_roi、target_mroi のどれかと、その値
    fn optimize<'py>(
        &self,
        py: Python<'py>,
        view: View,
        goal: (&str, Option<f64>),
        max_decrease: Option<f64>,
        max_increase: Option<f64>,
    ) -> PyResult<Report<'py>> {
        let scenario = match goal {
            ("budget", budget) => Scenario::FixedBudget(budget),
            ("target_roi", Some(roi)) => Scenario::TargetRoi(roi),
            ("target_mroi", Some(mroi)) => Scenario::TargetMroi(mroi),
            _ => return Err(value_error(format!("目標の指定が不正です: {goal:?}"))),
        };
        let data = self.0.data();
        let times = self.times(&view)?;
        let settings = meridian_report::Settings {
            title: None,
            times: Some(&times),
            kpi_name: &view.kpi_name,
            currency: &view.currency,
        };
        let (table, html, best) = py
            .detach(|| {
                let analysis = text(self.0.analysis())?;
                let best = text(analysis.optimize(&OptimizeOptions {
                    scenario,
                    selection: Selection { times: Some(&times), ..Selection::default() },
                    spend_constraint_lower: max_decrease.as_slice(),
                    spend_constraint_upper: max_increase.as_slice(),
                    ..OptimizeOptions::default()
                }))?;
                let html = text(optimization_report(data, &analysis, &best, &settings))?;
                Ok((optimization_text(data, &analysis, &best, &settings), html, best))
            })
            .map_err(|e: String| value_error(e))?;

        let mut rows = Vec::new();
        for (i, name) in data.paid_channels().into_iter().enumerate() {
            let row = PyDict::new(py);
            row.set_item("channel", name)?;
            for (prefix, plan) in [("", &best.nonoptimized), ("optimized_", &best.optimized)] {
                row.set_item(format!("{prefix}spend"), plan.spend[i])?;
                row.set_item(format!("{prefix}incremental"), plan.incremental[i].mean)?;
                if revenue(data) {
                    row.set_item(format!("{prefix}roi"), plan.roi[i].mean)?;
                } else {
                    row.set_item(format!("{prefix}cpik"), plan.cpik[i].median)?;
                }
            }
            rows.push(row);
        }
        Ok((table, html, rows))
    }
}

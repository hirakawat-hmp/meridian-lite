//! 推定の結果と予算最適化の、HTML レポートと、文字だけの表。値の計算は `meridian-core` がする。
//!
//! どちらも1つのファイルで完結し、外部の読み込みはない。図は SVG で、文字は HTML に置く
//! (幅が変わっても、文字の大きさが変わらないように)。

use std::fmt;

use meridian_core::{Analysis, DataError, Selection};
use meridian_io::Dataset;

mod chart;
mod fmt_value;
mod optimization;
mod page;
mod results;
mod text;

pub use fmt_value::{num, pct};
pub use optimization::optimization_report;
pub use results::results_report;
pub use text::{convergence, optimization_text, results_text};

/// 表示の設定。
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    /// 題名。`None` ならレポートの種類の名前
    pub title: Option<&'a str>,
    /// 通貨の記号
    pub currency: &'a str,
    /// KPI の呼び名(「申込数」など)
    pub kpi_name: &'a str,
    /// 推定の結果で見る、KPI の期間の番号。`None` なら全部。
    /// 予算最適化のレポートは、最適化したときの期間を使う
    pub times: Option<&'a [usize]>,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self { title: None, currency: "¥", kpi_name: "KPI", times: None }
    }
}

/// レポートを作れない理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<DataError> for Error {
    fn from(e: DataError) -> Self {
        Self(e.to_string())
    }
}

/// 名前と分析の結果が、同じモデルのものか。
fn check(data: &Dataset, analysis: &Analysis) -> Result<(), Error> {
    let paid = data.paid_channels().len();
    if data.channels().len() != analysis.n_channels() || paid != analysis.n_paid() {
        return Err(Error("データと分析の結果で、チャネルの数が違います".into()));
    }
    let cells = Selection { by_geo: true, by_time: true, ..Selection::default() };
    if analysis.actual(&cells)?.len() != data.geos.len() * data.n_times {
        return Err(Error("データと分析の結果で、地域か期間の数が違います".into()));
    }
    if paid == 0 {
        return Err(Error("有料の広告がありません".into()));
    }
    Ok(())
}

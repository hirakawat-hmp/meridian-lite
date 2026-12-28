//! 前処理。生の入力と設定から、[`Model`] が必要とする値を作る。数式は `docs/meridian/data.md`。
//!
//! 配列は行優先で、括弧の順に並べる。広告の種類は、広告、リーチとフリークエンシー(RF)、
//! オーガニックの広告、オーガニックの RF の順。

use std::fmt;

use crate::{Inputs, Media, Model, NonMedia, Prior, Priors, Treatment};

/// 生の入力。地域の数は `population` の長さ。
#[derive(Debug, Clone, Copy, Default)]
pub struct Data<'a> {
    /// KPI の期間の数
    pub n_times: usize,
    /// 広告の期間の数。`n_times` 以上で、末尾が KPI の期間にあたる
    pub n_media_times: usize,
    /// `[地域][時間]`
    pub kpi: &'a [f64],
    /// KPI が売上そのものか。このとき `revenue_per_kpi` は使わず、1 とする
    pub kpi_is_revenue: bool,
    /// `[地域][時間]`
    pub revenue_per_kpi: Option<&'a [f64]>,
    /// `[地域]`
    pub population: &'a [f64],
    pub media: Option<Channels<'a>>,
    pub rf: Option<Channels<'a>>,
    pub organic_media: Option<Channels<'a>>,
    pub organic_rf: Option<Channels<'a>>,
    /// `[地域][時間][施策]` 広告以外の施策。なければ空
    pub non_media: &'a [f64],
    /// `[地域][時間][統制変数]` なければ空
    pub controls: &'a [f64],
}

/// 広告の種類1つ分の生の値。
#[derive(Debug, Clone, Copy, Default)]
pub struct Channels<'a> {
    /// `[地域][広告の時間][チャネル]` 広告量。RF ではリーチ
    pub values: &'a [f64],
    /// `values` と同じ並び。RF だけ。ほかは空
    pub frequency: &'a [f64],
    /// 有料の広告の費用。`[チャネル]` か `[地域][時間][チャネル]`。オーガニックは空
    pub spend: &'a [f64],
}

/// 設定。本家の `ModelSpec` のうち、対応する分。
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Spec {
    pub max_lag: usize,
    pub knots: Knots,
    /// 基準の地域の番号。`None` なら、人口が最大の地域
    pub baseline_geo: Option<usize>,
    pub media: ChannelSpec,
    pub rf: ChannelSpec,
    pub organic_media: ChannelSpec,
    pub organic_rf: ChannelSpec,
    pub non_media: NonMediaSpec,
    /// `[統制変数]` 先に人口で割るか。空なら、どれも割らない
    pub population_scaled_controls: Vec<bool>,
    /// 事前分布。どの列も、空なら既定値、長さ 1 なら全要素に同じもの
    pub knot_values: Vec<Prior>,
    pub sigma: Option<Prior>,
    pub tau: Vec<Prior>,
    pub gamma_c: Vec<Prior>,
    pub xi_c: Vec<Prior>,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            max_lag: 8,
            knots: Knots::Default,
            baseline_geo: None,
            media: ChannelSpec::default(),
            rf: ChannelSpec::default(),
            organic_media: ChannelSpec::default(),
            organic_rf: ChannelSpec::default(),
            non_media: NonMediaSpec::default(),
            population_scaled_controls: Vec::new(),
            knot_values: Vec::new(),
            sigma: None,
            tau: Vec::new(),
            gamma_c: Vec::new(),
            xi_c: Vec::new(),
        }
    }
}

/// ノットの指定。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Knots {
    /// 全国モデルは 1、地域別は期間の数
    #[default]
    Default,
    /// 等間隔に置く数
    Count(usize),
    /// 位置(0 始まりの時点)。空なら `Default` と同じ
    At(Vec<usize>),
    /// 本家の `enable_aks`。対応していないので、エラーになる
    Automatic,
}

/// 広告の種類1つ分の設定。列は、空なら既定値、長さ 1 なら全チャネルに同じもの。
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChannelSpec {
    /// 事前分布を係数に置くか。`false` なら、有料の広告は ROI、オーガニックは貢献度に置く
    pub coefficient: bool,
    /// Hill を使うか。空なら、すべて使う
    pub hill: Vec<bool>,
    pub alpha: Vec<Prior>,
    pub ec: Vec<Prior>,
    pub eta: Vec<Prior>,
    pub slope: Vec<Prior>,
    /// ROI か貢献度の事前分布。`coefficient` のときは使わない
    pub effect: Vec<Prior>,
    /// 係数の事前分布。`coefficient` のときだけ使う
    pub beta: Vec<Prior>,
}

/// 広告以外の施策の設定。列の扱いは [`ChannelSpec`] と同じ。
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NonMediaSpec {
    /// 事前分布を係数に置くか。`false` なら、貢献度に置く
    pub coefficient: bool,
    /// `[施策]` 基準の値。空なら、すべて最小値
    pub baseline: Vec<Baseline>,
    /// `[施策]` 先に人口で割るか。空なら、どれも割らない
    pub population_scaled: Vec<bool>,
    pub contribution: Vec<Prior>,
    pub gamma: Vec<Prior>,
    pub xi: Vec<Prior>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Baseline {
    Min,
    Max,
    /// 人口で割る施策では、割った後の値で指定する
    Value(f64),
}

/// 前処理できない理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataError(pub(crate) String);

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DataError {}

/// 前処理した値。
#[derive(Debug, Clone)]
pub struct Prepared {
    pub n_geos: usize,
    pub n_times: usize,
    pub n_media_times: usize,
    pub max_lag: usize,
    /// `[地域][時間]` 人口で割ってから標準化した KPI
    pub kpi_scaled: Vec<f64>,
    /// `[地域][時間]` 元の KPI
    pub kpi: Vec<f64>,
    /// 人口で割った KPI の平均と標準偏差
    pub kpi_mean: f64,
    pub kpi_stdev: f64,
    /// `[地域]`
    pub population: Vec<f64>,
    /// `[地域][時間]` 指定がなければ 1
    pub revenue_per_kpi: Vec<f64>,
    /// 成果の合計
    pub total_outcome: f64,
    pub media: Option<PreparedChannels>,
    pub rf: Option<PreparedChannels>,
    pub organic_media: Option<PreparedChannels>,
    pub organic_rf: Option<PreparedChannels>,
    pub controls: Standardized,
    pub non_media: Option<PreparedNonMedia>,
    pub knot_locations: Vec<usize>,
    /// `[ノット][時間]`
    pub knot_weights: Vec<f64>,
    pub baseline_geo: usize,
    pub priors: Priors,
}

#[derive(Debug, Clone)]
pub struct PreparedChannels {
    /// `[地域][広告の時間][チャネル]` スケーリングした広告量かリーチ
    pub scaled: Vec<f64>,
    /// RF だけ。元の値のまま
    pub frequency: Vec<f64>,
    /// `[チャネル]` スケーリングで割った、人口あたりの 0 を除く中央値
    pub median: Vec<f64>,
    /// `[チャネル]` 有料の広告の、費用の合計。オーガニックは空
    pub spend: Vec<f64>,
    /// `[地域][時間][チャネル]` 有料の広告の費用。オーガニックは空
    pub spend_by_cell: Vec<f64>,
    /// `[チャネル]` ROI か貢献度に置くとき、掛けると増分の合計になる量
    pub total: Option<Vec<f64>>,
    pub hill: Vec<bool>,
    pub alpha: Vec<Prior>,
    pub ec: Vec<Prior>,
    pub eta: Vec<Prior>,
    pub slope: Vec<Prior>,
    pub effect: Vec<Prior>,
}

/// 列ごとに標準化した値。
#[derive(Debug, Clone)]
pub struct Standardized {
    /// `[地域][時間][列]`
    pub values: Vec<f64>,
    pub means: Vec<f64>,
    pub stdevs: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct PreparedNonMedia {
    pub scaled: Standardized,
    /// `[地域][時間][施策]` 元の値
    pub values: Vec<f64>,
    /// `[施策]` 標準化した基準の値
    pub baseline: Vec<f64>,
    /// 事前分布を係数に置くか
    pub coefficient: bool,
    pub effect: Vec<Prior>,
    pub xi: Vec<Prior>,
}

type Result<T> = std::result::Result<T, DataError>;

fn ensure(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok { Ok(()) } else { Err(DataError(message())) }
}

fn non_negative(values: &[f64], name: &str) -> Result<()> {
    ensure(values.iter().all(|v| v.is_finite() && *v >= 0.0), || {
        format!("{name} に、負の値か有限でない値があります")
    })
}

/// 空なら既定値、長さ 1 なら全要素に同じものを使って、長さ `n` にする。
fn expand<T: Clone>(given: &[T], default: T, n: usize, name: &str) -> Result<Vec<T>> {
    match given {
        [] => Ok(vec![default; n]),
        [one] => Ok(vec![one.clone(); n]),
        _ => {
            ensure(given.len() == n, || {
                format!("{name} の長さは {} です(1 か {n} が必要)", given.len())
            })?;
            Ok(given.to_vec())
        }
    }
}

/// [`expand`] した事前分布が、パラメータの取れる範囲に収まるかも確かめる。
fn priors_in(
    given: &[Prior],
    default: Prior,
    n: usize,
    name: &str,
    [low, high]: [f64; 2],
) -> Result<Vec<Prior>> {
    let priors = expand(given, default, n, name)?;
    ensure(priors.iter().all(Prior::is_valid), || format!("{name} の事前分布の値が不正です"))?;
    ensure(
        priors.iter().all(|p| {
            let [a, b] = p.support();
            a >= low && b <= high
        }),
        || format!("{name} の事前分布は、{low} から {high} の範囲の値だけを取る必要があります"),
    )?;
    Ok(priors)
}

const ANY: [f64; 2] = [f64::NEG_INFINITY, f64::INFINITY];
const POSITIVE: [f64; 2] = [0.0, f64::INFINITY];

fn normal() -> Prior {
    Prior::Normal { loc: 0.0, scale: 5.0 }
}

fn half_normal(scale: f64) -> Prior {
    Prior::HalfNormal { scale }
}

/// 標準偏差は n で割る。本家と同じ。
fn mean_and_stdev(values: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = values.clone().count() as f64;
    let mean = values.clone().sum::<f64>() / n;
    let variance = values.map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

/// `[地域][時間][列]` の値が、時間か地域の方向に動くことを確かめる。基準は本家と同じ。
fn check_variation(
    values: &[f64],
    [n_geos, n_times, n]: [usize; 3],
    name: &str,
    // 期間の数だけノットがある地域別モデルでは、地域の差がない列は時間の効果と区別できない
    needs_geo: bool,
) -> Result<()> {
    const EPSILON: f64 = 1e-4;
    let at = |g: usize, t: usize, c: usize| values[(g * n_times + t) * n + c];
    for c in 0..n {
        let flat_in_time =
            (0..n_geos).all(|g| mean_and_stdev((0..n_times).map(|t| at(g, t, c))).1 < EPSILON);
        ensure(!flat_in_time, || {
            format!("{name} の {c} 番目(0 始まり)は、時間で値が変わりません。取り除いてください")
        })?;
        let flat_in_geo = needs_geo
            && (0..n_times).all(|t| mean_and_stdev((0..n_geos).map(|g| at(g, t, c))).1 < EPSILON);
        ensure(!flat_in_geo, || {
            format!(
                "{name} の {c} 番目(0 始まり)は、地域で値が変わりません。\
                 ノットを期間の数より少なくするか、取り除いてください"
            )
        })?;
    }
    Ok(())
}

/// 列の数。空でなければ、`rows` 行の表になっていること。
fn columns(values: &[f64], rows: usize, name: &str) -> Result<usize> {
    ensure(values.len().is_multiple_of(rows), || format!("{name} の長さが合いません"))?;
    Ok(values.len() / rows)
}

/// 統制変数か施策を、必要なら人口で割ってから、列ごとに標準化する。
fn standardize(
    values: &[f64],
    population: &[f64],
    n_times: usize,
    by_population: &[bool],
) -> Standardized {
    let n = by_population.len();
    let mut values = values.to_vec();
    let (mut means, mut stdevs) = (vec![0.0; n], vec![0.0; n]);
    for c in 0..n {
        if by_population[c] {
            for (row, p) in values.chunks_exact_mut(n_times * n).zip(population) {
                row.iter_mut().skip(c).step_by(n).for_each(|v| *v /= p);
            }
        }
        (means[c], stdevs[c]) = mean_and_stdev(values.iter().skip(c).step_by(n).copied());
        for v in values.iter_mut().skip(c).step_by(n) {
            *v = if stdevs[c] == 0.0 { 0.0 } else { (*v - means[c]) / stdevs[c] };
        }
    }
    Standardized { values, means, stdevs }
}

/// ノットの位置と、`[ノット][時間]` の重み。
fn knots(knots: &Knots, n_times: usize, national: bool) -> Result<(Vec<usize>, Vec<f64>)> {
    let default = if national { 1 } else { n_times };
    let spaced = |n: usize| -> Vec<usize> {
        // 本家(NumPy の linspace を整数にしたもの)と同じ丸めにする
        let step = if n > 1 { (n_times - 1) as f64 / (n - 1) as f64 } else { 0.0 };
        let mut at: Vec<usize> = (0..n).map(|i| (i as f64 * step).floor() as usize).collect();
        if n > 1 {
            at[n - 1] = n_times - 1;
        }
        at
    };
    let locations = match knots {
        Knots::Default => spaced(default),
        Knots::At(at) if at.is_empty() => spaced(default),
        Knots::Count(n) => {
            ensure((1..=n_times).contains(n), || {
                format!("ノットの数は 1 から {n_times} です: {n}")
            })?;
            ensure(!(national && *n == n_times), || {
                "全国モデルのノットの数は、期間の数より少なくしてください".into()
            })?;
            spaced(*n)
        }
        Knots::At(at) => {
            let mut at = at.clone();
            at.sort_unstable();
            ensure(at.windows(2).all(|w| w[0] < w[1]), || "ノットの位置が重複しています".into())?;
            ensure(at[at.len() - 1] < n_times, || {
                format!("ノットの位置は 0 から {} です", n_times - 1)
            })?;
            at
        }
        Knots::Automatic => {
            return Err(DataError(
                "ノットの自動選択(enable_aks)には対応していません。数か位置を指定してください"
                    .into(),
            ));
        }
    };
    let n = locations.len();
    let mut weights = vec![0.0; n * n_times];
    for t in 0..n_times {
        // t より後の最初のノット
        let right = locations.partition_point(|&k| k <= t);
        if n == 1 || right == 0 {
            weights[t] = 1.0;
        } else if right == n || locations[right - 1] == t {
            weights[(right - 1) * n_times + t] = 1.0;
        } else {
            let (a, b) = (locations[right - 1], locations[right]);
            let width = (b - a) as f64;
            weights[(right - 1) * n_times + t] = (b - t) as f64 / width;
            weights[right * n_times + t] = (t - a) as f64 / width;
        }
    }
    Ok((locations, weights))
}

/// 広告の種類ごとの、名前と性質
struct Kind {
    name: &'static str,
    paid: bool,
    rf: bool,
}

const KINDS: [Kind; 4] = [
    Kind { name: "media", paid: true, rf: false },
    Kind { name: "rf", paid: true, rf: true },
    Kind { name: "organic_media", paid: false, rf: false },
    Kind { name: "organic_rf", paid: false, rf: true },
];

/// 事前分布を除く値。`spec` の列は、ここでは `hill` だけを使う。
fn channels(
    raw: &Channels,
    kind: &Kind,
    spec: &ChannelSpec,
    population: &[f64],
    n_times: usize,
    n_media_times: usize,
) -> Result<PreparedChannels> {
    let (name, n_geos) = (kind.name, population.len());
    let n = columns(raw.values, n_geos * n_media_times, name)?;
    ensure(n > 0, || format!("{name} が空です"))?;
    non_negative(raw.values, name)?;
    if kind.rf {
        ensure(raw.frequency.len() == raw.values.len(), || {
            format!("{name} のフリークエンシーの長さが合いません")
        })?;
        non_negative(raw.frequency, "frequency")?;
    } else {
        ensure(raw.frequency.is_empty(), || format!("{name} にフリークエンシーは使えません"))?;
    }

    // 人口で割り、チャネルごとの、0 を除く中央値で割る
    let mut median = vec![0.0; n];
    let mut positive = Vec::with_capacity(n_geos * n_media_times);
    for (m, median) in median.iter_mut().enumerate() {
        positive.clear();
        for (row, p) in raw.values.chunks_exact(n_media_times * n).zip(population) {
            positive.extend(row.iter().skip(m).step_by(n).map(|v| v / p).filter(|v| *v > 0.0));
        }
        ensure(!positive.is_empty(), || {
            format!("{name} の {m} 番目(0 始まり)のチャネルは、すべて 0 です。取り除いてください")
        })?;
        positive.sort_unstable_by(f64::total_cmp);
        let half = positive.len() / 2;
        *median = if positive.len() % 2 == 1 {
            positive[half]
        } else {
            0.5 * positive[half - 1] + 0.5 * positive[half]
        };
    }
    let mut scaled = raw.values.to_vec();
    for (row, p) in scaled.chunks_exact_mut(n_media_times * n).zip(population) {
        for values in row.chunks_exact_mut(n) {
            values.iter_mut().zip(&median).for_each(|(v, m)| *v /= p * m);
        }
    }

    let spend = if kind.paid {
        non_negative(raw.spend, "spend")?;
        let by_channel = raw.spend.len() == n;
        ensure(by_channel || raw.spend.len() == n_geos * n_times * n, || {
            format!("{name} の費用の長さが合いません")
        })?;
        let mut total = vec![0.0; n];
        for row in raw.spend.chunks_exact(n) {
            total.iter_mut().zip(row).for_each(|(t, v)| *t += v);
        }
        for (m, total) in total.iter().enumerate() {
            // チャネルごとの費用は広告量に比例して配るので、KPI の期間の広告量がないと配れない
            let executed = !by_channel
                || raw.values.chunks_exact(n_media_times * n).enumerate().any(|(g, row)| {
                    row[(n_media_times - n_times) * n..].chunks_exact(n).enumerate().any(
                        |(t, v)| {
                            let f = if kind.rf {
                                raw.frequency
                                    [(g * n_media_times + n_media_times - n_times + t) * n + m]
                            } else {
                                1.0
                            };
                            v[m] * f > 0.0
                        },
                    )
                });
            ensure(*total > 0.0 && executed, || {
                format!("{name} の {m} 番目(0 始まり)のチャネルは、KPI の期間の費用の合計が 0 です")
            })?;
        }
        total
    } else {
        ensure(raw.spend.is_empty(), || format!("{name} に費用は使えません"))?;
        Vec::new()
    };
    let spend_by_cell = if kind.paid && raw.spend.len() == n {
        // チャネルごとの費用は、KPI の期間の広告量(RF はインプレッション)に比例して配る。本家と同じ
        let lead = (n_media_times - n_times) * n;
        let mut units = Vec::with_capacity(n_geos * n_times * n);
        for g in 0..n_geos {
            let row = g * n_media_times * n + lead..(g + 1) * n_media_times * n;
            if kind.rf {
                let pairs = raw.values[row.clone()].iter().zip(&raw.frequency[row]);
                units.extend(pairs.map(|(v, f)| v * f));
            } else {
                units.extend_from_slice(&raw.values[row]);
            }
        }
        let mut sums = vec![0.0; n];
        for row in units.chunks_exact(n) {
            sums.iter_mut().zip(row).for_each(|(s, v)| *s += v);
        }
        for row in units.chunks_exact_mut(n) {
            row.iter_mut().enumerate().for_each(|(m, v)| *v *= spend[m] / sums[m]);
        }
        units
    } else {
        raw.spend.to_vec()
    };

    let hill = expand(&spec.hill, true, n, name)?;
    Ok(PreparedChannels {
        scaled,
        frequency: raw.frequency.to_vec(),
        median,
        spend,
        spend_by_cell,
        total: None,
        hill,
        alpha: Vec::new(),
        ec: Vec::new(),
        eta: Vec::new(),
        slope: Vec::new(),
        effect: Vec::new(),
    })
}

/// ROI の事前分布の既定値
const DEFAULT_ROI: Prior = Prior::LogNormal { loc: 0.2, scale: 0.9 };

/// 売上がわからないときの ROI の事前分布。有料の広告全体の貢献度が、平均 0.4、標準偏差 0.2 になる。
fn total_contribution_prior(kpi: f64, spend: &[f64]) -> Prior {
    let mean = 0.4 * kpi / spend.iter().sum::<f64>();
    let stdev = 0.2 * kpi / spend.iter().map(|s| s * s).sum::<f64>().sqrt();
    let scale = (stdev * stdev / (mean * mean) + 1.0).ln().sqrt();
    let loc = (mean * (-(scale * scale) / 2.0).exp()).ln();
    Prior::LogNormal { loc, scale }
}

/// 事前分布を、チャネルの数に広げる。`roi` は、既定の ROI の事前分布の代わりに使うもの。
fn channel_priors(
    out: &mut PreparedChannels,
    kind: &Kind,
    spec: &ChannelSpec,
    national: bool,
    roi: Option<Prior>,
) -> Result<()> {
    let (name, n) = (kind.name, out.hill.len());
    let named = |p: &str| format!("{name} の {p}");
    out.alpha = priors_in(
        &spec.alpha,
        Prior::Uniform { low: 0.0, high: 1.0 },
        n,
        &named("alpha"),
        [0.0, 1.0],
    )?;
    ensure(!out.alpha.contains(&Prior::Fixed(1.0)), || {
        format!("{name} の alpha を 1 に固定することはできません")
    })?;
    let ec = if kind.rf {
        Prior::ShiftedLogNormal { loc: 0.7, scale: 0.4, shift: 0.1 }
    } else {
        Prior::TruncatedNormal { loc: 0.8, scale: 0.8, low: 0.1, high: 10.0 }
    };
    out.ec = priors_in(&spec.ec, ec, n, &named("ec"), POSITIVE)?;
    let slope = if kind.rf { Prior::LogNormal { loc: 0.7, scale: 0.4 } } else { Prior::Fixed(1.0) };
    out.slope = priors_in(&spec.slope, slope, n, &named("slope"), POSITIVE)?;
    ensure(out.ec.iter().chain(&out.slope).all(|p| *p != Prior::Fixed(0.0)), || {
        format!("{name} の ec と slope は 0 にできません")
    })?;
    ensure(
        kind.rf || out.slope.iter().zip(&out.hill).all(|(s, h)| !h || matches!(s, Prior::Fixed(_))),
        || format!("{name} の傾き slope は固定値だけに対応しています(RF を除く)"),
    )?;
    let eta = priors_in(&spec.eta, half_normal(1.0), n, &named("eta"), POSITIVE)?;
    // 全国モデルでは、地域差の幅は 0 に固定する
    out.eta = if national { vec![Prior::Fixed(0.0); n] } else { eta };
    out.effect = if spec.coefficient {
        priors_in(&spec.beta, half_normal(5.0), n, &named("beta"), ANY)?
    } else {
        let default = match roi {
            Some(roi) => roi,
            None if kind.paid => DEFAULT_ROI,
            None => Prior::Beta { a: 1.0, b: 99.0 },
        };
        let label = named(if kind.paid { "roi" } else { "contribution" });
        // 地域の係数が対数正規なら、増分の対数を取るので、負にはできない
        let range = if national { ANY } else { POSITIVE };
        priors_in(&spec.effect, default, n, &label, range)?
    };
    Ok(())
}

impl Prepared {
    pub fn new(data: &Data, spec: &Spec) -> Result<Self> {
        let population = data.population;
        let (n_geos, n_times, n_media_times) = (population.len(), data.n_times, data.n_media_times);
        ensure(n_geos > 0 && n_times > 0, || "地域か期間がありません".into())?;
        ensure(n_media_times >= n_times, || "広告の期間が KPI の期間より短いです".into())?;
        ensure(population.iter().all(|p| p.is_finite() && *p > 0.0), || {
            "人口は正の値にしてください".into()
        })?;
        let national = n_geos == 1;
        let cells = n_geos * n_times;
        ensure(data.kpi.len() == cells, || "kpi の長さが合いません".into())?;
        non_negative(data.kpi, "kpi")?;

        let revenue_per_kpi = match data.revenue_per_kpi {
            Some(revenue) if !data.kpi_is_revenue => {
                ensure(revenue.len() == cells, || "revenue_per_kpi の長さが合いません".into())?;
                non_negative(revenue, "revenue_per_kpi")?;
                ensure(revenue.iter().any(|v| *v > 0.0), || {
                    "revenue_per_kpi がすべて 0 です".into()
                })?;
                revenue.to_vec()
            }
            _ => vec![1.0; cells],
        };
        let kpi_sum: f64 = data.kpi.iter().sum();
        let total_outcome = data.kpi.iter().zip(&revenue_per_kpi).map(|(k, r)| k * r).sum();

        let mut kpi_scaled: Vec<f64> =
            data.kpi.iter().enumerate().map(|(i, k)| k / population[i / n_times]).collect();
        let (kpi_mean, kpi_stdev) = mean_and_stdev(kpi_scaled.iter().copied());
        for v in &mut kpi_scaled {
            *v = if kpi_stdev == 0.0 { 0.0 } else { (*v - kpi_mean) / kpi_stdev };
        }

        let (knot_locations, knot_weights) = knots(&spec.knots, n_times, national)?;
        let n_knots = knot_locations.len();
        let needs_geo = !national && n_knots == n_times;

        let raw = [data.media, data.rf, data.organic_media, data.organic_rf];
        let specs = [&spec.media, &spec.rf, &spec.organic_media, &spec.organic_rf];
        ensure(raw[0].is_some() || raw[1].is_some(), || "有料の広告がありません".into())?;
        let mut prepared = [None, None, None, None];
        for (((out, raw), kind), spec) in prepared.iter_mut().zip(&raw).zip(&KINDS).zip(specs) {
            if let Some(raw) = raw {
                let c = channels(raw, kind, spec, population, n_times, n_media_times)?;
                let dims = [n_geos, n_media_times, c.hill.len()];
                check_variation(&c.scaled, dims, kind.name, needs_geo)?;
                *out = Some(c);
            }
        }

        // 売上がわからず、有料の広告がすべて既定の ROI なら、全体の貢献度から ROI の事前分布を決める
        let default_roi: Vec<bool> = specs[..2]
            .iter()
            .map(|s| !s.coefficient && matches!(s.effect[..], [] | [DEFAULT_ROI]))
            .collect();
        let mut roi = None;
        if !data.kpi_is_revenue && data.revenue_per_kpi.is_none() {
            if raw[..2].iter().zip(&default_roi).all(|(raw, &d)| raw.is_none() || d) {
                let spend: Vec<f64> =
                    prepared[..2].iter().flatten().flat_map(|c| c.spend.clone()).collect();
                roi = Some(total_contribution_prior(kpi_sum, &spend));
            } else {
                for ((raw, &default), kind) in raw.iter().zip(&default_roi).zip(&KINDS) {
                    ensure(raw.is_none() || !default, || {
                        format!(
                            "売上がわからないので、{} の ROI の事前分布を指定してください",
                            kind.name
                        )
                    })?;
                }
            }
        }

        // ROI か貢献度に置くと、増分を成果の大きさから解くので、KPI が動かないと計算できない
        let mut by_total = false;
        for ((out, kind), spec) in prepared.iter_mut().zip(&KINDS).zip(specs) {
            let Some(c) = out else { continue };
            // 既定の ROI を使う種類は、全体の貢献度から決めたものに差し替える
            let replaced = roi.filter(|_| kind.paid);
            let mut spec = spec.clone();
            if replaced.is_some() {
                spec.effect.clear();
            }
            channel_priors(c, kind, &spec, national, replaced)?;
            if !spec.coefficient {
                by_total = true;
                c.total = Some(if kind.paid {
                    c.spend.clone()
                } else {
                    vec![total_outcome; c.hill.len()]
                });
            }
        }

        let n_controls = columns(data.controls, cells, "controls")?;
        ensure(data.controls.iter().all(|v| v.is_finite()), || {
            "controls に有限でない値があります".into()
        })?;
        let by_population =
            expand(&spec.population_scaled_controls, false, n_controls, "controls の人口の指定")?;
        let controls = standardize(data.controls, population, n_times, &by_population);
        check_variation(&controls.values, [n_geos, n_times, n_controls], "controls", needs_geo)?;

        let n_non_media = columns(data.non_media, cells, "non_media")?;
        let non_media = if n_non_media == 0 {
            None
        } else {
            let (s, n) = (&spec.non_media, n_non_media);
            ensure(data.non_media.iter().all(|v| v.is_finite()), || {
                "non_media に有限でない値があります".into()
            })?;
            let by_population = expand(&s.population_scaled, false, n, "non_media の人口の指定")?;
            let scaled = standardize(data.non_media, population, n_times, &by_population);
            check_variation(&scaled.values, [n_geos, n_times, n], "non_media", needs_geo)?;
            let baseline = expand(&s.baseline, Baseline::Min, n, "non_media の基準の値")?;
            let baseline: Vec<f64> =
                baseline
                    .iter()
                    .enumerate()
                    .map(|(c, baseline)| {
                        let values = data.non_media.iter().skip(c).step_by(n).enumerate();
                        let values = values.map(|(i, v)| {
                            if by_population[c] { v / population[i / n_times] } else { *v }
                        });
                        let value = match *baseline {
                            Baseline::Min => values.fold(f64::INFINITY, f64::min),
                            Baseline::Max => values.fold(f64::NEG_INFINITY, f64::max),
                            Baseline::Value(v) => v,
                        };
                        (value - scaled.means[c]) / scaled.stdevs[c]
                    })
                    .collect();
            ensure(baseline.iter().all(|v| v.is_finite()), || {
                "non_media の基準の値が有限ではありません".into()
            })?;
            let (effect, name, default) = if s.coefficient {
                (&s.gamma, "gamma_n", normal())
            } else {
                by_total = true;
                let beta = Prior::TruncatedNormal { loc: 0.0, scale: 0.1, low: -1.0, high: 1.0 };
                (&s.contribution, "contribution_n", beta)
            };
            let effect = priors_in(effect, default, n, name, ANY)?;
            let xi = priors_in(&s.xi, half_normal(5.0), n, "xi_n", POSITIVE)?;
            let xi = if national { vec![Prior::Fixed(0.0); n] } else { xi };
            let (values, coefficient) = (data.non_media.to_vec(), s.coefficient);
            Some(PreparedNonMedia { scaled, values, baseline, coefficient, effect, xi })
        };

        ensure(!by_total || mean_and_stdev(kpi_scaled.iter().copied()).1 >= 1e-4, || {
            "KPI が一定なので、ROI や貢献度の事前分布は使えません".into()
        })?;

        let baseline_geo = match spec.baseline_geo {
            Some(g) => g,
            // 人口が同じなら、先の地域
            None => (1..n_geos)
                .fold(0, |best, g| if population[g] > population[best] { g } else { best }),
        };
        ensure(baseline_geo < n_geos, || format!("基準の地域の番号が範囲外です: {baseline_geo}"))?;

        let tau = priors_in(&spec.tau, normal(), n_geos - 1, "tau_g_excl_baseline", ANY)?;
        let xi = priors_in(&spec.xi_c, half_normal(5.0), n_controls, "xi_c", POSITIVE)?;
        let sigma = spec.sigma.unwrap_or(half_normal(5.0));
        let priors = Priors {
            knots: priors_in(&spec.knot_values, normal(), n_knots, "knot_values", ANY)?,
            sigma: priors_in(&[sigma], sigma, 1, "sigma", POSITIVE)?[0],
            tau,
            gamma: priors_in(&spec.gamma_c, normal(), n_controls, "gamma_c", ANY)?,
            xi: if national { vec![Prior::Fixed(0.0); n_controls] } else { xi },
        };

        let [media, rf, organic_media, organic_rf] = prepared;
        Ok(Self {
            n_geos,
            n_times,
            n_media_times,
            max_lag: spec.max_lag,
            kpi: data.kpi.to_vec(),
            kpi_scaled,
            kpi_mean,
            kpi_stdev,
            population: population.to_vec(),
            revenue_per_kpi,
            total_outcome,
            media,
            rf,
            organic_media,
            organic_rf,
            controls,
            non_media,
            knot_locations,
            knot_weights,
            baseline_geo,
            priors,
        })
    }

    /// 前処理した値から、推定するモデルを作る。
    pub fn model(&self) -> Result<Model> {
        let error = |e: &dyn fmt::Display| DataError(e.to_string());
        let outcome: Vec<f64> = self
            .revenue_per_kpi
            .iter()
            .enumerate()
            .map(|(i, r)| r * self.population[i / self.n_times] * self.kpi_stdev)
            .collect();
        let mut treatments = Vec::new();
        for c in
            [&self.media, &self.rf, &self.organic_media, &self.organic_rf].into_iter().flatten()
        {
            let shape = [self.n_geos, self.n_media_times, c.hill.len()];
            let media = if c.frequency.is_empty() {
                Media::new(&c.scaled, shape, self.n_times, self.max_lag)
                    .and_then(|m| m.with_saturation(&c.hill))
            } else {
                let (n_times, max_lag) = (self.n_times, self.max_lag);
                Media::reach_frequency(&c.scaled, &c.frequency, &c.hill, shape, n_times, max_lag)
            };
            treatments.push(Treatment {
                media: media.map_err(|e| error(&e))?,
                total: c.total.as_deref(),
                alpha: c.alpha.clone(),
                ec: c.ec.clone(),
                eta: c.eta.clone(),
                slope: c.slope.clone(),
                effect: c.effect.clone(),
            });
        }
        let non_media = self.non_media.as_ref().map(|n| NonMedia {
            values: &n.scaled.values,
            contribution: (!n.coefficient).then_some((&n.baseline[..], self.total_outcome)),
            effect: n.effect.clone(),
            xi: n.xi.clone(),
        });
        Model::new(Inputs {
            kpi: &self.kpi_scaled,
            treatments,
            controls: &self.controls.values,
            non_media,
            knot_weights: &self.knot_weights,
            baseline_geo: self.baseline_geo,
            outcome_per_kpi: Some(&outcome),
            priors: self.priors.clone(),
        })
        .map_err(|e| error(&e))
    }
}

//! 予算最適化。本家の `BudgetOptimizer.optimize` に当たる。
//!
//! 費用を一定の刻みで増やした表を作り、全チャネルを下限から始めて、追加の費用あたりの増分が
//! 最大の一手を選び続ける。配列は `[行][チャネル]` で、チャネルは有料の広告、RF の順。
//! 合成した [`Analysis`](フルファネル)にも、そのまま使う。

use std::thread;

use crate::{Analysis, DataError, Selection, Stats, analysis::Job, analysis::threads, summarize};

/// 本家が限界 ROI で費用を増やす割合
const INCREASE: f64 = 0.01;
/// 格子の行の上限。`gtol` が小さすぎるときに、メモリを使い切らないようにする
const MAX_ROWS: f64 = 1e7;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scenario {
    /// 予算固定。`None` なら、選んだ地域と期間の実績の合計
    FixedBudget(Option<f64>),
    /// 合計の ROI がこの値を保つ限り、費用を増やす
    TargetRoi(f64),
    /// 限界 ROI がこの値以上の一手だけ、費用を増やす
    TargetMroi(f64),
}

/// [`Analysis::optimize`] の設定。既定値は本家と同じ。
#[derive(Debug, Clone, Copy)]
pub struct OptimizeOptions<'a> {
    pub scenario: Scenario,
    /// 地域、期間、KPI か成果か。ほかの項目は使わない。期間を選んでも、広告量は全期間が変わる
    pub selection: Selection<'a>,
    /// `[有料のチャネル]` 予算の配分の中心。合計は 1。`None` なら実績の割合
    pub pct_of_spend: Option<&'a [f64]>,
    /// 中心から減らせる割合(0 から 1)。長さ 1 なら全チャネルに同じ値。空なら、予算固定は 0.3、
    /// 目標ありは 1
    pub spend_constraint_lower: &'a [f64],
    /// 中心から増やせる割合。扱いは下限と同じ
    pub spend_constraint_upper: &'a [f64],
    /// 格子の刻みを決める、予算の相対誤差
    pub gtol: f64,
    /// RF を、ROI が最大のフリークエンシーにする
    pub use_optimal_frequency: bool,
    /// 最適なフリークエンシーを探す上限。`None` ならデータの最大
    pub max_frequency: Option<f64>,
    /// 信用区間の幅
    pub level: f64,
}

impl Default for OptimizeOptions<'_> {
    fn default() -> Self {
        Self {
            scenario: Scenario::FixedBudget(None),
            selection: Selection::default(),
            pct_of_spend: None,
            spend_constraint_lower: &[],
            spend_constraint_upper: &[],
            gtol: 0.0001,
            use_optimal_frequency: true,
            max_frequency: None,
            level: 0.9,
        }
    }
}

/// ある配分での指標。列は `[有料のチャネル]`。
#[derive(Debug, Clone)]
pub struct Allocation {
    pub spend: Vec<f64>,
    /// 割合(0 から 1)
    pub pct_of_spend: Vec<f64>,
    pub incremental: Vec<Stats>,
    pub effectiveness: Vec<Stats>,
    pub roi: Vec<Stats>,
    pub mroi: Vec<Stats>,
    pub cpik: Vec<Stats>,
    pub budget: f64,
    /// 増分の事後平均の合計
    pub total_incremental: f64,
    pub total_roi: f64,
    /// サンプルごとの「予算 ÷ 増分の合計」の平均
    pub total_cpik: f64,
    pub profit: f64,
}

/// 費用と増分の事後平均の表。チャネルの上限より先の行は NaN。
#[derive(Debug, Clone)]
pub struct Grid {
    /// 費用の刻み
    pub step: f64,
    pub rows: usize,
    /// `[行][チャネル]`
    pub spend: Vec<f64>,
    /// `[行][チャネル]`
    pub incremental: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Optimization {
    /// 中心の配分(刻みに丸めたもの)。RF は実績のフリークエンシー
    pub nonoptimized: Allocation,
    /// 同じ配分で、RF を最適なフリークエンシーにしたもの。最適化しないときは `None`
    pub nonoptimized_at_optimal_frequency: Option<Allocation>,
    pub optimized: Allocation,
    pub grid: Grid,
    /// `[有料の RF]` 使った最適なフリークエンシー
    pub optimal_frequency: Option<Vec<f64>>,
    /// 反応曲線の費用の倍率。[`Analysis::response_curves`] に渡す
    pub curve_multipliers: Vec<f64>,
    /// `[有料の RF]` 反応曲線のフリークエンシー。[`Selection::frequency`] に渡す。
    /// `max_frequency` を指定しても、本家と同じくデータの最大まで探した値
    pub curve_frequency: Option<Vec<f64>>,
    /// ここから下は、条件の記録。反応曲線とレポートを、同じ条件で作るため
    pub scenario: Scenario,
    /// `[有料のチャネル]` 費用の下限
    pub spend_lower: Vec<f64>,
    /// `[有料のチャネル]` 費用の上限
    pub spend_upper: Vec<f64>,
    /// 選んだ地域の番号
    pub geos: Vec<usize>,
    /// 選んだ期間の番号
    pub times: Vec<usize>,
    /// 成果でなく KPI で見たか
    pub kpi: bool,
}

/// NumPy の `round(x, -桁)` と同じ
fn round_to(x: f64, step: f64) -> f64 {
    (x / step).round_ties_even() * step
}

impl Analysis<'_> {
    pub fn optimize(&self, options: &OptimizeOptions) -> Result<Optimization, DataError> {
        let fail = |message: &str| Err(DataError(message.into()));
        let n = self.n_paid();
        if n == 0 {
            return fail("有料の広告がありません");
        }
        let sel = Selection { by_geo: false, by_time: false, frequency: None, ..options.selection };
        let chosen = self.choose(&sel)?;
        let history = self.spend(&sel)?;
        let total: f64 = history.iter().sum();
        if total <= 0.0 {
            return fail("選んだ地域と期間に費用がありません");
        }

        let fixed = matches!(options.scenario, Scenario::FixedBudget(_));
        let budget = match options.scenario {
            Scenario::FixedBudget(Some(budget)) => budget,
            Scenario::TargetRoi(v) | Scenario::TargetMroi(v) if !(v.is_finite() && v >= 0.0) => {
                return fail("目標は 0 以上の値です");
            }
            _ => total,
        };
        if !(budget.is_finite() && budget > 0.0) {
            return fail("予算は正の値です");
        }
        if !(options.gtol > 0.0 && options.gtol < 1.0) {
            return fail("gtol は 0 より大きく 1 より小さい値です");
        }
        let pct = match options.pct_of_spend {
            Some(p) => {
                let sum: f64 = p.iter().sum();
                if p.len() != n || !p.iter().all(|p| *p >= 0.0) || (sum - 1.0).abs() > 0.001 {
                    return fail("費用の割合は、有料のチャネルの数だけあり、合計が 1 です");
                }
                p.to_vec()
            }
            None => history.iter().map(|s| s / total).collect(),
        };
        let constraint = |values: &[f64], max: f64| -> Result<Vec<f64>, DataError> {
            let default = if fixed { 0.3 } else { 1.0 };
            let values = if values.is_empty() { &[default][..] } else { values };
            if !(values.len() == 1 || values.len() == n)
                || !values.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= max)
            {
                return Err(DataError(
                    "費用の制約は、1つかチャネルの数だけの 0 以上の値です(下限は 1 以下)".into(),
                ));
            }
            Ok((0..n).map(|i| values[i % values.len()]).collect())
        };
        let below = constraint(options.spend_constraint_lower, 1.0)?;
        let above = constraint(options.spend_constraint_upper, f64::MAX)?;

        let tolerance = budget * options.gtol;
        let step = if tolerance < 1.0 { 1.0 } else { 10f64.powi(tolerance.log10() as i32 + 1) };
        let center: Vec<f64> = pct.iter().map(|p| budget * p).collect();
        let lower: Vec<f64> =
            center.iter().zip(&below).map(|(c, b)| round_to((1.0 - b) * c, step)).collect();
        let upper: Vec<f64> =
            center.iter().zip(&above).map(|(c, a)| round_to((1.0 + a) * c, step)).collect();
        let rounded: Vec<f64> = center.iter().map(|c| round_to(*c, step)).collect();

        let has_rf = self.data.rf.is_some();
        let search = |max| -> Result<Option<Vec<f64>>, DataError> {
            if !(has_rf && options.use_optimal_frequency) {
                return Ok(None);
            }
            Ok(Some(self.frequency_search(&sel, options.level, max)?.optimal))
        };
        let frequency = search(options.max_frequency)?;
        let curve_frequency = match options.max_frequency {
            Some(_) => search(None)?,
            None => frequency.clone(),
        };

        // 費用を広告量の倍率にする。実績の費用が 0 のチャネルは 0
        let ratio = |spend: f64, j: usize| if history[j] == 0.0 { 0.0 } else { spend / history[j] };
        let columns: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let points = (upper[j] - lower[j]) / step;
                if points >= MAX_ROWS {
                    return Err(DataError("格子が大きすぎます。gtol を大きくしてください".into()));
                }
                Ok((0..=points as usize).map(|i| lower[j] + i as f64 * step).collect())
            })
            .collect::<Result<_, _>>()?;
        let n_media = self.n_media();
        let multipliers: Vec<Vec<f64>> =
            (0..n_media).map(|j| columns[j].iter().map(|&s| ratio(s, j)).collect()).collect();
        let mut incremental = self.media_grid(&sel, &chosen.groups[0], &chosen.times, &multipliers);
        if n > n_media {
            // RF の増分は費用に比例する。上限の1点から求めて、丸めの違いで順が変わらないようにする
            let mut scales = vec![1.0; self.n_ad_channels()];
            for j in n_media..n {
                scales[j] = ratio(upper[j], j);
            }
            let scales = [scales];
            let job = Job {
                n_channels: n,
                frequency: frequency.as_deref(),
                ..self.job(&sel, &chosen.groups[0], &chosen.times, &scales)
            };
            let folded = self.fold(&job);
            for j in n_media..n {
                let sum: f64 = folded.chunks_exact(n).map(|v| v[j]).sum();
                let top = *columns[j].last().expect("下限がある");
                let roi = if top == 0.0 { 0.0 } else { sum / self.samples.len() as f64 / top };
                incremental.push(columns[j].iter().map(|s| roi * s).collect());
            }
        }

        // 固定の予算は、丸めた配分の合計
        let limit = fixed.then(|| rounded.iter().sum());
        let best = grid_search(&columns, &incremental, options.scenario, limit);

        let impressions = self.impressions(&sel)?;
        let allocation = |spend: &[f64], frequency: Option<&[f64]>| {
            let ratios: Vec<f64> = (0..n).map(|j| ratio(spend[j], j)).collect();
            let mut scales = vec![vec![1.0; self.n_ad_channels()]; 2];
            for j in 0..n {
                scales[0][j] = ratios[j];
                scales[1][j] = ratios[j] * (1.0 + INCREASE);
            }
            let job = Job {
                n_channels: n,
                frequency,
                ..self.job(&sel, &chosen.groups[0], &chosen.times, &scales)
            };
            let impressions: Vec<f64> = (0..n).map(|j| ratios[j] * impressions[j]).collect();
            allocate(spend, &impressions, &self.fold(&job), options.level)
        };
        let nonoptimized = allocation(&rounded, None);
        let at_optimal = frequency.as_deref().map(|f| allocation(&rounded, Some(f)));
        let optimized = allocation(&best, frequency.as_deref());

        // 反応曲線は、0 から、上限の制約(丸める前)か 2 倍の大きいほうまでを 0.01 刻み
        let top = (0..n).map(|j| (1.0 + above[j]) * ratio(rounded[j], j)).fold(f64::MIN, f64::max);
        let top = (top + 0.5).max(2.0);
        let curve_multipliers =
            (0..(top / 0.01).ceil() as usize).map(|i| i as f64 * 0.01).collect();

        let rows = columns.iter().map(Vec::len).max().unwrap_or(0);
        let table = |values: &[Vec<f64>]| -> Vec<f64> {
            (0..rows)
                .flat_map(|r| values.iter().map(move |c| c.get(r).copied().unwrap_or(f64::NAN)))
                .collect()
        };
        Ok(Optimization {
            nonoptimized,
            nonoptimized_at_optimal_frequency: at_optimal,
            optimized,
            grid: Grid { step, rows, spend: table(&columns), incremental: table(&incremental) },
            optimal_frequency: frequency,
            curve_multipliers,
            curve_frequency,
            scenario: options.scenario,
            spend_lower: lower,
            spend_upper: upper,
            geos: chosen.groups.concat(),
            times: chosen.times,
            kpi: sel.kpi,
        })
    }

    /// 広告(RF でない)の、倍率ごとの増分の事後平均 `[チャネル][行]`。
    ///
    /// Adstock は1回だけかけ、倍率ごとには Hill の加重和だけを求める。指名検索を通る分も、
    /// その Adstock を重みの側にかければ同じ形になる。サンプルごとの値は持たない。
    fn media_grid(
        &self,
        sel: &Selection,
        geos: &[usize],
        times: &[usize],
        multipliers: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let zeros = || multipliers.iter().map(|m| vec![0.0; m.len()]).collect::<Vec<_>>();
        if multipliers.is_empty() {
            return zeros();
        }
        let weights = self.weights(sel.kpi);
        let n_times = self.data.n_times;
        let n_samples = self.samples.len();
        let chunk = n_samples.div_ceil(threads());
        let part = |start: usize| {
            let mut out = zeros();
            let (mut a, mut w) = (vec![0.0; n_times], vec![0.0; n_times]);
            let mut work = Work::default();
            for s in start..(start + chunk).min(n_samples) {
                let sample = &self.samples[s];
                for (j, (multipliers, out)) in multipliers.iter().zip(&mut out).enumerate() {
                    let link = self.funnel.as_ref().and_then(|f| Some((f, f.links[j]?)));
                    for &g in geos {
                        let beta = self.beta(sample, j, g);
                        w.fill(0.0);
                        for &t in times {
                            w[t] = weights[g * n_times + t];
                        }
                        let i = j * self.data.n_geos + g;
                        let p = &sample.params[j];
                        let hill = self.paid_channel(j).1.hill[j];
                        self.media().adstock(i, p.alpha, &mut a);
                        w.iter_mut().for_each(|w| *w *= beta);
                        work.add(&a, &w, hill, p, multipliers, out);

                        let Some((f, i)) = link else { continue };
                        // 指名検索の Adstock の転置を、重みにかける
                        w.fill(0.0);
                        for &t in times {
                            w[n_times - 1 - t] = weights[g * n_times + t];
                        }
                        let reversed = w.clone();
                        self.through_mediator(f, s, g, &reversed, 1.0, &mut w);
                        w.reverse();
                        let first = f.first;
                        let s1 = &first.samples[s];
                        let (_, c, m) = first.paid_channel(i);
                        first.media().adstock(m * self.data.n_geos + g, s1.params[i].alpha, &mut a);
                        let beta = first.beta(s1, i, g);
                        w.iter_mut().for_each(|w| *w *= beta);
                        work.add(&a, &w, c.hill[m], &s1.params[i], multipliers, out);
                    }
                }
            }
            out
        };
        let parts: Vec<Vec<Vec<f64>>> = thread::scope(|scope| {
            let jobs: Vec<_> = (0..n_samples)
                .step_by(chunk)
                .map(|start| scope.spawn(move || part(start)))
                .collect();
            jobs.into_iter().map(|j| j.join().expect("格子のスレッドが止まりました")).collect()
        });
        let mut out = zeros();
        for part in parts {
            for (out, part) in out.iter_mut().zip(part) {
                out.iter_mut().zip(part).for_each(|(out, v)| *out += v);
            }
        }
        out.iter_mut().flatten().for_each(|v| *v /= n_samples as f64);
        out
    }
}

/// [`Work::add`] の作業用
#[derive(Default)]
struct Work {
    values: Vec<f64>,
    weights: Vec<f64>,
    scales: Vec<f64>,
}

impl Work {
    /// `out[k] += Σ_t w[t] × Hill(倍率[k] × a[t])`
    fn add(
        &mut self,
        a: &[f64],
        w: &[f64],
        hill: bool,
        p: &crate::ChannelParams,
        multipliers: &[f64],
        out: &mut [f64],
    ) {
        if !hill {
            let sum: f64 = a.iter().zip(w).map(|(a, w)| a * w).sum();
            out.iter_mut().zip(multipliers).for_each(|(out, k)| *out += k * sum);
            return;
        }
        let power = |v: f64| if p.slope == 1.0 { v } else { v.powf(p.slope) };
        self.values.clear();
        self.weights.clear();
        for (&a, &w) in a.iter().zip(w) {
            if w != 0.0 {
                self.values.push(power(a));
                self.weights.push(w);
            }
        }
        self.scales.clear();
        self.scales.extend(multipliers.iter().map(|&k| power(k)));
        hill_sums(&self.values, &self.weights, power(p.ec), &self.scales, out);
    }
}

/// 倍率を8個ずつまとめて、SIMD にする
fn hill_sums(a: &[f64], w: &[f64], ec: f64, scales: &[f64], out: &mut [f64]) {
    fn block<const N: usize>(a: &[f64], w: &[f64], ec: f64, k: &[f64; N], out: &mut [f64; N]) {
        let mut sum = [0.0; N];
        for (&a, &w) in a.iter().zip(w) {
            for i in 0..N {
                let v = k[i] * a;
                sum[i] += w * (v / (v + ec));
            }
        }
        for i in 0..N {
            out[i] += sum[i];
        }
    }
    let (blocks, rest) = scales.as_chunks::<8>();
    let (out_blocks, out_rest) = out.as_chunks_mut::<8>();
    for (k, out) in blocks.iter().zip(out_blocks) {
        block(a, w, ec, k, out);
    }
    for (k, out) in rest.iter().zip(out_rest) {
        block(a, w, ec, &[*k], std::array::from_mut(out));
    }
}

/// `limit` は固定の予算。チャネルごとの列は、費用の小さい順
fn grid_search(
    spend: &[Vec<f64>],
    incremental: &[Vec<f64>],
    scenario: Scenario,
    limit: Option<f64>,
) -> Vec<f64> {
    let n = spend.len();
    let mut current: Vec<f64> = spend.iter().map(|c| c[0]).collect();
    let mut outcome: Vec<f64> = incremental.iter().map(|c| c[0]).collect();
    let slope = |j: usize, row: usize, from: f64, value: f64| {
        let step = spend[j][row] - from;
        if step == 0.0 { 0.0 } else { (incremental[j][row] - value) / step }
    };
    let mut roi: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..spend[j].len()).map(|r| slope(j, r, current[j], outcome[j])).collect())
        .collect();
    // 浮動小数点の誤差だけの違いは同じとみなすように、最大の値から見て8桁に丸める
    let largest = roi
        .iter()
        .flat_map(|c| &c[1..])
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    let magnitude = if largest == 0.0 { 0 } else { largest.log10().floor() as i32 };
    let unit = 10f64.powi((8 - magnitude).max(8));
    let round = |v: f64| (v * unit).round_ties_even() / unit;
    for column in &mut roi {
        // 下限の行は候補にしない
        column[0] = f64::NAN;
        column.iter_mut().for_each(|v| *v = round(*v));
    }
    // 列の最大の、最初の行
    let top = |column: &[f64]| {
        let mut best: Option<(f64, usize)> = None;
        for (row, &v) in column.iter().enumerate() {
            if !v.is_nan() && best.is_none_or(|(b, _)| v > b) {
                best = Some((v, row));
            }
        }
        best
    };
    let mut tops: Vec<_> = roi.iter().map(|c| top(c)).collect();
    loop {
        // 同じ値なら、行が小さいもの、次にチャネルが先のもの
        let mut best: Option<(f64, usize, usize)> = None;
        for (j, t) in tops.iter().enumerate() {
            if let &Some((v, row)) = t
                && best.is_none_or(|(b, r, _)| v > b || (v == b && row < r))
            {
                best = Some((v, row, j));
            }
        }
        let Some((value, row, j)) = best else { break };
        let previous = (current[j], outcome[j]);
        (current[j], outcome[j]) = (spend[j][row], incremental[j][row]);
        let exceeds = match (scenario, limit) {
            (Scenario::TargetRoi(target), _) => {
                let total = outcome.iter().sum::<f64>() / current.iter().sum::<f64>();
                total < target && value < round(total)
            }
            (Scenario::TargetMroi(target), _) => value < target,
            (Scenario::FixedBudget(_), limit) => {
                current.iter().sum::<f64>() > limit.expect("固定の予算")
            }
        };
        if exceeds {
            (current[j], outcome[j]) = previous;
            if limit.is_none() {
                break;
            }
            // このチャネルの、これより大きい一手も予算を超える
            roi[j][row..].fill(f64::NAN);
        } else {
            roi[j][..=row].fill(f64::NAN);
            for r in row + 1..spend[j].len() {
                roi[j][r] = round(slope(j, r, current[j], outcome[j]));
            }
        }
        tops[j] = top(&roi[j]);
    }
    current
}

/// `folded` は `[サンプル][そのまま, 増やした][チャネル]` の増分。
fn allocate(spend: &[f64], impressions: &[f64], folded: &[f64], level: f64) -> Allocation {
    let n = spend.len();
    let budget: f64 = spend.iter().sum();
    let mut samples = vec![0.0; folded.len() / (2 * n)];
    let mut column = |f: &dyn Fn(&[f64], usize) -> f64| -> Vec<Stats> {
        (0..n)
            .map(|j| {
                let values = folded.chunks_exact(2 * n).map(|v| f(v, j));
                samples.iter_mut().zip(values).for_each(|(s, v)| *s = v);
                summarize(&mut samples, level)
            })
            .collect()
    };
    let incremental = column(&|v, j| v[j]);
    let effectiveness = column(&|v, j| v[j] / impressions[j]);
    let roi = column(&|v, j| v[j] / spend[j]);
    let mroi = column(&|v, j| (v[n + j] - v[j]) / (spend[j] * INCREASE));
    let cpik = column(&|v, j| spend[j] / v[j]);
    let total_incremental: f64 = incremental.iter().map(|s| s.mean).sum();
    let (sum, count) = folded
        .chunks_exact(2 * n)
        .map(|v| budget / v[..n].iter().sum::<f64>())
        .filter(|v| !v.is_nan())
        .fold((0.0, 0), |(s, c), v| (s + v, c + 1));
    let whole = if budget > 0.0 { budget } else { 1.0 };
    Allocation {
        spend: spend.to_vec(),
        pct_of_spend: spend.iter().map(|s| s / whole).collect(),
        incremental,
        effectiveness,
        roi,
        mroi,
        cpik,
        budget,
        total_incremental,
        total_roi: total_incremental / budget,
        total_cpik: sum / f64::from(count),
        profit: total_incremental - budget,
    }
}

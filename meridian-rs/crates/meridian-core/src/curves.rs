//! 反応曲線、Adstock と Hill の曲線、RF の最適なフリークエンシー。

use crate::{
    Analysis, ChannelParams, DataError, Selection, Stats, analysis::Job, stats::summarize_columns,
    summarize,
};

/// 本家の `response_curves`。有料のチャネルを、選んだ地域と期間の合計で見る。
#[derive(Debug, Clone)]
pub struct ResponseCurves {
    /// `[倍率][チャネル]` 費用
    pub spend: Vec<f64>,
    /// `[倍率][チャネル]` 増分の成果。本家は中央値を出さない
    pub incremental: Vec<Stats>,
}

/// 本家の `adstock_decay`。
#[derive(Debug, Clone)]
pub struct AdstockDecay {
    /// 経過した期間の数。整数の間も刻む
    pub lags: Vec<f64>,
    /// `[経過][広告のチャネル]` 正規化していない減衰の重み
    pub effect: Vec<Stats>,
}

/// 本家の `hill_curves`(ヒストグラムを除く)。
#[derive(Debug, Clone)]
pub struct HillCurves {
    /// `[点][広告のチャネル]` 横軸。広告は人口あたりの広告量、RF はフリークエンシー
    pub x: Vec<f64>,
    /// `[点][広告のチャネル]` 飽和の度合い。Hill を使わないチャネルも、ec と傾きから出る
    pub saturation: Vec<Stats>,
}

/// 本家の `optimal_freq`。最適な値での指標は、[`Selection::frequency`] に `optimal` を渡して
/// [`Analysis::summary`] で求める。
#[derive(Debug, Clone)]
pub struct OptimalFrequency {
    /// 調べたフリークエンシー
    pub grid: Vec<f64>,
    /// `[値][有料の RF]` そのフリークエンシーでの ROI
    pub roi: Vec<Stats>,
    /// `[有料の RF]` ROI の事後平均が最大の値。Hill がなければ ROI は変わらないので、最初の値
    pub optimal: Vec<f64>,
}

const HILL_POINTS: usize = 500;

impl Analysis<'_> {
    /// 費用(と広告量)を `multipliers` 倍にしたときの増分。`sel` の `by_geo` と `by_time` は使わない。
    pub fn response_curves(
        &self,
        sel: &Selection,
        multipliers: &[f64],
        by_reach: bool,
        level: f64,
    ) -> Result<ResponseCurves, DataError> {
        if multipliers.is_empty() || !multipliers.iter().all(|m| m.is_finite() && *m >= 0.0) {
            return Err(DataError("倍率は 0 以上の値です".into()));
        }
        let sel = Selection { by_geo: false, by_time: false, ..*sel };
        let chosen = self.choose(&sel)?;
        let n = self.n_paid();
        let scales: Vec<Vec<f64>> =
            multipliers.iter().map(|&m| vec![m; self.n_ad_channels()]).collect();
        let job = Job {
            by_reach,
            n_channels: n,
            ..self.job(&sel, &chosen.groups[0], &chosen.times, &scales)
        };
        let folded = self.fold(&job);
        let incremental = summarize_columns(&folded, multipliers.len() * n, level);
        let total = self.spend(&sel)?;
        let spend = multipliers.iter().flat_map(|m| total.iter().map(move |s| m * s)).collect();
        Ok(ResponseCurves { spend, incremental })
    }

    /// 広告の効果が時間とともに減る様子。
    pub fn adstock_decay(&self, level: f64) -> AdstockDecay {
        let max_lag = self.data.max_lag.max(1);
        // 本家と同じ刻み。1期間を5つに分け、全体で 1000 点まで
        let per_period = (1000 / max_lag).clamp(1, 5);
        let step = 1.0 / per_period as f64;
        let lags: Vec<f64> = (0..max_lag * per_period).map(|i| i as f64 * step).collect();
        let mut samples = vec![0.0; self.samples.len()];
        let mut effect = Vec::with_capacity(lags.len() * self.n_ad_channels());
        for &lag in &lags {
            for j in 0..self.n_ad_channels() {
                for (out, s) in samples.iter_mut().zip(&self.samples) {
                    *out = s.params[j].alpha.powf(lag);
                }
                effect.push(summarize(&mut samples, level));
            }
        }
        AdstockDecay { lags, effect }
    }

    /// Hill の曲線。横軸は、0 からデータの最大まで。
    pub fn hill_curves(&self, level: f64) -> HillCurves {
        let d = self.data;
        let kinds = [&d.media, &d.rf, &d.organic_media, &d.organic_rf];
        // チャネルごとの (横軸の最大、軸の単位)
        let ranges: Vec<(f64, f64)> = kinds
            .into_iter()
            .flatten()
            .flat_map(|c| {
                let rf = !c.frequency.is_empty();
                let values = if rf { &c.frequency } else { &c.scaled };
                let n = c.hill.len();
                (0..n).map(move |m| {
                    let max = values.iter().skip(m).step_by(n).copied().fold(0.0, f64::max);
                    (max, if rf { 1.0 } else { c.median[m] })
                })
            })
            .collect();
        let mut samples = vec![0.0; self.samples.len()];
        let mut x = Vec::with_capacity(HILL_POINTS * ranges.len());
        let mut saturation = Vec::with_capacity(HILL_POINTS * ranges.len());
        for i in 0..HILL_POINTS {
            for (j, &(max, unit)) in ranges.iter().enumerate() {
                let last = HILL_POINTS - 1;
                let at = if i == last { max } else { i as f64 * (max / last as f64) };
                for (out, s) in samples.iter_mut().zip(&self.samples) {
                    let p = &s.params[j];
                    let power = at.powf(p.slope);
                    *out = power / (power + p.ec.powf(p.slope));
                }
                x.push(at * unit);
                saturation.push(summarize(&mut samples, level));
            }
        }
        HillCurves { x, saturation }
    }

    /// 有料の RF の、ROI が最大になるフリークエンシー。1 からデータの最大まで 0.1 刻みで調べる。
    /// `sel` の `by_geo`、`by_time`、`frequency` は使わない。
    pub fn optimal_frequency(
        &self,
        sel: &Selection,
        level: f64,
    ) -> Result<OptimalFrequency, DataError> {
        self.frequency_search(sel, level, None)
    }

    /// 調べる上限を指定できる版。`None` ならデータの最大。
    pub(crate) fn frequency_search(
        &self,
        sel: &Selection,
        level: f64,
        max_frequency: Option<f64>,
    ) -> Result<OptimalFrequency, DataError> {
        let (Some(rf), Some(impressions)) = (&self.data.rf, &self.rf_impressions) else {
            return Err(DataError("リーチとフリークエンシーの広告がありません".into()));
        };
        let sel = Selection { by_geo: false, by_time: false, frequency: None, ..*sel };
        let chosen = self.choose(&sel)?;
        let max = max_frequency.unwrap_or_else(|| rf.frequency.iter().copied().fold(0.0, f64::max));
        // NumPy の arange と同じ値にする
        let step = 1.1 - 1.0;
        let grid: Vec<f64> = (0..((max - 1.0) / 0.1).ceil().max(0.0) as usize)
            .map(|i| 1.0 + i as f64 * step)
            .collect();
        if grid.is_empty() {
            return Err(DataError("調べるフリークエンシーの上限が 1 以下です".into()));
        }

        // サンプルごとの、インプレッションの Adstock の増分。フリークエンシーによる分は後で掛ける
        let (n, n_times) = (rf.hill.len(), self.data.n_times);
        let first = self.n_paid() - n;
        let spend = self.spend(&sel)?;
        let mut unit = vec![0.0; self.samples.len() * n];
        let (mut buf, mut h) = (Vec::new(), vec![0.0; n_times]);
        for (s, unit) in self.samples.iter().zip(unit.chunks_exact_mut(n)) {
            for (m, unit) in unit.iter_mut().enumerate() {
                for &g in &chosen.groups[0] {
                    let i = m * self.data.n_geos + g;
                    impressions.transform(i, &s.params[first + m], &[1.0], true, &mut buf, &mut h);
                    let sum: f64 = chosen
                        .times
                        .iter()
                        .map(|&t| {
                            let r = if sel.kpi {
                                1.0
                            } else {
                                self.data.revenue_per_kpi[g * n_times + t]
                            };
                            h[t] * r
                        })
                        .sum();
                    *unit += sum
                        * self.beta(s, first + m, g)
                        * self.data.population[g]
                        * self.data.kpi_stdev;
                }
            }
        }

        // フルファネルでは、指名検索を通る分。Hill は1段目のもの
        let mut via = vec![0.0; unit.len()];
        if let Some(f) = &self.funnel {
            let r = self.weights(sel.kpi);
            let mut y = vec![0.0; n_times];
            for (s, via) in via.chunks_exact_mut(n).enumerate() {
                for (m, via) in via.iter_mut().enumerate() {
                    let Some(i) = f.links[first + m] else { continue };
                    let (one, s1) = (f.first, &f.first.samples[s]);
                    let impressions = one.rf_impressions.as_ref().expect("1段目の RF");
                    let channel = i - one.n_media();
                    for &g in &chosen.groups[0] {
                        let at = channel * self.data.n_geos + g;
                        impressions.transform(at, &s1.params[i], &[1.0], true, &mut buf, &mut h);
                        self.through_mediator(f, s, g, &h, one.beta(s1, i, g), &mut y);
                        *via +=
                            chosen.times.iter().map(|&t| y[t] * r[g * n_times + t]).sum::<f64>();
                    }
                }
            }
        }

        let factor = |p: &ChannelParams, hill: bool, f: f64| {
            if hill { 1.0 / (1.0 + (p.ec / f).powf(p.slope)) / f } else { 1.0 }
        };
        let mut samples = vec![0.0; self.samples.len()];
        let mut roi = Vec::with_capacity(grid.len() * n);
        for &f in &grid {
            for m in 0..n {
                for (i, out) in samples.iter_mut().enumerate() {
                    let p = &self.samples[i].params[first + m];
                    let mut value = unit[i * n + m] * factor(p, rf.hill[m], f);
                    if let Some(funnel) = &self.funnel
                        && let Some(j) = funnel.links[first + m]
                    {
                        let p = &funnel.first.samples[i].params[j];
                        let (_, channels, k) = funnel.first.paid_channel(j);
                        let hill = channels.hill[k];
                        value += via[i * n + m] * factor(p, hill, f);
                    }
                    *out = value / spend[first + m];
                }
                roi.push(summarize(&mut samples, level));
            }
        }
        let optimal = (0..n)
            .map(|m| {
                let means = roi.iter().skip(m).step_by(n).map(|s| s.mean);
                let best = means.zip(&grid).filter(|(mean, _)| !mean.is_nan()).fold(
                    (f64::NEG_INFINITY, grid[0]),
                    |best, (mean, &f)| {
                        if mean > best.0 { (mean, f) } else { best }
                    },
                );
                best.1
            })
            .collect();
        Ok(OptimalFrequency { grid, roi, optimal })
    }
}

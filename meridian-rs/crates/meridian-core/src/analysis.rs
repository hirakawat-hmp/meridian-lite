//! 推定のサンプルの分析。本家の `Analyzer` に当たる。
//!
//! 配列は行優先で、括弧の順に並べる。結果の地域と時間は、[`Selection`] で合計するときは 1 つ。
//! チャネルは、広告、RF、オーガニック、オーガニックの RF、広告以外の施策の順。
//!
//! 変換後の広告量はサンプルごとに計算して畳み込み、要る出力だけを持つ。

use std::thread;

use crate::{
    ChainDraws, ChannelParams, DataError, Media, Model, Posterior, Prepared, PreparedChannels,
    Rhat, Stats,
    funnel::Funnel,
    lanes,
    stats::{rhat, summarize_columns},
    summarize,
};

/// どの地域と期間を、どの単位で見るか。既定は、全地域と全期間の合計を、成果(売上)で見る。
#[derive(Debug, Clone, Copy, Default)]
pub struct Selection<'a> {
    /// 地域の番号。`None` なら全部。順は問わない
    pub geos: Option<&'a [usize]>,
    /// KPI の期間の番号。`None` なら全部。Adstock は、選ばない期間の広告も引き継ぐ
    pub times: Option<&'a [usize]>,
    /// 地域ごとに分けるか
    pub by_geo: bool,
    /// 時点ごとに分けるか
    pub by_time: bool,
    /// 成果(売上)でなく KPI で見るか。売上がわからないときは、どちらでも同じ
    pub kpi: bool,
    /// `[有料の RF のチャネル]` インプレッションと費用を変えずに、フリークエンシーをこの値にする
    pub frequency: Option<&'a [f64]>,
}

/// サンプルごとの値。
#[derive(Debug, Clone, PartialEq)]
pub struct Draws {
    /// サンプル(チェーン × 回)、地域、時間、チャネルの数
    pub shape: [usize; 4],
    /// `[サンプル][地域][時間][チャネル]`
    pub values: Vec<f64>,
}

impl Draws {
    /// `[地域][時間][チャネル]` サンプル方向に要約する。
    pub fn summarize(&self, level: f64) -> Vec<Stats> {
        let cells = self.shape[1] * self.shape[2] * self.shape[3];
        summarize_columns(&self.values, cells, level)
    }
}

/// [`Analysis::summary`] の設定。
#[derive(Debug, Clone, Copy)]
pub struct SummaryOptions {
    /// オーガニックと広告以外の施策も並べる。このとき、費用に関わる指標は出さない
    pub non_paid: bool,
    /// 限界 ROI で、RF はリーチを増やすか(`false` ならフリークエンシー)
    pub marginal_by_reach: bool,
    /// 限界 ROI で費用を増やす割合
    pub marginal_increase: f64,
    /// 信用区間の幅
    pub level: f64,
}

impl Default for SummaryOptions {
    fn default() -> Self {
        Self { non_paid: false, marginal_by_reach: true, marginal_increase: 0.01, level: 0.9 }
    }
}

/// 本家の `summary_metrics`。どれも `[地域][時間][行]` で、行はチャネルと、最後に合計。
/// 出さない指標は空。合計の行で意味のない指標は NaN。
#[derive(Debug, Clone, Default)]
pub struct Summary {
    pub shape: [usize; 3],
    /// 増分の成果
    pub incremental: Vec<Stats>,
    /// 期待成果の平均に対する、増分の割合(%)
    pub pct_of_contribution: Vec<Stats>,
    /// 広告量1あたりの増分。時点ごとには出さない
    pub effectiveness: Vec<Stats>,
    /// ここから下は、有料の広告だけのときに出す。RF の広告量はリーチ × フリークエンシー
    pub impressions: Vec<f64>,
    pub pct_of_impressions: Vec<f64>,
    pub spend: Vec<f64>,
    pub pct_of_spend: Vec<f64>,
    /// 広告量 1000 あたりの費用
    pub cpm: Vec<f64>,
    /// ここから下は、時点ごとには出さない
    pub roi: Vec<Stats>,
    pub mroi: Vec<Stats>,
    pub cpik: Vec<Stats>,
    pub mcpik: Vec<Stats>,
}

/// 本家の `baseline_summary_metrics`。`[地域][時間]`
#[derive(Debug, Clone)]
pub struct BaselineSummary {
    pub outcome: Vec<Stats>,
    /// 期待成果の平均に対する割合(%)
    pub pct_of_contribution: Vec<Stats>,
}

/// 本家の `expected_vs_actual_data`。`[地域][時間]`
#[derive(Debug, Clone)]
pub struct ExpectedVsActual {
    pub expected: Vec<Stats>,
    pub baseline: Vec<Stats>,
    pub actual: Vec<f64>,
}

/// 期待成果の事後平均の、実績への当てはまり。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub r_squared: f64,
    pub mape: f64,
    pub wmape: f64,
}

/// 本家の `predictive_accuracy`。
#[derive(Debug, Clone, Copy)]
pub struct Accuracy {
    /// 地域 × 時点を1つの観測とする。全国モデルにはない
    pub geo: Option<Fit>,
    /// 地域を合計して、時点を1つの観測とする
    pub national: Fit,
}

/// [`Analysis::overview`] の結果。
#[derive(Debug, Clone)]
pub struct Overview {
    /// 時点ごと。[`Analysis::expected_vs_actual`] と同じ
    pub series: ExpectedVsActual,
    /// 期間の合計。[`Analysis::baseline_summary`] と同じ
    pub baseline: BaselineSummary,
    pub accuracy: Accuracy,
}

pub(crate) struct Sample {
    pub(crate) params: Vec<ChannelParams>,
    posterior: Posterior,
    /// `[広告のチャネル][地域]` 係数
    beta: Vec<f64>,
}

/// 推定のサンプルと、前処理した値。
pub struct Analysis<'a> {
    pub(crate) data: &'a Prepared,
    model: Model,
    chains: &'a [ChainDraws],
    pub(crate) samples: Vec<Sample>,
    /// 広告のチャネルごとの (種類, 種類の中の番号)
    channels: Vec<(usize, usize)>,
    /// 有料の RF のインプレッション。フリークエンシーを替える計算に使う
    pub(crate) rf_impressions: Option<Media>,
    /// フルファネルの1段目
    pub(crate) funnel: Option<Funnel<'a>>,
}

/// 地域のまとまりについて、サンプルごとに畳み込む内容。
pub(crate) struct Job<'a> {
    pub(crate) geos: &'a [usize],
    pub(crate) times: &'a [usize],
    pub(crate) by_time: bool,
    pub(crate) kpi: bool,
    /// `[有料の RF]`
    pub(crate) frequency: Option<&'a [f64]>,
    /// `[広告のチャネル]` 広告量の倍率の組
    pub(crate) scales: &'a [Vec<f64>],
    pub(crate) by_reach: bool,
    /// 増分を KPI でも求めるか
    pub(crate) also_kpi: bool,
    /// 増分を出すチャネルの数(先頭から)
    pub(crate) n_channels: usize,
    /// 期待成果とベースラインも求める。このとき `scales[0]` はすべて 1
    pub(crate) outcomes: bool,
}

impl Job<'_> {
    pub(crate) fn n_times(&self) -> usize {
        if self.by_time { self.times.len() } else { 1 }
    }

    /// 増分1組の長さ。`[時間][チャネル]`
    fn block(&self) -> usize {
        self.n_times() * self.n_channels
    }

    /// 増分の組の数。成果の分の後に、KPI の分が並ぶ
    fn n_blocks(&self) -> usize {
        self.scales.len() * (1 + usize::from(self.also_kpi))
    }

    fn len(&self) -> usize {
        self.n_blocks() * self.block() + if self.outcomes { 2 * self.n_times() } else { 0 }
    }
}

/// 選んだ地域と期間。
pub(crate) struct Chosen {
    /// 出力の地域ごとの、合計する地域
    pub(crate) groups: Vec<Vec<usize>>,
    pub(crate) times: Vec<usize>,
    /// 出力の時間の数
    pub(crate) n_times: usize,
}

impl<'a> Analysis<'a> {
    /// `chains` の値の並びは [`Model::constrain`] と同じ。どのチェーンも同じ回数。
    pub fn new(data: &'a Prepared, chains: &'a [ChainDraws]) -> Result<Self, DataError> {
        let model = data.model()?;
        let width = model.n_values();
        let len = chains.first().map_or(0, |c| c.values.len());
        let ok =
            len > 0 && len.is_multiple_of(width) && chains.iter().all(|c| c.values.len() == len);
        if !ok {
            return Err(DataError("サンプルの長さが合いません".into()));
        }
        let channels = model
            .media()
            .iter()
            .enumerate()
            .flat_map(|(kind, m)| (0..m.dims()[2]).map(move |c| (kind, c)))
            .collect();
        let rf_impressions = match &data.rf {
            None => None,
            Some(rf) => Some(impressions_media(data, rf)?),
        };
        let values: Vec<&[f64]> =
            chains.iter().flat_map(|c| c.values.chunks_exact(width)).collect();
        let n_geos = data.n_geos;
        let samples = parallel(&values, |values| {
            let mut ws = model.workspace();
            values
                .iter()
                .map(|values| {
                    let posterior = model.posterior(&mut ws, values);
                    let beta = posterior
                        .beta_g
                        .iter()
                        .flat_map(|beta| {
                            let n = beta.len() / n_geos;
                            (0..n).flat_map(move |m| (0..n_geos).map(move |g| beta[g * n + m]))
                        })
                        .collect();
                    Sample { params: model.channel_params(values), posterior, beta }
                })
                .collect::<Vec<_>>()
        });
        Ok(Self { data, model, chains, samples, channels, rf_impressions, funnel: None })
    }

    /// 広告以外の施策を含む、すべてのチャネルの数
    pub fn n_channels(&self) -> usize {
        let non_media = self.data.non_media.as_ref().map_or(0, |n| n.effect.len());
        self.channels.len() + non_media
    }

    pub(crate) fn n_chains(&self) -> usize {
        self.chains.len()
    }

    /// RF でない有料の広告の変換前の値。あれば、種類の先頭
    pub(crate) fn media(&self) -> &Media {
        &self.model.media()[0]
    }

    pub(crate) fn n_media(&self) -> usize {
        self.data.media.as_ref().map_or(0, |c| c.hill.len())
    }

    /// 広告のチャネルの数(広告以外の施策を除く)。[`Self::incremental`] の倍率の長さ
    pub fn n_ad_channels(&self) -> usize {
        self.channels.len()
    }

    /// 有料の広告のチャネルの数(広告と RF)。チャネルの先頭に並ぶ
    pub fn n_paid(&self) -> usize {
        [&self.data.media, &self.data.rf].into_iter().flatten().map(|c| c.hill.len()).sum()
    }

    /// チャネル `j` の地域 `g` の係数
    pub(crate) fn beta(&self, s: &Sample, j: usize, g: usize) -> f64 {
        s.beta[j * self.data.n_geos + g]
    }

    pub(crate) fn paid(&self) -> impl Iterator<Item = &PreparedChannels> {
        [&self.data.media, &self.data.rf].into_iter().flatten()
    }

    pub(crate) fn choose(&self, sel: &Selection) -> Result<Chosen, DataError> {
        let pick = |given: Option<&[usize]>, n: usize, name: &str| {
            let mut out: Vec<usize> = given.map_or_else(|| (0..n).collect(), <[usize]>::to_vec);
            out.sort_unstable();
            out.dedup();
            match out.last() {
                Some(&last) if last < n => Ok(out),
                _ => Err(DataError(format!("{name}の番号は 0 から {} です", n - 1))),
            }
        };
        let geos = pick(sel.geos, self.data.n_geos, "地域")?;
        let times = pick(sel.times, self.data.n_times, "期間")?;
        if let Some(f) = sel.frequency {
            let n = self.data.rf.as_ref().map_or(0, |rf| rf.hill.len());
            if f.len() != n || !f.iter().all(|f| f.is_finite() && *f > 0.0) {
                return Err(DataError(format!("フリークエンシーは {n} 個の正の値です")));
            }
        }
        let groups = if sel.by_geo { geos.iter().map(|&g| vec![g]).collect() } else { vec![geos] };
        let n_times = if sel.by_time { times.len() } else { 1 };
        Ok(Chosen { groups, times, n_times })
    }

    /// 係数1、標準化した KPI 1 あたりの、元の単位の量。`[地域][時間]`
    pub(crate) fn weights(&self, kpi: bool) -> Vec<f64> {
        let d = self.data;
        (0..d.n_geos * d.n_times)
            .map(|i| {
                let r = if kpi { 1.0 } else { d.revenue_per_kpi[i] };
                // 掛ける順は `Prepared::model` と同じ。貢献度の施策が、丸めまで打ち消し合う
                r * d.population[i / d.n_times] * d.kpi_stdev
            })
            .collect()
    }

    /// サンプルごとに、[増分の組][時間][チャネル]、期待成果[時間]、ベースライン[時間] の順で畳み込む。
    pub(crate) fn fold(&self, job: &Job) -> Vec<f64> {
        let d = self.data;
        let (n_geos, n_times) = (d.n_geos, d.n_times);
        let (block, n_scales, len) = (job.block(), job.scales.len(), job.len());
        // 選ばない期間は 0。時間の合計を、1つの内積で求める
        let chosen = |kpi: bool| {
            let all = self.weights(kpi);
            let mut out = vec![0.0; all.len()];
            for g in job.geos {
                for t in job.times {
                    out[g * n_times + t] = all[g * n_times + t];
                }
            }
            out
        };
        let mut weights = vec![chosen(job.kpi)];
        if job.also_kpi {
            weights.push(chosen(true));
        }
        // 倍率をチャネルごとに並べ直す
        let scales: Vec<Vec<f64>> =
            (0..self.channels.len()).map(|j| job.scales.iter().map(|s| s[j]).collect()).collect();
        let slot = |i: usize| if job.by_time { i } else { 0 };
        let mut out = vec![0.0; len * self.samples.len()];
        let chunk = self.samples.len().div_ceil(threads());
        let frequency1 = self.first_frequency(job.frequency);
        thread::scope(|scope| {
            let chunks = self.samples.chunks(chunk).zip(out.chunks_mut(len * chunk));
            for (c, (samples, out)) in chunks.enumerate() {
                let (weights, scales, frequency1) = (&weights, &scales, frequency1.as_deref());
                scope.spawn(move || {
                    let (mut buf, mut sums) = (Vec::new(), Vec::new());
                    let mut h = vec![0.0; n_scales * n_times];
                    let (mut full, mut base) = (vec![0.0; n_times], vec![0.0; n_times]);
                    // フルファネルの1段目の寄与と、指名検索を通した値
                    let n_first = if self.funnel.is_some() { h.len() } else { 0 };
                    let (mut h1, mut via) = (vec![0.0; n_first], vec![0.0; n_first]);
                    let rows = samples.iter().zip(out.chunks_exact_mut(len)).enumerate();
                    for (i, (s, out)) in rows {
                        let sample = c * chunk + i;
                        let (inc, outcomes) = out.split_at_mut(job.n_blocks() * block);
                        let p = &s.posterior;
                        for &g in job.geos {
                            // 1チャネルの、時間ごとの寄与 `factor × h` を足す
                            let mut add = |c: usize, scale: usize, factor: f64, h: &[f64]| {
                                for (w, weights) in weights.iter().enumerate() {
                                    let at = (w * n_scales + scale) * block;
                                    let weights = &weights[g * n_times..][..n_times];
                                    if !job.by_time {
                                        inc[at + c] += factor * lanes::weighted_sum(weights, h);
                                        continue;
                                    }
                                    for (i, &t) in job.times.iter().enumerate() {
                                        inc[at + i * job.n_channels + c] +=
                                            factor * h[t] * weights[t];
                                    }
                                }
                            };
                            if job.outcomes {
                                for t in 0..n_times {
                                    let at = g * n_times + t;
                                    let n = p.gamma_gc.len() / n_geos;
                                    let controls = &d.controls.values[at * n..][..n];
                                    let gamma = &p.gamma_gc[g * n..][..n];
                                    let y = p.tau_g[g]
                                        + p.mu_t[t]
                                        + gamma
                                            .iter()
                                            .zip(controls)
                                            .map(|(a, b)| a * b)
                                            .sum::<f64>();
                                    (full[t], base[t]) = (y, y);
                                }
                            }
                            let used =
                                if job.outcomes { self.channels.len() } else { job.n_channels };
                            for j in 0..used.min(self.channels.len()) {
                                self.transform(
                                    j,
                                    g,
                                    &s.params[j],
                                    &scales[j],
                                    job.by_reach,
                                    job.frequency,
                                    &mut buf,
                                    &mut h,
                                );
                                let beta = s.beta[j * n_geos + g];
                                if j < job.n_channels {
                                    for (k, h) in h.chunks_exact(n_times).enumerate() {
                                        add(j, k, beta, h);
                                    }
                                }
                                let link = self.funnel.as_ref().and_then(|f| {
                                    let i = f.links.get(j).copied().flatten()?;
                                    (j < job.n_channels).then_some((f, i))
                                });
                                if let Some((f, i)) = link {
                                    let first = f.first;
                                    let s1 = &first.samples[sample];
                                    first.transform(
                                        i,
                                        g,
                                        &s1.params[i],
                                        &scales[j],
                                        job.by_reach,
                                        frequency1,
                                        &mut buf,
                                        &mut h1,
                                    );
                                    let factor = first.beta(s1, i, g);
                                    let rows = h1.chunks_exact(n_times);
                                    for (k, (h1, via)) in
                                        rows.zip(via.chunks_exact_mut(n_times)).enumerate()
                                    {
                                        self.through_mediator(f, sample, g, h1, factor, via);
                                        add(j, k, 1.0, via);
                                    }
                                }
                                if job.outcomes {
                                    full.iter_mut().zip(&h).for_each(|(y, h)| *y += beta * h);
                                }
                            }
                            if let Some(nm) = &d.non_media {
                                let n = nm.baseline.len();
                                for (c, &reference) in nm.baseline.iter().enumerate() {
                                    let gamma = p.gamma_gn[g * n + c];
                                    let x = |t| nm.scaled.values[(g * n_times + t) * n + c];
                                    let j = self.channels.len() + c;
                                    if j < job.n_channels {
                                        // 係数は、時間で合計した後に掛ける。`Model` が解く式と同じ形
                                        for (w, weights) in weights.iter().enumerate() {
                                            let weights = &weights[g * n_times..][..n_times];
                                            sums.clear();
                                            sums.resize(job.n_times(), 0.0);
                                            for (i, &t) in job.times.iter().enumerate() {
                                                sums[slot(i)] += weights[t] * (x(t) - reference);
                                            }
                                            for k in 0..n_scales {
                                                let at = (w * n_scales + k) * block;
                                                for (i, sum) in sums.iter().enumerate() {
                                                    inc[at + i * job.n_channels + j] += gamma * sum;
                                                }
                                            }
                                        }
                                    }
                                    if job.outcomes {
                                        for t in 0..n_times {
                                            full[t] += gamma * x(t);
                                            base[t] += gamma * reference;
                                        }
                                    }
                                }
                            }
                            if job.outcomes {
                                let (expected, baseline) = outcomes.split_at_mut(job.n_times());
                                for (i, &t) in job.times.iter().enumerate() {
                                    let r = if job.kpi {
                                        1.0
                                    } else {
                                        d.revenue_per_kpi[g * n_times + t]
                                    };
                                    let inverse = |y: f64| {
                                        (y * d.kpi_stdev + d.kpi_mean) * d.population[g] * r
                                    };
                                    expected[slot(i)] += inverse(full[t]);
                                    baseline[slot(i)] += inverse(base[t]);
                                }
                            }
                        }
                    }
                });
            }
        });
        out
    }

    /// 1地域1チャネルの変換後の値を `out[倍率][時間]` に書く。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transform(
        &self,
        j: usize,
        g: usize,
        p: &ChannelParams,
        scales: &[f64],
        by_reach: bool,
        frequency: Option<&[f64]>,
        buf: &mut Vec<f64>,
        out: &mut [f64],
    ) {
        let (kind, m) = self.channels[j];
        let media = &self.model.media()[kind];
        let i = m * self.data.n_geos + g;
        // 有料の RF の中の番号
        let rf = j.checked_sub(self.data.media.as_ref().map_or(0, |c| c.hill.len()));
        let fixed = frequency.zip(rf).and_then(|(f, rf)| f.get(rf).map(|&f| (f, rf)));
        let (Some((f, rf)), Some(impressions)) = (fixed, &self.rf_impressions) else {
            return media.transform(i, p, scales, by_reach, buf, out);
        };
        // リーチ × Hill(フリークエンシー) の Adstock は、インプレッションの Adstock の定数倍
        impressions.transform(rf * self.data.n_geos + g, p, &[1.0], true, buf, out);
        let hill = media.saturation()[m];
        let (first, rest) = out.split_at_mut(self.data.n_times);
        let factor = |k: f64| {
            if !hill {
                return k;
            }
            let (reach, f_k) = if by_reach { (k, f) } else { (1.0, f * k) };
            let ratio = (p.ec / f_k).powf(p.slope);
            reach / (1.0 + ratio) / f
        };
        for (out, &k) in rest.chunks_exact_mut(self.data.n_times).zip(&scales[1..]) {
            let c = factor(k);
            out.iter_mut().zip(&*first).for_each(|(out, a)| *out = c * a);
        }
        let c = factor(scales[0]);
        first.iter_mut().for_each(|a| *a *= c);
    }

    /// サンプルごとの増分。広告とオーガニックは、広告量を倍率の分にしたときと、0 にしたときの差。
    /// 広告以外の施策は、基準の値との差で、倍率によらない。
    ///
    /// `multipliers` は `[広告のチャネル]` の倍率の組([`Self::n_ad_channels`] の長さ)で、
    /// 組ごとに1つ返す。同じ広告の変換は、組の数だけはくり返さない。
    /// `by_reach` は、RF でリーチを倍にするか(`false` ならフリークエンシー)。
    pub fn incremental(
        &self,
        sel: &Selection,
        multipliers: &[Vec<f64>],
        by_reach: bool,
    ) -> Result<Vec<Draws>, DataError> {
        let valid = |m: &Vec<f64>| {
            m.len() == self.channels.len() && m.iter().all(|v| v.is_finite() && *v >= 0.0)
        };
        if multipliers.is_empty() || !multipliers.iter().all(valid) {
            return Err(DataError(format!("倍率は {} 個の 0 以上の値です", self.channels.len())));
        }
        let chosen = self.choose(sel)?;
        let n = self.n_channels();
        let shape = [self.samples.len(), chosen.groups.len(), chosen.n_times, n];
        let size = shape.iter().product();
        let mut out = vec![Draws { shape, values: vec![0.0; size] }; multipliers.len()];
        let row = chosen.n_times * n;
        for (g, geos) in chosen.groups.iter().enumerate() {
            let job = Job {
                scales: multipliers,
                by_reach,
                n_channels: n,
                ..self.job(sel, geos, &chosen.times, &[])
            };
            let folded = self.fold(&job);
            for (s, values) in folded.chunks_exact(job.len()).enumerate() {
                let at = (s * shape[1] + g) * row;
                for (out, values) in out.iter_mut().zip(values.chunks_exact(row)) {
                    out.values[at..at + row].copy_from_slice(values);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn job<'s>(
        &self,
        sel: &Selection<'s>,
        geos: &'s [usize],
        times: &'s [usize],
        scales: &'s [Vec<f64>],
    ) -> Job<'s> {
        Job {
            geos,
            times,
            by_time: sel.by_time,
            kpi: sel.kpi,
            frequency: sel.frequency,
            scales,
            by_reach: true,
            also_kpi: false,
            n_channels: 0,
            outcomes: false,
        }
    }

    /// 出力の地域ごとに、`f(地域の番号, 期待成果, ベースライン)` を呼ぶ。どちらも `[サンプル][時間]`。
    /// 一度に持つのは、1地域分だけ。
    fn each_outcome(
        &self,
        sel: &Selection,
        chosen: &Chosen,
        mut f: impl FnMut(usize, &[f64], &[f64]),
    ) {
        let ones = [vec![1.0; self.channels.len()]];
        let n = chosen.n_times;
        let mut expected = vec![0.0; self.samples.len() * n];
        let mut baseline = expected.clone();
        for (g, geos) in chosen.groups.iter().enumerate() {
            let job = Job { outcomes: true, ..self.job(sel, geos, &chosen.times, &ones) };
            let folded = self.fold(&job);
            let rows = expected.chunks_exact_mut(n).zip(baseline.chunks_exact_mut(n));
            for ((e, b), folded) in rows.zip(folded.chunks_exact(job.len())) {
                e.copy_from_slice(&folded[..n]);
                b.copy_from_slice(&folded[n..]);
            }
            f(g, &expected, &baseline);
        }
    }

    /// サンプルごとの期待成果。`baseline` なら、広告とオーガニックを 0、施策を基準の値にした値。
    /// チャネルの数は 1。
    pub fn expected(&self, sel: &Selection, baseline: bool) -> Result<Draws, DataError> {
        let chosen = self.choose(sel)?;
        let shape = [self.samples.len(), chosen.groups.len(), chosen.n_times, 1];
        let mut values = vec![0.0; shape.iter().product()];
        let n = chosen.n_times;
        self.each_outcome(sel, &chosen, |g, expected, base| {
            let source = if baseline { base } else { expected };
            for (s, row) in source.chunks_exact(n).enumerate() {
                let at = (s * shape[1] + g) * n;
                values[at..at + n].copy_from_slice(row);
            }
        });
        Ok(Draws { shape, values })
    }

    /// `[地域][時間]` 実績
    pub fn actual(&self, sel: &Selection) -> Result<Vec<f64>, DataError> {
        let chosen = self.choose(sel)?;
        let d = self.data;
        let value = |i: usize| d.kpi[i] * if sel.kpi { 1.0 } else { d.revenue_per_kpi[i] };
        Ok(sum_cells(&chosen, d.n_times, 1, |i, _| value(i)))
    }

    /// `[地域][時間][有料のチャネル]` 費用
    pub fn spend(&self, sel: &Selection) -> Result<Vec<f64>, DataError> {
        let chosen = self.choose(sel)?;
        let columns: Vec<(&[f64], usize, usize)> = self
            .paid()
            .flat_map(|c| (0..c.hill.len()).map(|m| (&c.spend_by_cell[..], c.hill.len(), m)))
            .collect();
        Ok(sum_cells(&chosen, self.data.n_times, columns.len(), |i, c| {
            let (values, width, m) = columns[c];
            values[i * width + m]
        }))
    }

    /// `[地域][時間][チャネル]` 広告量。RF はリーチ × フリークエンシー、施策は元の値
    pub fn impressions(&self, sel: &Selection) -> Result<Vec<f64>, DataError> {
        let chosen = self.choose(sel)?;
        let d = self.data;
        let lead = d.n_media_times - d.n_times;
        let kinds = [&d.media, &d.rf, &d.organic_media, &d.organic_rf];
        let kinds: Vec<&PreparedChannels> = kinds.into_iter().flatten().collect();
        Ok(sum_cells(&chosen, d.n_times, self.n_channels(), |i, j| {
            let (g, t) = (i / d.n_times, i % d.n_times);
            let Some(&(kind, m)) = self.channels.get(j) else {
                let nm = d.non_media.as_ref().expect("施策のチャネル");
                return nm.values[i * nm.baseline.len() + j - self.channels.len()];
            };
            let c = kinds[kind];
            let at = (g * d.n_media_times + lead + t) * c.hill.len() + m;
            let frequency = c.frequency.get(at).copied().unwrap_or(1.0);
            c.scaled[at] * (d.population[g] * c.median[m]) * frequency
        }))
    }

    /// 本家の `summary_metrics`。
    pub fn summary(&self, sel: &Selection, options: &SummaryOptions) -> Result<Summary, DataError> {
        let chosen = self.choose(sel)?;
        let paid = !options.non_paid;
        let ratios = !sel.by_time;
        let n = if paid { self.n_paid() } else { self.n_channels() };
        let rows = n + 1;
        let n_times = chosen.n_times;
        let n_samples = self.samples.len();
        let mut out = Summary { shape: [chosen.groups.len(), n_times, rows], ..Default::default() };

        // 広告量と費用に合計の行を付ける
        let with_total = |values: Vec<f64>, width: usize| -> Vec<f64> {
            values
                .chunks_exact(width)
                .flat_map(|row| {
                    let row = &row[..n];
                    row.iter().copied().chain([row.iter().sum::<f64>()])
                })
                .collect()
        };
        let impressions = with_total(self.impressions(sel)?, self.n_channels());
        let spend = if paid { with_total(self.spend(sel)?, n) } else { Vec::new() };

        let ones = vec![1.0; self.channels.len()];
        let mut scales = vec![ones];
        let marginal = paid && ratios;
        if marginal {
            // 有料のチャネルだけを増やす
            let mut more = scales[0].clone();
            more[..n].iter_mut().for_each(|k| *k += options.marginal_increase);
            scales.push(more);
        }
        let level = options.level;
        let mut samples = vec![0.0; n_samples];
        for (g, geos) in chosen.groups.iter().enumerate() {
            let job = Job {
                by_reach: options.marginal_by_reach,
                also_kpi: marginal,
                n_channels: n,
                outcomes: true,
                ..self.job(sel, geos, &chosen.times, &scales)
            };
            let folded = self.fold(&job);
            let (len, block) = (job.len(), job.block());
            for t in 0..n_times {
                let expected = job.n_blocks() * block + t;
                let mean_expected =
                    folded.chunks_exact(len).map(|v| v[expected]).sum::<f64>() / n_samples as f64;
                for row in 0..rows {
                    let at = (g * n_times + t) * rows + row;
                    // 組 `b` の、この行の値。最後の行は合計
                    let value = |v: &[f64], b: usize| -> f64 {
                        let cells = &v[b * block + t * n..][..n];
                        if row < n { cells[row] } else { cells.iter().sum() }
                    };
                    let mut stats = |f: &dyn Fn(&[f64]) -> f64| {
                        let values = folded.chunks_exact(len).map(f);
                        samples.iter_mut().zip(values).for_each(|(s, v)| *s = v);
                        summarize(&mut samples, level)
                    };
                    let total = row == n;
                    let incremental = stats(&|v| value(v, 0));
                    out.incremental.push(incremental);
                    // 増分を `by` で割った値。正の数で割っても順は変わらないので、要約を割る
                    let mut per = |by: f64| {
                        if by > 0.0 && by.is_finite() {
                            incremental.map(|v| v / by)
                        } else {
                            stats(&|v| value(v, 0) / by)
                        }
                    };
                    // 合成した結果の期待成果は持たないので、割合は出さない
                    if self.funnel.is_none() {
                        out.pct_of_contribution.push(per(mean_expected / 100.0));
                    }
                    if !ratios {
                        continue;
                    }
                    out.effectiveness.push(if total { Stats::NAN } else { per(impressions[at]) });
                    if !paid {
                        continue;
                    }
                    let spend = spend[at];
                    let more = spend * options.marginal_increase;
                    // 組の並びは (成果, KPI) × (そのまま, 増やした)
                    out.roi.push(per(spend));
                    out.cpik.push(stats(&|v| spend / value(v, 2)));
                    out.mroi.push(if total {
                        Stats::NAN
                    } else {
                        stats(&|v| (value(v, 1) - value(v, 0)) / more)
                    });
                    out.mcpik.push(if total {
                        Stats::NAN
                    } else {
                        stats(&|v| more / (value(v, 3) - value(v, 2)))
                    });
                }
            }
        }
        if paid {
            let pct = |values: &[f64]| -> Vec<f64> {
                values
                    .chunks_exact(rows)
                    .flat_map(|row| row.iter().map(|v| v / row[n] * 100.0))
                    .collect()
            };
            out.pct_of_impressions = pct(&impressions);
            out.pct_of_spend = pct(&spend);
            out.cpm = spend.iter().zip(&impressions).map(|(s, i)| s / i * 1000.0).collect();
            out.impressions = impressions;
            out.spend = spend;
        }
        Ok(out)
    }

    /// 本家の `baseline_summary_metrics`。
    pub fn baseline_summary(
        &self,
        sel: &Selection,
        level: f64,
    ) -> Result<BaselineSummary, DataError> {
        let chosen = self.choose(sel)?;
        let n = chosen.n_times;
        let mut out = BaselineSummary { outcome: Vec::new(), pct_of_contribution: Vec::new() };
        self.each_outcome(sel, &chosen, |_, expected, baseline| {
            let part = baseline_of(expected, baseline, n, level);
            out.outcome.extend(part.outcome);
            out.pct_of_contribution.extend(part.pct_of_contribution);
        });
        Ok(out)
    }

    /// 本家の `expected_vs_actual_data`。
    pub fn expected_vs_actual(
        &self,
        sel: &Selection,
        level: f64,
    ) -> Result<ExpectedVsActual, DataError> {
        let chosen = self.choose(sel)?;
        let n = chosen.n_times;
        let mut out = ExpectedVsActual {
            expected: Vec::new(),
            baseline: Vec::new(),
            actual: self.actual(sel)?,
        };
        self.each_outcome(sel, &chosen, |_, expected, baseline| {
            out.expected.extend(summarize_columns(expected, n, level));
            out.baseline.extend(summarize_columns(baseline, n, level));
        });
        Ok(out)
    }

    /// 当てはまりとベースラインを、サンプルを1回通すだけでまとめて求める。
    /// `sel` の `by_geo` と `by_time` は使わない。
    pub fn overview(&self, sel: &Selection, level: f64) -> Result<Overview, DataError> {
        let cells = Selection { by_geo: true, by_time: true, ..*sel };
        let chosen = self.choose(&cells)?;
        let n = chosen.n_times;
        let mut means = Vec::with_capacity(chosen.groups.len() * n);
        // 地域の合計。`[サンプル][時間]`
        let mut totals = [(); 2].map(|()| vec![0.0; self.samples.len() * n]);
        self.each_outcome(&cells, &chosen, |_, expected, baseline| {
            means.extend(column_means(expected, n));
            for (total, values) in totals.iter_mut().zip([expected, baseline]) {
                total.iter_mut().zip(values).for_each(|(t, v)| *t += v);
            }
        });
        let accuracy = self.accuracy_of(&self.actual(&cells)?, &means, n);
        let [expected, baseline] = totals;
        let sums = |v: &[f64]| -> Vec<f64> { v.chunks_exact(n).map(|v| v.iter().sum()).collect() };
        let actual = self.actual(&Selection { by_geo: false, ..cells })?;
        Ok(Overview {
            series: ExpectedVsActual {
                expected: summarize_columns(&expected, n, level),
                baseline: summarize_columns(&baseline, n, level),
                actual,
            },
            baseline: baseline_of(&sums(&expected), &sums(&baseline), 1, level),
            accuracy,
        })
    }

    /// 本家の `predictive_accuracy`。`sel` の `by_geo` と `by_time` は使わない。
    pub fn accuracy(&self, sel: &Selection) -> Result<Accuracy, DataError> {
        let sel = Selection { by_geo: true, by_time: true, ..*sel };
        let chosen = self.choose(&sel)?;
        let n_times = chosen.n_times;
        let actual = self.actual(&sel)?;
        let mut expected = Vec::with_capacity(actual.len());
        self.each_outcome(&sel, &chosen, |_, draws, _| {
            expected.extend(column_means(draws, n_times));
        });
        Ok(self.accuracy_of(&actual, &expected, n_times))
    }

    /// 実績と、期待成果の事後平均から求める。どちらも `[地域][時間]`
    fn accuracy_of(&self, actual: &[f64], expected: &[f64], n_times: usize) -> Accuracy {
        let national = |v: &[f64]| -> Vec<f64> {
            (0..n_times).map(|t| v.iter().skip(t).step_by(n_times).sum()).collect()
        };
        Accuracy {
            geo: (self.data.n_geos > 1).then(|| fit(actual, expected)),
            national: fit(&national(actual), &national(expected)),
        }
    }

    /// 発散の数。フルファネルの1段目の分は含まない
    pub fn divergences(&self) -> usize {
        self.chains.iter().flat_map(|c| &c.diverging).filter(|&&d| d).count()
    }

    /// 合成した結果の、指名検索のチャネルの番号と、1段目
    pub fn funnel_stage(&self) -> Option<(usize, &Analysis<'a>)> {
        self.funnel.as_ref().map(|f| (f.mediator, f.first))
    }

    /// 収束の確認に使う R-hat。
    pub fn rhat(&self) -> Rhat {
        let width = self.model.n_values();
        let n_chains = self.chains.len();
        let n_draws = self.samples.len() / n_chains;
        let of = |at: &dyn Fn(usize) -> f64| rhat(n_chains, n_draws, at);
        let mut values: Vec<f64> = (0..width)
            .map(|p| of(&|i| self.chains[i / n_draws].values[(i % n_draws) * width + p]))
            .collect();
        self.model.unused_hill().for_each(|p| values[p] = f64::NAN);
        let each = |get: &dyn Fn(&Posterior) -> &[f64]| -> Vec<f64> {
            let n = get(&self.samples[0].posterior).len();
            (0..n).map(|k| of(&|i| get(&self.samples[i].posterior)[k])).collect()
        };
        let n_kinds = self.samples[0].posterior.beta.len();
        let derived = Posterior {
            tau_g: each(&|p| &p.tau_g),
            mu_t: each(&|p| &p.mu_t),
            beta: (0..n_kinds).map(|k| each(&|p| &p.beta[k])).collect(),
            beta_g: (0..n_kinds).map(|k| each(&|p| &p.beta_g[k])).collect(),
            gamma_gc: each(&|p| &p.gamma_gc),
            gamma_n: each(&|p| &p.gamma_n),
            gamma_gn: each(&|p| &p.gamma_gn),
        };
        Rhat { values, derived }
    }
}

/// 期待成果とベースライン(`[サンプル][時間]`)から、ベースラインを要約する。
fn baseline_of(expected: &[f64], baseline: &[f64], n_times: usize, level: f64) -> BaselineSummary {
    let mean = column_means(expected, n_times);
    let pct: Vec<f64> =
        baseline.iter().enumerate().map(|(i, v)| v / mean[i % n_times] * 100.0).collect();
    BaselineSummary {
        outcome: summarize_columns(baseline, n_times, level),
        pct_of_contribution: summarize_columns(&pct, n_times, level),
    }
}

/// `[サンプル][列]` の列ごとの平均
fn column_means(values: &[f64], width: usize) -> Vec<f64> {
    let n = (values.len() / width) as f64;
    (0..width).map(|i| values.iter().skip(i).step_by(width).sum::<f64>() / n).collect()
}

/// 有料の RF の、スケーリングしたリーチ × フリークエンシー。Adstock だけをかける。
fn impressions_media(data: &Prepared, rf: &PreparedChannels) -> Result<Media, DataError> {
    let n = rf.hill.len();
    let values: Vec<f64> = rf.scaled.iter().zip(&rf.frequency).map(|(r, f)| r * f).collect();
    let shape = [data.n_geos, data.n_media_times, n];
    Media::new(&values, shape, data.n_times, data.max_lag)
        .and_then(|m| m.with_saturation(&vec![false; n]))
        .map_err(|e| DataError(e.to_string()))
}

/// `[地域][時間]` の列ごとの値を、選んだ地域と期間で合計して `[地域][時間][列]` にする。
fn sum_cells(
    chosen: &Chosen,
    n_times: usize,
    width: usize,
    value: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    let row = chosen.n_times * width;
    let mut out = vec![0.0; chosen.groups.len() * row];
    for (geos, out) in chosen.groups.iter().zip(out.chunks_exact_mut(row)) {
        for &g in geos {
            for (i, &t) in chosen.times.iter().enumerate() {
                let slot = if chosen.n_times == 1 { 0 } else { i };
                for c in 0..width {
                    out[slot * width + c] += value(g * n_times + t, c);
                }
            }
        }
    }
    out
}

/// 本家と同じく、NaN(0 ÷ 0)は除いて平均する。
fn fit(actual: &[f64], expected: &[f64]) -> Fit {
    let mean = |values: &mut dyn Iterator<Item = f64>| {
        let (sum, n) = values.filter(|v| !v.is_nan()).fold((0.0, 0), |(s, n), v| (s + v, n + 1));
        sum / f64::from(n)
    };
    let sum = |values: &mut dyn Iterator<Item = f64>| values.filter(|v| !v.is_nan()).sum::<f64>();
    let pairs = || actual.iter().zip(expected);
    let center = mean(&mut actual.iter().copied());
    let variance = mean(&mut actual.iter().map(|a| (a - center) * (a - center)));
    Fit {
        r_squared: 1.0 - mean(&mut pairs().map(|(a, e)| (e - a) * (e - a))) / variance,
        mape: mean(&mut pairs().map(|(a, e)| ((a - e) / a).abs())),
        wmape: sum(&mut pairs().map(|(a, e)| (a - e).abs())) / sum(&mut actual.iter().copied()),
    }
}

pub(crate) fn threads() -> usize {
    thread::available_parallelism().map_or(1, usize::from)
}

/// 連続する範囲に分けて並列に処理し、順につなげる。
fn parallel<T: Sync, U: Send>(items: &[T], f: impl Fn(&[T]) -> Vec<U> + Sync) -> Vec<U> {
    let chunk = items.len().div_ceil(threads()).max(1);
    thread::scope(|scope| {
        let jobs: Vec<_> = items.chunks(chunk).map(|items| scope.spawn(|| f(items))).collect();
        jobs.into_iter().flat_map(|j| j.join().expect("分析のスレッドが止まりました")).collect()
    })
}

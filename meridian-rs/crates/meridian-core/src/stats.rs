//! サンプルの要約と、収束の確認。

use crate::Posterior;

/// サンプルの平均、中央値、信用区間の下限と上限。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub mean: f64,
    pub median: f64,
    pub low: f64,
    pub high: f64,
}

impl Stats {
    pub(crate) const NAN: Self =
        Self { mean: f64::NAN, median: f64::NAN, low: f64::NAN, high: f64::NAN };

    pub(crate) fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self { mean: f(self.mean), median: f(self.median), low: f(self.low), high: f(self.high) }
    }
}

/// サンプルを要約する。`level` は信用区間の幅(0.9 なら 5% と 95%)。分位の求め方は本家
/// (NumPy の線形補間)と同じで、NaN が1つでもあれば、すべて NaN。`samples` は並べ替える。
pub fn summarize(samples: &mut [f64], level: f64) -> Stats {
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    if n == 0 || samples.iter().any(|v| v.is_nan()) {
        return Stats::NAN;
    }
    // 要る順位だけを決める。全部を並べ替えるより速い
    let quantile = |samples: &mut [f64], q: f64| {
        let at = (n - 1) as f64 * q;
        let (_, a, above) = samples.select_nth_unstable_by(at.floor() as usize, f64::total_cmp);
        let b = above.iter().copied().min_by(f64::total_cmp).unwrap_or(*a);
        let (a, t) = (*a, at - at.floor());
        if t >= 0.5 { b - (b - a) * (1.0 - t) } else { a + (b - a) * t }
    };
    let (below, &mut upper, _) = samples.select_nth_unstable_by(n / 2, f64::total_cmp);
    let lower = if n % 2 == 1 {
        upper
    } else {
        below.iter().copied().max_by(f64::total_cmp).unwrap_or(upper)
    };
    Stats {
        mean,
        median: (lower + upper) / 2.0,
        low: quantile(samples, (1.0 - level) / 2.0),
        high: quantile(samples, (1.0 + level) / 2.0),
    }
}

/// `[サンプル][列]` を列ごとに要約する。
pub(crate) fn summarize_columns(values: &[f64], width: usize, level: f64) -> Vec<Stats> {
    let mut samples = vec![0.0; values.len() / width];
    (0..width)
        .map(|i| {
            let column = values.iter().skip(i).step_by(width);
            samples.iter_mut().zip(column).for_each(|(s, v)| *s = *v);
            summarize(&mut samples, level)
        })
        .collect()
}

/// R-hat。本家の `get_rhat` と同じ定義で、値ごとに持つ。本家(TFP)の定義は平方根を取らない。
/// 推定していない値(固定値、基準の地域の `tau_g`、Hill なしの ec と傾き)や、
/// チェーンかサンプルが1つしかないときは NaN。
#[derive(Debug, Clone)]
pub struct Rhat {
    /// [`Model::constrain`](crate::Model::constrain) の並び
    pub values: Vec<f64>,
    /// ほかのパラメータから決まる値
    pub derived: Posterior,
}

impl Rhat {
    /// これ以上なら、収束していないとみなす。本家の判定と同じ値
    pub const LIMIT: f64 = 1.2;

    /// 最大の R-hat。求められる値がなければ NaN
    pub fn max(&self) -> f64 {
        let d = &self.derived;
        [&self.values, &d.tau_g, &d.mu_t, &d.gamma_gc, &d.gamma_n, &d.gamma_gn]
            .into_iter()
            .chain(&d.beta)
            .chain(&d.beta_g)
            .flatten()
            .fold(f64::NAN, |m, &v| m.max(v))
    }
}

/// `at(i)` は、チェーン × サンプルの順の i 番目の値。
pub(crate) fn rhat(n_chains: usize, n_draws: usize, at: impl Fn(usize) -> f64) -> f64 {
    let (m, n) = (n_chains as f64, n_draws as f64);
    let first = at(0);
    if (1..n_chains * n_draws).all(|i| at(i) == first) {
        return f64::NAN;
    }
    let (mut sum, mut square, mut within) = (0.0, 0.0, 0.0);
    for chain in 0..n_chains {
        let values = (chain * n_draws..(chain + 1) * n_draws).map(&at);
        let mean = values.clone().sum::<f64>() / n;
        within += values.map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        // チェーンの平均の分散は、Welford の方法で求める
        let delta = mean - sum;
        sum += delta / (chain + 1) as f64;
        square += delta * (mean - sum);
    }
    let (between, within) = (square / (m - 1.0), within / m);
    (m + 1.0) / m * ((n - 1.0) / n * within + between) / within - (n - 1.0) / (m * n)
}

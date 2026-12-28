//! NUTS で事後分布からサンプルを引く。

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    thread,
};

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LogpError, Settings as _,
    rand::{Rng, RngExt, SeedableRng, rngs::StdRng},
};

use crate::{Model, Workspace};

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub n_chains: usize,
    /// 歩幅と質量行列を調整する回数。捨てる
    pub n_adapt: usize,
    /// 調整の後に捨てる回数
    pub n_burnin: usize,
    pub n_keep: usize,
    pub max_tree_depth: u64,
    pub target_accept: f64,
    pub seed: u64,
}

/// 1チェーン分の結果。どれも長さは `n_keep`。
#[derive(Debug, Default)]
pub struct ChainDraws {
    /// `[サンプル][パラメータ]`。並びは [`Model::constrain`] と同じ
    pub values: Vec<f64>,
    pub logp: Vec<f64>,
    pub diverging: Vec<bool>,
    pub n_steps: Vec<u64>,
    pub step_size: Vec<f64>,
}

/// 実行中の [`sample`] を、別のスレッドから見て、止めるための口。1回の実行につき1つ作る。
#[derive(Debug, Default)]
pub struct Monitor {
    /// 全チェーンで終えた回数の合計。調整とバーンインも数える
    pub draws: AtomicUsize,
    /// 保存したサンプルのうち、発散した数
    pub divergences: AtomicUsize,
    /// `true` にすると、各チェーンは次の回の前にやめる
    pub abort: AtomicBool,
}

#[derive(Debug)]
pub enum SampleError {
    /// [`Monitor::abort`] で止めた
    Aborted,
    /// 対数密度が有限になる初期値が見つからない
    Init,
    Sampler(String),
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Aborted => f.write_str("推定を中断しました"),
            Self::Init => {
                f.write_str("計算できる初期値が見つかりません。入力データを確かめてください")
            }
            Self::Sampler(e) => write!(f, "推定に失敗しました: {e}"),
        }
    }
}

impl std::error::Error for SampleError {}

/// チェーンを、使える CPU の数まで並列に動かす。同じ `seed` なら、スレッド数によらず結果は同じ。
pub fn sample(
    model: &Model,
    settings: &Settings,
    monitor: &Monitor,
) -> Result<Vec<ChainDraws>, SampleError> {
    let threads = thread::available_parallelism().map_or(1, usize::from).min(settings.n_chains);
    let queue = Mutex::new(0..settings.n_chains);
    let results = Mutex::new(Vec::with_capacity(settings.n_chains));
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let Some(chain) = queue.lock().unwrap().next() else { break };
                    let result = run_chain(model, settings, chain as u64, monitor);
                    results.lock().unwrap().push((chain, result));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(chain, _)| *chain);
    results.into_iter().map(|(_, result)| result).collect()
}

fn run_chain(
    model: &Model,
    s: &Settings,
    chain: u64,
    monitor: &Monitor,
) -> Result<ChainDraws, SampleError> {
    let check_abort = || {
        if monitor.abort.load(Relaxed) { Err(SampleError::Aborted) } else { Ok(()) }
    };
    check_abort()?;
    let mut nuts = DiagNutsSettings {
        num_tune: s.n_adapt as u64,
        num_draws: (s.n_burnin + s.n_keep) as u64,
        maxdepth: s.max_tree_depth,
        // 発散とみなすエネルギーの誤差。本家の max_energy_diff の既定と同じ
        max_energy_error: 500.0,
        ..Default::default()
    };
    nuts.adapt_options.step_size_settings.target_accept = s.target_accept;
    // 質量行列。組み替えた座標では、本家と同じく、サンプルの分散だけから決めるほうがよく混ざる。
    // 元の座標の細長い谷では、勾配の分散も使う既定のほうがよい
    nuts.adapt_options.mass_matrix_options.use_grad_based_estimate = !model.is_centered();
    let error = |e: &dyn fmt::Display| SampleError::Sampler(format!("{e:#}"));

    let mut rng = StdRng::seed_from_u64(s.seed);
    for _ in 0..chain {
        rng = StdRng::from_rng(&mut rng);
    }
    let mut ws = model.workspace();
    let (mut x, mut grad) = (vec![0.0; model.dim()], vec![0.0; model.dim()]);
    let usable = (0..100).any(|_| {
        // 本家と同じ範囲
        x.fill_with(|| rng.random_range(-2.0..2.0));
        model.sampling_logp_and_grad(&mut ws, &x, &mut grad).is_finite()
            && grad.iter().all(|g| g.is_finite())
    });
    if !usable {
        return Err(SampleError::Init);
    }

    let mut original = vec![0.0; model.dim()];
    let math = CpuMath::new(Density { model, ws: model.workspace() });
    let mut sampler = nuts.new_chain(chain, math, &mut rng).map_err(|e| error(&e))?;
    sampler.set_position(&x).map_err(|e| error(&e))?;
    let mut out =
        ChainDraws { values: vec![0.0; s.n_keep * model.n_values()], ..Default::default() };
    for _ in 0..s.n_adapt + s.n_burnin {
        check_abort()?;
        sampler.draw().map_err(|e| error(&e))?;
        monitor.draws.fetch_add(1, Relaxed);
    }
    for values in out.values.chunks_exact_mut(model.n_values()) {
        check_abort()?;
        let (x, info) = sampler.draw().map_err(|e| error(&e))?;
        monitor.divergences.fetch_add(usize::from(info.diverging), Relaxed);
        monitor.draws.fetch_add(1, Relaxed);
        // 返す値と対数密度は、本家と同じ座標で求める
        model.to_original(&mut ws, &x, &mut original);
        model.constrain(&original, values);
        out.logp.push(model.logp_and_grad(&mut ws, &original, &mut grad));
        out.diverging.push(info.diverging);
        out.n_steps.push(info.num_steps);
        out.step_size.push(info.step_size);
    }
    Ok(out)
}

struct Density<'a> {
    model: &'a Model,
    ws: Workspace,
}

/// 対数密度が有限でない点。NUTS は発散として扱い、続ける。
#[derive(Debug)]
struct NotFinite;

impl fmt::Display for NotFinite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("対数密度が有限ではありません")
    }
}

impl std::error::Error for NotFinite {}

impl LogpError for NotFinite {
    fn is_recoverable(&self) -> bool {
        true
    }
}

impl HasDims for Density<'_> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".into(), self.model.dim() as u64)])
    }
}

impl CpuLogpFunc for Density<'_> {
    type LogpError = NotFinite;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;

    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn logp(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64, NotFinite> {
        let logp = self.model.sampling_logp_and_grad(&mut self.ws, x, grad);
        if logp.is_finite() { Ok(logp) } else { Err(NotFinite) }
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        x: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        Ok(x.to_vec())
    }
}

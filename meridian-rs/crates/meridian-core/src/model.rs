//! 対数事後密度と勾配。数式は `docs/meridian/model.md`。

use std::{f64::consts::PI, fmt, ops::Range};

use crate::{ChannelParams, Media, Prior, media::LANES};

/// スケーリング済みの入力。配列は行優先で、括弧の順に並べる。
pub struct Inputs<'a> {
    /// `[地域][時間]`
    pub kpi: &'a [f64],
    /// 広告、リーチとフリークエンシー、オーガニックの広告、同じく RF の順。ない種類は入れない。
    pub treatments: Vec<Treatment<'a>>,
    /// `[地域][時間][統制変数]`
    pub controls: &'a [f64],
    /// 広告以外の施策
    pub non_media: Option<NonMedia<'a>>,
    /// `[ノット][時間]`
    pub knot_weights: &'a [f64],
    pub baseline_geo: usize,
    /// `[地域][時間]` スケーリング後の KPI 1 あたりの売上。ROI か貢献度に事前分布を置くときに要る
    pub outcome_per_kpi: Option<&'a [f64]>,
    pub priors: Priors,
}

/// 広告の種類1つ分。事前分布はチャネルごと。
pub struct Treatment<'a> {
    pub media: Media,
    /// `[チャネル]` ROI か貢献度に事前分布を置くときの、掛けると増分の合計になる量
    /// (ROI なら費用の合計、貢献度なら成果の合計)。`None` なら係数に置く。
    pub total: Option<&'a [f64]>,
    pub alpha: Vec<Prior>,
    pub ec: Vec<Prior>,
    pub eta: Vec<Prior>,
    /// リーチとフリークエンシー以外で Hill を使うチャネルは、`Fixed` だけに対応
    pub slope: Vec<Prior>,
    /// ROI、貢献度、または係数 β
    pub effect: Vec<Prior>,
}

pub struct NonMedia<'a> {
    /// `[地域][時間][施策]` 標準化した値
    pub values: &'a [f64],
    /// 貢献度に事前分布を置くときの (`[施策]` 標準化した基準の値, 成果の合計)。`None` なら係数に置く
    pub contribution: Option<(&'a [f64], f64)>,
    /// 貢献度、または係数 γ
    pub effect: Vec<Prior>,
    pub xi: Vec<Prior>,
}

/// `sigma` 以外は要素ごとに指定する。`tau` は基準の地域を除く。
#[derive(Debug, Clone)]
pub struct Priors {
    pub knots: Vec<Prior>,
    pub sigma: Prior,
    pub tau: Vec<Prior>,
    pub gamma: Vec<Prior>,
    pub xi: Vec<Prior>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelError {
    /// 配列の長さが合わない、または空
    Shape(&'static str),
    /// 有限でない値や、範囲外の値がある
    Value(&'static str),
    /// ノットの重みが、隣り合う2点の補間になっていない
    KnotWeights,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(name) => write!(f, "{name} の長さが合いません"),
            Self::Value(name) => write!(f, "{name} に使えない値があります"),
            Self::KnotWeights => f.write_str("ノットの重みが、隣り合う2点の補間ではありません"),
        }
    }
}

impl std::error::Error for ModelError {}

/// パラメータの位置。並びは本家と同じ。
struct Layout {
    knots: Range<usize>,
    sigma: usize,
    tau: usize,
}

/// 広告の1チャネル分。全種類を通した番号で並べる。
struct Channel {
    alpha: usize,
    ec: usize,
    eta: usize,
    slope: usize,
    effect: usize,
    /// 地域 g の z は `z + g * stride`
    z: usize,
    stride: usize,
    total: Option<f64>,
    hill: bool,
    /// リーチとフリークエンシーの中での番号
    rf: Option<usize>,
}

/// 統制変数か、広告以外の施策の1つ分。地域の係数は `平均 + ξ z` で、平均は `effect` か、そこから解く。
struct Linear {
    effect: usize,
    xi: usize,
    z: usize,
    stride: usize,
    solve: Option<Solve>,
    /// `[地域]` 粗い回帰で見積もった、地域の係数の (中心, 精度)。NUTS の座標で z を替えるときに使う。
    /// 空なら替えない
    rough: Vec<(f64, f64)>,
}

/// 貢献度から平均を解くための定数
struct Solve {
    /// 成果の合計
    total: f64,
    /// `[地域]` 係数 1 あたりの増分
    per_geo: Vec<f64>,
    sum: f64,
}

pub struct Model {
    kpi: Vec<f64>,
    media: Vec<Media>,
    channels: Vec<Channel>,
    /// `[統制変数と施策][地域][時間]`
    data: Vec<f64>,
    linear: Vec<Linear>,
    /// `linear` の先頭にある、統制変数の数
    n_controls: usize,
    /// 時点ごとの (ノット k, k の重み, k+1 の重み)
    knots: Vec<(usize, f64, f64)>,
    baseline_geo: usize,
    /// `[地域][時間]`。ROI も貢献度もなければ空
    outcome: Vec<f64>,
    priors: Vec<Prior>,
    at: Layout,
    dims: [usize; 2],
    dim: usize,
    constant: f64,
    /// NUTS が動く座標で、ノットと地域差を組み替えるか
    centered: bool,
    /// 事前分布と同じ並びで、NUTS の座標と元の座標で値が違う要素
    recoded: Vec<bool>,
    /// `[統制変数と施策][地域]` `data` の時間の平均
    data_means: Vec<f64>,
}

/// 1サンプル分の、推定したパラメータから決まる値。本家の posterior に入る。
#[derive(Debug, Clone, PartialEq)]
pub struct Posterior {
    /// `[地域]` `tau_g`。基準の地域は 0
    pub tau_g: Vec<f64>,
    /// `[時間]` `mu_t`
    pub mu_t: Vec<f64>,
    /// 広告の種類ごと(`Inputs::treatments` の順)の `[チャネル]`。`beta_m`、`beta_rf` など。
    /// 係数に事前分布を置く種類では、推定した値と同じ
    pub beta: Vec<Vec<f64>>,
    /// 広告の種類ごとの `[地域][チャネル]`。`beta_gm`、`beta_grf` など
    pub beta_g: Vec<Vec<f64>>,
    /// `[地域][統制変数]`
    pub gamma_gc: Vec<f64>,
    /// `[施策]` 係数に事前分布を置くときは、推定した値と同じ
    pub gamma_n: Vec<f64>,
    /// `[地域][施策]`
    pub gamma_gn: Vec<f64>,
}

/// [`Model::evaluate`] に渡す点の座標
#[derive(Clone, Copy, PartialEq)]
enum Space {
    /// 制約のない実数
    Free,
    /// NUTS が動く座標
    Sampling,
    /// パラメータの値そのもの(固定値を含む)。順向きの計算だけをして、勾配は求めない
    Values,
}

/// 計算中に使う配列。1チェーンに1つ用意し、使い回す。
pub struct Workspace {
    values: Vec<f64>,
    dvalues: Vec<f64>,
    adjoint: Vec<f64>,
    params: Vec<ChannelParams>,
    /// `[チャネル][地域][時間]` 変換後の値と、その α での微分
    h: Vec<f64>,
    dh: Vec<f64>,
    /// `[RF のチャネル][地域][時間]` ec と傾きでの微分
    dec: Vec<f64>,
    dslope: Vec<f64>,
    scratch: Vec<f64>,
    /// `[チャネル][地域]` 広告の係数
    beta: Vec<f64>,
    /// `[チャネル][地域]` 平均の z での微分
    mean_dz: Vec<f64>,
    /// `[チャネル]` 平均の (effect, η, α, ec, 傾き) での微分
    mean_d: Vec<[f64; 5]>,
    /// `[チャネル]` 地域の係数の平均(対数正規なら、対数の平均)
    mean: Vec<f64>,
    /// `[チャネル]` 平均への勾配
    mean_adjoint: Vec<f64>,
    /// `[統制変数と施策]` 係数の平均
    linear_mean: Vec<f64>,
    mu: Vec<f64>,
    dmu: Vec<f64>,
    /// `[地域][時間]`
    residual: Vec<f64>,
    /// `[地域]` 組み替えで使う、広告と統制変数などの寄与の時間の平均
    level: Vec<f64>,
}

impl Model {
    pub fn new(inputs: Inputs) -> Result<Self, ModelError> {
        let p = inputs.priors;
        let shape = |ok: bool, name| if ok { Ok(()) } else { Err(ModelError::Shape(name)) };
        let require = |ok: bool, name| if ok { Ok(()) } else { Err(ModelError::Value(name)) };
        let finite = |v: &[f64], name| require(v.iter().all(|v| v.is_finite()), name);
        let dims = inputs.treatments.first().ok_or(ModelError::Shape("treatments"))?.media.dims();
        let [n_geos, n_times, _] = dims;
        let cells = n_geos * n_times;
        // 全国モデル(地域が1つ)では、地域の係数は正規分布。本家と同じ
        let normal = n_geos == 1;
        let n_controls = p.gamma.len();
        shape(inputs.kpi.len() == cells, "kpi")?;
        shape(inputs.controls.len() == cells * n_controls, "controls")?;
        shape(
            !p.knots.is_empty() && inputs.knot_weights.len() == p.knots.len() * n_times,
            "knot_weights",
        )?;
        shape(inputs.baseline_geo < n_geos, "baseline_geo")?;
        shape(p.tau.len() == n_geos - 1, "tau")?;
        shape(p.xi.len() == n_controls, "xi")?;
        finite(inputs.kpi, "kpi")?;
        finite(inputs.controls, "controls")?;
        require(p.sigma.is_positive(), "sigma")?;
        let outcome = match inputs.outcome_per_kpi {
            None => Vec::new(),
            Some(outcome) => {
                shape(outcome.len() == cells, "outcome_per_kpi")?;
                finite(outcome, "outcome_per_kpi")?;
                outcome.to_vec()
            }
        };
        let knots = interpolation(inputs.knot_weights, p.knots.len(), n_times)?;

        let mut priors = Vec::new();
        let mut add = |new: Vec<Prior>| {
            let start = priors.len();
            priors.extend(new);
            start
        };
        let standard = |n| vec![Prior::Normal { loc: 0.0, scale: 1.0 }; n];
        let n_knots = p.knots.len();
        add(p.knots);
        let at = Layout { knots: 0..n_knots, sigma: add(vec![p.sigma]), tau: add(p.tau) };

        let mut media = Vec::new();
        let mut channels = Vec::new();
        let mut n_rf = 0;
        for mut t in inputs.treatments {
            let [g, times, n_channels] = t.media.dims();
            shape([g, times] == [n_geos, n_times], "media")?;
            // 対数正規で総量から解くと、係数の大きさは h の定数倍を打ち消す
            if !normal && t.total.is_some() {
                t.media.set_scale_free();
            }
            for (v, name) in [
                (&t.alpha, "alpha"),
                (&t.ec, "ec"),
                (&t.eta, "eta"),
                (&t.slope, "slope"),
                (&t.effect, "effect"),
            ] {
                shape(v.len() == n_channels, name)?;
            }
            let rf = t.media.is_reach_frequency();
            let hill = t.media.saturation();
            require(t.ec.iter().all(Prior::is_positive), "ec")?;
            require(
                t.slope.iter().zip(hill).all(|(s, &hill)| match s {
                    _ if !hill => true,
                    Prior::Fixed(v) => *v > 0.0,
                    s => rf && s.is_positive(),
                }),
                "slope",
            )?;
            require(
                t.alpha.iter().all(|a| match *a {
                    Prior::Uniform { low, high } | Prior::TruncatedNormal { low, high, .. } => {
                        low >= 0.0 && high <= 1.0
                    }
                    Prior::Beta { .. } => true,
                    Prior::Fixed(v) => (0.0..=1.0).contains(&v),
                    _ => false,
                }),
                "alpha",
            )?;
            if let Some(total) = t.total {
                shape(total.len() == n_channels, "total")?;
                shape(!outcome.is_empty(), "outcome_per_kpi")?;
                finite(total, "total")?;
                require(total.iter().all(|v| *v > 0.0), "total")?;
                // 対数正規のときは、増分の対数を取る
                require(normal || t.effect.iter().all(Prior::is_positive), "effect")?;
            }
            let start = [t.alpha, t.ec, t.eta, t.slope].map(&mut add);
            let z = add(standard(n_geos * n_channels));
            let effect = add(t.effect);
            for m in 0..n_channels {
                let [alpha, ec, eta, slope] = start.map(|s| s + m);
                channels.push(Channel {
                    alpha,
                    ec,
                    eta,
                    slope,
                    effect: effect + m,
                    z: z + m,
                    stride: n_channels,
                    total: t.total.map(|v| v[m]),
                    hill: hill[m],
                    rf: rf.then_some(n_rf + m),
                });
            }
            n_rf += if rf { n_channels } else { 0 };
            media.push(t.media);
        }

        // `[地域][時間][列]` を `[列][地域][時間]` に並べ替える
        let columns = |v: &[f64], n: usize| -> Vec<f64> {
            (0..n).flat_map(|c| v.iter().skip(c).step_by(n).copied()).collect()
        };
        let mut data = columns(inputs.controls, n_controls);
        let mut linear = Vec::new();
        let gamma = add(p.gamma);
        let xi = add(p.xi);
        let z = add(standard(n_geos * n_controls));
        linear.extend((0..n_controls).map(|c| Linear {
            effect: gamma + c,
            xi: xi + c,
            z: z + c,
            stride: n_controls,
            solve: None,
            rough: Vec::new(),
        }));
        if let Some(t) = inputs.non_media {
            let n = t.effect.len();
            shape(t.xi.len() == n, "xi_n")?;
            shape(t.values.len() == cells * n, "non_media")?;
            finite(t.values, "non_media")?;
            let values = columns(t.values, n);
            let xi = add(t.xi);
            let z = add(standard(n_geos * n));
            let effect = add(t.effect);
            for (c, values) in values.chunks_exact(cells).enumerate() {
                let solve = match t.contribution {
                    None => None,
                    Some((baseline, total)) => {
                        shape(baseline.len() == n, "baseline")?;
                        shape(!outcome.is_empty(), "outcome_per_kpi")?;
                        finite(baseline, "baseline")?;
                        finite(&[total], "total")?;
                        let per_geo: Vec<f64> = values
                            .chunks_exact(n_times)
                            .zip(outcome.chunks_exact(n_times))
                            .map(|(x, w)| x.iter().zip(w).map(|(x, w)| w * (x - baseline[c])).sum())
                            .collect();
                        let sum: f64 = per_geo.iter().sum();
                        require(sum != 0.0, "non_media")?;
                        Some(Solve { total, per_geo, sum })
                    }
                };
                let rough = Vec::new();
                linear.push(Linear {
                    effect: effect + c,
                    xi: xi + c,
                    z: z + c,
                    stride: n,
                    solve,
                    rough,
                });
            }
            data.extend(values);
        }
        require(priors.iter().all(Prior::is_valid), "priors")?;
        // 組み替えは、ノットと地域差の事前分布が幅の広い正規分布で、ノットの重みの合計が 1 のときだけ。
        // 幅が狭いと、値そのものが事前分布で決まるので、組み替えるとかえって相関が増える
        let broad = |p: &Prior| matches!(*p, Prior::Normal { scale, .. } if scale >= 1.0);
        let centered = priors[at.knots.clone()].iter().all(broad)
            && priors[at.tau..at.tau + n_geos - 1].iter().all(broad)
            && knots.iter().all(|&(_, w0, w1)| (w0 + w1 - 1.0).abs() < 1e-9);
        // ノットを組み替えられないモデルでは、z も替えない(細長い谷が残ると、速くならない)。
        // 貢献度から平均を解く施策は、平均が z によるので、どのモデルでも替えない
        if centered && !normal {
            rough_regression(inputs.kpi, &data, &mut linear, n_geos);
        }
        // NUTS の座標と元の座標で値が違う要素。どれも固定値でない正規分布なので、座標がそのまま値になる
        let mut recoded = vec![false; priors.len()];
        if centered {
            recoded[at.knots.clone()].fill(true);
            recoded[at.tau..at.tau + n_geos - 1].fill(true);
        }
        for l in linear.iter().filter(|l| !l.rough.is_empty()) {
            (0..n_geos).for_each(|g| recoded[l.z + g * l.stride] = true);
        }
        let data_means =
            data.chunks_exact(n_times).map(|v| v.iter().sum::<f64>() / n_times as f64).collect();
        Ok(Self {
            centered,
            recoded,
            data_means,
            kpi: inputs.kpi.to_vec(),
            media,
            channels,
            data,
            linear,
            n_controls,
            knots,
            baseline_geo: inputs.baseline_geo,
            outcome,
            dim: priors.iter().filter(|p| !matches!(p, Prior::Fixed(_))).count(),
            constant: priors.iter().map(Prior::constant).sum::<f64>()
                - 0.5 * cells as f64 * (2.0 * PI).ln(),
            priors,
            at,
            dims: [n_geos, n_times],
        })
    }

    /// NUTS の座標で、ノットと地域差を組み替えているか
    pub(crate) fn is_centered(&self) -> bool {
        self.centered
    }

    /// 広告の種類ごとの変換前の値。[`Inputs::treatments`] の順
    pub(crate) fn media(&self) -> &[Media] {
        &self.media
    }

    /// 全種類を通したチャネルごとの、変換のパラメータ。`values` は [`Self::constrain`] の出力の並び。
    pub(crate) fn channel_params(&self, values: &[f64]) -> Vec<ChannelParams> {
        let params = |c: &Channel| ChannelParams {
            alpha: values[c.alpha],
            ec: values[c.ec],
            slope: values[c.slope],
        };
        self.channels.iter().map(params).collect()
    }

    /// [`Self::constrain`] の出力のうち、Hill を使わないチャネルの ec と傾きの位置
    pub(crate) fn unused_hill(&self) -> impl Iterator<Item = usize> {
        self.channels.iter().filter(|c| !c.hill).flat_map(|c| [c.ec, c.slope])
    }

    /// 推定するパラメータの数
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 固定値も含めたパラメータの数。[`Self::constrain`] の出力の長さ
    pub fn n_values(&self) -> usize {
        self.priors.len()
    }

    /// 制約のない空間の点を、パラメータの値に直す。並びは本家と同じ。
    pub fn constrain(&self, x: &[f64], out: &mut [f64]) {
        let mut x = x.iter();
        for (prior, out) in self.priors.iter().zip(out) {
            *out = match prior {
                Prior::Fixed(v) => *v,
                prior => prior.eval(*x.next().unwrap()).value,
            };
        }
    }

    pub fn workspace(&self) -> Workspace {
        let [n_geos, n_times] = self.dims;
        let n_channels = self.channels.len();
        let n_rf = self.channels.iter().filter(|c| c.rf.is_some()).count();
        let zeros = |n| vec![0.0; n];
        let series = n_channels * n_geos * n_times;
        Workspace {
            values: zeros(self.priors.len()),
            dvalues: zeros(self.priors.len()),
            adjoint: zeros(self.priors.len()),
            params: Vec::with_capacity(n_channels),
            h: zeros(series),
            dh: zeros(series),
            dec: zeros(n_rf * n_geos * n_times),
            dslope: zeros(n_rf * n_geos * n_times),
            scratch: Vec::new(),
            beta: zeros(n_channels * n_geos),
            mean_dz: zeros(n_channels * n_geos),
            mean_d: vec![[0.0; 5]; n_channels],
            mean: zeros(n_channels),
            mean_adjoint: zeros(n_channels),
            linear_mean: zeros(self.linear.len()),
            mu: zeros(n_times),
            dmu: zeros(n_times),
            residual: zeros(n_geos * n_times),
            level: zeros(n_geos),
        }
    }

    /// 対数事後密度を返し、勾配を `grad` に書く。`x` は制約のない空間の点。
    ///
    /// # Panics
    /// `x` か `grad` の長さが [`Self::dim`] と違うとき。
    pub fn logp_and_grad(&self, ws: &mut Workspace, x: &[f64], grad: &mut [f64]) -> f64 {
        assert_eq!(x.len(), self.dim);
        assert_eq!(grad.len(), self.dim);
        self.evaluate(ws, x, grad, Space::Free)
    }

    /// 推定した1サンプルから、残りの値を求める。`values` は [`Self::constrain`] の出力の並び。
    ///
    /// # Panics
    /// `values` の長さが [`Self::n_values`] と違うとき。
    pub fn posterior(&self, ws: &mut Workspace, values: &[f64]) -> Posterior {
        assert_eq!(values.len(), self.priors.len());
        self.evaluate(ws, values, &mut [], Space::Values);
        let [n_geos, _] = self.dims;
        let v = &ws.values;
        let mut tau_g = v[self.at.tau..self.at.tau + n_geos - 1].to_vec();
        tau_g.insert(self.baseline_geo, 0.0);
        let (mut beta, mut beta_g) = (Vec::new(), Vec::new());
        let mut first = 0;
        for media in &self.media {
            let n = media.dims()[2];
            beta.push(ws.mean[first..first + n].to_vec());
            let coefficients = &ws.beta;
            let by_geo = |g| (first..first + n).map(move |j| coefficients[j * n_geos + g]);
            beta_g.push((0..n_geos).flat_map(by_geo).collect());
            first += n;
        }
        let (controls, non_media) = self.linear.split_at(self.n_controls);
        let (mean_c, mean_n) = ws.linear_mean.split_at(self.n_controls);
        let by_geo = |linear: &[Linear], mean: &[f64]| -> Vec<f64> {
            (0..n_geos)
                .flat_map(|g| {
                    linear.iter().zip(mean).map(move |(l, m)| m + v[l.xi] * v[l.z + g * l.stride])
                })
                .collect()
        };
        Posterior {
            tau_g,
            mu_t: ws.mu.clone(),
            beta,
            beta_g,
            gamma_gc: by_geo(controls, mean_c),
            gamma_n: mean_n.to_vec(),
            gamma_gn: by_geo(non_media, mean_n),
        }
    }

    /// NUTS が動く座標 `y` での対数密度と勾配。[`Self::logp_and_grad`] の座標から、次の2つを替える。
    ///
    /// **ノットと地域差。** 切片や地域差は、広告や統制変数の寄与と打ち消し合い、事後分布が細長い谷に
    /// なる。地域 g の寄与の時間の平均を m_g として、ノット b と地域差 τ(基準の地域は 0)の代わりに、
    /// b + (τ + m) の全地域平均と、(τ_g + m_g) - m_基準 を動かす。
    ///
    /// **統制変数の地域差。** 地域の係数 γ + ξ z がデータでよく決まると、γ、ξ、z が強く相関する。
    /// 粗い回帰で見積もった係数の中心 c と精度 p を使い、z の代わりに
    /// w = (z - ξ p (c - γ) / (1 + ξ² p)) √(1 + ξ² p) を動かす。w の事後分布は、ξ が大きくても
    /// 小さくても、幅がほぼ 1 になる。
    ///
    /// どちらの変換も三角行列なので、ヤコビアンは対角の積だけ。返す値は、[`Self::to_original`] した点の
    /// [`Self::logp_and_grad`] に、その対数 -Σ ln(1 + ξ² p) / 2 を足したもの。
    /// 組み替えが使えないモデル(ノットや地域差の事前分布が、幅の広い正規分布でないなど)では、
    /// `y` は元の座標そのもの。
    ///
    /// # Panics
    /// `y` か `grad` の長さが [`Self::dim`] と違うとき。
    pub fn sampling_logp_and_grad(&self, ws: &mut Workspace, y: &[f64], grad: &mut [f64]) -> f64 {
        assert_eq!(y.len(), self.dim);
        assert_eq!(grad.len(), self.dim);
        self.evaluate(ws, y, grad, Space::Sampling)
    }

    /// NUTS が動く座標の点を、[`Self::logp_and_grad`] の座標に戻して `x` に書く。
    ///
    /// # Panics
    /// `y` か `x` の長さが [`Self::dim`] と違うとき。
    pub fn to_original(&self, ws: &mut Workspace, y: &[f64], x: &mut [f64]) {
        // `x` は勾配の置き場に使ってから、上書きする
        assert_eq!(y.len(), self.dim);
        assert_eq!(x.len(), self.dim);
        self.evaluate(ws, y, x, Space::Sampling);
        let free = self.priors.iter().zip(&self.recoded).zip(&ws.values);
        let free = free.filter(|((p, _), _)| !matches!(p, Prior::Fixed(_)));
        for ((x, y), ((_, &recoded), value)) in x.iter_mut().zip(y).zip(free) {
            *x = if recoded { *value } else { *y };
        }
    }

    /// 長さは呼ぶ側で確かめる。`Space::Values` では `grad` を使わず、戻り値に意味はない。
    fn evaluate(&self, ws: &mut Workspace, x: &[f64], grad: &mut [f64], space: Space) -> f64 {
        let sampling = space == Space::Sampling;
        let [n_geos, n_times] = self.dims;
        let cells = n_geos * n_times;
        let normal = n_geos == 1;
        let at = &self.at;

        let centered = sampling && self.centered;
        let n_knots = at.knots.len();
        let taus = at.tau..at.tau + n_geos - 1;

        let mut logp = self.constant;
        let mut free = x.iter().zip(grad.iter_mut());
        if space == Space::Values {
            ws.values.copy_from_slice(x);
        } else {
            let slots = self.priors.iter().zip(&mut ws.values).zip(&mut ws.dvalues);
            for (i, ((prior, value), dvalue)) in slots.enumerate() {
                if let Prior::Fixed(v) = *prior {
                    *value = v;
                } else {
                    let (u, grad) = free.next().unwrap();
                    if sampling && self.recoded[i] {
                        // 元の値はほかのパラメータが決まってから求め、事前分布もそのときに足す
                        (*value, *dvalue, *grad) = (*u, 1.0, 0.0);
                    } else {
                        let e = prior.eval(*u);
                        (*value, *dvalue) = (e.value, e.dvalue);
                        logp += e.logp;
                        *grad = e.dlogp;
                    }
                }
            }
        }
        let v = &ws.values;
        let adjoint = &mut ws.adjoint;
        adjoint.fill(0.0);

        // 広告の変換
        ws.params.clear();
        ws.params.extend(self.channels.iter().map(|c| ChannelParams {
            alpha: v[c.alpha],
            ec: v[c.ec],
            slope: v[c.slope],
        }));
        let (mut first, mut first_rf) = (0, 0);
        for media in &self.media {
            let n = media.dims()[2];
            let params = &ws.params[first..first + n];
            let range = first * cells..(first + n) * cells;
            let (h, dh) = (&mut ws.h[range.clone()], &mut ws.dh[range]);
            if media.is_reach_frequency() {
                let rf = first_rf * cells..(first_rf + n) * cells;
                let d = [dh, &mut ws.dec[rf.clone()], &mut ws.dslope[rf]];
                media.hill_adstock(params, h, d, &mut ws.scratch);
                first_rf += n;
            } else {
                media.adstock_hill(params, h, dh);
            }
            first += n;
        }
        let series = |g: usize| g * n_times..(g + 1) * n_times;

        // Σ w × (h、h の α、ec、傾きでの微分)
        let moments = |j: usize, g: usize, w: &[f64]| -> [f64; 4] {
            let c = &self.channels[j];
            let range = (j * n_geos + g) * n_times..(j * n_geos + g + 1) * n_times;
            let [h, dh, hh] = dots(w, &ws.h[range.clone()], &ws.dh[range]);
            match c.rf {
                Some(k) => {
                    let range = (k * n_geos + g) * n_times..(k * n_geos + g + 1) * n_times;
                    [h, dh, dot(w, &ws.dec[range.clone()]), dot(w, &ws.dslope[range])]
                }
                None => {
                    // dh/dec = -傾き / ec × h(1 - h)。Hill がなければ ec によらない
                    let p = &ws.params[j];
                    let factor = if c.hill { -p.slope / p.ec } else { 0.0 };
                    [h, dh, factor * (h - hh), 0.0]
                }
            }
        };

        // 地域ごとの係数。ROI と貢献度のときは、その値になる平均を逆算する。
        // 係数は、正規なら 平均 + η z、対数正規なら exp(平均 + η z)。
        for (j, c) in self.channels.iter().enumerate() {
            let z = |g: usize| v[c.z + g * c.stride];
            let (eta, effect) = (v[c.eta], v[c.effect]);
            let beta = &mut ws.beta[j * n_geos..][..n_geos];
            let mean_dz = &mut ws.mean_dz[j * n_geos..][..n_geos];
            for (g, beta) in beta.iter_mut().enumerate() {
                *beta = if normal { eta * z(g) } else { (eta * z(g)).exp() };
            }
            let mean = match c.total {
                None => {
                    mean_dz.fill(0.0);
                    ws.mean_d[j] = [1.0, 0.0, 0.0, 0.0, 0.0];
                    effect
                }
                Some(total) if normal => {
                    // 平均 = (増分の合計 - η Σ M z) / Σ M
                    let (mut sum, mut sum_z) = (0.0, 0.0);
                    for (g, m) in mean_dz.iter_mut().enumerate() {
                        *m = moments(j, g, &self.outcome[series(g)])[0];
                        sum += *m;
                        sum_z += *m * z(g);
                    }
                    let mean = (effect * total - eta * sum_z) / sum;
                    mean_dz.iter_mut().for_each(|m| *m *= -eta / sum);
                    // 全国モデルだけなので、地域はもう一度回っても軽い
                    let mut theta = [0.0; 3];
                    for (g, beta) in beta.iter().enumerate() {
                        let [_, a, e, s] = moments(j, g, &self.outcome[series(g)]);
                        for (t, d) in theta.iter_mut().zip([a, e, s]) {
                            *t -= d * (mean + beta) / sum;
                        }
                    }
                    let [a, e, s] = theta;
                    ws.mean_d[j] = [total / sum, -sum_z / sum, a, e, s];
                    mean
                }
                Some(total) => {
                    // 平均 = ln(増分の合計) - ln Σ M exp(η z)
                    let (mut sum, mut sum_z, mut theta) = (0.0, 0.0, [0.0; 3]);
                    for (g, (beta, via)) in beta.iter().zip(&mut *mean_dz).enumerate() {
                        let [h, a, e, s] = moments(j, g, &self.outcome[series(g)]);
                        *via = h * beta;
                        sum += *via;
                        sum_z += *via * z(g);
                        theta[0] += a * beta;
                        theta[1] += e * beta;
                        theta[2] += s * beta;
                    }
                    mean_dz.iter_mut().for_each(|via| *via *= -eta / sum);
                    let [a, e, s] = theta.map(|t| -t / sum);
                    ws.mean_d[j] = [1.0 / effect, -sum_z / sum, a, e, s];
                    effect.ln() + total.ln() - sum.ln()
                }
            };
            ws.mean[j] = mean;
            if normal {
                beta.iter_mut().for_each(|b| *b += mean);
            } else {
                let mean = mean.exp();
                beta.iter_mut().for_each(|b| *b *= mean);
            }
        }

        for (mean, l) in ws.linear_mean.iter_mut().zip(&self.linear) {
            *mean = match &l.solve {
                None => v[l.effect],
                Some(s) => {
                    let sum_z: f64 =
                        s.per_geo.iter().enumerate().map(|(g, m)| m * v[l.z + g * l.stride]).sum();
                    (v[l.effect] * s.total - v[l.xi] * sum_z) / s.sum
                }
            };
        }

        // 地域 g の地域差がある位置。基準の地域にはない
        let tau_index = |g: usize| {
            (g != self.baseline_geo).then(|| at.tau + g - usize::from(g > self.baseline_geo))
        };

        // 組み替えた座標から、統制変数の z の元の値を求める
        if sampling {
            for l in &self.linear {
                let (gamma, xi) = (ws.values[l.effect], ws.values[l.xi]);
                for (g, &(center, p)) in l.rough.iter().enumerate() {
                    let q = 1.0 + xi * xi * p;
                    let z = &mut ws.values[l.z + g * l.stride];
                    *z = xi * p * (center - gamma) / q + *z / q.sqrt();
                    let e = self.priors[l.z + g * l.stride].eval(*z);
                    logp += e.logp - 0.5 * q.ln();
                }
            }
        }
        let v = &ws.values;

        // 組み替えた座標から、ノットと地域差の元の値を求める
        if centered {
            for (g, level) in ws.level.iter_mut().enumerate() {
                let media: f64 = (0..self.channels.len())
                    .map(|j| {
                        let i = (j * n_geos + g) * n_times;
                        ws.beta[j * n_geos + g] * ws.h[i..i + n_times].iter().sum::<f64>()
                    })
                    .sum();
                let linear: f64 = (self.linear.iter().zip(&ws.linear_mean).enumerate())
                    .map(|(i, (l, mean))| {
                        (mean + v[l.xi] * v[l.z + g * l.stride]) * self.data_means[i * n_geos + g]
                    })
                    .sum();
                *level = media / n_times as f64 + linear;
            }
            let base = ws.level[self.baseline_geo];
            let mean_tau = ws.values[taus.clone()].iter().sum::<f64>() / n_geos as f64;
            for g in 0..n_geos {
                if let Some(i) = tau_index(g) {
                    ws.values[i] += base - ws.level[g];
                }
            }
            for value in &mut ws.values[..n_knots] {
                *value -= base + mean_tau;
            }
            for i in (0..n_knots).chain(taus.clone()) {
                let e = self.priors[i].eval(ws.values[i]);
                logp += e.logp;
                adjoint[i] = e.dlogp;
            }
        }
        let v = &ws.values;

        for (mu, &(k, w0, w1)) in ws.mu.iter_mut().zip(&self.knots) {
            *mu = w0 * v[k] + if w1 != 0.0 { w1 * v[k + 1] } else { 0.0 };
        }
        if space == Space::Values {
            return logp;
        }
        ws.dmu.fill(0.0);
        ws.mean_adjoint.fill(0.0);

        let sigma = v[at.sigma];
        let precision = 1.0 / (sigma * sigma);
        let mut squares = 0.0;
        for g in 0..n_geos {
            let tau_at = tau_index(g);
            let tau = tau_at.map_or(0.0, |i| v[i]);
            let r = &mut ws.residual[series(g)];
            for ((r, y), mu) in r.iter_mut().zip(&self.kpi[series(g)]).zip(&ws.mu) {
                *r = y - tau - mu;
            }
            for j in 0..self.channels.len() {
                let i = (j * n_geos + g) * n_times;
                subtract(r, ws.beta[j * n_geos + g], &ws.h[i..i + n_times]);
            }
            let data = |i: usize| &self.data[(i * n_geos + g) * n_times..][..n_times];
            for (i, (l, mean)) in self.linear.iter().zip(&ws.linear_mean).enumerate() {
                subtract(r, mean + v[l.xi] * v[l.z + g * l.stride], data(i));
            }

            // ここから逆向き。r / σ² が、予測値への勾配。
            let (sum, square) = sum_and_square(r);
            squares += square;
            if let Some(i) = tau_at {
                adjoint[i] += sum * precision;
            }
            ws.dmu.iter_mut().zip(&*r).for_each(|(d, r)| *d += r);
        }
        for (d, &(k, w0, w1)) in ws.dmu.iter().zip(&self.knots) {
            adjoint[at.knots.start + k] += d * precision * w0;
            if w1 != 0.0 {
                adjoint[at.knots.start + k + 1] += d * precision * w1;
            }
        }
        if centered {
            // ここまでで、ノットと地域差の元の値への勾配がそろった。座標への勾配に直し、
            // m_g を通る分は、重み w_g を予測値への勾配に足して、下の逆向きの計算にまとめる
            let knots: f64 = adjoint[..n_knots].iter().sum();
            let others: f64 = adjoint[taus.clone()].iter().sum();
            for g in 0..n_geos {
                let w = tau_index(g).map_or(others - knots, |i| -adjoint[i]);
                let add = w / (n_times as f64 * precision);
                ws.residual[series(g)].iter_mut().for_each(|r| *r += add);
            }
            for a in &mut adjoint[taus.clone()] {
                *a -= knots / n_geos as f64;
            }
        }
        for g in 0..n_geos {
            let r = &ws.residual[series(g)];
            let data = |i: usize| &self.data[(i * n_geos + g) * n_times..][..n_times];
            for (j, c) in self.channels.iter().enumerate() {
                let [h, a, e, s] = moments(j, g, r);
                let beta = ws.beta[j * n_geos + g] * precision;
                // 平均(対数正規なら係数の対数の平均)への勾配
                let d = h * if normal { precision } else { beta };
                ws.mean_adjoint[j] += d;
                adjoint[c.alpha] += a * beta;
                adjoint[c.ec] += e * beta;
                adjoint[c.slope] += s * beta;
                let z = c.z + g * c.stride;
                adjoint[c.eta] += d * v[z];
                adjoint[z] = d;
            }
            for (i, l) in self.linear.iter().enumerate() {
                let d = dot(r, data(i)) * precision;
                let z = l.z + g * l.stride;
                adjoint[l.effect] += d; // いったん平均への勾配をためる
                adjoint[l.xi] += d * v[z];
                adjoint[z] = d * v[l.xi];
            }
        }
        logp -= cells as f64 * sigma.ln() + 0.5 * squares * precision;
        adjoint[at.sigma] = (squares * precision - cells as f64) / sigma;
        // 平均への勾配を、平均を決めるパラメータに配る
        for (j, c) in self.channels.iter().enumerate() {
            let s = ws.mean_adjoint[j];
            let [d_effect, d_eta, d_alpha, d_ec, d_slope] = ws.mean_d[j];
            adjoint[c.effect] = s * d_effect;
            adjoint[c.eta] += s * d_eta;
            adjoint[c.alpha] += s * d_alpha;
            adjoint[c.ec] += s * d_ec;
            adjoint[c.slope] += s * d_slope;
            let mean_dz = &ws.mean_dz[j * n_geos..][..n_geos];
            // 対数正規で、増分の半分を超える地域があると、z の勾配は大きな値どうしの引き算になる。
            // その地域だけは、ほかの地域の和を直接取って、桁落ちを避ける。
            let dominant =
                (!normal).then(|| mean_dz.iter().position(|m| -m > 0.5 * v[c.eta])).flatten();
            let rest = dominant.map(|top| {
                let others = (0..n_geos).filter(|&g| g != top);
                let d: f64 = others.clone().map(|g| adjoint[c.z + g * c.stride]).sum();
                let dz: f64 = others.map(|g| mean_dz[g]).sum();
                -adjoint[c.z + top * c.stride] * dz + mean_dz[top] * d
            });
            for (g, m) in mean_dz.iter().enumerate() {
                let z = &mut adjoint[c.z + g * c.stride];
                *z = match rest {
                    Some(value) if dominant == Some(g) => value,
                    _ => v[c.eta] * *z + s * m,
                };
            }
        }
        for l in &self.linear {
            if let Some(solve) = &l.solve {
                let total = adjoint[l.effect];
                let scale = total / solve.sum;
                adjoint[l.effect] = scale * solve.total;
                for (g, m) in solve.per_geo.iter().enumerate() {
                    let z = l.z + g * l.stride;
                    adjoint[l.xi] -= scale * m * v[z];
                    adjoint[z] -= scale * m * v[l.xi];
                }
            }
        }

        // 値への勾配を、組み替えた座標への勾配に直す
        if sampling {
            for l in &self.linear {
                let (gamma, xi) = (v[l.effect], v[l.xi]);
                for (g, &(center, p)) in l.rough.iter().enumerate() {
                    let at_z = l.z + g * l.stride;
                    let (q, z) = (1.0 + xi * xi * p, v[at_z]);
                    let a = adjoint[at_z] + self.priors[at_z].eval(z).dlogp;
                    // w / √q
                    let own = z - xi * p * (center - gamma) / q;
                    let dz_dxi = p * (center - gamma) * (2.0 - q) / (q * q) - own * xi * p / q;
                    adjoint[at_z] = a / q.sqrt();
                    adjoint[l.effect] -= a * xi * p / q;
                    adjoint[l.xi] += a * dz_dxi - xi * p / q;
                }
            }
        }

        let free = self.priors.iter().zip(&*adjoint).zip(&ws.dvalues);
        let free = free.filter(|((p, _), _)| !matches!(p, Prior::Fixed(_)));
        for (grad, ((_, a), d)) in grad.iter_mut().zip(free) {
            *grad += a * d;
        }
        logp
    }
}

fn interpolation(
    w: &[f64],
    n_knots: usize,
    n_times: usize,
) -> Result<Vec<(usize, f64, f64)>, ModelError> {
    (0..n_times)
        .map(|t| {
            let at = |k: usize| w[k * n_times + t];
            let first = (0..n_knots).find(|&k| at(k) != 0.0).unwrap_or(0);
            let next = if first + 1 < n_knots { at(first + 1) } else { 0.0 };
            let rest_is_zero = (first + 2..n_knots).all(|k| at(k) == 0.0);
            if rest_is_zero && at(first).is_finite() && next.is_finite() {
                Ok((first, at(first), next))
            } else {
                Err(ModelError::KnotWeights)
            }
        })
        .collect()
}

/// 広告を無視した粗い回帰で、地域ごとの係数の中心と精度を見積もる。
///
/// KPI と列から地域の平均と時点の平均を引き、地域と列ごとに単回帰する。事後分布は変えないので、
/// 見積もりがずれても、NUTS の効率が落ちるだけ。
fn rough_regression(kpi: &[f64], data: &[f64], linear: &mut [Linear], n_geos: usize) {
    if linear.iter().all(|l| l.solve.is_some()) {
        return;
    }
    let (cells, n_times) = (kpi.len(), kpi.len() / n_geos);
    let demean = |v: &[f64]| {
        let geo: Vec<f64> =
            v.chunks_exact(n_times).map(|v| v.iter().sum::<f64>() / n_times as f64).collect();
        let time: Vec<f64> = (0..n_times)
            .map(|t| v.iter().skip(t).step_by(n_times).sum::<f64>() / n_geos as f64)
            .collect();
        let all = geo.iter().sum::<f64>() / n_geos as f64;
        (0..cells).map(|i| v[i] - geo[i / n_times] - time[i % n_times] + all).collect::<Vec<_>>()
    };
    let y = demean(kpi);
    let mut residual = y.clone();
    for (i, l) in linear.iter_mut().enumerate().filter(|(_, l)| l.solve.is_none()) {
        let x = demean(&data[i * cells..][..cells]);
        for g in 0..n_geos {
            let cell = g * n_times..(g + 1) * n_times;
            let (x, y) = (&x[cell.clone()], &y[cell.clone()]);
            let square = dot(x, x);
            // 動きのない列は、替えない
            let center = if square > 1e-12 { dot(x, y) / square } else { 0.0 };
            l.rough.push((center, if square > 1e-12 { square } else { 0.0 }));
            subtract(&mut residual[cell], center, x);
        }
    }
    // Σx² を残差の分散で割ると、精度になる
    let variance = dot(&residual, &residual) / cells as f64;
    for (_, p) in linear.iter_mut().flat_map(|l| &mut l.rough) {
        *p = if variance > 1e-12 { *p / variance } else { 0.0 };
    }
}

fn subtract(r: &mut [f64], scale: f64, x: &[f64]) {
    r.iter_mut().zip(x).for_each(|(r, x)| *r -= scale * x);
}

// 足す順を変えないと SIMD にならないので、合計は LANES 本に分けて取る。

/// (Σr, Σr²)
fn sum_and_square(r: &[f64]) -> (f64, f64) {
    let (mut s, mut q) = ([0.0; LANES], [0.0; LANES]);
    let (blocks, rest) = r.as_chunks::<LANES>();
    for r in blocks {
        for k in 0..LANES {
            s[k] += r[k];
            q[k] += r[k] * r[k];
        }
    }
    let tail = rest.iter().fold((0.0, 0.0), |(s, q), r| (s + r, q + r * r));
    (s.iter().sum::<f64>() + tail.0, q.iter().sum::<f64>() + tail.1)
}

fn dot(w: &[f64], x: &[f64]) -> f64 {
    let mut s = [0.0; LANES];
    let ((w, wt), (x, xt)) = (w.as_chunks::<LANES>(), x.as_chunks::<LANES>());
    for (w, x) in w.iter().zip(x) {
        for k in 0..LANES {
            s[k] += w[k] * x[k];
        }
    }
    s.iter().sum::<f64>() + wt.iter().zip(xt).map(|(w, x)| w * x).sum::<f64>()
}

/// `[Σ w h, Σ w dh, Σ w h²]`
fn dots(w: &[f64], h: &[f64], dh: &[f64]) -> [f64; 3] {
    let (mut s0, mut s1, mut s2) = ([0.0; LANES], [0.0; LANES], [0.0; LANES]);
    let (wb, wt) = w.as_chunks::<LANES>();
    let (hb, ht) = h.as_chunks::<LANES>();
    let (db, dt) = dh.as_chunks::<LANES>();
    for ((w, h), d) in wb.iter().zip(hb).zip(db) {
        for k in 0..LANES {
            let wh = w[k] * h[k];
            s0[k] += wh;
            s1[k] += w[k] * d[k];
            s2[k] += wh * h[k];
        }
    }
    let mut sums = [s0, s1, s2].map(|s| s.iter().sum::<f64>());
    for ((w, h), d) in wt.iter().zip(ht).zip(dt) {
        sums[0] += w * h;
        sums[1] += w * d;
        sums[2] += w * h * h;
    }
    sums
}

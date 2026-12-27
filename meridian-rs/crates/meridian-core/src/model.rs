//! 対数事後密度と勾配。数式は `docs/meridian/model.md`。

use std::{f64::consts::PI, fmt, ops::Range};

use crate::{ChannelParams, Media, Prior, media::LANES};

/// スケーリング済みの入力。配列は行優先で、括弧の順に並べる。
pub struct Inputs<'a> {
    /// `[地域][時間]`
    pub kpi: &'a [f64],
    pub media: Media,
    /// `[地域][時間][統制変数]`
    pub controls: &'a [f64],
    /// `[ノット][時間]`
    pub knot_weights: &'a [f64],
    pub baseline_geo: usize,
    /// ROI に事前分布を置くとき。`None` なら係数に置く。
    pub roi: Option<Roi<'a>>,
    pub priors: Priors,
}

pub struct Roi<'a> {
    /// `[チャネル]` 費用の合計
    pub cost: &'a [f64],
    /// `[地域][時間]` スケーリング後の KPI 1 あたりの売上
    pub outcome_per_kpi: &'a [f64],
}

/// `sigma` 以外は要素ごとに指定する。`tau` は基準の地域を除く。
pub struct Priors {
    pub knots: Vec<Prior>,
    pub sigma: Prior,
    pub tau: Vec<Prior>,
    pub alpha: Vec<Prior>,
    pub ec: Vec<Prior>,
    pub eta: Vec<Prior>,
    /// `Fixed` だけに対応
    pub slope: Vec<Prior>,
    /// ROI、または係数 β
    pub effect: Vec<Prior>,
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
    alpha: usize,
    ec: usize,
    eta: usize,
    slope: usize,
    z: usize,
    effect: usize,
    gamma: usize,
    xi: usize,
    gamma_z: usize,
}

pub struct Model {
    kpi: Vec<f64>,
    media: Media,
    /// `[統制変数][地域][時間]`
    controls: Vec<f64>,
    n_controls: usize,
    /// 時点ごとの (ノット k, k の重み, k+1 の重み)
    knots: Vec<(usize, f64, f64)>,
    baseline_geo: usize,
    /// (費用の合計の対数, KPI 1 あたりの売上)
    roi: Option<(Vec<f64>, Vec<f64>)>,
    priors: Vec<Prior>,
    at: Layout,
    dim: usize,
    constant: f64,
}

/// 計算中に使う配列。1チェーンに1つ用意し、使い回す。
pub struct Workspace {
    values: Vec<f64>,
    dvalues: Vec<f64>,
    adjoint: Vec<f64>,
    channels: Vec<ChannelParams>,
    h: Vec<f64>,
    dh: Vec<f64>,
    /// `[チャネル][地域]` 広告の係数
    beta: Vec<f64>,
    /// `[チャネル][地域]` 増分の合計に占める各地域の割合
    via_roi: Vec<f64>,
    /// `[チャネル]` 増分の合計の対数の、(α, ec, η) での微分。ec は -傾き/ec を掛ける前
    roi_terms: Vec<[f64; 3]>,
    mu: Vec<f64>,
    dmu: Vec<f64>,
    residual: Vec<f64>,
}

impl Model {
    pub fn new(inputs: Inputs) -> Result<Self, ModelError> {
        let [n_geos, n_times, n_channels] = inputs.media.dims();
        let cells = n_geos * n_times;
        let p = inputs.priors;
        let shape = |ok: bool, name| if ok { Ok(()) } else { Err(ModelError::Shape(name)) };
        let finite = |v: &[f64], name| {
            if v.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(ModelError::Value(name)) }
        };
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
        for (v, name) in [
            (&p.alpha, "alpha"),
            (&p.ec, "ec"),
            (&p.eta, "eta"),
            (&p.slope, "slope"),
            (&p.effect, "effect"),
        ] {
            shape(v.len() == n_channels, name)?;
        }
        finite(inputs.kpi, "kpi")?;
        finite(inputs.controls, "controls")?;
        let require = |ok: bool, name| if ok { Ok(()) } else { Err(ModelError::Value(name)) };
        require(p.sigma.is_positive(), "sigma")?;
        require(p.ec.iter().all(Prior::is_positive), "ec")?;
        require(p.slope.iter().all(|s| matches!(s, Prior::Fixed(v) if *v > 0.0)), "slope")?;
        require(
            p.alpha.iter().all(|a| match *a {
                Prior::Uniform { low, high } | Prior::TruncatedNormal { low, high, .. } => {
                    low >= 0.0 && high <= 1.0
                }
                Prior::Fixed(v) => (0.0..=1.0).contains(&v),
                _ => false,
            }),
            "alpha",
        )?;
        let roi = match inputs.roi {
            None => None,
            Some(roi) => {
                shape(roi.cost.len() == n_channels, "cost")?;
                shape(roi.outcome_per_kpi.len() == cells, "outcome_per_kpi")?;
                finite(roi.cost, "cost")?;
                finite(roi.outcome_per_kpi, "outcome_per_kpi")?;
                require(roi.cost.iter().all(|v| *v > 0.0), "cost")?;
                require(p.effect.iter().all(Prior::is_positive), "effect")?;
                Some((roi.cost.iter().map(|v| v.ln()).collect(), roi.outcome_per_kpi.to_vec()))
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
        let at = Layout {
            knots: 0..n_knots,
            sigma: add(vec![p.sigma]),
            tau: add(p.tau),
            alpha: add(p.alpha),
            ec: add(p.ec),
            eta: add(p.eta),
            slope: add(p.slope),
            z: add(standard(n_geos * n_channels)),
            effect: add(p.effect),
            gamma: add(p.gamma),
            xi: add(p.xi),
            gamma_z: add(standard(n_geos * n_controls)),
        };
        require(priors.iter().all(Prior::is_valid), "priors")?;
        let controls = (0..n_controls)
            .flat_map(|c| inputs.controls.iter().skip(c).step_by(n_controls).copied())
            .collect();
        Ok(Self {
            kpi: inputs.kpi.to_vec(),
            media: inputs.media,
            controls,
            n_controls,
            knots,
            baseline_geo: inputs.baseline_geo,
            roi,
            dim: priors.iter().filter(|p| !matches!(p, Prior::Fixed(_))).count(),
            constant: priors.iter().map(Prior::constant).sum::<f64>()
                - 0.5 * cells as f64 * (2.0 * PI).ln(),
            priors,
            at,
        })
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
        let [n_geos, n_times, n_channels] = self.media.dims();
        let zeros = |n| vec![0.0; n];
        Workspace {
            values: zeros(self.priors.len()),
            dvalues: zeros(self.priors.len()),
            adjoint: zeros(self.priors.len()),
            channels: Vec::with_capacity(n_channels),
            h: zeros(self.media.output_len()),
            dh: zeros(self.media.output_len()),
            beta: zeros(n_geos * n_channels),
            via_roi: zeros(n_geos * n_channels),
            roi_terms: vec![[0.0; 3]; n_channels],
            mu: zeros(n_times),
            dmu: zeros(n_times),
            residual: zeros(n_times),
        }
    }

    /// 対数事後密度を返し、勾配を `grad` に書く。`x` は制約のない空間の点。
    ///
    /// # Panics
    /// `x` か `grad` の長さが [`Self::dim`] と違うとき。
    pub fn logp_and_grad(&self, ws: &mut Workspace, x: &[f64], grad: &mut [f64]) -> f64 {
        assert_eq!(x.len(), self.dim);
        assert_eq!(grad.len(), self.dim);
        let [n_geos, n_times, n_channels] = self.media.dims();
        let at = &self.at;

        let mut logp = self.constant;
        let mut free = x.iter().zip(grad.iter_mut());
        for ((prior, value), dvalue) in self.priors.iter().zip(&mut ws.values).zip(&mut ws.dvalues)
        {
            if let Prior::Fixed(v) = *prior {
                *value = v;
            } else {
                let (u, grad) = free.next().unwrap();
                let e = prior.eval(*u);
                (*value, *dvalue) = (e.value, e.dvalue);
                logp += e.logp;
                *grad = e.dlogp;
            }
        }
        let v = &ws.values;
        let adjoint = &mut ws.adjoint;
        adjoint.fill(0.0);

        ws.channels.clear();
        ws.channels.extend((0..n_channels).map(|m| ChannelParams {
            alpha: v[at.alpha + m],
            ec: v[at.ec + m],
            slope: v[at.slope + m],
        }));
        self.media.adstock_hill(&ws.channels, &mut ws.h, &mut ws.dh);
        let series = |g: usize| g * n_times..(g + 1) * n_times;
        let dh_dec = |m: usize| -ws.channels[m].slope / ws.channels[m].ec;

        // 地域ごとの係数。ROI のときは、その ROI になる平均を逆算する。
        ws.roi_terms.fill([0.0; 3]);
        for m in 0..n_channels {
            let z = |g: usize| v[at.z + g * n_channels + m];
            let beta = &mut ws.beta[m * n_geos..][..n_geos];
            let effect = v[at.effect + m];
            for (g, beta) in beta.iter_mut().enumerate() {
                *beta = (v[at.eta + m] * z(g)).exp();
            }
            let mean = if let Some((log_cost, outcome)) = &self.roi {
                let via_roi = &mut ws.via_roi[m * n_geos..][..n_geos];
                let (mut total, mut terms) = (0.0, [0.0; 3]);
                for (g, (beta, via)) in beta.iter().zip(&mut *via_roi).enumerate() {
                    let cells = series(m * n_geos + g);
                    let [h, dh, hh] =
                        dots(&outcome[series(g)], &ws.h[cells.clone()], &ws.dh[cells]);
                    *via = h * beta;
                    total += *via;
                    terms[0] += dh * beta;
                    terms[1] += (h - hh) * beta;
                    terms[2] += *via * z(g);
                }
                via_roi.iter_mut().for_each(|w| *w /= total);
                ws.roi_terms[m] = terms.map(|t| t / total);
                (effect.ln() + log_cost[m] - total.ln()).exp()
            } else {
                effect.exp()
            };
            beta.iter_mut().for_each(|b| *b *= mean);
        }

        for (mu, &(k, w0, w1)) in ws.mu.iter_mut().zip(&self.knots) {
            *mu = w0 * v[k] + if w1 != 0.0 { w1 * v[k + 1] } else { 0.0 };
        }
        ws.dmu.fill(0.0);

        let sigma = v[at.sigma];
        let precision = 1.0 / (sigma * sigma);
        let mut squares = 0.0;
        for g in 0..n_geos {
            let tau_at =
                (g != self.baseline_geo).then(|| at.tau + g - usize::from(g > self.baseline_geo));
            let tau = tau_at.map_or(0.0, |i| v[i]);
            let r = &mut ws.residual[..];
            for ((r, y), mu) in r.iter_mut().zip(&self.kpi[series(g)]).zip(&ws.mu) {
                *r = y - tau - mu;
            }
            for m in 0..n_channels {
                subtract(r, ws.beta[m * n_geos + g], &ws.h[series(m * n_geos + g)]);
            }
            for c in 0..self.n_controls {
                let gamma =
                    v[at.gamma + c] + v[at.xi + c] * v[at.gamma_z + g * self.n_controls + c];
                subtract(r, gamma, &self.controls[series(c * n_geos + g)]);
            }

            // ここから逆向き。r / σ² が、予測値への勾配。
            let (sum, square) = sum_and_square(r);
            squares += square;
            if let Some(i) = tau_at {
                adjoint[i] = sum * precision;
            }
            ws.dmu.iter_mut().zip(&*r).for_each(|(d, r)| *d += r);
            for m in 0..n_channels {
                let cells = series(m * n_geos + g);
                let [h, dh, hh] = dots(r, &ws.h[cells.clone()], &ws.dh[cells]);
                let beta = ws.beta[m * n_geos + g] * precision;
                let z = at.z + g * n_channels + m;
                adjoint[at.effect + m] += h * beta; // いったん平均への勾配をためる
                adjoint[at.alpha + m] += dh * beta;
                adjoint[at.ec + m] += (h - hh) * beta;
                adjoint[at.eta + m] += h * beta * v[z];
                adjoint[z] = h * beta;
            }
            for c in 0..self.n_controls {
                let d = dot(r, &self.controls[series(c * n_geos + g)]) * precision;
                let z = at.gamma_z + g * self.n_controls + c;
                adjoint[at.gamma + c] += d;
                adjoint[at.xi + c] += d * v[z];
                adjoint[z] = d * v[at.xi + c];
            }
        }
        let cells = (n_geos * n_times) as f64;
        logp -= cells * sigma.ln() + 0.5 * squares * precision;
        adjoint[at.sigma] = (squares * precision - cells) / sigma;
        for (d, &(k, w0, w1)) in ws.dmu.iter().zip(&self.knots) {
            adjoint[at.knots.start + k] += d * precision * w0;
            if w1 != 0.0 {
                adjoint[at.knots.start + k + 1] += d * precision * w1;
            }
        }
        for m in 0..n_channels {
            let s = adjoint[at.effect + m];
            let [d_alpha, d_ec, d_eta] = ws.roi_terms[m];
            adjoint[at.alpha + m] -= s * d_alpha;
            adjoint[at.ec + m] = dh_dec(m) * (adjoint[at.ec + m] - s * d_ec);
            adjoint[at.eta + m] -= s * d_eta;
            for g in 0..n_geos {
                let z = &mut adjoint[at.z + g * n_channels + m];
                *z = v[at.eta + m] * (*z - s * ws.via_roi[m * n_geos + g]);
            }
            if self.roi.is_some() {
                adjoint[at.effect + m] = s / v[at.effect + m];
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

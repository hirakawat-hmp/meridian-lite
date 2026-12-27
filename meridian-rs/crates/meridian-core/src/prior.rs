//! 事前分布と、制約のない実数 `u` からの変数変換。変換の種類は TFP の既定に合わせる。

use std::f64::consts::{LN_2, PI, SQRT_2};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prior {
    Normal {
        loc: f64,
        scale: f64,
    },
    HalfNormal {
        scale: f64,
    },
    LogNormal {
        loc: f64,
        scale: f64,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    TruncatedNormal {
        loc: f64,
        scale: f64,
        low: f64,
        high: f64,
    },
    /// 推定しない値
    Fixed(f64),
}

/// `u` での値と微分。`logp` は変換のヤコビアンを含み、定数項は含まない。
pub(crate) struct Eval {
    pub value: f64,
    pub dvalue: f64,
    pub logp: f64,
    pub dlogp: f64,
}

impl Prior {
    pub(crate) fn is_valid(&self) -> bool {
        let range = |low: f64, high: f64| low.is_finite() && high.is_finite() && low < high;
        let scaled = |loc: f64, scale: f64| loc.is_finite() && scale.is_finite() && scale > 0.0;
        match *self {
            Self::Normal { loc, scale } | Self::LogNormal { loc, scale } => scaled(loc, scale),
            Self::HalfNormal { scale } => scaled(0.0, scale),
            Self::Uniform { low, high } => range(low, high),
            Self::TruncatedNormal { loc, scale, low, high } => {
                scaled(loc, scale) && range(low, high)
            }
            Self::Fixed(v) => v.is_finite(),
        }
    }

    /// 必ず正の値になるか
    pub(crate) fn is_positive(&self) -> bool {
        match *self {
            Self::Normal { .. } => false,
            Self::HalfNormal { .. } | Self::LogNormal { .. } => true,
            Self::Uniform { low, .. } | Self::TruncatedNormal { low, .. } => low >= 0.0,
            Self::Fixed(v) => v > 0.0,
        }
    }

    /// `u` によらない項
    pub(crate) fn constant(&self) -> f64 {
        let normal = |scale: f64| -scale.ln() - 0.5 * (2.0 * PI).ln();
        match *self {
            Self::Normal { scale, .. } | Self::LogNormal { scale, .. } => normal(scale),
            Self::HalfNormal { scale } => normal(scale) + LN_2,
            // 密度の -ln(high - low) と、ヤコビアンの +ln(high - low) が打ち消し合う
            Self::Uniform { .. } | Self::Fixed(_) => 0.0,
            Self::TruncatedNormal { loc, scale, low, high } => {
                let cdf = |v: f64| 0.5 * libm::erfc((loc - v) / (scale * SQRT_2));
                normal(scale) - (cdf(high) - cdf(low)).ln() + (high - low).ln()
            }
        }
    }

    #[inline]
    pub(crate) fn eval(&self, u: f64) -> Eval {
        // 正規分布の密度を、値 v で微分した形で返す
        let normal = |v: f64, loc: f64, scale: f64| {
            let z = (v - loc) / scale;
            (-0.5 * z * z, -z / scale)
        };
        match *self {
            Self::Normal { loc, scale } => {
                let (logp, dlogp) = normal(u, loc, scale);
                Eval { value: u, dvalue: 1.0, logp, dlogp }
            }
            Self::LogNormal { loc, scale } => {
                let (logp, dlogp) = normal(u, loc, scale);
                let value = u.exp();
                Eval { value, dvalue: value, logp, dlogp }
            }
            Self::HalfNormal { scale } => {
                let (value, s) = (softplus(u), sigmoid(u));
                let (logp, d) = normal(value, 0.0, scale);
                Eval { value, dvalue: s, logp: logp - softplus(-u), dlogp: d * s + sigmoid(-u) }
            }
            Self::Uniform { low, high } => {
                let (value, dvalue, logp, dlogp) = interval(u, low, high);
                Eval { value, dvalue, logp, dlogp }
            }
            Self::TruncatedNormal { loc, scale, low, high } => {
                let (value, dvalue, jacobian, djacobian) = interval(u, low, high);
                let (logp, d) = normal(value, loc, scale);
                Eval { value, dvalue, logp: logp + jacobian, dlogp: d * dvalue + djacobian }
            }
            Self::Fixed(value) => Eval { value, dvalue: 0.0, logp: 0.0, dlogp: 0.0 },
        }
    }
}

fn softplus(u: f64) -> f64 {
    u.max(0.0) + (-u.abs()).exp().ln_1p()
}

fn sigmoid(u: f64) -> f64 {
    1.0 / (1.0 + (-u).exp())
}

fn interval(u: f64, low: f64, high: f64) -> (f64, f64, f64, f64) {
    let (s, c) = (sigmoid(u), sigmoid(-u));
    let width = high - low;
    (low + width * s, width * s * c, -softplus(-u) - softplus(u), c - s)
}

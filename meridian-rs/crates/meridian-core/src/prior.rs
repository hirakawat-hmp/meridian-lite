//! 事前分布と、制約のない実数 `u` からの変数変換。変換の種類は TFP の既定に合わせる。

use std::f64::consts::{LN_2, PI, SQRT_2};

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
    /// `shift` を足した対数正規分布
    ShiftedLogNormal {
        loc: f64,
        scale: f64,
        shift: f64,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    Beta {
        a: f64,
        b: f64,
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
            Self::ShiftedLogNormal { loc, scale, shift } => scaled(loc, scale) && shift.is_finite(),
            Self::Beta { a, b } => scaled(0.0, a) && scaled(0.0, b),
            Self::Uniform { low, high } => range(low, high),
            Self::TruncatedNormal { loc, scale, low, high } => {
                scaled(loc, scale) && range(low, high)
            }
            Self::Fixed(v) => v.is_finite(),
        }
    }

    /// 取りうる値の範囲 `[下限, 上限]`
    pub(crate) fn support(&self) -> [f64; 2] {
        match *self {
            Self::Normal { .. } => [f64::NEG_INFINITY, f64::INFINITY],
            Self::HalfNormal { .. } | Self::LogNormal { .. } => [0.0, f64::INFINITY],
            Self::ShiftedLogNormal { shift, .. } => [shift, f64::INFINITY],
            Self::Beta { .. } => [0.0, 1.0],
            Self::Uniform { low, high } | Self::TruncatedNormal { low, high, .. } => [low, high],
            Self::Fixed(v) => [v, v],
        }
    }

    /// 必ず正の値になるか
    pub(crate) fn is_positive(&self) -> bool {
        match *self {
            Self::Normal { .. } => false,
            Self::HalfNormal { .. } | Self::LogNormal { .. } | Self::Beta { .. } => true,
            Self::ShiftedLogNormal { shift, .. } => shift >= 0.0,
            Self::Uniform { low, .. } | Self::TruncatedNormal { low, .. } => low >= 0.0,
            Self::Fixed(v) => v > 0.0,
        }
    }

    /// `u` によらない項
    pub(crate) fn constant(&self) -> f64 {
        let normal = |scale: f64| -scale.ln() - 0.5 * (2.0 * PI).ln();
        match *self {
            Self::Normal { scale, .. }
            | Self::LogNormal { scale, .. }
            | Self::ShiftedLogNormal { scale, .. } => normal(scale),
            Self::Beta { a, b } => libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b),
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
            Self::ShiftedLogNormal { loc, scale, shift } => {
                let (logp, dlogp) = normal(u, loc, scale);
                let exp = u.exp();
                Eval { value: shift + exp, dvalue: exp, logp, dlogp }
            }
            // ln v と ln(1 - v) の係数は、ヤコビアンの分だけ 1 増える
            Self::Beta { a, b } => {
                let (s, c) = (sigmoid(u), sigmoid(-u));
                let logp = -a * softplus(-u) - b * softplus(u);
                Eval { value: s, dvalue: s * c, logp, dlogp: a * c - b * s }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// 正解データは既定の値だけなので、ほかの値の微分は中心差分で確かめる。
    #[test]
    fn derivatives_match_finite_difference() {
        for prior in [
            Prior::Beta { a: 2.5, b: 7.0 },
            Prior::ShiftedLogNormal { loc: 0.3, scale: 0.6, shift: 0.2 },
        ] {
            for u in [-3.0, -0.4, 0.0, 1.7] {
                let h = 1e-6;
                let (at, above, below) = (prior.eval(u), prior.eval(u + h), prior.eval(u - h));
                let close = |got: f64, want: f64| (got - want).abs() <= 1e-6 * want.abs().max(1.0);
                assert!(close(at.dlogp, (above.logp - below.logp) / (2.0 * h)), "{prior:?} {u}");
                assert!(close(at.dvalue, (above.value - below.value) / (2.0 * h)), "{prior:?} {u}");
            }
        }
    }
}

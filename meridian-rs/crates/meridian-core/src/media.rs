//! 広告の変換。Adstock(幾何減衰)をかけてから Hill をかける。

use std::fmt;

/// スケーリング済みの広告量。
///
/// 時間方向に続けて読めるよう `[チャネル][地域][時間]` の順に並べ替え、
/// 先頭に Adstock でさかのぼる分(足りなければ 0)を付けて持つ。
#[derive(Debug, Clone)]
pub struct Media {
    n_geos: usize,
    n_times: usize,
    n_channels: usize,
    /// Adstock で足し合わせる期間の数
    window: usize,
    padded: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelParams {
    /// 減衰。0 以上 1 以下
    pub alpha: f64,
    /// 効果が上限の半分になる広告量。正
    pub ec: f64,
    /// Hill の傾き。正
    pub slope: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    /// 配列の長さが形と合わない、または大きさ 0 の軸がある
    Shape,
    /// 広告の期間が、出力の期間より短い
    TooFewMediaTimes,
    /// 負の値か、有限でない値がある
    InvalidValue,
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Shape => "広告量の長さが形と合いません",
            Self::TooFewMediaTimes => "広告の期間が KPI の期間より短いです",
            Self::InvalidValue => "広告量に、負の値か有限でない値があります",
        })
    }
}

impl std::error::Error for MediaError {}

impl Media {
    /// `values` は `[地域][広告の時間][チャネル]` の順。広告の時間の末尾 `n_times` が KPI の期間にあたる。
    pub fn new(
        values: &[f64],
        [n_geos, n_media_times, n_channels]: [usize; 3],
        n_times: usize,
        max_lag: usize,
    ) -> Result<Self, MediaError> {
        let len = n_geos.checked_mul(n_media_times).and_then(|n| n.checked_mul(n_channels));
        if n_times == 0 || values.is_empty() || len != Some(values.len()) {
            return Err(MediaError::Shape);
        }
        if n_media_times < n_times {
            return Err(MediaError::TooFewMediaTimes);
        }
        if !values.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(MediaError::InvalidValue);
        }
        // 本家と同じく、窓はデータの期間より長くしない。割る数もこの窓で決まる。
        let window = max_lag.saturating_add(1).min(n_media_times);
        let row = window - 1 + n_times;
        let mut padded = vec![0.0; n_channels * n_geos * row];
        let used = row.min(n_media_times);
        for (i, out) in padded.chunks_exact_mut(row).enumerate() {
            let (m, g) = (i / n_geos, i % n_geos);
            for (k, v) in out[row - used..].iter_mut().enumerate() {
                *v = values[(g * n_media_times + n_media_times - used + k) * n_channels + m];
            }
        }
        Ok(Self { n_geos, n_times, n_channels, window, padded })
    }

    /// 地域、KPI の期間、チャネルの数。
    pub fn dims(&self) -> [usize; 3] {
        [self.n_geos, self.n_times, self.n_channels]
    }

    /// 出力の長さ。
    pub fn output_len(&self) -> usize {
        self.n_channels * self.n_geos * self.n_times
    }

    /// Adstock と Hill をかけた値 `h` と、その α での微分 `dh` を、`[チャネル][地域][時間]` の順で書く。
    ///
    /// # Panics
    /// `params` の数や、出力の長さが合わないとき。
    pub fn adstock_hill(&self, params: &[ChannelParams], h: &mut [f64], dh: &mut [f64]) {
        assert_eq!(params.len(), self.n_channels);
        assert_eq!(h.len(), self.output_len());
        assert_eq!(dh.len(), self.output_len());
        let row = self.window - 1 + self.n_times;
        for (i, x) in self.padded.chunks_exact(row).enumerate() {
            let range = i * self.n_times..(i + 1) * self.n_times;
            let p = &params[i / self.n_geos];
            channel(x, self.window, p, &mut h[range.clone()], &mut dh[range]);
        }
    }
}

pub(crate) const LANES: usize = 8;

/// 1地域1チャネル分。
fn channel(x: &[f64], window: usize, p: &ChannelParams, h: &mut [f64], dh: &mut [f64]) {
    // ホーナー法で Σ α^l と、その微分を求める。
    let (mut norm, mut dnorm) = (0.0, 0.0);
    for _ in 0..window {
        dnorm = dnorm * p.alpha + norm;
        norm = norm * p.alpha + 1.0;
    }
    let c = Curve {
        window,
        alpha: p.alpha,
        inv: 1.0 / norm,
        ratio: dnorm / norm,
        slope: p.slope,
        ec: if p.slope == 1.0 { p.ec } else { p.ec.powf(p.slope) },
    };
    let (blocks, rest) = h.as_chunks_mut::<LANES>();
    let (dblocks, drest) = dh.as_chunks_mut::<LANES>();
    let done = blocks.len() * LANES;
    for (i, (h, dh)) in blocks.iter_mut().zip(dblocks).enumerate() {
        c.block(&x[i * LANES..], h, dh);
    }
    for (i, (h, dh)) in rest.iter_mut().zip(drest).enumerate() {
        c.block(&x[done + i..], std::array::from_mut(h), std::array::from_mut(dh));
    }
}

struct Curve {
    window: usize,
    alpha: f64,
    inv: f64,
    ratio: f64,
    slope: f64,
    ec: f64,
}

impl Curve {
    /// 連続する N 時点をまとめて計算する。
    #[inline(always)]
    fn block<const N: usize>(&self, x: &[f64], h: &mut [f64; N], dh: &mut [f64; N]) {
        let (mut a, mut da) = ([0.0; N], [0.0; N]);
        // 一番古い期間から順に足す
        for x in x[..self.window + N - 1].windows(N) {
            for k in 0..N {
                da[k] = da[k] * self.alpha + a[k];
                a[k] = a[k] * self.alpha + x[k];
            }
        }
        for k in 0..N {
            a[k] *= self.inv;
            da[k] = da[k] * self.inv - self.ratio * a[k];
        }
        if self.slope == 1.0 {
            // 既定の傾き。重いべき乗を省く。
            for k in 0..N {
                let r = 1.0 / (a[k] + self.ec);
                h[k] = a[k] * r;
                dh[k] = self.ec * r * r * da[k];
            }
        } else {
            for k in 0..N {
                // a = 0 なら過去の広告もすべて 0 なので、微分も 0
                (h[k], dh[k]) = if a[k] > 0.0 {
                    let power = a[k].powf(self.slope);
                    let h = power / (power + self.ec);
                    (h, self.slope * h * (1.0 - h) / a[k] * da[k])
                } else {
                    (0.0, 0.0)
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_input() {
        let new = |v: &[f64], shape, t| Media::new(v, shape, t, 8).unwrap_err();
        assert_eq!(new(&[1.0; 5], [1, 6, 1], 6), MediaError::Shape);
        assert_eq!(new(&[], [0, 6, 1], 6), MediaError::Shape);
        assert_eq!(new(&[1.0; 6], [1, 6, 1], 0), MediaError::Shape);
        assert_eq!(new(&[1.0; 6], [1, 6, 1], 7), MediaError::TooFewMediaTimes);
        assert_eq!(new(&[1.0, -1.0], [1, 2, 1], 2), MediaError::InvalidValue);
        assert_eq!(new(&[1.0, f64::NAN], [1, 2, 1], 2), MediaError::InvalidValue);
    }
}

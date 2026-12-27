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
        let len = n_geos
            .checked_mul(n_media_times)
            .and_then(|n| n.checked_mul(n_channels));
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
        Ok(Self {
            n_geos,
            n_times,
            n_channels,
            window,
            padded,
        })
    }

    /// 出力の長さ。
    pub fn output_len(&self) -> usize {
        self.n_channels * self.n_geos * self.n_times
    }

    /// Adstock と Hill をかけ、`[チャネル][地域][時間]` の順で `out` に書く。
    ///
    /// # Panics
    /// `params` の数がチャネル数と、`out` の長さが [`Self::output_len`] と違うとき。
    pub fn adstock_hill(&self, params: &[ChannelParams], out: &mut [f64]) {
        assert_eq!(params.len(), self.n_channels);
        assert_eq!(out.len(), self.output_len());
        let row = self.window - 1 + self.n_times;
        let inputs = self.padded.chunks_exact(self.n_geos * row);
        let outputs = out.chunks_exact_mut(self.n_geos * self.n_times);
        for ((p, input), output) in params.iter().zip(inputs).zip(outputs) {
            let norm: f64 = powers(p.alpha).take(self.window).sum();
            for (x, y) in input
                .chunks_exact(row)
                .zip(output.chunks_exact_mut(self.n_times))
            {
                y.fill(0.0);
                for (lag, w) in powers(p.alpha).take(self.window).enumerate() {
                    let w = w / norm;
                    for (y, x) in y.iter_mut().zip(&x[self.window - 1 - lag..]) {
                        *y += w * x;
                    }
                }
                hill(y, p.ec, p.slope);
            }
        }
    }
}

/// 1, α, α², …
fn powers(alpha: f64) -> impl Iterator<Item = f64> {
    std::iter::successors(Some(1.0), move |w| Some(w * alpha))
}

fn hill(y: &mut [f64], ec: f64, slope: f64) {
    if slope == 1.0 {
        // 既定の傾き。重いべき乗を省く。
        y.iter_mut().for_each(|a| *a /= *a + ec);
    } else {
        let ec = ec.powf(slope);
        y.iter_mut().for_each(|a| {
            let p = a.powf(slope);
            *a = p / (p + ec);
        });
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
        assert_eq!(
            new(&[1.0, f64::NAN], [1, 2, 1], 2),
            MediaError::InvalidValue
        );
    }
}

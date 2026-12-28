//! 広告の変換。Adstock(幾何減衰)をかけてから Hill をかける。
//! リーチとフリークエンシーは、順が逆で Hill(フリークエンシー) × リーチ に Adstock をかける。

use std::{array::from_fn, fmt};

use crate::lanes::{self, LANES as WIDE, Quad};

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
    /// `[チャネル]` Hill を使うか
    hill: Vec<bool>,
    /// リーチとフリークエンシーのときの ln(フリークエンシー)。並びは `padded` と同じ。ほかは空
    log_frequency: Vec<f64>,
    /// `[チャネル]` ln(フリークエンシー) の最大。リーチとフリークエンシーでなければ空
    max_log: Vec<f64>,
    /// `[チャネル]` 広告量の最大
    max: Vec<f64>,
    /// `[チャネル]` 最大が、0 でない値の中央値の1万倍を超えるか
    spiky: Vec<bool>,
    /// `padded` と `log_frequency` を、`[チャネル][4地域][時間]` に並べたもの。先頭に1時点足す
    x: Vec<Quad>,
    log: Vec<Quad>,
    /// ec の微分から、値の定数倍を除いてよいか。[`Self::respond`] を参照
    scale_free: bool,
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
        let hill = vec![true; n_channels];
        Ok(Self {
            n_geos,
            n_times,
            n_channels,
            window,
            padded,
            hill,
            log_frequency: Vec::new(),
            max_log: Vec::new(),
            max: Vec::new(),
            spiky: Vec::new(),
            x: Vec::new(),
            log: Vec::new(),
            scale_free: false,
        }
        .packed())
    }

    /// `padded` と `log_frequency` から、4地域ずつ並べた列を作る
    fn packed(mut self) -> Self {
        let channel = self.n_geos * self.row();
        let split =
            |v: &[f64]| v.chunks_exact(channel).flat_map(|v| pack(v, self.n_geos, 1)).collect();
        (self.x, self.log) = (split(&self.padded), split(&self.log_frequency));
        let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        self.max = self.padded.chunks_exact(channel).map(max).collect();
        let median = |v: &[f64]| {
            let mut v: Vec<f64> = v.iter().copied().filter(|v| *v > 0.0).collect();
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let medians = self.padded.chunks_exact(channel).map(median);
        self.spiky = self.max.iter().zip(medians).map(|(max, m)| *max > 1e4 * m).collect();
        self
    }

    /// Hill を使うチャネルを指定する。使わないチャネルは Adstock だけになる。
    pub fn with_saturation(mut self, hill: &[bool]) -> Result<Self, MediaError> {
        if hill.len() != self.n_channels {
            return Err(MediaError::Shape);
        }
        self.hill = hill.to_vec();
        Ok(self)
    }

    /// リーチとフリークエンシー。配列の並びと `shape` は [`Self::new`] と同じ。
    /// `hill` が `false` のチャネルは、リーチ × フリークエンシーの Adstock だけになる。
    pub fn reach_frequency(
        reach: &[f64],
        frequency: &[f64],
        hill: &[bool],
        shape: [usize; 3],
        n_times: usize,
        max_lag: usize,
    ) -> Result<Self, MediaError> {
        let mut media = Self::new(reach, shape, n_times, max_lag)?.with_saturation(hill)?;
        let frequency = Self::new(frequency, shape, n_times, max_lag)?;
        let row = media.row();
        let mut log_frequency = vec![0.0; media.padded.len()];
        let rows = media.padded.chunks_exact_mut(row).zip(log_frequency.chunks_exact_mut(row));
        for (i, ((x, log), f)) in rows.zip(frequency.padded.chunks_exact(row)).enumerate() {
            let hill = hill[i / media.n_geos];
            for ((x, log), &f) in x.iter_mut().zip(log).zip(f) {
                // フリークエンシーが 0 なら、Hill も 0。対数を取らずに済むよう、リーチを 0 にする
                if !hill {
                    *x *= f;
                } else if f > 0.0 {
                    *log = f.ln();
                } else {
                    *x = 0.0;
                }
            }
        }
        media.max_log = log_frequency
            .chunks_exact(media.n_geos * row)
            .map(|c| c.iter().copied().fold(0.0, f64::max))
            .collect();
        media.log_frequency = log_frequency;
        Ok(media.packed())
    }

    /// リーチとフリークエンシーか
    pub fn is_reach_frequency(&self) -> bool {
        !self.log_frequency.is_empty()
    }

    /// チャネルごとの、Hill を使うかどうか
    pub fn saturation(&self) -> &[bool] {
        &self.hill
    }

    /// 係数の大きさを別に解く(値を定数倍しても予測が変わらない)モデルで呼ぶ。
    pub(crate) fn set_scale_free(&mut self) {
        self.scale_free = true;
    }

    /// 1地域1チャネル分の、前の期間を付けた長さ
    pub(crate) fn row(&self) -> usize {
        self.window - 1 + self.n_times
    }

    /// Adstock だけをかけた、1地域1チャネル分の `out[時間]`。RF では使わない。
    pub(crate) fn adstock(&self, i: usize, alpha: f64, out: &mut [f64]) {
        struct Adstock<'a>(Decay, &'a [f64], &'a mut [f64]);
        impl pulp::WithSimd for Adstock<'_> {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: pulp::Simd>(self, _: S) {
                self.0.run(self.1, self.2, None);
            }
        }
        let x = &self.padded[i * self.row()..][..self.row()];
        pulp::Arch::new().dispatch(Adstock(Decay::new(self.window, alpha), x, out));
    }

    /// 地域、KPI の期間、チャネルの数。
    pub fn dims(&self) -> [usize; 3] {
        [self.n_geos, self.n_times, self.n_channels]
    }

    /// 出力の長さ。
    pub fn output_len(&self) -> usize {
        self.n_channels * self.n_geos * self.n_times
    }

    /// 1地域1チャネル分(`i` はチャネル × 地域の数 + 地域)の変換後の値を、広告量を `scales`
    /// 倍した分ごとに、`out[倍率][時間]` に書く。分析で使う。微分は求めない。
    ///
    /// RF は、`by_reach` ならリーチを、そうでなければフリークエンシーを倍にする。
    /// Adstock は倍率に対して線形なので、できる限り1回だけかける。`buf` は作業用。
    pub(crate) fn transform(
        &self,
        i: usize,
        p: &ChannelParams,
        scales: &[f64],
        by_reach: bool,
        buf: &mut Vec<f64>,
        out: &mut [f64],
    ) {
        // クロージャで渡すと、AVX2 用に作られない
        struct Transform<'a>(
            &'a Media,
            usize,
            &'a ChannelParams,
            &'a [f64],
            bool,
            &'a mut Vec<f64>,
            &'a mut [f64],
        );
        impl pulp::WithSimd for Transform<'_> {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: pulp::Simd>(self, _: S) {
                let Self(media, i, p, scales, by_reach, buf, out) = self;
                media.transform_inline(i, p, scales, by_reach, buf, out);
            }
        }
        pulp::Arch::new().dispatch(Transform(self, i, p, scales, by_reach, buf, out));
    }

    #[inline(always)]
    fn transform_inline(
        &self,
        i: usize,
        p: &ChannelParams,
        scales: &[f64],
        by_reach: bool,
        buf: &mut Vec<f64>,
        out: &mut [f64],
    ) {
        let (row, n) = (self.row(), self.n_times);
        let decay = Decay::new(self.window, p.alpha);
        let x = &self.padded[i * row..][..row];
        let hill = self.hill[i / self.n_geos];
        buf.resize(row + n, 0.0);
        let (q, a) = buf.split_at_mut(row);
        if !self.is_reach_frequency() {
            decay.run(x, a, None);
            let power = hill && p.slope != 1.0;
            if power {
                a.iter_mut().for_each(|a| *a = a.powf(p.slope));
            }
            let ec = if power { p.ec.powf(p.slope) } else { p.ec };
            for (&k, out) in scales.iter().zip(out.chunks_exact_mut(n)) {
                let k = if power { k.powf(p.slope) } else { k };
                for (out, a) in out.iter_mut().zip(&*a) {
                    let v = k * a;
                    *out = if hill { v / (v + ec) } else { v };
                }
            }
            return;
        }
        let log = &self.log_frequency[i * row..][..row];
        // リーチの倍率と、Hill のないチャネルは、値に掛けるだけ
        let linear = by_reach || !hill;
        let curve = |f: f64| hill.then(|| (p.slope, p.ec.ln() - f.ln()));
        if linear {
            decay.reach(x, log, curve(1.0), q, a);
        }
        for (&k, out) in scales.iter().zip(out.chunks_exact_mut(n)) {
            if linear {
                out.iter_mut().zip(&*a).for_each(|(out, a)| *out = k * a);
            } else {
                decay.reach(x, log, curve(k), q, out);
            }
        }
    }

    /// 変換後の値を `[チャネル][地域][時間]` の順で返す。推定と同じ計算を確かめるためのもの
    /// (AVX2 への切り替えだけは通らない)。
    ///
    /// # Panics
    /// `params` の数が合わないとき。
    pub fn respond_all(&self, params: &[ChannelParams]) -> Vec<f64> {
        assert_eq!(params.len(), self.n_channels);
        let block = || vec![Quad::default(); self.n_times];
        let [mut h, mut dh, mut dec, mut dslope] = [block(), block(), block(), block()];
        let (w, mut scratch) = (block(), Scratch::default());
        let mut out = Vec::with_capacity(self.output_len());
        for (m, p) in params.iter().enumerate() {
            for g in 0..self.n_geos {
                if g % WIDE == 0 {
                    let d = [&mut dec[..], &mut dslope];
                    self.respond(m, g / WIDE, p, &w, &mut h, &mut dh, d, &mut scratch);
                }
                out.extend(h.iter().map(|h| h[g % WIDE]));
            }
        }
        out
    }

    /// 4地域分(`b` 組目)の1チャネルの、変換後の値 `h` と、その α での微分 `dh`。
    /// `dec` と `dslope` は ec と傾きでの微分で、RF だけが使う。ほかでは長さ 0 でよい。
    /// 傾き 1 の Hill では、`w` との内積([`lanes::dots`] と同じ)も一緒に求めて返す。
    ///
    /// 係数の大きさを別に解くモデルでは、ec がどのフリークエンシーより大きい間、ec の微分として
    /// `微分 + 傾き / ec × h` を書く。定数倍の項は勾配で打ち消し合うので、先に除くと桁落ちしない。
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn respond(
        &self,
        m: usize,
        b: usize,
        p: &ChannelParams,
        w: &[Quad],
        h: &mut [Quad],
        dh: &mut [Quad],
        [dec, dslope]: [&mut [Quad]; 2],
        scratch: &mut Scratch,
    ) -> Option<[Quad; 3]> {
        let decay = lanes::Decay::new(self.window, p.alpha);
        let row = self.row() + 1;
        let range = (m * self.n_geos.div_ceil(WIDE) + b) * row..;
        let x = &self.x[range.clone()][..row];
        if !self.hill[m] {
            lanes::decay(&decay, self.spiky[m], x, h, Some(dh));
            dec.fill(Quad::default());
            dslope.fill(Quad::default());
        } else if self.is_reach_frequency() {
            let log = &self.log[range][..row];
            let log_ec = p.ec.ln();
            let one = if self.scale_free && log_ec > self.max_log[m] { 0.0 } else { 1.0 };
            let [q, qe, qs] = &mut scratch.bent;
            for v in [&mut *q, qe, qs] {
                v.resize(row, Quad::default());
            }
            lanes::bend(p.slope, log_ec, one, x, log, [q, qe, qs]);
            lanes::decay(&decay, self.spiky[m], q, h, Some(dh));
            lanes::decay(&decay, self.spiky[m], qe, dec, None);
            lanes::decay(&decay, self.spiky[m], qs, dslope, None);
            let scale = -p.slope / p.ec;
            dec.iter_mut().for_each(|v| v.iter_mut().for_each(|v| *v *= scale));
        } else if p.slope == 1.0 && self.max[m] <= 1e4 * p.ec && (1e-60..1e60).contains(&p.ec) {
            // 引き算の誤差による h のずれが、1e-12 ほどに収まる範囲だけ
            return Some(lanes::ratio(&decay, p.ec, x, w, h, dh));
        } else {
            // 4に満たない分に、前回の値(NaN もありうる)を残さない
            h.fill(Quad::default());
            dh.fill(Quad::default());
            for k in 0..WIDE.min(self.n_geos - b * WIDE) {
                let x = &self.padded[(m * self.n_geos + b * WIDE + k) * self.row()..][..self.row()];
                let [a, da] = &mut scratch.one;
                a.resize(self.n_times, 0.0);
                da.resize(self.n_times, 0.0);
                channel(x, self.window, p, true, a, da);
                for t in 0..self.n_times {
                    (h[t][k], dh[t][k]) = (a[t], da[t]);
                }
            }
        }
        None
    }
}

/// [`Media::respond`] の作業用
#[derive(Default)]
pub(crate) struct Scratch {
    bent: [Vec<Quad>; 3],
    one: [Vec<f64>; 2],
}

/// `[地域][時間]` を、4地域ずつ `[4地域][時間]` に並べる。先頭に `before` 時点を足し、
/// 足した時点と、4に満たない地域は 0 にする。
pub(crate) fn pack(v: &[f64], n_geos: usize, before: usize) -> Vec<Quad> {
    let n = v.len() / n_geos;
    let at =
        |g: usize, t: usize| if g < n_geos && t >= before { v[g * n + t - before] } else { 0.0 };
    (0..n_geos.div_ceil(WIDE))
        .flat_map(|b| (0..before + n).map(move |t| from_fn(|k| at(b * WIDE + k, t))))
        .collect()
}

/// 1地域ずつ計算するときに、まとめる時点の数
const LANES: usize = 8;

/// 系列 `x` の前には広告がないとして、Adstock をかける。
pub(crate) fn adstock(max_lag: usize, alpha: f64, x: &[f64], out: &mut [f64]) {
    let window = max_lag.saturating_add(1).min(x.len());
    let mut padded = vec![0.0; window - 1 + x.len()];
    padded[window - 1..].copy_from_slice(x);
    Decay::new(window, alpha).run(&padded, out, None);
}

/// 1地域1チャネル分の Adstock。
struct Decay {
    window: usize,
    alpha: f64,
    inv: f64,
    ratio: f64,
}

impl Decay {
    fn new(window: usize, alpha: f64) -> Self {
        // ホーナー法で Σ α^l と、その微分を求める。
        let (mut norm, mut dnorm) = (0.0, 0.0);
        for _ in 0..window {
            dnorm = dnorm * alpha + norm;
            norm = norm * alpha + 1.0;
        }
        Self { window, alpha, inv: 1.0 / norm, ratio: dnorm / norm }
    }

    /// 連続する N 時点の、加重平均と、その α での微分。`D` が `false` なら、微分は求めない。
    #[inline(always)]
    fn block<const N: usize, const D: bool>(&self, x: &[f64]) -> ([f64; N], [f64; N]) {
        let (mut a, mut da) = ([0.0; N], [0.0; N]);
        // 一番古い期間から順に足す
        for x in x[..self.window + N - 1].windows(N) {
            for k in 0..N {
                if D {
                    da[k] = lanes::fma(da[k], self.alpha, a[k]);
                }
                a[k] = lanes::fma(a[k], self.alpha, x[k]);
            }
        }
        for k in 0..N {
            a[k] *= self.inv;
            da[k] = da[k] * self.inv - self.ratio * a[k];
        }
        (a, da)
    }

    /// リーチ `x` に、Hill の (傾き, ln ec) があればかけてから、Adstock をかける。`q` は作業用。
    #[inline(always)]
    fn reach(
        &self,
        x: &[f64],
        log: &[f64],
        hill: Option<(f64, f64)>,
        q: &mut [f64],
        out: &mut [f64],
    ) {
        let Some((slope, log_ec)) = hill else { return self.run(x, out, None) };
        for ((q, x), log) in q.iter_mut().zip(x).zip(log) {
            *q = x * lanes::sigmoid(slope * (log - log_ec));
        }
        self.run(q, out, None);
    }

    /// Adstock だけをかける。`da` は、α での微分が要るときだけ渡す。
    #[inline(always)]
    fn run(&self, x: &[f64], a: &mut [f64], da: Option<&mut [f64]>) {
        match da {
            Some(da) => self.run_into::<true>(x, a, da),
            None => self.run_into::<false>(x, a, &mut []),
        }
    }

    #[inline(always)]
    fn run_into<const D: bool>(&self, x: &[f64], a: &mut [f64], da: &mut [f64]) {
        let (blocks, rest) = a.as_chunks_mut::<LANES>();
        let done = blocks.len() * LANES;
        for (i, out) in blocks.iter_mut().enumerate() {
            let (value, d) = self.block::<LANES, D>(&x[i * LANES..]);
            *out = value;
            if D {
                da[i * LANES..][..LANES].copy_from_slice(&d);
            }
        }
        for (i, out) in rest.iter_mut().enumerate() {
            let ([value], [d]) = self.block::<1, D>(&x[done + i..]);
            *out = value;
            if D {
                da[done + i] = d;
            }
        }
    }
}

/// 1地域1チャネル分の Adstock と Hill。
fn channel(x: &[f64], window: usize, p: &ChannelParams, hill: bool, h: &mut [f64], dh: &mut [f64]) {
    let decay = Decay::new(window, p.alpha);
    if !hill {
        return decay.run(x, h, Some(dh));
    }
    let c =
        Curve { decay, slope: p.slope, ec: if p.slope == 1.0 { p.ec } else { p.ec.powf(p.slope) } };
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
    decay: Decay,
    slope: f64,
    ec: f64,
}

impl Curve {
    /// 連続する N 時点をまとめて計算する。
    #[inline(always)]
    fn block<const N: usize>(&self, x: &[f64], h: &mut [f64; N], dh: &mut [f64; N]) {
        let (a, da) = self.decay.block::<N, true>(x);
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

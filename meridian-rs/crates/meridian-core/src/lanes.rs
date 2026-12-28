//! 4地域をまとめて計算する、広告の変換と内積。
//!
//! 関数はどれも `#[inline(always)]` にする。呼ぶ側の `pulp` の切り替えで、AVX2 用にも作られる。
//!
//! Adstock は `a[t] = α a[t-1] + x[t] - α^窓 x[t-窓]` で求めるので、窓の長さによらず速い。引き算の
//! 丸め誤差は一番大きい広告量に比例するので、使ってよいかは呼ぶ側が決める。

use std::{
    array::{from_fn, from_mut},
    f64::consts::LOG2_E,
};

pub(crate) const LANES: usize = 4;

/// 4地域分の値
pub(crate) type Quad = [f64; LANES];

/// a × b + c。FMA がある CPU では1命令になる
#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.algebraic_mul(b).algebraic_add(c)
}

/// Adstock の漸化式の定数
#[derive(Clone, Copy)]
pub(crate) struct Decay {
    pub window: usize,
    pub alpha: f64,
    /// -α^窓 と、その α での微分
    gone: f64,
    dgone: f64,
    /// 重みの合計と、その α での対数微分
    pub norm: f64,
    pub ratio: f64,
}

impl Decay {
    pub fn new(window: usize, alpha: f64) -> Self {
        // 窓が1なら α によらない
        let alpha = if window == 1 { 0.0 } else { alpha };
        let (mut norm, mut dnorm, mut power, mut dpower) = (0.0, 0.0, 1.0, 0.0);
        for _ in 0..window {
            dnorm = dnorm * alpha + norm;
            norm = norm * alpha + 1.0;
            dpower = dpower * alpha + power;
            power *= alpha;
        }
        Self { window, alpha, gone: -power, dgone: -dpower, norm, ratio: dnorm / norm }
    }

    /// 最初の時点の1つ前の、(和、その α での微分)
    #[inline(always)]
    fn start(&self, x: &[Quad]) -> [Quad; 2] {
        let mut s = [Quad::default(); 2];
        for x in &x[..self.window] {
            for k in 0..LANES {
                s[1][k] = fma(s[1][k], self.alpha, s[0][k]);
                s[0][k] = fma(s[0][k], self.alpha, x[k]);
            }
        }
        s
    }

    #[inline(always)]
    fn step(&self, a: f64, old: f64, new: f64) -> f64 {
        fma(self.alpha, a, fma(self.gone, old, new))
    }

    #[inline(always)]
    fn dstep(&self, d: f64, a: f64, old: f64) -> f64 {
        fma(self.alpha, d, fma(self.dgone, old, a))
    }
}

/// 一度に計算する時点の数。4地域の繰り返しの中に数時点分をまとめて書くと、確実に SIMD になる
const BLOCK: usize = 4;

/// Adstock と、傾き 1 の Hill。`x` は出力より窓の分だけ長い。`dh` は α での微分。
/// 戻り値は [`dots`] と同じ。
#[inline(always)]
pub(crate) fn ratio(
    d: &Decay,
    ec: f64,
    x: &[Quad],
    w: &[Quad],
    h: &mut [Quad],
    dh: &mut [Quad],
) -> [Quad; 3] {
    let ec = ec * d.norm;
    let mut state = d.start(x);
    let mut sums = [Quad::default(); 3];
    let (old, new) = (&x[..h.len()], &x[d.window..]);
    let ((old, old1), (new, new1), (w, w1)) = (old.as_chunks(), new.as_chunks(), w.as_chunks());
    let ((h, h1), (dh, dh1)) = (h.as_chunks_mut(), dh.as_chunks_mut());
    for ((((old, new), w), h), dh) in old.iter().zip(new).zip(w).zip(h).zip(dh) {
        ratio_block(d, ec, &mut state, &mut sums, [old, new, w], h, dh);
    }
    // 端数は、0 を足して1組にする
    let n = h1.len();
    if n > 0 {
        let [mut h, mut dh] = [[Quad::default(); BLOCK]; 2];
        let full = |v: &[Quad]| from_fn(|t| v.get(t).copied().unwrap_or_default());
        ratio_block(
            d,
            ec,
            &mut state,
            &mut sums,
            [&full(old1), &full(new1), &full(w1)],
            &mut h,
            &mut dh,
        );
        h1.copy_from_slice(&h[..n]);
        dh1.copy_from_slice(&dh[..n]);
    }
    sums
}

#[inline(always)]
fn ratio_block(
    c: &Decay,
    ec: f64,
    [a, da]: &mut [Quad; 2],
    [wh, wdh, whh]: &mut [Quad; 3],
    [old, new, w]: [&[Quad; BLOCK]; 3],
    h: &mut [Quad; BLOCK],
    dh: &mut [Quad; BLOCK],
) {
    for k in 0..LANES {
        let (mut s, mut ds) = (a[k], da[k]);
        let (mut sum0, mut sum1, mut sum2) = (wh[k], wdh[k], whh[k]);
        for t in (0..BLOCK).step_by(2) {
            let ds0 = c.dstep(ds, s, old[t][k]);
            let s0 = c.step(s, old[t][k], new[t][k]);
            ds = c.dstep(ds0, s0, old[t + 1][k]);
            s = c.step(s0, old[t + 1][k], new[t + 1][k]);
            // 割り算は遅いので、2時点で1回にする
            let (p, q) = (s0 + ec, s + ec);
            let both = 1.0 / (p * q);
            for (t, s, ds, r) in [(t, s0, ds0, both * q), (t + 1, s, ds, both * p)] {
                let v = s * r;
                let u = (ds - c.ratio * s) * (ec * r * r);
                h[t][k] = v;
                dh[t][k] = u;
                let wv = w[t][k] * v;
                sum0 += wv;
                sum1 = fma(w[t][k], u, sum1);
                sum2 = fma(wv, v, sum2);
            }
        }
        (a[k], da[k]) = (s, ds);
        (wh[k], wdh[k], whh[k]) = (sum0, sum1, sum2);
    }
}

/// Adstock だけをかける。`dh` は α での微分で、要るときだけ渡す。
/// `direct` なら漸化式を使わず、時点ごとに足し直す。遅いが、大きい値の丸め誤差が後の時点に残らない。
#[inline(always)]
pub(crate) fn decay(
    c: &Decay,
    direct: bool,
    x: &[Quad],
    h: &mut [Quad],
    mut dh: Option<&mut [Quad]>,
) {
    let n = h.len();
    if direct {
        for t in 0..n {
            let [a, da] = c.start(&x[t + 1..]);
            h[t] = a.map(|a| a / c.norm);
            if let Some(dh) = &mut dh {
                dh[t] = from_fn(|k| (da[k] - c.ratio * a[k]) / c.norm);
            }
        }
        return;
    }
    let mut state = c.start(x);
    let ((old, old1), (new, new1)) =
        (x[..n].as_chunks::<BLOCK>(), x[c.window..][..n].as_chunks::<BLOCK>());
    let (h, h1) = h.as_chunks_mut::<BLOCK>();
    let (dh, dh1) = dh.unwrap_or_default().as_chunks_mut::<BLOCK>();
    if dh.is_empty() && dh1.is_empty() {
        for ((old, new), h) in old.iter().zip(new).zip(h) {
            decay_block(c, &mut state, old, new, h, None);
        }
        for ((old, new), h) in old1.iter().zip(new1).zip(h1) {
            decay_block(c, &mut state, &[*old], &[*new], from_mut(h), None);
        }
        return;
    }
    for (((old, new), h), dh) in old.iter().zip(new).zip(h).zip(dh) {
        decay_block(c, &mut state, old, new, h, Some(dh));
    }
    for (((old, new), h), dh) in old1.iter().zip(new1).zip(h1).zip(dh1) {
        decay_block(c, &mut state, &[*old], &[*new], from_mut(h), Some(from_mut(dh)));
    }
}

#[inline(always)]
fn decay_block<const N: usize>(
    c: &Decay,
    [a, da]: &mut [Quad; 2],
    old: &[Quad; N],
    new: &[Quad; N],
    h: &mut [Quad; N],
    dh: Option<&mut [Quad; N]>,
) {
    let (inv, slide) = (1.0 / c.norm, c.ratio / c.norm);
    let Some(dh) = dh else {
        for k in 0..LANES {
            let mut s = a[k];
            for t in 0..N {
                s = c.step(s, old[t][k], new[t][k]);
                h[t][k] = s * inv;
            }
            a[k] = s;
        }
        return;
    };
    for k in 0..LANES {
        let (mut s, mut ds) = (a[k], da[k]);
        for t in 0..N {
            ds = c.dstep(ds, s, old[t][k]);
            s = c.step(s, old[t][k], new[t][k]);
            h[t][k] = s * inv;
            dh[t][k] = ds * inv - s * slide;
        }
        (a[k], da[k]) = (s, ds);
    }
}

/// 1 / (1 + e^-u)。誤差は数 ulp
#[inline(always)]
pub(crate) fn sigmoid(u: f64) -> f64 {
    // 2^52 × 1.5。足すと、一番下の桁に整数が残る
    const ROUND: f64 = 6755399441055744.0;
    const LN_2_HIGH: f64 = f64::from_bits(0x3fe62e42fee00000);
    const LN_2_LOW: f64 = f64::from_bits(0x3dea39ef35793c76);
    // u が小さいと e^-u があふれるので、e^-128 を分けて最後に掛ける。ここでは 1 + e^u が 1 なので正確
    const E_128: f64 = 2.572209372642415e-56;
    let (u, scale_down) = if u < -600.0 { (u + 128.0, E_128) } else { (u, 1.0) };
    // 範囲の外では、もう 0 か 1 とみなせる
    let x = if u > 708.0 { -708.0 } else { -u };
    let x = if x > 709.0 { 709.0 } else { x };
    // e^x = 2^n e^r で、|r| は 0.35 以下
    let t = x * LOG2_E + ROUND;
    let n = t - ROUND;
    let r = fma(n, -LN_2_LOW, fma(n, -LN_2_HIGH, x));
    let scale = f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
    // パデ近似 e^r = (even + odd) / (even - odd)。割り算を、シグモイドの分と1回にまとめる
    let z = r * r;
    let even = fma(fma(fma(1.0 / 665280.0, z, 1.0 / 792.0), z, 5.0 / 44.0), z, 1.0);
    let odd = r * fma(fma(1.0 / 15840.0, z, 1.0 / 66.0), z, 0.5);
    let below = even - odd;
    below / fma(scale, even + odd, below) * scale_down
}

/// リーチ × Hill の値と、その微分のもと。u = 傾き × (ln f - ln ec) として、
/// q = x σ(u)、q (one - σ)、q (1 - σ) (ln f - ln ec)
#[inline(always)]
pub(crate) fn bend(
    slope: f64,
    log_ec: f64,
    one: f64,
    x: &[Quad],
    log: &[Quad],
    out: [&mut [Quad]; 3],
) {
    let (x, log) = (x.as_flattened(), log.as_flattened());
    let n = x.len();
    let log = &log[..n];
    let [q, qe, qs] = out.map(|v| &mut v.as_flattened_mut()[..n]);
    for i in 0..n {
        let l = log[i] - log_ec;
        let s = sigmoid(slope * l);
        let v = x[i] * s;
        q[i] = v;
        qe[i] = v * (one - s);
        qs[i] = v * (1.0 - s) * l;
    }
}

/// r = y - tau - mu
#[inline(always)]
pub(crate) fn residual(r: &mut [Quad], y: &[Quad], tau: &Quad, mu: &[f64]) {
    for ((r, y), mu) in r.iter_mut().zip(y).zip(mu) {
        for k in 0..LANES {
            r[k] = y[k] - tau[k] - mu;
        }
    }
}

#[inline(always)]
pub(crate) fn shift(r: &mut [Quad], by: &Quad) {
    for r in r {
        for k in 0..LANES {
            r[k] += by[k];
        }
    }
}

/// r += Σ c x。4列ずつまとめる
#[inline(always)]
pub(crate) fn add_rows(r: &mut [Quad], c: &[Quad], x: &[Quad]) {
    let n = r.len();
    let row = |i: usize| &x[i * n..][..n];
    let (fours, rest) = c.as_chunks::<4>();
    for (i, c) in fours.iter().enumerate() {
        add(r, *c, from_fn(|j| row(i * 4 + j)));
    }
    for (i, c) in rest.iter().enumerate() {
        add(r, [*c], [row(fours.len() * 4 + i)]);
    }
}

#[inline(always)]
fn add<const N: usize>(r: &mut [Quad], c: [Quad; N], x: [&[Quad]; N]) {
    let n = r.len();
    let x = x.map(|x| &x[..n]);
    for t in 0..n {
        let mut v = r[t];
        for i in 0..N {
            for k in 0..LANES {
                v[k] = fma(c[i][k], x[i][t][k], v[k]);
            }
        }
        r[t] = v;
    }
}

/// `[Σ w h, Σ w dh, Σ w h²]`
#[inline(always)]
pub(crate) fn dots(w: &[Quad], h: &[Quad], dh: &[Quad]) -> [Quad; 3] {
    let mut s = [Quad::default(); 3];
    let ((w, w1), (h, h1), (dh, dh1)) =
        (w.as_chunks::<BLOCK>(), h.as_chunks::<BLOCK>(), dh.as_chunks::<BLOCK>());
    for ((w, h), dh) in w.iter().zip(h).zip(dh) {
        dots_block(&mut s, w, h, dh);
    }
    for ((w, h), dh) in w1.iter().zip(h1).zip(dh1) {
        dots_block(&mut s, &[*w], &[*h], &[*dh]);
    }
    s
}

#[inline(always)]
fn dots_block<const N: usize>(
    [a, b, c]: &mut [Quad; 3],
    w: &[Quad; N],
    h: &[Quad; N],
    dh: &[Quad; N],
) {
    for k in 0..LANES {
        let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
        for t in 0..N {
            let wh = w[t][k] * h[t][k];
            x += wh;
            y = fma(w[t][k], dh[t][k], y);
            z = fma(wh, h[t][k], z);
        }
        a[k] += x;
        b[k] += y;
        c[k] += z;
    }
}

/// Σ w x
#[inline(always)]
pub(crate) fn dot(w: &[Quad], x: &[Quad]) -> Quad {
    let mut s = Quad::default();
    let ((w, w1), (x, x1)) = (w.as_chunks::<BLOCK>(), x.as_chunks::<BLOCK>());
    for (w, x) in w.iter().zip(x) {
        dot_block(&mut s, w, x);
    }
    for (w, x) in w1.iter().zip(x1) {
        dot_block(&mut s, &[*w], &[*x]);
    }
    s
}

#[inline(always)]
fn dot_block<const N: usize>(s: &mut Quad, w: &[Quad; N], x: &[Quad; N]) {
    for k in 0..LANES {
        let mut v = 0.0;
        for t in 0..N {
            v = fma(w[t][k], x[t][k], v);
        }
        s[k] += v;
    }
}

/// 1系列の Σ w h。CPU の命令は、ここで選ぶ
pub(crate) fn weighted_sum(w: &[f64], h: &[f64]) -> f64 {
    struct Sum<'a>(&'a [f64], &'a [f64]);
    impl pulp::WithSimd for Sum<'_> {
        type Output = f64;
        #[inline(always)]
        fn with_simd<S: pulp::Simd>(self, _: S) -> f64 {
            let ((w, w1), (h, h1)) = (self.0.as_chunks(), self.1.as_chunks());
            let rest = w1.iter().zip(h1).map(|(w, h)| w * h).sum::<f64>();
            dot(w, h).iter().sum::<f64>() + rest
        }
    }
    pulp::Arch::new().dispatch(Sum(w, h))
}

#[inline(always)]
pub(crate) fn sum(x: &[Quad]) -> Quad {
    let mut s = Quad::default();
    for x in x {
        for k in 0..LANES {
            s[k] += x[k];
        }
    }
    s
}

/// 埋め草の地域の残差を 0 にして、`dmu` に足す。戻り値は `[Σr, Σr²]`
#[inline(always)]
pub(crate) fn finish(r: &mut [Quad], on: &Quad, dmu: &mut [Quad]) -> [Quad; 2] {
    let mut s = [Quad::default(); 2];
    for (r, d) in r.iter_mut().zip(dmu) {
        for k in 0..LANES {
            r[k] *= on[k];
            d[k] += r[k];
            s[0][k] += r[k];
            s[1][k] = fma(r[k], r[k], s[1][k]);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 端まで、元の式 1 / (1 + e^-u) と合う。非正規化数や 0 になる所と、NaN も含む。
    #[test]
    fn sigmoid_matches_definition() {
        for i in -8000..=8000 {
            let u = f64::from(i) * 0.1;
            let (got, want) = (sigmoid(u), 1.0 / (1.0 + (-u).exp()));
            // e^-u があふれる所は、e^u と比べる
            let want = if u < -700.0 { u.exp() } else { want };
            assert!((got - want).abs() <= 3e-13 * want + 1e-323, "{u}: {got} != {want}");
        }
        assert_eq!([f64::INFINITY, f64::NEG_INFINITY].map(sigmoid), [1.0, 0.0]);
        assert!(sigmoid(f64::NAN).is_nan());
    }

    /// 突出した値の後でも、足し直す計算なら、小さい値がそのまま残る。
    #[test]
    fn direct_decay_keeps_small_values() {
        let mut x = vec![[1.0; LANES]; 3 + 9];
        x[3] = [1e12; LANES];
        let mut h = vec![Quad::default(); 9];
        decay(&Decay::new(3, 1.0), true, &x, &mut h, None);
        assert_eq!(h[8], [1.0; LANES]);
    }
}

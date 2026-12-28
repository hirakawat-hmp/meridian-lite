//! フルファネルの合成。1段目(認知の広告 → 指名検索)の増分を、2段目の指名検索(Hill のない
//! オーガニック)の変換に通して、2段目の有料の広告の増分に足す。本家のフルファネルのノートブックと
//! 同じ計算。
//!
//! 合成した [`Analysis`] では、増分、ROI、mROI、CPIK、反応曲線、最適なフリークエンシー、
//! 予算最適化が、間接の効果を含む合計になる。期待成果、ベースライン、当てはまり、R-hat は2段目のまま。

use crate::{Analysis, DataError, PreparedChannels, media::adstock};

pub(crate) struct Funnel<'a> {
    pub(crate) first: &'a Analysis<'a>,
    /// 2段目の指名検索のチャネルの番号
    pub(crate) mediator: usize,
    /// `[2段目の有料のチャネル]` 対応する1段目のチャネル
    pub(crate) links: Vec<Option<usize>>,
    /// `[地域]` 1段目の標準化した KPI を、2段目の指名検索の広告量にする倍率
    pub(crate) ratio: Vec<f64>,
}

impl<'a> Analysis<'a> {
    /// 1段目の結果を足す。`mediator` は、2段目の指名検索のチャネルの番号(結果の並び)。
    /// `links[i]` は、1段目の i 番目の有料の広告にあたる、2段目の有料の広告の番号。
    ///
    /// 2つのモデルは、チェーンとサンプルの数、地域と期間の数がそろっていること。地域と期間の
    /// 名前は持たないので、同じ並びかどうかは呼ぶ側が確かめる。
    pub fn with_mediator(
        mut self,
        first: &'a Analysis<'a>,
        mediator: usize,
        links: &[usize],
    ) -> Result<Self, DataError> {
        let fail = |message: String| Err(DataError(message));
        if self.funnel.is_some() || first.funnel.is_some() {
            return fail("合成した結果は、もう一度合成できません".into());
        }
        let (d, d1) = (self.data, first.data);
        let shape = |a: &Analysis| (a.n_chains(), a.samples.len() / a.n_chains());
        if shape(&self) != shape(first) {
            let ((c1, n1), (c2, n2)) = (shape(first), shape(&self));
            return fail(format!(
                "サンプルの数が違います(1段目 {c1} チェーン × {n1}、2段目 {c2} × {n2})"
            ));
        }
        if d1.n_geos != d.n_geos {
            return fail(format!("地域の数が違います(1段目 {}、2段目 {})", d1.n_geos, d.n_geos));
        }
        if d1.n_times != d.n_times {
            return fail(format!("期間の数が違います(1段目 {}、2段目 {})", d1.n_times, d.n_times));
        }
        let n_paid = self.n_paid();
        let organic = d.organic_media.as_ref();
        let index =
            mediator.checked_sub(n_paid).filter(|&m| organic.is_some_and(|c| m < c.hill.len()));
        let (Some(organic), Some(index)) = (organic, index) else {
            return fail(format!("{mediator} 番目は、2段目のオーガニックの広告ではありません"));
        };
        if organic.hill[index] {
            return fail("2段目の指名検索は、Hill を外してください".into());
        }
        if links.len() != first.n_paid() {
            return fail(format!(
                "対応は、1段目の有料の広告の数({})だけ指定します",
                first.n_paid()
            ));
        }
        let mut map = vec![None; n_paid];
        for (i, &j) in links.iter().enumerate() {
            if j >= n_paid || map[j].is_some() {
                return fail(format!(
                    "対応の {j} は、2段目の有料の広告の番号でないか、重なっています"
                ));
            }
            map[j] = Some(i);
            same_media(first, i, &self, j)?;
        }
        let ratio = (0..d.n_geos)
            .map(|g| d1.kpi_stdev * d1.population[g] / (d.population[g] * organic.median[index]))
            .collect();
        self.funnel = Some(Funnel { first, mediator, links: map, ratio });
        Ok(self)
    }

    /// 有料のチャネルの (RF か, 前処理した値, 種類の中の番号)
    pub(crate) fn paid_channel(&self, j: usize) -> (bool, &PreparedChannels, usize) {
        let n_media = self.n_media();
        let (rf, c, m) = if j < n_media {
            (false, &self.data.media, j)
        } else {
            (true, &self.data.rf, j - n_media)
        };
        (rf, c.as_ref().expect("有料のチャネル"), m)
    }

    /// 2段目の RF のフリークエンシーを、1段目の並びにする。対応のないチャネルは、1段目にない
    pub(crate) fn first_frequency(&self, frequency: Option<&[f64]>) -> Option<Vec<f64>> {
        let (funnel, frequency) = (self.funnel.as_ref()?, frequency?);
        let n_media = funnel.first.n_media();
        let mut out = vec![1.0; funnel.first.n_paid() - n_media];
        for (j, i) in funnel.links.iter().enumerate() {
            if let Some(i) = i.filter(|&i| i >= n_media) {
                out[i - n_media] = frequency[j - self.n_media()];
            }
        }
        Some(out)
    }

    /// 1段目の標準化した KPI の系列 `first`(`[時間]`)を、2段目の指名検索の変換に通して、
    /// 係数を掛ける。`s` はサンプル、`g` は地域。`out` は標準化した2段目の KPI。
    pub(crate) fn through_mediator(
        &self,
        funnel: &Funnel,
        s: usize,
        g: usize,
        first: &[f64],
        factor: f64,
        out: &mut [f64],
    ) {
        let sample = &self.samples[s];
        let factor = factor * funnel.ratio[g] * self.beta(sample, funnel.mediator, g);
        let alpha = sample.params[funnel.mediator].alpha;
        adstock(self.data.max_lag, alpha, first, out);
        out.iter_mut().for_each(|v| *v *= factor);
    }
}

/// 対応する2つのチャネルの、種類と広告量が同じか確かめる。
fn same_media(first: &Analysis, i: usize, second: &Analysis, j: usize) -> Result<(), DataError> {
    let ((rf1, a, m1), (rf2, b, m2)) = (first.paid_channel(i), second.paid_channel(j));
    let differ = || {
        Err(DataError(format!(
            "1段目の {i} 番目と2段目の {j} 番目の広告の種類か広告量が違います。対応を確かめてください"
        )))
    };
    if rf1 != rf2 {
        return differ();
    }
    let (d1, d2) = (first.data, second.data);
    // 広告の期間は、後ろにそろえて比べる
    let n = d1.n_media_times.min(d2.n_media_times);
    for g in 0..d1.n_geos {
        for t in 0..n {
            let x = ((g + 1) * d1.n_media_times - n + t) * a.hill.len() + m1;
            let y = ((g + 1) * d2.n_media_times - n + t) * b.hill.len() + m2;
            let close = |u: f64, v: f64| (u - v).abs() <= 1e-9 * u.abs().max(v.abs());
            let u = a.scaled[x] * d1.population[g] * a.median[m1];
            let v = b.scaled[y] * d2.population[g] * b.median[m2];
            if !close(u, v) || (rf1 && !close(a.frequency[x], b.frequency[y])) {
                return differ();
            }
        }
    }
    Ok(())
}

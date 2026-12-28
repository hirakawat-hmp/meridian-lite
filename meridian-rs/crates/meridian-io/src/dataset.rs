//! 名前を持つデータと、名前から `meridian-core` の番号を作る関数。

use meridian_core::{Channels, Data, Prepared, Spec};
use serde::{Deserialize, Serialize};

use crate::{Error, Result, ensure};

/// 同じ種類の列の集まり。値の並びは `[地域][時間][名前]`。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Series {
    pub names: Vec<String>,
    /// 広告量、リーチ、施策や統制変数の値。広告の種類では、時間は広告の期間
    pub values: Vec<f64>,
    /// RF だけ。ほかは空
    pub frequency: Vec<f64>,
    /// 有料の広告だけ。時間は KPI の期間。ほかは空
    pub spend: Vec<f64>,
}

/// 地域、日付、チャネルの名前を持つ生の入力。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Dataset {
    pub geos: Vec<String>,
    /// 広告の期間の日付(YYYY-MM-DD、古い順)
    pub dates: Vec<String>,
    /// KPI の期間の数。`dates` の末尾にあたる
    pub n_times: usize,
    /// `[地域][時間]`
    pub kpi: Vec<f64>,
    pub kpi_is_revenue: bool,
    /// `[地域][時間]`
    pub revenue_per_kpi: Option<Vec<f64>>,
    /// `[地域]` 全国モデルでは 1
    pub population: Vec<f64>,
    pub media: Series,
    pub rf: Series,
    pub organic_media: Series,
    pub organic_rf: Series,
    pub non_media: Series,
    pub controls: Series,
    /// 読めるが、確かめたほうがよいこと
    pub warnings: Vec<String>,
}

impl Dataset {
    /// KPI の期間の日付
    pub fn times(&self) -> &[String] {
        &self.dates[self.dates.len().saturating_sub(self.n_times)..]
    }

    /// 配列の長さが、地域、期間、名前の数に合うか確かめる。
    fn check_shape(&self) -> Result<()> {
        let (g, t, m) = (self.geos.len(), self.n_times, self.dates.len());
        let len = |a: usize, b: usize| g.checked_mul(a).and_then(|v| v.checked_mul(b));
        let fits = |values: &[f64], times: usize, n: usize| len(times, n) == Some(values.len());
        let ad = |s: &Series, rf: bool, paid: bool| {
            let n = s.names.len();
            fits(&s.values, m, n)
                && fits(&s.frequency, m, if rf { n } else { 0 })
                && fits(&s.spend, t, if paid { n } else { 0 })
        };
        let other = |s: &Series| {
            fits(&s.values, t, s.names.len()) && s.frequency.is_empty() && s.spend.is_empty()
        };
        let ok = g > 0
            && t > 0
            && t <= m
            && self.population.len() == g
            && fits(&self.kpi, t, 1)
            && self.revenue_per_kpi.as_ref().is_none_or(|r| fits(r, t, 1))
            && ad(&self.media, false, true)
            && ad(&self.rf, true, true)
            && ad(&self.organic_media, false, false)
            && ad(&self.organic_rf, true, false)
            && other(&self.non_media)
            && other(&self.controls);
        ensure(ok, || "データの配列の長さが合いません".into())
    }

    /// `meridian-core` に渡す形にする。長さは [`Self::prepare`] が確かめる。
    pub fn data(&self) -> Data<'_> {
        fn channels(s: &Series) -> Option<Channels<'_>> {
            (!s.names.is_empty()).then_some(Channels {
                values: &s.values,
                frequency: &s.frequency,
                spend: &s.spend,
            })
        }
        Data {
            n_times: self.n_times,
            n_media_times: self.dates.len(),
            kpi: &self.kpi,
            kpi_is_revenue: self.kpi_is_revenue,
            revenue_per_kpi: self.revenue_per_kpi.as_deref(),
            population: &self.population,
            media: channels(&self.media),
            rf: channels(&self.rf),
            organic_media: channels(&self.organic_media),
            organic_rf: channels(&self.organic_rf),
            non_media: &self.non_media.values,
            controls: &self.controls.values,
        }
    }

    /// 前処理する。`meridian-core` のエラーの番号は、名前にする。
    pub fn prepare(&self, spec: &Spec) -> Result<Prepared> {
        self.check_shape()?;
        Prepared::new(&self.data(), spec).map_err(|e| {
            let mut message = e.to_string();
            // 長い名前から置き換える("media" は "organic_media" にも含まれる)
            for (kind, s) in [
                ("organic_media", &self.organic_media),
                ("organic_rf", &self.organic_rf),
                ("non_media", &self.non_media),
                ("controls", &self.controls),
                ("media", &self.media),
                ("rf", &self.rf),
            ] {
                for (i, name) in s.names.iter().enumerate() {
                    let numbered = format!("{kind} の {i} 番目(0 始まり)");
                    message = message.replace(&numbered, &format!("{kind} の「{name}」"));
                }
            }
            Error(message)
        })
    }

    /// 有料の広告の名前。広告、RF の順
    pub fn paid_channels(&self) -> Vec<&str> {
        [&self.media, &self.rf].iter().flat_map(|s| &s.names).map(String::as_str).collect()
    }

    /// すべてのチャネルの名前。[`meridian_core::Analysis`] の結果と同じ順
    pub fn channels(&self) -> Vec<&str> {
        [&self.media, &self.rf, &self.organic_media, &self.organic_rf, &self.non_media]
            .iter()
            .flat_map(|s| &s.names)
            .map(String::as_str)
            .collect()
    }

    /// 地域の名前を、番号にする。[`meridian_core::Selection::geos`] などに使う
    pub fn geo_indices(&self, names: &[&str]) -> Result<Vec<usize>> {
        names
            .iter()
            .map(|name| {
                let found = self.geos.iter().position(|g| g == name);
                found.ok_or_else(|| Error(format!("地域「{name}」はありません")))
            })
            .collect()
    }

    /// `from` から `to` まで(両端を含む、YYYY-MM-DD)の、KPI の期間の番号
    pub fn times_between(&self, from: &str, to: &str) -> Result<Vec<usize>> {
        for date in [from, to] {
            ensure(crate::read::day_number(date).is_some(), || {
                format!("日付は YYYY-MM-DD の形で指定してください: {date}")
            })?;
        }
        let times: Vec<usize> = (self.times().iter().enumerate())
            .filter(|(_, d)| (from..=to).contains(&d.as_str()))
            .map(|(i, _)| i)
            .collect();
        ensure(!times.is_empty(), || format!("{from} から {to} に、KPI の期間の日付がありません"))?;
        Ok(times)
    }
}

/// `names` の順に並んだ列を作る。`set` にある名前はその値、ほかは `default`。
/// チャネルごとの事前分布、Hill の有無、費用の割合や制約などに使う。
pub fn per_channel<T: Clone>(
    names: &[impl AsRef<str>],
    default: T,
    set: &[(&str, T)],
) -> Result<Vec<T>> {
    let mut out = vec![default; names.len()];
    for (i, (name, value)) in set.iter().enumerate() {
        ensure(set[..i].iter().all(|(n, _)| n != name), || {
            format!("「{name}」が2回指定されています")
        })?;
        let at = names.iter().position(|n| n.as_ref() == *name);
        let at = at.ok_or_else(|| Error(format!("「{name}」という名前はありません")))?;
        out[at] = value.clone();
    }
    Ok(out)
}

/// フルファネルの2本の対応を、名前から作る。`mediator` は、2段目のオーガニックの広告の名前。
/// 1段目の有料の広告は、2段目の同じ名前の有料の広告に対応させる。
///
/// 戻り値は、[`meridian_core::Analysis::with_mediator`] の `mediator` と `links`。
pub fn funnel_links(
    first: &Dataset,
    second: &Dataset,
    mediator: &str,
) -> Result<(usize, Vec<usize>)> {
    ensure(first.geos == second.geos, || "1段目と2段目の地域が違います".into())?;
    ensure(first.times() == second.times(), || "1段目と2段目の KPI の期間の日付が違います".into())?;
    ensure(first.dates.iter().rev().zip(second.dates.iter().rev()).all(|(a, b)| a == b), || {
        "1段目と2段目の広告の期間の日付が違います".into()
    })?;
    let paid = second.paid_channels();
    let organic = second.organic_media.names.iter().position(|n| n == mediator);
    let organic = organic
        .ok_or_else(|| Error(format!("2段目のオーガニックの広告に「{mediator}」がありません")))?;
    let links = (first.paid_channels().into_iter())
        .map(|name| {
            let at = paid.iter().position(|n| *n == name);
            at.ok_or_else(|| Error(format!("1段目の「{name}」が、2段目の有料の広告にありません")))
        })
        .collect::<Result<_>>()?;
    Ok((paid.len() + organic, links))
}

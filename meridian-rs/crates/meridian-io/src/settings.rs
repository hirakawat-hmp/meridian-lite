//! 推定の設定(TOML のファイルか、同じ形の JSON)と、設定ファイルのひな形。

use std::path::{Path, PathBuf, absolute};

use meridian_core::{Knots, Spec};
use serde::Deserialize;

use crate::{Columns, Dataset, Error, Result, csv_header, ensure, per_channel};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// 相対パスは、設定ファイルのある場所から見る。データを別に渡すときは使わない
    pub csv: Option<PathBuf>,
    pub columns: Columns,
    #[serde(default)]
    pub model: ModelSettings,
    #[serde(default)]
    pub sampling: Sampling,
}

/// 省いたものは、[`Spec`] の既定値(本家と同じ)
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSettings {
    knots: Option<usize>,
    max_lag: Option<usize>,
    /// 人口で割る統制変数の名前
    #[serde(default)]
    population_scaled_controls: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Sampling {
    chains: usize,
    adapt: usize,
    burnin: usize,
    keep: usize,
    seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { chains: 4, adapt: 1000, burnin: 500, keep: 1000, seed: 0 }
    }
}

impl Settings {
    pub fn read(path: &Path) -> Result<Self> {
        let place = path.display();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error(format!("{place} を読めません: {e}")))?;
        let mut out: Self =
            toml::from_str(&text).map_err(|e| Error(format!("{place} の書き方が違います\n{e}")))?;
        out.check(&place.to_string())?;
        if let (Some(folder), Some(csv)) = (path.parent(), &mut out.csv) {
            *csv = folder.join(&csv);
        }
        Ok(out)
    }

    /// 設定ファイルと同じ形の JSON から読む。相対パスは、今のフォルダーから見る
    pub fn from_json(text: &str) -> Result<Self> {
        let out: Self = serde_json::from_str(text)
            .map_err(|e| Error(format!("設定の書き方が違います: {e}")))?;
        out.check("設定")?;
        Ok(out)
    }

    fn check(&self, place: &str) -> Result<()> {
        ensure(!self.columns.kpi.is_empty() && !self.columns.time.is_empty(), || {
            format!("{place} の [columns] の kpi と time に、列名を書いてください")
        })
    }

    /// 設定に書いた CSV を読む
    pub fn read_csv(&self) -> Result<Dataset> {
        let path = self.csv.as_ref().ok_or_else(|| Error("設定に csv がありません".into()))?;
        Dataset::read_csv(path, &self.columns)
    }
}

impl ModelSettings {
    pub fn spec(&self, data: &Dataset) -> Result<Spec> {
        let mut spec = Spec::default();
        if let Some(n) = self.knots {
            spec.knots = Knots::Count(n);
        }
        if let Some(n) = self.max_lag {
            spec.max_lag = n;
        }
        let scaled: Vec<_> =
            self.population_scaled_controls.iter().map(|n| (n.as_str(), true)).collect();
        spec.population_scaled_controls = per_channel(&data.controls.names, false, &scaled)
            .map_err(|e| Error(format!("population_scaled_controls: {e}")))?;
        Ok(spec)
    }
}

impl Sampling {
    pub fn settings(&self) -> Result<meridian_core::Settings> {
        ensure(self.chains > 0 && self.adapt > 0 && self.keep > 0, || {
            "[sampling] の chains、adapt、keep は 1 以上にしてください".into()
        })?;
        Ok(meridian_core::Settings {
            n_chains: self.chains,
            n_adapt: self.adapt,
            n_burnin: self.burnin,
            n_keep: self.keep,
            max_tree_depth: 10,
            target_accept: 0.85,
            seed: self.seed,
        })
    }
}

fn quote(text: &str) -> String {
    toml::Value::from(text).to_string()
}

/// 列名の終わり方から、役割を推測したひな形。推測できない列は、コメントに並べる
pub fn template(csv: &Path, out: &Path) -> Result<String> {
    let header = &csv_header(csv)?;
    let full = |path: &Path| {
        absolute(path).map_err(|e| Error(format!("{} の場所が分かりません: {e}", path.display())))
    };
    let (csv, out) = (full(csv)?, full(out)?);
    // 同じフォルダーなら、まとめて動かせるように名前だけにする
    let csv = if csv.parent() == out.parent() { csv.file_name().map(Path::new) } else { None }
        .unwrap_or(&csv);
    let csv = csv.to_str().ok_or_else(|| Error("CSV の場所を UTF-8 で書けません".into()))?;

    let mut rest: Vec<&str> = header.iter().map(String::as_str).filter(|h| !h.is_empty()).collect();
    let mut take = |candidates: &[String]| -> Option<&str> {
        let at = rest.iter().position(|h| candidates.iter().any(|c| h.eq_ignore_ascii_case(c)))?;
        Some(rest.remove(at))
    };
    let mut known =
        |names: &[&str]| take(&names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>());
    let geo = known(&["geo", "region", "地域", "都道府県"]);
    let time = known(&["time", "date", "week", "日付", "週"]);
    let kpi = known(&["kpi", "conversions"]);
    let revenue = known(&["revenue_per_kpi", "revenue_per_conversion"]);
    let population = known(&["population", "人口"]);

    let (mut media, mut rf, mut organic_rf) = (String::new(), String::new(), String::new());
    for column in header {
        let Some((name, kind)) = column.rsplit_once('_') else { continue };
        let kind = kind.to_ascii_lowercase();
        let has = |suffix: &str| {
            let want = format!("{name}_{suffix}");
            header.iter().find(|h| h.eq_ignore_ascii_case(&want))
        };
        let spend = has("spend");
        let (list, fields) = match kind.as_str() {
            "impression" | "impressions" if spend.is_some() => {
                (&mut media, vec![("impressions", Some(column)), ("spend", spend)])
            }
            "reach" => {
                let Some(frequency) = has("frequency") else { continue };
                let list = if spend.is_some() { &mut rf } else { &mut organic_rf };
                (
                    list,
                    vec![("reach", Some(column)), ("frequency", Some(frequency)), ("spend", spend)],
                )
            }
            _ => continue,
        };
        *list += &format!("  {{ name = {}", quote(name));
        for (field, column) in fields {
            let Some(column) = column else { continue };
            *list += &format!(", {field} = {}", quote(column));
            rest.retain(|h| h != column);
        }
        list.push_str(" },\n");
    }

    let line = |key: &str, value: Option<&str>| match value {
        Some(value) => format!("{key} = {}\n", quote(value)),
        None => format!("# {key} = \"\"\n"),
    };
    let must = |key: &str, value: Option<&str>| {
        let note = if value.is_none() { "  # ← 列名を書く" } else { "" };
        format!("{key} = {}{note}\n", quote(value.unwrap_or("")))
    };
    let unused = match rest.as_slice() {
        [] => String::new(),
        names => format!(
            "# まだ役割のない列(書かなければ使わない): {}\n",
            names.iter().map(|n| quote(n)).collect::<Vec<_>>().join(", ")
        ),
    };
    Ok(format!(
        "# meridian-lite の設定。列の役割は列名からの推測なので、必ず確かめて直す。
{unused}
csv = {csv}

[columns]
# 地域。全国モデルなら書かない
{geo}{time}{kpi}# KPI が売上の金額そのものなら true
kpi_is_revenue = false
# KPI 1件あたりの売上。分からなければ書かない(ROI の代わりに、KPI 1件あたりの費用で見る)
{revenue}# 人口。地域別のモデルでは必須
{population}
# 有料の広告
media = [
{media}]
# 有料の広告のうち、リーチとフリークエンシーで見るもの
rf = [
{rf}]
# 費用のない広告や投稿。例: {{ name = \"SNS\", impressions = \"sns_views\" }}
organic_media = []
organic_rf = [
{organic_rf}]
# 値引きなど、広告以外の施策の列
non_media = []
# 統制変数(広告と KPI の両方に関わるもの。検索クエリ量、競合の動きなど)の列
controls = []

[model]
# 人口で割る統制変数。検索クエリ量のような件数は、ここにも書く
population_scaled_controls = []
# ベースラインの節目の数。省くと、全国は 1、地域別は期間の数
# knots = 20
# 広告の効果が残る期間の上限
max_lag = 8

[sampling]
chains = 4
# 収束しないときは、adapt と keep を増やす
adapt = 1000
burnin = 500
keep = 1000
seed = 0
",
        csv = quote(csv),
        geo = line("geo", geo),
        time = must("time", time),
        kpi = must("kpi", kpi),
        revenue = line("revenue_per_kpi", revenue),
        population = line("population", population),
    ))
}

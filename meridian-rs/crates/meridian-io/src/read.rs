//! CSV の読み込み。1行が、1つの地域の1つの日付。
//!
//! 先頭に、広告量(RF はリーチとフリークエンシー)だけがある期間を置ける。その行は、KPI、
//! 売上、費用、施策、統制変数を空にする。本家が検査することは同じように検査し、あいまいな値は
//! 直さずにエラーにする。

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    io::Read,
    path::Path,
};

use csv::StringRecord;
use encoding_rs::SHIFT_JIS;
use serde::Deserialize;

use crate::{Dataset, Error, Result, Series, ensure};

/// 列名の対応。`geo` が `None` なら全国モデル。
#[derive(Debug, Clone, Default, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Columns {
    pub geo: Option<String>,
    pub time: String,
    pub kpi: String,
    /// KPI が売上そのものか。`false` なら件数など
    #[serde(default)]
    pub kpi_is_revenue: bool,
    pub revenue_per_kpi: Option<String>,
    /// 地域別のモデルでは必須。全国モデルでは使わない
    pub population: Option<String>,
    #[serde(default)]
    pub media: Vec<PaidColumns>,
    #[serde(default)]
    pub rf: Vec<RfColumns>,
    #[serde(default)]
    pub organic_media: Vec<OrganicColumns>,
    #[serde(default)]
    pub organic_rf: Vec<OrganicRfColumns>,
    /// 広告以外の施策。列名がチャネル名になる
    #[serde(default)]
    pub non_media: Vec<String>,
    /// 統制変数
    #[serde(default)]
    pub controls: Vec<String>,
}

/// 有料の広告の1チャネル。`name` はチャネル名で、ほかは列名。
#[derive(Debug, Clone, Default, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PaidColumns {
    pub name: String,
    pub impressions: String,
    pub spend: String,
}

/// リーチとフリークエンシーの1チャネル。
#[derive(Debug, Clone, Default, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RfColumns {
    pub name: String,
    pub reach: String,
    pub frequency: String,
    pub spend: String,
}

/// オーガニックの広告の1チャネル。
#[derive(Debug, Clone, Default, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OrganicColumns {
    pub name: String,
    pub impressions: String,
}

/// オーガニックのリーチとフリークエンシーの1チャネル。
#[derive(Debug, Clone, Default, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OrganicRfColumns {
    pub name: String,
    pub reach: String,
    pub frequency: String,
}

/// グレゴリオ暦の日付の通し番号。`YYYY-MM-DD` でないか、ない日付なら `None`。
pub(crate) fn day_number(date: &str) -> Option<i64> {
    let b = date.as_bytes();
    let shaped = b.len() == 10
        && b.iter()
            .enumerate()
            .all(|(i, c)| if i == 4 || i == 7 { *c == b'-' } else { c.is_ascii_digit() });
    if !shaped {
        return None;
    }
    let number = |from: usize, to: usize| date[from..to].parse::<i64>().ok();
    let (y, m, d) = (number(0, 4)?, number(5, 7)?, number(8, 10)?);
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = match m {
        2 => 28 + i64::from(leap),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    if !(1..=days).contains(&d) {
        return None;
    }
    // 3月始まりにすると、うるう日が年の最後になる
    let (y, m) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    Some(365 * y + y / 4 - y / 100 + y / 400 + (153 * m + 2) / 5 + d)
}

/// Excel が保存する `YYYY/M/D` を `YYYY-MM-DD` にする。ほかの形はそのまま返す
fn iso_date(date: &str) -> String {
    match *date.split('/').collect::<Vec<_>>() {
        [y, m, d] => format!("{y}-{m:0>2}-{d:0>2}"),
        _ => date.to_owned(),
    }
}

/// UTF-8 でなければ、日本語版 Excel の Shift-JIS として読む。戻り値の `bool` は Shift-JIS か
fn decode(bytes: &[u8]) -> Result<(Cow<'_, str>, bool)> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok((text.into(), false)),
        Err(e) => {
            let text = SHIFT_JIS.decode_without_bom_handling_and_without_replacement(bytes);
            let text = text.ok_or_else(|| {
                let valid = &bytes[..e.valid_up_to()];
                let line = 1 + valid.iter().filter(|b| **b == b'\n').count();
                Error(format!(
                    "{line} 行目が UTF-8 でも Shift-JIS でもありません。UTF-8 で保存し直してください"
                ))
            })?;
            Ok((text, true))
        }
    }
}

/// 本家(natsort)と同じく、数字の並びは数として比べるためのキー
fn natural_key(name: &str) -> Vec<(String, usize, String)> {
    let mut key = Vec::new();
    let mut rest = name;
    while !rest.is_empty() {
        let at = rest.find(|c: char| c.is_ascii_digit()).unwrap_or(rest.len());
        let (text, tail) = rest.split_at(at);
        let end = tail.find(|c: char| !c.is_ascii_digit()).unwrap_or(tail.len());
        let (digits, next) = tail.split_at(end);
        let digits = digits.trim_start_matches('0');
        key.push((text.to_owned(), digits.len(), digits.to_owned()));
        rest = next;
    }
    key
}

struct Row {
    line: usize,
    fields: StringRecord,
}

/// 見出しと、空でない行
fn records(text: &str) -> Result<(StringRecord, Vec<Row>)> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .trim(csv::Trim::All)
        // 引用符が閉じていないと、この目印の行が値に飲み込まれる
        .from_reader(text.as_bytes().chain(&b"\n\x01"[..]));
    let mut closed = false;
    // csv の行番号は、直前の空行を数えそこねるので、位置から数える
    let (mut seen, mut line) = (0, 1);
    let mut header: Option<StringRecord> = None;
    let mut rows = Vec::new();
    for record in reader.records() {
        let fields = record.map_err(|e| Error(format!("CSV を読めません: {e}")))?;
        let mut start = fields.position().map_or(seen, |p| p.byte() as usize);
        while matches!(text.as_bytes().get(start), Some(b'\r' | b'\n')) {
            start += 1;
        }
        if start >= text.len() && fields.iter().eq(["\u{1}"]) {
            closed = true;
            continue;
        }
        line += text.as_bytes()[seen..start].iter().filter(|b| **b == b'\n').count();
        seen = start;
        if fields.iter().all(str::is_empty) {
            continue;
        }
        match &header {
            None => header = Some(fields),
            Some(header) => {
                ensure(fields.len() == header.len(), || {
                    format!(
                        "{line} 行目の列の数が {} です(見出しは {})。\
                         値の中のカンマや、引用符の閉じ忘れを確かめてください",
                        fields.len(),
                        header.len()
                    )
                })?;
                rows.push(Row { line, fields });
            }
        }
    }
    ensure(closed, || format!("{line} 行目から、引用符が閉じていません"))?;
    let header = header.ok_or_else(|| Error("CSV が空です".into()))?;
    ensure(!rows.is_empty(), || "CSV にデータの行がありません".into())?;
    Ok((header, rows))
}

/// CSV の見出しと、先頭の数行。列の対応を決めるために見る。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Preview {
    pub columns: Vec<String>,
    /// データの行の数
    pub n_rows: usize,
    /// 先頭の行。多くても3行
    pub rows: Vec<Vec<String>>,
}

impl Preview {
    pub fn read_csv(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = read_bytes(path.as_ref())?;
        let (header, rows) = records(&decode(&bytes)?.0)?;
        let texts = |record: &StringRecord| record.iter().map(str::to_owned).collect();
        Ok(Self {
            columns: texts(&header),
            n_rows: rows.len(),
            rows: rows.iter().take(3).map(|row| texts(&row.fields)).collect(),
        })
    }
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| Error(format!("{} を読めません: {e}", path.display())))
}

/// 列名と、その位置
#[derive(Clone)]
struct Column<'a> {
    name: &'a str,
    at: usize,
}

struct Table<'a> {
    rows: &'a [Row],
    geo: Option<Column<'a>>,
    time: Column<'a>,
    /// `[地域][時間]` の行の番号
    grid: Vec<usize>,
    n_dates: usize,
}

impl Table<'_> {
    fn place(&self, row: &Row) -> String {
        let date = &row.fields[self.time.at];
        match &self.geo {
            Some(g) => format!("{} 行目(地域 {}、日付 {date})", row.line, &row.fields[g.at]),
            None => format!("{} 行目(日付 {date})", row.line),
        }
    }

    /// 空なら `None`
    fn value(&self, row: &Row, column: &Column, negative: bool) -> Result<Option<f64>> {
        let text = &row.fields[column.at];
        if text.is_empty() {
            return Ok(None);
        }
        let fail =
            |why: &str| Error(format!("{}の列「{}」{why}: {text}", self.place(row), column.name));
        let value = text.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
            fail(if text.contains(',') {
                "が数ではありません(桁区切りのカンマは使えません)"
            } else {
                "が数ではありません"
            })
        })?;
        if !negative && value < 0.0 {
            return Err(fail("が負です"));
        }
        Ok(Some(value))
    }

    /// `first` 番目以降の日付の値を、`[地域][時間][列]` にする。欠けた値はエラー
    fn read(&self, columns: &[Column], first: usize, negative: bool) -> Result<Vec<f64>> {
        let mut out = Vec::new();
        for rows in self.grid.chunks_exact(self.n_dates) {
            for &r in &rows[first..] {
                for column in columns {
                    let row = &self.rows[r];
                    out.push(self.value(row, column, negative)?.ok_or_else(|| {
                        Error(format!("{}の列「{}」が空です", self.place(row), column.name))
                    })?);
                }
            }
        }
        Ok(out)
    }
}

/// 日付の間隔が、本家が認める形か。全部同じか、月、四半期、年の幅に収まる
fn check_spacing(dates: &[(i64, &str)]) -> Result<()> {
    let steps: Vec<i64> = dates.windows(2).map(|w| w[1].0 - w[0].0).collect();
    let within = |low, high| steps.iter().all(|s| (low..=high).contains(s));
    let Some(&first) = steps.first() else { return Ok(()) };
    if within(first, first) || within(28, 31) || within(90, 92) || within(365, 366) {
        return Ok(());
    }
    // いちばん多い間隔を、ふだんの間隔として示す
    let usual = steps.iter().max_by_key(|a| steps.iter().filter(|b| b == a).count());
    let usual = *usual.expect("間隔がある");
    let i = steps.iter().position(|s| *s != usual).unwrap_or(0);
    Err(Error(format!(
        "日付が等間隔ではありません。{} と {} の間は {} 日です(ほかは主に {usual} 日)",
        dates[i].1,
        dates[i + 1].1,
        steps[i]
    )))
}

fn unique<'a>(names: impl Iterator<Item = &'a str>, what: &str) -> Result<()> {
    let mut seen = HashSet::new();
    for name in names {
        ensure(!name.is_empty(), || format!("{what}に、空の名前があります"))?;
        ensure(seen.insert(name), || format!("{what}「{name}」が重複しています"))?;
    }
    Ok(())
}

impl Dataset {
    /// CSV のファイルを読む。
    pub fn read_csv(path: impl AsRef<Path>, columns: &Columns) -> Result<Self> {
        Self::parse_csv(&read_bytes(path.as_ref())?, columns)
    }

    /// CSV の中身を読む。
    pub fn parse_csv(bytes: &[u8], columns: &Columns) -> Result<Self> {
        let c = columns;
        let (text, shift_jis) = decode(bytes)?;
        let (header, rows) = records(&text)?;
        let column = |name: &str| -> Result<Column> {
            let mut found = header.iter().enumerate().filter(|(_, h)| *h == name);
            let Some((at, name)) = found.next() else {
                let all: Vec<&str> = header.iter().collect();
                return Err(Error(format!(
                    "列「{name}」がありません。CSV の列: {}",
                    all.join(", ")
                )));
            };
            ensure(found.next().is_none(), || format!("見出しに、列「{name}」が2つあります"))?;
            Ok(Column { name, at })
        };
        let many = |names: &mut dyn Iterator<Item = &String>| -> Result<Vec<Column>> {
            names.map(|n| column(n)).collect()
        };

        let channels = (c.media.iter().map(|m| &m.name))
            .chain(c.rf.iter().map(|m| &m.name))
            .chain(c.organic_media.iter().map(|m| &m.name))
            .chain(c.organic_rf.iter().map(|m| &m.name))
            .chain(&c.non_media);
        unique(channels.map(String::as_str), "チャネル名")?;
        unique(c.controls.iter().map(String::as_str), "統制変数")?;

        let geo = c.geo.as_deref().map(column).transpose()?;
        let time = column(&c.time)?;

        // 地域と日付を集める
        let mut keys = Vec::with_capacity(rows.len());
        let (mut geos, mut dates) = (Vec::new(), Vec::new());
        let iso: Vec<String> = rows.iter().map(|row| iso_date(&row.fields[time.at])).collect();
        for (row, iso) in rows.iter().zip(&iso) {
            let geo_name = geo.as_ref().map_or("national_geo", |g| &row.fields[g.at]);
            ensure(!geo_name.is_empty(), || format!("{} 行目の地域が空です", row.line))?;
            let date = &row.fields[time.at];
            let day = day_number(iso).ok_or_else(|| {
                Error(format!(
                    "{} 行目の列「{}」の日付は YYYY-MM-DD か YYYY/M/D の形にしてください: {date}",
                    row.line, time.name
                ))
            })?;
            keys.push((geo_name, day));
            geos.push(geo_name);
            dates.push((day, iso.as_str()));
        }
        geos.sort_by_cached_key(|g| (natural_key(g), *g));
        geos.dedup();
        dates.sort_unstable();
        dates.dedup();
        check_spacing(&dates)?;

        let (n_geos, n_dates) = (geos.len(), dates.len());
        let mut at = HashMap::with_capacity(rows.len());
        for (r, key) in keys.iter().enumerate() {
            if let Some(other) = at.insert(*key, r) {
                let date = &rows[r].fields[time.at];
                let place = if geo.is_some() {
                    format!("地域 {}、日付 {date}", key.0)
                } else {
                    format!("日付 {date}。地域の列があるなら指定してください")
                };
                return Err(Error(format!(
                    "{} 行目と {} 行目が重複しています({place})",
                    rows[other].line, rows[r].line
                )));
            }
        }
        // `[地域][日付]` の順の行の番号。欠けがあればそこで止まるので、大きくなりすぎない
        let mut grid = Vec::with_capacity(rows.len());
        for &geo_name in &geos {
            for &(day, date) in &dates {
                grid.push(*at.get(&(geo_name, day)).ok_or_else(|| {
                    Error(format!(
                        "地域 {geo_name} に、日付 {date} の行がありません(ほかの地域にはあります)"
                    ))
                })?);
            }
        }
        let table = Table { rows: &rows, geo: geo.clone(), time, grid, n_dates };

        // KPI の期間は、どこかの地域に KPI がある最初の日付から
        let kpi = column(&c.kpi)?;
        let has_kpi = |d: usize| {
            (0..n_geos).any(|g| !rows[table.grid[g * n_dates + d]].fields[kpi.at].is_empty())
        };
        let first = (0..n_dates)
            .find(|&d| has_kpi(d))
            .ok_or_else(|| Error(format!("列「{}」がすべて空です", kpi.name)))?;

        let revenue = match &c.revenue_per_kpi {
            Some(name) if !c.kpi_is_revenue => Some(column(name)?),
            _ => None,
        };
        let spend = many(&mut c.media.iter().map(|m| &m.spend))?;
        let rf_spend = many(&mut c.rf.iter().map(|m| &m.spend))?;
        let non_media = many(&mut c.non_media.iter())?;
        let controls = many(&mut c.controls.iter())?;

        // KPI より前の行は、広告量のほかは空
        let outside: Vec<&Column> = (revenue.iter())
            .chain(&spend)
            .chain(&rf_spend)
            .chain(&non_media)
            .chain(&controls)
            .collect();
        for geo_rows in table.grid.chunks_exact(n_dates) {
            for &r in &geo_rows[..first] {
                if let Some(c) = outside.iter().find(|c| !rows[r].fields[c.at].is_empty()) {
                    return Err(Error(format!(
                        "{}の列「{}」に値がありますが、KPI の列「{}」が空です。\
                         KPI より前の広告だけの期間は、広告量のほかを空にしてください",
                        table.place(&rows[r]),
                        c.name,
                        kpi.name
                    )));
                }
            }
        }

        let ads = |columns: Vec<Column>| table.read(&columns, 0, false);
        let paid = |columns: &[Column]| table.read(columns, first, false);
        let names = |names: Vec<&String>| names.into_iter().cloned().collect();
        let mut out = Self {
            geos: geos.iter().map(|g| (*g).to_owned()).collect(),
            dates: dates.iter().map(|d| d.1.to_owned()).collect(),
            n_times: n_dates - first,
            kpi: table.read(std::slice::from_ref(&kpi), first, false)?,
            kpi_is_revenue: c.kpi_is_revenue,
            revenue_per_kpi: match &revenue {
                Some(r) => Some(table.read(std::slice::from_ref(r), first, false)?),
                None => None,
            },
            population: vec![1.0; n_geos],
            media: Series {
                names: names(c.media.iter().map(|m| &m.name).collect()),
                values: ads(many(&mut c.media.iter().map(|m| &m.impressions))?)?,
                spend: paid(&spend)?,
                ..Series::default()
            },
            rf: Series {
                names: names(c.rf.iter().map(|m| &m.name).collect()),
                values: ads(many(&mut c.rf.iter().map(|m| &m.reach))?)?,
                frequency: ads(many(&mut c.rf.iter().map(|m| &m.frequency))?)?,
                spend: paid(&rf_spend)?,
            },
            organic_media: Series {
                names: names(c.organic_media.iter().map(|m| &m.name).collect()),
                values: ads(many(&mut c.organic_media.iter().map(|m| &m.impressions))?)?,
                ..Series::default()
            },
            organic_rf: Series {
                names: names(c.organic_rf.iter().map(|m| &m.name).collect()),
                values: ads(many(&mut c.organic_rf.iter().map(|m| &m.reach))?)?,
                frequency: ads(many(&mut c.organic_rf.iter().map(|m| &m.frequency))?)?,
                ..Series::default()
            },
            non_media: Series {
                names: c.non_media.clone(),
                values: table.read(&non_media, first, true)?,
                ..Series::default()
            },
            controls: Series {
                names: c.controls.clone(),
                values: table.read(&controls, first, true)?,
                ..Series::default()
            },
            warnings: Vec::new(),
        };

        if shift_jis {
            out.warnings.push(
                "文字コードを Shift-JIS として読みました。名前が文字化けしていないか確かめてください"
                    .into(),
            );
        }
        // 全国モデルの人口は、本家と同じく 1 にする
        if n_geos > 1 {
            let name = c.population.as_deref();
            let name =
                name.ok_or_else(|| Error("地域別のモデルには、人口の列を指定してください".into()))?;
            let population = column(name)?;
            for (g, geo_rows) in table.grid.chunks_exact(n_dates).enumerate() {
                let mut found: Option<(f64, usize)> = None;
                for &r in geo_rows {
                    let Some(v) = table.value(&rows[r], &population, false)? else { continue };
                    ensure(v > 0.0, || {
                        format!(
                            "{}の列「{name}」の人口は、正の値にしてください",
                            table.place(&rows[r])
                        )
                    })?;
                    if let Some((other, line)) = found {
                        ensure(v == other, || {
                            format!(
                                "{}の列「{name}」の人口 {v} が、{line} 行目の {other} と違います",
                                table.place(&rows[r])
                            )
                        })?;
                    }
                    found = Some((v, rows[r].line));
                }
                out.population[g] =
                    found.ok_or_else(|| Error(format!("地域 {} の人口がありません", geos[g])))?.0;
            }
        } else if c.population.is_some() {
            out.warnings.push("全国モデルなので、人口の列は使いません".into());
        }
        if c.kpi_is_revenue && c.revenue_per_kpi.is_some() {
            out.warnings.push("KPI が売上なので、KPI 1件あたりの売上の列は使いません".into());
        }
        for s in [&out.rf, &out.organic_rf] {
            for (m, name) in s.names.iter().enumerate() {
                let pairs = s.values.iter().zip(&s.frequency).skip(m).step_by(s.names.len());
                let n = pairs.filter(|(r, f)| **r > 0.0 && **f < 1.0 - 1e-6).count();
                if n > 0 {
                    out.warnings.push(format!(
                        "「{name}」は、リーチがあるのにフリークエンシーが 1 未満の所が {n} か所あります"
                    ));
                }
            }
        }
        Ok(out)
    }
}

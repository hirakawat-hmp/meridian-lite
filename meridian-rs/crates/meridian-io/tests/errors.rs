//! 壊れた CSV と、使えない名前。分岐ごとに1つ。

use meridian_core::Spec;
use meridian_io::{Columns, Dataset, PaidColumns, funnel_links, per_channel};

const GOOD: &str = "geo,date,kpi,pop,x,cost,c
A,2024-01-01,,100,5,,
A,2024-01-08,10,100,6,1,0.5
A,2024-01-15,12,100,7,2,0.1
B,2024-01-01,,200,8,,
B,2024-01-08,20,200,9,3,0.9
B,2024-01-15,25,200,4,4,0.3
";

fn columns() -> Columns {
    Columns {
        geo: Some("geo".into()),
        time: "date".into(),
        kpi: "kpi".into(),
        population: Some("pop".into()),
        media: vec![PaidColumns {
            name: "tv".into(),
            impressions: "x".into(),
            spend: "cost".into(),
        }],
        controls: vec!["c".into()],
        ..Columns::default()
    }
}

fn message(csv: impl AsRef<[u8]>, columns: &Columns) -> String {
    Dataset::parse_csv(csv.as_ref(), columns).unwrap_err().to_string()
}

/// `GOOD` の一部を置き換えたときのエラーに、`parts` がすべて含まれる
fn fails(from: &str, to: &str, parts: &[&str]) {
    assert!(GOOD.contains(from), "{from}");
    let got = message(GOOD.replacen(from, to, 1), &columns());
    assert!(parts.iter().all(|p| got.contains(p)), "{got}");
}

#[test]
fn accepts_bom_quotes_blank_lines_and_crlf() {
    let plain = Dataset::parse_csv(GOOD.as_bytes(), &columns()).unwrap();
    assert_eq!((plain.n_times, plain.dates.len()), (2, 3));
    assert_eq!(plain.media.values, [5.0, 6.0, 7.0, 8.0, 9.0, 4.0]);
    let messy = format!(
        "\u{feff}\n{}\n,,,,,,\n\n",
        GOOD.replace("A,2024-01-08,10", "\"A\",2024-01-08,\"10\"")
    )
    .replace('\n', "\r\n");
    assert_eq!(Dataset::parse_csv(messy.as_bytes(), &columns()).unwrap(), plain);
}

#[test]
fn accepts_what_japanese_excel_saves() {
    let plain = Dataset::parse_csv(GOOD.as_bytes(), &columns()).unwrap();
    // 「東」は Shift-JIS で 93 8C。日付は 2024/1/8 の形になる
    let bytes: Vec<u8> = GOOD
        .replace("2024-01-0", "2024/1/")
        .replace("2024-01-", "2024/1/")
        .lines()
        .flat_map(|line| match line.strip_prefix('A') {
            Some(rest) => [b"\x93\x8c", rest.as_bytes(), b"\r\n"].concat(),
            None => [line.as_bytes(), b"\r\n"].concat(),
        })
        .collect();
    let excel = Dataset::parse_csv(&bytes, &columns()).unwrap();
    assert_eq!((&excel.geos[1][..], &excel.dates), ("東", &plain.dates));
    // 地域の順が入れ替わるほかは同じ
    assert_eq!(excel.media.values, [8.0, 9.0, 4.0, 5.0, 6.0, 7.0]);
    assert!(excel.warnings[0].contains("Shift-JIS"));
}

#[test]
fn names_the_line_and_column() {
    fails("10,100,6,1", ",100,6,1", &["3 行目", "地域 A", "2024-01-08", "列「kpi」が空です"]);
    fails("12,100,7,2,0.1", "12,100,7,,0.1", &["4 行目", "cost", "空です"]);
    fails("12,100", "abc,100", &["4 行目", "列「kpi」が数ではありません: abc"]);
    fails("12,100", "\"1,200\",100", &["4 行目", "桁区切り"]);
    fails("12,100", "1,200,100", &["4 行目", "列の数が 8"]);
    fails("12,100", "inf,100", &["数ではありません"]);
    fails("100,7,2", "100,-7,2", &["4 行目", "列「x」が負です"]);
    // 空行があっても、行番号はファイルの行
    fails("A,2024-01-15,12", "\n\nA,2024-01-15,abc", &["6 行目"]);
    fails("2024-01-15,12", "1/15/2024,12", &["4 行目", "YYYY-MM-DD"]);
    fails("2024-01-15,12", "2024/1/8,12", &["3 行目と 4 行目", "重複"]);
    fails("2024-01-15,12", "2024-02-30,12", &["YYYY-MM-DD"]);
    fails("2024-01-15,12", "2024-01-08,12", &["3 行目と 4 行目", "重複", "地域 A"]);
    fails("B,2024-01-15,25,200,4,4,0.3\n", "", &["地域 B", "2024-01-15", "ありません"]);
    fails("B,2024-01-15", ",2024-01-15", &["7 行目の地域が空"]);
    fails("12,100", "12,101", &["4 行目", "人口", "100"]);
    fails("12,100", "12,0", &["人口は、正の値"]);
    fails("geo,date,kpi", "geo,date,kpi2", &["列「kpi」がありません", "kpi2"]);
    fails("pop,x,cost", "c,x,cost", &["列「c」が2つあります"]);
    fails(",,100,5,,", ",,100,5,1,", &["2 行目", "cost", "広告量のほかを空"]);
}

#[test]
fn rejects_the_rest() {
    let columns = columns();
    assert!(message("", &columns).contains("空です"));
    assert!(message("geo,date\n", &columns).contains("データの行がありません"));
    let unknown = [GOOD.as_bytes(), b"\xff,"].concat();
    assert!(message(unknown, &columns).contains("8 行目が UTF-8 でも"));
    // 使わない最後の列でも、引用符の閉じ忘れで行が消えないようにする
    let unclosed = "geo,date,note\nA,2024-01-01,\"x\nA,2024-01-08,y\n";
    assert!(message(unclosed, &columns).contains("2 行目から、引用符が閉じていません"));
    let uneven = GOOD.replace("2024-01-15", "2024-01-16");
    assert!(message(uneven, &columns).contains("等間隔"));
    let no_kpi = "geo,date,kpi,pop,x,cost,c\nA,2024-01-01,,1,5,,\n";
    assert!(message(no_kpi, &columns).contains("すべて空"));
    let no_population =
        "geo,date,kpi,pop,x,cost,c\nA,2024-01-01,1,,5,1,1\nB,2024-01-01,1,2,5,1,1\n";
    assert!(message(no_population, &columns).contains("地域 A の人口がありません"));
    let without = Columns { population: None, ..columns.clone() };
    assert!(message(GOOD, &without).contains("人口の列"));
    // 地域の列を指定し忘れると、重複になる
    let national = Columns { geo: None, ..columns.clone() };
    assert!(message(GOOD, &national).contains("地域の列があるなら"));
    let mut twice = columns.clone();
    twice.non_media = vec!["tv".into()];
    assert!(message(GOOD, &twice).contains("チャネル名「tv」が重複"));
    twice.non_media.clear();
    twice.controls = vec!["c".into(), "c".into()];
    assert!(message(GOOD, &twice).contains("統制変数「c」が重複"));
    let missing = Dataset::read_csv("ない.csv", &columns).unwrap_err().to_string();
    assert!(missing.contains("ない.csv を読めません"));
}

#[test]
fn explains_names() {
    let data = Dataset::parse_csv(GOOD.as_bytes(), &columns()).unwrap();
    // 前処理のエラーは、番号でなく名前で言う
    let zero = GOOD.replace(",6,1,", ",0,1,").replace(",7,2,", ",0,2,");
    let zero = zero.replace(",5,,", ",0,,").replace(",8,,", ",0,,").replace(",9,3,", ",0,3,");
    let zero = zero.replace(",4,4,", ",0,4,");
    let zero = Dataset::parse_csv(zero.as_bytes(), &columns()).unwrap();
    let got = zero.prepare(&Spec::default()).unwrap_err().to_string();
    assert!(got.contains("media の「tv」"), "{got}");

    assert_eq!(data.geo_indices(&["B"]).unwrap(), [1]);
    assert!(data.geo_indices(&["C"]).is_err());
    assert_eq!(data.times_between("2024-01-09", "2024-12-31").unwrap(), [1]);
    assert!(data.times_between("2024-01-01", "2024-01-07").is_err());
    assert!(data.times_between("2024/01/01", "2024-01-07").is_err());
    assert_eq!(per_channel(&["a", "b"], 0, &[("b", 1)]).unwrap(), [0, 1]);
    assert!(per_channel(&["a"], 0, &[("z", 1)]).is_err());
    assert!(per_channel(&["a"], 0, &[("a", 1), ("a", 2)]).is_err());

    let link =
        |second: &Dataset, name: &str| funnel_links(&data, second, name).unwrap_err().to_string();
    assert!(link(&data, "search").contains("オーガニックの広告に「search」がありません"));
    let mut other = data.clone();
    other.organic_media.names = vec!["search".into()];
    other.media.names = vec!["radio".into()];
    assert!(link(&other, "search").contains("1段目の「tv」"));
    other.geos[1] = "C".into();
    assert!(link(&other, "search").contains("地域が違います"));
    other = data.clone();
    other.dates[2] = "2024-01-22".into();
    assert!(link(&other, "search").contains("KPI の期間の日付"));
    other = data.clone();
    other.dates[0] = "2023-12-31".into();
    assert!(link(&other, "search").contains("広告の期間の日付"));
}

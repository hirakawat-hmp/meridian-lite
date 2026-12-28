//! CSV からレポートまでを、利用者と同じようにコマンドで動かす。

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// 付属の CSV の、先頭の5地域と40週
fn small() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../golden/data/geo_media.csv");
    let text = fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let mut out = vec![lines.next().unwrap()];
    out.extend(lines.collect::<Vec<_>>().chunks(156).take(5).flat_map(|geo| &geo[..40]));
    out.join("\n")
}

/// テストごとの空のフォルダー
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("meridian-cli-{}-{name}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str]) -> Result<String, String> {
        run(&self.0, args)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(folder: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_meridian-lite"))
        .args(args)
        .current_dir(folder)
        .output()
        .unwrap();
    if out.status.success() {
        Ok(String::from_utf8(out.stdout).unwrap())
    } else {
        Err(String::from_utf8(out.stderr).unwrap())
    }
}

fn contains(text: &str, parts: &[&str]) {
    for part in parts {
        assert!(text.contains(part), "「{part}」がない:\n{text}");
    }
}

#[test]
fn csv_to_reports() {
    let f = Folder::new("all");
    // Excel で直した CSV と、空白のある日本語の名前でも動く
    f.write("売上 データ.csv", &small().replace("Channel0", "テレビ"));
    f.run(&["init", "売上 データ.csv", "s.toml"]).unwrap();
    let template = f.read("s.toml");
    contains(
        &template,
        &[
            r#"csv = "売上 データ.csv""#,
            r#"geo = "geo""#,
            r#"kpi = "conversions""#,
            r#"{ name = "テレビ", impressions = "テレビ_impression", spend = "テレビ_spend" }"#,
            r#"使わない): "competitor_activity_score_control", "sentiment_score_control""#,
        ],
    );
    let settings = template
        .replace("\ncontrols = []", "\ncontrols = [\"sentiment_score_control\"]")
        .replace("scaled_controls = []", "scaled_controls = [\"sentiment_score_control\"]")
        .replace("adapt = 1000", "adapt = 100")
        .replace("burnin = 500", "burnin = 20")
        .replace("keep = 1000", "keep = 30");
    f.write("s.toml", &settings);

    // 設定ファイルと違う場所から動かしても、CSV が見つかる
    let folder = f.0.to_str().unwrap();
    let elsewhere = std::env::temp_dir();
    let path = |name: &str| format!("{folder}/{name}");
    let fitted = run(&elsewhere, &["fit", &path("s.toml"), &path("m")]).unwrap();
    contains(&fitted, &["収束の目安: 最大の R-hat"]);

    let report = f.run(&["report", "m", "r.html", "--kpi-name", "申込数"]).unwrap();
    contains(
        &report,
        &["収束の目安", "当てはまり", "テレビ", "Channel3", "ROI の 90% 区間", "r.html"],
    );
    contains(&f.read("r.html"), &["<!doctype html>", "テレビ"]);

    let args = ["--from", "2021-03-01", "--to", "2021-06-30", "--budget", "1000000"];
    let best = f.run(&[&["optimize", "m", "o.html"][..], &args].concat()).unwrap();
    contains(&best, &["期間: 2021-03-01 〜 2021-06-28(18 期間)", "ROI(案)", "合計", "o.html"]);
    contains(&f.read("o.html"), &["<!doctype html>", "テレビ"]);

    // 前からあるファイルは、どのコマンドも上書きしない
    let before = f.read("s.toml");
    for args in [
        ["init", "売上 データ.csv", "s.toml"],
        ["fit", "s.toml", "m"],
        ["report", "m", "r.html"],
        ["optimize", "m", "s.toml"],
    ] {
        contains(&f.run(&args).unwrap_err(), &["もうあります"]);
    }
    assert_eq!(f.read("s.toml"), before);
}

#[test]
fn guesses_columns() {
    let f = Folder::new("guess");
    f.write("a.csv", "Date,売上,TV_Impressions,TV_Spend,v_reach,v_frequency,v_spend,o_reach,o_frequency,x_impression\n2024-01-01,1,1,1,1,1,1,1,1,1\n");
    f.run(&["init", "a.csv", "a.toml"]).unwrap();
    contains(
        &f.read("a.toml"),
        &[
            "# geo = \"\"",
            "time = \"Date\"",
            "kpi = \"\"  # ← 列名を書く",
            r#"{ name = "TV", impressions = "TV_Impressions", spend = "TV_Spend" }"#,
            r#"{ name = "v", reach = "v_reach", frequency = "v_frequency", spend = "v_spend" }"#,
            r#"{ name = "o", reach = "o_reach", frequency = "o_frequency" }"#,
            r#"使わない): "売上", "x_impression""#,
        ],
    );
    contains(&f.run(&["fit", "a.toml", "m"]).unwrap_err(), &["kpi と time に、列名を"]);
}

#[test]
fn explains_mistakes() {
    let f = Folder::new("mistakes");
    f.write("a.csv", &small());
    f.run(&["init", "a.csv", "a.toml"]).unwrap();
    let fails = |args: &[&str], part: &str| contains(&f.run(args).unwrap_err(), &[part]);
    fails(&["推定"], "「推定」というコマンドはありません");
    fails(&["fit", "a.toml"], "使い方: meridian-lite fit <設定.toml> <モデル>");
    fails(&["fit", "a.toml", "ない/m"], "フォルダー ない がありません");
    fails(&["report", "a.csv"], "モデルのファイルではありません");
    fails(&["report", "m", "--budget", "1"], "--budget というオプションは");
    fails(&["optimize", "m", "--budget", "1,000"], "桁区切りは使えません");
    fails(&["optimize", "m", "--budget", "1", "--target-roi", "2"], "どれか1つ");
    fails(&["optimize", "m", "--budget"], "値がありません");
    fails(&["optimize", "m", "--to", "a", "--to", "b"], "2回指定");

    let template = f.read("a.toml");
    for (from, to, part) in [
        // 知らない設定は、読み飛ばさずに止める
        ("max_lag = 8", "roi_prior = 8", "roi_prior"),
        ("chains = 4", "chains = 0", "1 以上"),
        ("scaled_controls = []", "scaled_controls = [\"gqv\"]", "「gqv」という名前はありません"),
        ("kpi = \"conversions\"", "kpi = \"cv\"", "列「cv」がありません"),
    ] {
        f.write("b.toml", &template.replace(from, to));
        fails(&["fit", "b.toml", "m"], part);
        assert!(!f.0.join("m").exists());
    }
}

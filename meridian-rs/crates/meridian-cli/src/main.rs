//! CSV から推定、分析、予算最適化、レポートまでを動かすコマンド。計算と判定は `meridian-core` がする。

use std::{
    error::Error,
    fs::File,
    io::{ErrorKind, Write},
    path::Path,
    process::ExitCode,
    sync::atomic::Ordering::Relaxed,
    thread,
    time::{Duration, Instant},
};

use meridian_core::{Analysis, Monitor, OptimizeOptions, Rhat, Scenario, Selection, sample};
use meridian_io::{Dataset, FittedModel, csv_header};
use meridian_report::{optimization_report, results_report};

mod args;
mod settings;
mod text;

use args::Args;
use settings::Settings;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const HELP: &str = "\
CSV から、MMM の推定、分析、予算最適化、レポートまでを動かす。データは外に送らない。

使い方:
  meridian-lite init <CSV> <設定.toml>         CSV の列名から、設定ファイルのひな形を作る
  meridian-lite fit <設定.toml> <モデル>       推定して、モデルを保存する
  meridian-lite report <モデル> [HTML]         当てはまり、貢献、ROI を出す
  meridian-lite optimize <モデル> [HTML]       予算の配分案を出す

HTML を付けると、図の入ったレポートも書き出す。前からあるファイルは上書きしない。

report と optimize のオプション:
  --from <日付>、--to <日付>    見る期間(YYYY-MM-DD、両端を含む)。省くと全期間
  --kpi-name <名前>             レポートでの KPI の呼び名(「申込数」など)
  --currency <記号>             レポートでの通貨の記号。省くと ¥

optimize のオプション(上の3つは、どれか1つだけ):
  --budget <金額>               期間の合計の予算。省くと実績の合計
  --target-roi <値>             全体の ROI がこの値を保つ限り、費用を増やす
  --target-mroi <値>            限界 ROI がこの値以上の間だけ、費用を増やす
  --max-decrease <割合>         各チャネルの費用を減らせる割合。0.3 なら 30%
  --max-increase <割合>         各チャネルの費用を増やせる割合
                                どちらも、省くと予算固定で 0.3、目標ありで 1
";

const VIEW: [&str; 4] = ["--from", "--to", "--kpi-name", "--currency"];
const OPTIMIZE: [&str; 5] =
    ["--budget", "--target-roi", "--target-mroi", "--max-decrease", "--max-increase"];

fn main() -> ExitCode {
    let result = run().and_then(|text| match std::io::stdout().write_all(text.as_bytes()) {
        // `| head` のように、読む側が先に閉じた
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        written => Ok(written?),
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("エラー: {e}");
            ExitCode::FAILURE
        }
    }
}

/// 戻り値は、標準出力に出す文字
fn run() -> Result<String> {
    let mut args = std::env::args_os().skip(1);
    let command = args.next().unwrap_or_else(|| "help".into());
    match command.to_str() {
        Some("init") => init(&Args::parse(args, &[])?),
        Some("fit") => fit(&Args::parse(args, &[])?),
        Some("report") => report(&Args::parse(args, &VIEW)?),
        Some("optimize") => optimize(&Args::parse(args, &[&VIEW[..], &OPTIMIZE].concat())?),
        Some("help" | "--help" | "-h") => Ok(HELP.into()),
        Some("--version" | "-V") => {
            Ok(concat!("meridian-lite ", env!("CARGO_PKG_VERSION"), "\n").into())
        }
        _ => Err(format!(
            "「{}」というコマンドはありません。使い方は meridian-lite help",
            command.display()
        )
        .into()),
    }
}

/// 時間のかかる計算の前に、保存先を確かめる
fn check_new(path: &Path) -> Result<()> {
    if path.try_exists()? {
        return Err(format!("{} は、もうあります。別の名前にしてください", path.display()).into());
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if !parent.is_dir() {
        return Err(format!("保存先のフォルダー {} がありません", parent.display()).into());
    }
    Ok(())
}

fn write_new(path: &Path, text: &str) -> Result<()> {
    File::create_new(path)
        .and_then(|mut file| file.write_all(text.as_bytes()))
        .map_err(|e| format!("{} に保存できません: {e}", path.display()).into())
}

fn init(args: &Args) -> Result<String> {
    let [csv, out] = args.paths("init <CSV> <設定.toml>")?;
    check_new(out)?;
    write_new(out, &settings::template(csv, out, &csv_header(csv)?)?)?;
    Ok(format!(
        "{0} を作りました。列の役割を確かめて直してから、次を実行してください。\n  \
         meridian-lite fit {0} <モデル>\n",
        out.display()
    ))
}

fn fit(args: &Args) -> Result<String> {
    let [path, out] = args.paths("fit <設定.toml> <モデル>")?;
    check_new(out)?;
    let settings = Settings::read(path)?;
    let data = Dataset::read_csv(&settings.csv, &settings.columns)?;
    data.warnings.iter().for_each(|w| eprintln!("注意: {w}"));
    let (first, last) = ends(&data)?;
    eprintln!(
        "地域 {}、期間 {}({first} 〜 {last})、チャネル: {}",
        data.geos.len(),
        data.n_times,
        data.channels().join("、")
    );
    let spec = settings.model.spec(&data)?;
    let model = data.prepare(&spec)?.model()?;

    let sampling = settings.sampling.settings()?;
    let started = Instant::now();
    let monitor = Monitor::default();
    let total = sampling.n_chains * (sampling.n_adapt + sampling.n_burnin + sampling.n_keep);
    let chains = thread::scope(|scope| {
        let work = scope.spawn(|| sample(&model, &sampling, &monitor));
        let mut shown = 0;
        while !work.is_finished() {
            let tenth = monitor.draws.load(Relaxed) * 10 / total;
            if tenth > shown {
                shown = tenth;
                eprintln!("推定中 {}%({:.0} 秒)", tenth * 10, started.elapsed().as_secs_f64());
            }
            thread::sleep(Duration::from_millis(50));
        }
        work.join().map_err(|_| "推定の途中で、内部のエラーが起きました")
    })??;
    let fitted = FittedModel::new(data, spec, chains)?;
    fitted.save(out)?;
    Ok(format!("{}モデル: {}\n", convergence(&fitted.analysis()?), out.display()))
}

fn ends(data: &Dataset) -> Result<(&str, &str)> {
    match data.times() {
        [first, .., last] => Ok((first, last)),
        [only] => Ok((only, only)),
        [] => Err("期間がありません".into()),
    }
}

/// 収束の確認。結果の前に、必ず出す
fn convergence(analysis: &Analysis) -> String {
    let rhat = analysis.rhat().max();
    let verdict = if rhat < Rhat::LIMIT {
        ""
    } else if rhat >= Rhat::LIMIT {
        "⚠ 収束していません。この結果は使わず、設定の adapt と keep を増やすか、データを見直してください。\n"
    } else {
        "⚠ 収束を確認できません。チェーンを2本以上にして、推定し直してください。\n"
    };
    format!(
        "{verdict}収束の目安: 最大の R-hat {rhat:.3}({} 未満が必要)、発散 {} 回\n",
        Rhat::LIMIT,
        analysis.divergences()
    )
}

/// モデルを読み、選んだ期間で `f` を動かす。`f` は、表と HTML を返す
fn view(
    args: &Args,
    usage: &str,
    f: impl FnOnce(&Dataset, &Analysis, &meridian_report::Settings) -> Result<(String, Option<String>)>,
) -> Result<String> {
    let (model, html) = args.path_and_optional(usage)?;
    html.map_or(Ok(()), check_new)?;
    let fitted = FittedModel::load(model)?;
    let data = fitted.data();
    let (first, last) = ends(data)?;
    let times =
        data.times_between(args.get("--from").unwrap_or(first), args.get("--to").unwrap_or(last))?;
    let default = meridian_report::Settings::default();
    let settings = meridian_report::Settings {
        times: Some(&times),
        kpi_name: args.get("--kpi-name").unwrap_or(default.kpi_name),
        currency: args.get("--currency").unwrap_or(default.currency),
        ..default
    };
    let analysis = fitted.analysis()?;
    let (table, page) = f(data, &analysis, &settings)?;
    let mut out = format!(
        "期間: {} 〜 {}({} 期間)\n{}\n{table}",
        data.times()[times[0]],
        data.times()[times[times.len() - 1]],
        times.len(),
        convergence(&analysis)
    );
    if let (Some(path), Some(page)) = (html, page) {
        write_new(path, &page)?;
        out += &format!("\nレポート: {}\n", path.display());
    }
    Ok(out)
}

fn report(args: &Args) -> Result<String> {
    view(args, "report <モデル> [HTML]", |data, analysis, settings| {
        let table = text::results(data, analysis, settings)?;
        let html = args.has_second_path().then(|| results_report(data, analysis, settings));
        Ok((table, html.transpose()?))
    })
}

fn optimize(args: &Args) -> Result<String> {
    let goals =
        [args.number("--budget")?, args.number("--target-roi")?, args.number("--target-mroi")?];
    let scenario = match goals {
        [budget, None, None] => Scenario::FixedBudget(budget),
        [None, Some(roi), None] => Scenario::TargetRoi(roi),
        [None, None, Some(mroi)] => Scenario::TargetMroi(mroi),
        _ => return Err("--budget、--target-roi、--target-mroi は、どれか1つにしてください".into()),
    };
    let (decrease, increase) = (args.number("--max-decrease")?, args.number("--max-increase")?);
    view(args, "optimize <モデル> [HTML]", |data, analysis, settings| {
        let best = analysis.optimize(&OptimizeOptions {
            scenario,
            selection: Selection { times: settings.times, ..Selection::default() },
            spend_constraint_lower: decrease.as_slice(),
            spend_constraint_upper: increase.as_slice(),
            ..OptimizeOptions::default()
        })?;
        let html =
            args.has_second_path().then(|| optimization_report(data, analysis, &best, settings));
        Ok((text::optimization(data, &best, settings), html.transpose()?))
    })
}

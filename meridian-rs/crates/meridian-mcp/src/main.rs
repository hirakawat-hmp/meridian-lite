//! ローカル MCP サーバー。標準入出力で話し、計算は `meridian-core` がする。
//!
//! 標準出力は MCP の通信に使うので、ほかのものを書かない。

use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use meridian_core::{Analysis, OptimizeOptions, Scenario, Selection, SummaryOptions};
use meridian_io::{Columns, Dataset, FittedModel, Preview};
use meridian_report::{optimization_report, results_report};
use rmcp::{
    ServerHandler, ServiceExt, handler::server::wrapper::Parameters, model::CallToolResult, tool,
    tool_handler, tool_router, transport::stdio,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

mod fit;
mod output;

use fit::Job;

/// 1回の呼び出しで待つ長さ。短いものでは 60 秒で打ち切るクライアントがある
const WAIT: Duration = Duration::from_secs(30);

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct CheckCsv {
    /// CSV の絶対パス
    csv: PathBuf,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct StartFit {
    /// CSV の絶対パス
    csv: PathBuf,
    /// CSV の列名と、役割の対応
    columns: Columns,
    /// 学習したモデルの保存先の絶対パス。まだないファイルにする
    model: PathBuf,
    /// 調整の回数。既定は 1000。収束しないときに増やす
    n_adapt: Option<usize>,
    /// 保存するサンプルの回数。既定は 1000。収束しないときに増やす
    n_keep: Option<usize>,
}

/// 見る範囲と、レポートの設定
#[derive(Deserialize, JsonSchema)]
struct View {
    /// start_fit で保存したモデルの絶対パス
    model: PathBuf,
    /// 期間の最初の日付(YYYY-MM-DD)。省くとデータの最初
    from: Option<String>,
    /// 期間の最後の日付(YYYY-MM-DD、この日を含む)。省くとデータの最後
    to: Option<String>,
    /// HTML のレポートも作るときの、保存先の絶対パス。まだないファイルにする
    report: Option<PathBuf>,
    /// レポートでの KPI の呼び名(「申込数」など)
    kpi_name: Option<String>,
    /// レポートでの通貨の記号。既定は ¥
    currency: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct Optimize {
    #[serde(flatten)]
    view: View,
    /// 最適化する地域の名前。省くと全部
    geos: Option<Vec<String>>,
    /// 期間の合計の予算。省くと実績の合計。target_roi とは同時に使えない
    budget: Option<f64>,
    /// 合計の ROI がこの値を保つ限り、費用を増やす
    target_roi: Option<f64>,
    /// 各チャネルの費用を減らせる割合(0 から 1)。既定は、予算固定で 0.3、target_roi で 1
    max_decrease: Option<f64>,
    /// 各チャネルの費用を増やせる割合(0.3 なら 30%)。既定は max_decrease と同じ
    max_increase: Option<f64>,
}

type ToolResult = Result<CallToolResult, String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// 相対パスの基準は、起動したアプリによって違うので、受け付けない
fn absolute(path: &Path) -> Result<(), String> {
    if path.is_absolute() {
        return Ok(());
    }
    Err(format!("絶対パスで指定してください: {}", path.display()))
}

/// 重い計算を別のスレッドでする。その間も、ほかの呼び出しに答えるため
async fn compute(work: impl FnOnce() -> Result<Value, String> + Send + 'static) -> ToolResult {
    let result = tokio::task::spawn_blocking(work).await;
    result.map_err(|_| "計算の途中で、内部のエラーが起きました")?.map(CallToolResult::structured)
}

impl View {
    /// モデルを読み、選んだ期間の番号とともに `f` に渡す
    fn open(
        &self,
        f: impl FnOnce(&Dataset, &Analysis, &[usize]) -> Result<Value, String>,
    ) -> Result<Value, String> {
        absolute(&self.model)?;
        if let Some(report) = &self.report {
            absolute(report)?;
        }
        let fitted = FittedModel::load(&self.model).map_err(text)?;
        let data = fitted.data();
        let ends = (data.times().first(), data.times().last());
        let (Some(first), Some(last)) = ends else { return Err("期間がありません".into()) };
        let from = self.from.as_ref().unwrap_or(first);
        let to = self.to.as_ref().unwrap_or(last);
        let times = data.times_between(from, to).map_err(text)?;
        let analysis = fitted.analysis().map_err(text)?;
        let mut value = f(data, &analysis, &times)?;
        value["first_date"] = json!(data.times()[times[0]]);
        value["last_date"] = json!(data.times()[times[times.len() - 1]]);
        value["outcome"] = json!(output::outcome(data));
        value["convergence"] = output::convergence(&analysis);
        value["report"] = json!(self.report);
        Ok(value)
    }

    /// 頼まれていれば、レポートを書く。前からあるファイルは上書きしない
    fn write_report(
        &self,
        times: &[usize],
        html: impl FnOnce(&meridian_report::Settings) -> Result<String, meridian_report::Error>,
    ) -> Result<(), String> {
        let Some(path) = &self.report else { return Ok(()) };
        let mut settings = meridian_report::Settings { times: Some(times), ..Default::default() };
        if let Some(name) = &self.kpi_name {
            settings.kpi_name = name;
        }
        if let Some(currency) = &self.currency {
            settings.currency = currency;
        }
        let html = html(&settings).map_err(text)?;
        File::create_new(path)
            .and_then(|mut file| file.write_all(html.as_bytes()))
            .map_err(|e| format!("{} に保存できません: {e}", path.display()))
    }
}

/// 覚えておくのは、最後に始めた推定だけ。モデルはファイルに置く。
#[derive(Default)]
struct Server {
    job: Arc<Mutex<Option<Arc<Job>>>>,
}

impl Server {
    fn job(&self) -> Result<Arc<Job>, String> {
        let job = self.job.lock().map_err(text)?.clone();
        job.ok_or_else(|| "推定は、まだ始めていません".into())
    }
}

#[tool_router]
impl Server {
    #[tool(
        description = "CSV の列名、行数、先頭の3行を見る。start_fit の列の対応を決めるために、最初に使う",
        annotations(title = "CSV を確かめる", read_only_hint = true, open_world_hint = false)
    )]
    async fn check_csv(&self, Parameters(p): Parameters<CheckCsv>) -> ToolResult {
        compute(move || {
            absolute(&p.csv)?;
            let preview = Preview::read_csv(&p.csv).map_err(text)?;
            Ok(json!({
                "columns": preview.columns,
                "n_rows": preview.n_rows,
                "first_rows": preview.rows,
            }))
        })
        .await
    }

    #[tool(
        description = "MMM の推定を裏で始め、すぐに返る。データの誤りは、始める前にエラーで返す。終わりは fit_status で確かめる",
        annotations(
            title = "推定を始める",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn start_fit(&self, Parameters(p): Parameters<StartFit>) -> ToolResult {
        let slot = Arc::clone(&self.job);
        compute(move || {
            absolute(&p.csv)?;
            absolute(&p.model)?;
            let count = |value: Option<usize>, name: &str| match value.unwrap_or(1000) {
                n @ 100..=10_000 => Ok(n),
                n => Err(format!("{name} は 100 から 10000 にしてください: {n}")),
            };
            let (n_adapt, n_keep) = (count(p.n_adapt, "n_adapt")?, count(p.n_keep, "n_keep")?);
            let mut slot = slot.lock().map_err(text)?;
            if slot.as_ref().is_some_and(|job| job.is_running()) {
                return Err(
                    "別の推定が動いています。終わるのを待つか、cancel_fit で止めてください".into(),
                );
            }
            let (job, data) = Job::start(&p.csv, &p.columns, p.model, n_adapt, n_keep)?;
            *slot = Some(job);
            Ok(json!({ "status": "running", "data": data }))
        })
        .await
    }

    #[tool(
        description = "推定の様子を見る。終わるまで最大 30 秒待ってから返す。running なら、もう一度呼ぶ。done なら、収束の確認が付く",
        annotations(title = "推定の様子を見る", read_only_hint = true, open_world_hint = false)
    )]
    async fn fit_status(&self) -> ToolResult {
        self.job()?.wait(WAIT).await.map(CallToolResult::structured)
    }

    #[tool(
        description = "動いている推定を止める。途中までの結果は残らない",
        annotations(title = "推定を止める", read_only_hint = false, open_world_hint = false)
    )]
    async fn cancel_fit(&self) -> ToolResult {
        let job = self.job()?;
        if !job.is_running() {
            return Err("推定は、もう終わっています".into());
        }
        job.cancel();
        Ok(CallToolResult::structured(json!({ "status": "cancelling" })))
    }

    #[tool(
        description = "学習したモデルの、当てはまり、チャネルごとの貢献、ROI、限界 ROI を返す。low と high は 90% 信用区間。report を指定すると、図の入った HTML も作る",
        annotations(
            title = "結果をまとめる",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn summarize(&self, Parameters(view): Parameters<View>) -> ToolResult {
        compute(move || {
            view.open(|data, analysis, times| {
                let selection = Selection { times: Some(times), ..Selection::default() };
                let summary = |non_paid| {
                    let options = SummaryOptions { non_paid, ..SummaryOptions::default() };
                    analysis.summary(&selection, &options).map_err(text)
                };
                let (all, paid) = (summary(true)?, summary(false)?);
                let baseline = analysis.baseline_summary(&selection, 0.9).map_err(text)?;
                let accuracy = analysis.accuracy(&selection).map_err(text)?;
                view.write_report(times, |s| results_report(data, analysis, s))?;
                Ok(json!({
                    "fit": output::accuracy(&accuracy),
                    "baseline_percent": output::number(baseline.pct_of_contribution[0].mean),
                    "channels": output::channels(&data.channels(), &all, &paid),
                }))
            })
        })
        .await
    }

    #[tool(
        description = "学習したモデルから、有料の広告の予算の配分案を作る。low と high は 90% 信用区間。report を指定すると、図の入った HTML も作る",
        annotations(
            title = "予算の配分案を作る",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn optimize_budget(&self, Parameters(p): Parameters<Optimize>) -> ToolResult {
        compute(move || {
            let scenario = match (p.budget, p.target_roi) {
                (Some(_), Some(_)) => {
                    return Err("budget と target_roi は、どちらか1つにしてください".into());
                }
                (_, Some(roi)) => Scenario::TargetRoi(roi),
                (budget, None) => Scenario::FixedBudget(budget),
            };
            let max_increase = p.max_increase.or(p.max_decrease);
            p.view.open(|data, analysis, times| {
                let geos = p.geos.as_ref().map(|names| {
                    data.geo_indices(&names.iter().map(String::as_str).collect::<Vec<_>>())
                });
                let geos = geos.transpose().map_err(text)?;
                let options = OptimizeOptions {
                    scenario,
                    selection: Selection {
                        geos: geos.as_deref(),
                        times: Some(times),
                        ..Selection::default()
                    },
                    spend_constraint_lower: p.max_decrease.as_slice(),
                    spend_constraint_upper: max_increase.as_slice(),
                    ..OptimizeOptions::default()
                };
                let best = analysis.optimize(&options).map_err(text)?;
                p.view.write_report(times, |s| optimization_report(data, analysis, &best, s))?;
                Ok(output::optimization(&data.paid_channels(), &best))
            })
        })
        .await
    }
}

#[tool_handler(
    name = "meridian-lite",
    instructions = "広告の効果を測る MMM(マーケティング・ミックス・モデリング)を、この PC の中だけで計算する。データは外に送らない。\n\
        進め方: check_csv で列を見る → 列の役割を利用者に確かめる → start_fit → fit_status が done になるまで待つ → summarize と optimize_budget。\n\
        守ること: 結果の converged が false なら、数字を結論に使わず、先にそのことを伝える。90% 区間が重なるチャネルどうしは、差があると言い切らない。\
        データは2〜3年分の週次が目安。短いときは、結果が不確かなことを伝える。"
)]
impl ServerHandler for Server {}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build()?;
    runtime.block_on(async {
        Server::default().serve(stdio()).await?.waiting().await?;
        Ok(())
    })
}

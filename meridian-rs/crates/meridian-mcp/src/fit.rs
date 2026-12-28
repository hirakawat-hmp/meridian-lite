//! 推定を裏で動かす。数分かかることがあり、MCP の1回の呼び出しでは待ちきれないため。

use std::{
    fs::{self, File},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, atomic::Ordering::Relaxed},
    thread,
    time::{Duration, Instant},
};

use meridian_core::{Monitor, Settings, Spec, sample};
use meridian_io::{Columns, Dataset, FittedModel};
use serde_json::{Value, json};

use crate::output::{convergence, number};

/// 1回の推定。
pub struct Job {
    monitor: Monitor,
    /// 全チェーンの回数の合計
    total: usize,
    started: Instant,
    model: PathBuf,
    /// 終わったら入る
    outcome: OnceLock<Result<Value, String>>,
}

impl Job {
    /// 入力をすべて確かめてから、推定を始める。戻り値は、始めた推定と、データの概要。
    pub fn start(
        csv: &Path,
        columns: &Columns,
        model: PathBuf,
        n_adapt: usize,
        n_keep: usize,
    ) -> Result<(Arc<Self>, Value), String> {
        let text = |e: &dyn std::fmt::Display| e.to_string();
        let settings = Settings {
            n_chains: 4,
            n_adapt,
            n_burnin: 500,
            n_keep,
            max_tree_depth: 10,
            target_accept: 0.85,
            seed: 0,
        };
        let data = Dataset::read_csv(csv, columns).map_err(|e| text(&e))?;
        let spec = Spec::default();
        let prepared = data.prepare(&spec).map_err(|e| text(&e))?;
        prepared.model().map_err(|e| text(&e))?;
        // 推定が終わってから保存に失敗しないように、先に書けるか確かめる
        File::create_new(&model)
            .and_then(|_| fs::remove_file(&model))
            .map_err(|e| format!("{} に保存できません: {e}", model.display()))?;

        let overview = json!({
            "geos": data.geos.len(),
            "periods": data.n_times,
            "first_date": data.times().first(),
            "last_date": data.times().last(),
            "channels": data.channels(),
            "warnings": data.warnings,
        });
        let job = Arc::new(Self {
            monitor: Monitor::default(),
            total: settings.n_chains * (settings.n_adapt + settings.n_burnin + settings.n_keep),
            started: Instant::now(),
            model,
            outcome: OnceLock::new(),
        });
        let running = Arc::clone(&job);
        thread::spawn(move || {
            let work = || -> Result<Value, String> {
                let posterior = prepared.model().map_err(|e| text(&e))?;
                let chains =
                    sample(&posterior, &settings, &running.monitor).map_err(|e| text(&e))?;
                let fitted = FittedModel::new(data, spec, chains).map_err(|e| text(&e))?;
                fitted.save(&running.model).map_err(|e| text(&e))?;
                let analysis = fitted.analysis().map_err(|e| text(&e))?;
                Ok(json!({
                    "status": "done",
                    "model": running.model,
                    "elapsed_seconds": number(running.started.elapsed().as_secs_f64()),
                    "convergence": convergence(&analysis),
                }))
            };
            let outcome = catch_unwind(AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err("推定の途中で、内部のエラーが起きました".into()));
            running.outcome.set(outcome).expect("結果を入れるのは1回だけ");
        });
        Ok((job, overview))
    }

    pub fn is_running(&self) -> bool {
        self.outcome.get().is_none()
    }

    /// 各チェーンは、次の回の前にやめる
    pub fn cancel(&self) {
        self.monitor.abort.store(true, Relaxed);
    }

    /// 終わるか `limit` が過ぎるまで待って、様子を返す
    pub async fn wait(&self, limit: Duration) -> Result<Value, String> {
        let until = Instant::now() + limit;
        while self.is_running() && Instant::now() < until {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.outcome.get().cloned().unwrap_or_else(|| {
            let done = self.monitor.draws.load(Relaxed) as f64 / self.total as f64;
            Ok(json!({
                "status": "running",
                "progress_percent": (done * 100.0).floor(),
                "elapsed_seconds": number(self.started.elapsed().as_secs_f64()),
            }))
        })
    }
}

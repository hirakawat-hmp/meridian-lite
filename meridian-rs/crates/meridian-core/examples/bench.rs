//! 対数密度と勾配1回の時間を測る。roi と coef は付属データ(20地域 × 156週 × 4チャネル、316次元)。
//! large は、40地域 × 156週に全種類を足したもの。all_nat は、全種類の全国モデル(55週)。

#[path = "../tests/common/mod.rs"]
mod common;

use std::{hint::black_box, time::Instant};

use common::{Golden, build_model};
use ndarray::Array2;

fn main() {
    for name in ["roi", "coef", "large", "all_nat"] {
        let mut z = Golden::open(name);
        let model = build_model(&mut z);
        let x: Array2<f64> = z.get("x");
        let x = x.row(1).to_vec();
        let mut ws = model.workspace();
        let mut grad = vec![0.0; model.dim()];
        let mut times: Vec<f64> = (0..21)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..500 {
                    black_box(model.logp_and_grad(&mut ws, black_box(&x), &mut grad));
                }
                start.elapsed().as_secs_f64() / 500.0 * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let dim = model.dim();
        println!("{name}({dim} 次元): 最小 {:.1}us 中央値 {:.1}us", times[0], times[10]);
    }
}

//! 付属データと同じ大きさ(20地域 × 156週 × 4チャネル)で、Adstock + Hill 1回の時間を測る。

use std::{hint::black_box, time::Instant};

use meridian_core::{ChannelParams, Media};

fn main() {
    let shape = [20, 156, 4];
    let values: Vec<f64> = (0..20 * 156 * 4)
        .map(|i| f64::from(i * 7919 % 1000) / 500.0)
        .collect();
    let media = Media::new(&values, shape, 156, 8).unwrap();
    let mut out = vec![0.0; media.output_len()];
    for slope in [1.0, 1.5] {
        let params = [ChannelParams {
            alpha: 0.6,
            ec: 0.8,
            slope,
        }; 4];
        let mut times: Vec<f64> = (0..21)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..500 {
                    media.adstock_hill(black_box(&params), &mut out);
                    black_box(&out);
                }
                start.elapsed().as_secs_f64() / 500.0 * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "slope={slope}: 最小 {:.1}us 中央値 {:.1}us",
            times[0], times[10]
        );
    }
}

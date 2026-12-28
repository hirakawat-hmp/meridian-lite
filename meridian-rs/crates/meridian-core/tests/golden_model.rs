//! 本家の対数密度と勾配に合うことを確かめる。

mod common;

use common::{Golden, build_model, cases};
use ndarray::{Array1, Array2};

/// 本家の勾配が桁落ちしている成分の (ケース, 点, 成分, 真の値)。`golden/truth.py` で、60桁で計算し直した値。
/// 本家との相対誤差は、順に 6e-8 と 4e-3。ここだけは、本家でなくこの値と、同じ基準で比べる。
const STOCK_IS_WRONG: [(&str, usize, usize, f64); 2] =
    [("non_media_geo", 8, 64, -2.7383253893777475), ("mixed_geo", 8, 79, -19.961358812366473)];

#[test]
fn matches_meridian() {
    for name in cases() {
        let mut z = Golden::open(&name);
        let model = build_model(&mut z);
        let [x, want_grad]: [Array2<f64>; 2] = ["x", "grad"].map(|k| z.get(k));
        let want: Array1<f64> = z.get("logp");
        assert_eq!(model.dim(), x.dim().1);
        let mut ws = model.workspace();
        let mut grad = vec![f64::NAN; model.dim()];
        let (mut worst, mut worst_grad) = (0.0_f64, 0.0_f64);
        for i in 0..x.dim().0 {
            let logp = model.logp_and_grad(&mut ws, x.row(i).as_slice().unwrap(), &mut grad);
            let error = ((logp - want[i]) / want[i]).abs();
            assert!(error <= 1e-10, "{name} 点{i}: {logp} != {}", want[i]);
            worst = worst.max(error);
            for (j, (got, want)) in grad.iter().zip(want_grad.row(i)).enumerate() {
                let truth =
                    STOCK_IS_WRONG.iter().find(|e| (e.0, e.1, e.2) == (name.as_str(), i, j));
                let want = truth.map_or(*want, |e| e.3);
                let error = (got - want).abs() / want.abs().max(1.0);
                assert!(error <= 1e-8, "{name} 点{i} 勾配{j}: {got} != {want}");
                worst_grad = worst_grad.max(error);
            }
        }
        println!("{name}: 対数密度 {worst:.1e} 勾配 {worst_grad:.1e}");
    }
}

/// 本家と比べるのとは別に、勾配を対数密度の中心差分で、全成分確かめる。
#[test]
fn gradient_matches_finite_difference() {
    for name in cases() {
        let mut z = Golden::open(&name);
        let model = build_model(&mut z);
        let x: Array2<f64> = z.get("x");
        let mut ws = model.workspace();
        let mut grad = vec![0.0; model.dim()];
        let mut scratch = grad.clone();
        let mut worst = 0.0_f64;
        // 本家の初期値と同じ範囲の点と、狭い範囲の点
        for i in [1, 5] {
            let mut x = x.row(i).to_vec();
            let logp = model.logp_and_grad(&mut ws, &x, &mut grad);
            for j in 0..x.len() {
                let (at, h) = (x[j], 1e-5);
                x[j] = at + h;
                let above = model.logp_and_grad(&mut ws, &x, &mut scratch);
                x[j] = at - h;
                let below = model.logp_and_grad(&mut ws, &x, &mut scratch);
                x[j] = at;
                let numeric = (above - below) / (2.0 * h);
                // 中心差分の丸め誤差は、対数密度の大きさに比例する
                let scale = grad[j].abs().max(1.0) + logp.abs() * 1e-4;
                let error = (numeric - grad[j]).abs() / scale;
                assert!(error <= 1e-5, "{name} 点{i} 勾配{j}: {} != 差分 {numeric}", grad[j]);
                worst = worst.max(error);
            }
        }
        println!("{name}: 中心差分との差 {worst:.1e}");
    }
}

/// 計算できない点(NaN)の後でも、使い回した作業領域で、新しい作業領域と同じ値になる。
#[test]
fn recovers_after_nan() {
    for name in cases() {
        let mut z = Golden::open(&name);
        let model = build_model(&mut z);
        let x: Array2<f64> = z.get("x");
        let (x, nan) = (x.row(1).to_vec(), vec![f64::NAN; model.dim()]);
        let [mut fresh, mut reused] = [vec![0.0; model.dim()], vec![0.0; model.dim()]];
        let logp = model.logp_and_grad(&mut model.workspace(), &x, &mut fresh);
        let mut ws = model.workspace();
        assert!(!model.logp_and_grad(&mut ws, &nan, &mut reused).is_finite());
        assert_eq!(model.logp_and_grad(&mut ws, &x, &mut reused), logp, "{name}");
        assert_eq!(reused, fresh, "{name}");
    }
}

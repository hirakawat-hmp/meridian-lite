//! 本家の対数密度と勾配に合うことを確かめる。

mod common;

use common::{Golden, build_model};
use ndarray::{Array1, Array2};

#[test]
fn matches_meridian() {
    for name in ["roi", "coef", "roi_small", "coef_small"] {
        let mut z = Golden::open(name);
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
                let error = (got - want).abs() / want.abs().max(1.0);
                assert!(error <= 1e-8, "{name} 点{i} 勾配{j}: {got} != {want}");
                worst_grad = worst_grad.max(error);
            }
        }
        println!("{name}: 対数密度 {worst:.1e} 勾配 {worst_grad:.1e}");
    }
}

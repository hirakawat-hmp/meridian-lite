//! NUTS が動く座標の組み替えが、事後分布を変えないことを確かめる。

mod common;

use common::{Golden, build_model, cases};
use meridian_core::{Inputs, Media, Model, Prior, Priors, Treatment, Workspace};
use ndarray::Array2;

/// `log |det ∂x/∂y|`。`x` は元の座標、`y` は NUTS の座標。中心差分で行列を作り、消去法で求める。
fn log_det(model: &Model, ws: &mut Workspace, y: &[f64]) -> f64 {
    let n = y.len();
    let mut y = y.to_vec();
    let (mut above, mut below) = (vec![0.0; n], vec![0.0; n]);
    let mut jacobian = vec![vec![0.0; n]; n];
    for j in 0..n {
        let (at, h) = (y[j], 1e-5);
        y[j] = at + h;
        model.to_original(ws, &y, &mut above);
        y[j] = at - h;
        model.to_original(ws, &y, &mut below);
        y[j] = at;
        for i in 0..n {
            jacobian[i][j] = (above[i] - below[i]) / (2.0 * h);
        }
    }
    let mut sum = 0.0;
    for k in 0..n {
        let top = (k..n).max_by(|&a, &b| jacobian[a][k].abs().total_cmp(&jacobian[b][k].abs()));
        jacobian.swap(k, top.unwrap());
        sum += jacobian[k][k].abs().ln();
        let (head, rest) = jacobian.split_at_mut(k + 1);
        for row in rest {
            let factor = row[k] / head[k][k];
            if factor != 0.0 {
                row.iter_mut().zip(&head[k]).for_each(|(a, b)| *a -= factor * b);
            }
        }
    }
    sum
}

/// NUTS の座標の密度は、元の座標の密度に、変換のヤコビアンを掛けたものになる。
#[test]
fn sampling_density_is_original_times_jacobian() {
    let mut recoded = 0;
    for name in cases() {
        // 行列式は次元の3乗の計算なので、大きいモデルは除く
        if name == "large" {
            continue;
        }
        let mut z = Golden::open(&name);
        let model = build_model(&mut z);
        let points: Array2<f64> = z.get("x");
        let mut ws = model.workspace();
        let n = model.dim();
        let (mut x, mut grad) = (vec![0.0; n], vec![0.0; n]);
        for i in [1, 5] {
            let y = points.row(i).to_vec();
            let logp = model.sampling_logp_and_grad(&mut ws, &y, &mut grad);
            model.to_original(&mut ws, &y, &mut x);
            let original = model.logp_and_grad(&mut ws, &x, &mut grad);
            let det = log_det(&model, &mut ws, &y);
            let want = original + det;
            assert!((logp - want).abs() <= 1e-6 * want.abs(), "{name} 点{i}: {logp} != {want}");
            recoded += usize::from(x != y);
        }
    }
    assert!(recoded > 0, "組み替えが一度も使われていない");
}

/// NUTS の座標の勾配を、密度の中心差分で、全成分確かめる。
#[test]
fn sampling_gradient_matches_finite_difference() {
    for name in cases() {
        let mut z = Golden::open(&name);
        let model = build_model(&mut z);
        let points: Array2<f64> = z.get("x");
        let mut ws = model.workspace();
        let mut grad = vec![0.0; model.dim()];
        let mut scratch = grad.clone();
        for i in [1, 5] {
            let mut y = points.row(i).to_vec();
            let logp = model.sampling_logp_and_grad(&mut ws, &y, &mut grad);
            for j in 0..y.len() {
                let (at, h) = (y[j], 1e-5);
                y[j] = at + h;
                let above = model.sampling_logp_and_grad(&mut ws, &y, &mut scratch);
                y[j] = at - h;
                let below = model.sampling_logp_and_grad(&mut ws, &y, &mut scratch);
                y[j] = at;
                let numeric = (above - below) / (2.0 * h);
                // 中心差分の丸め誤差は、対数密度の大きさに比例する
                let scale = grad[j].abs().max(1.0) + logp.abs() * 1e-4;
                let error = (numeric - grad[j]).abs() / scale;
                assert!(error <= 1e-5, "{name} 点{i} 勾配{j}: {} != 差分 {numeric}", grad[j]);
            }
        }
    }
}

/// 正解データにない形(ノットの補間、組み替えが使えない事前分布、統制変数なし)のモデル。
fn small_model(knot: Prior, tau: Prior, n_controls: usize) -> Model {
    let (n_geos, n_times) = (3, 10);
    let cells = n_geos * n_times;
    let wave = |i: usize, k: f64| (i as f64 * k).sin();
    let kpi: Vec<f64> = (0..cells).map(|i| wave(i, 0.7)).collect();
    let spend: Vec<f64> = (0..cells).map(|i| 1.0 + wave(i, 1.3)).collect();
    let controls: Vec<f64> = (0..cells * n_controls).map(|i| wave(i, 2.1)).collect();
    // 3つのノットを直線で補間する
    let at = [0.0, 4.5, 9.0];
    let knot_weights: Vec<f64> = (0..3)
        .flat_map(|k| (0..n_times).map(move |t| (1.0 - (t as f64 - at[k]).abs() / 4.5).max(0.0)))
        .collect();
    let half = Prior::HalfNormal { scale: 1.0 };
    Model::new(Inputs {
        kpi: &kpi,
        treatments: vec![Treatment {
            media: Media::new(&spend, [n_geos, n_times, 1], n_times, 2).unwrap(),
            total: None,
            alpha: vec![Prior::Uniform { low: 0.0, high: 1.0 }],
            ec: vec![half],
            eta: vec![half],
            slope: vec![Prior::Fixed(1.0)],
            effect: vec![half],
        }],
        controls: &controls,
        non_media: None,
        knot_weights: &knot_weights,
        baseline_geo: 1,
        outcome_per_kpi: None,
        priors: Priors {
            knots: vec![knot; 3],
            sigma: half,
            tau: vec![tau; n_geos - 1],
            gamma: vec![Prior::Normal { loc: 0.0, scale: 5.0 }; n_controls],
            xi: vec![half; n_controls],
        },
    })
    .unwrap()
}

#[test]
fn small_models() {
    let broad = Prior::Normal { loc: 0.3, scale: 2.0 };
    let narrow = Prior::Normal { loc: 0.0, scale: 0.01 };
    let bounded = Prior::Uniform { low: -3.0, high: 3.0 };
    // (ノット, 地域差, 統制変数の数, ノットと地域差を組み替えるか)
    let cases = [
        (broad, broad, 1, true),
        (broad, broad, 0, true),
        (narrow, broad, 1, false),
        (bounded, broad, 0, false),
        (broad, Prior::Fixed(0.2), 0, false),
    ];
    for (i, (knot, tau, n_controls, centered)) in cases.into_iter().enumerate() {
        let model = small_model(knot, tau, n_controls);
        let mut ws = model.workspace();
        let n = model.dim();
        let y: Vec<f64> = (0..n).map(|j| (j as f64 * 0.9).cos()).collect();
        let (mut x, mut grad, mut scratch) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let logp = model.sampling_logp_and_grad(&mut ws, &y, &mut grad);
        model.to_original(&mut ws, &y, &mut x);
        // ノットは、並びの先頭
        assert_eq!(x[..3] != y[..3], centered, "ケース{i}");
        if !centered {
            assert_eq!(x, y, "ケース{i}");
        }
        let original = model.logp_and_grad(&mut ws, &x, &mut scratch);
        let want = original + log_det(&model, &mut ws, &y);
        assert!((logp - want).abs() <= 1e-7 * want.abs().max(1.0), "ケース{i}: {logp} != {want}");
        let mut y = y;
        for j in 0..n {
            let (at, h) = (y[j], 1e-5);
            y[j] = at + h;
            let above = model.sampling_logp_and_grad(&mut ws, &y, &mut scratch);
            y[j] = at - h;
            let below = model.sampling_logp_and_grad(&mut ws, &y, &mut scratch);
            y[j] = at;
            let numeric = (above - below) / (2.0 * h);
            let error = (numeric - grad[j]).abs() / grad[j].abs().max(1.0);
            assert!(error <= 1e-5, "ケース{i} 勾配{j}: {} != 差分 {numeric}", grad[j]);
        }
    }
}

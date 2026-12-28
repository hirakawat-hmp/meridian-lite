//! 付属データで推定し、`golden/compare.py` が読む npz を書く。引数: 適応 バーンイン 保存 seed

#[path = "../tests/common/mod.rs"]
mod common;

use std::{fs::File, time::Instant};

use common::{Golden, build_model};
use meridian_core::{Monitor, Settings, sample};
use ndarray::{Array2, Array3, arr0};
use ndarray_npy::NpzWriter;

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let [n_adapt, n_burnin, n_keep, seed] = args[..] else { panic!("引数は4つ") };
    let model = build_model(&mut Golden::open("roi"));
    let settings = Settings {
        n_chains: 4,
        n_adapt,
        n_burnin,
        n_keep,
        max_tree_depth: 10,
        target_accept: 0.85,
        seed: seed as u64,
    };
    let start = Instant::now();
    let chains = sample(&model, &settings, &Monitor::default()).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let values: Vec<f64> = chains.iter().flat_map(|c| c.values.iter().copied()).collect();
    let steps: Vec<u64> = chains.iter().flat_map(|c| c.n_steps.iter().copied()).collect();
    let diverging = chains.iter().flat_map(|c| &c.diverging).filter(|d| **d).count();
    println!("{seconds:.2}s 発散 {diverging}");

    let path = format!("{}/../../../golden/out/rust.npz", env!("CARGO_MANIFEST_DIR"));
    let mut npz = NpzWriter::new(File::create(path).unwrap());
    let shape = (4, n_keep, model.n_values());
    npz.add_array("values", &Array3::from_shape_vec(shape, values).unwrap()).unwrap();
    npz.add_array("n_steps", &Array2::from_shape_vec((4, n_keep), steps).unwrap()).unwrap();
    npz.add_array("seconds", &arr0(seconds)).unwrap();
    npz.finish().unwrap();
}

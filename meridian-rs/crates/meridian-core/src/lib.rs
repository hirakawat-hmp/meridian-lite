//! Meridian のモデルの計算。

// 固定長の配列を添字で回すと、確実に SIMD になる。
#![allow(clippy::needless_range_loop)]

mod media;
mod model;
mod prior;
mod sample;

pub use media::{ChannelParams, Media, MediaError};
pub use model::{Inputs, Model, ModelError, NonMedia, Priors, Treatment, Workspace};
pub use prior::Prior;
pub use sample::{ChainDraws, Monitor, SampleError, Settings, sample};

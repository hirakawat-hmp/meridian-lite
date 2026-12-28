//! Meridian のモデルの計算。

// 固定長の配列を添字で回すと、確実に SIMD になる。
#![allow(clippy::needless_range_loop)]

mod media;
mod model;
mod prepare;
mod prior;
mod sample;

pub use media::{ChannelParams, Media, MediaError};
pub use model::{Inputs, Model, ModelError, NonMedia, Posterior, Priors, Treatment, Workspace};
pub use prepare::{
    Baseline, ChannelSpec, Channels, Data, DataError, Knots, NonMediaSpec, Prepared,
    PreparedChannels, PreparedNonMedia, Spec, Standardized,
};
pub use prior::Prior;
pub use sample::{ChainDraws, Monitor, SampleError, Settings, sample};

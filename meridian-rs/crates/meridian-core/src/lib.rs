//! Meridian のモデルの計算。

// 固定長の配列を添字で回すと、確実に SIMD になる。
#![allow(clippy::needless_range_loop)]

mod analysis;
mod curves;
mod funnel;
mod lanes;
mod media;
mod model;
mod optimize;
mod prepare;
mod prior;
mod sample;
mod stats;

pub use analysis::{
    Accuracy, Analysis, BaselineSummary, Draws, ExpectedVsActual, Fit, Overview, Selection,
    Summary, SummaryOptions,
};
pub use curves::{AdstockDecay, HillCurves, OptimalFrequency, ResponseCurves};
pub use media::{ChannelParams, Media, MediaError};
pub use model::{Inputs, Model, ModelError, NonMedia, Posterior, Priors, Treatment, Workspace};
pub use optimize::{Allocation, Grid, Optimization, OptimizeOptions, Scenario};
pub use prepare::{
    Baseline, ChannelSpec, Channels, Data, DataError, Knots, NonMediaSpec, Prepared,
    PreparedChannels, PreparedNonMedia, Spec, Standardized,
};
pub use prior::Prior;
pub use sample::{ChainDraws, Monitor, SampleError, Settings, sample};
pub use stats::{Rhat, Stats, summarize};

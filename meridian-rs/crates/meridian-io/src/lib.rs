//! CSV と設定の読み込みと、学習したモデルの保存。計算は `meridian-core` がする。

use std::fmt;

mod dataset;
mod file;
mod read;
mod settings;

pub use dataset::{Dataset, Series, funnel_links, per_channel};
pub use file::FittedModel;
pub use read::{Columns, OrganicColumns, OrganicRfColumns, PaidColumns, RfColumns, csv_header};
pub use settings::{Settings, template};

/// 読めない、使えない理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<meridian_core::DataError> for Error {
    fn from(e: meridian_core::DataError) -> Self {
        Self(e.to_string())
    }
}

type Result<T> = std::result::Result<T, Error>;

fn ensure(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok { Ok(()) } else { Err(Error(message())) }
}

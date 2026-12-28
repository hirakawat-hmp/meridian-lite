//! コマンドの引数。`--名前 値` と、ファイルの場所だけ。

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use crate::Result;

pub struct Args {
    paths: Vec<PathBuf>,
    options: Vec<(String, String)>,
}

impl Args {
    /// `allowed` は、使えるオプション
    pub fn parse(mut args: impl Iterator<Item = OsString>, allowed: &[&str]) -> Result<Self> {
        let mut out = Self { paths: Vec::new(), options: Vec::new() };
        while let Some(arg) = args.next() {
            let Some(name) = arg.to_str().filter(|a| a.starts_with('-')) else {
                out.paths.push(arg.into());
                continue;
            };
            if !allowed.contains(&name) {
                return Err(format!("{name} というオプションは、このコマンドにはありません。使い方は meridian-lite help").into());
            }
            if out.get(name).is_some() {
                return Err(format!("{name} が2回指定されています").into());
            }
            let value = args.next().ok_or_else(|| format!("{name} の値がありません"))?;
            let value = value.into_string().map_err(|_| format!("{name} の値を読めません"))?;
            out.options.push((name.into(), value));
        }
        Ok(out)
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.options.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    pub fn number(&self, name: &str) -> Result<Option<f64>> {
        let parse = |v: &str| {
            v.parse().map_err(|_| {
                format!("{name} は数で指定してください(桁区切りは使えません): {v}").into()
            })
        };
        self.get(name).map(parse).transpose()
    }

    /// 要る数だけのファイルの場所
    pub fn paths<const N: usize>(&self, usage: &str) -> Result<&[PathBuf; N]> {
        self.paths.as_slice().try_into().map_err(|_| wrong(usage))
    }

    /// 2つ目を省けるとき
    pub fn path_and_optional(&self, usage: &str) -> Result<(&Path, Option<&Path>)> {
        match self.paths.as_slice() {
            [first] => Ok((first, None)),
            [first, second] => Ok((first, Some(second))),
            _ => Err(wrong(usage)),
        }
    }

    pub fn has_second_path(&self) -> bool {
        self.paths.len() > 1
    }
}

fn wrong(usage: &str) -> Box<dyn std::error::Error> {
    format!("ファイルの指定が合いません。使い方: meridian-lite {usage}").into()
}

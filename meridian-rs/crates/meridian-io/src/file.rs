//! 学習したモデルを、1つのファイルにする。
//!
//! 並びは、印(8)、版(u32)、全体の長さ(u64)、見出しの長さ(u64)、見出し(JSON。生の入力と
//! 設定)、チェーンごとのサンプル、検査の値(u64)。数はリトルエンディアン。前処理の値は保存せず、
//! 読むときに計算し直す。
//!
//! この並び、[`Dataset`] や [`Spec`] の項目、`meridian-core` のパラメータの並びを変えたら、
//! [`VERSION`] を上げる。

use std::{
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use meridian_core::{Analysis, ChainDraws, Prepared, Spec};
use serde::{Deserialize, Serialize};

use crate::{Dataset, Error, Result, ensure};

const MAGIC: &[u8; 8] = b"MRDNLITE";
const VERSION: u32 = 1;
/// 印、版、全体の長さ
const PREFIX: usize = 20;
/// 壊れた設定で、巨大なメモリを確保しないための上限
const MAX_LAG: usize = 10_000;

#[derive(Serialize, Deserialize)]
struct Header {
    data: Dataset,
    spec: Spec,
    n_chains: usize,
    n_draws: usize,
    n_values: usize,
}

/// 学習したモデル。生の入力、設定、サンプルと、そこから計算した前処理の値。
#[derive(Debug)]
pub struct FittedModel {
    data: Dataset,
    spec: Spec,
    prepared: Prepared,
    chains: Vec<ChainDraws>,
}

/// 長さと1語の違いを必ず見つける(FNV-1a を8バイトずつ)
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ bytes.len() as u64;
    for chunk in bytes.chunks(8) {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        hash = (hash ^ u64::from_le_bytes(word)).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn broken() -> Error {
    Error("ファイルが壊れています".into())
}

/// 先頭の `n` バイトを取り出す
fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = rest.split_at_checked(n).ok_or_else(broken)?;
    *rest = tail;
    Ok(head)
}

fn words<'a>(rest: &mut &'a [u8], n: usize) -> Result<impl Iterator<Item = [u8; 8]> + use<'a>> {
    let bytes = take(rest, n.checked_mul(8).ok_or_else(broken)?)?;
    Ok(bytes.as_chunks::<8>().0.iter().copied())
}

impl FittedModel {
    /// `chains` は、`data` と `spec` から作ったモデルの [`meridian_core::sample`] の結果。
    pub fn new(data: Dataset, spec: Spec, chains: Vec<ChainDraws>) -> Result<Self> {
        let prepared = data.prepare(&spec)?;
        let width = prepared.model().map_err(|e| Error(e.to_string()))?.n_values();
        let n_draws = chains.first().map_or(0, |c| c.logp.len());
        let ok = n_draws > 0
            && chains.iter().all(|c| {
                c.values.len() == n_draws * width
                    && [c.logp.len(), c.diverging.len(), c.n_steps.len(), c.step_size.len()]
                        == [n_draws; 4]
            });
        ensure(ok, || "サンプルの長さが、モデルと合いません".into())?;
        Ok(Self { data, spec, prepared, chains })
    }

    pub fn data(&self) -> &Dataset {
        &self.data
    }

    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn prepared(&self) -> &Prepared {
        &self.prepared
    }

    pub fn chains(&self) -> &[ChainDraws] {
        &self.chains
    }

    pub fn analysis(&self) -> Result<Analysis<'_>> {
        Ok(Analysis::new(&self.prepared, &self.chains)?)
    }

    fn encode(&self) -> Result<Vec<u8>> {
        let n_draws = self.chains[0].logp.len();
        let header = serde_json::to_vec(&Header {
            data: self.data.clone(),
            spec: self.spec.clone(),
            n_chains: self.chains.len(),
            n_draws,
            n_values: self.chains[0].values.len() / n_draws,
        })
        .map_err(|e| Error(format!("保存できません: {e}")))?;
        // 有限でない値は JSON に書けず null になる。読めないファイルは作らない
        serde_json::from_slice::<Header>(&header)
            .map_err(|_| Error("保存できません。設定かデータに、有限でない値があります".into()))?;

        let samples: usize = self.chains.iter().map(|c| c.values.len() * 8 + n_draws * 25).sum();
        let mut out = Vec::with_capacity(PREFIX + 8 + header.len() + samples + 8);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&[0; 8]);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        for c in &self.chains {
            for v in c.values.iter().chain(&c.logp).chain(&c.step_size) {
                out.extend_from_slice(&v.to_le_bytes());
            }
            c.n_steps.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
            out.extend(c.diverging.iter().map(|&d| u8::from(d)));
        }
        let total = (out.len() + 8) as u64;
        out[12..PREFIX].copy_from_slice(&total.to_le_bytes());
        out.extend_from_slice(&checksum(&out).to_le_bytes());
        Ok(out)
    }

    /// 同じ場所の一時ファイルに書いてから、名前を変える。途中で失敗しても、前のファイルは残る。
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let path = path.as_ref();
        let bytes = self.encode()?;
        let fail = |e: std::io::Error| Error(format!("{} に保存できません: {e}", path.display()));
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(format!(".{}-{}.tmp", std::process::id(), COUNTER.fetch_add(1, Relaxed)));
        let temporary = Path::new(&temporary);
        let mut file = File::create_new(temporary).map_err(fail)?;
        let written = file.write_all(&bytes).and_then(|()| file.sync_all());
        // Windows は、開いたままのファイルの名前を変えられないことがある
        drop(file);
        written.and_then(|()| fs::rename(temporary, path)).map_err(|e| {
            let _ = fs::remove_file(temporary);
            fail(e)
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))
    }

    fn read(path: &Path) -> Result<Self> {
        let fail = |e: std::io::Error| Error(format!("読めません: {e}"));
        let mut file = File::open(path).map_err(fail)?;
        let size = file.metadata().map_err(fail)?.len();
        // 大きな別のファイルを丸ごと読まないように、先頭を先に確かめる
        let mut bytes = Vec::new();
        (&mut file).take(PREFIX as u64).read_to_end(&mut bytes).map_err(fail)?;
        let truncated = || Error("ファイルが途中で切れています".into());
        let magic = &bytes[..bytes.len().min(MAGIC.len())];
        ensure(!magic.is_empty() && MAGIC.starts_with(magic), || {
            "meridian-lite のモデルのファイルではありません".into()
        })?;
        if bytes.len() < PREFIX {
            return Err(truncated());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4バイト"));
        ensure(version == VERSION, || {
            format!("知らない版のファイルです(版 {version}、読めるのは版 {VERSION})")
        })?;
        let total = u64::from_le_bytes(bytes[12..PREFIX].try_into().expect("8バイト"));
        if size < total {
            return Err(truncated());
        }
        ensure(size == total, broken_message)?;
        file.read_to_end(&mut bytes).map_err(fail)?;
        Self::decode(&bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        let (body, sum) = bytes.split_last_chunk::<8>().ok_or_else(broken)?;
        ensure(checksum(body) == u64::from_le_bytes(*sum), broken_message)?;
        let mut rest = body.get(PREFIX..).ok_or_else(broken)?;
        let header_len = words(&mut rest, 1)?.map(u64::from_le_bytes).next().expect("1語");
        let header = take(&mut rest, usize::try_from(header_len).map_err(|_| broken())?)?;
        let h: Header = serde_json::from_slice(header)
            .map_err(|e| Error(format!("ファイルが壊れています: {e}")))?;
        ensure(h.spec.max_lag <= MAX_LAG, broken_message)?;

        // 確保する前に、残りの長さが数と合うか確かめる
        let per_draw = h.n_values.checked_mul(8).and_then(|v| v.checked_add(8 * 3 + 1));
        let expected =
            per_draw.and_then(|v| v.checked_mul(h.n_draws)).and_then(|v| v.checked_mul(h.n_chains));
        ensure(h.n_draws > 0 && h.n_chains > 0 && expected == Some(rest.len()), broken_message)?;
        let chains = (0..h.n_chains)
            .map(|_| {
                let floats = |rest: &mut &[u8], n| -> Result<Vec<f64>> {
                    Ok(words(rest, n)?.map(f64::from_le_bytes).collect())
                };
                Ok(ChainDraws {
                    values: floats(&mut rest, h.n_draws * h.n_values)?,
                    logp: floats(&mut rest, h.n_draws)?,
                    step_size: floats(&mut rest, h.n_draws)?,
                    n_steps: words(&mut rest, h.n_draws)?.map(u64::from_le_bytes).collect(),
                    diverging: take(&mut rest, h.n_draws)?.iter().map(|&d| d != 0).collect(),
                })
            })
            .collect::<Result<_>>()?;
        Self::new(h.data, h.spec, chains)
    }
}

fn broken_message() -> String {
    broken().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Series;

    fn model() -> FittedModel {
        let series = |name: &str, values: Vec<f64>, spend: Vec<f64>| Series {
            names: vec![name.into()],
            values,
            frequency: Vec::new(),
            spend,
        };
        let data = Dataset {
            geos: vec!["national_geo".into()],
            dates: (1..=6).map(|d| format!("2024-01-0{d}")).collect(),
            n_times: 6,
            kpi: vec![3.0, 5.0, 4.0, 8.0, 6.0, 7.0],
            population: vec![1.0],
            media: series("tv", vec![1.0, 3.0, 2.0, 5.0, 4.0, 6.0], vec![1.0; 6]),
            ..Dataset::default()
        };
        let spec = Spec::default();
        let width = data.prepare(&spec).unwrap().model().unwrap().n_values();
        let chain = ChainDraws {
            values: vec![0.5; 2 * width],
            logp: vec![f64::NAN, -1.0],
            diverging: vec![true, false],
            n_steps: vec![3, u64::MAX],
            step_size: vec![0.1, -0.0],
        };
        FittedModel::new(data, spec, vec![chain]).unwrap()
    }

    /// テストごとの空の場所
    fn directory(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("meridian-io-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 検査の値を付け直して、中身の検査まで進ませる
    fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
        let end = bytes.len() - 8;
        let total = bytes.len() as u64;
        bytes[12..PREFIX].copy_from_slice(&total.to_le_bytes());
        let sum = checksum(&bytes[..end]);
        bytes[end..].copy_from_slice(&sum.to_le_bytes());
        bytes
    }

    #[test]
    fn keeps_every_bit_and_replaces_the_old_file() {
        let dir = directory("save");
        let path = dir.join("モデル.bin");
        fs::write(&path, "前の中身").unwrap();
        let saved = model();
        saved.save(&path).unwrap();
        let loaded = FittedModel::load(&path).unwrap();
        assert_eq!(loaded.data(), saved.data());
        assert_eq!(loaded.encode().unwrap(), saved.encode().unwrap());
        assert_eq!(loaded.chains()[0].step_size[1].to_bits(), (-0.0_f64).to_bits());

        // 有限でない設定は保存せず、前のファイルはそのまま
        let mut bad = model();
        bad.spec.media.beta = vec![meridian_core::Prior::Fixed(f64::NAN)];
        assert!(bad.save(&path).unwrap_err().to_string().contains("有限でない"));
        FittedModel::load(&path).unwrap();
        // 改名できないときは、一時ファイルを残さない
        let occupied = dir.join("dir");
        fs::create_dir(&occupied).unwrap();
        fs::write(occupied.join("x"), "").unwrap();
        assert!(saved.save(&occupied).unwrap_err().to_string().contains("保存できません"));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_broken_files() {
        let dir = directory("broken");
        let path = dir.join("model.bin");
        let good = model().encode().unwrap();
        let message = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            FittedModel::load(&path).unwrap_err().to_string()
        };
        let changed = |at: usize, value: &[u8]| {
            let mut bytes = good.clone();
            bytes[at..at + value.len()].copy_from_slice(value);
            bytes
        };

        assert!(message(b"").contains("ファイルではありません"));
        assert!(message(b"geo,time,kpi\n").contains("ファイルではありません"));
        assert!(message(&good[..5]).contains("途中で切れて"));
        assert!(message(&good[..good.len() - 1]).contains("途中で切れて"));
        assert!(message(&changed(8, &99u32.to_le_bytes())).contains("知らない版"));
        assert!(message(&[good.as_slice(), b"x"].concat()).contains("壊れて"));
        assert!(message(&changed(good.len() / 2, &[good[good.len() / 2] ^ 1])).contains("壊れて"));
        // 短すぎる長さ
        assert!(message(&changed(12, &(PREFIX as u64).to_le_bytes())[..PREFIX]).contains("壊れて"));
        // 検査の値が合っていても、中身の長さがおかしいもの
        let huge = u64::MAX.to_le_bytes();
        assert!(message(&reseal(changed(PREFIX, &huge))).contains("壊れて"));
        let text = String::from_utf8_lossy(&good);
        let at = |key: &str| text.find(key).unwrap() + key.len();
        // 見出しは先頭の UTF-8 の部分なので、文字の位置がそのままバイトの位置になる
        assert!(message(&reseal(changed(at("\"n_chains\":"), b"9"))).contains("壊れて"));
        assert!(message(&reseal(changed(at("\"n_times\":"), b"5"))).contains("長さが合いません"));
        assert!(message(&reseal(changed(at("\"geos\":"), b"!"))).contains("壊れて"));
        fs::remove_dir_all(dir).unwrap();
    }
}

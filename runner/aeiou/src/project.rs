//! The projection of a dataset: what `aeiou datagen` would write for it at these parameters,
//! summed exactly from the size expressions and the framing, without the payload
//! (`DESIGN_REVIEW.md` §3.74 item 3). `aeiou dry-run` prints it, `aeiou datagen` checks it
//! against a directory root's free space, and `aeiou run` reports it beside the hosts'
//! memory. No rounding and no rule: the numbers follow from the parameters given.

use crate::dryrun::{Progress, PROGRESS};
use crate::eval::{DsMeta, Model};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use anyhow::Result;
use serde_json::{json, Value};

/// One dataset's projected size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Projection {
    pub name: String,
    /// Samples (`count`); an `array` dataset's slots.
    pub samples: i64,
    /// Files (objects, chunks included) and directories as datagen creates them; the
    /// inventory is not counted, as datagen does not count it in `files_written`.
    pub files: u64,
    pub directories: i64,
    /// Bytes datagen writes: every file's size (an `array`'s written slots, not its sparse
    /// length), and the inventory's.
    pub bytes: u64,
    /// The inventory's bytes, part of `bytes`.
    pub inventory_bytes: u64,
}

impl Projection {
    pub fn mean_file(&self) -> u64 {
        if self.files == 0 { 0 } else { self.bytes.saturating_sub(self.inventory_bytes) / self.files }
    }

    pub fn json(&self) -> Value {
        json!({
            "name": self.name,
            "samples": self.samples,
            "files": self.files,
            "directories": self.directories,
            "bytes": self.bytes,
            "inventory_bytes": self.inventory_bytes,
            "mean_file": self.mean_file(),
        })
    }
}

/// The projection of `meta`, its files spread over `threads` threads. Bytes are exact, not
/// rounded to any block size: allocation is the file system's (an NFS client's `statvfs`
/// block is the transfer size, which says nothing of the server's allocation). Of samples of
/// one size it is a product; of drawn sizes a walk of every sample, which says every 10 s on
/// standard error how far it is.
pub fn project(meta: &DsMeta<'_>, threads: usize) -> Result<Projection> {
    let (files, bytes) = match meta {
        // the written slots, not the sparse length
        DsMeta::Array { count, .. } => (1, sum_over(meta, *count, threads, |c| Ok((0, meta.sample_size(c)? as u64)))?.1),
        // a chunked file is `ceil(size / chunk)` objects (`chunks`)
        DsMeta::Files { chunk, .. } => sum_over(meta, meta.files(), threads, |id| {
            let size = meta.file_size(id)? as u64;
            Ok((chunk.map_or(1, |c| size.div_ceil(c as u64)), size))
        })?,
    };
    let inventory_bytes = meta.inventory().map(|(_, n, _)| n as u64).unwrap_or(0);
    let directories = match meta {
        DsMeta::Files { pattern, .. } => Model::dir_count(pattern, meta.files()),
        DsMeta::Array { .. } => 0,
    };
    Ok(Projection {
        name: meta.name().to_string(),
        samples: meta.count(),
        files,
        directories,
        bytes: add(meta.name(), (0, bytes), (0, inventory_bytes))?.1,
        inventory_bytes,
    })
}

/// The sums of `f(i)` for `i` in `0..n`, `f` of file (or slot) `i` of `meta`, over `threads`
/// threads in contiguous ranges.
fn sum_over(meta: &DsMeta<'_>, n: i64, threads: usize, f: impl Fn(i64) -> Result<(u64, u64)> + Sync) -> Result<(u64, u64)> {
    let name = meta.name();
    if meta.one_size() && n > 1 {
        let (one, others) = (f(0)?, (n - 1) as u64);
        return match (one.0.checked_mul(others), one.1.checked_mul(others)) {
            (Some(a), Some(b)) => add(name, (a, b), f(n - 1)?),
            _ => Err(past(name)),
        };
    }
    let done = Arc::new(AtomicU64::new(0));
    let (told, who) = (done.clone(), name.to_string());
    let _progress = Progress::of(PROGRESS, move |s| format!("summing the sizes of dataset `{who}`, {s} s, {} of {n} so far", told.load(Ordering::Relaxed)), |l| crate::eprintln_or_drop!("aeiou: {l}"));
    let done = &done;
    let threads = threads.clamp(1, n.max(1) as usize) as i64;
    let per = crate::eval::ceil_div(n, threads);
    let f = &f;
    let next = AtomicI64::new(0);
    let sum = || {
        let mut sum = (0u64, 0u64);
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= threads {
                return Ok(sum);
            }
            for i in t.saturating_mul(per).min(n)..((t + 1).saturating_mul(per)).min(n) {
                sum = add(name, sum, f(i)?)?;
                if i % 1024 == 1023 {
                    done.fetch_add(1024, Ordering::Relaxed);
                }
            }
        }
    };
    // this thread sums too, beside as many as the kernel starts (RC5, as a dry run's walk)
    let parts: Vec<Result<(u64, u64)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (1..threads).map_while(|_| std::thread::Builder::new().spawn_scoped(s, sum).ok()).collect();
        let mine = sum();
        hs.into_iter().map(|h| h.join().expect("a projection thread panicked")).chain([mine]).collect()
    });
    parts.into_iter().try_fold((0, 0), |s, p| add(name, s, p?))
}

/// Two partial sums, checked: a projection past 2^64-1 is refused, never wrapped.
fn add(name: &str, s: (u64, u64), p: (u64, u64)) -> Result<(u64, u64)> {
    match (s.0.checked_add(p.0), s.1.checked_add(p.1)) {
        (Some(a), Some(b)) => Ok((a, b)),
        _ => Err(past(name)),
    }
}

fn past(name: &str) -> anyhow::Error {
    anyhow::anyhow!("dataset `{name}`: its projected files or bytes pass 2^64-1")
}

/// Every dataset of the model, unrounded: summed once a model, a run's constraints reading
/// before it what its report states after it.
pub fn project_all<'m>(model: &'m Model<'_>, threads: usize) -> Result<&'m [Projection]> {
    if model.projected.get().is_none() {
        let all = model.datasets.iter().map(|m| project(m, threads)).collect::<Result<Vec<_>>>()?;
        let _ = model.projected.set(all);
    }
    Ok(model.projected.get().expect("just set"))
}

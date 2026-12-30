//! Payload and the dataset manifest.
//!
//! **Payload.** The bytes at `(seed, unit, block)` are a pure function of that tuple
//! (`PROJECT_BRIEF.md` §5, *Data verification*; `DESIGN_REVIEW.md` §3.16–§3.17). Content is
//! cut into 1 MiB blocks; block `b` of unit `u` is the prefix of the 1 MiB block seeded
//! `labeled_key(seed, "payload", [u, b])` (`aeiou-positional/3`, 2026-10-11, `DESIGN_REVIEW.md`
//! §3.70): an SFC64 stream (`Sfc64`, numpy's bit generator, so the Python writer makes the
//! same bytes) laid out in 4 KiB pieces, each the next `⌈4096 / C⌉` bytes of the stream and
//! then `0x5A` to the end of the piece for compression ratio `C` (at `C = 1`, the stream as
//! is). Any prefix of a few KiB, and any compression unit of 4 KiB or more, has ratio `C`,
//! and no piece is all zeros (`/2` used `dgen-data`'s layout, the last `(C−1)/C` of the block
//! zero-filled, so a file below `1/C` MiB did not compress at all). Dedupe is by seed reuse
//! across units, and a unit's content is laid at the file's own offsets (`aeiou-positional/4`,
//! 2026-10-15, `DESIGN_REVIEW.md` §3.77), so files sharing a unit share whole 4 KiB blocks:
//! - a `files` dataset: `b` = the file offset ÷ 1 MiB (a chunked file's offset in the logical
//!   file, cut at `chunk`); a container's framing is written over the unit's bytes, which are
//!   not shifted by it, so only the blocks holding framing at differing offsets differ. A file
//!   of one sample: `u` its set of `D` files of near sizes (`Units`); a file of
//!   several, `u = id div D`. Either is a function of the id alone, whatever the count
//!   (`/1` grouped by `id mod ceil(count / D)`, so a prefix of the ids had a lower ratio and a
//!   dataset could not grow, §3.62; `/2` and `/3` grouped `id div D` and laid a container's
//!   samples end to end, so framing shifted the shared bytes off the 4 KiB grid, and files of
//!   differing sizes left the larger's tail unique);
//! - an `array` dataset (one file): `u = 0`, `b = (offset ÷ 1 MiB) div D`, so every run of
//!   `D` consecutive blocks is one block repeated;
//! - a namespace object written by `aeiou run`: `seed = labeled_key(namespace seed, "object",
//!   [xxh3(path)])`, `u = 0`, `b` = offset ÷ 1 MiB, ratio from `--write-compress`, no dedupe.
//!
//! **Manifest.** `.aeiou-dataset.json` at each dataset root (`schema/README.md` §6): the
//! resolved dataset definition, the payload settings, and provenance; its id is the SHA-256 of
//! the canonical normative part.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::ast::{Ast, Layout};
use crate::canon;
use crate::eval::{Config, Params};
use crate::pattern::Pattern;
use crate::rng::labeled_key;

pub const BLOCK: u64 = 1 << 20;
pub const WRAPPER: &str = "aeiou-positional/4";
pub const GENERATOR: &str = "sfc64";
pub const GENERATOR_VERSION: &str = "1";
/// The piece a compression ratio applies to, and its fill.
pub const PIECE: usize = 4096;
pub const FILL: u8 = 0x5A;
pub const MANIFEST_NAME: &str = ".aeiou-dataset.json";
/// 2 since 2026-10-12: `state` and `progress` (`DESIGN_REVIEW.md` §3.70), so a reader that
/// knows only 1 cannot take an unfinished corpus for a whole one. 3 since 2026-10-13: the
/// dataset is contract 0.8's one shape (`layout`, `access`, `format.framing`; §3.72).
pub const MANIFEST_VERSION: u64 = 3;
/// A dataset's `state`: written at the start as `writing`, `complete` once every file is.
pub const STATE_WRITING: &str = "writing";
pub const STATE_COMPLETE: &str = "complete";
/// `datagen --grow` / `--shrink` under way: the manifest already names the new count.
pub const STATE_GROWING: &str = "growing";
pub const STATE_SHRINKING: &str = "shrinking";
pub const NAMESPACE_MANIFEST_NAME: &str = ".aeiou-namespace.json";
/// 2 since 2026-12-14 (A4's fix 3): no list of the objects and no count of them.
pub const NAMESPACE_MANIFEST_VERSION: u64 = 2;

/// The payload settings recorded in a manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PayloadSpec {
    pub generator: String,
    pub version: String,
    pub wrapper: String,
    pub block: u64,
    pub dedupe: u64,
    pub compress: u64,
}

impl PayloadSpec {
    pub fn new(dedupe: u64, compress: u64) -> Self {
        PayloadSpec {
            generator: GENERATOR.into(),
            version: GENERATOR_VERSION.into(),
            wrapper: WRAPPER.into(),
            block: BLOCK,
            dedupe: dedupe.max(1),
            compress: compress.max(1),
        }
    }

    pub fn check(&self) -> Result<()> {
        if self.generator != GENERATOR || self.version != GENERATOR_VERSION || self.wrapper != WRAPPER || self.block != BLOCK {
            bail!(
                "payload {} {} {} block {} is not what this runner generates ({GENERATOR} {GENERATOR_VERSION} {WRAPPER} block {BLOCK})",
                self.generator,
                self.version,
                self.wrapper,
                self.block
            );
        }
        Ok(())
    }
}

/// The seed of block `block` of unit `unit` under `seed`.
pub fn block_seed(seed: u64, unit: u64, block: u64) -> u64 {
    labeled_key(seed, "payload", &[unit, block])
}

/// The seed of block `block` (file offset ÷ 1 MiB) of a file of unit `unit` (`Units`).
pub fn file_block_seed(seed: u64, unit: u64, block: u64) -> u64 {
    block_seed(seed, unit, block)
}

/// The dedupe sets a group of one-sample files is cut into: a group is `DEDUPE_SETS × D`
/// consecutive ids (`aeiou-positional/4`, `DESIGN_REVIEW.md` §3.77).
pub const DEDUPE_SETS: u64 = 8;

/// The most `--dedupe` takes: a writer of one-sample files holds and orders a group's size draws,
/// about 200 bytes a unit of `D` (12 MiB at this).
pub const MAX_DEDUPE: u64 = 1 << 16;

/// The payload units of the files of a `files` dataset under dedupe ratio `D`: a file of
/// several samples has `u = id div D`. Files of one sample have sizes that vary by file, and
/// the files of a unit share its prefix, so its unique bytes are the largest file's: the ids
/// are taken in groups of `G = DEDUPE_SETS × D` (`id div G`, whatever the count), each group's
/// ids ordered by (size, id) and cut into sets of `D`, so a set's files are of near sizes and
/// whole 4 KiB blocks repeat near `D` times. The sizes are the size draws of the ids, beyond
/// the count too, so no file's bytes depend on the count. At `D = 1`, or sizes all equal, `u`
/// is `id div D`. One group is kept, since a writer takes ids in runs.
pub struct Units {
    dedupe: u64,
    one_sample: bool,
    group: Option<u64>,
    units: Vec<u64>,
}

impl Units {
    pub fn new(dedupe: u64, one_sample: bool) -> Self {
        Units { dedupe: dedupe.max(1), one_sample, group: None, units: Vec::new() }
    }

    /// The unit of file `id`; `size_of(id)` is the size draw of a one-sample file's id.
    pub fn unit(&mut self, id: u64, size_of: impl Fn(u64) -> Result<u64>) -> Result<u64> {
        let d = self.dedupe;
        if d == 1 || !self.one_sample {
            return Ok(id / d);
        }
        let g = DEDUPE_SETS * d;
        let group = id / g;
        if self.group != Some(group) {
            let first = group * g;
            let mut order: Vec<(u64, u64)> = (first..first + g).map(|i| Ok((size_of(i)?, i))).collect::<Result<_>>()?;
            order.sort_unstable();
            self.units.clear();
            self.units.resize(g as usize, 0);
            for (rank, &(_, i)) in order.iter().enumerate() {
                self.units[(i - first) as usize] = group * DEDUPE_SETS + rank as u64 / d;
            }
            self.group = Some(group);
        }
        Ok(self.units[(id % g) as usize])
    }
}

/// The seed of block `block` of an `array` dataset's one file under dedupe ratio `dedupe`:
/// `D` consecutive blocks are one block repeated (since `aeiou-positional/2`).
pub fn array_block_seed(seed: u64, block: u64, dedupe: u64) -> u64 {
    block_seed(seed, 0, block / dedupe.max(1))
}

/// The seed of block `block` of a dataset's inventory (contract 0.9, `DESIGN_REVIEW.md` §3.73):
/// a label of its own, so no id's content is its, and `D` consecutive blocks repeat one.
pub fn inventory_block_seed(seed: u64, block: u64, dedupe: u64) -> u64 {
    labeled_key(seed, "inventory", &[block / dedupe.max(1)])
}

/// The seed of a namespace object's content.
pub fn object_seed(namespace_seed: u64, path: &str) -> u64 {
    labeled_key(namespace_seed, "object", &[xxhash_rust::xxh3::xxh3_64(path.as_bytes())])
}

/// Chris Doty-Humphrey's SFC64, as numpy's `SFC64` bit generator steps it: `(a, b, c)`
/// and a counter, 64 bits each.
pub struct Sfc64 {
    s: [u64; 4],
}

impl Sfc64 {
    /// The state for `seed`: `a`, `b`, `c` the first three SplitMix64 outputs from `seed`, the
    /// counter 1, then twelve outputs discarded (numpy seeds it so, from its own seed
    /// sequence).
    pub fn new(seed: u64) -> Sfc64 {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut g = Sfc64 { s: [next(), next(), next(), 1] };
        for _ in 0..12 {
            g.next_u64();
        }
        g
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let tmp = s[0].wrapping_add(s[1]).wrapping_add(s[3]);
        s[3] = s[3].wrapping_add(1);
        s[0] = s[1] ^ (s[1] >> 11);
        s[1] = s[2].wrapping_add(s[2] << 3);
        s[2] = s[2].rotate_left(24).wrapping_add(tmp);
        tmp
    }

    /// The next `out.len()` bytes of the stream, each output little-endian.
    pub fn fill(&mut self, out: &mut [u8]) {
        let mut words = out.chunks_exact_mut(8);
        for w in &mut words {
            w.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        let tail = words.into_remainder();
        if !tail.is_empty() {
            let n = tail.len();
            tail.copy_from_slice(&self.next_u64().to_le_bytes()[..n]);
        }
    }
}

/// Two streams' next bytes, `a`'s into `oa` and `b`'s into `ob`, each as `fill` makes it: their
/// common whole words made in lockstep, two independent chains a step (A4: 1.36 times one
/// stream's rate in `fill_range` on one core), the rest of each alone.
pub fn fill_pair(a: &mut Sfc64, b: &mut Sfc64, oa: &mut [u8], ob: &mut [u8]) {
    let words = oa.len().min(ob.len()) / 8;
    let (ha, ta) = oa.split_at_mut(words * 8);
    let (hb, tb) = ob.split_at_mut(words * 8);
    for (wa, wb) in ha.chunks_exact_mut(8).zip(hb.chunks_exact_mut(8)) {
        let (x, y) = (a.next_u64(), b.next_u64());
        wa.copy_from_slice(&x.to_le_bytes());
        wb.copy_from_slice(&y.to_le_bytes());
    }
    a.fill(ta);
    b.fill(tb);
}

/// The stream bytes in each 4 KiB piece under compression ratio `compress`.
pub fn random_per_piece(compress: u64) -> usize {
    PIECE.div_ceil(compress.max(1) as usize)
}

/// The largest compression ratio a piece holds: one stream byte in 4 KiB.
pub const MAX_COMPRESS: u64 = PIECE as u64;

/// The ratio `compress` makes, `4096 / ⌈4096 / C⌉`: `C` itself when it divides 4096 (1, 2, 4,
/// …), near it otherwise (3 makes 2.9985, 1000 makes 819.2).
pub fn achieved_compress(compress: u64) -> f64 {
    PIECE as f64 / random_per_piece(compress) as f64
}

/// A block being made in order: the block offset of its next byte, and the generator there
/// (with what is left of the last output, for a range that ended inside one).
struct Cursor {
    seed: u64,
    at: usize,
    g: Sfc64,
    spare: [u8; 8],
    spare_at: usize,
}

impl Cursor {
    fn new(seed: u64) -> Cursor {
        Cursor { seed, at: 0, g: Sfc64::new(seed), spare: [0; 8], spare_at: 8 }
    }

    /// The next `out.len()` bytes of the stream.
    fn stream(&mut self, out: &mut [u8]) {
        let k = (8 - self.spare_at).min(out.len());
        out[..k].copy_from_slice(&self.spare[self.spare_at..self.spare_at + k]);
        self.spare_at += k;
        let rest = &mut out[k..];
        let mut words = rest.chunks_exact_mut(8);
        for w in &mut words {
            w.copy_from_slice(&self.g.next_u64().to_le_bytes());
        }
        let tail = words.into_remainder();
        if !tail.is_empty() {
            let n = tail.len();
            self.spare = self.g.next_u64().to_le_bytes();
            tail.copy_from_slice(&self.spare[..n]);
            self.spare_at = n;
        }
    }

    /// The block's next `out.len()` bytes: per 4 KiB piece, `r` stream bytes then `FILL`.
    fn fill(&mut self, r: usize, out: &mut [u8]) {
        if r == PIECE {
            self.stream(out);
            self.at += out.len();
            return;
        }
        let mut done = 0;
        while done < out.len() {
            let off = self.at % PIECE;
            let k = if off < r { (r - off).min(out.len() - done) } else { (PIECE - off).min(out.len() - done) };
            if off < r {
                self.stream(&mut out[done..done + k]);
            } else {
                out[done..done + k].fill(FILL);
            }
            self.at += k;
            done += k;
        }
    }
}

/// Generates block content: a block read in order from its start is made in place as it is
/// read (a container's samples, which start anywhere in a block); any other sub-block range
/// comes from a one-block cache.
pub struct Filler {
    compress: u64,
    cache_seed: Option<u64>,
    cache: Vec<u8>,
    scratch: Vec<u8>,
    cursor: Option<Cursor>,
    skip: [u8; 512],
}

/// The most a block being made in order is stepped over to a range further on (a container's
/// framing between two samples) rather than the whole block made into the cache.
const SKIP: usize = 64 << 10;

impl Filler {
    pub fn new(compress: u64) -> Self {
        Filler { compress: compress.max(1), cache_seed: None, cache: Vec::new(), scratch: Vec::new(), cursor: None, skip: [0; 512] }
    }



    /// The first `out.len()` bytes (≤ 1 MiB) of the block seeded `seed`.
    pub fn fill_block(&mut self, seed: u64, out: &mut [u8]) {
        Self::generate(self.compress, seed, out, &mut self.scratch)
    }

    /// The block's layout: piece `k` holds stream bytes `[k·R, k·R + R)` and then `FILL`, so a
    /// prefix needs only the stream bytes of its own pieces.
    fn generate(compress: u64, seed: u64, out: &mut [u8], scratch: &mut Vec<u8>) {
        debug_assert!(out.len() as u64 <= BLOCK);
        if out.is_empty() {
            return;
        }
        let mut g = Sfc64::new(seed);
        let r = random_per_piece(compress);
        if r == PIECE {
            g.fill(out);
            return;
        }
        let pieces = out.len().div_ceil(PIECE);
        let last = out.len() - (pieces - 1) * PIECE;
        scratch.resize((pieces - 1) * r + r.min(last), 0);
        g.fill(scratch);
        for (k, piece) in out.chunks_mut(PIECE).enumerate() {
            let n = r.min(piece.len());
            piece[..n].copy_from_slice(&scratch[k * r..k * r + n]);
            piece[n..].fill(FILL);
        }
    }

    /// Fill `buf` with the content at logical `offset` under `seed_of(block)`.
    pub fn fill_range(&mut self, seed_of: impl Fn(u64) -> u64, offset: u64, buf: &mut [u8]) {
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset + done as u64;
            let block = pos / BLOCK;
            let in_block = (pos % BLOCK) as usize;
            let n = ((BLOCK as usize) - in_block).min(buf.len() - done);
            let seed = seed_of(block);
            // a container's next sample, a little past the last: the framing between skipped
            let next = matches!(&self.cursor, Some(c) if c.seed == seed && c.at <= in_block && in_block - c.at <= SKIP);
            if in_block == 0 && n as u64 == BLOCK && buf.len() - done >= 2 * n && self.compress == 1 {
                // two whole blocks of stream bytes in a row: their streams made in lockstep (A4;
                // under compression the pieces' layout costs as much, and lockstep gains nothing)
                let (a, b) = buf[done..done + 2 * n].split_at_mut(n);
                fill_pair(&mut Sfc64::new(seed), &mut Sfc64::new(seed_of(block + 1)), a, b);
                done += 2 * n;
                continue;
            } else if in_block == 0 && n as u64 == BLOCK {
                self.fill_block(seed, &mut buf[done..done + n]);
            } else if next || in_block == 0 {
                let r = random_per_piece(self.compress);
                if !next {
                    self.cursor = Some(Cursor::new(seed));
                }
                let c = self.cursor.as_mut().unwrap();
                while c.at < in_block {
                    let k = (in_block - c.at).min(self.skip.len());
                    c.fill(r, &mut self.skip[..k]);
                }
                c.fill(r, &mut buf[done..done + n]);
            } else {
                if self.cache_seed != Some(seed) || self.cache.len() < in_block + n {
                    self.cache.resize(BLOCK as usize, 0);
                    Self::generate(self.compress, seed, &mut self.cache[..], &mut self.scratch);
                    self.cache_seed = Some(seed);
                }
                buf[done..done + n].copy_from_slice(&self.cache[in_block..in_block + n]);
            }
            done += n;
        }
    }
}

// ---------------------------------------------------------------- manifest

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub manifest_version: u64,
    /// `writing` from before the first file, `complete` once the last is (neither hashed).
    #[serde(default)]
    pub state: String,
    /// The resolved dataset definition: the `datasets` entry with parameters substituted,
    /// `doc` removed, canonical key order.
    pub dataset: Value,
    pub payload: PayloadSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<Value>,
    #[serde(default)]
    pub provenance: Value,
    /// While `writing`: what is not yet written and flushed (`unfinished`, id ranges), the
    /// counts so far, and when it was recorded; absent once `complete`.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub progress: Value,
}

/// The manifest `what` at `path`: that there is none, and that it cannot be read, are two things.
fn read_manifest(path: &Path, what: &str) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| match path.try_exists() {
        Ok(false) => format!("no {what} at {}", path.display()),
        _ => format!("cannot read the {what} {}", path.display()),
    })
}

/// Whether `e` is that no manifest is there.
pub fn no_manifest(e: &anyhow::Error) -> bool {
    e.to_string().starts_with("no ")
}

/// The name a dataset's manifest is written under before it is renamed, less the writer's pid.
pub const MANIFEST_TMP: &str = ".aeiou-dataset.json.tmp.";

/// The seconds after which a manifest still under its temporary name is no datagen's in hand: one
/// is written, flushed, and renamed at once.
pub const MANIFEST_TMP_SECS: f64 = 60.0;

/// The temporary manifest at `path`, by its name: the seconds since it was written.
pub fn temporary_age(path: &Path) -> Option<f64> {
    path.file_name()?.to_str()?.strip_prefix(MANIFEST_TMP)?;
    let at = std::fs::symlink_metadata(path).and_then(|m| m.modified()).ok()?;
    Some(match at.elapsed() {
        Ok(d) => d.as_secs_f64(),
        Err(e) => -e.duration().as_secs_f64(),
    })
}

/// Remove the temporary manifests in `dir` that datagens killed as they wrote one left there.
pub fn remove_killed_manifests(dir: &Path) {
    for p in std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()) {
        if temporary_age(&p).is_some_and(|a| a >= MANIFEST_TMP_SECS) {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl Manifest {
    pub fn normative(&self) -> Value {
        let mut m = json!({
            "manifest_version": self.manifest_version,
            "dataset": self.dataset,
            "payload": serde_json::to_value(&self.payload).unwrap(),
        });
        if let Some(f) = &self.format {
            m["format"] = f.clone();
        }
        m
    }

    /// While `writing`: the id ranges not yet written and flushed, as recorded.
    pub fn unfinished(&self) -> Vec<(i64, i64)> {
        self.progress["unfinished"].as_array().into_iter().flatten().filter_map(|x| Some((x[0].as_i64()?, x[1].as_i64()?))).collect()
    }

    /// The dataset id: SHA-256 of the canonical normative content.
    pub fn id(&self) -> String {
        canon::sha256_hex(&self.normative())
    }

    pub fn read(dir: &Path) -> Result<Manifest> {
        let path = dir.join(MANIFEST_NAME);
        let text = read_manifest(&path, "manifest")?;
        Manifest::parse(&text, &path.display().to_string())
    }

    /// The manifest object at the root `rest` of an object store.
    pub fn read_object(store: &crate::object::Store, rest: &str) -> Result<Manifest> {
        let key = join_key(rest, MANIFEST_NAME);
        let what = store.show(&key);
        let bytes = store.get(&key)?.ok_or_else(|| anyhow!("no manifest at {what}"))?;
        Manifest::parse(&String::from_utf8_lossy(&bytes), &what)
    }

    fn parse(text: &str, what: &str) -> Result<Manifest> {
        let m: Manifest = serde_json::from_str(text).with_context(|| format!("{what}: not a manifest"))?;
        if m.manifest_version != MANIFEST_VERSION {
            bail!("{what}: manifest_version {} (this runner writes {})", m.manifest_version, MANIFEST_VERSION);
        }
        Ok(m)
    }

    /// One `PUT` at the root `rest` of an object store, which no reader sees half written.
    pub fn write_object(&self, store: &crate::object::Store, rest: &str) -> Result<String> {
        let key = join_key(rest, MANIFEST_NAME);
        store.put(&key, serde_json::to_string_pretty(self)?.into_bytes())?;
        Ok(store.show(&key))
    }

    /// Written to a temporary name and renamed into place (`schema/README.md` §6).
    pub fn write(&self, dir: &Path) -> Result<PathBuf> {
        let path = dir.join(MANIFEST_NAME);
        let tmp = dir.join(format!("{MANIFEST_TMP}{}", std::process::id()));
        let text = serde_json::to_string_pretty(self)?;
        replace_durably(&tmp, &path, text.as_bytes())?;
        Ok(path)
    }
}

/// Write `bytes` to `tmp`, flushed to stable storage, rename it to `path`, and flush the
/// directory, so a manifest that says `complete` is there after a crash, as it was before
/// (RC1 review, R68: the file system's ordering was all it had). A directory the file
/// system cannot flush (EINVAL) is left to it. A write that fails takes `tmp` back.
pub(crate) fn replace_durably(tmp: &Path, path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let placed = (|| {
        let mut f = std::fs::File::create(tmp).with_context(|| format!("writing {}", tmp.display()))?;
        f.write_all(bytes).and_then(|_| f.sync_all()).with_context(|| format!("writing {}", tmp.display()))?;
        crate::saved::close(f).with_context(|| format!("closing {}", tmp.display()))?;
        std::fs::rename(tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))
    })();
    if placed.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    placed?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    match std::fs::File::open(dir).and_then(|d| d.sync_all()) {
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => Ok(()),
        r => r.with_context(|| format!("flushing {}", dir.display())),
    }
}

/// `name` below the key `rest` (`""`: at the endpoint's prefix itself).
pub fn join_key(rest: &str, name: &str) -> String {
    if rest.is_empty() { name.to_string() } else { format!("{rest}/{name}") }
}

/// The dataset's root directory relative to the run root (`schema/README.md` §6): the
/// constant directory prefix of its pattern; the directory of an `array` file.
pub fn dataset_root(ast: &Ast, name: &str) -> Result<String> {
    let d = ast.datasets.get(name).ok_or_else(|| anyhow!("no dataset `{name}`"))?;
    match d.layout {
        Layout::Array => Ok(match d.pattern.rfind('/') {
            Some(i) => d.pattern[..i].to_string(),
            None => String::new(),
        }),
        _ => Ok(Pattern::parse(&d.pattern)?.root().to_string()),
    }
}

/// One rank of the run that wrote a namespace: where it ran and which GPU ids it owned.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RankRecord {
    pub rank: i64,
    pub host: String,
    /// `[lo, hi)` of global GPU ids.
    pub gpus: [i64; 2],
}

/// `.aeiou-namespace.json` at a namespace root, written by the run that created the
/// objects there, read by a run that declares those namespaces `input` (V14).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamespaceManifest {
    pub manifest_version: u64,
    /// The resolved definition of every namespace at this root (`pattern`, `fields`, `seed`
    /// with parameters substituted, canonical key order), by name.
    pub namespaces: BTreeMap<String, Value>,
    pub abstract_name: String,
    pub ast_sha256: String,
    pub seed: u64,
    pub gpus: i64,
    pub params: Value,
    pub ranks: Vec<RankRecord>,
    /// Unix seconds, fractional.
    pub started: f64,
    pub finished: f64,
    pub bytes_written: u64,
}

impl NamespaceManifest {
    pub fn read(dir: &Path) -> Result<NamespaceManifest> {
        let path = dir.join(NAMESPACE_MANIFEST_NAME);
        let text = read_manifest(&path, "namespace manifest")?;
        NamespaceManifest::parse(&text, &path.display().to_string())
    }

    /// The manifest object at the root `rest` of an object store.
    pub fn read_object(store: &crate::object::Store, rest: &str) -> Result<NamespaceManifest> {
        let key = join_key(rest, NAMESPACE_MANIFEST_NAME);
        let what = store.show(&key);
        let bytes = store.get(&key)?.ok_or_else(|| anyhow!("no namespace manifest at {what}"))?;
        NamespaceManifest::parse(&String::from_utf8_lossy(&bytes), &what)
    }

    fn parse(text: &str, what: &str) -> Result<NamespaceManifest> {
        let m: NamespaceManifest = serde_json::from_str(text).with_context(|| format!("{what}: not a namespace manifest"))?;
        if m.manifest_version != NAMESPACE_MANIFEST_VERSION {
            bail!("{what}: manifest_version {} (this runner writes {})", m.manifest_version, NAMESPACE_MANIFEST_VERSION);
        }
        Ok(m)
    }

    /// One `PUT` at the root `rest` of an object store, which no reader sees half written.
    pub fn write_object(&self, store: &crate::object::Store, rest: &str) -> Result<String> {
        let key = join_key(rest, NAMESPACE_MANIFEST_NAME);
        store.put(&key, serde_json::to_string_pretty(self)?.into_bytes())?;
        Ok(store.show(&key))
    }

    pub fn write(&self, dir: &Path) -> Result<PathBuf> {
        let path = dir.join(NAMESPACE_MANIFEST_NAME);
        let tmp = dir.join(format!("{NAMESPACE_MANIFEST_NAME}.tmp.{}", std::process::id()));
        replace_durably(&tmp, &path, serde_json::to_string_pretty(self)?.as_bytes())?;
        Ok(path)
    }

    /// The host that wrote GPU id `gpu`, if recorded.
    pub fn host_of_gpu(&self, gpu: i64) -> Option<&str> {
        self.ranks.iter().find(|r| gpu >= r.gpus[0] && gpu < r.gpus[1]).map(|r| r.host.as_str())
    }
}

/// The resolved definition of namespace `name` for the manifest: `pattern`, `fields`, and
/// `seed`, which fix the names and the content. `size` is each abstract's own model of the
/// objects (`as_written` for the writer, an expression for a reader, V4) and is not
/// compared; `doc` and `input` are not either (the writer declares the namespace without
/// `input`, the reader with it), nor `protocol` (where it lives, not what it is).
pub fn resolved_namespace(doc: &Value, name: &str, cfg: &Config) -> Result<Value> {
    let entry = doc
        .get("namespaces")
        .and_then(|d| d.get(name))
        .ok_or_else(|| anyhow!("no namespace `{name}` in the abstract"))?;
    let values = param_values(doc, cfg)?;
    let mut v = substitute(entry, &values)?;
    bind_pattern(&mut v, &values)?;
    if let Some(o) = v.as_object_mut() {
        o.remove("doc");
        o.remove("input");
        o.remove("same_run");
        o.remove("size");
        o.remove("protocol");
    }
    let bytes = canon::canonical(&v);
    Ok(serde_json::from_slice(&bytes)?)
}

/// A namespace's root directory relative to the run root.
pub fn namespace_root(ast: &Ast, name: &str) -> Result<String> {
    let n = ast.namespaces.get(name).ok_or_else(|| anyhow!("no namespace `{name}`"))?;
    Ok(Pattern::parse(&n.pattern)?.root().to_string())
}

/// A parameter's default in JSON, as `ast.rs`'s `one_kind` has it: an array that holds a float is an
/// array of floats.
fn one_kind(v: Value) -> Value {
    match v {
        Value::Array(a) if a.iter().any(Value::is_f64) => Value::Array(a.into_iter().map(|x| if x.is_number() { json!(x.as_f64()) } else { x }).collect()),
        v => v,
    }
}

/// A distribution with each number that can only be a fraction (`sigma`, `s`, `fraction`, a `weight`)
/// written as one, and an empirical one's `weights` as integers when all of them are and as floats
/// otherwise: the draw is the same however they are written, and so are the ids (RC5).
fn dist_numbers(v: &mut Value) {
    let Value::Object(o) = v else { return };
    for (k, x) in o.iter_mut() {
        match (k.as_str(), &mut *x) {
            ("sigma" | "s" | "fraction" | "weight", Value::Number(n)) => *x = json!(n.as_f64()),
            ("weights", Value::Array(a)) => {
                let ints: Option<Vec<i64>> = a.iter().map(|w| w.as_i64().or_else(|| w.as_f64().and_then(crate::eval::integral))).collect();
                *x = match ints {
                    Some(ints) => json!(ints),
                    None => Value::Array(a.iter().map(|w| if w.is_number() { json!(w.as_f64()) } else { w.clone() }).collect()),
                };
            }
            ("mixture", Value::Array(arms)) => arms.iter_mut().for_each(dist_numbers),
            _ => dist_numbers(x),
        }
    }
}

/// The parameter values in effect as JSON, for substitution and provenance.
pub fn param_values(doc: &Value, cfg: &Config) -> Result<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    let mut defaults = BTreeMap::new();
    if let Some(params) = doc.get("params").and_then(|p| p.as_object()) {
        for (k, p) in params {
            // the value a given one is held to (`keep_number_json`), and the default, if any
            let (exemplar, value) = match p.get("default") {
                // a storage-reported value (contract 0.11): the number the storage gave
                Some(d) if d.get("from").is_some() => {
                    let fallback = d.get("fallback").cloned().unwrap_or(Value::Null);
                    let of = d.get("of").and_then(|v| v.as_str()).unwrap_or("");
                    let v = cfg.st_blksize.get(of).map_or_else(|| fallback.clone(), |n| json!(n));
                    (fallback, Some(v))
                }
                Some(d) => {
                    let d = one_kind(d.clone());
                    (d.clone(), Some(d))
                }
                // a required parameter (contract 0.11): its declared kind
                None => (
                    match (p.get("kind").and_then(|v| v.as_str()), p.get("items").and_then(|v| v.as_str())) {
                        (Some("int"), _) => json!(0),
                        (Some("float"), _) => json!(0.5),
                        (Some("array"), Some("int")) => json!([0]),
                        (Some("array"), Some("float")) => json!([0.5]),
                        _ => Value::Null,
                    },
                    None,
                ),
            };
            defaults.insert(k.as_str(), exemplar);
            if let Some(v) = value {
                out.insert(k.clone(), v);
            }
        }
    }
    // an integral float where the default is an integer is that integer, and the other way, as `Params::new`
    // has it: the resolved definition, and the dataset id, are those of the integer
    let keep = |name: &str, v: Value| match defaults.get(name) {
        Some(d) => crate::eval::keep_number_json(name, d, v),
        None => Ok(v),
    };
    for set in &cfg.sets {
        for name in set.states.keys().filter(|n| !set.keep.contains(*n)) {
            match set.values.get(name) {
                Some(v) => out.insert(name.clone(), keep(name, v.clone())?),
                None => out.remove(name),
            };
        }
    }
    for (name, text) in &cfg.overrides {
        let v = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.clone()));
        out.insert(name.clone(), keep(name, v)?);
    }
    out.values_mut().for_each(dist_numbers);
    // the run's scale (contract 0.32): `replicas` the command line's, `gpus` replicas × tp × pp,
    // `tp` and `pp` declared parameters (default 1) when the abstract declares them, as `eval::Scale`
    let dim = |name: &str| out.get(name).and_then(|v| v.as_i64()).unwrap_or(1);
    let gpus = cfg.replicas * dim("tp") * dim("pp");
    out.insert("replicas".into(), json!(cfg.replicas));
    out.insert("gpus".into(), json!(gpus));
    Ok(out)
}

/// The resolved definition of dataset `name`: its `datasets` entry with every `{"param": x}`
/// replaced by the value in effect and `doc` removed, in canonical key order.
pub fn resolved_dataset(doc: &Value, name: &str, cfg: &Config) -> Result<Value> {
    let entry = doc
        .get("datasets")
        .and_then(|d| d.get(name))
        .ok_or_else(|| anyhow!("no dataset `{name}` in the abstract"))?;
    let values = param_values(doc, cfg)?;
    let mut v = substitute(entry, &values)?;
    bind_pattern(&mut v, &values)?;
    if let Some(o) = v.as_object_mut() {
        o.remove("doc");
        o.remove("protocol");
    }
    let bytes = canon::canonical(&v);
    Ok(serde_json::from_slice(&bytes)?)
}

/// The entry's `pattern` with each parameter divisor replaced by its value (contract 0.10),
/// so the definition, and the dataset id, say which width the names were made at; a pattern
/// without parameters is unchanged.
fn bind_pattern(v: &mut Value, values: &BTreeMap<String, Value>) -> Result<()> {
    if let Some(Value::String(src)) = v.get_mut("pattern") {
        let bound = Pattern::parse(src)?.bind(|name| {
            values.get(name).and_then(|x| x.as_i64()).ok_or_else(|| anyhow!("parameter `{name}` has no integer value"))
        })?;
        *src = bound.source;
    }
    Ok(())
}

fn substitute(v: &Value, values: &BTreeMap<String, Value>) -> Result<Value> {
    Ok(match v {
        Value::Object(o) => {
            if o.len() == 1 {
                if let Some(Value::String(name)) = o.get("param") {
                    return values.get(name).cloned().ok_or_else(|| anyhow!("param `{name}` has no value"));
                }
            }
            let mut out = serde_json::Map::new();
            for (k, x) in o {
                out.insert(k.clone(), substitute(x, values)?);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(|x| substitute(x, values)).collect::<Result<_>>()?),
        x => x.clone(),
    })
}

/// Whether two JSON values are one but for how an equal number is written, `100` and `100.0`
/// (`schema/README.md` §6, "Numbers by value"): a manifest's definition against a run's. Numbers of
/// two values never are, an integer past 2^53 and the float nearest it among them.
pub fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let int = |n: &serde_json::Number| n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from));
            // (no saturation: a JSON number past i128 is in neither range)
            let whole = |f: f64| (f.fract() == 0.0 && f.abs() < 1e30).then_some(f as i128);
            match (int(x), int(y)) {
                (Some(x), Some(y)) => x == y,
                (Some(i), None) => y.as_f64().and_then(whole) == Some(i),
                (None, Some(i)) => x.as_f64().and_then(whole) == Some(i),
                (None, None) => x == y,
            }
        }
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, a)| y.get(k).is_some_and(|b| same(a, b))),
        _ => a == b,
    }
}

/// Field-by-field differences between two JSON values, as `path: a != b` lines, numbers by value
/// (`same`).
pub fn diff(a: &Value, b: &Value, path: &str, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys {
                let p = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                match (x.get(k), y.get(k)) {
                    (Some(a), Some(b)) => diff(a, b, &p, out),
                    (Some(a), None) => out.push(format!("{p}: {a} vs (absent)")),
                    (None, Some(b)) => out.push(format!("{p}: (absent) vs {b}")),
                    (None, None) => {}
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (a, b)) in x.iter().zip(y).enumerate() {
                diff(a, b, &format!("{path}[{i}]"), out);
            }
        }
        _ => {
            if !same(a, b) {
                out.push(format!("{path}: {a} vs {b}"));
            }
        }
    }
}

/// The parameter values a `Params` resolved to, as JSON, for the manifest's provenance.
pub fn params_json(doc: &Value, cfg: &Config, _params: &Params) -> Result<Value> {
    Ok(Value::Object(param_values(doc, cfg)?.into_iter().collect()))
}

/// Why `aeiou run --write-compress` would change no byte of this abstract, or none when it would:
/// the ratio shapes the bytes the runner makes up, and a namespace's declared content (contract
/// 0.41) is its words. What counts is a namespace some `write` names, not one that holds
/// directories alone; a write whose handle is not read off the document counts, and so does a
/// `state`, whose files must be those datagen wrote at the ratio.
pub fn no_ratio(loaded: &crate::Loaded) -> Option<&'static str> {
    use crate::ast::{Expr, ExprLike, ExprNode, Handle, Node};
    use crate::trace::LineOp;
    /// The namespaces `v` may name, `None` among them where the document does not say.
    fn value<'a>(v: &'a ExprLike, lets: &'a BTreeMap<String, ExprLike>, seen: &mut Vec<&'a str>, out: &mut Vec<Option<&'a str>>) {
        match v {
            ExprLike::Handle(h) => handle(h, lets, seen, out),
            ExprLike::Expr(Expr::Node(n)) => match n.as_ref() {
                ExprNode::Ref(name) | ExprNode::At { name, .. } => binding(name, lets, seen, out),
                ExprNode::Cond(c) => [&c.then, &c.otherwise].into_iter().for_each(|a| value(a, lets, seen, out)),
                ExprNode::Table(t) => t.arms().for_each(|a| value(a, lets, seen, out)),
                _ => out.push(None),
            },
            _ => out.push(None),
        }
    }
    fn handle<'a>(h: &'a Handle, lets: &'a BTreeMap<String, ExprLike>, seen: &mut Vec<&'a str>, out: &mut Vec<Option<&'a str>>) {
        match h {
            Handle::Object { namespace, .. } => out.push(Some(namespace)),
            Handle::Ref(name) => binding(name, lets, seen, out),
            _ => out.push(None),
        }
    }
    fn binding<'a>(name: &'a str, lets: &'a BTreeMap<String, ExprLike>, seen: &mut Vec<&'a str>, out: &mut Vec<Option<&'a str>>) {
        if !seen.contains(&name) {
            seen.push(name);
            match lets.get(name) {
                Some(v) => value(v, lets, seen, out),
                None => out.push(None),
            }
        }
    }
    fn traced(op: &LineOp) -> bool {
        match op {
            LineOp::Write { .. } => true,
            LineOp::Submit { ops } => ops.iter().any(traced),
            _ => false,
        }
    }
    let ast = &loaded.ast;
    if ast.namespaces.values().any(|n| n.state == Some(true)) || loaded.traces.values().any(|t| t.lines.iter().any(|l| traced(&l.op))) {
        return None;
    }
    // names are bound once in a document (V38), so a handle's is found wherever it is bound
    let found = std::cell::RefCell::new((BTreeMap::new(), Vec::new()));
    ast.any_node(&|n| {
        match n {
            Node::Let { name, value } => {
                found.borrow_mut().0.insert(name.clone(), value.clone());
            }
            Node::Write { file, .. } => found.borrow_mut().1.push(file.clone()),
            _ => {}
        }
        false
    });
    let (lets, writes) = found.into_inner();
    if writes.is_empty() {
        return Some("the abstract writes no file, so there is no byte to compress");
    }
    let mut named = Vec::new();
    for h in &writes {
        handle(h, &lets, &mut Vec::new(), &mut named);
    }
    let declared = |n: &str| ast.namespaces.get(n).is_some_and(|n| n.content.is_some());
    named.iter().all(|n| n.is_some_and(declared)).then_some("every namespace this abstract writes declares its content, whose bytes no compression ratio changes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    #[test]
    fn block_prefix_is_chunk_size_independent() {
        let mut f = Filler::new(1);
        let mut full = vec![0u8; BLOCK as usize];
        f.fill_block(42, &mut full);
        let mut head = vec![0u8; 4096];
        f.fill_block(42, &mut head);
        assert_eq!(&full[..4096], &head[..]);
        let mut other = vec![0u8; 4096];
        f.fill_block(43, &mut other);
        assert_ne!(&head[..], &other[..]);
        // a sub-block range through the cache
        let mut mid = vec![0u8; 10000];
        f.fill_range(|_| 42, 5000, &mut mid);
        assert_eq!(&full[5000..15000], &mid[..]);
    }

    #[test]
    fn ranges_with_gaps_between_them_are_the_blocks_bytes() {
        // a container's samples: ranges in order with framing skipped between, near and far
        let mut whole = vec![0u8; 2 * BLOCK as usize];
        let mut f = Filler::new(2);
        f.fill_block(5, &mut whole[..BLOCK as usize]);
        f.fill_block(6, &mut whole[BLOCK as usize..]);
        let seed_of = |b: u64| 5 + b;
        let mut f = Filler::new(2);
        let mut at = 12usize;
        for (len, gap) in [(5000usize, 16usize), (70_000, 4), (3, 300_000), (900_000, 1), (100, 0), (8192, 70_000)] {
            if at + len > whole.len() {
                break;
            }
            let mut got = vec![0u8; len];
            f.fill_range(seed_of, at as u64, &mut got);
            assert_eq!(got, &whole[at..at + len], "at {at}");
            at += len + gap;
        }
    }

    /// A range over several whole blocks (a large write, a file datagen makes) is each block's
    /// bytes as `fill_block` makes it alone, at every compression and wherever the range begins:
    /// blocks made two at a time in lockstep (A4) change no byte.
    #[test]
    fn a_range_over_several_blocks_is_each_block_made_alone() {
        let b = BLOCK as usize;
        for c in [1u64, 2, 3, 4, 7, 1000, MAX_COMPRESS] {
            let seed_of = |k: u64| 7 * k + 3;
            let mut whole = vec![0u8; 6 * b];
            let mut one = Filler::new(c);
            for k in 0..6 {
                one.fill_block(seed_of(k as u64), &mut whole[k * b..(k + 1) * b]);
            }
            for (at, len) in [(0, 6 * b), (0, 5 * b), (0, 2 * b + 9), (b - 100, 3 * b), (17, 6 * b - 17), (2 * b, 3 * b), (b, b)] {
                let mut got = vec![0u8; len];
                Filler::new(c).fill_range(seed_of, at as u64, &mut got);
                assert!(got == whole[at..at + len], "compress {c}: {len} bytes at {at}");
            }
        }
    }

    #[test]
    fn units_are_sets_of_near_sizes_within_a_group() {
        // equal sizes, or D = 1, or files of several samples: `id div D`
        let mut u = Units::new(3, true);
        assert!((0..100).all(|i| u.unit(i, |_| Ok(7)).unwrap() == i / 3));
        let mut u = Units::new(1, true);
        assert!((0..100).all(|i| u.unit(i, |i| Ok(1000 - i)).unwrap() == i));
        let mut u = Units::new(2, false);
        assert!((0..100).all(|i| u.unit(i, |_| bail!("not drawn")).unwrap() == i / 2));
        // decreasing sizes: each group of 16 ids reversed, sets of the two nearest
        let mut u = Units::new(2, true);
        let size = |i: u64| Ok(10_000 - i);
        for i in 0..64 {
            let (g, k) = (i / 16, i % 16);
            assert_eq!(u.unit(i, size).unwrap(), g * DEDUPE_SETS + (15 - k) / 2, "id {i}");
        }
        // asked out of order, the same units (the group is drawn again)
        assert_eq!(u.unit(3, size).unwrap(), (15 - 3) / 2);
        // a draw that fails is the datagen's error
        let mut u = Units::new(2, true);
        assert!(u.unit(5, |i| if i == 9 { bail!("bad draw") } else { Ok(i) }).is_err());
    }

    #[test]
    fn a_range_read_in_order_is_the_blocks_bytes() {
        // a container's payload: ranges of odd lengths back to back over block boundaries,
        // made in place by the cursor, against whole blocks; then a jump back through the cache
        for c in [1u64, 2, 3, 7] {
            let seed_of = |b: u64| 100 + b;
            let mut whole = vec![0u8; 3 * BLOCK as usize];
            let mut f = Filler::new(c);
            for b in 0..3 {
                f.fill_block(seed_of(b as u64), &mut whole[b * BLOCK as usize..(b + 1) * BLOCK as usize]);
            }
            let mut f = Filler::new(c);
            let mut got = vec![0u8; whole.len()];
            let (mut at, mut k) = (0usize, 1usize);
            while at < got.len() {
                let n = (k * 7919 % 300_001 + 1).min(got.len() - at);
                f.fill_range(seed_of, at as u64, &mut got[at..at + n]);
                at += n;
                k += 1;
            }
            assert!(got == whole, "C={c}");
            let mut back = vec![0u8; 5000];
            f.fill_range(seed_of, BLOCK + 123, &mut back);
            assert_eq!(&back[..], &whole[BLOCK as usize + 123..BLOCK as usize + 5123], "C={c}");
        }
    }

    #[test]
    fn compression_fills_every_piece() {
        for c in [2u64, 3, 4] {
            let r = random_per_piece(c);
            let mut f = Filler::new(c);
            let mut b = vec![0u8; BLOCK as usize];
            f.fill_block(7, &mut b);
            for piece in b.chunks(PIECE) {
                assert!(piece[r..].iter().all(|&x| x == FILL), "C={c}");
                assert!(piece[..r].iter().any(|&x| x != FILL), "C={c}");
            }
            // the stream continues from piece to piece, and a prefix is the block's prefix
            let mut s = vec![0u8; 2 * r];
            Sfc64::new(7).fill(&mut s);
            assert_eq!(&b[..r], &s[..r]);
            assert_eq!(&b[PIECE..PIECE + r], &s[r..]);
            let mut head = vec![0u8; 5000];
            f.fill_block(7, &mut head);
            assert_eq!(&b[..5000], &head[..]);
        }
    }

    /// The bytes numpy's `SFC64` makes from the same state (`builder/tests/test_payload.py`
    /// pins the same values): the first outputs for seed 0 and the SHA-256 of whole blocks.
    #[test]
    fn the_stream_and_blocks_are_pinned() {
        let mut g = Sfc64::new(0);
        let first: Vec<u64> = (0..3).map(|_| g.next_u64()).collect();
        assert_eq!(first, PINNED_FIRST);
        for (c, want) in PINNED_BLOCKS {
            let mut b = vec![0u8; BLOCK as usize];
            Filler::new(c).fill_block(0x1234_5678_9ABC_DEF0, &mut b);
            let hex: String = sha2::Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect();
            assert_eq!(hex, want, "C={c}");
        }
    }

    const PINNED_FIRST: [u64; 3] = [0xeaf7_3661_f5e1_80bc, 0xbc90_4e12_62de_1088, 0x0653_8b07_830a_ee11];
    const PINNED_BLOCKS: [(u64, &str); 3] = [
        (1, "a2eb20e7d329c5ec5dddb0ccd476a040aea1b465701f0a7e1ec8d998a5804258"),
        (2, "931796b308ff3de12bbecbb615e24e832ed6d21449decda560b566d4fc5e746b"),
        (3, "f3d76909654cbbbe2e2f4daeba766978879f046852302ac27e63c6a99b1b2612"),
    ];
}

//! `aeiou run`: execute an abstract against a directory with a blocking backend. One OS thread
//! per actor instance, one per loader worker, one per `parallel` sub-actor, the last kept in a
//! pool by the actor that forks them (`Pool`) so a `parallel` inside a loop does not spawn its
//! threads afresh on every iteration (the `sync`
//! fidelity reference of `PROJECT_BRIEF.md` §5, *Backend order*: literally what a PyTorch
//! worker does). The VM of `vm.rs` walks the body; this module is its `Sink`: it issues each
//! op through the backend, times it, checks the result structurally (byte counts, expected
//! errnos, entry counts), sums the fingerprint, and implements the control nodes: `compute`
//! sleeps, `barrier` goes to the coordinator, a `loader` is `workers` threads feeding an
//! ordered channel of `workers × prefetch` slots that `take` drains in batch order, and
//! `channel`/`put`/`take` are the general form.
//!
//! Startup checks: every dataset's `.aeiou-dataset.json` matches the resolved definition
//! (`schema/README.md` §6); namespace roots are empty (or `--clean-namespaces`); barrier
//! participants are counted statically. Measurement: per-op latency histograms by kind, and
//! per `take` the stall (time blocked) and the compute issued until the next take, kept per
//! actor instance in take order so steady state can be selected after the run.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::ast::{Ast, Node};
use crate::claim::{self, At, Claim, Leave, CLAIM};
use crate::endpoint::{resolved, Place};
use crate::backend::{errno_is, errno_name, Backend, BackendKind, MmapConsume, MmapMode, MmapStats, OpenFile, ALIGN};
use crate::coord::{Coordinator, Local};
use crate::counters::{HostCounters, Sampler};
use crate::dryrun::{human_bytes, human_ns};
use crate::eval::{Config, Model, Params};
use crate::payload::{self, Filler, Manifest, NamespaceManifest, RankRecord};
use crate::vm::{actor_counts, drive, op_hash, Control, ForkKind, Op, OpCtx, OpKind, Sink, Snapshot, Vm};

// ---------------------------------------------------------------- options

/// The `io_uring` knobs of the A/B matrix (`NAPKIN_MATH.md` §8.5), applied to every event
/// loop's ring. None of them changes the op stream or the fingerprint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UringOpts {
    /// Cap on the bounded io-wq workers (`IORING_REGISTER_IOWQ_MAX_WORKERS`) of each loop's
    /// io-wq (of the one shared io-wq under `sqpoll_shared`); 0 keeps the kernel's default,
    /// which the report shows either way.
    pub iowq_max_workers: u32,
    /// `IORING_SETUP_SQPOLL`: a kernel submission thread that sleeps after this many idle ms.
    pub sqpoll_idle_ms: Option<u32>,
    /// One submission thread (and one io-wq) shared by every loop, `IORING_SETUP_ATTACH_WQ`
    /// to the first loop's ring, instead of one per loop.
    pub sqpoll_shared: bool,
    /// `IORING_SETUP_SINGLE_ISSUER` with `IORING_SETUP_DEFER_TASKRUN`: completions are
    /// processed only in the loop's own `io_uring_enter`.
    pub defer_taskrun: bool,
    /// `IORING_SETUP_COOP_TASKRUN`: no interrupt of the loop thread to run completions.
    pub coop_taskrun: bool,
}

impl UringOpts {
    pub fn any(&self) -> bool {
        *self != UringOpts::default()
    }

    /// The combinations the kernel refuses, said before a ring is built.
    pub fn check(&self) -> Result<()> {
        if self.sqpoll_shared && self.sqpoll_idle_ms.is_none() {
            bail!("sqpoll_shared needs sqpoll");
        }
        if self.defer_taskrun && self.sqpoll_idle_ms.is_some() {
            bail!("defer_taskrun and sqpoll exclude each other (IORING_SETUP_DEFER_TASKRUN is not allowed with IORING_SETUP_SQPOLL)");
        }
        if self.coop_taskrun && self.sqpoll_idle_ms.is_some() {
            bail!("coop_taskrun and sqpoll exclude each other (IORING_SETUP_COOP_TASKRUN is not allowed with IORING_SETUP_SQPOLL)");
        }
        Ok(())
    }

    /// The knobs as words, for the run header and the report.
    pub fn describe(&self) -> String {
        let mut v = Vec::new();
        if self.iowq_max_workers > 0 {
            v.push(format!("io-wq max workers {}", self.iowq_max_workers));
        }
        if let Some(ms) = self.sqpoll_idle_ms {
            v.push(format!("sqpoll idle {ms} ms{}", if self.sqpoll_shared { " shared" } else { " per loop" }));
        }
        if self.defer_taskrun {
            v.push("single-issuer defer-taskrun".into());
        }
        if self.coop_taskrun {
            v.push("coop-taskrun".into());
        }
        if v.is_empty() {
            "defaults".into()
        } else {
            v.join(", ")
        }
    }
}

/// What the `io_uring` backends report about their rings (`Report::uring`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UringReport {
    pub loops: u64,
    pub opts: UringOpts,
    /// The io-wq caps `[bounded, unbounded]` the kernel had before the run set anything, as
    /// `IORING_REGISTER_IOWQ_MAX_WORKERS` returned them to the first loop; `None` when the
    /// kernel lacks the call (before 5.15) and nothing was asked.
    pub iowq_defaults: Option<[u32; 2]>,
    /// Most ops one loop had on its ring at once (submitted, not yet completed), counted by
    /// the loop; the largest over the loops, and over the hosts once merged. An actor has
    /// one op in flight at most, so this is how many of a loop's actors were waiting on I/O
    /// together.
    #[serde(default)]
    pub in_flight_peak: u64,
}

impl UringReport {
    pub fn describe(&self) -> String {
        let caps = match self.iowq_defaults {
            Some([b, u]) => format!("kernel io-wq caps bounded {b} unbounded {u}{}", if self.opts.sqpoll_shared { " (one io-wq for all loops)" } else { " per loop" }),
            None => "io-wq caps unknown (no IORING_REGISTER_IOWQ_MAX_WORKERS)".into(),
        };
        format!("loops {}  in-flight peak {}  {}  knobs: {}", self.loops, self.in_flight_peak, caps, self.opts.describe())
    }

    /// Another host's rings into the run's: the loops summed and the peak the largest, as
    /// `AioReport::merge`; the knobs and the kernel's io-wq caps stay rank 0's (a host's
    /// tuning and facts, each host's in its own report).
    pub fn merge(&mut self, o: &UringReport) {
        self.loops += o.loops;
        self.in_flight_peak = self.in_flight_peak.max(o.in_flight_peak);
    }
}

/// What the `libaio` backends report about their AIO contexts (`Report::aio`), summed over
/// the event loops (and over the hosts once merged); the depth is per loop and the peak is
/// the largest any loop saw.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AioReport {
    pub loops: u64,
    /// `io_setup`'s `nr_events` of each loop's context (`--aio-depth`).
    pub depth: u64,
    /// Most requests one context had in flight (queued or in the kernel).
    pub in_flight_peak: u64,
    /// `io_submit` calls, the requests they carried, and the time spent inside them: a
    /// buffered read is done by the time `io_submit` returns, so for a buffered run this is
    /// the I/O time and the loop was blocked for it.
    pub submits: u64,
    pub submitted: u64,
    pub submit_ns: u64,
    pub getevents: u64,
    /// `io_submit` returned `EAGAIN` (the context was full): completions were reaped first.
    pub full: u64,
    /// Time the loops spent tearing their contexts down (`io_destroy`, which waits out an RCU
    /// grace period) after their work ended: outside the run's elapsed time, shown here.
    #[serde(default)]
    pub teardown_ns: u64,
}

impl AioReport {
    pub fn merge(&mut self, o: &AioReport) {
        self.loops += o.loops;
        self.depth = self.depth.max(o.depth);
        self.in_flight_peak = self.in_flight_peak.max(o.in_flight_peak);
        self.submits += o.submits;
        self.submitted += o.submitted;
        self.submit_ns += o.submit_ns;
        self.getevents += o.getevents;
        self.full += o.full;
        self.teardown_ns += o.teardown_ns;
    }

    pub fn describe(&self) -> String {
        format!(
            "loops {}  context depth {}  in-flight peak {}  io_submit {} calls, {} requests, {} inside  io_getevents {} calls  context full {}  teardown {} (after the run's end)",
            self.loops,
            self.depth,
            self.in_flight_peak,
            self.submits,
            self.submitted,
            human_ns(self.submit_ns as i128),
            self.getevents,
            self.full,
            human_ns(self.teardown_ns as i128)
        )
    }
}

/// What the `mmap` backend reports (`Report::mmap`), summed over the actors and the hosts.
/// The faults themselves are in the host counters (every backend has them).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MmapReport {
    pub mode: MmapMode,
    #[serde(default)]
    pub consume: MmapConsume,
    pub maps: u64,
    pub mapped_bytes: u64,
    /// `madvise` calls (`populate` and `willneed`).
    pub advised: u64,
    /// Pages a byte was read from (`touch`; none under `populate`, which touches nothing).
    #[serde(default)]
    pub touched_pages: u64,
    /// Bytes copied into the actors' buffers (`copy`).
    pub copied_bytes: u64,
    /// The `fstat` calls the backend issued itself, not the abstract: one per open read before
    /// the abstract asked its size (`MmapStats::sized`), timed in that read.
    #[serde(default)]
    pub fstat_calls: u64,
}

impl MmapReport {
    pub fn merge(&mut self, o: &MmapReport) {
        self.maps += o.maps;
        self.mapped_bytes += o.mapped_bytes;
        self.advised += o.advised;
        self.touched_pages += o.touched_pages;
        self.copied_bytes += o.copied_bytes;
        self.fstat_calls += o.fstat_calls;
    }

    pub fn describe(&self) -> String {
        format!(
            "mode {}  consume {}  mappings {} ({})  madvise calls {}  pages touched {}  copied out {}  backend fstat {}",
            self.mode.name(),
            self.consume.name(),
            self.maps,
            human_bytes(self.mapped_bytes),
            self.advised,
            self.touched_pages,
            human_bytes(self.copied_bytes),
            self.fstat_calls
        )
    }
}

#[derive(Debug, Clone)]
pub struct RunOpts {
    /// The directory the abstract's paths are relative to.
    pub root: PathBuf,
    /// The datasets and namespaces placed elsewhere (`endpoint.rs`).
    pub endpoints: crate::endpoint::Endpoints,
    /// The POSIX names' API and cache mode (`--posix`, `--cache`).
    pub backend: BackendKind,
    /// How the S3 names' client waits (`--s3`): `Async` puts the run on event loops.
    pub s3: crate::backend::S3Api,
    /// Per-thread read and write buffer ring, bytes.
    pub buffer_bytes: usize,
    /// Event-loop threads for the `io_uring` and `libaio` backends (0: one per core, at most
    /// one per actor instance). The other backends run one thread per actor and ignore it.
    pub threads: usize,
    /// Compression ratio of written content.
    pub write_compress: u64,
    /// Multiplier on `compute` sleeps.
    pub time_scale: f64,
    /// The ring and io-wq knobs of the `io_uring` backends; the `sync` backends refuse them.
    pub uring: UringOpts,
    /// What the `mmap` backend does before a read's range is consumed, and how it is
    /// consumed (a byte of every page, or a copy out).
    pub mmap: MmapMode,
    pub mmap_consume: MmapConsume,
    /// `nr_events` of each `libaio` loop's context (0: `aio::DEPTH`).
    pub aio_depth: u32,
    pub clean_namespaces: bool,
    pub expect_fingerprint: Option<u64>,
    /// `--expect-demand`: the demand the run's timelines are to state (contract 0.30).
    pub expect_demand: Option<u64>,
    /// `--stale-window`, in ns: how stale an answer may be and still be legal (`gate.rs`).
    pub stale_window_ns: i64,
    /// Refuse to start unless every dataset id is in this list (when given).
    pub expect_dataset_ids: Vec<String>,
    /// This host's index and the host count; the GPU ids this host runs are
    /// `gpu_range(gpus, ranks, rank, rank_rotate)`.
    pub rank: i64,
    pub ranks: i64,
    /// Run the GPU range of rank `(rank + rank_rotate) mod ranks`: with the same host list
    /// as the run that wrote an input namespace, a non-zero rotation makes every host read
    /// what another host wrote.
    pub rank_rotate: i64,
    /// Refuse when an input namespace was finished more than this many seconds ago.
    pub max_gap: Option<f64>,
    /// Refuse when this host would read an input object it wrote itself, or when the
    /// residency check finds dataset pages in its page cache (`cold`).
    pub require_cold: bool,
    /// `sync` and drop the page cache, dentries, and inodes before the start gate (`cold`).
    pub drop_caches: bool,
    /// What a timeline's run stops on (`--on-certain-failure`, `--lag-ceiling`, a case's watched
    /// constraints; brief item 72 (7) step 5).
    pub timeline: crate::exec::TimelineOpts,
}

impl RunOpts {
    /// The actors run on event loops (`uring.rs`) rather than a thread each: the POSIX API is
    /// event-driven, or the S3 one is (V19 and the run's checks keep the two agreeing when
    /// both protocols have names).
    pub fn event_loop(&self) -> bool {
        self.backend.event_loop() || self.s3.event_loop()
    }

    /// A read of a POSIX name touches a mapping's pages and copies nothing: it takes no buffer.
    pub(crate) fn touches(&self) -> bool {
        self.backend.mmap() && self.mmap_consume == MmapConsume::Touch
    }

    /// Where the abstract's path `rel` lives: under its endpoint, or under `--root`.
    pub fn path(&self, rel: &str) -> PathBuf {
        self.endpoints.path(&self.root, rel)
    }
}

impl Place for RunOpts {
    fn at(&self, rel: &str) -> PathBuf {
        self.path(rel)
    }
    fn base(&self, rel: &str) -> (String, PathBuf) {
        self.endpoints.base(&self.root, rel)
    }
    fn object(&self, rel: &str) -> Option<(Arc<crate::object::Store>, String)> {
        self.endpoints.object(rel)
    }
}

/// The event-loop threads this host will run under an event-loop backend: `--threads`, or
/// one per core, at most one per instance (as `uring::spread` deals them).
pub fn loop_count(model: &Model<'_>, opts: &RunOpts) -> Result<u64> {
    let mut instances = 0i64;
    for (_, count) in actor_counts(model)? {
        let (lo, hi) = gpu_range(count, opts.ranks, opts.rank, opts.rank_rotate);
        instances += (hi - lo).max(0);
    }
    if instances == 0 {
        return Ok(0);
    }
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    Ok(if opts.threads == 0 { cores } else { opts.threads }.clamp(1, instances as usize) as u64)
}

/// The `[lo, hi)` of instance ids host `rank` of `ranks` runs for a template of `count`
/// instances: contiguous ranges of `ceil(count / ranks)`, rotated by `rotate` hosts
/// (`NAPKIN_MATH.md` §8.A: rank is only the host index that selects a GPU id range).
pub fn gpu_range(count: i64, ranks: i64, rank: i64, rotate: i64) -> (i64, i64) {
    let ranks = ranks.max(1);
    let r = (rank + rotate).rem_euclid(ranks);
    let per = (count + ranks - 1) / ranks;
    let lo = (r * per).min(count);
    let hi = ((r + 1) * per).min(count);
    (lo, hi)
}

pub fn hostname() -> String {
    let mut buf = [0u8; 256];
    let r = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if r == 0 {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        if let Ok(s) = std::str::from_utf8(&buf[..end]) {
            return s.to_string();
        }
    }
    std::fs::read_to_string("/etc/hostname").map(|s| s.trim().to_string()).unwrap_or_else(|_| "?".into())
}

/// What a host brings to a run, recorded in the report and never judged
/// (`DESIGN_REVIEW.md` §3.74 item 2): its name, kernel release, the CPUs this process may
/// run on and those online, its memory (`MemTotal`), and the tightest `memory.max` of the
/// cgroup v2 hierarchy this process is in (the kernel charges page cache to it; null when
/// unlimited or not on cgroup v2).
pub fn host_facts() -> serde_json::Value {
    let kernel = {
        let mut u: libc::utsname = unsafe { std::mem::zeroed() };
        if unsafe { libc::uname(&mut u) } == 0 {
            unsafe { std::ffi::CStr::from_ptr(u.release.as_ptr()) }.to_string_lossy().into_owned()
        } else {
            "?".into()
        }
    };
    let online = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    let mut facts = serde_json::json!({
        "host": hostname(),
        "kernel": kernel,
        "cpus": std::thread::available_parallelism().map(|n| n.get()).ok(),
        "cpus_online": (online > 0).then_some(online),
        "memory": crate::dryrun::host_dram(),
        "cgroup_memory_max": cgroup_memory_max(),
    });
    // each host's environment names its own (RC4)
    if let Some((server, region)) = crate::object::server() {
        facts["object_server"] = serde_json::json!(server);
        facts["object_region"] = serde_json::json!(region);
    }
    facts
}

/// The report's `memory` block: the hosts' memory (`MemTotal` summed; null when a host's is
/// unknown) beside the datasets' projected bytes at the run's counts (`project.rs`), and
/// their ratio. Facts, never a verdict: whether the ratio is enough is a methodology's rule.
pub fn memory_block(facts: &[serde_json::Value], projections: &[crate::project::Projection]) -> serde_json::Value {
    let mem: Option<u64> = facts.iter().map(|f| f["memory"].as_u64()).sum();
    let bytes = projections.iter().fold(0u64, |n, p| n.saturating_add(p.bytes));
    serde_json::json!({
        "hosts": facts.len(),
        "memory": mem,
        "datasets_bytes": bytes,
        "datasets_per_memory": mem.filter(|m| *m > 0).map(|m| bytes as f64 / m as f64),
        "datasets": projections.iter().map(|p| p.json()).collect::<Vec<_>>(),
    })
}

/// The printed form of `memory_block`, when there are datasets.
pub fn memory_line(b: &serde_json::Value) -> Option<String> {
    let bytes = b["datasets_bytes"].as_u64()?;
    if b["datasets"].as_array().is_none_or(|d| d.is_empty()) {
        return None;
    }
    let hb = crate::dryrun::human_bytes;
    Some(match (b["memory"].as_u64(), b["datasets_per_memory"].as_f64()) {
        (Some(m), Some(r)) => format!("datasets {} against {} host(s)' memory {} ({r:.2}×)", hb(bytes), b["hosts"], hb(m)),
        _ => format!("datasets {} against {} host(s)' memory (unknown)", hb(bytes), b["hosts"]),
    })
}

/// The smallest `memory.max` from this process's cgroup v2 up to the root, if any is set.
fn cgroup_memory_max() -> Option<u64> {
    let text = crate::counters::proc_text("/proc/self/cgroup").ok()?;
    let rel = text.lines().find_map(|l| l.strip_prefix("0::"))?;
    let mut dir = std::path::PathBuf::from("/sys/fs/cgroup").join(rel.trim_start_matches('/'));
    let mut best: Option<u64> = None;
    loop {
        if let Ok(v) = std::fs::read_to_string(dir.join("memory.max")) {
            if let Ok(n) = v.trim().parse::<u64>() {
                best = Some(best.map_or(n, |b| b.min(n)));
            }
        }
        if dir == std::path::Path::new("/sys/fs/cgroup") || !dir.pop() {
            break;
        }
    }
    best
}

/// The memory there is to take now, bytes: `MemAvailable`, and no more than the cgroup allows.
pub(crate) fn memory_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some((kib * 1024).min(cgroup_memory_max().unwrap_or(u64::MAX)))
}

/// The wall clock itself, seconds, stepped as the host's is: a capture's (its times are matched
/// with other tools' logs). A run reads `clock::wall_s`.
pub fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

// ---------------------------------------------------------------- statistics

/// A value a kind of op, in an array indexed by the kind's number (brief item 94's fix (1b): a
/// `BTreeMap` was looked up twice an op), written and read as the map it replaced, its keys in
/// the kinds' order.
#[derive(Debug, Clone)]
pub struct ByKind<T>([Option<T>; ByKind::<()>::SLOTS]);

impl<T> ByKind<T> {
    const SLOTS: usize = OpKind::Access as usize + 1;
    /// The kinds by number, as `Ord` orders them.
    const ORDER: [OpKind; 20] = [
        OpKind::Open, OpKind::Close, OpKind::Read, OpKind::Write, OpKind::Lseek, OpKind::Ioctl, OpKind::Fstat, OpKind::Stat,
        OpKind::Fsync, OpKind::Fdatasync, OpKind::Unlink, OpKind::Ftruncate, OpKind::Fallocate, OpKind::Mkdir, OpKind::Rmdir,
        OpKind::Rename, OpKind::Readdir, OpKind::Fadvise, OpKind::Truncate, OpKind::Access,
    ];

    pub fn get(&self, k: &OpKind) -> Option<&T> {
        self.0[*k as usize].as_ref()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&'static OpKind, &T)> {
        Self::ORDER.iter().filter_map(|k| self.0[*k as usize].as_ref().map(|v| (k, v)))
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }
}

impl<T: Default> ByKind<T> {
    /// Kind `k`'s value, made the default if it has none.
    pub fn at(&mut self, k: OpKind) -> &mut T {
        self.0[k as usize].get_or_insert_with(T::default)
    }
}

/// Indexed as the map was: a kind with no value panics.
impl<T> std::ops::Index<&OpKind> for ByKind<T> {
    type Output = T;
    fn index(&self, k: &OpKind) -> &T {
        self.get(k).unwrap_or_else(|| panic!("no value for {k:?}"))
    }
}

impl<T> Default for ByKind<T> {
    fn default() -> Self {
        ByKind(std::array::from_fn(|_| None))
    }
}

impl<'s, T> IntoIterator for &'s ByKind<T> {
    type Item = (&'static OpKind, &'s T);
    type IntoIter = Box<dyn Iterator<Item = Self::Item> + 's>;
    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

impl<T: Serialize> Serialize for ByKind<T> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_map(self.iter())
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for ByKind<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let m = BTreeMap::<OpKind, T>::deserialize(d)?;
        let mut b = ByKind::default();
        for (k, v) in m {
            b.0[k as usize] = Some(v);
        }
        Ok(b)
    }
}

/// Log-linear latency histogram: four buckets per octave of nanoseconds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatHist {
    pub buckets: Vec<u64>,
    pub count: u64,
    pub sum: u64,
    pub max: u64,
}

impl Default for LatHist {
    fn default() -> Self {
        LatHist { buckets: vec![0; 256], count: 0, sum: 0, max: 0 }
    }
}

impl LatHist {
    fn idx(ns: u64) -> usize {
        if ns < 2 {
            return 0;
        }
        let l = 63 - ns.leading_zeros() as usize;
        let frac = if l >= 2 { ((ns >> (l - 2)) & 3) as usize } else { 0 };
        (l * 4 + frac).min(255)
    }

    pub fn lower(i: usize) -> u64 {
        let l = i / 4;
        let frac = (i % 4) as u64;
        if l < 2 {
            return 1u64 << l;
        }
        (1u64 << l) + (frac << (l - 2))
    }

    pub fn add(&mut self, ns: u64) {
        self.buckets[Self::idx(ns)] += 1;
        self.count += 1;
        self.sum += ns;
        self.max = self.max.max(ns);
    }

    pub fn merge(&mut self, o: &LatHist) {
        for (a, b) in self.buckets.iter_mut().zip(&o.buckets) {
            *a += b;
        }
        self.count += o.count;
        self.sum += o.sum;
        self.max = self.max.max(o.max);
    }

    /// The greatest value bucket `i` holds.
    fn upper(i: usize) -> u64 {
        match i {
            0..=3 => 1,
            4..=7 => 3,
            255.. => u64::MAX,
            _ => Self::lower(i + 1) - 1,
        }
    }

    /// The lower bound of the bucket holding quantile `q` (0..1): what the latencies are
    /// reported by, never over the true quantile, nor over the greatest value (0 and 1 share a
    /// bucket).
    pub fn quantile(&self, q: f64) -> u64 {
        self.bucket(q).map_or(0, |i| Self::lower(i).min(self.max))
    }

    /// The upper edge of the bucket holding quantile `q`, at most the greatest value: never under
    /// the true quantile, so what a constraint judges (an `emit`'s) never passes for the bucket.
    pub fn quantile_at_most(&self, q: f64) -> u64 {
        self.bucket(q).map_or(0, |i| Self::upper(i).min(self.max))
    }

    /// The bucket holding quantile `q`; `None` when empty.
    fn bucket(&self, q: f64) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let target = crate::exec::rank(self.count, q);
        let mut acc = 0;
        for (i, b) in self.buckets.iter().enumerate() {
            acc += b;
            if acc >= target {
                return Some(i);
            }
        }
        None
    }

    pub fn mean(&self) -> u64 {
        if self.count == 0 { 0 } else { self.sum / self.count }
    }
}

/// The slowest step delays kept, with where each happened (`DESIGN_REVIEW.md` §3.78 point 15).
pub const SLOWEST: usize = 10;

/// Step times (§3.78 point 15), of the line that takes, never its sub-actors' computes, which are
/// in its delay: over every step of every instance that takes, the **compute**
/// time of the step (the emulated compute as slept, so its spread is the timer's overshoot and
/// shows an overloaded client) and the **delay** from the end of a step's compute to the start
/// of the next (the wait for data, and a barrier where the abstract has one: the storage's
/// signal), with the slowest delays and each one's instance and step. A step is what follows a
/// `take`, to the next; the last step of an instance has a compute and no delay. Fixed-size, kept
/// by each instance's own thread with two clock reads per step and merged bucket by bucket
/// (`Stats::merge`), so nothing is stored per step and nothing is written during the run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepTimes {
    pub compute: LatHist,
    pub delay: LatHist,
    /// The slowest delays, slowest first: (delay ns, template, instance, step).
    pub slowest: Vec<(u64, String, i64, u64)>,
}

impl StepTimes {
    fn keep(&mut self) {
        self.slowest.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
        self.slowest.truncate(SLOWEST);
    }

    pub(crate) fn delay(&mut self, ns: u64, template: &str, actor: i64, step: u64) {
        self.delay.add(ns);
        if self.slowest.len() < SLOWEST || self.slowest.last().is_some_and(|l| ns > l.0) {
            self.slowest.push((ns, template.to_string(), actor, step));
            self.keep();
        }
    }

    pub fn merge(&mut self, o: &StepTimes) {
        self.compute.merge(&o.compute);
        self.delay.merge(&o.delay);
        self.slowest.extend(o.slowest.iter().cloned());
        self.keep();
    }
}

/// The step an instance is in (`StepTimes`): when its take returned, its compute so far, when
/// the last compute ended, and its ordinal.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OpenStep {
    start: Instant,
    compute_ns: u64,
    compute_end: Option<Instant>,
    index: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhaseStats {
    pub ops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub io_ns: u64,
    /// Its first op issued and last completed on the run's clock (contract 0.41).
    #[serde(default)]
    pub marks: crate::clock::Marks,
    /// The thread time of its instances while in it, user and system (A4): where an instance
    /// has a thread of its own; none under an event loop, whose thread is every instance's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_user_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_sys_ns: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stats {
    pub ops: u64,
    pub counts: ByKind<u64>,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub fingerprint: u64,
    /// The demand its timelines stated (contract 0.30, `Vm::demand`): the sum of the
    /// statements' hashes, and how many.
    #[serde(default)]
    pub demand: u64,
    #[serde(default)]
    pub demands: u64,
    /// Its timelines' tally (`vm::Tally`): recompute time and the caches' fill (P7 (h)).
    #[serde(default)]
    pub tally: crate::vm::Tally,
    /// The changes of names a run-ordered timeline's ops made (`gate.rs`), this host's: sent to
    /// rank 0 in pieces before the report (`Tcp::report`), never in it.
    #[serde(skip)]
    pub mutations: Vec<crate::gate::Mutation>,
    /// This host's files of answers, one an actor instance; never sent.
    #[serde(skip)]
    pub answer_files: Vec<std::path::PathBuf>,
    pub lat: ByKind<LatHist>,
    pub io_ns: u64,
    /// The bytes of writes' buffers aeiou made (the payload generated, a content copied) and the
    /// time it took, outside every op's time (A4).
    #[serde(default)]
    pub fill_ns: u64,
    #[serde(default)]
    pub fill_bytes: u64,
    /// That time, a write.
    #[serde(default)]
    pub fill_each: LatHist,
    pub expected_errors: u64,
    /// The calls a `trace` node's file shows failing that succeeded in this run, by op and
    /// errno (`mkdir EEXIST`): the system under test differs from the traced one.
    #[serde(default)]
    pub unreproduced_errors: BTreeMap<String, u64>,
    /// A trace's mapped reads whose file ended before the first byte of them, and their bytes.
    #[serde(default)]
    pub mapped_short: (u64, u64),
    pub compute_ns: u64,
    pub barriers: u64,
    pub barrier_wait_ns: u64,
    pub puts: u64,
    pub takes: u64,
    pub phases: BTreeMap<String, PhaseStats>,
    /// Each `emit`'s values (contract 0.41), by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub emits: BTreeMap<String, crate::clock::Emitted>,
    /// Each hook's calls (contract 0.41), by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hooks: BTreeMap<String, crate::hook::Calls>,
    /// The host and run hooks this actor has passed (`hook::claims`); never sent.
    #[serde(skip)]
    pub hook_seq: u64,
    pub threads: u64,
    #[serde(default)]
    pub steps: StepTimes,
    /// A timeline's spans' (planned start, D) by name, and its body lanes' final L, ns (brief
    /// item 72 (7) step 5, `exec.rs`); concatenated over actors and hosts.
    #[serde(default)]
    pub spans: BTreeMap<String, Vec<(i64, i64, i64, i64)>>,
    /// The host's time in the judged spans' waits for worker lanes (`exec::Stats::waited`), ns.
    pub waited: BTreeMap<String, Vec<i64>>,
    #[serde(default)]
    pub lane_lag: Vec<i64>,
    /// The lanes of timelines of run order that issued ops: no lag is measured of them.
    #[serde(default)]
    pub unlagged_lanes: u64,
    /// A timeline's workers' staging, by workers name (contract 0.20, 0.21).
    #[serde(default)]
    pub staging: BTreeMap<String, StagingRec>,
    /// Each timeline op's lateness, when it was handed to the driver less when it was ready: the
    /// host's, and what the limit judges (`lateness_failure`).
    #[serde(default)]
    pub lateness: LatHist,
    /// The first time a body lane's L passed the lag ceiling: when, and the L.
    #[serde(default)]
    pub lag_ceiling: Option<(i64, i64)>,
    /// The first certain failure of a timeline, and whether a timeline stopped at it.
    #[serde(default)]
    pub certain: Option<String>,
    #[serde(default)]
    pub stopped: bool,
    /// A timeline's ops that waited on an edge (another lane's op on their path) past their own
    /// lane's readiness, and the waits summed, ns.
    #[serde(default)]
    pub edge_waits: u64,
    #[serde(default)]
    pub edge_wait_ns: i64,
    /// With `--series`: the seconds of run time written and their peaks, `(second, value)`.
    #[serde(default)]
    pub series: Option<SeriesPeaks>,
    /// Each eviction batch's (planned start, duration, overage past the next batch's planned
    /// start), ns; concatenated over actors and hosts.
    #[serde(default)]
    pub evictions: Vec<(i64, i64, i64)>,
}

/// The summary of a run's `--series` the reports carry: the seconds of run time, and the
/// second (of the timeline's run clock) and value of each peak, the most of any one instance.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SeriesPeaks {
    pub seconds: u64,
    pub read_bytes: (i64, i64),
    pub write_bytes: (i64, i64),
    pub ops: (i64, u64),
    pub live_lanes: (i64, u64),
    /// The most writes any workers had submitted and not written, and eviction ops due.
    #[serde(default)]
    pub backlog: (i64, i64),
    #[serde(default)]
    pub evict_queued: (i64, u64),
}

impl SeriesPeaks {
    fn merge(&mut self, o: &SeriesPeaks) {
        self.seconds = self.seconds.max(o.seconds);
        if o.read_bytes.1 > self.read_bytes.1 {
            self.read_bytes = o.read_bytes;
        }
        if o.write_bytes.1 > self.write_bytes.1 {
            self.write_bytes = o.write_bytes;
        }
        if o.ops.1 > self.ops.1 {
            self.ops = o.ops;
        }
        if o.live_lanes.1 > self.live_lanes.1 {
            self.live_lanes = o.live_lanes;
        }
        if o.backlog.1 > self.backlog.1 {
            self.backlog = o.backlog;
        }
        if o.evict_queued.1 > self.evict_queued.1 {
            self.evict_queued = o.evict_queued;
        }
    }
}

/// A timeline's workers' staging over the run: its size, the most it held, and each would-be
/// drop's time (ns from planned time 0) and bytes held.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StagingRec {
    pub capacity: i64,
    pub peak: i64,
    pub drops: Vec<(i64, i64)>,
    /// The most writes submitted and not yet written at once, and the most bytes.
    #[serde(default)]
    pub backlog_peak: i64,
    #[serde(default)]
    pub backlog_bytes_peak: i64,
}

impl StagingRec {
    fn merge(&mut self, o: &StagingRec) {
        self.capacity = self.capacity.max(o.capacity);
        self.peak = self.peak.max(o.peak);
        self.drops.extend_from_slice(&o.drops);
        self.backlog_peak = self.backlog_peak.max(o.backlog_peak);
        self.backlog_bytes_peak = self.backlog_bytes_peak.max(o.backlog_bytes_peak);
    }
}

/// Why a run whose timeline's staging overflowed is invalid (brief item 72 (7) step 5,
/// `DESIGN_REVIEW.md` §3.99: the plan assumes every store lands, so a would-be drop ends its
/// validity), naming the first drop; `None` when none did.
pub fn staging_failure(s: &Stats) -> Option<String> {
    let n: usize = s.staging.values().map(|r| r.drops.len()).sum();
    let (name, rec, (at, held)) = s.staging.iter().flat_map(|(k, r)| r.drops.iter().map(move |d| (k, r, *d))).min_by_key(|(_, _, d)| d.0)?;
    let when = if at < 0 { "as it was submitted".to_string() } else { format!("at {:.3} s into the timeline", at as f64 / 1e9) };
    Some(format!(
        "staging of workers `{name}` held {held} bytes, past its {}, {when}: a store would have been dropped, and the plan assumes every store lands, so the run is invalid ({n} would-be drop(s); brief item 72 (7), DESIGN_REVIEW.md §3.99)",
        rec.capacity
    ))
}

/// Why a timeline's run is invalid for the host's lateness: its ops' p99 past
/// `exec::LATENESS_P99_MAX_NS` (`DESIGN_REVIEW.md` §3.99 point 7, 10 ms, the user's choice of
/// 2026-11-14): the host could not issue the plan on time, so the storage was not what was
/// measured; `None` otherwise. The making of writes' bytes is not in it (2026-12-29).
pub fn lateness_failure(s: &Stats) -> Option<String> {
    let p99 = s.lateness.quantile(0.99);
    (s.lateness.count > 0 && p99 > crate::exec::LATENESS_P99_MAX_NS).then(|| {
        format!(
            "the host's lateness p99 was {:.3} ms over {} timeline ops, past {} ms: the host could not issue the plan on time, so the run is invalid (the making of writes' bytes is not in it; brief item 72 (7), DESIGN_REVIEW.md §3.99)",
            p99 as f64 / 1e6,
            s.lateness.count,
            crate::exec::LATENESS_P99_MAX_NS / 1_000_000
        )
    })
}

impl Stats {
    /// A write's bytes made: `bytes` in `ns`.
    pub(crate) fn filled(&mut self, ns: u64, bytes: u64) {
        self.fill_ns += ns;
        self.fill_each.add(ns);
        self.fill_bytes += bytes;
    }

    /// What a timeline's executor measured, this actor's.
    pub(crate) fn add_timeline(&mut self, x: &crate::exec::Stats) {
        self.edge_waits += x.edge_waits;
        self.edge_wait_ns += x.edge_wait_ns;
        if let Some(s) = &x.series {
            let p = SeriesPeaks { seconds: s.seconds, read_bytes: s.peak_read_bytes, write_bytes: s.peak_write_bytes, ops: s.peak_ops, live_lanes: s.peak_live_lanes, backlog: s.peak_backlog, evict_queued: s.peak_evict_queued };
            self.series.get_or_insert_with(Default::default).merge(&p);
        }
        for (k, v) in &x.spans {
            self.spans.entry(k.to_string()).or_default().extend_from_slice(v);
        }
        for (k, v) in &x.waited {
            self.waited.entry(k.to_string()).or_default().extend_from_slice(v);
        }
        self.lane_lag.extend_from_slice(&x.body_lag);
        self.unlagged_lanes += x.unlagged;
        self.evictions.extend_from_slice(&x.evictions);
        self.lateness.merge(&x.lateness);
        if self.lag_ceiling.is_none() {
            self.lag_ceiling = x.ceiling.map(|(at, _, l)| (at, l));
        }
        if self.certain.is_none() {
            self.certain = x.certain.clone();
        }
        self.stopped |= x.stopped;
        for st in x.staging.iter().filter(|s| !s.name.is_empty()) {
            self.staging.entry(st.name.clone()).or_default().merge(&StagingRec { capacity: st.capacity, peak: st.peak, drops: st.drops.clone(), backlog_peak: st.queued_peak, backlog_bytes_peak: st.queued_bytes_peak });
        }
    }

    pub fn merge(&mut self, o: &Stats) {
        self.ops += o.ops;
        for (k, v) in &o.counts {
            *self.counts.at(*k) += v;
        }
        self.bytes_read += o.bytes_read;
        self.bytes_written += o.bytes_written;
        self.fingerprint = self.fingerprint.wrapping_add(o.fingerprint);
        self.demand = self.demand.wrapping_add(o.demand);
        self.demands += o.demands;
        self.tally.add(&o.tally);
        self.mutations.extend(o.mutations.iter().cloned());
        self.answer_files.extend(o.answer_files.iter().cloned());
        for (k, h) in &o.lat {
            self.lat.at(*k).merge(h);
        }
        self.io_ns += o.io_ns;
        self.fill_ns += o.fill_ns;
        self.fill_bytes += o.fill_bytes;
        self.fill_each.merge(&o.fill_each);
        self.expected_errors += o.expected_errors;
        for (k, v) in &o.unreproduced_errors {
            *self.unreproduced_errors.entry(k.clone()).or_insert(0) += v;
        }
        self.mapped_short.0 += o.mapped_short.0;
        self.mapped_short.1 += o.mapped_short.1;
        self.compute_ns += o.compute_ns;
        self.barriers += o.barriers;
        self.barrier_wait_ns += o.barrier_wait_ns;
        self.puts += o.puts;
        self.takes += o.takes;
        for (k, p) in &o.phases {
            let e = self.phases.entry(k.clone()).or_default();
            e.ops += p.ops;
            e.bytes_read += p.bytes_read;
            e.bytes_written += p.bytes_written;
            e.io_ns += p.io_ns;
            e.marks.merge(&p.marks);
            if let Some(u) = p.cpu_user_ns {
                *e.cpu_user_ns.get_or_insert(0) += u;
            }
            if let Some(s) = p.cpu_sys_ns {
                *e.cpu_sys_ns.get_or_insert(0) += s;
            }
        }
        for (k, v) in &o.emits {
            match self.emits.get_mut(k) {
                Some(e) => e.merge(v),
                None => {
                    self.emits.insert(k.clone(), v.clone());
                }
            }
        }
        for (k, c) in &o.hooks {
            let e = self.hooks.entry(k.clone()).or_default();
            e.calls += c.calls;
            e.ns += c.ns;
        }
        self.threads += o.threads;
        self.steps.merge(&o.steps);
        for (k, v) in &o.spans {
            self.spans.entry(k.clone()).or_default().extend_from_slice(v);
        }
        for (k, v) in &o.waited {
            self.waited.entry(k.clone()).or_default().extend_from_slice(v);
        }
        self.lane_lag.extend_from_slice(&o.lane_lag);
        self.unlagged_lanes += o.unlagged_lanes;
        self.evictions.extend_from_slice(&o.evictions);
        for (k, r) in &o.staging {
            self.staging.entry(k.clone()).or_default().merge(r);
        }
        self.lateness.merge(&o.lateness);
        self.edge_waits += o.edge_waits;
        self.edge_wait_ns += o.edge_wait_ns;
        if let Some(p) = &o.series {
            self.series.get_or_insert_with(Default::default).merge(p);
        }
        if self.lag_ceiling.is_none() {
            self.lag_ceiling = o.lag_ceiling;
        }
        if self.certain.is_none() {
            self.certain = o.certain.clone();
        }
        self.stopped |= o.stopped;
    }
}

/// One `take` of an actor instance: how long it blocked, and the compute issued after it
/// before the next take.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TakeRec {
    pub stall_ns: u64,
    pub compute_ns: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorRecord {
    pub template: String,
    pub actor: i64,
    pub takes: Vec<TakeRec>,
    pub elapsed: Duration,
}

// ---------------------------------------------------------------- channels

/// The `seq`s a channel's `put`s have delivered: an item's `seq` is its position on the
/// channel, 0, 1, 2, … each put once while the channel is declared (`schema/README.md` §3).
/// Every seq below `floor` has been put; `above` holds those put above it, below `floor` plus
/// the channel's capacity since a put waits for its window from `window` (`admits`), ordered
/// or not (2026-10-15; an unordered channel's had been bounded only by the items taken).
/// Shared by the event loop's channels (`uring.rs`).
#[derive(Default)]
pub(crate) struct Seqs {
    floor: i64,
    above: BTreeSet<i64>,
}

impl Seqs {
    /// A seq below 0, or one put on this channel before, is an error (2026-10-15, RC1 review:
    /// an ordered channel declared once whose loop put `seq b` again each iteration waited
    /// forever for an item numbered past them, and an unordered one kept the item once).
    pub(crate) fn check(&self, seq: i64) -> Result<()> {
        if seq < 0 {
            bail!("seq {seq} is below 0: a channel's items are numbered 0, 1, 2, …");
        }
        if seq < self.floor || self.above.contains(&seq) {
            bail!("seq {seq} was put on this channel before: its items are numbered 0, 1, 2, … and each is put once while the channel is declared (number them across the enclosing loop, or declare the channel in it)");
        }
        Ok(())
    }

    pub(crate) fn record(&mut self, seq: i64) {
        self.above.insert(seq);
        while self.above.remove(&self.floor) {
            self.floor += 1;
        }
    }

    /// Where a channel's put window starts with `taken` items taken: the items taken, or the
    /// lowest seq not yet put if that is lower (2026-10-15, RC1 review). An ordered channel
    /// takes in seq order, so it has taken none at or above that seq and the two agree; an
    /// unordered one could take past a seq never put, and `above` had grown by an item per
    /// put without bound while the gap was taken for a full run. Now `above` stays within
    /// `capacity` of `floor` on both, and a seq never put is a wait nothing ends.
    pub(crate) fn window(&self, taken: i64) -> i64 {
        taken.min(self.floor)
    }

    /// What a put of `seq` waits for, for the error of a wait nothing ends: its window, and the
    /// seq it is waiting to be put when that is what holds it.
    pub(crate) fn put_wait(&self, capacity: i64, taken: i64, seq: i64) -> String {
        if admits(capacity, taken, seq) {
            format!("to put {seq} (seq {} is not put yet)", self.floor)
        } else {
            format!("to put {seq}")
        }
    }
}

/// The forks from an actor's main line to one of its sub-actors (`ActorState::fork`).
pub(crate) type ForkPath = Vec<(u64, &'static str, i64)>;

/// A channel has one taker at a time (2026-10-15, RC1 review): two sub-actors of one fork
/// instance that both take on a channel (declared by the actor, V26) got whichever items they
/// happened to reach first, so which of them went on, and whether the run finished or waited
/// forever, was timing, and work was handed out by timing. `last` is the fork path of the
/// channel's last taker, `me` this one's: a take by a sub-actor of the same fork instance as
/// the last taker but another index is an error. A fork joins before its parent goes on, so
/// the main line and a later fork (a `parallel` in a loop) take in turn and are not refused.
/// Every sub-actor's op stream is fixed, so two takers of one fork always both take: the
/// error is the outcome of every run, not of the run where they collide.
pub(crate) fn one_taker(last: &mut Option<ForkPath>, me: &[(u64, &'static str, i64)]) -> Result<()> {
    if let Some(r) = last.as_ref() {
        match r.iter().zip(me).find(|(a, b)| a != b) {
            Some((a, b)) if a.0 == b.0 => {
                let (lo, hi) = (a.2.min(b.2), a.2.max(b.2));
                bail!("sub-actors `{}` = {lo} and {hi} of one `parallel` both take on this channel: a channel has one taker at a time, or which of them got which item, and so whether the run finished, would depend on timing; take in one sub-actor, or before or after the `parallel`, and hand items on over channels of their own", a.1);
            }
            None if r.len() == me.len() => return Ok(()),
            _ => {}
        }
    }
    *last = Some(me.to_vec());
    Ok(())
}

/// Whether a channel of `capacity` that has had `taken` items taken holds item `seq` yet: a
/// put waits for its window, `seq < taken + capacity`, as a loader's batch waits for its slot
/// (2026-10-15, RC1 review). Bounding the count of items held instead let a later item take
/// the room an earlier one needed when several sub-actors put, so whether a run finished
/// depended on which of them got there first.
pub(crate) fn admits(capacity: i64, taken: i64, seq: i64) -> bool {
    seq < taken.saturating_add(capacity)
}

struct ChanState {
    next_take: i64,
    done: BTreeSet<i64>,
    seqs: Seqs,
    /// The fork path of the last `take` (`one_taker`).
    taker: Option<ForkPath>,
    closed: bool,
    failed: Option<String>,
    /// Threads parked on this channel and counted in `Watch::blocked`, and the number of
    /// times the channel woke its waiters (each wake hands their count back).
    waiting: i64,
    wakes: u64,
}

/// A bounded channel. A `loader` bounds batches *started* (a worker takes a slot before it
/// begins a batch, as PyTorch dispatches indices); a `channel` bounds items *delivered*, by
/// position (`admits`).
pub struct Channel {
    m: Mutex<ChanState>,
    cv: Condvar,
    capacity: i64,
    ordered: bool,
    /// Items the producer side will deliver in all (a loader's `batches`).
    total: Option<i64>,
    watch: Arc<Watch>,
}

const POLL: Duration = Duration::from_millis(50);

/// The threads of one actor instance, for the one wait the thread runner can prove endless:
/// every thread of the instance parked on its channels with nothing left to wake them (the
/// event loop sees the same as no task able to go on, `uring.rs`). A thread is `running`
/// from its start (a sub-actor's from its fork) to its end, less a `parallel` parent while it
/// waits for its sub-actors; `blocked` counts the threads parked on a channel since its last
/// change. A channel's state changes only when a thread puts, takes, starts or ends a batch,
/// or closes it, and each change hands its parked threads' count back before they retry, so
/// `blocked == running` means no thread will ever change one again (2026-10-15, RC1 review:
/// the thread runner hung where the event loop failed).
pub(crate) struct Watch {
    m: Mutex<WatchState>,
    actor: String,
}

struct WatchState {
    running: i64,
    blocked: i64,
}

impl Watch {
    fn new(actor: String) -> Self {
        Watch { m: Mutex::new(WatchState { running: 1, blocked: 0 }), actor }
    }

    fn started(&self, n: i64) {
        self.m.lock().unwrap().running += n;
    }

    fn ended(&self) {
        self.m.lock().unwrap().running -= 1;
    }

    /// A `parallel` parent about to wait for its sub-actors stops running while some remain.
    fn joining(&self, join: &Join) {
        let mut w = self.m.lock().unwrap();
        if join.remaining.load(Ordering::Acquire) != 0 {
            w.running -= 1;
            join.parked.store(true, Ordering::Release);
        }
    }

    /// A `parallel` sub-actor has ended: the last of a fork whose parent waits hands its count
    /// to the parent, which runs again.
    fn sub_ended(&self, join: &Join, err: Option<(i64, anyhow::Error)>) {
        let mut w = self.m.lock().unwrap();
        let last = join.done(err);
        if !(last && join.parked.swap(false, Ordering::AcqRel)) {
            w.running -= 1;
        }
    }
}

/// A thread parked on a channel: `Some(wakes)` while it is counted in `Watch::blocked`.
type Parked = Option<u64>;

impl Channel {
    fn new(capacity: i64, ordered: bool, total: Option<i64>, watch: Arc<Watch>) -> Self {
        Channel {
            m: Mutex::new(ChanState { next_take: 0, done: BTreeSet::new(), seqs: Seqs::default(), taker: None, closed: false, failed: None, waiting: 0, wakes: 0 }),
            cv: Condvar::new(),
            capacity: capacity.max(1),
            ordered,
            total,
            watch,
        }
    }

    /// The channel changed: its parked threads are no longer counted blocked, and retry.
    fn wake(&self, st: &mut ChanState) {
        if st.waiting > 0 {
            self.watch.m.lock().unwrap().blocked -= st.waiting;
            st.waiting = 0;
        }
        st.wakes += 1;
        self.cv.notify_all();
    }

    /// Park for one poll, counted blocked (once per change of the channel); an error when every
    /// thread of the actor is parked so (`Watch`). `what` names the wait. A thread that ended
    /// by failing sets `aborted` before it stops counting as running, so a wait it left with
    /// nothing to end is that failure's echo, not a cause of its own (2026-10-15, RC1 review:
    /// a sub-actor parked as its sibling failed on a second take of their channel was reported
    /// stuck, over the sibling's error, in a run in hundreds).
    fn park<'g>(&'g self, mut st: std::sync::MutexGuard<'g, ChanState>, parked: &mut Parked, sh: &Shared, what: &dyn Fn() -> String) -> Result<std::sync::MutexGuard<'g, ChanState>> {
        if *parked != Some(st.wakes) {
            st.waiting += 1;
            *parked = Some(st.wakes);
            self.watch.m.lock().unwrap().blocked += 1;
        }
        let stuck = {
            let w = self.watch.m.lock().unwrap();
            w.blocked >= w.running
        };
        if stuck {
            self.unpark(&mut st, parked);
            if sh.aborted.load(Ordering::Relaxed) {
                return Err(sh.abort_error());
            }
            bail!("every thread of {} waits on a channel that nothing will change (this one waits {})", self.watch.actor, what());
        }
        Ok(self.cv.wait_timeout(st, POLL).unwrap().0)
    }

    /// No longer parked: still counted blocked if the channel has not changed since.
    fn unpark(&self, st: &mut ChanState, parked: &mut Parked) {
        if parked.take() == Some(st.wakes) {
            st.waiting -= 1;
            self.watch.m.lock().unwrap().blocked -= 1;
        }
    }

    /// Loader worker: wait for a slot to start batch `b`.
    fn begin(&self, b: i64, sh: &Shared) -> Result<()> {
        let mut st = self.m.lock().unwrap();
        let mut parked = None;
        let r = loop {
            if st.closed {
                break Err(anyhow!("channel closed before batch {b} started"));
            }
            if b < st.next_take + self.capacity {
                break Ok(());
            }
            if sh.aborted.load(Ordering::Relaxed) {
                break Err(sh.abort_error());
            }
            st = self.park(st, &mut parked, sh, &|| format!("to start batch {b}"))?;
        };
        self.unpark(&mut st, &mut parked);
        r
    }

    /// Loader worker: batch `b` is complete.
    fn end(&self, b: i64) {
        let mut st = self.m.lock().unwrap();
        st.done.insert(b);
        self.wake(&mut st);
    }

    /// General producer: deliver item `seq`, blocking until `seq` is within `capacity` of the
    /// items taken (`admits`), or of the lowest seq not yet put if lower (`Seqs::window`).
    fn put(&self, seq: i64, sh: &Shared) -> Result<()> {
        let mut st = self.m.lock().unwrap();
        let mut parked = None;
        let r = loop {
            if st.closed {
                // closed by a main line that failed (`Runner::abandon`): an echo, not a cause
                if sh.aborted.load(Ordering::Relaxed) {
                    break Err(sh.abort_error());
                }
                break Err(anyhow!("put {seq} on a closed channel"));
            }
            if let Err(e) = st.seqs.check(seq) {
                break Err(e);
            }
            if admits(self.capacity, st.seqs.window(st.next_take), seq) {
                st.seqs.record(seq);
                st.done.insert(seq);
                self.wake(&mut st);
                break Ok(());
            }
            if sh.aborted.load(Ordering::Relaxed) {
                break Err(sh.abort_error());
            }
            let what = st.seqs.put_wait(self.capacity, st.next_take, seq);
            st = self.park(st, &mut parked, sh, &|| what.clone())?;
        };
        self.unpark(&mut st, &mut parked);
        r
    }

    /// Take the next item; `me` is the taker's fork path (`one_taker`).
    fn take(&self, sh: &Shared, me: &[(u64, &'static str, i64)]) -> Result<i64> {
        let mut st = self.m.lock().unwrap();
        one_taker(&mut st.taker, me)?;
        let mut parked = None;
        let r = loop {
            if let Some(e) = &st.failed {
                break Err(anyhow!("producer failed: {e}"));
            }
            if let Some(total) = self.total {
                if st.next_take >= total {
                    break Err(anyhow!("take after the last of {total} items"));
                }
            }
            let got = if self.ordered {
                let want = st.next_take;
                if st.done.remove(&want) { Some(want) } else { None }
            } else {
                st.done.iter().next().copied().map(|x| {
                    st.done.remove(&x);
                    x
                })
            };
            if let Some(x) = got {
                st.next_take += 1;
                self.wake(&mut st);
                break Ok(x);
            }
            if st.closed {
                if sh.aborted.load(Ordering::Relaxed) {
                    break Err(sh.abort_error());
                }
                break Err(anyhow!("take on a closed channel with nothing delivered"));
            }
            if sh.aborted.load(Ordering::Relaxed) {
                break Err(sh.abort_error());
            }
            st = self.park(st, &mut parked, sh, &|| "to take".to_string())?;
        };
        self.unpark(&mut st, &mut parked);
        r
    }

    /// A producer failed: the first cause is kept, so a worker that only saw the abort another
    /// worker raised never replaces that worker's error with "run aborted".
    fn fail(&self, msg: String) {
        let mut st = self.m.lock().unwrap();
        if st.failed.as_deref().is_none_or(|f| echoes_abort(f) && !echoes_abort(&msg)) {
            st.failed = Some(msg);
        }
        st.closed = true;
        self.wake(&mut st);
    }

    fn close(&self) {
        let mut st = self.m.lock().unwrap();
        st.closed = true;
        self.wake(&mut st);
    }

    fn taken(&self) -> i64 {
        self.m.lock().unwrap().next_take
    }
}

// ---------------------------------------------------------------- shared state

pub(crate) struct Shared {
    pub(crate) opts: RunOpts,
    pub(crate) coord: Arc<dyn Coordinator>,
    pub(crate) aborted: Arc<AtomicBool>,
    pub(crate) stats: Mutex<Stats>,
    pub(crate) actors: Mutex<Vec<ActorRecord>>,
    /// Barrier scopes each template participates in.
    pub(crate) scopes: HashMap<String, Vec<String>>,
    pub(crate) host: String,
    /// The files open under `mmap`, by path, so a `truncate` or `ftruncate` by any actor or
    /// lane shortens every mapping of the path (`Mapped`; `None` under every other API).
    pub(crate) mapped: Option<Mutex<Mapped>>,
    /// What the `mmap` backends count (zero under the others).
    pub(crate) mmap_stats: Arc<MmapStats>,
    /// `--series FILE`: a timeline's seconds, a JSON line each, from every actor of this host.
    pub(crate) series: Option<Mutex<std::io::BufWriter<std::fs::File>>>,
    /// When this host's run state was made: what a span outside a timeline counts its start
    /// from, for its five-minute windows (contract 0.24).
    pub(crate) origin: Instant,
    /// The memory there was to take when the run began, and what the threads of timelines'
    /// lanes have taken for their buffers: a thread that would pass it is an error, not the
    /// kernel's OOM killer (`Runner::timeline_loop`).
    pub(crate) memory: Option<u64>,
    pub(crate) lane_buffers: AtomicU64,
    /// The threads that run the abstract, live now and the most at once (`Live`).
    pub(crate) live: (AtomicU64, AtomicU64),
}

impl Shared {
    /// Write a timeline's complete seconds to the series, the instance's name in each line.
    pub(crate) fn put_series(&self, actor: &str, rows: Vec<crate::exec::SeriesRow>) -> Result<()> {
        let Some(w) = &self.series else { return Ok(()) };
        if rows.is_empty() {
            return Ok(());
        }
        let mut w = w.lock().unwrap();
        for r in rows {
            serde_json::to_writer(&mut *w, &r.json(actor))?;
            w.write_all(b"\n")?;
        }
        Ok(())
    }
}

impl Shared {
    /// This run's blocking backend: an actor thread's own, or an event loop's inline one.
    pub(crate) fn backend(&self) -> Box<dyn Backend> {
        self.opts.backend.make(self.opts.mmap, self.opts.mmap_consume, &self.mmap_stats)
    }

    /// What a thread that finds the run aborted reports: an echo (`echoes_abort`), never a
    /// cause, with the other host's reason when the coordinator has one.
    pub(crate) fn abort_error(&self) -> anyhow::Error {
        anyhow!("run aborted: {}", self.coord.abort_reason().unwrap_or_else(|| "another actor failed".into()))
    }
}

/// Per actor instance: its channels and its loader threads.
struct Instance {
    channels: Mutex<HashMap<String, Arc<Channel>>>,
    /// Forks made so far by the instance's threads, numbering each (`ActorState::fork`).
    fork: AtomicU64,
    loaders: Mutex<Vec<(String, JoinHandle<(Result<()>, Stats)>)>>,
    watch: Arc<Watch>,
}

// an actor's open files by path, under the fast unkeyed hash (A4)
type Fds = crate::fasthash::HashMap<Arc<str>, Arc<OpenFile>>;

/// Files opened by this actor, plus what the parent had open at the fork.
pub(crate) struct FdTable {
    pub(crate) own: Fds,
    inherited: Option<Arc<FdTable>>,
    closed: crate::fasthash::HashSet<Arc<str>>,
}

impl FdTable {
    pub(crate) fn get(&self, path: &str) -> Option<Arc<OpenFile>> {
        if let Some(fd) = self.own.get(path) {
            return Some(fd.clone());
        }
        if self.closed.contains(path) {
            return None;
        }
        self.inherited.as_ref().and_then(|p| p.get(path))
    }

    fn freeze(&self) -> Arc<FdTable> {
        Arc::new(FdTable { own: self.own.clone(), inherited: self.inherited.clone(), closed: self.closed.clone() })
    }
}

/// Sleep until `d`, a `compute`'s deadline (`ActorState::pace`), looking at `aborted` every
/// `POLL`; `false` when the run was told to stop first.
pub(crate) fn sleep_until(d: Instant, aborted: &AtomicBool) -> bool {
    loop {
        if aborted.load(Ordering::Relaxed) {
            return false;
        }
        let now = Instant::now();
        if d <= now {
            return true;
        }
        std::thread::sleep((d - now).min(POLL));
    }
}

/// Timer slack of 1 ns for this thread and every thread it creates from here on (slack is
/// per thread and inherited at creation): the default 50 µs would let every `compute` sleep
/// and timed wait overshoot by up to that much, and by how much depends on the backend's
/// wait (`io_uring`'s timeouts are not slackened alike), so emulated GPU time would differ
/// between backends. Called before the run spawns any thread.
pub(crate) fn tight_timers() {
    // SAFETY: PR_SET_TIMERSLACK takes a plain integer and touches only this thread
    unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong) };
}

/// A thread's panic as its error, with the panic's message.
pub(crate) fn panicked(p: Box<dyn std::any::Any + Send>) -> anyhow::Error {
    let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
    anyhow!("panicked: {}", msg.as_deref().unwrap_or("(no message)"))
}

/// What refuses a thread, for the errors that say so.
const TASK_LIMITS: &str = "a limit on tasks is reached, `ulimit -u` (every task of this user on the host), the cgroup's `pids.max`, or `kernel.threads-max`";

/// The kernel refused `what` a thread: the error, which names the limits a refusal is of.
pub fn refused_thread(what: &str, e: std::io::Error) -> anyhow::Error {
    match e.raw_os_error() {
        Some(libc::EAGAIN) => anyhow!("{what}: the kernel refused a thread: {e}: {TASK_LIMITS}"),
        _ => anyhow!("{what}: the kernel refused a thread: {e}"),
    }
}

/// `refused_thread`, in a run: the threads already started stop too, rather than wait for what
/// the missing one was to do.
pub(crate) fn no_thread(sh: &Shared, what: &str, e: std::io::Error) -> anyhow::Error {
    sh.aborted.store(true, Ordering::Relaxed);
    refused_thread(what, e)
}

/// Where the instances' threads and the one that starts them, or the event loops, wait until each has its buffers. It
/// opens for nobody when a thread could not be started: those waiting go, and run nothing (RC4:
/// `std::sync::Barrier` would hold them for the one that never comes).
pub(crate) struct StartGate {
    /// How many are still to come, and whether one never will.
    m: Mutex<(usize, bool)>,
    cv: Condvar,
}

impl StartGate {
    pub(crate) fn new(n: usize) -> Self {
        StartGate { m: Mutex::new((n, false)), cv: Condvar::new() }
    }

    /// Wait for the others; false when the run is not to begin.
    pub(crate) fn wait(&self) -> bool {
        let mut g = self.m.lock().unwrap();
        g.0 -= 1;
        self.cv.notify_all();
        while g.0 > 0 && !g.1 {
            g = self.cv.wait(g).unwrap();
        }
        !g.1
    }

    pub(crate) fn call_off(&self) {
        self.m.lock().unwrap().1 = true;
        self.cv.notify_all();
    }
}

/// An error that only echoes the abort another thread raised ("run aborted: another actor
/// failed", "producer failed: run aborted", a barrier left on the abort), not a cause.
pub(crate) fn echoes_abort(e: &str) -> bool {
    e.contains("run aborted") || e.contains(OPEN_FAILED)
}

/// What a `trace`'s use of an open says when that open failed: the open's own error is the cause.
pub(crate) const OPEN_FAILED: &str = "failed in this run; its later uses cannot be issued";

/// Keep the run's root cause in `slot`: the first error that is not an echo of the abort, else
/// the first. Threads end and are joined in any order, and a thread that only saw the abort
/// can be joined (or fail a channel) before the one that raised it.
pub(crate) fn keep_cause(slot: &mut Option<anyhow::Error>, e: anyhow::Error) {
    match slot {
        Some(s) if !echoes_abort(&format!("{s:#}")) || echoes_abort(&format!("{e:#}")) => {}
        _ => *slot = Some(e),
    }
}

/// A buffer the runner could not allocate for an op: the op's error, so the run ends with
/// the op and its size named, never a panic. No errno, so no `expect` can make it pass.
pub(crate) fn alloc_failed(size: usize) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("buffer allocation of {size} bytes failed"))
}

// ---------------------------------------------------------------- stop signals

/// The first `SIGINT` or `SIGTERM` caught (`catch_stop_signals`); 0 before one.
static STOP_SIGNAL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

extern "C" fn on_stop_signal(sig: libc::c_int) {
    // the second exits at once, with the first's status
    if let Err(first) = STOP_SIGNAL.compare_exchange(0, sig, Ordering::SeqCst, Ordering::SeqCst) {
        // SAFETY: `_exit` is async-signal-safe
        unsafe { libc::_exit(128 + first) };
    }
}

/// Catch `SIGINT` (Ctrl-C) and `SIGTERM` (what Slurm, systemd, docker, and `timeout` send) from
/// here on: the first is noted for [`stop_signal`], which the command polls to stop its work
/// and say so (`run` writes its report, `datagen` its manifests), the second exits at once
/// with 128 + the first's number. A signal ignored when the process started (`nohup`, a
/// non-interactive shell's background job) stays ignored. The command line's, never a
/// library caller's (runner/REFERENCE.md §12, aeiou(1) EXIT STATUS).
pub fn catch_stop_signals() {
    for sig in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: plain sigaction calls on zeroed structs; the handler only touches an atomic
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, std::ptr::null(), &mut old) == 0 && old.sa_sigaction == libc::SIG_IGN {
                continue;
            }
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_stop_signal as extern "C" fn(libc::c_int) as usize;
            sa.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

/// The stop signal caught, if one was (`catch_stop_signals`).
pub fn stop_signal() -> Option<i32> {
    Some(STOP_SIGNAL.load(Ordering::SeqCst)).filter(|&s| s != 0)
}

/// `SIGINT`, `SIGTERM`: the name a message gives a stop signal.
pub fn signal_name(sig: i32) -> String {
    match sig {
        libc::SIGINT => "SIGINT".into(),
        libc::SIGTERM => "SIGTERM".into(),
        s => format!("signal {s}"),
    }
}

/// A command a stop signal ended (`aeiou` exits 128 + the signal's number: 130, 143).
#[derive(Debug)]
pub struct Interrupted(pub i32);

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "interrupted ({})", signal_name(self.0))
    }
}

impl std::error::Error for Interrupted {}

/// A run that completed and failed a constraint known after it (a lock's rules, contract 0.11):
/// a valid run that did not pass, its report written with every verdict, exit status 3
/// (`DESIGN_REVIEW.md` §3.78 point 9).
#[derive(Debug)]
pub struct DidNotPass(pub String);

impl std::fmt::Display for DidNotPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "did not pass: {}", self.0)
    }
}

impl std::error::Error for DidNotPass {}

/// Touches every page of a fresh buffer, so its page faults are the runner's, taken when it
/// is allocated, and never inside the op the kernel first copies into it (RC1 review).
pub(crate) fn prefault(ptr: *mut u8, len: usize) {
    let mut i = 0;
    while i < len {
        // SAFETY: `ptr` is a live allocation of at least `len` bytes
        unsafe { ptr.add(i).write_volatile(0) };
        i += ALIGN;
    }
}

/// A page-aligned buffer ring: successive I/Os land in successive slices so copies are not
/// cache-hot (`NAPKIN_MATH.md` §2.2). Allocated on first use, grown to fit the largest op,
/// and pre-faulted; `reserve` does both before an op's clock starts.
pub(crate) struct Ring {
    pub(crate) ptr: *mut u8,
    /// Its faulted bytes, where the slices are.
    cap: usize,
    /// The bytes allocated: more, where a read asked more than it returns (RC6).
    room: usize,
    pos: usize,
    target: usize,
}

unsafe impl Send for Ring {}

impl Ring {
    pub(crate) fn new(target: usize) -> Self {
        Ring { ptr: std::ptr::null_mut(), cap: 0, room: 0, pos: 0, target: target.max(ALIGN) }
    }

    fn ensure(&mut self, len: usize) -> std::io::Result<()> {
        self.ensure_for(len, len)
    }

    /// Room for an op of `len` bytes that moves `hot` of them: those alone are faulted in.
    fn ensure_for(&mut self, len: usize, hot: usize) -> std::io::Result<()> {
        let want = if self.cap == 0 && len > 0 { self.target.max(hot) } else { self.cap.max(hot) };
        if want > self.cap || len > self.room {
            let cap = ((want + ALIGN - 1) / ALIGN) * ALIGN;
            let room = cap.max(((len + ALIGN - 1) / ALIGN) * ALIGN);
            let layout = std::alloc::Layout::from_size_align(room, ALIGN).map_err(|_| alloc_failed(room))?;
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(alloc_failed(room));
            }
            prefault(ptr, cap);
            self.free();
            (self.ptr, self.cap, self.room, self.pos) = (ptr, cap, room, 0);
        }
        Ok(())
    }

    pub(crate) fn slice(&mut self, len: usize) -> std::io::Result<&mut [u8]> {
        self.slice_for(len, len)
    }

    /// A slice of `len` bytes, the first `hot` of them faulted in: the call's whole length is the
    /// ring's own memory, whatever the file turns out to hold.
    pub(crate) fn slice_for(&mut self, len: usize, hot: usize) -> std::io::Result<&mut [u8]> {
        // before the first allocation there is no pointer to make even an empty slice of (RC4)
        if len == 0 {
            return Ok(&mut []);
        }
        self.ensure_for(len, hot)?;
        let aligned = ((hot + ALIGN - 1) / ALIGN) * ALIGN;
        if self.pos + aligned > self.cap || self.pos + len > self.room {
            self.pos = 0;
        }
        let s = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(self.pos), len) };
        self.pos += aligned;
        Ok(s)
    }

    fn free(&mut self) {
        if !self.ptr.is_null() {
            let layout = std::alloc::Layout::from_size_align(self.room, ALIGN).unwrap();
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            self.ptr = std::ptr::null_mut();
            (self.cap, self.room) = (0, 0);
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.free();
    }
}

// ---------------------------------------------------------------- per-actor state

/// What every actor instance or sub-actor carries whichever driver runs it: its files, its
/// payload filler, its statistics, and the bookkeeping the namespace manifests need. The
/// thread-per-actor `Runner` (the blocking backends) and the event loops (`uring.rs`,
/// `aio.rs`) both build on it, so an op is checked and recorded the same way under every
/// backend.
pub(crate) struct ActorState {
    pub(crate) fds: FdTable,
    pub(crate) filler: Filler,
    pub(crate) st: Stats,
    pub(crate) takes: Vec<TakeRec>,
    /// The actor instance's main line (not a sub-actor).
    pub(crate) main: bool,
    /// The forks from the main line to this sub-actor: per fork, its instance (`Instance::fork`
    /// or the event loop's count), its index name, and this sub-actor's index; empty on the main
    /// line. Which of them takes on a channel is checked against it (`one_taker`).
    pub(crate) fork: ForkPath,
    pub(crate) template: &'static str,
    pub(crate) actor: i64,
    pub(crate) started: Instant,
    /// Where the last `compute` (or trace gap) ends when nothing else has happened since: the
    /// next one is paced from it, not from when the sleep returned, so oversleeping does not
    /// add up over a run of consecutive computes (`pace`). Cleared by every other step.
    pub(crate) pace: Option<Instant>,
    /// The step this instance is in, once it has taken (`StepTimes`), and when the compute it
    /// is sleeping began.
    pub(crate) step: Option<OpenStep>,
    pub(crate) compute_from: Option<Instant>,
    /// The spans outside a timeline this actor is in, with when it reached each (contract 0.24).
    pub(crate) spans: Vec<(&'static str, Instant)>,
    /// Each phase's CPU (A4): on where this state has a thread of its own; the phase of its
    /// last op and the thread's time when its ops entered it.
    pub(crate) phase_cpu: bool,
    /// Its POSIX ops are io_uring requests, which the kernel cancels when it has no thread for them.
    pub(crate) uring: bool,
    pub(crate) cur_phase: Option<String>,
    pub(crate) cur_cpu: (u64, u64),
}

impl Drop for ActorState {
    /// The files the abstract left open when the actor ends, held by nothing else, are left to
    /// the process's exit rather than closed (G29): the application's own end closes nothing.
    /// That is the actor instance's end; a sub-actor's (a `parallel`'s, a loader's worker, a
    /// timeline's lane) is no process's, and what it leaves open is closed then (2026-12-29, RC2).
    fn drop(&mut self) {
        if !self.main {
            return;
        }
        for (_, f) in self.fds.own.drain() {
            if let Ok(f) = Arc::try_unwrap(f) {
                f.leave_open();
            }
        }
    }
}

impl ActorState {
    /// `threads` is what this actor adds to the report's OS thread count (1 when it is one).
    pub(crate) fn new(sh: &Shared, template: &'static str, actor: i64, main: bool, inherited: Option<Arc<FdTable>>, threads: u64) -> Self {
        ActorState {
            fds: FdTable { own: Default::default(), inherited, closed: Default::default() },
            filler: Filler::new(sh.opts.write_compress),
            st: Stats { threads, ..Default::default() },
            takes: Vec::new(),
            main,
            fork: Vec::new(),
            template,
            actor,
            started: Instant::now(),
            pace: None,
            step: None,
            compute_from: None,
            spans: Vec::new(),
            phase_cpu: !sh.opts.event_loop(),
            uring: sh.opts.backend == BackendKind::Uring,
            cur_phase: None,
            cur_cpu: (0, 0),
        }
    }

    /// This thread's CPU time, user and system, nanoseconds.
    fn thread_cpu() -> (u64, u64) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut ru) } != 0 {
            return (0, 0);
        }
        let ns = |t: libc::timeval| t.tv_sec as u64 * 1_000_000_000 + t.tv_usec as u64 * 1000;
        (ns(ru.ru_utime), ns(ru.ru_stime))
    }

    /// The ops have moved to phase `next` (or out of every phase): the thread time since they
    /// entered the last one is that phase's.
    fn switch_phase(&mut self, next: Option<&str>) {
        let now = Self::thread_cpu();
        if let Some(p) = self.cur_phase.take() {
            let e = self.st.phases.entry(p).or_default();
            *e.cpu_user_ns.get_or_insert(0) += now.0.saturating_sub(self.cur_cpu.0);
            *e.cpu_sys_ns.get_or_insert(0) += now.1.saturating_sub(self.cur_cpu.1);
        }
        self.cur_phase = next.map(str::to_string);
        self.cur_cpu = now;
    }

    /// An op of phase `phase` is about to be issued: called before its bytes are made, so the
    /// phase's first op is in its CPU (RC4: the switch came once that op had completed).
    pub(crate) fn enter(&mut self, phase: Option<&str>) {
        if self.phase_cpu && phase != self.cur_phase.as_deref() {
            self.switch_phase(phase);
        }
    }

    /// The thread leaves the phase it is in, whose CPU is counted to here.
    fn leave_phase(&mut self) {
        self.enter(None);
    }

    /// A sub-actor's state: sees the files this one has open at the fork, and has its forks.
    pub(crate) fn child(&self, sh: &Shared, threads: u64) -> ActorState {
        let mut a = ActorState::new(sh, self.template, self.actor, false, Some(self.fds.freeze()), threads);
        a.fork = self.fork.clone();
        a
    }

    /// Sub-actor `k` (index name `index`) of fork instance `fork` of this one.
    pub(crate) fn sub(&self, sh: &Shared, threads: u64, fork: u64, index: &'static str, k: i64) -> ActorState {
        let mut a = self.child(sh, threads);
        a.fork.push((fork, index, k));
        a
    }

    /// An `O_DIRECT` backend: an unaligned write cannot be issued (it would need
    /// read-modify-write); an unaligned read is rounded out to alignment by the driver and
    /// the requested part counted (what an `O_DIRECT` shim under a buffered application has
    /// to do).
    pub(crate) fn check_align(&self, sh: &Shared, op: &Op) -> Result<()> {
        if op.kind == OpKind::Write && sh.opts.backend.direct() && (op.offset % ALIGN as i64 != 0 || op.len % ALIGN as i64 != 0) {
            bail!(
                "write {} off={} len={}: `{}` needs {ALIGN}-byte alignment for writes; use --cache per-open",
                op.path,
                op.offset,
                op.len,
                sh.opts.backend.describe()
            );
        }
        Ok(())
    }

    pub(crate) fn fd(&self, path: &str) -> std::io::Result<Arc<OpenFile>> {
        self.fds.get(path).ok_or_else(|| std::io::Error::from_raw_os_error(libc::EBADF))
    }

    /// After a successful open: own the handle. No record of the path is kept (A4's fix 3: the
    /// names a run makes are its plan's).
    pub(crate) fn opened(&mut self, sh: &Shared, path: &str, _aux: u64, file: OpenFile) {
        let file = Arc::new(file);
        if let Some(m) = &sh.mapped {
            m.lock().unwrap_or_else(|e| e.into_inner()).add(path, &file);
        }
        self.fds.own.insert(Arc::from(path), file);
    }

    /// `close`: give up this actor's reference (the descriptor closes with the last one, and
    /// `close(2)`'s error is the op's); a file inherited from the parent is marked closed here
    /// without closing it there.
    pub(crate) fn close(&mut self, path: &str) -> std::io::Result<()> {
        self.give_up(path)?.map_or(Ok(()), crate::backend::close)
    }

    /// This actor's reference, given up; none of an inherited file, marked closed here.
    pub(crate) fn give_up(&mut self, path: &str) -> std::io::Result<Option<Arc<OpenFile>>> {
        let key: Arc<str> = Arc::from(path);
        match self.fds.own.remove(&key) {
            Some(f) => Ok(Some(f)),
            None if self.fds.get(path).is_none() => Err(std::io::Error::from_raw_os_error(libc::EBADF)),
            None => {
                self.fds.closed.insert(key);
                Ok(None)
            }
        }
    }

    /// Whether this instance, come to a hook of `scope`, calls it out (`hook::claims`).
    pub(crate) fn claims(&mut self, scope: crate::ast::HookScope, opts: &RunOpts) -> bool {
        if scope != crate::ast::HookScope::Instance {
            self.st.hook_seq += 1;
        }
        crate::hook::claims(scope, self.st.hook_seq, (opts.rank + opts.rank_rotate).rem_euclid(opts.ranks.max(1)) == 0)
    }

    /// Hook `name`, called out for this instance, ended.
    pub(crate) fn called(&mut self, name: &str, took: Result<Duration>) -> Result<()> {
        let took = took.with_context(|| format!("{}#{}", self.template, self.actor))?;
        let e = self.st.hooks.entry(name.to_string()).or_default();
        e.calls += 1;
        e.ns += took.as_nanos() as u64;
        Ok(())
    }

    /// A `hook` or an `emit` (contract 0.41): a hook called out here where this instance claims it
    /// (an event loop calls one out on a thread of its own, `uring.rs`), an emit's value kept
    /// under its name.
    pub(crate) fn callout(&mut self, c: &Control, ctx: &OpCtx, opts: &RunOpts) -> Result<()> {
        match *c {
            Control::Hook { name, scope } => {
                if self.claims(scope, opts) {
                    self.called(name, crate::hook::call(name, &crate::hook::Place { instance: ctx.actor, rank: opts.rank }))?;
                }
            }
            Control::Emit { name, value, reduce, instant } => {
                self.st.emits.entry(name.to_string()).or_insert_with(|| crate::clock::Emitted::new(reduce, instant)).add(value);
            }
            _ => unreachable!("a hook or an emit"),
        }
        Ok(())
    }

    fn record(&mut self, op: &Op, ctx: &OpCtx, ns: u64, transferred: u64) {
        self.pace = None;
        self.st.ops += 1;
        *self.st.counts.at(op.kind) += 1;
        self.st.lat.at(op.kind).add(ns);
        self.st.io_ns += ns;
        match op.kind {
            OpKind::Read => self.st.bytes_read += transferred,
            OpKind::Write => self.st.bytes_written += transferred,
            _ => {}
        }
        self.st.fingerprint = self.st.fingerprint.wrapping_add(op_hash(op, ctx));
        if let Some(p) = ctx.phase {
            // the phase's entry found by its name, made once (no allocation an op)
            if !self.st.phases.contains_key(p) {
                self.st.phases.insert(p.to_string(), PhaseStats::default());
            }
            let e = self.st.phases.get_mut(p).expect("inserted");
            e.ops += 1;
            e.io_ns += ns;
            if crate::clock::running() {
                let end = crate::clock::now();
                e.marks.add(end - ns as i64, end);
            }
            match op.kind {
                OpKind::Read => e.bytes_read += transferred,
                OpKind::Write => e.bytes_written += transferred,
                _ => {}
            }
        }
    }

    /// The structural check of an op's result and its recording: a read must return the
    /// computed count, a write its length, `readdir` the computed entries; a failure must be
    /// in the statement's `expect` list.
    /// `settle` for a line of a `trace` node: a call its file shows failing (`expect` is its
    /// traced errno) that succeeds here is counted, to be warned of, never refused (§3.93
    /// item 5); in an abstract, an `expect` is an error allowed, and success is the rule.
    /// A `span` outside a timeline begins or ends (contract 0.24): its D, the elapsed time from
    /// the instant this actor reached it to now, its body's last op completed and every
    /// `parallel` in it joined, recorded under its name with its start on the run's clock.
    pub(crate) fn span(&mut self, sh: &Shared, begin: Option<&'static str>) {
        match begin {
            Some(name) => self.spans.push((name, Instant::now())),
            None => {
                let (name, at) = self.spans.pop().expect("a span's end follows its begin");
                let start = at.saturating_duration_since(sh.origin).as_nanos() as i64;
                self.st.spans.entry(name.to_string()).or_default().push((start, at.elapsed().as_nanos() as i64, 0, -1));
            }
        }
    }

    /// A mapping's read (`mapped`) that ends inside its range ended with its file, and is done.
    pub(crate) fn settle_line(&mut self, op: &Op, mapped: bool, ctx: &OpCtx, r: std::io::Result<i64>, ns: u64) -> Result<()> {
        if let (Ok(_), Some(e)) = (&r, op.expect.first()) {
            *self.st.unreproduced_errors.entry(format!("{} {e}", op.kind.name())).or_insert(0) += 1;
        }
        match r {
            Ok(n) if mapped && (0..op.bytes).contains(&n) && n != crate::uring::rw_len(op.bytes) => {
                // one longer than its file may have been the trace's too (a shared library's, by ld.so)
                if n == 0 {
                    self.st.mapped_short.0 += 1;
                    self.st.mapped_short.1 += op.bytes as u64;
                }
                self.record(op, ctx, ns, n as u64);
                Ok(())
            }
            r => self.settle(op, ctx, r, ns),
        }
    }

    pub(crate) fn settle(&mut self, op: &Op, ctx: &OpCtx, r: std::io::Result<i64>, ns: u64) -> Result<()> {
        let where_ = || {
            let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
            format!("{}#{} [{}] {} {}", ctx.template, ctx.actor, idx.join(","), op.kind.name(), op.path)
        };
        match r {
            Ok(n) => {
                let transferred = match op.kind {
                    OpKind::Read | OpKind::Write => {
                        // a write is checked as its length, a trace's short one included
                        let want = if op.kind == OpKind::Write { op.len } else { op.bytes };
                        if let Some(e) = over_one_call(op.kind, want).filter(|_| n == crate::uring::rw_len(want)) {
                            bail!("{}: off={} len={}: {e}", where_(), op.offset, op.len);
                        }
                        if n != want && op.kind == OpKind::Write {
                            bail!("{}: off={} len={}: a {}, {n} of {want} bytes taken", where_(), op.offset, op.len, crate::space::SHORT_WRITE);
                        }
                        if n > want {
                            bail!("{}: off={} len={}: a read of {n} bytes where {want} were planned: the file goes on past the end the plan gives it, so the parameters, or the trace, do not describe what is stored", where_(), op.offset, op.len);
                        }
                        if n != want {
                            bail!("{}: off={} len={}: a short read, {n} of {want} bytes: the storage answered short, or no longer holds all that was stored (a dataset's corpus then does not match its definition), or a namespace's file was never as long as the plan takes it to be (`aeiou dry-run` warns where the abstract shows that)", where_(), op.offset, op.len);
                        }
                        n as u64
                    }
                    OpKind::Readdir => {
                        if op.bytes >= 0 && n != op.bytes {
                            bail!("{}: expected {} entries, found {}: the corpus does not match the dataset definition", where_(), op.bytes, n);
                        }
                        0
                    }
                    _ => 0,
                };
                self.record(op, ctx, ns, transferred);
                Ok(())
            }
            Err(e) => {
                let code = crate::object::errno_of(&e).unwrap_or(0);
                let name = errno_name(code);
                if op.expect.iter().any(|x| errno_is(x, code)) {
                    self.st.expected_errors += 1;
                    self.record(op, ctx, ns, 0);
                    Ok(())
                } else {
                    let mut extra = String::new();
                    if matches!(op.kind, OpKind::Read | OpKind::Write) {
                        extra = format!(" off={} len={}", op.offset, op.len);
                    }
                    if code == libc::EMFILE {
                        extra.push_str(" [RLIMIT_NOFILE reached: the `limits:` lines at startup have the estimate and the limit]");
                    }
                    // the loop cancels its requests only as it ends, and settles none of those
                    if code == libc::ECANCELED && self.uring {
                        extra.push_str(&format!(" [aeiou did not cancel it: the kernel cancels an io_uring request when it is refused the thread (an io-wq worker) to carry it out: {TASK_LIMITS}]"));
                    }
                    if code == 0 {
                        // not the system's errno (a buffer the runner could not allocate)
                        return Err(anyhow!("{}{}: {}", where_(), extra, e));
                    }
                    Err(anyhow!("{}{}: {} ({})", where_(), extra, e, name))
                }
            }
        }
    }

    /// When a `compute` of `scaled` ns (already time-scaled) ends: `scaled` after the end of
    /// the previous one when the actor did nothing in between, else after now (an op's
    /// completion, a take, a barrier: the application computes once it has what it waited
    /// for). Sleeping until this absolute deadline keeps the emulated time of a run of
    /// computes its sum whatever the timer's overshoot, on every backend alike.
    pub(crate) fn pace(&mut self, scaled: u64) -> Instant {
        let d = self.pace.unwrap_or_else(Instant::now) + Duration::from_nanos(scaled);
        self.pace = Some(d);
        d
    }

    /// `compute`: recorded unscaled, and against the last take.
    pub(crate) fn computed(&mut self, ns: u64) {
        self.st.compute_ns += ns;
        if let Some(last) = self.takes.last_mut() {
            last.compute_ns += ns;
        }
    }

    pub(crate) fn took(&mut self, stall_ns: u64) {
        self.st.takes += 1;
        self.takes.push(TakeRec { stall_ns, compute_ns: 0 });
        // the step before ends where this one begins: its compute, and its delay from the end of
        // that compute (its start when it computed nothing) to now
        let now = Instant::now();
        let index = match self.step.take() {
            Some(s) => {
                self.st.steps.compute.add(s.compute_ns);
                let from = s.compute_end.unwrap_or(s.start);
                self.st.steps.delay(now.saturating_duration_since(from).as_nanos() as u64, self.template, self.actor, s.index);
                s.index + 1
            }
            None => 0,
        };
        self.step = Some(OpenStep { start: now, compute_ns: 0, compute_end: None, index });
    }

    /// A `compute` sleep begins (`StepTimes`); counted only inside a step.
    pub(crate) fn compute_begin(&mut self) {
        if self.step.is_some() {
            self.compute_from = Some(Instant::now());
        }
    }

    /// The `compute` sleep that `compute_begin` began has ended.
    pub(crate) fn compute_end(&mut self) {
        if let (Some(s), Some(t0)) = (self.step.as_mut(), self.compute_from.take()) {
            let now = Instant::now();
            s.compute_ns += now.saturating_duration_since(t0).as_nanos() as u64;
            s.compute_end = Some(now);
        }
    }

    /// When an actor ends: an object it opened for writing and never closed. Its upload is
    /// sent by the `close`, so without one the bytes written, counted and created in the
    /// manifest, would vanish; the run fails instead (V18).
    pub(crate) fn unclosed(&self) -> Result<()> {
        let open = self.fds.own.iter().filter(|(_, f)| f.as_object().is_some_and(|h| h.unfinished())).map(|(p, _)| p.as_ref()).min();
        match open {
            Some(path) => bail!("{path}: opened for writing and never closed, so its upload was never sent and the object was not made; an object of a namespace declared `protocol: s3` is made by its close (V18)"),
            None => Ok(()),
        }
    }

    /// What every actor hands to the run when it ends: for a main line its barrier departures,
    /// its take record, and its statistics (a sub-actor's statistics go to its parent).
    pub(crate) fn finish_shared(&mut self, sh: &Shared) {
        self.leave_phase();
        if self.main {
            // the last step has its compute and no next step to be delayed
            if let Some(s) = self.step.take() {
                self.st.steps.compute.add(s.compute_ns);
            }
            if let Some(scopes) = sh.scopes.get(self.template) {
                for s in scopes {
                    sh.coord.leave(s);
                }
            }
            sh.actors.lock().unwrap().push(ActorRecord {
                template: self.template.to_string(),
                actor: self.actor,
                takes: std::mem::take(&mut self.takes),
                elapsed: self.started.elapsed(),
            });
            sh.stats.lock().unwrap().merge(&std::mem::take(&mut self.st));
        }
    }
}

thread_local! {
    /// The buffers a thread builds an op's paths in (`Endpoints::c_path`): its path, and a
    /// rename's target.
    static C_PATH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static C_PATH2: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Issue the op through a blocking backend; `Ok(n)` is the count it returned (bytes, entries,
/// or 0). The `sync` sink's whole backend, and what the `io_uring` loop runs inline for the
/// ops the ring has no opcode for (`lseek`, `ioctl`, `readdir`) or the kernel lacks.
///
/// A write's bytes are `wb`, made before the op's clock starts (`write_bytes`).
pub(crate) fn issue_blocking(be: &mut dyn Backend, sh: &Shared, a: &mut ActorState, rbuf: &mut Ring, wb: &[u8], op: &Op) -> std::io::Result<i64> {
    // a path built into this thread's buffer for the one call that takes it (A4: no allocation)
    let full = |rel: &str, f: &mut dyn FnMut(&std::ffi::CStr) -> std::io::Result<i64>| -> std::io::Result<i64> {
        C_PATH.with(|b| {
            let mut b = b.borrow_mut();
            f(sh.opts.endpoints.c_path(&sh.opts.root, rel, &mut b)?)
        })
    };
    match op.kind {
        OpKind::Open => {
            let mode = crate::vm::open_mode(op.aux).unwrap_or(0o644);
            let mut fd = None;
            full(op.path, &mut |c| {
                fd = Some(be.open(c, op.aux & 0xffff_ffff, mode)?);
                Ok(0)
            })?;
            a.opened(sh, op.path, op.aux, fd.expect("opened"));
            Ok(0)
        }
        OpKind::Close => {
            a.close(op.path).map(|_| 0)
        }
        OpKind::Read => {
            let fd = a.fd(op.path)?;
            let al = ALIGN as i64;
            let len = op.issue_len();
            if sh.opts.touches() {
                return be.touch(&fd, len as usize, op.offset).map(|n| n as i64);
            }
            if sh.opts.backend.direct() && (op.offset % al != 0 || len % al != 0) {
                // round out; O_DIRECT needs the offset, length, and buffer aligned
                let (lo, hi) = round_out(op.offset, len);
                let buf = rbuf.slice_for((hi - lo) as usize, ring_need(&sh.opts, op).0)?;
                let n = be.read(&fd, buf, Some(lo))? as i64;
                let got = (n - (op.offset - lo)).clamp(0, len);
                if !op.positioned && !be.positional() {
                    // keep the file position where a plain read would have left it
                    be.lseek(&fd, op.offset + got, crate::ast::Whence::SET)?;
                }
                return Ok(got);
            }
            let buf = rbuf.slice_for(len as usize, ring_need(&sh.opts, op).0)?;
            let off = if op.positioned || be.positional() { Some(op.offset) } else { None };
            be.read(&fd, buf, off).map(|n| n as i64)
        }
        OpKind::Write => {
            let fd = a.fd(op.path)?;
            let off = if op.positioned || be.positional() { Some(op.offset) } else { None };
            let n = be.write(&fd, wb, off)? as i64;
            if off.is_none() && op.bytes != op.len && n == op.len {
                // a trace's short or failed write: keep the file position where the
                // application's call left it, as a positional backend does
                be.lseek(&fd, op.offset + op.bytes, crate::ast::Whence::SET)?;
            }
            Ok(n)
        }
        OpKind::Lseek => {
            let fd = a.fd(op.path)?;
            match crate::ast::Whence::from_code(op.aux) {
                // an API with no file position leaves the descriptor's at 0: the application's is
                // the VM's, and the seek is to where it lands (RC3)
                crate::ast::Whence::CUR if op.expect.is_empty() && !sh.opts.backend.moves_position() => be.lseek(&fd, op.bytes, crate::ast::Whence::SET),
                w => be.lseek(&fd, op.offset, w),
            }
        }
        OpKind::Ioctl => {
            let fd = a.fd(op.path)?;
            be.ioctl(&fd, crate::ast::IoctlRequest::from_code(op.aux)).map(|_| 0)
        }
        OpKind::Fadvise => {
            let fd = a.fd(op.path)?;
            be.fadvise(&fd, op.offset, op.len, crate::ast::Advice::from_code(op.aux)).map(|_| 0)
        }
        OpKind::Fstat => {
            let fd = a.fd(op.path)?;
            be.fstat(&fd)
        }
        OpKind::Stat => full(op.path, &mut |c| be.stat(c)),
        OpKind::Access => full(op.path, &mut |c| be.access(c, op.aux as i32).map(|_| 0)),
        OpKind::Fsync => {
            let fd = a.fd(op.path)?;
            be.fsync(&fd).map(|_| 0)
        }
        OpKind::Fdatasync => {
            let fd = a.fd(op.path)?;
            be.fdatasync(&fd).map(|_| 0)
        }
        OpKind::Unlink => {
            full(op.path, &mut |c| be.unlink(c).map(|_| 0))?;
            Ok(0)
        }
        OpKind::Truncate => {
            let open = a.fds.get(op.path);
            full(op.path, &mut |c| be.truncate(c, op.len, open.as_deref()).map(|_| 0))?;
            resized(be, sh, op);
            Ok(0)
        }
        OpKind::Ftruncate => {
            let fd = a.fd(op.path)?;
            be.ftruncate(&fd, op.len)?;
            resized(be, sh, op);
            Ok(0)
        }
        OpKind::Fallocate => {
            let fd = a.fd(op.path)?;
            be.fallocate(&fd, op.offset, op.len, op.aux).map(|_| 0)
        }
        OpKind::Mkdir => {
            full(op.path, &mut |c| be.mkdir(c, op.aux as u32).map(|_| 0))?;
            Ok(0)
        }
        OpKind::Rmdir => {
            full(op.path, &mut |c| be.rmdir(c).map(|_| 0))?;
            Ok(0)
        }
        OpKind::Rename => {
            full(op.path, &mut |from| {
                C_PATH2.with(|b| {
                    let mut b = b.borrow_mut();
                    let to = sh.opts.endpoints.c_path(&sh.opts.root, op.path2.unwrap_or(""), &mut b)?;
                    be.rename(from, to).map(|_| 0)
                })
            })?;
            Ok(0)
        }
        OpKind::Readdir => {
            let fd = a.fd(op.path)?;
            be.readdir(&fd).map(|n| n as i64)
        }
    }
}

/// Of a read or write of `want` bytes, the kernel's limit per call where it is over it: such an op
/// never moves them all, whatever the storage, so it is no short write (`space::explain`).
pub(crate) fn over_one_call(kind: OpKind, want: i64) -> Option<String> {
    let most = crate::uring::rw_len(want);
    (want > most).then(|| format!("a {} of {want} bytes, and one call moves at most {most} bytes (Linux's MAX_RW_COUNT) on any storage: split it", kind.name()))
}

/// The `O_DIRECT` rounding of an unaligned `[offset, offset + len)`: aligned `[lo, hi)`.
pub(crate) fn round_out(offset: i64, len: i64) -> (i64, i64) {
    let al = ALIGN as i64;
    (offset - offset.rem_euclid(al), (offset + len + al - 1) / al * al)
}

/// Sizes the ring `issue_blocking` takes `op`'s buffer from, before the op's clock starts: a
/// ring is allocated, grown, and pre-faulted by the runner, never inside the op's latency.
fn reserve(sh: &Shared, rbuf: &mut Ring, wbuf: &mut Ring, op: &Op) -> std::io::Result<()> {
    let (read, write) = ring_need(&sh.opts, op);
    rbuf.ensure_for(read_room(&sh.opts, op).max(read), read)?;
    wbuf.ensure(write)
}

/// The length of the buffer a read is given: what its call asks, rounded out under `O_DIRECT`.
fn read_room(opts: &RunOpts, op: &Op) -> usize {
    if op.kind != OpKind::Read || (opts.touches() && opts.endpoints.object(op.path).is_none()) {
        return 0; // the pages of a mapping are touched where they are (`Backend::touch`)
    }
    let len = op.issue_len();
    // (an object read's is not rounded: at most a page more)
    (if opts.backend.direct() { let (lo, hi) = round_out(op.offset, len); hi - lo } else { len }) as usize
}

/// The bytes `op` takes of its thread's read ring, and of its write ring: of a read's buffer those
/// the plan has it return, a program that asks 2 GiB of a small file being given that length
/// (`read_room`) and filling no more (RC6); all of it under `O_DIRECT`, where the kernel takes hold
/// of every page of the buffer, past the file's end too, inside the call.
pub(crate) fn ring_need(opts: &RunOpts, op: &Op) -> (usize, usize) {
    match op.kind {
        OpKind::Read => match read_room(opts, op) {
            room if room == 0 || opts.backend.direct() => (room, 0),
            room => ((op.bytes.max(1) as usize).min(room), 0),
        },
        // an object's write fills the engine's part buffers (`object::make`)
        OpKind::Write if opts.endpoints.object(op.path).is_some() => (0, 0),
        OpKind::Write => (0, op.len as usize),
        _ => (0, 0),
    }
}

/// `issue_blocking` timed: its result and nanoseconds, the buffers sized before the clock.
/// The files open under `mmap` (`Shared::mapped`), by path: each a weak reference, so a closed
/// file is gone with its last holder; the dead are swept when the entries double, so the table
/// holds at most about twice the files open (`FS_API_SWEEP.md` S-23, S-42).
#[derive(Default)]
pub(crate) struct Mapped {
    by_path: HashMap<String, Vec<std::sync::Weak<OpenFile>>>,
    entries: usize,
    swept: usize,
}

impl Mapped {
    fn add(&mut self, path: &str, file: &Arc<OpenFile>) {
        self.by_path.entry(path.to_string()).or_default().push(Arc::downgrade(file));
        self.entries += 1;
        if self.entries > 2 * self.swept.max(1024) {
            self.by_path.retain(|_, v| {
                v.retain(|w| w.strong_count() > 0);
                !v.is_empty()
            });
            self.entries = self.by_path.values().map(Vec::len).sum();
            self.swept = self.entries;
        }
    }

    fn live(&self, path: &str) -> Vec<Arc<OpenFile>> {
        self.by_path.get(path).into_iter().flatten().filter_map(std::sync::Weak::upgrade).collect()
    }
}

/// After a `truncate` or `ftruncate` of `op.path` succeeded: every open of the path, whichever
/// actor, sub-actor, or trace lane holds it, learns its new size (a mapping's, under `mmap`).
fn resized(be: &mut dyn Backend, sh: &Shared, op: &Op) {
    if let Some(m) = &sh.mapped {
        let live = m.lock().unwrap_or_else(|e| e.into_inner()).live(op.path);
        for f in live {
            be.resized(&f, op.len);
        }
    }
}

pub(crate) fn issue_timed(be: &mut dyn Backend, sh: &Shared, a: &mut ActorState, rbuf: &mut Ring, wbuf: &mut Ring, op: &Op) -> (std::io::Result<i64>, u64) {
    if let Err(e) = reserve(sh, rbuf, wbuf, op) {
        return (Err(e), 0);
    }
    // a write's bytes are made before its clock starts: the time is the call's, the making
    // aeiou's, counted apart (A4)
    // a path in an object store is the object engine's, whatever the run's API
    if let Some((store, rest)) = sh.opts.endpoints.object(op.path) {
        let made = (op.kind == OpKind::Write).then(|| crate::object::make(a, op));
        let t = Instant::now();
        let r = crate::object::issue(&store, rest, sh, a, rbuf, made, op);
        return (r, t.elapsed().as_nanos() as u64);
    }
    let wb: &[u8] = if op.kind == OpKind::Write {
        match write_bytes(sh, a, wbuf, op) {
            Ok(b) => b,
            Err(e) => return (Err(e), 0),
        }
    } else {
        &[]
    };
    let t = Instant::now();
    let r = issue_blocking(be, sh, a, rbuf, wb, op);
    (r, t.elapsed().as_nanos() as u64)
}

/// A write's bytes: a declared content's words as they are when the write is whole words under a
/// buffered cache, as IOR writes its one buffer (A4: no copy); else a slice of the ring `fill`ed.
fn write_bytes<'b>(sh: &Shared, a: &mut ActorState, wbuf: &'b mut Ring, op: &'b Op) -> std::io::Result<&'b [u8]> {
    let len = op.len as usize;
    match &op.content {
        Some(c) if len % 8 == 0 && len <= c.len() && !sh.opts.backend.direct() => Ok(&c[..len]),
        _ => {
            let buf = wbuf.slice(len)?;
            fill(a, op, buf);
            Ok(buf)
        }
    }
}

/// A write's content: the positional payload of the object at the op's offset (§5). Timed and
/// counted (`Stats::fill_ns`, `fill_bytes`): the bytes aeiou makes, which the application has.
pub(crate) fn fill(a: &mut ActorState, op: &Op, buf: &mut [u8]) {
    let t = Instant::now();
    make(a, op, buf);
    a.st.filled(t.elapsed().as_nanos() as u64, buf.len() as u64);
}

fn make(a: &mut ActorState, op: &Op, buf: &mut [u8]) {
    // contract 0.41: a declared content's words, every write of an instance the same bytes at
    // its start, and past its last whole word each byte the low byte of its index (IOR's)
    if let Some(c) = op.content {
        let whole = buf.len() / 8 * 8;
        buf[..whole].copy_from_slice(&c[..whole]);
        for (i, b) in buf[whole..].iter_mut().enumerate() {
            *b = (whole + i) as u8;
        }
        return;
    }
    let seed = payload::object_seed(op.seed, op.path);
    a.filler.fill_range(|b| payload::block_seed(seed, 0, b), op.offset as u64, buf);
}

// ---------------------------------------------------------------- the sink

/// One `parallel` sub-actor for a pool thread: where the parent stood at the fork (one
/// snapshot and one file table for all the sub-actors of the fork) and which sub-actor of
/// the fork this is.
struct Job {
    snap: Arc<Snapshot<'static, 'static>>,
    k: i64,
    fds: Arc<FdTable>,
    /// The sub-actor's fork path (`ActorState::fork`).
    fork: ForkPath,
}

/// How the forking actor waits for a fork's sub-actors: a count the pool threads take down,
/// the last of them waking the parent once (not once per sub-actor), and the errors.
struct Join {
    remaining: AtomicUsize,
    parent: std::thread::Thread,
    errs: Mutex<Vec<(i64, anyhow::Error)>>,
    /// The parent waits, not counted running (`Watch::joining`).
    parked: AtomicBool,
}

impl Join {
    /// Called through `Watch::sub_ended`; true for the last sub-actor of the fork.
    fn done(&self, err: Option<(i64, anyhow::Error)>) -> bool {
        if let Some(e) = err {
            self.errs.lock().unwrap_or_else(|e| e.into_inner()).push(e);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.parent.unpark();
            return true;
        }
        false
    }
}

/// An actor's `parallel` sub-actor threads, kept between forks. The forking actor runs
/// sub-actor 0 of a fork on its own thread (it would otherwise sleep until the others end)
/// and sub-actor `k ≥ 1` always runs on pool thread `k − 1` (the assignment is positional;
/// there is no shared queue); the pool grows to the widest fork the actor has issued, less
/// one. A sub-actor run on the forking thread may fork in turn while this pool is busy, so
/// an actor has one pool per depth of fork it runs itself (`Runner::pools`). A thread keeps what a
/// sub-actor needs and what it produces: its backend, its two buffer rings, its VM (resumed
/// from the fork's snapshot in place), its statistics (summed over the sub-actors it ran
/// and handed to the forking actor when the pool ends, since only the sum is ever
/// reported) and, when its sub-actors fork in turn, its own pool. Per sub-actor it gets
/// only the file table (what the parent had open at that fork); what the sub-actor opens
/// itself ends with it. Threads idle in `recv` between forks and end with the actor that
/// owns the pool.
#[derive(Default)]
struct Pool {
    workers: Vec<(mpsc::Sender<Job>, JoinHandle<Stats>)>,
    join: Option<Arc<Join>>,
}

impl Pool {
    /// Grow to `threads` threads; returns how many were spawned. Called by the forking actor
    /// on its own thread, which is the one the pool's threads wake.
    fn grow(&mut self, threads: usize, sh: &Arc<Shared>, inst: &Arc<Instance>, template: &'static str, actor: i64) -> Result<u64> {
        let join = self.join.get_or_insert_with(|| Arc::new(Join { remaining: AtomicUsize::new(0), parent: std::thread::current(), errs: Mutex::new(Vec::new()), parked: AtomicBool::new(false) })).clone();
        let mut spawned = 0;
        while self.workers.len() < threads {
            let (tx, rx) = mpsc::channel::<Job>();
            let (own, inst, join) = (sh.clone(), inst.clone(), join.clone());
            let h = std::thread::Builder::new()
                .name(format!("{template}#{actor} sub {}", self.workers.len()))
                .spawn(move || {
                    let sh = own;
                    let mut sink = Runner::new(sh.clone(), inst, template, actor, false, None);
                    sink.a.st.threads = 0;
                    let mut vm: Option<Vm<'static, 'static>> = None;
                    while let Ok(Job { snap, k, fds, fork }) = rx.recv() {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            sink.a.fds = FdTable { own: Default::default(), inherited: Some(fds), closed: Default::default() };
                            sink.a.fork = fork;
                            sink.a.takes.clear();
                            sink.a.step = None;
                            // nor is the last sub-actor's compute what this one's follows
                            sink.a.pace = None;
                            let vm = match &mut vm {
                                Some(vm) => {
                                    vm.resume_from(&snap);
                                    vm
                                }
                                None => vm.insert(Vm::resume((*snap).clone())),
                            };
                            drop(snap);
                            vm.start_sub(k);
                            let r = drive(vm, &mut sink).and_then(|_| sink.a.unclosed());
                            sink.a.finish_shared(&sh);
                            // the sub-actor's own files end here, before the parent's join
                            sink.a.fds = FdTable { own: Default::default(), inherited: None, closed: Default::default() };
                            r
                        }));
                        let (err, dead) = match r {
                            Ok(Ok(())) => (None, false),
                            Ok(Err(e)) => (Some((k, e)), false),
                            Err(_) => (Some((k, anyhow!("a sub-actor panicked"))), true),
                        };
                        if err.is_some() {
                            sh.aborted.store(true, Ordering::Relaxed);
                        }
                        sink.inst.watch.sub_ended(&join, err);
                        if dead {
                            break;
                        }
                    }
                    sink.drain_pools();
                    std::mem::take(&mut sink.a.st)
                })
                .map_err(|e| no_thread(sh, &format!("{template}#{actor} sub {}", self.workers.len()), e))?;
            self.workers.push((tx, h));
            spawned += 1;
        }
        Ok(spawned)
    }

    /// End the threads and return what their sub-actors counted.
    fn drain(&mut self) -> Stats {
        let mut st = Stats::default();
        for (tx, h) in self.workers.drain(..) {
            drop(tx);
            if let Ok(s) = h.join() {
                st.merge(&s);
            }
        }
        st
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.drain();
    }
}

pub struct Runner {
    _live: Live,
    sh: Arc<Shared>,
    inst: Arc<Instance>,
    be: Box<dyn Backend>,
    rbuf: Ring,
    wbuf: Ring,
    a: ActorState,
    /// The sub-actor pools, by the depth of fork this thread is running: `pools[0]` for a
    /// fork of the actor itself, `pools[1]` for a fork of the sub-actor 0 it runs on its own
    /// thread, and so on. `subs` are the VMs of those sub-actors, kept between forks.
    pools: Vec<Pool>,
    subs: Vec<Option<Vm<'static, 'static>>>,
    depth: usize,
}

/// A thread that runs the abstract, counted while it lives: each has one `Runner`.
struct Live(Arc<Shared>);

impl Live {
    fn new(sh: &Arc<Shared>) -> Live {
        let n = sh.live.0.fetch_add(1, Ordering::Relaxed) + 1;
        sh.live.1.fetch_max(n, Ordering::Relaxed);
        Live(sh.clone())
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.live.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Runner {
    fn new(sh: Arc<Shared>, inst: Arc<Instance>, template: &'static str, actor: i64, main: bool, inherited: Option<Arc<FdTable>>) -> Self {
        let be = sh.backend();
        let buf = sh.opts.buffer_bytes;
        let a = ActorState::new(&sh, template, actor, main, inherited, 1);
        Runner { _live: Live::new(&sh), sh, inst, be, rbuf: Ring::new(buf), wbuf: Ring::new(buf), a, pools: Vec::new(), subs: Vec::new(), depth: 0 }
    }

    /// End the pools' threads; what their sub-actors counted is this actor's.
    fn drain_pools(&mut self) {
        for p in &mut self.pools {
            let st = p.drain();
            self.a.st.merge(&st);
        }
    }

    /// Run sub-actor 0 of a fork on this thread, as the sub-actor it is: it sees the files
    /// open at the fork and its own opens end with it, it is not the main line (no barrier,
    /// no take record), and a fork inside it uses the next pool.
    fn run_inline(&mut self, snap: &Snapshot<'static, 'static>, fds: Arc<FdTable>, fork: (u64, &'static str)) -> Result<()> {
        let d = self.depth;
        if self.subs.len() <= d {
            self.subs.resize_with(d + 1, || None);
        }
        let mut vm = match self.subs[d].take() {
            Some(mut vm) => {
                vm.resume_from(snap);
                vm
            }
            None => Vm::resume(snap.clone()),
        };
        let table = FdTable { own: Default::default(), inherited: Some(fds), closed: Default::default() };
        let (fds, takes, main) = (std::mem::replace(&mut self.a.fds, table), std::mem::take(&mut self.a.takes), self.a.main);
        // the step is the main line's: what a sub-actor computes is not its compute (`StepTimes`)
        let step = self.a.step.take();
        self.a.main = false;
        // its first compute is timed from here, and the parent's next from the join
        self.a.pace = None;
        self.a.fork.push((fork.0, fork.1, 0));
        self.depth += 1;
        vm.start_sub(0);
        let r = drive(&mut vm, self);
        self.depth -= 1;
        self.a.fork.pop();
        self.a.fds = fds;
        self.a.takes = takes;
        self.a.main = main;
        self.a.step = step;
        self.a.pace = None;
        self.subs[d] = Some(vm);
        r
    }

    /// Join loader workers; what they counted is this actor's, and the cause (`keep_cause`) is
    /// the result.
    fn join_loaders(&mut self, loaders: Vec<(String, JoinHandle<(Result<()>, Stats)>)>) -> Result<()> {
        let mut cause = None;
        for (name, h) in loaders {
            match h.join() {
                Ok((r, st)) => {
                    self.a.st.merge(&st);
                    if let Err(e) = r {
                        keep_cause(&mut cause, e.context(format!("loader `{name}` worker")));
                    }
                }
                Err(_) => keep_cause(&mut cause, anyhow!("loader `{name}`: a worker panicked")),
            }
        }
        cause.map_or(Ok(()), Err)
    }

    /// A loader declared again (in the next iteration of a loop) once every batch of the last
    /// one under that name is taken: that one's workers have ended or are ending, joined here.
    fn retire_loader(&mut self, name: &str) -> Result<()> {
        let done: Vec<_> = {
            let mut l = self.inst.loaders.lock().unwrap();
            let (done, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut *l).into_iter().partition(|(n, _)| n == name);
            *l = keep;
            done
        };
        self.join_loaders(done)
    }

    /// The main line failed with `e`: the run is aborted, the instance's channels are closed so
    /// its loader workers stop, and they are joined, so none outlives the run and a worker's
    /// error that is the cause (`keep_cause`) is reported over a main line that only waited on
    /// a channel when the abort came (RC1 review, bug R15).
    fn abandon(&mut self, e: anyhow::Error) -> anyhow::Error {
        self.sh.aborted.store(true, Ordering::Relaxed);
        let channels: Vec<Arc<Channel>> = self.inst.channels.lock().unwrap().values().cloned().collect();
        for ch in &channels {
            ch.close();
        }
        let loaders: Vec<_> = std::mem::take(&mut *self.inst.loaders.lock().unwrap());
        let mut cause = Some(e);
        if let Err(w) = self.join_loaders(loaders) {
            keep_cause(&mut cause, w);
        }
        cause.expect("the main line's error")
    }

    fn child(&self) -> Runner {
        Runner::new(self.sh.clone(), self.inst.clone(), self.a.template, self.a.actor, false, Some(self.a.fds.freeze()))
    }

    fn spawn_sub(&self, snap: Snapshot<'static, 'static>, label: String, fork: (u64, &'static str, i64), work: impl FnOnce(&mut Vm<'static, 'static>, &mut Runner) -> Result<()> + Send + 'static) -> Result<JoinHandle<(Result<()>, Stats)>> {
        let mut sink = self.child();
        sink.a.fork = self.a.fork.clone();
        sink.a.fork.push(fork);
        std::thread::Builder::new()
            .name(label.clone())
            .spawn(move || {
                // a panic is this thread's error, so `aborted` is set and the consumer and
                // barrier peers polling it stop, rather than wait forever
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut vm = Vm::resume(snap);
                    let r = work(&mut vm, &mut sink);
                    r.and_then(|_| sink.finish())
                }))
                .unwrap_or_else(|p| Err(panicked(p)));
                if r.is_err() {
                    sink.sh.aborted.store(true, Ordering::Relaxed);
                }
                sink.inst.watch.ended();
                (r, std::mem::take(&mut sink.a.st))
            })
            .map_err(|e| no_thread(&self.sh, &label, e))
    }
}

/// The ops an instance's thread takes its buffers for ahead of the run (`Runner::ready`): how many
/// each look at its body goes through before it leaves what it has not met to the op that needs it.
const LOOK_OPS: usize = 4096;

/// The look: the ops of an instance's own thread, none issued, and the most each ring needs of them.
struct Look<'r> {
    opts: &'r RunOpts,
    /// Each loop's first iteration alone.
    once: bool,
    need: (usize, usize),
    /// The longest buffer a read is given.
    room: usize,
    left: usize,
}

impl Look<'_> {
    fn met(&mut self, (read, write): (usize, usize)) -> Result<()> {
        self.need = (self.need.0.max(read), self.need.1.max(write));
        if self.left <= 1 {
            bail!("looked far enough");
        }
        self.left -= 1;
        Ok(())
    }
}

impl Sink<'static, 'static> for Look<'_> {
    fn op(&mut self, op: &Op, _: &OpCtx) -> Result<()> {
        self.room = self.room.max(read_room(self.opts, op));
        self.met(ring_need(self.opts, op))
    }

    fn control(&mut self, _: Control<'static>, _: &OpCtx) -> Result<()> {
        self.met((0, 0))
    }

    fn fork(&mut self, kind: &ForkKind<'static>, snapshot: &dyn Fn() -> Snapshot<'static, 'static>) -> Result<bool> {
        // sub-actor 0 of a `parallel` runs on this thread; the others, and a loader's workers,
        // on threads of their own, started where they stand
        if let ForkKind::Parallel { width: 1.., .. } = kind {
            let mut vm = Vm::resume(snapshot());
            if self.once {
                vm.first_iterations();
            }
            vm.start_sub(0);
            drive(&mut vm, self)?;
        }
        Ok(true)
    }

    fn trace(&mut self, _: &Arc<crate::trace::TraceFile>, _: &OpCtx) -> Result<()> {
        Ok(()) // its lanes have threads of their own
    }
}

/// Ops' buffers: the length of each, and of it what the op moves (`ring_need`).
pub(crate) type Sizes = Vec<(usize, usize)>;

/// The look of an event loop at an instance: what its ops take of the loop's pools, in their order.
struct LoopLook<'r> {
    opts: &'r RunOpts,
    /// Of the reads and writes of POSIX names, and of the object engine's reads.
    sizes: &'r mut (Sizes, Sizes),
    /// What they add up to, up to a pool's target each.
    sums: &'r mut (usize, usize),
    left: &'r mut usize,
}

impl LoopLook<'_> {
    fn met(&mut self, op: &Op) -> Result<()> {
        let (read, write) = ring_need(self.opts, op);
        let len = read_room(self.opts, op).max(write);
        let object = self.opts.endpoints.object(op.path).is_some();
        let (sizes, sum) = if object { (&mut self.sizes.1, &mut self.sums.1) } else { (&mut self.sizes.0, &mut self.sums.0) };
        if len > 0 && *sum < self.opts.buffer_bytes {
            *sum += len;
            sizes.push((len, read + write));
        }
        *self.left -= 1;
        let full = self.opts.buffer_bytes;
        if self.sums.0 >= full || (self.sums.0 == 0 && self.sums.1 >= full) {
            *self.left = 0;
        }
        if *self.left == 0 {
            bail!("looked far enough");
        }
        Ok(())
    }
}

impl Sink<'static, 'static> for LoopLook<'_> {
    fn op(&mut self, op: &Op, _: &OpCtx) -> Result<()> {
        self.met(op)
    }

    /// The first of a fork's sub-actors, or of a loader's batches: all are the loop's.
    fn fork(&mut self, kind: &ForkKind<'static>, snapshot: &dyn Fn() -> Snapshot<'static, 'static>) -> Result<bool> {
        if let ForkKind::Parallel { width: 1.., .. } | ForkKind::Loader { batches: 1.., .. } = kind {
            let mut vm = Vm::resume(snapshot());
            vm.first_iterations();
            vm.start_sub(0);
            drive(&mut vm, self)?;
        }
        Ok(true)
    }

    fn trace(&mut self, t: &Arc<crate::trace::TraceFile>, _: &OpCtx) -> Result<()> {
        for line in &t.lines {
            match &line.op {
                crate::trace::LineOp::Submit { ops } => ops.iter().try_for_each(|op| self.met(&t.build(op, |_| 0).op))?,
                op => self.met(&t.build(op, |_| 0).op)?,
            }
        }
        Ok(())
    }
}

/// The sizes of the buffers the first ops of a loop's instances take, of POSIX names and of the
/// object engine's reads, each up to `--buffer-mib`: what the loop takes before the run's time
/// begins (`uring::Loop::warm`), as an instance's own thread does (`Runner::ready`). A timeline's
/// ops, planned as the run goes, are not looked at.
pub(crate) fn loop_buffers(sh: &Shared, model: &'static Model<'static>, insts: &[(&'static str, i64, i64)]) -> (Sizes, Sizes) {
    let (mut sizes, mut sums, mut left) = (Default::default(), (0, 0), LOOK_OPS);
    for &(template, actor, count) in insts {
        let body = &model.ast.actors[template].body;
        if left == 0 {
            break;
        }
        if crate::ast::body_has_timeline(body) {
            continue;
        }
        let mut vm = Vm::new(model, template, actor, count);
        vm.first_iterations();
        vm.start(body);
        let _ = drive(&mut vm, &mut LoopLook { opts: &sh.opts, sizes: &mut sizes, sums: &mut sums, left: &mut left });
    }
    sizes
}

impl Runner {
    /// Takes, before the run's time begins, the buffers this instance's own thread is known to
    /// need, so that their page faults are in no phase's wall time and not in `elapsed` (RC4: the
    /// first read of a phase, and the first write, each faulted in `--buffer-mib`, inside it).
    /// Known is what `Look` meets, each ring as large as the largest op it does (RC6: as the first,
    /// and a checkpoint's load grew its own inside its phase); an instance that never reads takes no
    /// read ring. Whatever goes wrong in the look is the run's to meet and say where it stands.
    fn ready(&mut self, model: &'static Model<'static>, template: &'static str, actor: i64, count: i64) {
        let body = &model.ast.actors[template].body;
        // a timeline's lanes take theirs ahead of their first ops (`lane_thread`)
        if lane_moves(body, &self.sh.opts) == (false, false) || crate::ast::body_has_timeline(body) || self.sh.aborted.load(Ordering::Relaxed) {
            return;
        }
        let (mut need, mut room) = ((0, 0), 0);
        // to the body's end past its loops, then into them, whose later ops may be larger
        for once in [true, false] {
            let mut vm = Vm::new(model, template, actor, count);
            if once {
                vm.first_iterations();
            }
            vm.start(body);
            let mut look = Look { opts: &self.sh.opts, once, need, room, left: LOOK_OPS };
            let _ = drive(&mut vm, &mut look);
            (need, room) = (look.need, look.room);
        }
        let _ = self.rbuf.ensure_for(room, need.0).and_then(|_| self.wbuf.ensure(need.1));
    }
}

impl Sink<'static, 'static> for Runner {
    fn op(&mut self, op: &Op, ctx: &OpCtx) -> Result<()> {
        if self.sh.aborted.load(Ordering::Relaxed) {
            return Err(self.sh.abort_error());
        }
        self.a.check_align(&self.sh, op)?;
        self.a.enter(ctx.phase);
        let (r, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, op);
        self.a.settle(op, ctx, r, ns)
    }

    fn span(&mut self, begin: Option<&'static str>) -> Result<()> {
        self.a.span(&self.sh, begin);
        Ok(())
    }

    fn control(&mut self, c: Control<'static>, ctx: &OpCtx) -> Result<()> {
        if !matches!(c, Control::Compute { .. }) {
            self.a.pace = None;
        }
        match c {
            Control::Compute { ns } => {
                let ns = ns.max(0) as u64;
                let scaled = (ns as f64 * self.sh.opts.time_scale) as u64;
                if scaled > 0 {
                    self.a.compute_begin();
                    let d = self.a.pace(scaled);
                    if !sleep_until(d, &self.sh.aborted) {
                        return Err(self.sh.abort_error());
                    }
                    self.a.compute_end();
                }
                self.a.computed(ns);
            }
            Control::Hook { .. } | Control::Emit { .. } => self.a.callout(&c, ctx, &self.sh.opts)?,
            Control::Barrier { scope } => {
                if !self.a.main {
                    bail!("barrier `{scope}` inside a sub-actor is not supported");
                }
                let waited = self.sh.coord.barrier(scope, &self.sh.aborted)?;
                self.a.st.barriers += 1;
                self.a.st.barrier_wait_ns += waited.as_nanos() as u64;
            }
            Control::Channel { name, capacity, ordered } => {
                let mut ch = self.inst.channels.lock().unwrap();
                if let Some(old) = ch.get(name) {
                    // a channel in a loop is declared again each iteration (by the actor, never a
                    // sub-actor, V26): the last one is retired when nothing it delivered is left
                    // untaken (closed, so a take still parked on it fails instead of waiting forever)
                    if old.total.is_some() {
                        bail!("channel `{name}` declared twice");
                    }
                    let left = old.m.lock().unwrap().done.len();
                    if left > 0 {
                        bail!("channel `{name}` declared again with {left} item(s) put and not taken");
                    }
                    old.close();
                }
                ch.insert(name.to_string(), Arc::new(Channel::new(capacity, ordered, None, self.inst.watch.clone())));
            }
            Control::Put { channel, seq } => {
                let ch = self.inst.channels.lock().unwrap().get(channel).cloned().ok_or_else(|| anyhow!("put on undeclared channel `{channel}`"))?;
                ch.put(seq, &self.sh).with_context(|| {
                    let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
                    format!("{}#{} [{}] put {seq} on `{channel}`", ctx.template, ctx.actor, idx.join(","))
                })?;
                self.a.st.puts += 1;
            }
            Control::Take { channel } => {
                // a batch already there is taken without a wait, which would have looked
                if self.sh.aborted.load(Ordering::Relaxed) {
                    return Err(self.sh.abort_error());
                }
                let ch = self.inst.channels.lock().unwrap().get(channel).cloned().ok_or_else(|| anyhow!("take on undeclared channel `{channel}` (a loader declares one under its name)"))?;
                let t = Instant::now();
                ch.take(&self.sh, &self.a.fork).with_context(|| {
                    let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
                    format!("{}#{} [{}] take `{channel}`", ctx.template, ctx.actor, idx.join(","))
                })?;
                self.a.took(t.elapsed().as_nanos() as u64);
            }
        }
        Ok(())
    }

    fn trace(&mut self, t: &Arc<crate::trace::TraceFile>, ctx: &OpCtx) -> Result<()> {
        self.a.pace = None;
        self.trace_node(t, ctx)
    }

    fn fork(&mut self, kind: &ForkKind<'static>, snapshot: &dyn Fn() -> Snapshot<'static, 'static>) -> Result<bool> {
        self.a.pace = None;
        let snap = snapshot();
        match *kind {
            ForkKind::Parallel { index, width } => {
                let width = width.max(0) as usize;
                if width == 0 {
                    return Ok(true);
                }
                let d = self.depth;
                if self.pools.len() <= d {
                    self.pools.resize_with(d + 1, Pool::default);
                }
                self.a.st.threads += self.pools[d].grow(width - 1, &self.sh, &self.inst, self.a.template, self.a.actor)?;
                let join = self.pools[d].join.clone().expect("a grown pool has its join");
                let (snap, fds) = (Arc::new(snap), self.a.fds.freeze());
                join.remaining.store(width - 1, Ordering::Release);
                self.inst.watch.started(width as i64 - 1);
                let fork = self.inst.fork.fetch_add(1, Ordering::Relaxed);
                for (j, (tx, _)) in self.pools[d].workers.iter().take(width - 1).enumerate() {
                    let k = j as i64 + 1;
                    let mut path = self.a.fork.clone();
                    path.push((fork, index, k));
                    if tx.send(Job { snap: snap.clone(), k, fds: fds.clone(), fork: path }).is_err() {
                        self.inst.watch.sub_ended(&join, Some((k, anyhow!("a `{index}` sub-actor thread has ended (an earlier sub-actor panicked)"))));
                    }
                }
                // sub-actor 0 here, while the others run; then wait for them
                let first = self.run_inline(&snap, fds, (fork, index));
                if first.is_err() {
                    self.sh.aborted.store(true, Ordering::Relaxed);
                }
                self.inst.watch.joining(&join);
                while join.remaining.load(Ordering::Acquire) != 0 {
                    std::thread::park();
                }
                // the cause, by sub-actor index, before the sub-actors that only saw the abort
                let mut errs = std::mem::take(&mut *join.errs.lock().unwrap_or_else(|e| e.into_inner()));
                errs.sort_by_key(|(k, _)| *k);
                let mut cause = first.err();
                for (_, e) in errs {
                    keep_cause(&mut cause, e);
                }
                cause.map_or(Ok(true), Err)
            }
            ForkKind::Loader { name, index, workers, prefetch, batches, ordered } => {
                let chan = Arc::new(Channel::new(workers * prefetch, ordered, Some(batches), self.inst.watch.clone()));
                let retired = {
                    let mut ch = self.inst.channels.lock().unwrap();
                    let old = ch.get(name).cloned();
                    if let Some(old) = &old {
                        // a loader in a loop declares its channel again each iteration: the last
                        // one is retired once every batch is taken (its workers have ended)
                        match old.total {
                            Some(total) if old.taken() == total => {}
                            Some(total) => bail!("loader `{name}`: a channel of that name exists, {} of its {total} batches taken", old.taken()),
                            None => bail!("loader `{name}`: a channel of that name exists"),
                        }
                    }
                    ch.insert(name.to_string(), chan.clone());
                    old.is_some()
                };
                if retired {
                    self.retire_loader(name)?;
                }
                let mut handles = Vec::new();
                let mut refused = None;
                self.inst.watch.started(workers);
                let fork = self.inst.fork.fetch_add(1, Ordering::Relaxed);
                for w in 0..workers {
                    let chan = chan.clone();
                    let label = format!("{}#{} {index} worker {w}", self.a.template, self.a.actor);
                    let h = self.spawn_sub(snap.clone(), label, (fork, index, w), move |vm, sink| {
                        let sh = sink.sh.clone();
                        let mut b = w;
                        while b < batches {
                            if let Err(e) = chan.begin(b, &sh) {
                                // closed by the consumer: not this worker's error
                                if chan.m.lock().unwrap().closed {
                                    return Ok(());
                                }
                                chan.fail(format!("{e:#}"));
                                return Err(e);
                            }
                            // a batch's first compute is timed from its slot, not the last batch
                            sink.a.pace = None;
                            vm.start_sub(b);
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drive(&mut *vm, &mut *sink)));
                            if let Err(e) = r.unwrap_or_else(|p| Err(panicked(p))) {
                                chan.fail(format!("{e:#}"));
                                return Err(e);
                            }
                            chan.end(b);
                            b += workers;
                        }
                        Ok(())
                    });
                    match h {
                        Ok(h) => handles.push((name.to_string(), h)),
                        Err(e) => {
                            refused = Some(e);
                            // this one and those after it never run
                            for _ in w..workers {
                                self.inst.watch.ended();
                            }
                            break;
                        }
                    }
                }
                // those started are joined as any loader's are (`abandon`)
                self.inst.loaders.lock().unwrap().extend(handles);
                refused.map_or(Ok(true), Err)
            }
        }
    }

    fn finish(&mut self) -> Result<()> {
        let mut result = Ok(());
        // the pool's threads end here; what their sub-actors counted is this actor's
        self.drain_pools();
        if self.a.main {
            // loaders: close their channels so a worker blocked on a slot exits, then join
            let channels: Vec<(String, Arc<Channel>)> = self.inst.channels.lock().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            for (_, ch) in &channels {
                ch.close();
            }
            let loaders: Vec<_> = std::mem::take(&mut *self.inst.loaders.lock().unwrap());
            result = self.join_loaders(loaders);
            for (name, ch) in &channels {
                if let Some(total) = ch.total {
                    let taken = ch.taken();
                    if taken < total && result.is_ok() {
                        result = Err(untaken(name, taken, total));
                    }
                }
            }
        }
        if result.is_ok() {
            result = self.a.unclosed();
        }
        self.a.finish_shared(&self.sh);
        if result.is_err() {
            self.sh.aborted.store(true, Ordering::Relaxed);
        }
        result
    }
}

/// A loader whose consumer did not take every batch (`NAPKIN_MATH.md` §4.1, finite producers).
pub(crate) fn untaken(name: &str, taken: i64, total: i64) -> anyhow::Error {
    anyhow!("loader `{name}`: {taken} of {total} batches were taken; the consumer must take exactly `batches` items (`NAPKIN_MATH.md` §4.1, finite producers)")
}

// ---------------------------------------------------------------- startup checks

#[derive(Debug, Clone)]
pub struct DatasetCheck {
    pub name: String,
    pub root: String,
    pub id: String,
    pub payload: payload::PayloadSpec,
    pub files: Option<u64>,
    /// Run as a smaller corpus than the one at its root (`--subset`).
    pub subset: Option<Subset>,
}

/// A dataset run as a smaller corpus than the one at its root (`run --subset`,
/// `DESIGN_REVIEW.md` §3.70 item 6): its first `run` ids, whole directories (whole files when
/// it has none), which are a fresh corpus of `run` byte for byte, so the run is the workload
/// of that corpus and its fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct Subset {
    pub name: String,
    /// The parameter the dataset's `count` is.
    pub param: String,
    /// The count at the root (the manifest's).
    pub corpus: i64,
    /// The count the parameters in effect ask for.
    pub requested: i64,
    /// The count run: `requested` rounded up to a whole `unit`, or the corpus.
    pub run: i64,
    /// Ids in a whole directory (whole file, for a flat pattern).
    pub unit: i64,
    /// What `unit` is, in words.
    pub whole: String,
}

/// Said with every subset, printed and in the report.
pub const SUBSET_AGE: &str = "a subset is the corpus's lowest ids, the first written and the oldest: a tiering system may serve them from its coldest tier, which a fresh corpus of that count would not be";

impl Subset {
    pub fn describe(&self) -> String {
        let rounded = if self.run == self.requested { String::new() } else { format!(", rounded up to {} ({})", self.run, self.whole) };
        format!("{} = {} asked{rounded}, of the corpus's {}", self.param, self.requested, self.corpus)
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"param": self.param, "corpus": self.corpus, "requested": self.requested, "run": self.run, "unit": self.unit, "note": SUBSET_AGE})
    }
}

/// The manifest at dataset `name`'s root, refused unless complete.
fn dataset_manifest(loaded: &crate::Loaded, name: &str, root: &(impl Place + ?Sized)) -> Result<(String, PathBuf, Manifest)> {
    let rel = payload::dataset_root(&loaded.ast, name)?;
    let dir = root.at(&rel);
    let m = match root.object(&rel) {
        Some((store, rest)) => Manifest::read_object(&store, &rest),
        None => Manifest::read(&dir),
    }
    .map_err(|e| {
        let first = if payload::no_manifest(&e) { ": run `aeiou datagen` first" } else { "" };
        e.context(format!("dataset `{name}` at {}{first}", dir.display()))
    })?;
    if m.state != payload::STATE_COMPLETE {
        let at = root.object(&rel).map_or_else(|| At::Dir(dir.clone()), |(store, rest)| At::Key(store, rest.trim_matches('/').to_string()));
        crate::datagen::check_unclaimed(&at, &format!("dataset `{name}` at {}: the manifest says `{}`", dir.display(), m.state))?;
        let left = m.progress["unfinished"].as_array().map(|r| r.iter().map(|x| x[1].as_i64().unwrap_or(0) - x[0].as_i64().unwrap_or(0)).sum::<i64>());
        bail!(
            "dataset `{name}` at {}: the manifest says `{}`{}: a datagen did not finish it; finish it with `aeiou datagen --resume {}`",
            dir.display(),
            m.state,
            left.map(|n| format!(", {n} file(s) not written")).unwrap_or_default(),
            dir.display()
        );
    }
    Ok((rel, dir, m))
}

/// The prefix of the probe file `st_blksize` creates in an output namespace's root, followed
/// by the host and the process so that hosts sharing the root probe apart; no generated name
/// begins with `.aeiou` (V13), and an empty root's check passes over one (another host's).
pub const BLKSIZE_PROBE_PREFIX: &str = ".aeiou-blksize-";

/// The `st_blksize` the storage of each dataset or namespace a storage-reported parameter
/// names reports, with how it was read (`DESIGN_REVIEW.md` §3.78 point 11; contract 0.11,
/// namespaces 0.12): what the application's `fstat` of a file it opens sees. A dataset's is
/// `stat` of its first file; an input namespace's, which is read-only (V14), that of the first
/// object its manifest lists, or of the manifest where it lists none; an output namespace's,
/// empty at the start, that of a probe file created under its root and removed at once,
/// before the gate. A directory's is no guide: Linux's NFS client reports its READDIR size
/// there, not the file's. A name in an object store reports none, and its parameters take
/// their fallback.
pub fn st_blksize(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized)) -> Result<BTreeMap<String, (i64, &'static str)>> {
    use std::os::unix::fs::MetadataExt;
    let names: BTreeSet<&str> = loaded.ast.params.values().filter_map(|p| p.source.as_ref()).map(|s| s.of.as_str()).collect();
    let mut out = BTreeMap::new();
    if names.is_empty() {
        return Ok(out);
    }
    let params = Params::new(&loaded.ast, cfg)?;
    let model = crate::eval::build_model(&loaded.ast, cfg, &params)?;
    for name in names {
        if let Some(ns) = loaded.ast.namespaces.get(name) {
            let rel = payload::namespace_root(&loaded.ast, name)?;
            if root.object(&rel).is_some() {
                continue;
            }
            let dir = root.at(&rel);
            if ns.input.unwrap_or(false) {
                // its manifest, on the same root as its objects (it lists none since A4's fix 3)
                NamespaceManifest::read(&dir).with_context(|| format!("namespace `{name}`, whose st_blksize a parameter reads"))?;
                let (path, how) = (dir.join(payload::NAMESPACE_MANIFEST_NAME), "stat of its manifest");
                let md = std::fs::metadata(&path).with_context(|| format!("namespace `{name}`: {}, whose st_blksize a parameter reads", path.display()))?;
                out.insert(name.to_string(), (md.blksize() as i64, how));
            } else {
                std::fs::create_dir_all(&dir).with_context(|| format!("creating namespace root {}", dir.display()))?;
                let probe = dir.join(format!("{BLKSIZE_PROBE_PREFIX}{}-{}", hostname(), std::process::id()));
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&probe)
                    .with_context(|| format!("namespace `{name}`: creating {}, whose st_blksize a parameter reads", probe.display()))?;
                let md = f.metadata();
                drop(f);
                std::fs::remove_file(&probe).with_context(|| format!("removing {}", probe.display()))?;
                out.insert(name.to_string(), (md?.blksize() as i64, "stat of a probe file in its root"));
            }
            continue;
        }
        let ds = &model.datasets[*model.ds_index.get(name).ok_or_else(|| anyhow!("no dataset `{name}`"))?];
        let k = matches!(ds, crate::eval::DsMeta::Files { chunk: Some(_), .. }).then_some(0);
        let rel = ds.file_path(0, k)?;
        if root.object(&rel).is_some() {
            continue;
        }
        let path = root.at(&rel);
        let md = std::fs::metadata(&path).with_context(|| format!("dataset `{name}`: its first file {}, whose st_blksize a parameter reads: run `aeiou datagen` first", path.display()))?;
        out.insert(name.to_string(), (md.blksize() as i64, "stat of its first file"));
    }
    Ok(out)
}

/// The definition with another count, to compare a subset's with its corpus's.
pub(crate) fn with_count(def: &serde_json::Value, count: i64) -> serde_json::Value {
    let mut d = def.clone();
    if let Some(o) = d.as_object_mut() {
        o.insert("count".into(), serde_json::json!(count));
    }
    d
}

/// A `dir` handle of dataset `name` anywhere in the abstract: a listing of its directory.
fn lists_directory(v: &serde_json::Value, name: &str) -> bool {
    match v {
        serde_json::Value::Object(o) => {
            o.get("dir").and_then(|d| d.get("dataset")).and_then(|d| d.as_str()) == Some(name) || o.values().any(|x| lists_directory(x, name))
        }
        serde_json::Value::Array(a) => a.iter().any(|x| lists_directory(x, name)),
        _ => false,
    }
}

/// `run --subset` (`DESIGN_REVIEW.md` §3.70 item 6): every dataset whose count in effect is
/// below its corpus's, run as the corpus's first ids, the count rounded up to whole
/// directories of a `{id div D}` pattern (whole files for a flat one). Refused: a count above
/// the corpus's (`datagen --grow` makes it), one that rounds past it, an `indexed` dataset, a
/// count that is not a parameter, a definition that differs in more than the count, and a
/// flat dataset whose directory the abstract lists (the listing would show the whole corpus).
/// Datasets at their corpus's count are left out; the caller refuses `--subset` when none is
/// left.
pub fn subsets(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized)) -> Result<Vec<Subset>> {
    let mut out: Vec<Subset> = Vec::new();
    for name in loaded.ast.datasets.keys() {
        let (_, dir, m) = dataset_manifest(loaded, name, root)?;
        let want = payload::resolved_dataset(&loaded.doc, name, cfg)?;
        let (Some(requested), Some(corpus)) = (want["count"].as_i64(), m.dataset["count"].as_i64()) else { continue };
        if requested == corpus {
            continue;
        }
        let at = format!("--subset: dataset `{name}` at {}", dir.display());
        if requested > corpus {
            bail!("{at}: {requested} asked, the corpus has {corpus}: a subset is smaller; `aeiou datagen --grow {requested} {}` makes the larger corpus", dir.display());
        }
        if want["access"] == "indexed" {
            bail!("{at}: `indexed` (looked up by id, never consumed): only a consumed dataset (`map`, `stream`) is run as a smaller corpus");
        }
        let raw = &loaded.doc["datasets"][name.as_str()]["count"];
        let Some(param) = raw.get("param").and_then(|p| p.as_str()).filter(|_| raw.as_object().map(|o| o.len()) == Some(1)) else {
            bail!("{at}: its count is not a parameter, so a run cannot ask for fewer");
        };
        if !payload::same(&with_count(&want, corpus), &m.dataset) {
            let mut lines = Vec::new();
            payload::diff(&with_count(&want, corpus), &m.dataset, "", &mut lines);
            bail!("{at}: the definition differs from the corpus's in more than its count (abstract vs manifest):\n  {}", lines.join("\n  "));
        }
        let spf = if want["layout"] == "compound" { want["samples_per_file"].as_i64().unwrap_or(1).max(1) } else { 1 };
        let files = |n: i64| format!("{n} file{}{}", if n == 1 { "" } else { "s" }, if spf == 1 { String::new() } else { format!(" of {spf} samples") });
        let pattern = crate::pattern::Pattern::parse(want["pattern"].as_str().unwrap_or_default())?;
        let (unit, whole) = match crate::eval::Model::dir_scheme(&pattern, corpus).0 {
            crate::eval::DirScheme::Div(d) => (d * spf, format!("whole directories of {}", files(d))),
            crate::eval::DirScheme::Plain => (spf, format!("whole directories of {}", files(1))),
            crate::eval::DirScheme::NoDir | crate::eval::DirScheme::Constant => {
                if lists_directory(&loaded.doc, name) {
                    bail!("{at}: its files share one directory, and the abstract lists it: the listing would show the whole corpus, which a fresh corpus of the subset's count would not");
                }
                (spf, format!("whole files of {spf} samples"))
            }
            _ => bail!("{at}: its directories are not `{{id div D}}`, so a subset of it is not whole directories (V21)"),
        };
        let run = (requested + unit - 1) / unit * unit;
        if run > corpus {
            let most = corpus / unit * unit;
            bail!(
                "{at}: {requested} rounds up to {run} ({whole}), past the corpus's {corpus}; {}",
                if most > 0 { format!("the largest subset of whole units is {most}") } else { "the corpus has no smaller subset of whole units".into() }
            );
        }
        if let Some(o) = out.iter().find(|s| s.param == param) {
            bail!("{at}: its count is `{param}`, as dataset `{}`'s is; a subset rounds each dataset's count alone", o.name);
        }
        out.push(Subset { name: name.clone(), param: param.to_string(), corpus, requested, run, unit, whole });
    }
    Ok(out)
}

/// Compare every dataset against its manifest; returns the dataset ids.
pub fn check_datasets(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized)) -> Result<Vec<DatasetCheck>> {
    check_datasets_subset(loaded, cfg, root, &[])
}

/// `check_datasets`, a dataset among `subsets` compared at its corpus's count.
pub fn check_datasets_subset(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized), subsets: &[Subset]) -> Result<Vec<DatasetCheck>> {
    let mut out = Vec::new();
    for name in loaded.ast.datasets.keys() {
        let (rel, dir, m) = dataset_manifest(loaded, name, root)?;
        let subset = subsets.iter().find(|s| s.name == *name).cloned();
        let mut want = payload::resolved_dataset(&loaded.doc, name, cfg)?;
        if let Some(s) = &subset {
            want = with_count(&want, s.corpus);
        }
        if !payload::same(&m.dataset, &want) {
            let mut lines = Vec::new();
            payload::diff(&want, &m.dataset, "", &mut lines);
            let (asked, held) = (want["count"].as_i64().unwrap_or(-1), m.dataset["count"].as_i64().unwrap_or(-1));
            let hint = match payload::same(&with_count(&want, held), &m.dataset) {
                true if asked < held => "\n  (only the count differs, and it is smaller: `--subset` runs the corpus's first ids)".to_string(),
                true => format!("\n  (only the count differs, and it is larger than the corpus: run with a count of {held}, or `aeiou datagen --grow {asked} {}` writes the rest)", dir.display()),
                false => String::new(),
            };
            bail!(
                "dataset `{name}` at {}: the manifest does not match the resolved definition (abstract vs manifest):\n  {}{}",
                dir.display(),
                lines.join("\n  "),
                hint
            );
        }
        m.payload.check().with_context(|| format!("dataset `{name}` at {}", dir.display()))?;
        let files = m.provenance.get("files_written").and_then(|v| v.as_u64());
        out.push(DatasetCheck { name: name.clone(), root: rel, id: m.id(), payload: m.payload.clone(), files, subset });
    }
    Ok(out)
}

/// What a run learned about one input namespace root at startup.
#[derive(Debug, Clone)]
pub struct NamespaceCheck {
    pub root: String,
    pub names: Vec<String>,
    pub writer_abstract: String,
    pub writer_sha256: String,
    pub writer_hosts: Vec<String>,
    /// Seconds from the writer's finish to this check.
    pub gap: f64,
    /// This host wrote part of the GPU range it is about to run.
    pub same_host: bool,
}

/// Every namespace declared `input` must have a manifest at its root whose resolved
/// definitions match this abstract's; reports the write-to-read gap and the host overlap.
pub fn check_input_namespaces(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized), opts: &RunOpts) -> Result<Vec<NamespaceCheck>> {
    let ast = &loaded.ast;
    let mut by_root: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, n) in &ast.namespaces {
        if n.input.unwrap_or(false) {
            by_root.entry(payload::namespace_root(ast, name)?).or_default().push(name.clone());
        }
    }
    let host = hostname();
    let (lo, hi) = gpu_range(cfg.replicas, opts.ranks, opts.rank, opts.rank_rotate);
    let mut checks = Vec::new();
    for (rel, names) in by_root {
        let dir = root.at(&rel);
        // a mark there: what the manifest beside it says was so before, or is not yet (a root this
        // very run also writes to has, or is about to have, rank 0's)
        let ours = output_roots(ast)?.contains(&rel);
        let at = root.object(&rel).map_or_else(|| At::Dir(dir.clone()), |(store, rest)| At::Key(store, rest.trim_matches('/').to_string()));
        if !ours && at.document(NAMESPACE_STARTED)?.is_some_and(|m| m["complete"] != true) {
            let what = format!("input namespace(s) {} at {}", names.join(", "), at.show_root());
            match claim::in_use(&at, NAMESPACE_STARTED)? {
                Some(why) => bail!("{what}: {why}"),
                None => bail!("{what}: the last run that wrote or was emptying this root did not come to its end ({NAMESPACE_STARTED} is there), so what it holds is not whole: write it again, that run with --clean-namespaces"),
            }
        }
        let m = match root.object(&rel) {
            Some((store, rest)) => NamespaceManifest::read_object(&store, &rest),
            None => NamespaceManifest::read(&dir),
        }
        .with_context(|| format!("input namespace(s) {} at {}: no run has written this root", names.join(", "), dir.display()))?;
        for name in &names {
            let want = payload::resolved_namespace(&loaded.doc, name, cfg)?;
            let Some(have) = m.namespaces.get(name) else {
                bail!("input namespace `{name}` at {}: the manifest (written by `{}`) has no namespace of that name; it has {}", dir.display(), m.abstract_name, m.namespaces.keys().cloned().collect::<Vec<_>>().join(", "));
            };
            if !payload::same(have, &want) {
                let mut lines = Vec::new();
                payload::diff(&want, have, "", &mut lines);
                bail!("input namespace `{name}` at {}: this abstract's definition differs from the writer's (`{}`): \n  {}", dir.display(), m.abstract_name, lines.join("\n  "));
            }
        }
        // V15: an abstract that reads names the writer drew is the writer's run or it is nothing
        let same: Vec<&String> = names.iter().filter(|n| ast.namespaces[*n].same_run.unwrap_or(false)).collect();
        if !same.is_empty() {
            let what = format!("input namespace(s) {} at {} (`same_run`): the names are draws of the run that wrote them (`{}`)", same.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "), dir.display(), m.abstract_name);
            let mut lines = Vec::new();
            if m.seed != cfg.seed {
                lines.push(format!("--seed {} here, {} in the writer", cfg.seed, m.seed));
            }
            if m.gpus != cfg.replicas {
                lines.push(format!("--replicas {} here, {} in the writer", cfg.replicas, m.gpus));
            }
            let mine = payload::params_json(&loaded.doc, cfg, &Params::new(ast, cfg)?)?;
            if let (Some(mine), Some(theirs)) = (mine.as_object(), m.params.as_object()) {
                for (k, v) in mine {
                    if let Some(w) = theirs.get(k) {
                        if !payload::same(v, w) {
                            lines.push(format!("parameter `{k}`: {} here, {} in the writer", String::from_utf8_lossy(&crate::canon::canonical(v)), String::from_utf8_lossy(&crate::canon::canonical(w))));
                        }
                    }
                }
            }
            if !lines.is_empty() {
                bail!("{what}; this run differs:\n  {}", lines.join("\n  "));
            }
        }
        let gap = crate::clock::wall_s() - m.finished;
        if let Some(max) = opts.max_gap {
            if gap > max {
                bail!("input namespace root {}: written {gap:.1} s ago, more than --max-gap {max}", dir.display());
            }
        }
        let same_host = m.ranks.iter().any(|r| r.host == host && r.gpus[0] < hi && lo < r.gpus[1]);
        if same_host && opts.require_cold {
            bail!("input namespace root {}: this host ({host}) wrote part of GPU range [{lo}, {hi}) it is about to run; use --rank-rotate or other hosts (--require-cold)", dir.display());
        }
        let mut hosts: Vec<String> = m.ranks.iter().map(|r| r.host.clone()).collect();
        hosts.sort();
        hosts.dedup();
        checks.push(NamespaceCheck {
            root: rel,
            names,
            writer_abstract: m.abstract_name.clone(),
            writer_sha256: m.ast_sha256.clone(),
            writer_hosts: hosts,
            gap,
            same_host,
        });
    }
    Ok(checks)
}

/// After a run: `.aeiou-namespace.json` at every output namespace root (one not declared
/// `input`), written last and atomically, with the run's identity and the rank records of
/// `report` (every host's, when it is the coordinator's merged report); no list of the objects,
/// whose names are the plan's (A4's fix 3, manifest version 2).
pub fn write_namespace_manifests(loaded: &crate::Loaded, cfg: &Config, root: &(impl Place + ?Sized), _opts: &RunOpts, report: &Report, started: f64, finished: f64, mut marks: Option<&mut Marks>) -> Result<Vec<PathBuf>> {
    let ast = &loaded.ast;
    let mut by_root: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, n) in &ast.namespaces {
        // a state's root has its own manifest, of the state at time zero (`state.rs`)
        if !n.input.unwrap_or(false) && n.state != Some(true) {
            by_root.entry(payload::namespace_root(ast, name)?).or_default().push(name.clone());
        }
    }
    let mut written = Vec::new();
    if let Some(m) = &marks {
        m.still_held()?;
    }
    for (rel, names) in by_root {
        let mut namespaces = BTreeMap::new();
        for name in &names {
            namespaces.insert(name.clone(), payload::resolved_namespace(&loaded.doc, name, cfg)?);
        }
        let m = NamespaceManifest {
            manifest_version: payload::NAMESPACE_MANIFEST_VERSION,
            namespaces,
            abstract_name: ast.name.clone(),
            ast_sha256: loaded.sha256.clone(),
            seed: cfg.seed,
            gpus: cfg.replicas,
            params: payload::params_json(&loaded.doc, cfg, &Params::new(ast, cfg)?)?,
            ranks: report.ranks.clone(),
            started,
            finished,
            bytes_written: report.stats.bytes_written,
        };
        written.push(match root.object(&rel) {
            Some((store, rest)) => PathBuf::from(m.write_object(&store, &rest)?),
            None => m.write(&root.at(&rel))?,
        });
        // one left beside the manifest says nothing the manifest does not (a store that takes no
        // `DELETE`): not the run's failure
        if let Some(m) = &mut marks {
            m.done(&rel);
        }
    }
    Ok(written)
}

/// Output namespace roots must be empty (`--clean-namespaces` empties them of what runs wrote,
/// `judge_leftovers`; what it emptied is returned); input roots
/// are left as they are; dataset and input namespace roots inside a namespace root are left
/// alone (V12, V14), wherever their endpoints place them and however those are spelled: compared
/// by the directory each resolves to, or by bucket and full key. An output root below another is its own namespace's to check
/// and to empty, never the outer's leftover (RC3 review). Creates the output roots; one in an object store is a
/// prefix, which a `LIST` finds empty or a `DELETE` of every key below it empties.
pub fn prepare_namespaces(ast: &Ast, root: &(impl Place + ?Sized), clean: bool) -> Result<Vec<String>> {
    prepare_marked(ast, root, clean, &mut mark_namespaces(ast, root)?)
}

/// `prepare_namespaces` under the roots' marks, taken before: nothing is looked at, judged, or
/// deleted while another run has the root.
pub fn prepare_marked(ast: &Ast, root: &(impl Place + ?Sized), clean: bool, marks: &mut Marks) -> Result<Vec<String>> {
    let mut kept_rels: Vec<String> = Vec::new();
    let mut output_rels: Vec<String> = Vec::new();
    for name in ast.datasets.keys() {
        kept_rels.push(payload::dataset_root(ast, name)?);
    }
    for (name, n) in &ast.namespaces {
        // an input's, and a state's (`state.rs`: made by datagen, checked at the gate, and
        // reset by datagen, never emptied by a run)
        if n.input.unwrap_or(false) || n.state == Some(true) {
            kept_rels.push(payload::namespace_root(ast, name)?);
        } else {
            output_rels.push(payload::namespace_root(ast, name)?);
        }
    }
    let dirs = |rels: &[String]| -> Vec<PathBuf> { rels.iter().filter(|r| root.object(r).is_none()).map(|r| resolved(&root.at(r))).collect() };
    let (dataset_roots, output_dirs) = (dirs(&kept_rels), dirs(&output_rels));
    // every root is judged before anything is deleted, so a run that is refused deletes nothing
    enum Stale {
        Keys(Arc<crate::object::Store>, String, Vec<String>),
        /// The entries, and the manifests of runs among them and below them.
        Files(Vec<PathBuf>, Vec<PathBuf>),
    }
    let mut found: Vec<(&String, String, Stale)> = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, n) in &ast.namespaces {
        let rel = payload::namespace_root(ast, name)?;
        if n.input.unwrap_or(false) || n.state == Some(true) {
            seen.insert(rel);
            continue;
        }
        if !seen.insert(rel.clone()) {
            continue;
        }
        if let Some((store, rest)) = root.object(&rel) {
            // the keys of a dataset or an input namespace placed under this prefix, through
            // its own endpoint in the same bucket or through this one, are its own; one whose
            // root holds this prefix holds every key below it
            let (base, top) = (store.full(&rest), store.full(""));
            let mut skip: Vec<String> = Vec::new();
            let mut held = false;
            for (r, output) in kept_rels.iter().map(|r| (r, false)).chain(output_rels.iter().map(|r| (r, true))) {
                let Some((s, r)) = root.object(r) else { continue };
                if !s.same_bucket(&store) {
                    continue;
                }
                let k = s.full(&r);
                if output && (k == base || !(base.is_empty() || k.starts_with(&format!("{base}/")))) {
                    continue; // this one, or one that is not below it
                }
                if k.is_empty() || k == base || base.starts_with(&format!("{k}/")) {
                    held = true;
                } else if top.is_empty() {
                    skip.push(format!("{k}/"));
                } else if let Some(below) = k.strip_prefix(&format!("{top}/")) {
                    skip.push(format!("{below}/"));
                }
            }
            let stale: Vec<String> = if held { Vec::new() } else { store.keys_below(&rest)?.into_iter().filter(|k| !k.starts_with(&payload::join_key(&rest, NAMESPACE_STARTED)) && !skip.iter().any(|d| k.starts_with(d.as_str()))).collect() };
            if !stale.is_empty() {
                let entries = format!("{} objects, e.g. {}", stale.len(), store.show(&stale[0]));
                let foreign = stale.iter().find(|k| FOREIGN.iter().any(|(m, _)| **k == *m || k.ends_with(&format!("/{m}"))));
                for k in &stale {
                    for sign in [NAMESPACE_STARTED, CLAIM] {
                        if let Some(at) = k.strip_suffix(sign).filter(|at| at.is_empty() || at.ends_with('/')) {
                            live_below(name, &At::Key(store.clone(), at.trim_end_matches('/').into()), sign)?;
                        }
                    }
                }
                let mut signed = false;
                let (rest, whole) = (rest.trim_matches('/'), rest.trim_matches('/').split('/').count());
                for n in 0..=whole {
                    let at = rest.split('/').take(n).collect::<Vec<_>>().join("/");
                    signed = signed || store.get(&payload::join_key(&at, payload::NAMESPACE_MANIFEST_NAME))?.is_some() || marks.sign(name, At::Key(store.clone(), at))?;
                }
                judge_leftovers(name, &store.show(rest), &entries, foreign.map(|k| store.show(k)), signed, clean)?;
                found.push((name, rel, Stale::Keys(store, rest.to_string(), stale)));
            }
            continue;
        }
        let dir = root.at(&rel);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating namespace root {}", dir.display()))?;
        let real = resolved(&dir);
        // every other output's, but one this lies in: a link in here may lead to it
        let below = output_dirs.iter().filter(|d| !real.starts_with(d));
        let mut stale = Vec::new();
        leftovers(&dir, &real, &dataset_roots, &below.collect::<Vec<_>>(), &mut stale)?;
        if !stale.is_empty() {
            let entries = format!("{} entries, e.g. {}", stale.len(), stale[0].display());
            let (mut foreign, mut manifests) = (None, Vec::new());
            for p in &stale {
                foreign = foreign_manifest(name, p, &mut manifests)?;
                if foreign.is_some() {
                    break;
                }
            }
            // this root's sign, or that of a run whose namespace held this directory
            let top = root.at("");
            let mut signed = false;
            for d in dir.ancestors().take_while(|d| **d == *dir || d.starts_with(&top)) {
                signed = signed || d.join(payload::NAMESPACE_MANIFEST_NAME).exists() || marks.sign(name, At::Dir(d.to_path_buf()))?;
            }
            judge_leftovers(name, &dir.display().to_string(), &entries, foreign.map(|p| p.display().to_string()), signed, clean)?;
            found.push((name, rel, Stale::Files(stale, manifests)));
        }
    }
    // from here to each root's being empty its mark is a run's sign: a clean that is stopped, or that
    // fails, leaves what the next one may empty
    for (_, rel, _) in &found {
        marks.leave(rel, Leave::Sign);
    }
    let mut cleaned = Vec::new();
    for (name, rel, stale) in found {
        match stale {
            // the manifests first, so none says for a moment, or after a kill for good, that what
            // is left of its files is all of them (RC5)
            Stale::Keys(store, rest, stale) => {
                let (manifests, others): (Vec<String>, Vec<String>) = stale.iter().cloned().partition(|k| k.rsplit('/').next() == Some(payload::NAMESPACE_MANIFEST_NAME));
                store.delete_all(&manifests)?;
                store.delete_all(&others)?;
                // a key that ends in `/` below the root lists under a name the engine cannot
                // delete it by, and a delete of a missing key is no error
                let gone: std::collections::HashSet<String> = stale.into_iter().collect();
                if let Some(k) = store.keys_below(&rest)?.iter().find(|k| gone.contains(*k)) {
                    bail!("namespace `{name}` root {}: {} is still there after its DELETE, so the root is not empty: a key that ends in `/`, a folder a console made, is one the object engine cannot name; delete it with the store's own tools", store.show(&rest), store.show(k));
                }
            }
            Stale::Files(stale, manifests) => {
                for p in manifests.into_iter().chain(stale) {
                    let gone = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
                    match gone {
                        // one already gone is cleaned: an NFS client's second try of an unlink that
                        // worked is answered so
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        r => r.with_context(|| format!("--clean-namespaces: removing {}", p.display()))?,
                    }
                }
            }
        }
        marks.leave(&rel, Leave::Before);
        cleaned.push(rel);
    }
    Ok(cleaned)
}

/// The manifests that say whose the files beside them are, and the word for it: a dataset's, and a
/// state's or its mark. No run deletes what they stand for (`judge_leftovers`).
const FOREIGN: [(&str, &str); 3] = [(payload::MANIFEST_NAME, "dataset"), (crate::state::MANIFEST, "state"), (crate::state::DIRTY, "state")];

/// At an output namespace's root from before a run looks at it to its manifest (`mark_namespaces`):
/// the run's claim of it (`claim.rs`) and, should the run die, the sign that what is there is a run's.
pub const NAMESPACE_STARTED: &str = ".aeiou-namespace.started";

/// Whether what a namespace's root holds may be deleted: the refusal, or nothing. A dataset or a
/// state that is not this workload's (`foreign`, its manifest) never is, nor is anything of a root
/// where no run has written (`signed`), which is somebody's own files (RC4 review: IO500's
/// namespace is `--root` itself, and the flag deleted the datasets beside it).
fn judge_leftovers(name: &str, at: &str, entries: &str, foreign: Option<String>, signed: bool, clean: bool) -> Result<()> {
    let apart = format!("give this workload a directory of its own (--root, or --endpoint {name}=DIR)");
    if let Some(f) = foreign {
        let what = FOREIGN.iter().find(|(m, _)| f.ends_with(m)).map_or("dataset", |(_, w)| w);
        bail!("namespace `{name}` root {at} is not empty ({entries}) and holds a {what} that is not this workload's ({f}), which no run deletes, with --clean-namespaces or without: {apart}");
    }
    if !signed {
        bail!("namespace `{name}` root {at} is not empty ({entries}), and nothing there says that a run of aeiou wrote it (no {}), so --clean-namespaces does not delete it: {apart}, or empty it by hand", payload::NAMESPACE_MANIFEST_NAME);
    }
    if !clean {
        bail!("namespace `{name}` root {at} is not empty ({entries}): {apart}, or pass --clean-namespaces to delete all of it");
    }
    Ok(())
}

/// Refuse to take for leftovers of namespace `name` what another command is at work on, by its
/// claim `file` at `at`.
fn live_below(name: &str, at: &At, file: &str) -> Result<()> {
    match claim::in_use(at, file)? {
        Some(why) => bail!("namespace `{name}`: {} below its root is {why}", at.show_root()),
        None => Ok(()),
    }
}

/// The first manifest of `FOREIGN` at `p` or below it; refused where another command is at work
/// below it. Links are not followed: a delete removes the link alone. The manifests of runs met on
/// the way are added to `runs`.
fn foreign_manifest(name: &str, p: &std::path::Path, runs: &mut Vec<PathBuf>) -> Result<Option<PathBuf>> {
    let claimed = |p: &std::path::Path| match p.file_name().and_then(|n| n.to_str()) {
        Some(f @ (NAMESPACE_STARTED | CLAIM)) => live_below(name, &At::Dir(p.parent().unwrap_or(p).to_path_buf()), f),
        _ => Ok(()),
    };
    claimed(p)?;
    if p.file_name().is_some_and(|n| n == payload::NAMESPACE_MANIFEST_NAME) {
        runs.push(p.to_path_buf());
    }
    if p.file_name().is_some_and(|n| FOREIGN.iter().any(|(m, _)| n == *m)) {
        return Ok(Some(p.to_path_buf()));
    }
    if !p.symlink_metadata().with_context(|| format!("{}", p.display()))?.is_dir() {
        return Ok(None);
    }
    let mut dirs = vec![p.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).with_context(|| format!("{}", d.display()))? {
            let e = e?;
            claimed(&e.path())?;
            if e.file_name() == payload::NAMESPACE_MANIFEST_NAME {
                runs.push(e.path());
            }
            if FOREIGN.iter().any(|(m, _)| e.file_name() == *m) {
                return Ok(Some(e.path()));
            }
            if e.file_type()?.is_dir() {
                dirs.push(e.path());
            }
        }
    }
    Ok(None)
}

/// The output namespace roots of `ast`, one of each.
pub fn output_roots(ast: &Ast) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for (name, n) in &ast.namespaces {
        if !n.input.unwrap_or(false) && n.state != Some(true) {
            out.insert(payload::namespace_root(ast, name)?);
        }
    }
    Ok(out)
}

/// The directories of the output namespaces that must be one place on every host of a run
/// (`state::one_place`), by the names there: of rank 0, which makes them, every one, and of another
/// host those that an actor it runs names. One in an object store is not a directory, and a state's
/// may be a host's own (`state.rs`).
pub fn shared_outputs(loaded: &crate::Loaded, model: &Model<'_>, opts: &RunOpts) -> Result<Vec<(String, PathBuf)>> {
    fn names(v: &serde_json::Value, ns: &str) -> bool {
        match v {
            serde_json::Value::Object(o) => o.get("namespace").and_then(|n| n.as_str()) == Some(ns) || o.values().any(|x| names(x, ns)),
            serde_json::Value::Array(a) => a.iter().any(|x| names(x, ns)),
            _ => false,
        }
    }
    let here = |c: i64| gpu_range(c, opts.ranks, opts.rank, opts.rank_rotate);
    let mine: Vec<&serde_json::Value> = actor_counts(model)?.into_iter().filter(|(_, c)| here(*c).0 < here(*c).1).map(|(a, _)| &loaded.doc["actors"][a]).collect();
    let mut out = Vec::new();
    for rel in output_roots(&loaded.ast)?.into_iter().filter(|r| opts.object(r).is_none()) {
        let mut there = Vec::new();
        for name in loaded.ast.namespaces.keys() {
            if payload::namespace_root(&loaded.ast, name)? == rel {
                there.push(name.as_str());
            }
        }
        if opts.rank == 0 || mine.iter().any(|a| there.iter().any(|n| names(a, n))) {
            out.push((format!("namespace(s) {}", there.join(", ")), opts.at(&rel)));
        }
    }
    Ok(out)
}

/// Whether two roots are one, however their directories are spelled.
fn same_place(a: &At, b: &At) -> bool {
    match (a, b) {
        (At::Dir(a), At::Dir(b)) => resolved(a) == resolved(b),
        (At::Key(..), At::Key(..)) => a.show_root() == b.show_root(),
        _ => false,
    }
}

/// The output namespace roots a run has marked, each its claim. Dropped before `started`, each root
/// is left with the mark it had, a dead run's or none: the gate did not open, and no op was issued.
/// Dropped after, the marks stay without their owner, as the sign of a run that did not end well.
#[derive(Default)]
pub struct Marks(Vec<(String, Claim)>);

impl Marks {
    /// The gate opened: the marks stay until the manifests are written.
    pub fn started(&mut self) {
        self.0.iter_mut().for_each(|(_, c)| c.leave = Leave::Sign);
    }

    /// The roots marked, as shown.
    pub fn roots(&self) -> Vec<String> {
        self.0.iter().map(|(_, c)| c.at().show_root()).collect()
    }

    fn leave(&mut self, rel: &str, what: Leave) {
        self.0.iter_mut().filter(|(r, _)| r == rel).for_each(|(_, c)| c.leave = what);
    }

    /// Whether a run's mark was at `at`: a root of this run's, before it was marked, or another
    /// directory above one, which is refused where that run is at work still.
    fn sign(&self, name: &str, at: At) -> Result<bool> {
        if let Some((_, c)) = self.0.iter().find(|(_, c)| same_place(c.at(), &at)) {
            return Ok(c.followed());
        }
        if let Some(why) = claim::in_use(&at, NAMESPACE_STARTED)? {
            bail!("namespace `{name}`: {}, which holds its root, is {why}", at.show_root());
        }
        at.has(NAMESPACE_STARTED)
    }

    /// That every root is still this run's: another command took over the claim of one a person
    /// said was a dead run's, and what the root holds is then not known.
    fn still_held(&self) -> Result<()> {
        for (_, c) in &self.0 {
            if !c.mine()? {
                bail!("namespace root {}: this run's mark there ({NAMESPACE_STARTED}) was taken over while it was at work, so what the root holds is not known to be this run's: the run is invalid", c.at().show_root());
            }
        }
        Ok(())
    }

    /// The root's manifest is written: its mark goes.
    fn done(&mut self, rel: &str) {
        if let Some(i) = self.0.iter().position(|(r, _)| r == rel) {
            self.0.remove(i).1.finish();
        }
    }
}

/// Mark every output namespace root as this run's (rank 0, for every host) before it is looked at:
/// of two runs begun together at one root one is refused, and a run that dies leaves
/// `NAMESPACE_STARTED`, by which `--clean-namespaces` knows its files. Makes the directories.
pub fn mark_namespaces(ast: &Ast, root: &(impl Place + ?Sized)) -> Result<Marks> {
    let token = format!("{:016x}", claim::random());
    let mut marks = Marks::default();
    for rel in output_roots(ast)? {
        let at = match root.object(&rel) {
            Some((store, rest)) => At::Key(store, rest.trim_matches('/').to_string()),
            None => {
                let dir = root.at(&rel);
                std::fs::create_dir_all(&dir).with_context(|| format!("creating namespace root {}", dir.display()))?;
                At::Dir(dir)
            }
        };
        let shown = at.show_root();
        // two names' roots may be one place
        if marks.0.iter().any(|(_, c)| same_place(c.at(), &at)) {
            continue;
        }
        // before anything is emptied, so a file system a run has filled refuses the clean that would free it
        let room = |e: anyhow::Error| match e.downcast_ref::<std::io::Error>().and_then(|e| e.raw_os_error()) {
            Some(libc::ENOSPC | libc::EDQUOT) => e.context(format!("the run's mark there, written before --clean-namespaces empties anything, needs a few KiB free: remove a file or two of the last run's by hand (not {NAMESPACE_STARTED} or {}), and run this again", payload::NAMESPACE_MANIFEST_NAME)),
            _ => e,
        };
        let mut c = claim::take(at, NAMESPACE_STARTED, claim::owner(&token, "aeiou run"), serde_json::json!({"abstract": ast.name}), &|_| false).map_err(room).with_context(|| format!("namespace root {shown}"))?;
        c.leave = Leave::Before;
        marks.0.push((rel, c));
    }
    Ok(marks)
}

/// What is in a namespace's directory `dir`, `real` once resolved, and is no other name's: each
/// entry compared by where it is, one that is a link by where it leads (`kept` and `outputs`
/// come resolved), and returned as `dir` spells it. A directory on the way to a
/// dataset's or an input's root (`kept`) is left alone whole: what lies beside that root may be
/// another job's dataset. One on the way to another output's root is looked into, not taken
/// whole; a link on the way is left alone, since what is behind it may be anyone's.
fn leftovers(dir: &std::path::Path, real: &std::path::Path, kept: &[PathBuf], outputs: &[&PathBuf], out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("{}", dir.display()))? {
        let entry = entry.with_context(|| format!("{}", dir.display()))?;
        let (p, t) = (entry.path(), entry.file_type().with_context(|| format!("{}", dir.display()))?);
        let at = if t.is_symlink() { resolved(&p) } else { real.join(entry.file_name()) };
        // another host's st_blksize probe, there for an instant (V13 keeps generated names off it),
        // or `state::one_place`'s that a run killed in that instant left
        if kept.iter().any(|d| d.starts_with(&at) || at.starts_with(d)) || outputs.iter().any(|d| at.starts_with(d)) || entry.file_name().to_string_lossy().starts_with(BLKSIZE_PROBE_PREFIX) || entry.file_name().to_string_lossy().starts_with(crate::state::PROBE) || entry.file_name().to_string_lossy().starts_with(NAMESPACE_STARTED) {
            continue;
        }
        if outputs.iter().any(|d| d.starts_with(&at)) {
            if t.is_dir() {
                leftovers(&p, &at, kept, outputs, out)?;
            }
            if t.is_dir() || t.is_symlink() {
                continue;
            }
        }
        out.push(p);
    }
    Ok(())
}

/// Barrier scopes per template, from the bodies (outside `parallel`/`loader`).
fn barrier_scopes(ast: &Ast) -> Result<HashMap<String, Vec<String>>> {
    fn walk(nodes: &[Node], nested: bool, out: &mut BTreeSet<String>) -> Result<()> {
        for n in nodes {
            match n {
                Node::Barrier { scope } => {
                    if nested {
                        bail!("barrier `{scope}` inside a `parallel` or `loader` is not supported by `aeiou run`");
                    }
                    out.insert(scope.clone());
                }
                // contract 0.41: a hook of a host or the run stands between two barriers of its scope
                Node::Hook { name, scope } if *scope != crate::ast::HookScope::Instance => {
                    if nested {
                        bail!("hook `{name}` of scope `{}` inside a `parallel` or `loader` is not supported by `aeiou run`", if *scope == crate::ast::HookScope::Run { "run" } else { "host" });
                    }
                    out.insert(crate::vm::hook_barrier(*scope).to_string());
                }
                Node::Loop { body, .. } | Node::Phase { body, .. } | Node::Span { body, .. } => walk(body, nested, out)?,
                Node::Submit { body, .. } | Node::Answered { body, .. } => walk(body, true, out)?,
                Node::Parallel { body, .. } | Node::Loader { body, .. } => walk(body, true, out)?,
                Node::Cond { then, otherwise, .. } => {
                    walk(then, nested, out)?;
                    if let Some(b) = otherwise {
                        walk(b, nested, out)?;
                    }
                }
                Node::Answer { then, otherwise, .. } => {
                    walk(then, nested, out)?;
                    walk(otherwise, nested, out)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
    let mut out = HashMap::new();
    for (name, a) in &ast.actors {
        let mut s = BTreeSet::new();
        walk(&a.body, false, &mut s).with_context(|| format!("actor `{name}`"))?;
        out.insert(name.clone(), s.into_iter().collect());
    }
    Ok(out)
}

// ---------------------------------------------------------------- the run

/// What a run produced: one host's, or every host's after the coordinator merged them
/// (`merge_all`). It is what a host sends to the coordinator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// The run's time, from the first host's instances having their buffers to the last's end.
    pub elapsed: Duration,
    /// From the gate to where `elapsed` begins: the instances' threads started, their buffers
    /// taken (`Runner::ready`).
    #[serde(default)]
    pub lead: Duration,
    pub stats: Stats,
    /// (template, instance count)
    pub templates: Vec<(String, i64)>,
    /// The hosts and the GPU id range each ran.
    pub ranks: Vec<RankRecord>,
    pub actors: Vec<ActorRecord>,
    pub departure_releases: Vec<(String, u64)>,
    /// The threads that ran the abstract at once, at most, on each host, summed over them;
    /// `stats.threads` counts every one made.
    pub threads_peak: u64,
    /// What the host did meanwhile (`counters`): tasks, io-wq workers, CPU, the mount's RPCs.
    pub counters: HostCounters,
    /// The rings under the `io_uring` backends (once merged: the loops summed over the hosts,
    /// the peak the largest, the knobs and io-wq caps rank 0's); `None` under `sync`.
    pub uring: Option<UringReport>,
    /// The AIO contexts under the `libaio` backends, and the mappings under `mmap`.
    #[serde(default)]
    pub aio: Option<AioReport>,
    #[serde(default)]
    pub mmap: Option<MmapReport>,
    /// Each host's cold start (`cold`): the drop when asked, and with `--drop-caches` or
    /// `--require-cold` the dataset residency sample.
    /// Filled by the caller that ran `cold::start` before the gate; empty otherwise.
    #[serde(default)]
    pub cold: Vec<crate::cold::ColdStart>,
    /// The host, or the hosts joined with `,` once merged.
    pub host: String,
    /// `--time-scale` (the same on every host: it is in the coordinator's identity), which
    /// the busy fraction applies to the unscaled `compute` recorded beside a wall-clock stall.
    #[serde(default = "one")]
    pub time_scale: f64,
    /// The object engine's requests sent again, when a name is placed in an object store.
    #[serde(default)]
    pub object: Option<ObjectReport>,
    /// Each rank's clock less rank 0's as measured before the run (contract 0.41), and the bound on
    /// it: what puts every host's instants and phase marks on rank 0's clock. Every rank's in the
    /// merged report, the bound over the run, by a second measure after it (RC5); a host's own in
    /// its own, the bound the first measure's.
    #[serde(default)]
    pub clocks: crate::gate::Clocks,
    /// Every release of a barrier across hosts, from rank 0's sending to a host's receipt on
    /// rank 0's clock (A4; none on one host).
    #[serde(default)]
    pub barrier_release: Option<LatHist>,
    /// How many of those came out under 0, taken as 0: the clocks' error, not the network's (RC5).
    #[serde(default)]
    pub barrier_early: u64,
}

/// What the run reports of its `emit`s and its phases' marks (contract 0.41), by name under
/// `result.`: `emit.NAME[.STAT]` in the emit's own unit, and `phase.NAME.{start_s,end_s,wall_s}`,
/// seconds on rank 0's clock from the run's start.
pub fn emitted(report: &Report) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for (name, e) in &report.stats.emits {
        for (stat, v) in e.results(&report.clocks.offset) {
            out.insert(if stat.is_empty() { format!("emit.{name}") } else { format!("emit.{name}.{stat}") }, v);
        }
    }
    for (name, p) in &report.stats.phases {
        if let Some((a, b)) = p.marks.span(&report.clocks.offset) {
            out.insert(format!("phase.{name}.start_s"), a as f64 / 1e9);
            out.insert(format!("phase.{name}.end_s"), b as f64 / 1e9);
            out.insert(format!("phase.{name}.wall_s"), (b - a) as f64 / 1e9);
        }
    }
    out
}

fn one() -> f64 {
    1.0
}

/// The object engine's retries (`object::retries`): the requests the store answered 5xx,
/// 429, or 408 or whose connection failed, sent again inside their op, by cause; the
/// process's, the checks before the gate included.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObjectReport {
    pub retries: BTreeMap<String, u64>,
}

impl ObjectReport {
    pub fn total(&self) -> u64 {
        self.retries.values().sum()
    }

    fn merge(&mut self, o: &ObjectReport) {
        for (k, n) in &o.retries {
            *self.retries.entry(k.clone()).or_insert(0) += n;
        }
    }

    /// `503 ×2, timeout ×1`, most first.
    pub fn causes(&self) -> String {
        let mut v: Vec<(&String, &u64)> = self.retries.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        v.iter().map(|(k, n)| format!("{k} ×{n}")).collect::<Vec<_>>().join(", ")
    }
}

/// The warning of a run whose object store failed requests that were sent again.
pub fn object_warning(o: &ObjectReport) -> String {
    format!("{} object request(s) failed and were sent again inside their ops' latency ({}); a 503 or 429 is the store throttling", o.total(), o.causes())
}

/// What a run's own numbers warn of, in the order the text report prints them.
fn doubts(r: &Report) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(o) = r.object.as_ref().filter(|o| o.total() > 0) {
        out.push(object_warning(o));
    }
    let gone = &r.stats.unreproduced_errors;
    if !gone.is_empty() {
        let each: Vec<String> = gone.iter().map(|(k, v)| format!("{k} {v}")).collect();
        out.push(format!("{} call(s) the trace shows failing succeeded in this run: {}; the system under test differs from the traced one", gone.values().sum::<u64>(), each.join(", ")));
    }
    let (n, bytes) = r.stats.mapped_short;
    if n > 0 {
        out.push(format!("{n} mapped read(s) got none of the bytes the trace read, {} together: the files under --root are shorter than the traced ones, or the trace mapped past their end", crate::dryrun::human_bytes(bytes)));
    }
    for (scope, n) in &r.departure_releases {
        out.push(format!("barrier `{scope}` was released {n} time(s) without instances that had finished: not every instance hit it the same number of times"));
    }
    out
}

/// Every WARNING of the text report but one of a workload left nothing to do
/// (`Loaded::did_nothing`): the JSON report's `warnings`.
pub fn warnings(r: &Report) -> Vec<String> {
    r.cold.iter().filter_map(crate::cold::warning).chain(doubts(r)).collect()
}

impl Report {
    /// Merge every host's report: stats summed (the fingerprint modulo 2^64, histograms
    /// bucket-wise), instances concatenated, created objects net of every removal, elapsed
    /// from the first host's beginning to the last one's end.
    pub fn merge_all(reports: Vec<Report>) -> Report {
        let mut it = reports.into_iter();
        let Some(mut m) = it.next() else {
            return Report { elapsed: Duration::ZERO, lead: Duration::ZERO, stats: Stats::default(), templates: vec![], ranks: vec![], actors: vec![], departure_releases: vec![], threads_peak: 0, counters: HostCounters::default(), uring: None, aio: None, mmap: None, cold: vec![], host: String::new(), time_scale: 1.0, object: None, clocks: Default::default(), barrier_early: 0, barrier_release: None };
        };
        let mut hosts = vec![m.host.clone()];
        let mut departures: BTreeMap<String, u64> = m.departure_releases.drain(..).collect();
        for r in it {
            // a host whose instances were ready later is in the run's time by that much
            let end = (m.lead + m.elapsed).max(r.lead + r.elapsed);
            m.lead = m.lead.min(r.lead);
            m.elapsed = end - m.lead;
            m.stats.merge(&r.stats);
            m.ranks.extend(r.ranks);
            m.actors.extend(r.actors);
            for (k, n) in r.departure_releases {
                *departures.entry(k).or_insert(0) += n;
            }
            m.threads_peak += r.threads_peak;
            m.counters.merge(&r.counters);
            m.barrier_early += r.barrier_early;
            match (&mut m.barrier_release, &r.barrier_release) {
                (Some(a), Some(b)) => a.merge(b),
                (None, Some(b)) => m.barrier_release = Some(b.clone()),
                _ => {}
            }
            match (&mut m.uring, &r.uring) {
                (Some(a), Some(b)) => a.merge(b),
                (None, Some(b)) => m.uring = Some(b.clone()),
                _ => {}
            }
            match (&mut m.aio, &r.aio) {
                (Some(a), Some(b)) => a.merge(b),
                (None, Some(b)) => m.aio = Some(b.clone()),
                _ => {}
            }
            match (&mut m.mmap, &r.mmap) {
                (Some(a), Some(b)) => a.merge(b),
                (None, Some(b)) => m.mmap = Some(b.clone()),
                _ => {}
            }
            match (&mut m.object, &r.object) {
                (Some(a), Some(b)) => a.merge(b),
                (None, Some(b)) => m.object = Some(b.clone()),
                _ => {}
            }
            m.cold.extend(r.cold);
            hosts.push(r.host);
        }
        m.ranks.sort_by_key(|r| r.rank);
        m.actors.sort_by(|a, b| a.template.cmp(&b.template).then(a.actor.cmp(&b.actor)));
        m.departure_releases = departures.into_iter().collect();
        hosts.dedup();
        m.host = hosts.join(",");
        m
    }
}

/// The barrier scopes this host's instances participate in, with the instance count of each:
/// what `coord::Local::new` and the coordinator's `Hello` take.
pub fn participants(model: &Model<'_>, opts: &RunOpts) -> Result<Vec<(String, usize)>> {
    let counts = actor_counts(model)?;
    let scopes = barrier_scopes(model.ast)?;
    let mut participants: BTreeMap<String, usize> = BTreeMap::new();
    for (name, c) in &counts {
        let (lo, hi) = gpu_range(*c, opts.ranks, opts.rank, opts.rank_rotate);
        for s in scopes.get(*name).map(|v| v.as_slice()).unwrap_or(&[]) {
            *participants.entry(s.clone()).or_insert(0) += (hi - lo) as usize;
        }
    }
    Ok(participants.into_iter().collect())
}

/// Execute the abstract on one host with the in-process coordinator. `model` must outlive
/// the threads, hence `'static` (the caller leaks the loaded abstract and model for the life
/// of the process; a run is the process).
pub fn run(model: &'static Model<'static>, opts: RunOpts) -> Result<Report> {
    if opts.uring.any() && !opts.backend.uring() {
        bail!("io_uring knobs ({}) under --posix {}, which has no ring", opts.uring.describe(), opts.backend.api.name());
    }
    let p = participants(model, &opts)?;
    run_with(model, opts, Arc::new(Local::new(&p)), Arc::new(AtomicBool::new(false)))
}

/// Execute the abstract with the given coordinator (`coord::Tcp` for several hosts) and
/// abort flag (which the coordinator sets when another host fails). On failure here the
/// coordinator is told to stop the other hosts.
pub fn run_with(model: &'static Model<'static>, opts: RunOpts, coord: Arc<dyn Coordinator>, aborted: Arc<AtomicBool>) -> Result<Report> {
    tight_timers();
    let opts_series = opts.timeline.series_file.clone();
    let counts: Vec<(&'static str, i64)> = actor_counts(model)?;
    let ranges: Vec<(i64, i64)> = counts.iter().map(|(_, c)| gpu_range(*c, opts.ranks, opts.rank, opts.rank_rotate)).collect();
    let scopes = barrier_scopes(model.ast)?;
    let (glo, ghi) = gpu_range(model.cfg.replicas, opts.ranks, opts.rank, opts.rank_rotate);
    let rank_record = RankRecord { rank: opts.rank, host: hostname(), gpus: [glo, ghi] };
    let mapped = (opts.backend.api == crate::backend::Api::Mmap).then(|| Mutex::new(Mapped::default()));
    let sh = Arc::new(Shared {
        opts,
        mapped,
        coord,
        aborted,
        stats: Mutex::new(Stats::default()),
        actors: Mutex::new(Vec::new()),
        scopes,
        host: hostname(),
        mmap_stats: Arc::new(MmapStats::default()),
        series: match &opts_series {
            Some(p) => Some(Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).with_context(|| format!("--series {}", p.display()))?))),
            None => None,
        },
        origin: Instant::now(),
        memory: memory_available(),
        lane_buffers: AtomicU64::new(0),
        live: Default::default(),
    });

    crate::backend::open_files_reset();
    let sampler = Sampler::start(&sh.opts.root);
    let t0 = Instant::now();
    if sh.opts.event_loop() {
        // the run's time is from the first loop ready to the last one's work done
        let mut ran = crate::uring::Ran::default();
        let loops = if sh.opts.backend.uring() {
            crate::uring::run(model, &sh, &counts, &ranges, &mut ran).map(|(u, sqpoll)| (u.loops, Some(u), None, sqpoll))
        } else if sh.opts.backend.libaio() {
            crate::aio::run(model, &sh, &counts, &ranges, &mut ran).map(|a| (a.loops, None, Some(a), 0))
        } else {
            // S3 names alone under `--s3 async`: loops that wait on their eventfd, no ring
            crate::uring::run_s3(model, &sh, &counts, &ranges, &mut ran).map(|n| (n as _, None, None, 0))
        };
        let (lead, elapsed) = ran.0.map_or_else(|| (Duration::ZERO, t0.elapsed()), |(began, ended)| (began.saturating_duration_since(t0), ended.saturating_duration_since(began)));
        let mut counters = sampler.finish();
        return match loops {
            Ok((n, uring, aio, sqpoll)) => {
                counters.sqpoll_threads = sqpoll;
                sh.stats.lock().unwrap().threads += n;
                assemble(model.ast, sh, counts, rank_record, lead, elapsed, counters, uring, aio)
            }
            Err(e) => {
                sh.coord.stop(&format!("{e:#}"));
                Err(e)
            }
        };
    }
    let mut handles = Vec::new();
    // every instance's thread and this one: the run's time begins once each has its buffers
    let gate = Arc::new(StartGate::new(ranges.iter().map(|(lo, hi)| (hi - lo).max(0) as usize).sum::<usize>() + 1));
    let (here, start) = (&sh, &gate);
    let mut first_err: Option<anyhow::Error> = None;
    'start: for (&(template, count), &(lo, hi)) in counts.iter().zip(&ranges) {
        for actor in lo..hi {
            let (sh, gate) = (sh.clone(), gate.clone());
            let inst = Arc::new(Instance { channels: Mutex::new(HashMap::new()), fork: AtomicU64::new(0), loaders: Mutex::new(Vec::new()), watch: Arc::new(Watch::new(format!("{template}#{actor}"))) });
            let h = std::thread::Builder::new()
                .name(format!("{template}#{actor}"))
                .spawn(move || {
                    // a panic is this actor's error: `aborted` set, so no peer waits forever
                    let mut sink = Runner::new(sh.clone(), inst, template, actor, true, None);
                    // a panic here would come again below, where it is said
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.ready(model, template, actor, count)));
                    let begins = gate.wait();
                    sink.a.started = Instant::now();
                    if !begins {
                        return (Ok(()), sink.a.started, [Ring::new(0), Ring::new(0)]);
                    }
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let body = &model.ast.actors[template].body;
                        if crate::ast::body_has_timeline(body) {
                            return sink.timeline(model, template, actor, count);
                        }
                        let mut vm = Vm::new(model, template, actor, count);
                        vm.start(body);
                        drive(&mut vm, &mut sink)
                    }))
                    .unwrap_or_else(|p| Err(panicked(p)));
                    // on an error the loader workers are still joined (`abandon`)
                    let r = match r {
                        Ok(()) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.finish())).unwrap_or_else(|p| Err(panicked(p))),
                        Err(e) => Err(sink.abandon(e)),
                    };
                    if r.is_err() {
                        sh.aborted.store(true, Ordering::Relaxed);
                    }
                    let began = sink.a.started;
                    // given back once the run's time has ended, as they were taken before it began
                    (r, began, [std::mem::replace(&mut sink.rbuf, Ring::new(0)), std::mem::replace(&mut sink.wbuf, Ring::new(0))])
                });
            match h {
                Ok(h) => handles.push((template, actor, h)),
                Err(e) => {
                    first_err = Some(no_thread(here, &format!("actor `{template}` instance {actor}"), e));
                    start.call_off();
                    break 'start;
                }
            }
        }
    }
    gate.wait();
    // the run's time begins at the first instance's, which may be before this thread wakes
    let mut began = Instant::now();
    let mut rings = Vec::new();
    for (template, actor, h) in handles {
        match h.join() {
            Ok((r, at, b)) => {
                began = began.min(at);
                rings.push(b);
                if let Err(e) = r {
                    keep_cause(&mut first_err, e.context(format!("actor `{template}` instance {actor}")));
                }
            }
            Err(_) => keep_cause(&mut first_err, anyhow!("actor `{template}` instance {actor} panicked")),
        }
    }
    let (lead, elapsed) = (began.saturating_duration_since(t0), began.elapsed());
    drop(rings);
    let counters = sampler.finish();
    if let Some(e) = first_err {
        sh.coord.stop(&format!("{e:#}"));
        return Err(e);
    }
    assemble(model.ast, sh, counts, rank_record, lead, elapsed, counters, None, None)
}

/// The host's report once every actor has ended.
#[allow(clippy::too_many_arguments)]
fn assemble(ast: &Ast, sh: Arc<Shared>, counts: Vec<(&'static str, i64)>, rank_record: RankRecord, lead: Duration, elapsed: Duration, counters: HostCounters, uring: Option<UringReport>, aio: Option<AioReport>) -> Result<Report> {
    if sh.aborted.load(Ordering::Relaxed) {
        bail!("run aborted: {}", sh.coord.abort_reason().unwrap_or_else(|| "an actor failed".into()));
    }
    if let Some(w) = &sh.series {
        let mut w = w.lock().unwrap();
        w.flush().and_then(|_| crate::saved::close(w.get_ref().try_clone()?)).context("--series")?;
    }
    let mut stats = std::mem::take(&mut *sh.stats.lock().unwrap());
    // a `count` that never fired is 0 and a measured group with nothing judged has no instance,
    // each said rather than left out (RC3)
    if !stats.stopped {
        for n in ast.count_names() {
            stats.tally.counts.entry(n).or_default();
        }
    }
    for n in ast.span_names() {
        stats.spans.entry(n).or_default();
    }
    // contract 0.41: this host's instants and phase marks kept under its rank, for rank 0 to put
    // on its own clock once the hosts' reports are merged
    for e in stats.emits.values_mut() {
        e.seal(sh.opts.rank);
    }
    for p in stats.phases.values_mut() {
        p.marks.seal(sh.opts.rank);
    }
    let release = sh.coord.release_latency();
    let mut actors = std::mem::take(&mut *sh.actors.lock().unwrap());
    actors.sort_by(|a, b| a.template.cmp(&b.template).then(a.actor.cmp(&b.actor)));
    Ok(Report {
        elapsed,
        lead,
        // an event loop's threads all live to the end
        threads_peak: if sh.opts.event_loop() { stats.threads } else { sh.live.1.load(Ordering::Relaxed) },
        stats,
        templates: counts.iter().map(|(n, c)| (n.to_string(), *c)).collect(),
        ranks: vec![rank_record],
        actors,
        departure_releases: sh.coord.departure_releases(),
        barrier_early: release.as_ref().map_or(0, |r| r.1),
        barrier_release: release.map(|r| r.0),
        counters,
        uring,
        aio,
        mmap: sh.opts.backend.mmap().then(|| {
            let m = &sh.mmap_stats;
            MmapReport {
                mode: sh.opts.mmap,
                consume: sh.opts.mmap_consume,
                touched_pages: m.touched_pages.load(Ordering::Relaxed),
                maps: m.maps.load(Ordering::Relaxed),
                mapped_bytes: m.mapped_bytes.load(Ordering::Relaxed),
                advised: m.advised.load(Ordering::Relaxed),
                copied_bytes: m.copied_bytes.load(Ordering::Relaxed),
                fstat_calls: m.sized.load(Ordering::Relaxed),
            }
        }),
        cold: Vec::new(),
        host: sh.host.clone(),
        time_scale: sh.opts.time_scale,
        object: sh.opts.endpoints.any_object().then(|| ObjectReport { retries: crate::object::retries() }),
        clocks: Default::default(),
    })
}

// ---------------------------------------------------------------- report

/// The host counters (`counters`): one line for the process, one for the mount, and for an
/// NFS mount the RPCs by procedure with the mean round trip.
fn write_counters(out: &mut impl Write, c: &HostCounters) -> std::io::Result<()> {
    writeln!(
        out,
        "host: tasks peak {}  open files peak {}  io-wq workers peak {}{}  cpu user {} sys {}{}  maxrss {}  faults minor {} major {}",
        c.tasks_peak,
        c.open_files_peak,
        c.iowq_workers_peak,
        if c.sqpoll_threads > 0 { format!("  sqpoll threads {}", c.sqpoll_threads) } else { String::new() },
        human_ns(c.cpu_user_ns as i128),
        human_ns(c.cpu_sys_ns as i128),
        // the coordinator threads' share (A4), on a run of several hosts
        if c.coord_cpu_ns > 0 { format!(" (coordinator {})", us(c.coord_cpu_ns)) } else { String::new() },
        human_bytes(c.maxrss_bytes),
        c.minor_faults,
        c.major_faults
    )?;
    let Some(m) = &c.mount else { return Ok(()) };
    write!(out, "mount {} ({}, {})", m.mount_point, m.fstype, m.device)?;
    let mut opts = m.opts.as_ref().map(|o| format!("mount opts {o}\n")).unwrap_or_default();
    if !m.read_ahead_kb.is_empty() {
        let v: Vec<String> = m.read_ahead_kb.iter().map(|k| k.to_string()).collect();
        opts.push_str(&format!("mount read_ahead_kb {}\n", v.join(",")));
    }
    let Some(n) = &m.nfs else { return write!(out, "\n{opts}") };
    // the client counts buffered bytes as returned and O_DIRECT bytes as requested
    writeln!(
        out,
        ": server read {} wrote {}; buffered read {} wrote {}; O_DIRECT requested read {} wrote {}",
        human_bytes(n.server_read_bytes),
        human_bytes(n.server_write_bytes),
        human_bytes(n.normal_read_bytes),
        human_bytes(n.normal_write_bytes),
        human_bytes(n.direct_read_bytes),
        human_bytes(n.direct_write_bytes)
    )?;
    write!(out, "{opts}")?;
    let mut ops: Vec<_> = n.ops.iter().collect();
    ops.sort_by(|a, b| b.1.ops.cmp(&a.1.ops).then(a.0.cmp(b.0)));
    let total: u64 = ops.iter().map(|(_, o)| o.ops).sum();
    let cells: Vec<String> = ops
        .iter()
        .map(|(k, o)| {
            let mut cell = format!("{k}={}", o.ops);
            if o.ops > 0 {
                cell.push_str(&format!(" ({} rtt", us(o.rtt_ms * 1_000_000 / o.ops)));
                if o.timeouts > 0 || o.errors > 0 || o.transmissions != o.ops {
                    cell.push_str(&format!(", {} sent, {} timeouts, {} errors", o.transmissions, o.timeouts, o.errors));
                }
                cell.push(')');
            }
            cell
        })
        .collect();
    writeln!(out, "rpcs {total}: {}", cells.join("  "))?;
    writeln!(out, "  (the mount's counters over the run, every process on this host included)")
}

fn us(ns: u64) -> String {
    if ns >= 1_000_000_000 {
        format!("{:.2}s", ns as f64 / 1e9)
    } else if ns >= 1_000_000 {
        format!("{:.1}ms", ns as f64 / 1e6)
    } else if ns >= 1_000 {
        format!("{:.0}µs", ns as f64 / 1e3)
    } else {
        format!("{ns}ns")
    }
}

/// A run's spans and a timeline's lag (brief item 72 (7) step 5): each span name's D, from its
/// launch to its last op's completion (outside a timeline, contract 0.24, the elapsed time of its
/// body), and the final L of the body lanes that issued ops.
fn write_timeline(out: &mut impl Write, s: &Stats) -> std::io::Result<()> {
    let t = |ns: i64| us(ns.max(0) as u64);
    if !s.spans.is_empty() {
        writeln!(out, "measured groups (D: sum/p50/p90/p99/max; the worst {}-minute window's p99 by start, planned in a timeline, the run's clock outside one; in a timeline, what each took past its D on the demand clock, and the host's lateness's share of D):", crate::exec::WINDOW_NS / 60_000_000_000)?;
        for (name, ds) in &s.spans {
            if ds.is_empty() {
                writeln!(out, "  {name:<10} no instance judged   n=0")?;
                continue;
            }
            let m = crate::exec::summarize(ds);
            let added = match m.added_max {
                Some(x) => format!("   added p50 {} p99 {} max {}   late {:.2}%", t(m.added_p50), t(m.added_p99), t(x), 100.0 * m.late_share),
                None => String::new(),
            };
            // the p99's 95 % upper bound, where there are enough instances to give one
            let mut d: Vec<i64> = ds.iter().map(|x| x.1).collect();
            d.sort_unstable();
            let b = crate::case::bound_of(&d, 99, 95);
            let bound = if b.is_finite() { format!("   p99 bound (95 %) {}", t(b as i64)) } else { String::new() };
            let added = bound + &added;
            writeln!(out, "  {:<10} {:>9} {:>9} {:>9} {:>9} {:>9}   window p99 {} of {} window(s)   n={}{added}", name, t(m.sum), t(m.p50), t(m.p90), t(m.p99), t(m.max), t(m.window_p99), m.windows.len(), m.count)?;
            if let Some((n, sum, p50, p99, max)) = s.waited.get(name).and_then(|w| crate::exec::summarize_waited(w)) {
                writeln!(out, "  {:<10} the host's time in its waits for file workers, reported and not judged: p50 {} p99 {} max {}   {:.2}% of D   n={n}", "", t(p50), t(p99), t(max), 100.0 * sum as f64 / m.sum.max(1) as f64)?;
            }
        }
    }
    // the walk's tallies are taken as it ends: of a run that stopped, or of the hosts whose part
    // did not, they are no run's
    let none = crate::vm::Tally::default();
    let tally = if s.stopped { &none } else { &s.tally };
    if s.stopped {
        writeln!(out, "not known of a run that stopped: its counts, demand, recompute time, and caches' fill")?;
    }
    for (name, c) in &tally.counts {
        writeln!(out, "count {name}: {} from time zero, {} in the judged window", c.total, c.judged)?;
    }
    for (name, n) in &tally.open {
        writeln!(out, "measured group {name}: {n} judged instance(s) nothing closed (left open by the cut), not counted")?;
    }
    if tally.recomputes > 0 {
        writeln!(out, "recompute: {} compute(s) with a recompute part, {} in all", tally.recomputes, us(tally.recompute_ns.max(0) as u64))?;
    }
    for (when, fills) in [("at W, the measured window's start", &tally.at_w), ("at the end", &tally.at_end)] {
        if fills.is_empty() {
            continue;
        }
        let row: Vec<String> = fills
            .iter()
            .map(|(k, f)| {
                let used = if f.bytes { crate::dryrun::human_bytes(f.used.max(0) as u64) } else { format!("{}", f.used) };
                let cap = match f.capacity {
                    Some(c) if f.bytes => format!(" of {}", crate::dryrun::human_bytes(c.max(0) as u64)),
                    Some(c) => format!(" of {c}"),
                    None => String::new(),
                };
                // a cache that is counted is counted in its entries, each a key: a block of G1's, a chunk
                if !f.bytes && f.used == f.entries as i64 { format!("{k} {used}{cap} entries") } else { format!("{k} {used}{cap} ({} entries)", f.entries) }
            })
            .collect();
        writeln!(out, "caches {when}: {}", row.join(", "))?;
    }
    if s.lateness.count > 0 {
        writeln!(out, "timeline edge waits (an op waiting on another lane's op on its path): {} ops, {} in all", s.edge_waits, us(s.edge_wait_ns.max(0) as u64))?;
    }
    if let Some(p) = &s.series {
        writeln!(
            out,
            "timeline series: {} s of run time; peaks: read {}/s at {} s, written {}/s at {} s, {} ops/s at {} s, {} live lanes at {} s, eviction backlog {} ops at {} s",
            p.seconds,
            human_bytes(p.read_bytes.1.max(0) as u64),
            p.read_bytes.0,
            human_bytes(p.write_bytes.1.max(0) as u64),
            p.write_bytes.0,
            p.ops.1,
            p.ops.0,
            p.live_lanes.1,
            p.live_lanes.0,
            p.evict_queued.1,
            p.evict_queued.0
        )?;
    }
    if s.lateness.count > 0 {
        let h = &s.lateness;
        writeln!(out, "timeline lateness (an op's hand-over less its ready, the host's, without the making of writes' bytes; its p99 is held to {} ms unless the timeline has a window): p50 {}  p99 {}  max {}  n={}", crate::exec::LATENESS_P99_MAX_NS / 1_000_000, us(h.quantile(0.5)), us(h.quantile(0.99)), us(h.max), h.count)?;
        let h = &s.fill_each;
        if h.count > 0 {
            writeln!(out, "making the writes' bytes (the host's too, in no op's latency; in a measured group's late share, held to no limit): p50 {}  p99 {}  max {}  n={}", us(h.quantile(0.5)), us(h.quantile(0.99)), us(h.max), h.count)?;
        }
    }
    for (name, r) in &s.staging {
        writeln!(
            out,
            "timeline staging `{name}`: peak {} of {}, backlog peak {} writes ({}), {} would-be drop(s)",
            human_bytes(r.peak.max(0) as u64),
            human_bytes(r.capacity.max(0) as u64),
            r.backlog_peak,
            human_bytes(r.backlog_bytes_peak.max(0) as u64),
            r.drops.len()
        )?;
    }
    if !s.evictions.is_empty() {
        let e = crate::exec::summarize_evictions(&s.evictions);
        writeln!(
            out,
            "timeline evictions: {} batch(es), duration p50 {}  p99 {}  max {}; {} past the next batch's planned start, overage max {}, sum {}",
            e.batches,
            t(e.p50),
            t(e.p99),
            t(e.max),
            e.late,
            t(e.late_max),
            t(e.late_sum)
        )?;
    }
    if !s.lane_lag.is_empty() {
        let mut l = s.lane_lag.clone();
        l.sort_unstable();
        writeln!(out, "timeline lag (final L of {} lanes): p50 {}  p99 {}  max {}", l.len(), t(crate::exec::quantile(&l, 0.5)), t(crate::exec::quantile(&l, 0.99)), t(*l.last().unwrap()))?;
    } else if s.lateness.count > 0 && s.unlagged_lanes == 0 {
        writeln!(out, "timeline lag (final L of 0 lanes): no session lane issued an op; worker and eviction lanes' lateness is their backlog and overage")?;
    }
    if s.unlagged_lanes > 0 {
        writeln!(out, "timeline lag: not measured for {} lane(s) of `order: \"run\"`: their plan holds the run's waits, which are in each measured group's D and added latency", s.unlagged_lanes)?;
    }
    Ok(())
}

pub fn write_report(out: &mut impl Write, r: &Report) -> std::io::Result<()> {
    let s = &r.stats;
    let secs = r.elapsed.as_secs_f64().max(1e-9);
    let at_once = if r.threads_peak != s.threads { format!(" (at most {} at once)", r.threads_peak) } else { String::new() };
    writeln!(out, "elapsed {:.3} s  threads {}{at_once}", secs, s.threads)?;
    if let Some(u) = &r.uring {
        writeln!(out, "io_uring: {}", u.describe())?;
    }
    if let Some(a) = &r.aio {
        writeln!(out, "libaio: {}", a.describe())?;
    }
    if let Some(m) = &r.mmap {
        writeln!(out, "mmap: {}", m.describe())?;
    }
    for c in &r.cold {
        crate::cold::write(out, c)?;
    }
    writeln!(
        out,
        "ops {}  read {}  written {}  ({:.0} ops/s, {}/s read, {}/s written)",
        s.ops,
        human_bytes(s.bytes_read),
        human_bytes(s.bytes_written),
        s.ops as f64 / secs,
        human_bytes((s.bytes_read as f64 / secs) as u64),
        human_bytes((s.bytes_written as f64 / secs) as u64)
    )?;
    let counts: Vec<String> = OpKind::ALL.iter().filter_map(|k| s.counts.get(k).map(|n| format!("{}={}", k.name(), n))).collect();
    writeln!(out, "by kind: {}", counts.join(" "))?;
    write_timeline(out, s)?;
    writeln!(out, "latency (mean/p50/p99/max; a percentile here, of a step, a stall, or a lateness is its bucket's lower edge, at most a fifth under the true one):")?;
    for k in OpKind::ALL {
        if let Some(h) = s.lat.get(&k) {
            writeln!(out, "  {:<10} {:>9} {:>9} {:>9} {:>9}   n={}", k.name(), us(h.mean()), us(h.quantile(0.5)), us(h.quantile(0.99)), us(h.max), h.count)?;
        }
    }
    let mut phases: Vec<_> = s.phases.iter().collect();
    phases.sort_by(|a, b| b.1.ops.cmp(&a.1.ops).then(a.0.cmp(b.0)));
    let marked = emitted(r);
    for (name, p) in phases {
        // contract 0.41: a phase's wall time, its first op issued to its last completed over
        // every instance, on rank 0's clock
        let mut wall = marked.get(&format!("phase.{name}.wall_s")).map(|w| format!(" wall={w:.6} s")).unwrap_or_default();
        // its instances' thread time while in it, user + system (A4)
        if let (Some(u), Some(s)) = (p.cpu_user_ns, p.cpu_sys_ns) {
            wall.push_str(&format!(" cpu={:.3}+{:.3} s", u as f64 / 1e9, s as f64 / 1e9));
        }
        writeln!(out, "phase {:<16} ops={:<10} read={:<12} written={:<12} io-time={}{wall}", name, p.ops, human_bytes(p.bytes_read), human_bytes(p.bytes_written), human_ns(p.io_ns as i128))?;
    }
    for (name, v) in marked.iter().filter(|(n, _)| n.starts_with("emit.")) {
        writeln!(out, "result.{name} = {v}")?;
    }
    for (name, c) in &s.hooks {
        writeln!(out, "hook {name} calls={} time={}", c.calls, human_ns(c.ns as i128))?;
    }
    writeln!(
        out,
        "compute {}  io-time {}  barriers {} (waited {})  takes {}  puts {}  expected-errors {}",
        human_ns(s.compute_ns as i128),
        human_ns(s.io_ns as i128),
        s.barriers,
        human_ns(s.barrier_wait_ns as i128),
        s.takes,
        s.puts,
        s.expected_errors
    )?;
    // the bytes aeiou made for writes' buffers (the payload generated, a content copied): CPU the
    // application spends on none of them, outside every op's time (A4)
    writeln!(
        out,
        "write buffers made: {} in {}{}",
        human_bytes(s.fill_bytes),
        human_ns(s.fill_ns as i128),
        if s.fill_ns > 0 { format!(" ({:.2} GB/s a thread)", s.fill_bytes as f64 / s.fill_ns as f64) } else { String::new() }
    )?;
    write_counters(out, &r.counters)?;
    if let Some(h) = &r.barrier_release {
        // A4: what carrying a barrier across hosts costs, rank 0's sending of a release to a
        // host's receipt, on rank 0's clock
        writeln!(out, "barrier releases {}: p50 {}  p99 {}  max {} (rank 0's send to a host's receipt){}", h.count, us(h.quantile(0.5)), us(h.quantile(0.99)), us(h.max),
            if r.barrier_early > 0 { format!("; {} came out under 0, by the clocks' error, and are taken as 0", r.barrier_early) } else { String::new() })?;
    }
    if let Some(line) = r.clocks.line() {
        writeln!(out, "{line}")?;
    }
    if let Some(o) = &r.object {
        let n = o.total();
        writeln!(out, "object retries {n}{}", if n > 0 { format!("  ({})", o.causes()) } else { String::new() })?;
    }
    for w in doubts(r) {
        writeln!(out, "WARNING: {w}")?;
    }
    // takes: per-step stall and busy fraction, bucketed by take ordinal
    let with_takes: Vec<&ActorRecord> = r.actors.iter().filter(|a| !a.takes.is_empty()).collect();
    if !with_takes.is_empty() {
        let n = with_takes.iter().map(|a| a.takes.len()).max().unwrap_or(0);
        let buckets = n.min(10).max(1);
        let per = (n + buckets - 1) / buckets;
        let total_stall: u64 = with_takes.iter().flat_map(|a| a.takes.iter().map(|t| t.stall_ns)).sum();
        let total_compute: u64 = with_takes.iter().flat_map(|a| a.takes.iter().map(|t| t.compute_ns)).sum();
        let total_takes: u64 = with_takes.iter().map(|a| a.takes.len() as u64).sum();
        writeln!(
            out,
            "takes: {} per instance over {} instance(s); stall/take mean {}; busy {:.3} (compute × time-scale / (compute × time-scale + stall))",
            n,
            with_takes.len(),
            us(if total_takes > 0 { total_stall / total_takes } else { 0 }),
            crate::report::busy(total_compute, total_stall, r.time_scale)
        )?;
        writeln!(out, "  {:<12} {:>10} {:>10} {:>10} {:>8}", "steps", "stall/take", "p99", "max", "busy")?;
        for b in 0..buckets {
            let lo = b * per;
            let hi = ((b + 1) * per).min(n);
            if lo >= hi {
                break;
            }
            let mut h = LatHist::default();
            let mut compute = 0u64;
            for a in &with_takes {
                for t in a.takes.iter().take(hi).skip(lo) {
                    h.add(t.stall_ns);
                    compute += t.compute_ns;
                }
            }
            let busy = crate::report::busy(compute, h.sum, r.time_scale);
            writeln!(out, "  {:<12} {:>10} {:>10} {:>10} {:>8.3}", format!("{lo}..{hi}"), us(h.mean()), us(h.quantile(0.99)), us(h.max), busy)?;
        }
    }
    // step times (DESIGN_REVIEW §3.78 point 15): every step's compute and delay, and where the
    // slowest delays were
    let st = &s.steps;
    if st.compute.count > 0 {
        let q = |h: &LatHist| format!("p50 {} p99 {} max {}", us(h.quantile(0.5)), us(h.quantile(0.99)), us(h.max));
        writeln!(out, "step compute ({} steps): {}", st.compute.count, q(&st.compute))?;
        if st.delay.count > 0 {
            writeln!(out, "step delay ({} steps): {}", st.delay.count, q(&st.delay))?;
            let slow: Vec<String> = st.slowest.iter().map(|(ns, t, a, k)| format!("{} {t}#{a} step {k}", us(*ns))).collect();
            writeln!(out, "  slowest delays: {}", slow.join(", "))?;
        }
    }
    writeln!(out, "fingerprint {:016x}", s.fingerprint)?;
    if s.demands > 0 && !s.stopped {
        writeln!(out, "demand {:016x} ({} statements)", s.demand, s.demands)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- the `trace` node

/// The open table of one `trace` instance (`trace.rs`): one slot per open id, filled by the
/// lane that executes the `open`, read by every lane that uses it. The only waits a trace
/// run has: a use waits for its open; the last close of an id waits for its uses, all of them
/// earlier in the file. Where some are later (`OpenInfo::after`) no close waits, and the last
/// use closes.
pub(crate) struct OpenTable {
    slots: Mutex<Vec<Slot>>,
}

struct Slot {
    fd: Option<Arc<OpenFile>>,
    /// Set when the open failed in this run (its uses, if any, cannot proceed).
    failed: bool,
    uses_left: usize,
    closes_left: usize,
    /// Uses come after the last close line (`OpenInfo::after`).
    after: bool,
    /// The lanes waiting on it, and what wakes them: its uses when it is published, its last
    /// close when no use is left. An op nobody waits for wakes no one (RC4: a wake was a system
    /// call an op, and woke every lane waiting on the trace).
    waiting: usize,
    cv: Option<Arc<Condvar>>,
}

impl Slot {
    fn wake(&self) {
        if let Some(cv) = self.cv.as_ref().filter(|_| self.waiting > 0) {
            crate::waits::woke(self.waiting);
            cv.notify_all();
        }
    }
}

impl OpenTable {
    fn new(tf: &crate::trace::TraceFile) -> Self {
        let slots = tf.opens.iter().map(|o| Slot { fd: None, failed: false, uses_left: o.uses, closes_left: o.closes, after: o.after > 0, waiting: 0, cv: None }).collect();
        OpenTable { slots: Mutex::new(slots) }
    }

    /// Wait on open `oid` until it changes, for 50 ms at most: an abort wakes nobody.
    fn wait<'s>(&'s self, mut s: std::sync::MutexGuard<'s, Vec<Slot>>, oid: usize) -> std::sync::MutexGuard<'s, Vec<Slot>> {
        s[oid].waiting += 1;
        let cv = s[oid].cv.get_or_insert_with(Default::default).clone();
        s = cv.wait_timeout(s, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
        s[oid].waiting -= 1;
        s
    }

    fn publish(&self, oid: usize, fd: Option<Arc<OpenFile>>) {
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        s[oid].failed = fd.is_none();
        s[oid].fd = fd;
        s[oid].wake();
    }

    /// Wait for open `oid` to be published; `Err` when it failed or the run was aborted.
    fn acquire(&self, oid: usize, path: &str, aborted: &AtomicBool) -> Result<Arc<OpenFile>> {
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(fd) = &s[oid].fd {
                return Ok(fd.clone());
            }
            if s[oid].failed {
                bail!("open #{oid} of {path} {OPEN_FAILED}");
            }
            if aborted.load(Ordering::Relaxed) {
                bail!("run aborted while waiting for open #{oid} of {path}");
            }
            s = self.wait(s, oid);
        }
    }

    /// A use of `oid` has completed: the last, where the last close line came before it in the
    /// file, closes the descriptor, in no op's time (the trace shows no close there), its error
    /// the run's.
    fn release(&self, oid: usize, path: &str) -> Result<()> {
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let o = &mut s[oid];
        o.uses_left = o.uses_left.saturating_sub(1);
        let fd = if o.after && o.uses_left == 0 && o.closes_left == 0 { o.fd.take() } else { None };
        if o.uses_left == 0 {
            o.wake();
        }
        drop(s);
        fd.map_or(Ok(()), crate::backend::close).map_err(|e| anyhow!("closing open #{oid} of {path} after its last use: {e}"))
    }

    /// One close line of `oid`: the descriptor closes with the last of them, after every
    /// use has completed. Returns the reference to drop (the close itself) when this is it.
    fn close(&self, oid: usize, path: &str, aborted: &AtomicBool) -> Result<Option<Arc<OpenFile>>> {
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        s[oid].closes_left = s[oid].closes_left.saturating_sub(1);
        if s[oid].closes_left > 0 {
            return Ok(None);
        }
        loop {
            if s[oid].uses_left == 0 && (s[oid].fd.is_some() || s[oid].failed) {
                return Ok(s[oid].fd.take());
            }
            if s[oid].after {
                return Ok(None);
            }
            if aborted.load(Ordering::Relaxed) {
                bail!("run aborted while waiting to close #{oid} of {path}");
            }
            s = self.wait(s, oid);
        }
    }
}

/// Path order of one `trace` instance (`trace.rs`, module doc): what of each path the trace
/// changes has completed, and the lanes parked for more of it, each with a condition variable of
/// its own (`waits.rs`).
pub(crate) struct PathOrder {
    state: Mutex<(crate::waits::Counts, crate::waits::Waits<Arc<Condvar>>)>,
}

impl PathOrder {
    fn new(tf: &crate::trace::TraceFile) -> Self {
        PathOrder { state: Mutex::new((crate::waits::Counts::new(tf.changed.len()), Default::default())) }
    }

    fn wait(&self, d: &crate::trace::Dep, path: &str, aborted: &AtomicBool) -> Result<()> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut parked: Option<Arc<Condvar>> = None;
        while let Some(on) = s.0.unmet(d) {
            if aborted.load(Ordering::Relaxed) {
                bail!("run aborted while waiting for earlier ops on {path}");
            }
            // parked once, until its event takes it out; an abort wakes nobody, so it looks
            // every 50 ms
            let cv = parked.get_or_insert_with(|| {
                let cv = Arc::new(Condvar::new());
                s.1.park(on, cv.clone());
                cv
            }).clone();
            s = cv.wait_timeout(s, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
        }
        Ok(())
    }

    fn complete(&self, d: &crate::trace::Dep) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (counts, waits) = &mut *s;
        for on in counts.complete(d) {
            waits.take(on).iter().for_each(|cv| cv.notify_one());
        }
    }
}

/// The two tables of a `trace` instance.
pub(crate) struct TraceTables {
    opens: OpenTable,
    paths: PathOrder,
}

impl TraceTables {
    /// Path order before op `g`: wait for what it depends on.
    fn before(&self, tf: &crate::trace::TraceFile, g: usize, path: &str, aborted: &AtomicBool) -> Result<()> {
        tf.deps(g).iter().try_for_each(|d| self.paths.wait(d, path, aborted))
    }

    fn after(&self, tf: &crate::trace::TraceFile, g: usize) {
        tf.deps(g).iter().for_each(|d| self.paths.complete(d));
    }
}

impl Runner {
    /// One op of a lane: the open table in place of the VM's handles, `issue_blocking` for
    /// the call itself (so `O_DIRECT` rounding, the payload, and the bookkeeping are the
    /// run's), `settle` for the check and the record.
    fn trace_op(&mut self, tf: &crate::trace::TraceFile, g: usize, op: &crate::trace::LineOp, tables: &TraceTables, ctx: &OpCtx, pos: &mut HashMap<usize, i64>) -> Result<()> {
        if self.sh.aborted.load(Ordering::Relaxed) {
            bail!("run aborted: {}", self.sh.coord.abort_reason().unwrap_or_else(|| "another actor failed".into()));
        }
        let b = tf.build(op, |fd| pos.get(&fd).copied().unwrap_or(0));
        if let (Some(fd), Some(p)) = (b.oid, b.pos_after) {
            pos.insert(fd, p);
        }
        let o = &b.op;
        self.a.check_align(&self.sh, o)?;
        self.a.enter(ctx.phase);
        let key: Arc<str> = Arc::from(o.path);
        let table = &tables.opens;
        tables.before(tf, g, o.path, &self.sh.aborted)?;
        let r = self.trace_issue(&b, table, ctx, &key);
        tables.after(tf, g);
        r
    }

    fn trace_issue(&mut self, b: &crate::trace::Built, table: &OpenTable, ctx: &OpCtx, key: &Arc<str>) -> Result<()> {
        let (o, b_oid) = (&b.op, b.oid);
        match o.kind {
            OpKind::Open => {
                let oid = b_oid.expect("an open has its id");
                let (r, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, o);
                // the descriptor belongs to the table, not to this lane's own files
                table.publish(oid, self.a.fds.own.remove(key));
                self.a.settle_line(o, b.mapped, ctx, r, ns)
            }
            OpKind::Close => {
                let oid = b_oid.expect("a close has its id");
                let last = table.close(oid, o.path, &self.sh.aborted)?;
                // an object's close sends it (`object.rs`: the upload, one PUT or the last part
                // and the completion), so it is issued as every use is, lent under its path;
                // dropped, the upload was discarded and the namespace manifest listed an
                // object the store never got (RC1 review)
                if let Some(f) = last.as_ref().filter(|f| f.as_object().is_some()) {
                    self.a.fds.own.insert(key.clone(), f.clone());
                    drop(last);
                    let (r, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, o);
                    self.a.fds.own.remove(key);
                    return self.a.settle_line(o, b.mapped, ctx, r, ns);
                }
                let t = Instant::now();
                let r = last.map_or(Ok(()), crate::backend::close).map(|_| 0);
                let ns = t.elapsed().as_nanos() as u64;
                self.a.settle_line(o, b.mapped, ctx, r, ns)
            }
            _ => match b_oid {
                Some(oid) => {
                    let fd = table.acquire(oid, o.path, &self.sh.aborted)?;
                    b.undirect(&fd, self.sh.opts.backend.direct())?;
                    self.a.fds.own.insert(key.clone(), fd);
                    let (r, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, o);
                    self.a.fds.own.remove(key);
                    table.release(oid, o.path)?;
                    self.a.settle_line(o, b.mapped, ctx, r, ns)
                }
                None => {
                    let (r, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, o);
                    self.a.settle_line(o, b.mapped, ctx, r, ns)
                }
            },
        }
    }

    /// A `submit` group: its members issued at once, one thread each (what the application's
    /// `io_submit` did), reaped before the lane goes on; settled in order afterwards.
    fn trace_group(&mut self, tf: &crate::trace::TraceFile, g0: usize, ops: &[crate::trace::LineOp], tables: &TraceTables, ctx: &OpCtx, pos: &mut HashMap<usize, i64>) -> Result<()> {
        self.a.enter(ctx.phase);
        let table = &tables.opens;
        let built: Vec<crate::trace::Built> = ops.iter().map(|op| tf.build(op, |fd| pos.get(&fd).copied().unwrap_or(0))).collect();
        for b in &built {
            self.a.check_align(&self.sh, &b.op)?;
        }
        self.a.st.threads += built.len() as u64;
        let sh = self.sh.clone();
        let (template, actor) = (self.a.template, self.a.actor);
        let results: Vec<Result<(std::io::Result<i64>, u64, Stats)>> = std::thread::scope(|s| {
            let handles: Vec<_> = built
                .iter()
                .enumerate()
                .map(|(j, b)| {
                    let sh = sh.clone();
                    let member = move |sh: &Arc<Shared>| -> Result<(std::io::Result<i64>, u64, Stats)> {
                        let _live = Live::new(sh);
                        let mut be = sh.backend();
                        let mut a = ActorState::new(sh, template, actor, false, None, 0);
                        let (mut rbuf, mut wbuf) = (Ring::new(ALIGN), Ring::new(ALIGN));
                        let o = &b.op;
                        let Some(oid) = b.oid else { return Ok((Err(std::io::Error::from_raw_os_error(libc::EINVAL)), 0, Stats::default())) };
                        tables.before(tf, g0 + j, o.path, &sh.aborted)?;
                        let fd = table.acquire(oid, o.path, &sh.aborted)?;
                        b.undirect(&fd, sh.opts.backend.direct())?;
                        a.fds.own.insert(Arc::from(o.path), fd);
                        a.enter(ctx.phase);
                        let (r, ns) = issue_timed(&mut *be, sh, &mut a, &mut rbuf, &mut wbuf, o);
                        a.leave_phase();
                        a.fds.own.remove(o.path);
                        let released = table.release(oid, o.path);
                        tables.after(tf, g0 + j);
                        released?;
                        // the bytes it made and its thread's time are the lane's (RC4)
                        Ok((r, ns, std::mem::take(&mut a.st)))
                    };
                    let started = std::thread::Builder::new().spawn_scoped(s, move || {
                        // its error, or its panic, ends the run now: the lane joins every member
                        // first, and one of them may wait for what this one leaves undone
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| member(&sh))).unwrap_or_else(|p| Err(panicked(p)));
                        if r.is_err() {
                            sh.aborted.store(true, Ordering::Relaxed);
                        }
                        r
                    });
                    started.map_err(|e| no_thread(&self.sh, &format!("member {j} of a `submit`"), e))
                })
                .collect();
            handles.into_iter().map(|h| h.and_then(|h| h.join().unwrap_or_else(|p| Err(panicked(p))))).collect()
        });
        // a member that gave up waiting is not the cause of another's error, nor of the run's
        let mut cause = None;
        for (b, r) in built.iter().zip(results) {
            if let Err(e) = r.and_then(|(r, ns, st)| {
                self.a.st.merge(&st);
                self.a.settle_line(&b.op, b.mapped, ctx, r, ns)
            }) {
                keep_cause(&mut cause, e);
            }
        }
        cause.map_or(Ok(()), Err)
    }

    /// One lane of a `trace`: its lines in order, the gap before each as `compute`.
    fn trace_lane(&mut self, tf: &crate::trace::TraceFile, lane: usize, tables: &TraceTables, base: &crate::trace::OwnedCtx) -> Result<()> {
        let n = base.indices.len();
        let mut idx = base.indices.clone();
        idx.extend_from_slice(&[lane as i64, 0]);
        let mut pos: HashMap<usize, i64> = HashMap::new();
        let (mut begun, mut end) = (false, 0i64);
        for (ord, &i) in tf.lanes[lane].iter().enumerate() {
            let line = &tf.lines[i];
            let gap = if begun { line.t - end } else { line.t };
            begun = true;
            end = line.t + line.dur;
            idx[n + 1] = ord as i64;
            let ctx = base.ctx(&idx);
            self.control(Control::Compute { ns: gap.max(0) }, &ctx)?;
            match &line.op {
                crate::trace::LineOp::Submit { ops } => self.trace_group(tf, line.g0, ops, tables, &ctx, &mut pos)?,
                op => self.trace_op(tf, line.g0, op, tables, &ctx, &mut pos)?,
            }
        }
        Ok(())
    }

    /// A `trace` node: one thread per lane, joined here; the lanes' statistics are this
    /// actor's, their created and removed paths the run's.
    fn trace_node(&mut self, tf: &Arc<crate::trace::TraceFile>, ctx: &OpCtx) -> Result<()> {
        let tables = TraceTables { opens: OpenTable::new(tf), paths: PathOrder::new(tf) };
        let base = crate::trace::OwnedCtx::of(ctx);
        let lanes = tf.lanes();
        if lanes == 0 {
            return Ok(());
        }
        self.a.st.threads += lanes as u64;
        let sh = self.sh.clone();
        let mut children: Vec<Runner> = (0..lanes)
            .map(|_| {
                let mut c = self.child();
                c.a.st.threads = 0; // counted above, as lanes
                c
            })
            .collect();
        let outcome: Vec<Result<()>> = std::thread::scope(|s| {
            let handles: Vec<_> = children
                .iter_mut()
                .enumerate()
                .map(|(lane, sink)| {
                    let (tf, tables, base, sh) = (tf.clone(), &tables, &base, sh.clone());
                    std::thread::Builder::new()
                        .name(format!("{}#{} trace lane {lane}", base.template, base.actor))
                        .spawn_scoped(s, move || {
                            // a panic is this lane's error, so the lanes waiting on it stop
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.trace_lane(&tf, lane, tables, base))).unwrap_or_else(|p| Err(panicked(p)));
                            if r.is_err() {
                                sh.aborted.store(true, Ordering::Relaxed);
                            }
                            sink.a.finish_shared(&sh);
                            r
                        })
                        .map_err(|e| no_thread(&self.sh, "its thread", e))
                })
                .collect();
            handles.into_iter().map(|h| h.and_then(|h| h.join().unwrap_or_else(|p| Err(panicked(p))))).collect()
        });
        // the cause before the lanes that only saw the abort
        let mut errs: Vec<(usize, anyhow::Error)> = Vec::new();
        for (lane, (r, mut sink)) in outcome.into_iter().zip(children).enumerate() {
            self.a.st.merge(&std::mem::take(&mut sink.a.st));
            if let Err(e) = r {
                errs.push((lane, e));
            }
        }
        let cause = errs.iter().position(|(_, e)| !echoes_abort(&format!("{e:#}"))).unwrap_or(0);
        match errs.into_iter().nth(cause) {
            Some((lane, e)) => Err(e.context(format!("trace `{}` lane {lane}", tf.name))),
            None => Ok(()),
        }
    }
}

/// How long before its first op is planned a timeline's lane takes a thread under a blocking
/// backend: time for a new thread to allocate and fault in its buffers (4 ms for the default two
/// of 8 MiB, measured 2026-11-14) before the op, so that is never in the lane's L.
pub(crate) const BIND_LEAD_NS: i64 = 250_000_000;

/// The buffers a timeline lane's thread allocates before its first op: a read's, a write's,
/// each only where the body has such an op that takes one.
fn lane_moves(body: &[crate::ast::Node], opts: &RunOpts) -> (bool, bool) {
    use crate::ast::{any_node, Node};
    let reads = !opts.touches() || opts.endpoints.any_object();
    (reads && any_node(body, &|n| matches!(n, Node::Read { .. })), any_node(body, &|n| matches!(n, Node::Write { .. })))
}

/// Their bytes a thread.
pub(crate) fn lane_buffer_bytes(body: &[crate::ast::Node], opts: &RunOpts) -> u64 {
    let (reads, writes) = lane_moves(body, opts);
    (reads as u64 + writes as u64) * opts.buffer_bytes as u64
}

/// The lane threads a timeline of run order keeps ready beyond those its lanes hold: its lanes
/// are known only as their first ops are due, with no lead to start a thread in.
pub(crate) const SPARE_LANES: usize = 4;

/// What a timeline's driver hands a lane thread (`Runner::timeline`).
enum LaneJob {
    /// A lane takes the thread, with the files the actor had open where the timeline began.
    Begin(Arc<FdTable>),
    Op(crate::plan::Record),
    /// Its lane ended: its files are checked and dropped, and the thread is free for another.
    End,
    Quit,
}

/// What a lane thread tells the driver: its buffers are ready, a record completed at `at`
/// after `ns` of its own latency, or
/// the error that ends the run.
/// An op's answer as a timeline of run order is fed it (contract 0.34): the error's name, `None`
/// when it succeeded. An error the op does not expect fails the run before it is fed.
pub(crate) fn answer_of(res: &std::io::Result<i64>) -> Option<Arc<str>> {
    res.as_ref().err().map(|e| Arc::from(crate::backend::errno_name(crate::object::errno_of(e).unwrap_or(0)).as_ref()))
}

enum LaneMsg {
    Ready,
    Done { seq: u64, at: Instant, ns: u64, answer: Option<Arc<str>> },
    Failed(anyhow::Error),
}

/// A thread an executor lane holds while it lives, under a blocking backend: its ops issued one
/// at a time, as the lane's task issues them on the event loops (`uring.rs`, `Prog::XLane`), on
/// an actor state of its own that a new lane starts afresh.
fn lane_thread(mut sink: Runner, (reads, writes): (bool, bool), jobs: mpsc::Receiver<LaneJob>, tx: mpsc::Sender<LaneMsg>) -> Stats {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // the buffers allocated and faulted in now, ahead of the lane's first op (a thread is
        // taken a horizon ahead of it), not by that op inside its lane's L and its span's D
        // (2 ms for the default 8 MiB each, measured 2026-11-14); none for a run aborted
        // meanwhile, whose lanes not yet begun would each fault theirs in first (RC3: 4.8 GiB and
        // 3 to 4 s after the signal, of 600 lanes)
        if sink.sh.aborted.load(Ordering::Relaxed) {
            let _ = tx.send(LaneMsg::Failed(sink.sh.abort_error()));
            return;
        }
        if let Err(e) = sink.rbuf.ensure(reads as usize).and_then(|_| sink.wbuf.ensure(writes as usize)) {
            let _ = tx.send(LaneMsg::Failed(anyhow!(e).context("a timeline lane's buffers")));
            return;
        }
        if tx.send(LaneMsg::Ready).is_err() {
            return;
        }
        while let Ok(job) = jobs.recv() {
            match job {
                LaneJob::Begin(fds) => sink.a.fds.inherited = Some(fds),
                LaneJob::Op(r) => {
                    let (mut at, mut took) = (Instant::now(), 0);
                    let mut answer = None;
                    let res = (|| {
                        if sink.sh.aborted.load(Ordering::Relaxed) {
                            return Err(sink.sh.abort_error());
                        }
                        let op = r.op();
                        sink.a.check_align(&sink.sh, &op)?;
                        sink.a.enter(r.ctx().phase);
                        let (res, ns) = issue_timed(&mut *sink.be, &sink.sh, &mut sink.a, &mut sink.rbuf, &mut sink.wbuf, &op);
                        (at, took) = (Instant::now(), ns);
                        answer = answer_of(&res);
                        sink.a.settle(&op, &r.ctx(), res, ns)
                    })();
                    let msg = match res {
                        Ok(()) => LaneMsg::Done { seq: r.seq, at, ns: took, answer },
                        Err(e) => LaneMsg::Failed(e.context(format!("{} {} on timeline lane {}", r.op().kind.name(), r.path, r.lane))),
                    };
                    if tx.send(msg).is_err() {
                        return;
                    }
                }
                LaneJob::End => {
                    let r = sink.a.unclosed();
                    sink.a.finish_shared(&sink.sh);
                    let st = std::mem::take(&mut sink.a.st);
                    sink.a = ActorState::new(&sink.sh, sink.a.template, sink.a.actor, false, None, 0);
                    sink.a.st = st;
                    if let Err(e) = r {
                        let _ = tx.send(LaneMsg::Failed(e));
                    }
                }
                LaneJob::Quit => return,
            }
        }
    }));
    if let Err(p) = r {
        sink.sh.aborted.store(true, Ordering::Relaxed);
        let _ = tx.send(LaneMsg::Failed(panicked(p).context("a timeline lane")));
    }
    sink.a.finish_shared(&sink.sh);
    std::mem::take(&mut sink.a.st)
}

impl Runner {
    /// An actor whose body is a timeline, under a blocking backend (brief item 72 (7) step 4,
    /// `DESIGN_REVIEW.md` §3.99, the note "The run side of timelines"): the planner pulled a
    /// horizon ahead of the wall clock, the executor (`exec.rs`) saying which records issue
    /// when, and each record issued on the thread its executor lane holds while it lives, so a
    /// blocking call holds its own lane alone. A lane takes a free thread, or a new one, at its
    /// first op and gives it back when it ends; the threads are the most lanes live at once.
    fn timeline(&mut self, model: &'static Model<'static>, template: &'static str, actor: i64, count: i64) -> Result<()> {
        let (tx, rx) = mpsc::channel::<LaneMsg>();
        let mut threads: Vec<(mpsc::Sender<LaneJob>, JoinHandle<Stats>)> = Vec::new();
        let mut ex = crate::exec::Exec::new();
        ex.configure(&self.sh.opts.timeline);
        let r = self.timeline_loop(model, template, actor, count, &tx, &rx, &mut threads, &mut ex);
        if r.is_ok() {
            self.a.st.add_timeline(&ex.finish());
        }
        if r.is_err() {
            self.sh.aborted.store(true, Ordering::Relaxed);
        }
        for (jobs, _) in &threads {
            let _ = jobs.send(LaneJob::Quit);
        }
        let mut r = r;
        for (_, h) in threads {
            match h.join() {
                Ok(st) => self.a.st.merge(&st),
                Err(_) => r = r.and(Err(anyhow!("a timeline lane panicked"))),
            }
        }
        // a lane's error that came after the driver stopped is the cause when the driver's was
        // only the abort it raised
        if let Err(e) = &r {
            if echoes_abort(&format!("{e:#}")) {
                if let Some(LaneMsg::Failed(c)) = rx.try_iter().find(|m| matches!(m, LaneMsg::Failed(c) if !echoes_abort(&format!("{c:#}")))) {
                    return Err(c);
                }
            }
        }
        r
    }

    /// Start a thread for a timeline's lanes; its place in `threads`.
    fn lane_spawn(&self, template: &'static str, actor: i64, moves: (bool, bool), lane_bytes: u64, tx: &mpsc::Sender<LaneMsg>, threads: &mut Vec<(mpsc::Sender<LaneJob>, JoinHandle<Stats>)>) -> Result<usize> {
        self.sh.lane_buffers.fetch_add(lane_bytes, Ordering::Relaxed);
        let (jobs, rx_jobs) = mpsc::channel();
        let sink = Runner::new(self.sh.clone(), self.inst.clone(), template, actor, false, None);
        let tx = tx.clone();
        let h = std::thread::Builder::new().name(format!("{template}#{actor} timeline lane")).spawn(move || lane_thread(sink, moves, rx_jobs, tx)).map_err(|e| no_thread(&self.sh, &format!("a timeline lane, this actor's thread {}", threads.len() + 1), e))?;
        threads.push((jobs, h));
        Ok(threads.len() - 1)
    }

    /// Keep `SPARE_LANES` threads ready, as far as the memory for their buffers goes; a new one
    /// goes behind the others in `free`, so the longest ready is taken first.
    #[allow(clippy::too_many_arguments)]
    fn spare_lanes(&self, template: &'static str, actor: i64, moves: (bool, bool), lane_bytes: u64, tx: &mpsc::Sender<LaneMsg>, threads: &mut Vec<(mpsc::Sender<LaneJob>, JoinHandle<Stats>)>, free: &mut Vec<usize>) -> Result<()> {
        while free.len() < SPARE_LANES && self.sh.memory.is_none_or(|m| self.sh.lane_buffers.load(Ordering::Relaxed) + lane_bytes <= m) {
            free.insert(0, self.lane_spawn(template, actor, moves, lane_bytes, tx, threads)?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn timeline_loop(&mut self, model: &'static Model<'static>, template: &'static str, actor: i64, count: i64, tx: &mpsc::Sender<LaneMsg>, rx: &mpsc::Receiver<LaneMsg>, threads: &mut Vec<(mpsc::Sender<LaneJob>, JoinHandle<Stats>)>, ex: &mut crate::exec::Exec) -> Result<()> {
        use crate::exec::{due_at, HORIZON_NS, RETIRE_FLOOR};
        use crate::plan::{Plan, Planned};
        let mut plan = Plan::new(model, template, actor, count);
        // a timeline of run order (contract 0.30) is fed each op's completion, and the clocks
        // fed are the run's log; any other is pulled a horizon ahead, as before
        plan.order_from_run();
        let mut feed = crate::order::Feed::new(self.sh.opts.timeline.order_log.as_deref(), model.ast, template, actor);
        let mut ahead: Option<Planned> = None;
        let mut keep = RETIRE_FLOOR;
        // each executor lane's thread, and the threads no lane holds
        let mut held: Vec<Option<usize>> = Vec::new();
        let mut free: Vec<usize> = Vec::new();
        // the lanes planned and not yet given a thread, by their first op's planned time
        let mut pending: BTreeSet<(i64, usize)> = BTreeSet::new();
        let mut seen: Vec<bool> = Vec::new();
        // planned time 0, once the threads of the lanes in the first horizon have their buffers
        let mut start: Option<Instant> = None;
        // what the actor had open where the timeline began, which every lane has (2026-12-30)
        let mut before: Option<Arc<FdTable>> = None;
        // at a certain failure (unless told to keep going): nothing more issues, what is in
        // flight completes
        let topts = self.sh.opts.timeline.clone();
        let body = &model.ast.actors[template].body;
        let fed = crate::ast::body_has_run_order(body);
        let (moves, lane_bytes) = (lane_moves(body, &self.sh.opts), lane_buffer_bytes(body, &self.sh.opts));
        let mut stopping = false;
        let label = format!("{template}#{actor}");
        loop {
            if self.sh.aborted.load(Ordering::Relaxed) {
                return Err(self.sh.abort_error());
            }
            let now = start.map_or(0, |t0| t0.elapsed().as_nanos() as i64);
            if ahead.is_none() && !plan.ended() && !stopping {
                ahead = plan.pull(now)?;
            }
            while let Some(p) = ahead.take() {
                if due_at(&p).map_or(!ex.idle(), |at| at > now.saturating_add(HORIZON_NS)) {
                    ahead = Some(p);
                    break;
                }
                match &p {
                    // around the timeline: alone, on the actor's own thread, before time zero or
                    // after the last lane's end
                    Planned::Op(r) if r.outside => {
                        // after the lanes, a file they had is the actor's alone again once
                        // their threads let go of it: its `close` closes it
                        for w in held.iter_mut().filter_map(Option::take) {
                            let _ = threads[w].0.send(LaneJob::End);
                            free.push(w);
                        }
                        if let Some(fds) = before.take() {
                            while Arc::strong_count(&fds) > 1 && !self.sh.aborted.load(Ordering::Relaxed) {
                                std::thread::sleep(Duration::from_micros(10));
                            }
                        }
                        feed.issued(r);
                        let op = r.op();
                        self.a.check_align(&self.sh, &op)?;
                        self.a.enter(r.ctx().phase);
                        let (res, ns) = issue_timed(&mut *self.be, &self.sh, &mut self.a, &mut self.rbuf, &mut self.wbuf, &op);
                        let answer = answer_of(&res);
                        self.a.settle(&op, &r.ctx(), res, ns)?;
                        feed.completed(&mut plan, r.seq, now, answer.as_deref())?;
                        ahead = plan.pull(now)?;
                        continue;
                    }
                    // a lane takes its thread `BIND_LEAD_NS` before its first op is planned
                    Planned::Op(r) => {
                        if held.len() <= r.lane {
                            held.resize(r.lane + 1, None);
                            seen.resize(r.lane + 1, false);
                        }
                        if !seen[r.lane] {
                            seen[r.lane] = true;
                            pending.insert((r.plan, r.lane));
                        }
                    }
                    Planned::Compute { ns, .. } => self.a.computed((*ns).max(0) as u64),
                    _ => {}
                }
                ex.push(p);
                ahead = plan.pull(now)?;
            }
            let ended = plan.ended() || stopping;
            if plan.paths() >= keep {
                plan.retire(|s| ex.done(s));
                keep = (2 * plan.paths()).max(RETIRE_FLOOR);
            }
            while let Some(&(at, lane)) = pending.first() {
                if at > now.saturating_add(BIND_LEAD_NS) {
                    break;
                }
                pending.pop_first();
                let w = match free.pop() {
                    Some(w) => w,
                    None => {
                        let held = self.sh.lane_buffers.load(Ordering::Relaxed) + lane_bytes;
                        if let Some(m) = self.sh.memory.filter(|m| lane_bytes > 0 && held > *m) {
                            let hb = crate::dryrun::human_bytes;
                            bail!("a timeline lane needs a thread, this actor's {}th, and with its buffers of {} the lanes' would hold {}, past the {} of memory available when the run began: the storage or the host is behind the plan and lanes that should have ended live on. Lower --buffer-mib, or use an event-loop backend (io_uring, libaio)", threads.len() + 1, hb(lane_bytes), hb(held), hb(m));
                        }
                        self.lane_spawn(template, actor, moves, lane_bytes, tx, threads)?
                    }
                };
                held[lane] = Some(w);
                let fds = before.get_or_insert_with(|| self.a.fds.freeze());
                if !fds.own.is_empty() {
                    let _ = threads[w].0.send(LaneJob::Begin(fds.clone()));
                }
            }
            // under run order a lane is known only as its first op is due: its thread is one
            // kept ready, the first of them before the clock starts
            if fed && start.is_none() {
                self.spare_lanes(template, actor, moves, lane_bytes, tx, threads, &mut free)?;
            }
            let Some(t0) = start else {
                let mut ready = 0;
                while ready < threads.len() {
                    match rx.recv().expect("the driver holds a sender") {
                        LaneMsg::Ready => ready += 1,
                        LaneMsg::Failed(e) => return Err(e),
                        LaneMsg::Done { .. } => unreachable!("nothing issued before the start"),
                    }
                }
                start = Some(Instant::now());
                continue;
            };
            let recs = if stopping { Vec::new() } else { ex.poll(now) };
            for r in &recs {
                feed.issued(r);
            }
            for l in ex.take_ended() {
                if let Some(w) = held.get_mut(l).and_then(Option::take) {
                    let _ = threads[w].0.send(LaneJob::End);
                    free.push(w);
                }
            }
            for r in recs {
                let w = held[r.lane].expect("a lane has its thread from when its first op was planned");
                threads[w].0.send(LaneJob::Op(r)).map_err(|_| anyhow!("a timeline lane's thread ended"))?;
            }
            if !stopping && ex.certain_failure(&topts.watches, ended).is_some() && !topts.keep_going {
                stopping = true;
                ex.stats.stopped = true;
                ahead = None;
                pending.clear();
            }
            let lead = ahead.as_ref().and_then(due_at).map(|at| at - now);
            self.sh.put_series(&label, ex.series_rows(now, lead, false))?;
            if stopping {
                if ex.in_flight() == 0 {
                    self.a.st.compute_ns = self.a.st.compute_ns.saturating_sub(ex.unreached(now) as u64);
                    self.sh.put_series(&label, ex.series_rows(now, None, true))?;
                    // the ops it issued are judged with the other instances' (RC2)
                    feed.stop(&plan)?;
                    let (file, changes) = feed.take_gate(self.sh.opts.rank)?;
                    self.a.st.answer_files.extend(file);
                    self.a.st.mutations.extend(changes);
                    return Ok(());
                }
            } else if ended && ex.idle() {
                // the last windows close with the plan
                ex.certain_failure(&topts.watches, true);
                self.sh.put_series(&label, ex.series_rows(now, None, true))?;
                let (sum, n) = plan.demand();
                self.a.st.demand = self.a.st.demand.wrapping_add(sum);
                self.a.st.demands += n;
                self.a.st.tally.add(&plan.take_tally());
                feed.finish(&plan)?;
                let (file, changes) = feed.take_gate(self.sh.opts.rank)?;
                self.a.st.answer_files.extend(file);
                self.a.st.mutations.extend(changes);
                return Ok(());
            }
            // the timeline's last lane has just ended, and an op after it is held
            if ahead.as_ref().is_some_and(|p| due_at(p).is_none()) && ex.idle() {
                continue;
            }
            // a walk waiting on a lane's clock is pulled again then; one waiting to be fed, at
            // the completion that feeds it
            let walk = if ahead.is_none() && !ended { plan.waiting().flatten() } else { None };
            let wake = [ex.next_wake(), walk, ahead.as_ref().and_then(due_at).map(|at| at.saturating_sub(HORIZON_NS)), pending.first().map(|(at, _)| at.saturating_sub(BIND_LEAD_NS))].into_iter().flatten().min();
            if wake.is_none() && ex.in_flight() == 0 {
                bail!("timeline stopped: {}", ex.stuck().unwrap_or_else(|| "no lane able to go on".into()));
            }
            // one kept ready and taken is replaced, now that what was due has been handed over
            if fed && !ended {
                self.spare_lanes(template, actor, moves, lane_bytes, tx, threads, &mut free)?;
            }
            // a completion, or the next wake; the abort is looked at every 100 ms
            let cap = Duration::from_millis(100);
            let wait = wake.map_or(cap, |w| Duration::from_nanos((w - t0.elapsed().as_nanos() as i64).max(0) as u64).min(cap));
            let first = match rx.recv_timeout(wait) {
                Ok(m) => Some(m),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => unreachable!("the driver holds a sender"),
            };
            for m in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                match m {
                    LaneMsg::Ready => {}
                    LaneMsg::Done { seq, at, ns, answer } => {
                        let at = at.saturating_duration_since(t0).as_nanos() as i64;
                        ex.complete(seq, at - ns as i64, at);
                        feed.completed(&mut plan, seq, at, answer.as_deref())?;
                    }
                    LaneMsg::Failed(e) => return Err(e),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brief item 94's fix (1b): the counts and histograms by kind, an array, are written and
    /// read as the map they replaced, every kind in `Ord`'s order (`truncate` and `access`, last
    /// in number, last), so a host's stats travel and a report reads as before.
    #[test]
    fn values_by_kind_are_the_map_they_replaced() {
        let mut order = ByKind::<u64>::ORDER.to_vec();
        order.sort();
        assert_eq!(order, ByKind::<u64>::ORDER, "ORDER is Ord's");
        let mut all = OpKind::ALL.to_vec();
        all.sort();
        assert_eq!(all, order, "every kind once");
        let mut b = ByKind::<u64>::default();
        let mut m = BTreeMap::<OpKind, u64>::new();
        assert!(b.is_empty());
        for (i, k) in [OpKind::Access, OpKind::Open, OpKind::Truncate, OpKind::Fadvise, OpKind::Open].into_iter().enumerate() {
            *b.at(k) += i as u64 + 1;
            *m.entry(k).or_insert(0) += i as u64 + 1;
        }
        assert_eq!(serde_json::to_string(&b).unwrap(), serde_json::to_string(&m).unwrap());
        let back: ByKind<u64> = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(back.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(), m.into_iter().collect::<Vec<_>>());
        assert_eq!((b.get(&OpKind::Open), b.get(&OpKind::Read)), (Some(&7), None));
        assert_eq!(b[&OpKind::Access], 1, "indexed as the map was");
        assert!(std::panic::catch_unwind(|| b[&OpKind::Read]).is_err(), "and a kind with none panics, as the map's index did");
        assert!(!b.is_empty());
    }

    /// A timeline's run is invalid when its host's lateness p99 passes 10 ms (the user's choice
    /// of 2026-11-14), never at or below it, nor without timeline ops.
    #[test]
    fn host_lateness_past_10_ms_makes_a_run_invalid() {
        let mut s = Stats::default();
        assert!(lateness_failure(&s).is_none());
        for _ in 0..99 {
            s.lateness.add(1_000);
        }
        s.lateness.add(50_000_000);
        assert!(lateness_failure(&s).is_none(), "one op in 100 late is the p99's own");
        s.lateness.add(50_000_000);
        let e = lateness_failure(&s).unwrap();
        assert!(e.starts_with("the host's lateness p99 was ") && e.contains("over 101 timeline ops, past 10 ms"), "{e}");
    }

    /// An op over what one call moves is told from a write the storage cut short (2026-12-29,
    /// RC3): `space::explain` leaves its message alone.
    #[test]
    fn an_op_over_the_kernels_limit_per_call_is_not_the_storages_short_write() {
        assert_eq!(super::over_one_call(OpKind::Write, 2_147_479_552), None);
        let e = super::over_one_call(OpKind::Write, 1 << 31).unwrap();
        assert!(e.starts_with("a write of 2147483648 bytes") && e.contains("at most 2147479552 bytes") && !e.contains(crate::space::SHORT_WRITE), "{e}");
    }

    /// The pages of `[ptr, ptr + len)` the kernel has resident, by `mincore`.
    fn resident(ptr: *mut u8, len: usize) -> usize {
        let page = ALIGN;
        let mut v = vec![0u8; (len + page - 1) / page];
        let rc = unsafe { libc::mincore(ptr as *mut libc::c_void, len, v.as_mut_ptr()) };
        assert_eq!(rc, 0, "mincore: {}", std::io::Error::last_os_error());
        v.iter().filter(|b| **b & 1 != 0).count()
    }

    /// A buffer the runner allocates (a thread's ring, first or grown, and a loop's pool
    /// chunk) is faulted in when it is allocated, so the first op that lands in it is not
    /// charged its page faults (RC1 review: the first 32 MiB read of a `sync` run took 3.7×
    /// the others').
    #[test]
    fn runner_buffers_are_prefaulted_when_allocated() {
        let mut r = Ring::new(1 << 20);
        r.ensure(4096).unwrap();
        assert_eq!(resident(r.ptr, 1 << 20), 256, "a first ring");
        r.ensure(32 << 20).unwrap();
        assert_eq!(resident(r.ptr, 32 << 20), 8192, "a grown ring");
        let mut p: crate::uring::Pool = crate::uring::Pool::new(0);
        let c = p.get(16 << 20).unwrap();
        assert_eq!(resident(c.ptr, 16 << 20), 4096, "a pool chunk");
        p.put(c);
    }

    /// A timeline whose lanes take more threads than the host has memory for their buffers
    /// fails, saying so, before the thread that would pass it (RC2 review: 40,000 short lanes
    /// under `sync` ended in the kernel's OOM killer, four times).
    #[test]
    fn lanes_past_the_hosts_memory_fail_the_run() {
        let ast = r#"{"ast":"0.36","name":"t","datasets":{"d":{"pattern":"d/f{id}","layout":"whole","access":"indexed","count":1,"size":{"const":4096},"seed":7}},
            "actors":{"a":{"count":1,"body":[{"timeline":{"name":"tl","body":[{"parallel":{"index":"s","width":8,"body":[
                {"open":{"file":{"file":{"dataset":"d","id":0}},"flags":["RDONLY"]}},{"read":{"file":{"file":{"dataset":"d","id":0}},"len":4096}},{"close":{"file":{"file":{"dataset":"d","id":0}}}}]}}]}}]}}}"#;
        let m = crate::testing::model(ast, 1);
        let mut sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Sync);
        // reads of 1 MiB a lane: room for four of the eight
        Arc::get_mut(&mut sh).unwrap().memory = Some(4 << 20);
        let inst = Arc::new(Instance { channels: Mutex::new(HashMap::new()), fork: AtomicU64::new(0), loaders: Mutex::new(Vec::new()), watch: Arc::new(Watch::new("a#0".into())) });
        let e = format!("{:#}", Runner::new(sh, inst, "a", 0, true, None).timeline(m, "a", 0, 1).unwrap_err());
        assert!(e.contains("this actor's 5th") && e.contains("5.00 MiB, past the 4.00 MiB of memory available"), "{e}");
    }

    /// The run's time over several hosts is from the first one ready to the last one's end.
    #[test]
    fn hosts_ready_at_different_times_are_in_one_runs_time() {
        let host = |lead: u64, elapsed: u64| {
            let mut r = Report::merge_all(vec![]);
            (r.lead, r.elapsed) = (Duration::from_millis(lead), Duration::from_millis(elapsed));
            r
        };
        for hosts in [[(100, 10_000), (1_000, 10_000), (300, 200)], [(300, 200), (1_000, 10_000), (100, 10_000)]] {
            let m = Report::merge_all(hosts.map(|(l, e)| host(l, e)).to_vec());
            assert_eq!((m.lead.as_millis(), m.elapsed.as_millis()), (100, 10_900), "{hosts:?}");
        }
    }

    /// Every host's counters are in the merged report, and each timeline's waits in its actor's.
    #[test]
    fn a_merged_report_has_every_hosts_counters() {
        let host = |ns: u64| {
            let mut r = Report::merge_all(vec![]);
            (r.counters.cpu_user_ns, r.counters.open_files_peak) = (ns, 2 * ns);
            r
        };
        let m = Report::merge_all(vec![host(3), host(4), host(5)]);
        assert_eq!((m.counters.cpu_user_ns, m.counters.open_files_peak), (12, 24));
        let mut s = Stats::default();
        for _ in 0..2 {
            s.add_timeline(&crate::exec::Stats { edge_waits: 3, edge_wait_ns: 50, ..Default::default() });
        }
        assert_eq!((s.edge_waits, s.edge_wait_ns), (6, 100));
    }

    /// An instance's thread takes the buffers it will need before its first op, and only those
    /// (RC4): each instance its own, a branch it never takes none, a loop of no iteration none,
    /// and a read ten thousand writes later as much as the first.
    #[test]
    fn an_instance_is_ready_with_the_buffers_its_ops_need() {
        let ast = r#"{"ast":"0.36","name":"t","params":{"none":{"default":0}},
            "namespaces":{"o":{"pattern":"o/{k}","fields":{"k":"int"},"size":"as_written","seed":2}},
            "actors":{"a":{"count":6,"body":[
              {"let":{"name":"f","value":{"object":{"namespace":"o","fields":{"k":{"actor":"id"}}}}}},
              {"open":{"file":{"ref":"f"},"flags":["RDWR","CREAT"]}},
              {"cond":{"if":{"lt":[{"actor":"id"},3]},"then":[{"loop":{"index":"i","to":10000,"body":[{"write":{"file":{"ref":"f"},"len":4096}}]}}]}},
              {"cond":{"if":{"eq":[{"mod":[{"actor":"id"},3]},1]},"then":[{"read":{"file":{"ref":"f"},"len":4096,"offset":0}}]}},
              {"cond":{"if":{"eq":[{"actor":"id"},5]},"then":[{"write":{"file":{"ref":"f"},"len":4096}},{"parallel":{"index":"s","width":2,"body":[{"loop":{"index":"j","to":{"param":"none"},"body":[{"read":{"file":{"ref":"f"},"len":4096,"offset":0}}]}}]}}]}}]}}}"#;
        let m = crate::testing::model(ast, 1);
        let got: Vec<(usize, usize)> = (0..6)
            .map(|actor| {
                let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Sync);
                let inst = Arc::new(Instance { channels: Mutex::new(HashMap::new()), fork: AtomicU64::new(0), loaders: Mutex::new(Vec::new()), watch: Arc::new(Watch::new("a".into())) });
                let mut r = Runner::new(sh, inst, "a", actor, true, None);
                r.ready(m, "a", actor, 6);
                (r.rbuf.cap >> 20, r.wbuf.cap >> 20)
            })
            .collect();
        assert_eq!(got, [(0, 1), (1, 1), (0, 1), (0, 0), (1, 0), (0, 1)]);
    }

    /// A read under `mmap` that touches its pages takes no buffer (RC6: a ring as large as the read
    /// was faulted in for it, inside the phase's time, and a run refused for the memory); one that
    /// copies does. The limits check counts what is taken.
    #[test]
    fn a_read_that_touches_a_mapping_takes_no_buffer() {
        use crate::backend::{BackendKind, MmapConsume};
        let dir = crate::testing::Gone::dir("touch");
        std::fs::File::create(dir.join("f0")).unwrap().set_len(64 << 20).unwrap();
        let f = r#"{"file":{"dataset":"d","id":0}}"#;
        let m = crate::testing::model(&format!(r#"{{"ast":"0.36","name":"t","datasets":{{"d":{{"pattern":"f{{id}}","layout":"whole","access":"indexed","count":1,"size":{{"const":{0}}},"seed":7}}}},
            "actors":{{"a":{{"count":1,"body":[{{"open":{{"file":{f},"flags":["RDONLY"]}}}},{{"read":{{"file":{f},"len":{0}}}}},{{"close":{{"file":{f}}}}}]}}}}}}"#, 64 << 20), 1);
        for (consume, held) in [(MmapConsume::Touch, 0), (MmapConsume::Copy, 64 << 20)] {
            let mut sh = crate::testing::shared(&dir, BackendKind::Mmap);
            Arc::get_mut(&mut sh).unwrap().opts.mmap_consume = consume;
            let mut r = Runner::new(sh.clone(), instance(), "a", 0, true, None);
            r.ready(m, "a", 0, 1);
            let mut vm = Vm::new(m, "a", 0, 1);
            vm.start(&m.ast.actors["a"].body);
            drive(&mut vm, &mut r).unwrap();
            assert_eq!((r.rbuf.cap, r.a.st.bytes_read), (held, 64 << 20), "{consume:?}");
            let need = crate::limits::estimate(m, &sh.opts).unwrap();
            assert_eq!(need.thread_buffers, held as u64, "{consume:?}");
            // a timeline's lanes likewise
            assert_eq!(lane_buffer_bytes(&m.ast.actors["a"].body, &sh.opts), if held == 0 { 0 } else { 1 << 20 }, "{consume:?}");
        }
    }

    /// An instance's thread takes its buffers as large as the largest read and write its look meets
    /// (RC6: the first of each, so a checkpoint's load, 1 MiB and then 32, grew its ring inside the
    /// phase's time), those of a loop's later iterations among them.
    #[test]
    fn an_instance_is_ready_for_the_largest_of_its_ops() {
        let f = r#"{"object":{"namespace":"o","fields":{"k":0}}}"#;
        let m = crate::testing::model(&format!(r#"{{"ast":"0.36","name":"t","namespaces":{{"o":{{"pattern":"o/{{k}}","fields":{{"k":"int"}},"size":"as_written","seed":2}}}},
            "actors":{{"a":{{"count":1,"body":[{{"open":{{"file":{f},"flags":["RDWR","CREAT"]}}}},{{"write":{{"file":{f},"len":4096}}}},{{"write":{{"file":{f},"len":{}}}}},
              {{"loop":{{"index":"i","to":3,"body":[{{"compute":{{"ns":1}}}},{{"read":{{"file":{f},"len":{{"mul":[{},{{"add":[{{"index":"i"}},1]}}]}},"offset":0}}}}]}}}}]}}}}}}"#, 48 << 20, 8 << 20), 1);
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Sync);
        let mut r = Runner::new(sh, instance(), "a", 0, true, None);
        r.ready(m, "a", 0, 1);
        assert_eq!((r.rbuf.cap >> 20, r.wbuf.cap >> 20), (24, 48));
    }

    /// A read that asks far more than its file holds has a buffer of the length it asks, of which
    /// what it returns is faulted in and counted (RC6: 2 GiB for a 625 KiB file), and the slices
    /// after it stay in faulted pages.
    #[test]
    fn a_read_asking_far_past_its_file_faults_in_what_it_returns() {
        let mut r = Ring::new(1 << 20);
        for (len, hot) in [(4096, 4096), (0x7ffff000, 640_000), (4096, 4096), (1 << 30, 3 << 20)] {
            r.ensure_for(len, hot).unwrap();
            let had = (r.ptr, r.cap);
            for _ in 0..1000 {
                let s = r.slice_for(len, hot).unwrap();
                let at = s.as_ptr() as usize - had.0 as usize;
                assert!(s.len() == len && at % ALIGN == 0 && at + hot <= had.1, "{len} at {at}");
                let small = r.slice(100_000).unwrap();
                assert!(small.as_ptr() as usize - had.0 as usize + 100_000 <= had.1);
            }
            assert_eq!((r.ptr, r.cap), had, "taken before the op");
            assert!(r.room >= len && r.cap == hot.max(1 << 20));
            assert_eq!(resident(r.ptr, r.room), r.cap / ALIGN);
        }
        let mut p: crate::uring::Pool = crate::uring::Pool::new(200_000);
        let c = p.get_for(1 << 30, 400_000).unwrap();
        assert_eq!(resident(c.ptr, 1 << 30), 98);
        p.put(c);
        // the same chunk for an op that fills more of it
        let c = p.get(16 << 20).unwrap();
        assert_eq!((crate::uring::Buffer::size(&c), resident(c.ptr, 1 << 30)), (1 << 30, 4096));
        p.put(c);
    }

    fn instance() -> Arc<Instance> {
        Arc::new(Instance { channels: Mutex::new(HashMap::new()), fork: AtomicU64::new(0), loaders: Mutex::new(Vec::new()), watch: Arc::new(Watch::new("a#0".into())) })
    }

    /// A lane's thread started as the run is aborted takes no buffers: with hundreds of lanes a
    /// signal before the first op was followed by gigabytes faulted in, then given back (RC3).
    #[test]
    fn a_lane_of_an_aborted_run_takes_no_buffers() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Sync);
        sh.aborted.store(true, Ordering::Relaxed);
        let inst = Arc::new(Instance { channels: Mutex::new(HashMap::new()), fork: AtomicU64::new(0), loaders: Mutex::new(Vec::new()), watch: Arc::new(Watch::new("a#0".into())) });
        let ((_jobs, rx_jobs), (tx, rx)) = (mpsc::channel(), mpsc::channel());
        drop(_jobs);
        lane_thread(Runner::new(sh, inst, "a", 0, false, None), (true, true), rx_jobs, tx);
        match rx.recv().unwrap() {
            LaneMsg::Failed(e) => assert!(echoes_abort(&format!("{e:#}")), "{e:#}"),
            _ => panic!("the lane took its buffers and said it was ready"),
        }
    }

    /// A phase's CPU is its actors' threads'; on event loops, `--s3 async`'s included, a thread
    /// is many actors' and none is said (RC2 review: only the POSIX API was asked).
    #[test]
    fn no_phase_cpu_on_an_event_loop() {
        use crate::backend::{BackendKind, S3Api};
        for (backend, s3, own) in [(BackendKind::Sync, S3Api::Blocking, true), (BackendKind::Uring, S3Api::Blocking, false), (BackendKind::Sync, S3Api::Async, false)] {
            let mut sh = crate::testing::shared(std::path::Path::new("/nonexistent"), backend);
            Arc::get_mut(&mut sh).unwrap().opts.s3 = s3;
            assert_eq!(ActorState::new(&sh, "a", 0, true, None, 0).phase_cpu, own, "{backend:?} {s3:?}");
        }
    }
}

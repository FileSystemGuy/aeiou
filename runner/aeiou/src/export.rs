//! `aeiou-trace export`: the runner's trace file (`DESIGN_REVIEW.md` §3.58, `runner/REFERENCE.md`
//! §13) from an strace or an object-store log, and the metrics of such a file. JSON Lines: a
//! header, then one op per line in the order the calls returned (but for the one that made a path
//! others were refused for, and those, `Exporter::made`), each on a lane (a traced task)
//! and naming its open by id (`fd`) through every `dup` and inheritance the tracer resolved.
//!
//! Two passes over the input, so the state is per open and per path, never per call (§3.89):
//! the first learns what only the end of the trace says (which opens more than one lane used,
//! whose sequential reads and writes are then written positioned since the lanes' interleaving
//! decided their position; which opens an `O_APPEND` write pinned; the earliest start, from
//! which `t` counts; the paths the trace created; what each AIO request returned), the second
//! writes the lines. The header, which carries the counts, is written first.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{BufRead, Write};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::ast::{FallocFlag, OpenFlag};
use crate::metrics::{Opts as MetricsOpts, TraceMetrics};
use crate::strace::{self, for_each_line, int0, normpath, Seen, Tracer, When, R, W};
use crate::trace::{Line, LineOp, Ret};

pub const TRACE_FORMAT: u64 = 1;

/// The open flags the schema knows (`OpenFlag`); anything else strace shows is dropped and counted.
fn open_flag(f: &str) -> Option<&'static str> {
    Some(match f {
        "O_RDONLY" => "RDONLY",
        "O_WRONLY" => "WRONLY",
        "O_RDWR" => "RDWR",
        "O_CREAT" => "CREAT",
        "O_TRUNC" => "TRUNC",
        "O_EXCL" => "EXCL",
        "O_APPEND" => "APPEND",
        "O_CLOEXEC" => "CLOEXEC",
        "O_DIRECTORY" => "DIRECTORY",
        "O_DIRECT" => "DIRECT",
        "O_SYNC" => "SYNC",
        "O_DSYNC" => "DSYNC",
        "O_NOATIME" => "NOATIME",
        "O_NOFOLLOW" => "NOFOLLOW",
        _ => return None,
    })
}

const IOCTLS: [&str; 3] = ["TCGETS", "FIONREAD", "BLKGETSIZE64"];

/// The `ioctl` requests known to change nothing a file holds, exported or not.
const ASKS: [&str; 13] = ["TCGETS", "TCGETS2", "TIOCGWINSZ", "TIOCGPGRP", "FIONREAD", "FIONBIO", "FIOCLEX", "FIONCLEX", "FIGETBSZ", "BLKGETSIZE64", "FS_IOC_GETFLAGS", "FS_IOC_FSGETXATTR", "FS_IOC_FIEMAP"];

/// Whether an `ioctl`'s request, as strace prints it (`A or B` where a number has two names), is one of `ASKS`.
pub(crate) fn asks(request: &str) -> bool {
    request.split(" or ").any(|r| ASKS.contains(&r))
}

fn advice(a: &str) -> Option<&'static str> {
    Some(match a {
        "POSIX_FADV_NORMAL" => "NORMAL",
        "POSIX_FADV_RANDOM" => "RANDOM",
        "POSIX_FADV_SEQUENTIAL" => "SEQUENTIAL",
        "POSIX_FADV_WILLNEED" => "WILLNEED",
        "POSIX_FADV_DONTNEED" => "DONTNEED",
        "POSIX_FADV_NOREUSE" => "NOREUSE",
        _ => return None,
    })
}

/// `fallocate`'s mode as strace prints it (`0`, `FALLOC_FL_KEEP_SIZE|FALLOC_FL_PUNCH_HOLE`, a
/// bit it has no name for in hex): the flags' names, or `None` for a bit with no flag.
fn falloc_mode(m: &str) -> Option<Vec<&'static str>> {
    if let Some(n) = int0(m) {
        return FallocFlag::of_mode(u64::try_from(n).ok()?).map(|f| f.into_iter().map(FallocFlag::name).collect());
    }
    m.split('|').map(|p| p.trim().strip_prefix("FALLOC_FL_").and_then(FallocFlag::from_name).map(FallocFlag::name)).collect()
}

/// `fallocate`'s mode as strace prints it, as its bits; `None` for a bit with no flag.
pub(crate) fn falloc_bits(m: &str) -> Option<u64> {
    if let Some(n) = int0(m) {
        return FallocFlag::of_mode(u64::try_from(n).ok()?).map(|f| FallocFlag::mode(&f));
    }
    m.split('|').map(|p| p.trim().strip_prefix("FALLOC_FL_").and_then(FallocFlag::from_name).map(FallocFlag::bit)).sum()
}

/// A request of a `submit` line.
#[derive(Debug, Clone)]
pub struct Member {
    pub op: &'static str,
    pub fd: usize,
    pub offset: i64,
    pub len: i64,
    pub ret: Value,
    pub buffered: bool,
}

/// One line of the trace file.
#[derive(Debug, Clone, Default)]
pub struct Event {
    pub lane: usize,
    /// Nanoseconds from the earliest start (set in the second pass).
    pub t: i64,
    pub dur: i64,
    pub op: &'static str,
    pub fd: Option<usize>,
    pub path: Option<String>,
    pub to: Option<String>,
    pub flags: Option<Vec<&'static str>>,
    pub mode: Option<u32>,
    pub offset: Option<i64>,
    pub len: Option<i64>,
    pub whence: Option<String>,
    pub advice: Option<&'static str>,
    pub request: Option<String>,
    /// A `fallocate`'s mode flags, or an `access`'s, written as its `mode` (none: mode 0).
    pub falloc: Option<Vec<&'static str>>,
    /// An open the trace does not show (`Exporter::synthesize`).
    pub synthesized: bool,
    /// A count other than 0, or an errno's name.
    pub ret: Value,
    pub ops: Option<Vec<Member>>,
    /// The position a sequential read or write was at (the exporter's own).
    pub at: Option<i64>,
    /// A read that is an `mmap` of the range (`trace::LineOp::Read`).
    pub mapped: bool,
    /// A read or a write after the program took `O_DIRECT` off its open (`Exporter::direct`).
    pub buffered: bool,
}

const BUFFERED: &str = r#","direct":false"#;

fn esc(s: &str, out: &mut Vec<u8>) {
    serde_json::to_writer(&mut *out, s).expect("a string serializes");
}

impl Event {
    /// The line as written, without its newline.
    pub fn write(&self, out: &mut Vec<u8>) {
        let _ = write!(out, r#"{{"lane":{},"t":{},"dur":{},"op":"{}""#, self.lane, self.t, self.dur, self.op);
        if let Some(fd) = self.fd {
            let _ = write!(out, r#","fd":{fd}"#);
        }
        if let Some(p) = &self.path {
            out.extend_from_slice(br#","path":"#);
            esc(p, out);
        }
        if let Some(p) = &self.to {
            out.extend_from_slice(br#","to":"#);
            esc(p, out);
        }
        if let Some(f) = &self.flags {
            out.extend_from_slice(br#","flags":["#);
            for (i, x) in f.iter().enumerate() {
                let _ = write!(out, r#"{}"{x}""#, if i > 0 { "," } else { "" });
            }
            out.push(b']');
        }
        if let Some(m) = self.mode {
            let _ = write!(out, r#","mode":{m}"#);
        }
        if self.synthesized {
            out.extend_from_slice(br#","synthesized":true"#);
        }
        if let Some(o) = self.offset {
            let _ = write!(out, r#","offset":{o}"#);
        }
        if let Some(l) = self.len {
            let _ = write!(out, r#","len":{l}"#);
        }
        if let Some(f) = &self.falloc {
            out.extend_from_slice(br#","mode":["#);
            for (i, x) in f.iter().enumerate() {
                let _ = write!(out, r#"{}"{x}""#, if i > 0 { "," } else { "" });
            }
            out.push(b']');
        }
        if let Some(w) = &self.whence {
            out.extend_from_slice(br#","whence":"#);
            esc(w, out);
        }
        if let Some(a) = self.advice {
            let _ = write!(out, r#","advice":"{a}""#);
        }
        if let Some(r) = &self.request {
            out.extend_from_slice(br#","request":"#);
            esc(r, out);
        }
        if let Some(ops) = &self.ops {
            out.extend_from_slice(br#","ops":["#);
            for (i, m) in ops.iter().enumerate() {
                let _ = write!(out, r#"{}{{"op":"{}","fd":{},"offset":{},"len":{},"ret":{}{}}}"#, if i > 0 { "," } else { "" }, m.op, m.fd, m.offset, m.len, m.ret, if m.buffered { BUFFERED } else { "" });
            }
            out.push(b']');
        }
        if !self.ret.is_null() {
            let _ = write!(out, r#","ret":{}"#, self.ret);
        }
        if self.mapped {
            out.extend_from_slice(br#","mapped":true"#);
        }
        if self.buffered {
            out.extend_from_slice(BUFFERED.as_bytes());
        }
        out.push(b'}');
    }
}

/// What the first pass learned of an open.
#[derive(Debug, Clone, Default)]
struct Open {
    first_lane: Option<usize>,
    multi: bool,
    pinned: bool,
    creat: bool,
    /// An open the trace does not show, synthesized at the descriptor's first use, and whether
    /// the calls on it read and wrote (its flags).
    synth: bool,
    reads: bool,
    writes: bool,
    /// Sequential reads and writes on it (positioned in the file when `multi` or `pinned`).
    sequential: u64,
    /// The ops that name it after its open, whether one closed it, and whether one came after a
    /// close: another descriptor's, a duplicate or another process's copy.
    named: u64,
    closed: bool,
    late: bool,
    /// Its open's line.
    line: usize,
    /// It may have made its file or found it (`Exporter::fresh`): the most bytes the file can hold
    /// by now if it made it, its writes done in any order (`Most`), none once a call changed it that
    /// tells no such bound (`wrote`); and, of another open of that file meanwhile, which open that is.
    most: Option<Most>,
    of: Option<usize>,
    append: bool,
    /// `F_SETFL` put `O_APPEND` on it, or took it off (`Exporter::appends`).
    turned: bool,
    /// Opened with `O_DIRECT`; that taken off it since, and then put on again (`Exporter::direct`).
    direct: bool,
    cleared: bool,
    again: bool,
}

/// The most bytes a file that began empty can hold after the writes shown, whatever order they reached it
/// in, for two in flight at once may return in the other: each leaves it as long as it was, or ends where
/// it was placed (`placed`, the furthest such end), or adds its length (`appended`, the sum of those).
#[derive(Debug, Clone, Copy, Default)]
struct Most {
    placed: i64,
    appended: i64,
    /// When the last of those appends was shown to return.
    last: Option<f64>,
}

/// The calls refused (`EEXIST`) for a path no line has yet shown made: their lines, when the first
/// returned, and whether the path had been shown there before it.
#[derive(Debug, Default)]
struct Refused {
    lines: Vec<usize>,
    first: Option<f64>,
    seen: bool,
}

/// A call that showed a name there which no line had: its line, its end, and whether it showed bytes in it.
type Found = (usize, End, bool);

/// A line written at another place than its own (`Exporter::made`): when its call was issued, and it.
type Moved = (Option<f64>, Event);

/// Where a line is written: at line `.0`, before it (0), as it (1), or after it (2), and among
/// those by `.2`.
type Place = (usize, u8, usize);

/// The note of an strace's lines stamped to the second (`-t`), and of an export's with no stamp:
/// where a trace is of them, what its calls' times say is not known (`digest::times_not_told`).
pub const WHOLE_SECONDS: &str = "lines_with_whole_seconds";

/// The note of a rename of a symbolic link the trace made.
const LINK_RENAMED: &str = "not_exported:rename:a symbolic link the trace made";
pub const NO_TIMES: &str = "lines_without_timestamps";

/// The opens named again after a close line, by id, each with how many ops name it: what tells a
/// reader of the lines which was an open's last (`digest.rs`).
pub type Late = HashMap<i64, u64>;

/// What the first pass knows that a reader of the lines (`digest.rs`) needs before the first.
#[derive(Default)]
pub struct Ahead {
    pub late: Late,
    pub(crate) fans: crate::digest::Fans,
}

impl Open {
    fn names(&mut self, op: &str) {
        self.named += 1;
        self.late |= self.closed;
        self.closed |= op == "close";
    }
}

/// What the second pass needs from the first.
#[derive(Debug, Clone)]
pub struct Plan {
    t0: Option<f64>,
    positioned: Vec<bool>,
    /// The opens `O_DIRECT` was taken off for good.
    cleared: Vec<bool>,
    rets: HashMap<(usize, usize), Value>,
    /// Where a member that appends went, when its line did not know (`member_at`).
    ats: HashMap<(usize, usize), i64>,
    /// The members the trace shows were never done (`member_dropped`).
    dropped: HashSet<(usize, usize)>,
    /// A synthesized open's access mode, by open id.
    synth: HashMap<usize, &'static str>,
    /// The lines written before and after another, by that one's index, and the indices they had
    /// (`made`).
    beside: HashMap<usize, [Vec<Moved>; 2]>,
    moved: HashSet<usize>,
    /// Each open's id in the file, where a moved line is an open's: ids are in line order.
    ids: Vec<usize>,
}

/// When a call returned, its lane, and when it began.
type End = (f64, usize, f64);

/// Whether a call issued at `issued` on `lane` had begun before another lane's returned.
fn before(issued: Option<f64>, lane: usize, end: End) -> bool {
    lane != end.1 && issued.is_some_and(|i| i < end.0)
}

/// Whether an op only looks for what is at its path: a `stat`, an `access`, an open that makes none.
fn looks(e: &Event) -> bool {
    matches!(e.op, "stat" | "access") || e.op == "open" && !e.flags.as_ref().is_some_and(|f| f.contains(&"CREAT"))
}

/// Whether an op is an open that makes a file or keeps the one it finds: neither cuts it nor is refused for it.
fn keeps(e: &Event) -> bool {
    e.op == "open" && !looks(e) && !e.flags.as_ref().is_some_and(|f| f.contains(&"TRUNC") || f.contains(&"EXCL"))
}

/// `p` and every path below it, of `m`'s.
pub(crate) fn under<T>(m: &BTreeMap<String, T>, p: &str) -> Vec<String> {
    if m.is_empty() {
        return vec![];
    }
    // `0` comes after `/`
    m.get_key_value(p).into_iter().chain(m.range(format!("{p}/")..format!("{p}0"))).map(|(k, _)| k.clone()).collect()
}

/// They out of `m`.
fn forget_under<T>(m: &mut BTreeMap<String, T>, p: &str) {
    for k in under(m, p) {
        m.remove(&k);
    }
}

/// The exporter of one pass.
pub struct Exporter {
    root: String,
    plan: Option<Plan>,
    /// The lane of each task, and how many lanes there are: another task of an ended one's
    /// number is a lane of its own (`lane_ended`).
    lanes: HashMap<i64, usize>,
    nlanes: usize,
    /// The process each task there now is of, how many there have been, and each lane's.
    process_of: HashMap<i64, usize>,
    nprocesses: usize,
    processes: Vec<usize>,
    /// The trace's time at the line being read, and when the last task of a process to end did.
    pub now: Option<f64>,
    /// When the call that line tells of began.
    pub issued: Option<f64>,
    ends: HashMap<usize, f64>,
    opens: Vec<Open>,
    t0: Option<f64>,
    pub(crate) notes: BTreeMap<String, Value>,
    events: usize,
    /// The paths a call showed there that the trace had not made.
    seen: BTreeSet<String>,
    /// The paths the trace made, each with its place among them, its first making, and
    /// whether that was a call that fails where one is there; and whether it was an open that keeps one
    /// there (`CREAT`, no `EXCL` or `TRUNC`).
    creates: BTreeMap<String, (usize, End, bool, bool)>,
    listed: usize,
    /// What the trace made that is there now, each with its making; and what it renamed there and
    /// did not make (`renamed`).
    own: BTreeMap<String, End>,
    brought: BTreeMap<String, ()>,
    /// Every path the trace ever renamed something to that it had not made, or not for certain, with the last
    /// such rename's end: nothing said of the name before, or since, tells that no person's file is there.
    taken: BTreeMap<String, End>,
    /// The paths the trace renamed away and had not made: what was below before the trace is not
    /// known (a directory it removed was empty, and what emptied it is shown).
    gone: HashSet<String>,
    /// Names whose content an exchange, or a link over it, which no line has, took away (`exchanged`, `linked_over`), and whether either
    /// held anything of the trace's; and of them and the paths below those a call had shown before, not the trace's.
    traded: HashMap<String, bool>,
    inputs: HashSet<String>,
    /// The paths it renamed there and did not make, in order, for the header.
    moved_to: Vec<String>,
    /// Of `creates`, the paths an open would have made or found (`CREAT`, no `EXCL` or `TRUNC`),
    /// with that open: bytes found past what the trace wrote there were there before (`held`).
    fresh: BTreeMap<String, usize>,
    /// The files whose bytes the trace reads where only a call no line covers wrote them, by it.
    unfilled: BTreeMap<String, &'static str>,
    /// The prefixes of an object store the trace put a directory's marker at, which no line has (`objectlog.rs`).
    marked: BTreeSet<String>,
    /// The objects a copy inside the store made, which no line has, each with the request (`objectlog.rs`).
    copied: BTreeMap<String, &'static str>,
    /// The hosts, or MinIO deployments, an object log's requests under the root went to (`objectlog.rs`).
    pub(crate) stores: BTreeSet<String>,
    /// And the requests of each bucket, at each of those, for a root that has none (`objectlog::none_under`).
    pub(crate) asked: BTreeMap<(String, String), u64>,
    /// Of `creates`, those such an open made, and of them those opened to append, or shown with bytes
    /// by a trace that does not show all (`bytes_in`), whatever name a rename gave them since: a
    /// person's looks the same, so the header lists them apart.
    unsure: HashSet<String>,
    /// The paths a call found nothing at (`nothing_at`), with when the first such returned, and whether the
    /// trace shows all that may have put a file there by now (`Tracer::shows_all`).
    absent: HashMap<String, f64>,
    pub(crate) shows_all: bool,
    /// Whether the trace is of one node so far: another's clock does not order its writes.
    pub(crate) one_node: bool,
    in_doubt: BTreeMap<String, ()>,
    /// The size a file of doubt had before the trace wrote to it, by what the trace showed it to be; none
    /// where two such do not agree (`sized`).
    sizes: BTreeMap<String, Option<i64>>,
    rets: HashMap<(usize, usize), Value>,
    ats: HashMap<(usize, usize), i64>,
    dropped: HashSet<(usize, usize)>,
    /// Each `submit`'s members, by its line's index: one whose every member is dropped is no line.
    submits: HashMap<usize, usize>,
    /// The first pass's, for `made`: the lines refused, by path; the paths made anew and there still, with
    /// where each was; each lane's last line, and it where it was refused; and the lines to move.
    refused: BTreeMap<String, Refused>,
    there: BTreeMap<String, usize>,
    last: Vec<Option<(usize, Option<Moved>)>>,
    /// The names a call found though nothing was there before, and no line has yet shown made (`met`); and,
    /// while there are any, the last line of each path a call that succeeded named.
    found: BTreeMap<String, Found>,
    named: BTreeMap<String, usize>,
    /// The paths the trace made and then removed or renamed, each with that call's line and its end.
    left: HashMap<String, (usize, End)>,
    /// Of the call being read: a `stat` that showed bytes; whether the trace shows whatever else may
    /// have made the name it makes (`Tracer::shows_else`), and the names it finds or takes away, where that
    /// is asked (`overlaps`).
    pub(crate) bytes: bool,
    pub(crate) no_other: bool,
    pub(crate) alone: bool,
    /// Of a rename: when the first of those still in flight began, infinite where none is; and the renames
    /// done since the first in flight at their return began, each with its end and beginning (`carried_on`).
    pub(crate) begun: f64,
    carried: VecDeque<(String, String, f64, f64)>,
    moves: BTreeMap<usize, (Place, Moved)>,
    /// The lines of the second pass, until the driver takes them.
    pub queue: Vec<Event>,
    /// The opens synthesized (`synthesize`), for the header.
    missing: Vec<Value>,
    /// What the paths say of hash directories, where a digest reads the lines (`Ahead`).
    pub(crate) fans: Option<crate::digest::FansSeen>,
}

/// An errno name, or the count when it is not 0 (`_ret` of the Python).
fn ret_of(ret: Value, err: Option<&str>) -> Value {
    if let Some(e) = err {
        return json!(e);
    }
    if ret.as_i64() == Some(0) {
        Value::Null
    } else {
        ret
    }
}

fn round_ns(s: f64) -> i64 {
    (s * 1e9).round_ties_even() as i64
}

impl Exporter {
    /// The first pass's exporter for paths under `root` (normalized, no trailing slash).
    pub fn new(root: &str) -> Exporter {
        Exporter {
            root: format!("{}/", root.trim_end_matches('/')),
            plan: None,
            lanes: HashMap::new(),
            nlanes: 0,
            process_of: HashMap::new(),
            nprocesses: 0,
            processes: Vec::new(),
            now: None,
            issued: None,
            ends: HashMap::new(),
            opens: Vec::new(),
            t0: None,
            notes: BTreeMap::new(),
            events: 0,
            seen: BTreeSet::new(),
            creates: BTreeMap::new(),
            listed: 0,
            own: BTreeMap::new(),
            brought: BTreeMap::new(),
            taken: BTreeMap::new(),
            gone: HashSet::new(),
            traded: HashMap::new(),
            inputs: HashSet::new(),
            moved_to: Vec::new(),
            fresh: BTreeMap::new(),
            unfilled: BTreeMap::new(),
            marked: BTreeSet::new(),
            copied: BTreeMap::new(),
            stores: BTreeSet::new(),
            asked: BTreeMap::new(),
            unsure: HashSet::new(),
            absent: HashMap::new(),
            shows_all: false,
            one_node: true,
            in_doubt: BTreeMap::new(),
            sizes: BTreeMap::new(),
            rets: HashMap::new(),
            ats: HashMap::new(),
            dropped: HashSet::new(),
            submits: HashMap::new(),
            refused: BTreeMap::new(),
            there: BTreeMap::new(),
            last: Vec::new(),
            found: BTreeMap::new(),
            named: BTreeMap::new(),
            left: HashMap::new(),
            bytes: false,
            no_other: false,
            alone: false,
            begun: f64::INFINITY,
            carried: VecDeque::new(),
            moves: BTreeMap::new(),
            queue: Vec::new(),
            missing: Vec::new(),
            fans: None,
        }
    }

    /// The second pass's exporter.
    pub fn emitting(root: &str, plan: Plan) -> Exporter {
        Exporter { plan: Some(plan), ..Exporter::new(root) }
    }

    fn first_pass(&self) -> bool {
        self.plan.is_none()
    }

    pub fn note(&mut self, k: &str, n: u64) {
        if self.first_pass() {
            let e = self.notes.entry(k.to_string()).or_insert(json!(0));
            *e = json!(e.as_u64().unwrap_or(0) + n);
        }
    }

    /// An open of `path` the trace does not show, written before the descriptor's first use
    /// (`first`, the call): the descriptor was opened before `strace` began (attached with `-p`,
    /// inherited from the shell, received over a socket), so its open is missing. Its flags are
    /// the descriptor's use, `RDONLY`, `WRONLY`, or `RDWR` (learned in the first pass), its
    /// position 0, as the reader takes it; the header lists it (`missing_opens`).
    pub fn synthesize(&mut self, when: When, path: &str, first: &str) -> Result<usize> {
        let rel = self.rel(path)?;
        let oid = self.opens.len();
        self.opens.push(Open { synth: true, ..Default::default() });
        let flags = self.plan.as_ref().and_then(|p| p.synth.get(&oid).copied()).unwrap_or("RDONLY");
        let lane = self.lane(when.0);
        if self.first_pass() {
            self.missing.push(json!({"path": rel, "lane": lane, "first": first}));
            self.note("opens_synthesized", 1);
        }
        self.event(when, Event { op: "open", fd: Some(oid), path: Some(rel), flags: Some(vec![flags]), synthesized: true, ..Default::default() });
        Ok(oid)
    }

    pub fn pin(&mut self, oid: usize) {
        if self.first_pass() {
            self.opens[oid].pinned = true;
        }
    }

    /// An append on `oid` written where the file ended, its open's other calls placed too.
    pub fn appended(&mut self, oid: usize) {
        self.pin(oid);
        self.note("append_positions_resolved", 1);
    }

    /// The earliest start so far (the final one in the second pass).
    pub fn t0(&self) -> Option<f64> {
        match &self.plan {
            Some(p) => p.t0,
            None => self.t0,
        }
    }

    fn lane(&mut self, tid: i64) -> usize {
        if let Some(&l) = self.lanes.get(&tid) {
            return l;
        }
        let process = self.process(tid);
        self.processes.push(process);
        self.lanes.insert(tid, self.nlanes);
        self.nlanes += 1;
        self.nlanes - 1
    }

    /// The process `tid` is of: its own, but where a `clone` made it another's thread.
    fn process(&mut self, tid: i64) -> usize {
        *self.process_of.entry(tid).or_insert_with(|| {
            self.nprocesses += 1;
            self.nprocesses - 1
        })
    }

    /// `child` was made by `parent`, its thread or a process: said of a lane that has begun too,
    /// for a child's calls may come before its `clone` returned.
    pub fn cloned(&mut self, child: i64, parent: i64, thread: bool) {
        if !thread {
            return;
        }
        let process = self.process(parent);
        self.process_of.insert(child, process);
        if let Some(&l) = self.lanes.get(&child) {
            self.processes[l] = process;
        }
    }

    /// The task `tid` has ended.
    pub fn lane_ended(&mut self, tid: i64) {
        self.lanes.remove(&tid);
        if let Some((p, t)) = self.process_of.remove(&tid).zip(self.now) {
            self.ends.insert(p, t);
        }
    }

    /// Each lane's process and when it had ended, in the lines' time, None where the trace does not
    /// show it: the header's `processes`; none where every lane is a process of its own, not ended.
    fn lanes_processes(&self) -> Option<Value> {
        let alive: HashSet<usize> = self.process_of.values().copied().collect();
        let end = |p: &usize| self.ends.get(p).filter(|_| !alive.contains(p)).zip(self.t0).map(|(e, t0)| round_ns(e - t0));
        let all: HashSet<&usize> = self.processes.iter().collect();
        (all.len() < self.processes.len() || self.processes.iter().any(|p| end(p).is_some())).then(|| self.processes.iter().map(|p| json!([p, end(p)])).collect())
    }

    /// The path below the root (the root itself is `.`): never absolute, never empty, no `..`,
    /// what the runner accepts (`trace.rs`, `check_path`).
    pub fn rel(&self, path: &str) -> Result<String> {
        if path == self.root || format!("{path}/") == self.root {
            return Ok(".".into());
        }
        match path.strip_prefix(self.root.as_str()) {
            Some(out) if !out.is_empty() && !out.starts_with('/') && !out.split('/').any(|c| c == "..") => Ok(out.to_string()),
            _ => bail!("aeiou-trace export: internal error: {path:?} is not a normalized path under the root {:?}", self.root),
        }
    }

    fn event(&mut self, when: When, mut e: Event) {
        let (tid, issued, done) = when;
        e.lane = self.lane(tid);
        match issued {
            None => {
                self.note(NO_TIMES, 1);
                e.dur = 0;
            }
            Some(iss) => {
                if self.first_pass() && self.t0.is_none_or(|t0| iss < t0) {
                    self.t0 = Some(iss);
                }
                e.dur = done.map_or(0, |d| round_ns(d - iss)).max(0);
            }
        }
        let index = self.events;
        self.events += 1;
        if let Some(fd) = e.fd {
            let lane = e.lane;
            let o = &mut self.opens[fd];
            match o.first_lane {
                None => o.first_lane = Some(lane),
                Some(l) if l != lane => {
                    o.multi = true;
                    // it may have moved the position before a write shown placed by it
                    let (by, append) = (o.of.unwrap_or(fd), o.append);
                    if !append && matches!(e.op, "read" | "write" | "lseek") && self.opens[by].most.is_some_and(|m| m.placed > 0) {
                        self.opens[by].most = None;
                    }
                }
                _ => {}
            }
            let o = &mut self.opens[fd];
            match e.op {
                "read" => o.reads = true,
                "write" | "ftruncate" | "fallocate" => o.writes = true,
                _ => {}
            }
            if e.op == "open" {
                o.line = index;
            } else {
                o.names(e.op);
            }
        }
        match &self.plan {
            None => {
                let left = self.made(index, issued, &e);
                self.learn(issued, &e, left);
            }
            Some(plan) => {
                let at = |issued: Option<f64>| match (issued, plan.t0) {
                    (Some(i), Some(t0)) => round_ns(i - t0),
                    _ => 0,
                };
                let id = |fd: usize| plan.ids.get(fd).copied().unwrap_or(fd);
                let moved = |m: &[Moved]| m.iter().map(|(issued, e)| Event { t: at(*issued), fd: e.fd.map(id), ..e.clone() }).collect::<Vec<_>>();
                let [before, after] = plan.beside.get(&index).map(|b| [moved(&b[0]), moved(&b[1])]).unwrap_or_default();
                self.queue.extend(before);
                if plan.moved.contains(&index) {
                    return;
                }
                e.t = at(issued);
                if let (Some(at), None, Some(fd)) = (e.at, e.offset, e.fd) {
                    if plan.positioned[fd] {
                        e.offset = Some(at);
                    }
                }
                let buffered = |fd: usize| self.opens[fd].cleared && plan.cleared[fd];
                e.buffered = matches!(e.op, "read" | "write") && e.fd.is_some_and(buffered);
                if let Some(ops) = &mut e.ops {
                    ops.iter_mut().for_each(|m| m.buffered = buffered(m.fd));
                    for (j, m) in ops.iter_mut().enumerate() {
                        if let Some(r) = plan.rets.get(&(index, j)) {
                            m.ret = r.clone();
                        }
                        if let Some(at) = plan.ats.get(&(index, j)) {
                            m.offset = *at;
                        }
                    }
                    let mut j = 0;
                    ops.retain(|_| {
                        j += 1;
                        !plan.dropped.contains(&(index, j - 1))
                    });
                    if ops.is_empty() {
                        return;
                    }
                    ops.iter_mut().for_each(|m| m.fd = id(m.fd));
                }
                e.fd = e.fd.map(id);
                self.queue.push(e);
                self.queue.extend(after);
            }
        }
    }

    /// The first pass's bookkeeping of the calls that make a path anew, a `mkdir` and an open with
    /// `O_EXCL` (RC7): one refused with `EEXIST` was refused for what another made, whose own line
    /// comes after when it returned later. That line is then written before the refused ones', and
    /// what they did next; or, where its lane has had a line since, or its directory was made
    /// since (a capture set's nodes' lines, merged by when their calls began), each refused one
    /// that is still its lane's last is written after it. Every lane's lines keep their order.
    /// So too, returned as true, is a call that found a path of the trace's (a `stat`, an open) after the
    /// one that removed or renamed it had returned, but had begun before: it is written before that (RC10).
    fn made(&mut self, index: usize, issued: Option<f64>, e: &Event) -> bool {
        if self.last.len() <= e.lane {
            self.last.resize_with(e.lane + 1, || None);
        }
        let before_it = self.last[e.lane].replace((index, None)).map(|l| l.0);
        let Some(p) = &e.path else { return false };
        let ok = e.ret.is_null();
        if let Some(&(at, end)) = self.left.get(p).filter(|_| ok && looks(e) && !self.own.contains_key(p)) {
            if before(issued, e.lane, end) && before_it.is_none_or(|l| l < at) {
                self.moves.insert(index, ((at, 0, index), (issued, e.clone())));
                return true;
            }
        }
        let met = if ok { self.met(index, issued, e, before_it) } else { None };
        let anew = e.op == "mkdir" || e.op == "open" && e.flags.as_ref().is_some_and(|f| f.contains(&"CREAT") && f.contains(&"EXCL"));
        if anew && e.ret == "EEXIST" && !self.there.contains_key(p) {
            let first = issued.map(|i| i + e.dur as f64 / 1e9);
            self.refused.entry(p.clone()).or_insert(Refused { lines: vec![], first, seen: self.seen.contains(p) }).lines.push(index);
            self.last[e.lane] = Some((index, Some((issued, e.clone()))));
        } else if anew && ok {
            let mut at = met.unwrap_or(index);
            if let Some(Refused { lines, first, seen }) = self.refused.remove(p) {
                let since = before_it.max(p.rsplit_once('/').and_then(|(d, _)| self.there.get(d).copied()));
                if let Some(&f) = lines.iter().find(|&&f| since.is_none_or(|s| f > s)) {
                    at = at.min(f);
                    self.moves.insert(index, ((at, 0, 0), (issued, e.clone())));
                }
                for (i, line) in self.last.iter_mut().flatten() {
                    if *i < at && line.as_ref().is_some_and(|(_, l)| l.path == e.path) && lines.contains(i) {
                        self.moves.insert(*i, (if at < index { (at, 0, *i + 1) } else { (at, 2, *i) }, line.take().unwrap()));
                        *i = at;
                    }
                }
                // begun before the first of them returned, with no removal since: they, and what
                // looked at the path after them, met what this call made
                if !seen && issued.zip(first).is_some_and(|(i, f)| i < f) {
                    self.seen.remove(p);
                }
            }
            self.there.insert(p.clone(), at);
        } else if (ok || e.ret == "ENOENT") && matches!(e.op, "unlink" | "rmdir" | "rename") {
            // what refused the calls before was there until now, and so what is below a directory;
            // and a call that found none is not to come after the one that made it
            for p in e.path.iter().chain(&e.to) {
                forget_under(&mut self.refused, p);
                forget_under(&mut self.there, p);
                forget_under(&mut self.found, p);
            }
            if let Some(to) = e.to.as_ref().filter(|_| ok) {
                self.there.insert(to.clone(), met.unwrap_or(index));
            }
            if let (true, None, Some(i)) = (ok, met, issued) {
                let end = (i + e.dur as f64 / 1e9, e.lane, i);
                for k in under(&self.own, p) {
                    self.left.insert(k, (index, end));
                }
            }
        }
        false
    }

    /// The first pass's bookkeeping of a name another lane found while the call that makes it, a `rename`, a
    /// `mkdir`, or an open with `O_CREAT`, had begun and not returned (RC10): a poller's `stat` of a file
    /// handed over by a rename. Where nothing of a person's can have been there (`empty_at`), and nothing but
    /// such calls has shown it since, they found what this one
    /// made: it is not one `seen`, and its line is written before the first of theirs, which is returned.
    /// Not for an open that keeps what it finds (a log appended to): it may have found another program's.
    /// Not where its lane, what it renames, or a directory it is in has had a line since; nor for an open,
    /// where bytes were found before it returned, which it cannot have written.
    fn met(&mut self, index: usize, issued: Option<f64>, e: &Event, before_it: Option<usize>) -> Option<usize> {
        let p = e.path.as_ref()?;
        let creat = e.op == "open" && !looks(e);
        let mut at = None;
        if creat && keeps(e) {
            self.found.remove(p);
        } else if creat || matches!(e.op, "mkdir" | "rename") {
            let to = e.to.as_ref().unwrap_or(p);
            let keys = if e.op == "rename" { under(&self.found, to) } else { vec![to.clone()] };
            let met: Vec<(String, Found)> = keys.into_iter().filter_map(|k| self.found.get(&k).map(|f| (k.clone(), *f))).filter(|(_, f)| before(issued, e.lane, f.1) && !(creat && f.2)).collect();
            if let Some(first) = met.iter().map(|(_, f)| f.0).min().filter(|_| self.no_other && !self.renames_left_out(to)) {
                let dirs = |p: &str| p.match_indices('/').filter_map(|(i, _)| self.there.get(&p[..i]).copied()).any(|l| l > first);
                let source = e.to.is_some() && under(&self.named, p).iter().any(|k| self.named[k] > first);
                if before_it.is_none_or(|l| l < first) && !source && !dirs(p) && !dirs(to) {
                    for (k, _) in &met {
                        if k == to || self.own.contains_key(&format!("{p}{}", &k[to.len()..])) {
                            self.seen.remove(k);
                        }
                    }
                    self.moves.insert(index, ((first, 0, 0), (issued, e.clone())));
                    at = Some(first);
                }
            }
            self.found.remove(to);
        } else if let (true, Some(i)) = (looks(e), issued) {
            // (one below a directory so found goes as that does)
            let above = || !self.strange(p) && p.match_indices('/').any(|(i, _)| self.found.contains_key(&p[..i]));
            if !self.seen.contains(p) && !self.own.contains_key(p) && (self.empty_at(p, f64::INFINITY, true) || above()) {
                self.found.insert(p.clone(), (index, (i + e.dur as f64 / 1e9, e.lane, i), self.bytes));
            }
        }
        if self.found.is_empty() {
            self.named.clear();
        } else {
            for p in e.path.iter().chain(&e.to) {
                self.named.insert(p.clone(), index);
            }
        }
        at
    }

    /// Whether a name was found that no line has shown made (`met`).
    pub(crate) fn finds(&self) -> bool {
        !self.found.is_empty()
    }

    /// Each open's id in the file, by the line it is written at (`made`); none where no open's
    /// line moved.
    fn ids(&self) -> Vec<usize> {
        if !self.moves.values().any(|(_, (_, e))| e.op == "open") {
            return vec![];
        }
        let mut order: Vec<(Place, usize)> = self.opens.iter().enumerate().map(|(id, o)| (self.moves.get(&o.line).map_or((o.line, 1, 0), |m| m.0), id)).collect();
        order.sort_unstable();
        let mut ids = vec![0; order.len()];
        for (new, (_, old)) in order.into_iter().enumerate() {
            ids[old] = new;
        }
        ids
    }

    /// The first pass's bookkeeping of a line: the creates, in the order the lines come. `left`: it found
    /// what the trace has since removed (`made`).
    fn learn(&mut self, issued: Option<f64>, e: &Event, left: bool) {
        let ok = e.ret.is_null();
        let begun = issued.unwrap_or(f64::NEG_INFINITY);
        let end = (begun + e.dur as f64 / 1e9, e.lane, begun);
        if matches!(e.ret.as_str(), Some("EEXIST" | "EISDIR" | "ETXTBSY" | "ENOTEMPTY")) {
            // refused for what was there
            e.path.iter().chain(&e.to).for_each(|p| self.found(p, issued, e.lane, false));
        }
        if let Some(f) = &mut self.fans {
            e.path.iter().chain(&e.to).for_each(|p| f.see(p));
        }
        let p = e.path.as_deref().unwrap_or_default();
        let has = |f| e.flags.as_ref().is_some_and(|l| l.contains(&f));
        let opened = e.op == "open" && (has("RDONLY") || self.one_node && !has("TRUNC") && !has("EXCL"));
        if ok && !matches!(e.op, "stat" | "access") && !opened {
            e.path.iter().chain(&e.to).for_each(|p| forget_under(&mut self.fresh, p));
        }
        match e.op {
            "open" if ok => {
                let (fd, n) = (e.fd.unwrap(), self.listed);
                self.opens[fd].of = self.fresh.get(p).copied();
                if self.opens[fd].creat {
                    self.make(p, issued, end, has("EXCL"), keeps(e));
                }
                if self.listed > n && !has("EXCL") && !has("TRUNC") {
                    if !self.was_absent(p) {
                        self.unsure.insert(p.to_string());
                    }
                    self.opens[fd].most = Some(Most::default());
                    self.fresh.insert(p.to_string(), fd);
                }
                if has("APPEND") && !has("TRUNC") && self.unsure.contains(p) {
                    self.in_doubt.insert(p.to_string(), ());
                }
                self.found(p, issued, e.lane, left);
            }
            "mkdir" if ok => self.make(p, issued, end, true, false),
            "rename" if ok => self.renamed(p, e.to.as_deref().unwrap_or_default(), issued, end),
            "unlink" | "rmdir" if ok => {
                self.doubt(p, issued, e.lane, true);
                self.shown(p);
                self.own.remove(p);
                self.brought.remove(p);
            }
            "stat" | "access" | "truncate" if ok => self.found(p, issued, e.lane, left),
            "read" | "write" if e.offset.is_none() && e.at.is_some() => self.opens[e.fd.unwrap()].sequential += 1,
            _ => {}
        }
    }

    /// A call showed something at `p`: there before the trace, unless the trace made it.
    fn shown(&mut self, p: &str) {
        if !self.own.contains_key(p) {
            self.seen.insert(p.to_string());
        }
    }

    /// `shown` by a call that opened or looked at it, issued at `issued`: where that was before the
    /// open that is taken to have made it returned, that open may have found it there too.
    fn found(&mut self, p: &str, issued: Option<f64>, lane: usize, left: bool) {
        if self.creates.get(p).is_some_and(|c| !c.2) {
            self.doubt(p, issued, lane, false);
        }
        if !left {
            self.shown(p);
        }
    }

    /// A call through open `oid` showed its file, `path`, to hold `end` bytes or more, no call in flight
    /// that may have put them there. Where that is more than the trace had written, the open taken to have
    /// made it, this one or an earlier, found it there; once it had written any, only where the trace shows
    /// `all` that may have, and has not shown the file to be its own (not `unsure`): what it did not write
    /// is then another program's. Not once a rename was left out, which may have. Or it found the file
    /// empty (`end` 0): nothing in it was a person's.
    pub fn held(&mut self, oid: usize, path: &str, end: i64, all: bool) {
        let Some((p, most)) = self.still_fresh(oid, path).filter(|(p, _)| !self.renames_left_out(p)) else { return };
        if end == 0 && most == 0 && self.fresh[&p] == oid || end > most && (most == 0 || all && self.unsure.contains(&p)) {
            if end == 0 {
                self.unsure.remove(&p);
                self.in_doubt.remove(&p);
            } else {
                // (the name stays one of doubt, which a file renamed there later takes with it)
                self.creates.remove(&p);
                self.own.remove(&p);
                self.fresh.remove(&p);
                self.seen.insert(p);
            }
        }
    }

    /// The file `held` was asked of, still listed and not yet written to, has bytes no call shown done put
    /// there: whatever else tells it from a person's, it is in doubt, unless they may be those of a write of
    /// the trace's in flight (`writing`) and the open is not one to append.
    pub fn bytes_in(&mut self, oid: usize, path: &str, writing: bool) {
        if let Some((p, 0)) = self.still_fresh(oid, path) {
            if self.opens[oid].append || !writing {
                self.in_doubt.insert(p.clone(), ());
            }
            self.unsure.insert(p);
        }
    }

    /// A call showed the file of `bytes_in` to be `end` bytes long, none in flight that changes it: with
    /// every write shown one to append, what it held before them is known. Not by a call one of them returned
    /// in the middle of: the size may be from before it.
    pub fn sized(&mut self, oid: usize, path: &str, end: i64) {
        let Some((p, _)) = self.still_fresh(oid, path) else { return };
        let Some(m) = self.opens[self.opens[oid].of.unwrap_or(oid)].most.filter(|m| m.placed == 0 && !m.last.zip(self.issued).is_some_and(|(w, i)| i < w)) else { return };
        let was = Some(end - m.appended);
        self.sizes.entry(p).and_modify(|s| *s = s.filter(|_| *s == was)).or_insert(was);
    }

    /// The path of open `oid`'s file, where that is one an open of the trace may have made or found,
    /// and the most it can hold by now if that open made it (`Open::most`).
    fn still_fresh(&self, oid: usize, path: &str) -> Option<(String, i64)> {
        let p = self.rel(path).ok().filter(|_| self.first_pass())?;
        let by = self.opens[oid].of.unwrap_or(oid);
        let most = self.opens[by].most?;
        (self.fresh.get(&p) == Some(&by)).then_some((p, most.placed.saturating_add(most.appended)))
    }

    /// A write of `n` bytes at `at` through open `oid`, or where its file, `path`, ended (`append`), in
    /// the most that file can hold. Not told of a position (not `given`) that another lane, or a process the
    /// trace does not show, may have moved, nor after a write of none.
    pub fn wrote(&mut self, oid: usize, path: Option<&str>, append: bool, given: bool, at: i64, n: i64) {
        // whether a descriptor held from before appends is not told, nor one changed since (`appends`)
        let untold = self.opens[oid].synth || self.opens[oid].turned;
        let (by, known) = (self.opens[oid].of.unwrap_or(oid), n > 0 && at >= 0 && (given || !self.opens[oid].multi));
        match &mut self.opens[by].most {
            Some(m) if append && n > 0 && !untold => {
                m.appended = m.appended.saturating_add(n);
                m.last = self.now;
            }
            Some(m) if known && !untold => m.placed = m.placed.max(at.saturating_add(n)),
            m => *m = None,
        }
        self.changed_at(by, path);
    }

    /// Another open than `by` is taken to have made the file at `path` since: which of the two a call through
    /// `by` or an open of its file changed is not told.
    fn changed_at(&mut self, by: usize, path: Option<&str>) {
        if let Some(fresh) = path.and_then(|p| self.rel(p).ok()).and_then(|p| self.fresh.get(&p).copied()).filter(|f| *f != by) {
            self.opens[fresh].most = None;
        }
    }

    /// Whether the position the trace shows open `oid` at may not be where it is.
    pub fn moved_by_others(&self, oid: usize) -> bool {
        self.opens[oid].multi || self.opens[oid].synth
    }

    /// A call was told that `path`, as it named it, is not there, and no call had shown it there.
    pub fn nothing_at(&mut self, path: &str, done: Option<f64>) {
        if let (true, Ok(p)) = (self.first_pass(), self.rel(path)) {
            if !self.seen.contains(&p) && !self.own.contains_key(&p) {
                self.absent.entry(p).or_insert(done.unwrap_or(f64::INFINITY));
            }
        }
    }

    /// Whether a rename that no line has may have brought a person's file to `p`: one of a link the trace
    /// made brought no file (RC12), and is asked about only at the name it took (`linked_over`).
    fn renames_left_out(&self, p: &str) -> bool {
        self.notes.keys().any(|k| k.starts_with("not_exported:rename") && k != LINK_RENAMED) || self.was_traded(p)
    }

    /// A link the trace made was renamed to `path`, which was none: in a replay, which makes no link, what was
    /// there stays, so what the trace makes there later is in doubt, unless it had made or been shown what was there.
    pub fn linked_over(&mut self, path: &str) {
        if let (true, Ok(p)) = (self.first_pass(), self.rel(path)) {
            if !self.seen.contains(&p) && !self.own.contains_key(&p) {
                self.traded.insert(p, true);
            }
        }
    }

    /// Nothing was at `p` before the trace: a call found nothing there, or a directory above it is
    /// of the trace's making. Never where the trace may not show what came there since.
    fn was_absent(&self, p: &str) -> bool {
        self.shows_all && !self.renames_left_out(p) && (self.absent.contains_key(p) || p.match_indices('/').any(|(i, _)| self.own.contains_key(&p[..i])))
    }

    /// A directory's marker was put at `path`.
    pub fn marked(&mut self, path: &str) {
        if let (true, Ok(p)) = (self.first_pass(), self.rel(path.trim_end_matches('/'))) {
            self.marked.insert(p);
        }
    }

    /// The store made the object at `path` itself, by the request `call`.
    pub fn copied(&mut self, path: &str, call: &'static str) {
        if let (true, Ok(p)) = (self.first_pass(), self.rel(path)) {
            self.copied.insert(p, call);
        }
    }

    /// The file at `path`, absolute, is read where only `call`, which no line covers, wrote it.
    pub fn unfilled(&mut self, path: &str, call: &'static str) {
        if let Ok(p) = self.rel(path) {
            self.unfilled.entry(p).or_insert(call);
        }
    }

    /// The file of open `oid`, at `path` where that is told, may have been changed by a call that tells no
    /// bound on what it holds.
    pub fn changed(&mut self, oid: usize, path: Option<&str>) {
        let by = self.opens[oid].of.unwrap_or(oid);
        self.opens[by].most = None;
        self.changed_at(by, path);
    }

    /// `path`, absolute, shown by a call no op covers.
    pub fn shown_at(&mut self, path: &str) {
        if let (true, Ok(p)) = (self.first_pass(), self.rel(path)) {
            self.shown(&p);
        }
    }

    /// `p` made by an open or a `mkdir` that returned at `end.0` on lane `end.1`. An open that would
    /// have opened a file there (not `sure`) made it unless a call showed one there, or it is in a
    /// directory the trace brought there and did not make, whose contents it does not show. `keeps`: it is
    /// such an open and does not cut what is there either. A `mkdir` or an open with `O_EXCL` begun before a
    /// rename that brought something there returned (RC10) may have made what that replaced or moved on.
    fn make(&mut self, p: &str, issued: Option<f64>, end: End, sure: bool, keeps: bool) {
        if self.was_traded(p) {
            self.brought.remove(p);
        } else if sure {
            if self.taken.get(p).is_some_and(|e| before(issued, end.1, *e)) {
                return;
            }
            self.brought.remove(p);
        } else {
            let strange = || p.char_indices().filter(|c| c.1 == '/').map(|c| &p[..c.0]).chain([p]).rev().find_map(|d| if self.brought.contains_key(d) { Some(true) } else { self.own.contains_key(d).then_some(false) });
            if self.own.contains_key(p) || self.seen.contains(p) || !self.brought.is_empty() && strange() == Some(true) {
                return;
            }
        }
        self.own.insert(p.to_string(), end);
        self.list(p, end, sure, keeps);
    }

    /// `p`, made by the trace, is what `--clean-namespaces` may remove, unless an earlier call
    /// found one there (an atomic replace of a file the application had read), or it is at or below
    /// a path of `gone`: `mv out out.old; mkdir out; >out/a` over an `out/a` that was there. At one exchanged
    /// it is in doubt: a replay exchanges nothing, and a person's may still be there.
    fn list(&mut self, p: &str, end: End, sure: bool, keeps: bool) {
        if self.was_traded(p) {
            self.seen.remove(p);
            self.in_doubt.insert(p.to_string(), ());
        }
        let unknown = || !self.gone.is_empty() && p.char_indices().filter(|c| c.1 == '/').map(|c| &p[..c.0]).chain([p]).any(|d| self.gone.contains(d));
        if !self.seen.contains(p) && !self.creates.contains_key(p) && !unknown() {
            self.listed += 1;
            self.creates.insert(p.to_string(), (self.listed, end, sure, keeps));
        }
    }

    /// Whether `p`, or a directory above it, was exchanged, and it is not an input: one shown there before, or
    /// at any time where neither side was the trace's.
    fn was_traded(&self, p: &str) -> bool {
        !self.traded.is_empty() && !self.inputs.contains(p) && p.match_indices('/').map(|(i, _)| &p[..i]).chain([p]).any(|d| self.traded.get(d).is_some_and(|held| *held || !self.seen.contains(p)))
    }

    /// Whether a rename ever brought what the trace had not made to `p`, or to a directory above it.
    fn strange(&self, p: &str) -> bool {
        !self.taken.is_empty() && p.match_indices('/').map(|(i, _)| &p[..i]).chain([p]).any(|d| self.taken.contains_key(d))
    }

    /// What proves that nothing of a person's can have been at `p` at time `at` or since (RC10), asked where
    /// the trace shows every call that may put something there and has none in flight (`alone`, `no_other`):
    /// (1) at a time before `at` nothing was there but what the trace made: a call had been told that nothing
    /// is at `p`, or one of the trace's had returned that made `p` itself (not an open that keeps what is
    /// there), or made a directory above it, which was empty then; (2) no call has shown something there
    /// since that the trace had not made; and (3) no rename has ever brought such a thing there, in a
    /// directory above it neither. (Not by what a call was told, where not `telling`.) What a program the trace does not show put there after (1) is not told.
    fn empty_at(&self, p: &str, at: f64, telling: bool) -> bool {
        let made = |d: &str| self.own.get(d).is_some_and(|e| e.0 <= at) || !self.seen.contains(d) && self.creates.get(d).is_some_and(|c| c.1.0 <= at);
        let above = || p.match_indices('/').rev().map(|(i, _)| &p[..i]).find(|d| made(d) || self.seen.contains(*d)).is_some_and(made);
        let told = || telling && self.absent.get(p).is_some_and(|a| *a <= at) || self.creates.get(p).is_some_and(|c| !c.3 && c.1.0 <= at);
        !self.seen.contains(p) && !self.strange(p) && !self.renames_left_out(p) && (told() || above())
    }

    /// Whether a call issued at `issued` on `lane` may have met another `p` than the one made by a call that
    /// returned at `end`: it had begun by then, and `p` is not shown to have been empty as it began (RC10: of
    /// several processes that poll for a file, one's `stat` in flight as it is made took it off the list),
    /// or was made by an open that keeps what it finds. One that `takes` what is there away, and succeeded,
    /// found something: where the call that made `p` began after it, a call told before that nothing was there
    /// does not say what (another program's file, made since).
    fn may_precede(&self, p: &str, issued: Option<f64>, lane: usize, end: End, takes: bool) -> bool {
        before(issued, lane, end) && !(self.alone && self.creates.get(p).is_none_or(|c| !c.3) && issued.is_some_and(|i| self.empty_at(p, i, !takes || end.2 <= i)))
    }

    /// Whether `may_precede` may be asked of a call on `p` issued at `issued`, and below it where it takes `p` away.
    pub(crate) fn overlaps(&self, p: &str, issued: Option<f64>, takes: bool) -> bool {
        let (Some(i), Ok(p), true) = (issued, self.rel(p), self.first_pass()) else { return false };
        let met = |k: &str| self.creates.get(k).is_some_and(|c| c.1.0 > i) || self.own.get(k).is_some_and(|e| e.0 > i);
        met(&p) || takes && (under(&self.creates, &p).iter().any(|k| met(k)) || under(&self.own, &p).iter().any(|k| met(k)))
    }

    /// `p` was removed or renamed by a call issued at `issued`: where that was before the call that
    /// first made it returned, it may have been one there before; and so each path below it.
    fn doubt(&mut self, p: &str, issued: Option<f64>, lane: usize, takes: bool) {
        for k in under(&self.creates, p) {
            if self.may_precede(&k, issued, lane, self.creates[&k].1, takes) {
                self.creates.remove(&k);
                self.own.remove(&k);
                self.seen.insert(k);
            }
        }
    }

    /// Where what came to `names` by a rename that began at `since` and returns now may be instead, by the
    /// renames that returned meanwhile, each with the end of the last of those. Renames that overlapped may have
    /// been done in another order than they returned in: what one brought is looked for again among those it did
    /// not follow for certain, until nothing new comes, or as often as renames in flight are ever in a chain.
    fn carried_on(&self, names: Vec<String>, since: f64) -> Vec<(String, f64)> {
        let mut at: Vec<(String, f64, f64)> = names.into_iter().map(|k| (k, 0.0, 0.0)).collect();
        let (mut all, mut known) = (vec![], HashSet::new());
        for _ in 0..16 {
            for (from, to, end, begun) in self.carried.range(self.carried.partition_point(|c| c.2 <= since)..) {
                for i in 0..at.len() {
                    let (k, _, after) = &at[i];
                    if end <= after {
                        continue;
                    }
                    if let Some(r) = k.strip_prefix(from.as_str()).filter(|r| r.is_empty() || r.starts_with('/')) {
                        at[i] = (format!("{to}{r}"), *end, *begun);
                    } else if from.strip_prefix(k.as_str()).is_some_and(|r| r.starts_with('/')) {
                        // something in it
                        at.push((to.clone(), *end, *begun));
                    }
                }
            }
            at.retain(|k| k.1 > 0.0 && known.insert((k.0.clone(), k.1.to_bits())));
            if at.is_empty() {
                break;
            }
            all.extend(at.iter().map(|k| (k.0.clone(), k.1)));
        }
        all
    }

    /// What a rename that returned at `end` brought to `p` may not be the trace's, whatever was listed there
    /// by it. Not where the trace has made `p` anew since, or removed it.
    fn disown(&mut self, p: &str, end: f64) {
        let listed = self.creates.contains_key(p);
        if self.own.get(p).map_or(listed, |e| e.0 != end) {
            return;
        }
        if (self.seen.insert(p.to_string()) || listed) && !self.moved_to.iter().any(|m| m == p) {
            self.moved_to.push(p.to_string());
        }
        for k in under(&self.creates, p) {
            self.creates.remove(&k);
            self.seen.insert(k);
        }
        forget_under(&mut self.own, p);
        self.brought.insert(p.to_string(), ());
        self.taken.insert(p.to_string(), (end, usize::MAX, end));
    }

    /// `path` and `to` exchanged, or otherwise renamed by a flag no line has (`RENAME_EXCHANGE`, RC10): what
    /// was at either, and below it, is at the other, as no replay does. Where not all of both is the trace's,
    /// what is listed at them may now be a person's: it is in doubt, and so is what is made there later, but
    /// at a name a call had shown there before: an input, which is in no list (`was_traded`).
    pub fn exchanged(&mut self, when: When, path: &str, to: Option<&str>) {
        let (tid, Some(issued), true) = (when.0, when.1, self.first_pass()) else { return };
        let end = (when.2.unwrap_or(issued), self.lane(tid), issued);
        let names: Vec<String> = [Some(path), to].into_iter().flatten().filter_map(|p| self.rel(p).ok()).collect();
        let doubtful = |k: &String| self.in_doubt.contains_key(k) || self.unsure.contains(k);
        let whole = |p: &String| self.own.get(p).is_some_and(|e| !self.may_precede(p, Some(issued), end.1, *e, true)) && under(&self.brought, p).is_empty() && !under(&self.creates, p).iter().any(doubtful);
        if self.alone && names.len() == 2 && names.iter().all(whole) {
            return;
        }
        for (k, end) in self.carried_on(names.clone(), issued) {
            self.disown(&k, end);
        }
        let held = names.iter().any(|p| !under(&self.creates, p).is_empty() || !under(&self.own, p).is_empty());
        for p in names {
            if held && self.traded.get(&p) != Some(&true) {
                let below = self.seen.range(format!("{p}/")..format!("{p}0"));
                self.inputs.extend(self.seen.get(&p).into_iter().chain(below).filter(|k| !self.creates.contains_key(*k)).cloned());
            }
            for k in under(&self.creates, &p) {
                self.in_doubt.insert(k, ());
            }
            forget_under(&mut self.own, &p);
            forget_under(&mut self.fresh, &p);
            *self.traded.entry(p).or_default() |= held;
        }
    }

    /// `p` renamed to `to`. What the trace made goes there as its own, and is listed there, each
    /// path below a directory too; anything else is still what was there before the trace, which
    /// `--clean-namespaces` must not remove, and `to` one the run needs absent (`moved_to`). So is what the
    /// trace made at `p` where this call may have moved what was there before it (RC10: `mv out out.old` that
    /// returns after another process's `mkdir out`); and
    /// what this one brings where another, which returned first, may have replaced it since. And what this one
    /// brought that is not the trace's, or is in doubt, may have been moved on before it returned: so is each
    /// name it may have come to. (One that is refused, a worker's that lost a file to another, brought nothing.)
    fn renamed(&mut self, p: &str, to: &str, issued: Option<f64>, end: End) {
        self.doubt(p, issued, end.1, true);
        let replaced = self.taken.get(to).is_some_and(|e| before(issued, end.1, *e));
        let mine = self.own.get(p).is_some_and(|e| !self.may_precede(p, issued, end.1, *e, true));
        self.shown(p);
        if p == to {
            return;
        }
        if let Some(i) = issued.filter(|i| self.carried.back().is_some_and(|c| c.2 > *i)) {
            let at = |k: String| format!("{to}{}", &k[p.len()..]);
            let strange = if mine { under(&self.brought, p) } else { vec![p.to_string()] };
            for (k, end) in self.carried_on(strange.into_iter().map(at).collect(), i) {
                self.disown(&k, end);
            }
            let doubtful = under(&self.creates, p).into_iter().filter(|k| self.in_doubt.contains_key(k) || self.unsure.contains(k));
            for (k, _) in self.carried_on(doubtful.map(at).collect(), i) {
                self.in_doubt.insert(k, ());
            }
        }
        while self.carried.front().is_some_and(|c| c.2 <= self.begun) {
            self.carried.pop_front();
        }
        if self.begun < end.0 {
            self.carried.push_back((p.to_string(), to.to_string(), end.0, issued.unwrap_or(end.0)));
        }
        if !mine {
            // an open that would have opened a file there may have: it goes with the directory
            for k in under(&self.creates, p).into_iter().filter(|k| !self.creates[k].2).collect::<Vec<_>>() {
                self.creates.remove(&k);
                self.own.remove(&k);
                self.seen.insert(k);
            }
            self.gone.insert(p.to_string());
        }
        let at = |k: &str| format!("{to}{}", &k[p.len()..]);
        let doubtful: Vec<String> = under(&self.in_doubt, p).iter().filter(|k| self.own.contains_key(*k)).map(|k| at(k)).collect();
        let sure: Vec<bool> = under(&self.own, p).iter().map(|k| !self.may_precede(k, issued, end.1, self.own[k], true)).collect();
        let own: Vec<(String, End)> = under(&self.own, p).into_iter().zip(sure).map(|(k, sure)| (at(&k), self.own.remove(&k).unwrap(), sure && !replaced)).filter(|o| o.2).map(|o| (o.0, o.1)).collect();
        let brought: Vec<String> = under(&self.brought, p).iter().map(|k| at(k)).collect();
        let taken: Vec<String> = under(&self.taken, p).iter().map(|k| at(k)).collect();
        self.taken.extend(taken.into_iter().map(|k| (k, end)));
        for k in [p, to] {
            forget_under(&mut self.brought, k);
        }
        forget_under(&mut self.own, to);
        // what was listed at the new name and below it is there no more
        let here: HashSet<&str> = own.iter().map(|o| o.0.as_str()).collect();
        let listed = self.creates.contains_key(to);
        // (but what the trace's own, with nothing else in it, replaced, was the trace's, removed by then:
        // a replay stopped before that leaves it, RC13)
        // (RC13: not where that directory was not the trace's, which may have held a person's file of a name listed)
        let whole = listed && here.contains(to) && brought.is_empty();
        for k in under(&self.creates, to).into_iter().filter(|k| !whole && !here.contains(k.as_str())) {
            self.creates.remove(&k);
        }
        self.brought.extend(brought.into_iter().map(|k| (k, ())));
        if !here.contains(to) {
            // (listed until now: the run needs it absent whatever was shown there since)
            if self.seen.insert(to.to_string()) || listed && !self.moved_to.iter().any(|m| m == to) {
                self.moved_to.push(to.to_string());
            }
            self.brought.insert(to.to_string(), ());
            self.taken.insert(to.to_string(), end);
        }
        for k in doubtful {
            self.in_doubt.insert(k, ());
        }
        for (k, _) in own {
            self.list(&k, end, true, false);
            self.own.insert(k, end);
        }
    }

    pub fn open(&mut self, when: When, path: &str, flags: &str, mode: Option<&str>, err: Option<&str>) -> Result<Option<usize>> {
        // an `O_PATH` open is a handle on the path that reads and writes nothing, an `O_TMPFILE`
        // one makes an unnamed file in the directory it names: neither is written as an open
        // of the file or the directory (FS_API_SWEEP.md S-10)
        if let Some(kind) = flags.split('|').find_map(|f| match f {
            "O_PATH" => Some("O_PATH"),
            "O_TMPFILE" | "__O_TMPFILE" => Some("O_TMPFILE"),
            _ => None,
        }) {
            self.note("calls_not_exported", 1);
            self.note(&format!("not_exported:open:{kind}"), 1);
            return Ok(None);
        }
        let mut names: Vec<&'static str> = Vec::new();
        for f in flags.split('|') {
            match open_flag(f) {
                Some(n) => names.push(n),
                None if !f.is_empty() && f != "O_LARGEFILE" => self.note(&format!("open_flags_dropped:{f}"), 1),
                None => {}
            }
        }
        if !names.iter().any(|n| matches!(*n, "RDONLY" | "WRONLY" | "RDWR")) {
            names.insert(0, "RDONLY"); // O_RDONLY is 0 and strace prints it, but be sure
        }
        let rel = self.rel(path)?;
        if (names.contains(&"CREAT") || names.contains(&"TRUNC")) && rel == "." {
            // the runner refuses a trace that changes --root itself: the open is left out, and
            // the calls on its descriptor with it
            self.note("calls_not_exported", 1);
            self.note("not_exported:open:creates or truncates the root", 1);
            return Ok(None);
        }
        let oid = self.opens.len();
        self.opens.push(Open { creat: names.contains(&"CREAT") && err.is_none(), append: names.contains(&"APPEND"), direct: names.contains(&"DIRECT"), ..Default::default() });
        let mode = mode.filter(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit())).and_then(|m| u32::from_str_radix(m, 8).ok());
        self.event(when, Event { op: "open", fd: Some(oid), path: Some(rel), flags: Some(names), mode, ret: ret_of(Value::Null, err), ..Default::default() });
        Ok(Some(oid))
    }

    /// `O_DIRECT` taken off open `oid` (`F_SETFL`), or put `on` it. The reads and writes after the first are
    /// marked, and the run takes it off its descriptor too; an open it is put on again is marked
    /// nowhere, for the run never puts it on (`FS_API_SWEEP.md` S-2).
    pub fn direct(&mut self, oid: usize, on: bool) {
        let o = &mut self.opens[oid];
        o.again |= on && o.cleared;
        o.cleared |= o.direct && !on;
    }

    /// `F_SETFL` on open `oid`, its file at `path`: where that makes its writes appends, or no more, where
    /// they go is not followed.
    pub fn appends(&mut self, oid: usize, path: Option<&str>, on: bool) {
        if self.opens[oid].append == on {
            return;
        }
        self.opens[oid].turned = true;
        if self.opens[self.opens[oid].of.unwrap_or(oid)].most.is_some_and(|m| m.placed > 0 || m.appended > 0) {
            self.changed(oid, path);
        }
    }

    /// An op on an open; `fields` its own (`offset`, `whence`, `len`, `advice`, `request`).
    pub fn op(&mut self, when: When, op: &'static str, oid: usize, err: Option<&str>, ret: Value, fields: Vec<(&str, Value)>) {
        let mut e = Event { op, fd: Some(oid), ret: ret_of(ret, err), ..Default::default() };
        for (k, v) in fields {
            match k {
                "offset" => e.offset = v.as_i64(),
                "len" => e.len = v.as_i64(),
                "whence" => e.whence = v.as_str().map(str::to_string),
                "advice" => e.advice = v.as_str().and_then(advice),
                "request" => e.request = v.as_str().map(str::to_string),
                "falloc" => e.falloc = v.as_array().map(|a| a.iter().filter_map(|x| FallocFlag::from_name(x.as_str()?)).map(FallocFlag::name).collect()),
                _ => {}
            }
        }
        self.event(when, e);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn data(&mut self, when: When, kind: &'static str, oid: usize, offset: i64, length: i64, positioned: bool, ret: i64, err: Option<&str>) {
        let e = Event {
            op: kind,
            fd: Some(oid),
            len: Some(length),
            ret: ret_of(json!(ret.max(0)), err),
            offset: positioned.then_some(offset),
            at: Some(offset),
            ..Default::default()
        };
        self.event(when, e);
    }

    /// An `mmap` of a range as one read of it, `n` bytes of it the file's as far as the trace knows.
    pub fn mapping(&mut self, when: When, oid: usize, offset: i64, length: i64, n: i64) {
        let e = Event { op: "read", fd: Some(oid), len: Some(length), ret: ret_of(json!(n), None), offset: Some(offset), at: Some(offset), mapped: true, ..Default::default() };
        self.event(when, e);
    }

    /// An `io_submit`'s requests as one line; the handles name each member for its result.
    pub fn submit(&mut self, when: When, members: &[(&'static str, usize, i64, i64)]) -> Vec<(usize, usize)> {
        let lane = self.lane(when.0);
        let mut ops = Vec::new();
        for (op, oid, off, nbytes) in members {
            if *op != "read" {
                self.changed(*oid, None);
            }
            let o = &mut self.opens[*oid];
            o.names(op);
            if *op == "read" {
                o.reads = true;
            } else {
                o.writes = true;
            }
            match o.first_lane {
                None => o.first_lane = Some(lane),
                Some(l) if l != lane => o.multi = true,
                _ => {}
            }
            // `ret` is filled when the result is reaped; a result the trace never shows is
            // taken as complete, as the metrics take it
            ops.push(Member { op, fd: *oid, offset: *off, len: *nbytes, ret: json!(nbytes), buffered: false });
        }
        let index = self.events;
        let n = ops.len();
        self.submits.insert(index, n);
        self.event(when, Event { op: "submit", ops: Some(ops), ..Default::default() });
        (0..n).map(|j| (index, j)).collect()
    }

    /// A member's result, reaped after its line.
    pub fn member_ret(&mut self, member: (usize, usize), ret: Value) {
        if self.first_pass() {
            self.rets.insert(member, ret);
        }
    }

    /// Where an append went that only its service told (a POSIX AIO request's).
    pub fn member_at(&mut self, member: (usize, usize), at: i64) {
        if self.first_pass() {
            self.ats.insert(member, at);
            self.note("append_positions_resolved", 1);
        }
    }

    /// A member the trace shows was never done (a POSIX AIO request refused, canceled, or never
    /// served): left out of its line, and a line left with none left out.
    pub fn member_dropped(&mut self, member: (usize, usize)) {
        if self.first_pass() {
            self.dropped.insert(member);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fd_op(&mut self, when: When, kind: &'static str, call: &str, oid: usize, a: &[String], ret: i64, err: Option<&str>) {
        let int = |i: usize| a.get(i).and_then(|x| int0(x));
        // refused before anything was done to the file
        let refused = matches!(err, Some("EBADF" | "EINVAL" | "EPERM" | "EFBIG" | "EOPNOTSUPP"));
        if matches!(kind, "ftruncate" | "fallocate") && !refused || kind == "ioctl" && !a.get(1).is_some_and(|r| asks(r)) {
            self.changed(oid, None); // one left out below too
        }
        let mut fields: Vec<(&str, Value)> = Vec::new();
        let unparsed = |s: &mut Self| {
            s.note("calls_not_exported", 1);
            s.note(&format!("not_exported:{call}:unparsed"), 1);
        };
        match kind {
            "ftruncate" => match int(1) {
                Some(l) => fields.push(("len", json!(l))),
                None => return unparsed(self),
            },
            "fallocate" => match (int(2), int(3)) {
                (Some(o), Some(l)) => {
                    // the mode is the call: a hole punched, a range collapsed, is never replayed
                    // as an allocation (DESIGN_REVIEW.md §3.92); one this exporter cannot name
                    // is left out, noted, never changed
                    let Some(mode) = a.get(1).and_then(|m| falloc_mode(m)) else {
                        self.note("calls_not_exported", 1);
                        self.note(&format!("not_exported:{call}:mode {}", a.get(1).map(String::as_str).unwrap_or("")), 1);
                        return;
                    };
                    fields.push(("offset", json!(o)));
                    fields.push(("len", json!(l)));
                    if !mode.is_empty() {
                        fields.push(("falloc", json!(mode)));
                    }
                }
                _ => return unparsed(self),
            },
            "fadvise" => {
                let Some(name) = a.get(3) else { return unparsed(self) };
                if advice(name).is_none() {
                    self.note("calls_not_exported", 1);
                    self.note(&format!("not_exported:{call}:{name}"), 1);
                    return;
                }
                match (int(1), int(2)) {
                    (Some(o), Some(l)) => {
                        fields.push(("offset", json!(o)));
                        fields.push(("len", json!(l)));
                        fields.push(("advice", json!(name)));
                    }
                    _ => return unparsed(self),
                }
            }
            "ioctl" => {
                let req = a.get(1).map(|x| x.split(' ').next().unwrap_or("").to_string()).unwrap_or_default();
                if !IOCTLS.contains(&req.as_str()) {
                    self.note("calls_not_exported", 1);
                    self.note(&format!("not_exported:ioctl:{}", if req.is_empty() { "?" } else { &req }), 1);
                    return;
                }
                fields.push(("request", json!(req)));
            }
            _ => {}
        }
        // a listing's entries are not known from the trace: not checked
        let ret = if kind == "readdir" { Value::Null } else { json!(ret) };
        self.op(when, kind, oid, err, ret, fields);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn path_op(&mut self, when: When, kind: &'static str, call: &str, path: &str, a: &[String], pi: usize, to: Option<&str>, err: Option<&str>) -> Result<()> {
        let rel = self.rel(path)?;
        let to_rel = to.map(|t| self.rel(t)).transpose()?;
        if !matches!(kind, "stat" | "access") && (rel == "." || to_rel.as_deref() == Some(".")) {
            // `mkdir` of the root (an `os.makedirs(..., exist_ok=True)`), its `rmdir`: the runner
            // refuses a trace that changes --root itself, whatever the call returned
            self.note("calls_not_exported", 1);
            self.note(&format!("not_exported:{kind}:the root itself"), 1);
            return Ok(());
        }
        let mut e = Event { op: kind, path: Some(rel), ret: ret_of(Value::Null, err), ..Default::default() };
        if kind == "rename" {
            match to_rel {
                Some(t) => e.to = Some(t),
                None => {
                    self.note("calls_not_exported", 1);
                    self.note("not_exported:rename:destination outside the root", 1);
                    return Ok(());
                }
            }
        } else if kind == "truncate" {
            // the new size: a truncate is the filesystem's work of taking a file's extents apart
            // and reclaiming their space, never left out (DESIGN_REVIEW.md §3.92)
            match a.get(pi + 1).and_then(|x| int0(x)) {
                Some(n) => e.len = Some(n),
                None => {
                    self.note("calls_not_exported", 1);
                    self.note(&format!("not_exported:{call}:unparsed"), 1);
                    return Ok(());
                }
            }
        } else if kind == "access" {
            // the mode strace spells, `F_OK` or the permissions joined by `|`
            let names: Option<Vec<&'static str>> = a.get(pi + 1).map(|m| m.trim().split('|').map(|f| match f.trim() {
                "F_OK" => Some("F_OK"),
                "R_OK" => Some("R_OK"),
                "W_OK" => Some("W_OK"),
                "X_OK" => Some("X_OK"),
                _ => None,
            }).collect::<Option<Vec<_>>>()).flatten();
            match names {
                Some(n) => e.falloc = Some(n),
                None => {
                    self.note("calls_not_exported", 1);
                    self.note(&format!("not_exported:{call}:unparsed"), 1);
                    return Ok(());
                }
            }
        } else if kind == "mkdir" {
            if let Some(m) = a.get(pi + 1).filter(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit())) {
                e.mode = u32::from_str_radix(m, 8).ok();
            }
        }
        self.event(when, e);
        Ok(())
    }

    /// A path op with no open, from an object log (a HEAD's stat, a DELETE's unlink).
    pub fn path_event(&mut self, when: When, op: &'static str, path: &str, err: Option<&str>) -> Result<()> {
        let rel = self.rel(path)?;
        self.event(when, Event { op, path: Some(rel), ret: ret_of(Value::Null, err), ..Default::default() });
        Ok(())
    }

    pub(crate) fn ahead(&mut self) -> Ahead {
        let ids = self.ids();
        let late = self.opens.iter().enumerate().filter(|(_, o)| o.late).map(|(i, o)| (ids.get(i).copied().unwrap_or(i) as i64, o.named)).collect();
        Ahead { late, fans: self.fans.take().map(crate::digest::FansSeen::fans).unwrap_or_default() }
    }

    /// At the end of the trace: what a rename or a removal by a link's name took may have been a person's
    /// file at one of `names`, where the trace then made one; `all`: it may have been moved on since.
    pub fn doubt_names(&mut self, names: &[String], all: bool) {
        let doubt: Vec<String> = if all { self.creates.keys().cloned().collect() } else { names.iter().filter_map(|n| self.rel(n).ok()).flat_map(|n| under(&self.creates, &n)).collect() };
        self.in_doubt.extend(doubt.into_iter().map(|k| (k, ())));
    }

    /// The end of the first pass: the plan of the second, and the header.
    pub fn finish(&self, root: &str, source: &str, source_notes: &BTreeMap<String, u64>) -> (Plan, Value) {
        let mut notes = self.notes.clone();
        let shared: u64 = self.opens.iter().filter(|o| o.multi).map(|o| o.sequential).sum();
        if shared > 0 {
            notes.insert("shared_positions_resolved".into(), json!(shared));
        }
        for (k, v) in source_notes {
            notes.entry(k.clone()).or_insert(json!(v));
        }
        let synth = self.opens.iter().enumerate().filter(|(_, o)| o.synth).map(|(i, o)| (i, match (o.reads, o.writes) { (_, false) => "RDONLY", (false, true) => "WRONLY", (true, true) => "RDWR" })).collect();
        let mut moves: Vec<&(Place, Moved)> = self.moves.values().collect();
        moves.sort_by_key(|m| m.0);
        let mut beside: HashMap<usize, [Vec<Moved>; 2]> = HashMap::new();
        for ((at, side, _), m) in moves {
            beside.entry(*at).or_default()[usize::from(*side == 2)].push(m.clone());
        }
        let plan = Plan { t0: self.t0, positioned: self.opens.iter().map(|o| o.multi || o.pinned).collect(), cleared: self.opens.iter().map(|o| o.cleared && !o.again).collect(), rets: self.rets.clone(), ats: self.ats.clone(), dropped: self.dropped.clone(), synth, beside, moved: self.moves.keys().copied().collect(), ids: self.ids() };
        let mut creates: Vec<(&String, usize)> = self.creates.iter().map(|(p, c)| (p, c.0)).collect();
        creates.sort_unstable_by_key(|c| c.1);
        // a rename or a removal by a link's name, left out, may have taken a person's file, whose name, or
        // one it came to since, the trace then made: none is surely its own (RC13)
        let lost = source_notes.contains_key(crate::strace::LINKED_TAKES);
        let (doubt, sure): (Vec<_>, Vec<_>) = creates.into_iter().partition(|c| lost || self.in_doubt.contains_key(c.0));
        let header = json!({
            "aeiou_trace": TRACE_FORMAT,
            "source": source,
            "root": root,
            "lanes": self.nlanes,
            "lines": self.events - self.submits.iter().filter(|(i, n)| (0..**n).all(|j| self.dropped.contains(&(**i, j)))).count(),
            "opens": self.opens.len(),
            "creates": sure.iter().map(|c| c.0).collect::<Vec<_>>(),
            "notes": notes,
        });
        let mut header = header;
        if let Some(p) = self.lanes_processes() {
            header["processes"] = p;
        }
        if !self.moved_to.is_empty() {
            header["moved_to"] = json!(self.moved_to);
        }
        if !doubt.is_empty() {
            header["in_doubt"] = json!(doubt.iter().map(|c| c.0).collect::<Vec<_>>());
            let sizes: serde_json::Map<String, Value> = doubt.iter().filter_map(|c| Some((c.0.clone(), json!(self.sizes.get(c.0).copied().flatten().filter(|n| *n > 0)?)))).collect();
            if !sizes.is_empty() {
                header["in_doubt_sizes"] = json!(sizes);
            }
        }
        if !self.unfilled.is_empty() {
            header["unfilled"] = self.unfilled.iter().map(|(p, c)| json!({"path": p, "call": c})).collect();
        }
        if !self.marked.is_empty() {
            header["marked"] = json!(self.marked);
        }
        if !self.copied.is_empty() {
            header["copied"] = json!(self.copied);
        }
        if self.stores.len() > 1 {
            header["stores"] = json!(self.stores);
        }
        if !self.missing.is_empty() {
            header["missing_opens"] = json!(self.missing);
        }
        (plan, header)
    }
}

/// What an export wrote.
#[derive(Debug, Clone)]
pub struct Summary {
    pub header: Value,
    /// The lines after the header; nothing is written when there are none.
    pub lines: usize,
    pub sha256: String,
    pub seen: Seen,
}

/// The source of an input, opened once per pass.
pub type Opener<'a> = dyn Fn() -> std::io::Result<Box<dyn BufRead + 'a>> + 'a;

/// Write `header` and then the lines `pass` makes, hashing what is written.
pub fn write_file(out: &mut dyn Write, header: &Value, pass: impl FnOnce(&mut dyn FnMut(Vec<Event>) -> Result<()>) -> Result<()>) -> Result<String> {
    let mut h = Sha256::new();
    let mut buf = serde_json::to_vec(header)?;
    buf.push(b'\n');
    h.update(&buf);
    out.write_all(&buf)?;
    let mut write = |events: Vec<Event>| -> Result<()> {
        buf.clear();
        for e in &events {
            e.write(&mut buf);
            buf.push(b'\n');
        }
        h.update(&buf);
        out.write_all(&buf)?;
        Ok(())
    };
    pass(&mut write)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Export an strace: the calls on paths under `root`, written relative to it.
pub fn strace(open: &Opener, root: &str, exclude: &[String], cwd: Option<&str>, out: &mut dyn Write) -> Result<Summary> {
    strace_with_metrics(open, root, exclude, cwd, &[], None, None, None, out).map(|(s, _)| s)
}

/// The bytes of trace lines the metrics reader is sent at a time.
const BATCH: usize = 1 << 20;

/// An export whose first pass also reads the strace as `aeiou-trace metrics` does, under
/// `metrics` (its roots, exclusions, and directory this export's): the metrics document, the
/// strace's own, beside the summary. A tracer of its own, since instances and the notes of
/// either must not change the other. `ahead`, when given, holds the first pass's before the first line
/// is written. `incomplete`, why the capture the strace is of is not whole, is said in the
/// header's notes.
#[allow(clippy::too_many_arguments)]
pub fn strace_with_metrics(open: &Opener, root: &str, exclude: &[String], cwd: Option<&str>, links: &[(i64, Vec<strace::Link>)], metrics: Option<&strace::Opts>, ahead: Option<&std::cell::RefCell<Ahead>>, incomplete: Option<&str>, out: &mut dyn Write) -> Result<(Summary, Option<Value>)> {
    let o = strace::Opts { roots: vec![root.to_string()], exclude: exclude.to_vec(), cwd: cwd.map(str::to_string), links: links.to_vec(), ..Default::default() };
    let mo = metrics.map(|m| strace::Opts { roots: o.roots.clone(), exclude: o.exclude.clone(), cwd: o.cwd.clone(), links: o.links.clone(), ..m.clone() });
    let root = normpath(root);
    let mut metrics_doc = None;
    let mut ex = Exporter::new(&root);
    if let Some(why) = incomplete {
        ex.notes.insert(strace::CAPTURE_INCOMPLETE.into(), json!(why));
    }
    ex.fans = ahead.map(|_| Default::default());
    let mut t = Tracer::new(&o, false, Some(ex));
    match &mo {
        None => t.feed(open()?)?,
        Some(mo) => {
            // on a thread of its own, fed the lines in batches: the export's pass is not slowed
            // by a second parse of every line
            let (tx, rx) = std::sync::mpsc::sync_channel::<String>(8);
            let doc = std::thread::scope(|sc| {
                let reader = std::thread::Builder::new().spawn_scoped(sc, move || -> Result<Value> {
                    let mut mt = Tracer::new(mo, true, None);
                    for batch in rx {
                        for line in batch.split_terminator('\n') {
                            mt.feed_line(line)?;
                        }
                    }
                    mt.finish()?;
                    Ok(strace::metrics_document(&mt, mo))
                });
                let reader = reader.map_err(|e| crate::run::refused_thread("the reader of the metrics", e))?;
                let mut batch = String::with_capacity(BATCH);
                let fed = for_each_line(open()?, |line| {
                    t.feed_line(line)?;
                    batch.push_str(line.strip_suffix('\n').unwrap_or(line));
                    batch.push('\n');
                    if batch.len() >= BATCH {
                        // a send fails only when the reader stopped, on an error its join returns
                        let _ = tx.send(std::mem::replace(&mut batch, String::with_capacity(BATCH)));
                    }
                    Ok(())
                });
                if !batch.is_empty() {
                    let _ = tx.send(batch);
                }
                drop(tx);
                let doc = reader.join().map_err(|_| anyhow!("the metrics reader panicked"))?;
                fed.and(doc)
            })?;
            metrics_doc = Some(doc);
        }
    }
    t.finish()?;
    let (plan, header) = t.export.as_ref().unwrap().finish(&root, "strace", &t.notes);
    let seen = t.seen;
    let lines = header["lines"].as_u64().unwrap_or(0) as usize;
    if lines == 0 {
        return Ok((Summary { header, lines, sha256: String::new(), seen }, metrics_doc));
    }
    if let Some(a) = ahead {
        a.replace(t.export.as_mut().unwrap().ahead());
    }
    let secrets = std::mem::take(&mut t.secrets);
    let sha256 = write_file(out, &header, |write| {
        let mut t = Tracer::new(&o, false, Some(Exporter::emitting(&root, plan)));
        t.secrets = secrets;
        for_each_line(open()?, |line| {
            t.seen.lines += 1;
            t.line(line);
            let q = std::mem::take(&mut t.export.as_mut().unwrap().queue);
            if q.is_empty() { Ok(()) } else { write(q) }
        })?;
        t.finish()?;
        let q = std::mem::take(&mut t.export.as_mut().unwrap().queue);
        write(q)
    })?;
    Ok((Summary { header, lines, sha256, seen }, metrics_doc))
}

// ---------------------------------------------------------------- the metrics of a trace file

/// The metrics of an exported trace file's lines, with the strace's definitions: a lane is a
/// context, the whole file one instance, positions tracked per open id as the runner tracks
/// them. What `aeiou dry-run --metrics` computes for a `trace` node must equal this.
pub struct FileMetrics {
    pub m: TraceMetrics,
    pos: HashMap<usize, i64>,
    paths: HashMap<usize, String>,
    /// The file each open holds (`metrics::Metrics::file`).
    files: HashMap<usize, u64>,
    lanes: HashSet<usize>,
}

impl FileMetrics {
    pub fn new(block: Option<u64>) -> FileMetrics {
        FileMetrics { m: TraceMetrics::new(MetricsOpts { block }), pos: HashMap::new(), paths: HashMap::new(), files: HashMap::new(), lanes: HashSet::new() }
    }

    fn path(&self, fd: usize) -> Result<String> {
        self.paths.get(&fd).cloned().ok_or_else(|| anyhow!("an op on open {fd}, which no line opened"))
    }

    /// The file open `fd` holds, else the one its path names.
    fn file(&mut self, fd: usize) -> Result<u64> {
        match self.files.get(&fd) {
            Some(f) => Ok(*f),
            None => {
                let p = self.path(fd)?;
                Ok(self.m.m.file(&p))
            }
        }
    }

    fn data(&mut self, lane: usize, kind: usize, fd: usize, offset: Option<i64>, len: i64, ret: &Value) -> Result<()> {
        let n = ret.as_i64().unwrap_or(0);
        let off = match offset {
            Some(o) => o,
            None => {
                let p = self.pos.entry(fd).or_insert(0);
                let o = *p;
                *p = o + n;
                o
            }
        };
        let path = self.path(fd)?;
        let file = self.files.get(&fd).copied();
        self.m.data(kind, 0, lane as i64, &path, file, off, len, n)
    }

    /// One line, as the runner reads it (`trace::Line`).
    pub fn line(&mut self, l: &Line) -> Result<()> {
        let lane = l.lane;
        self.lanes.insert(lane);
        let ret = |r: &Ret| match r {
            Ret::Int(n) => json!(n),
            Ret::Err(_) => Value::Null,
        };
        match &l.op {
            LineOp::Open { fd, path, flags, ret: r, .. } => {
                self.paths.insert(*fd, path.clone());
                self.pos.insert(*fd, 0);
                self.m.op("open");
                if matches!(r, Ret::Int(_)) {
                    // what a path holds (FS_API_SWEEP.md S-18): the open holds the file its name is
                    let f = self.m.m.file(path);
                    self.files.insert(*fd, f);
                    if flags.contains(&OpenFlag::TRUNC) {
                        self.m.m.ended(f, 0, None);
                    }
                }
            }
            LineOp::Read { fd, offset, len, ret: r, .. } => self.data(lane, R, *fd, *offset, *len, &ret(r))?,
            LineOp::Write { fd, offset, len, ret: r, .. } => self.data(lane, W, *fd, *offset, *len, &ret(r))?,
            LineOp::Submit { ops } => {
                *self.m.m.fan_out.entry(ops.len() as u64).or_insert(0) += 1;
                for sub in ops {
                    match sub {
                        LineOp::Read { fd, offset, len, ret: r, .. } => self.data(lane, R, *fd, *offset, *len, &ret(r))?,
                        LineOp::Write { fd, offset, len, ret: r, .. } => self.data(lane, W, *fd, *offset, *len, &ret(r))?,
                        _ => bail!("a `submit` member that is not a read or a write"),
                    }
                }
            }
            LineOp::Close { fd, .. } => {
                self.m.op("close");
                let path = self.path(*fd)?;
                self.m.close(lane as i64, &path);
            }
            LineOp::Lseek { fd, ret: r, .. } => {
                self.m.op("lseek");
                if let Ret::Int(n) = r {
                    self.pos.insert(*fd, *n);
                }
            }
            LineOp::Fstat { .. } => self.m.op("fstat"),
            LineOp::Fsync { .. } => self.m.op("fsync"),
            LineOp::Fdatasync { .. } => self.m.op("fdatasync"),
            LineOp::Readdir { .. } => self.m.op("readdir"),
            LineOp::Ioctl { .. } => self.m.op("ioctl"),
            LineOp::Fadvise { .. } => self.m.op("fadvise"),
            // what a path holds (FS_API_SWEEP.md S-18), from the calls that succeeded
            LineOp::Ftruncate { fd, len, ret: r } => {
                self.m.op("ftruncate");
                if matches!(r, Ret::Int(_)) {
                    let f = self.file(*fd)?;
                    self.m.m.ended(f, (*len).max(0) as u64, None);
                }
            }
            LineOp::Truncate { path, len, ret: r } => {
                self.m.op("truncate");
                if matches!(r, Ret::Int(_)) {
                    self.m.m.ended_name(path, (*len).max(0) as u64, None);
                }
            }
            LineOp::Fallocate { fd, offset, len, mode, ret: r } => {
                self.m.op("fallocate");
                if matches!(r, Ret::Int(_)) {
                    let f = self.file(*fd)?;
                    self.m.m.fallocated(f, *offset, *len, FallocFlag::mode(mode));
                }
            }
            LineOp::Stat { .. } => self.m.op("stat"),
            LineOp::Access { .. } => self.m.op("access"),
            LineOp::Unlink { path, ret: r } => {
                self.m.op("unlink");
                if matches!(r, Ret::Int(_)) {
                    self.m.m.unlinked(path);
                }
            }
            LineOp::Mkdir { .. } => self.m.op("mkdir"),
            LineOp::Rmdir { .. } => self.m.op("rmdir"),
            LineOp::Rename { path, to, ret: r } => {
                self.m.op("rename");
                if matches!(r, Ret::Int(_)) {
                    self.m.m.renamed(Some(path), Some(to), false);
                }
            }
        }
        Ok(())
    }

    /// The `aeiou_metrics: 2` document, the file's header giving its source, root, and notes.
    pub fn document(mut self, header: &Value) -> Result<Value> {
        self.m.finish()?;
        let mut d = json!({
            "aeiou_metrics": strace::METRICS_FORMAT,
            "source": header.get("source").and_then(Value::as_str).unwrap_or("trace"),
            "roots": [header.get("root").and_then(Value::as_str).unwrap_or("")],
            "block": self.m.m.opts_block,
            "order": "completion",
            "instances": 1,
            "contexts": self.lanes.len(),
            "chain_gap_us": null,
            "notes": header.get("notes").cloned().unwrap_or(json!({})),
            "total": self.m.total(false),
        });
        // a dry run's emitted file (`emit.rs`) names the abstract it walked, as its metrics
        // document does: `aeiou-trace compare --self` checks them
        for k in ["abstract", "sha256", "seed", "gpus", "fingerprint", "order"] {
            if let Some(v) = header.get(k) {
                d[k] = v.clone();
            }
        }
        Ok(d)
    }
}

/// The metrics of an exported trace file, read as the runner reads it: a line that is not
/// JSON is refused with its number.
pub fn metrics_of_file(input: impl BufRead, block: Option<u64>) -> Result<Value> {
    let mut header: Option<Value> = None;
    let mut fm = FileMetrics::new(block);
    let mut no = 0;
    for_each_line(input, |line| {
        no += 1;
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        let doc: Value = serde_json::from_str(line).map_err(|e| anyhow!("line {no}: {e}"))?;
        if !doc.is_object() {
            bail!("line {no}: not a JSON object");
        }
        if header.is_none() {
            if doc.get("aeiou_trace").and_then(Value::as_u64) != Some(TRACE_FORMAT) {
                bail!("not an aeiou_trace: {TRACE_FORMAT} file");
            }
            header = Some(doc);
            return Ok(());
        }
        // read as the runner reads the file (`trace::TraceFile::load`), from the line's own
        // text, so a repeated key or a lone surrogate is refused as the runner refuses it
        let l: Line = serde_json::from_str(line).map_err(|e| anyhow!("line {no}: {e}"))?;
        l.op.paths().try_for_each(crate::trace::no_nul).with_context(|| format!("line {no}"))?;
        fm.line(&l).with_context(|| format!("line {no}"))
    })?;
    // the source is the strace's: a file of it is a `trace`
    let mut h = header.unwrap_or(json!({}));
    h["source"] = json!("trace");
    fm.document(&h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_not_under_the_root_is_an_internal_error() {
        let ex = Exporter::new("/d");
        assert_eq!(ex.rel("/d").unwrap(), ".");
        assert_eq!(ex.rel("/d/a/b").unwrap(), "a/b");
        for bad in ["/e/x", "/d//x", "/d/../x", "/dx", "x"] {
            assert!(ex.rel(bad).unwrap_err().to_string().contains("internal error"), "{bad}");
        }
        assert_eq!(Exporter::new("/").rel("/a").unwrap(), "a");
    }

    /// The export of `lines`, `PID START DUR CALL`, each written when it returned: the header, and
    /// each line's lane, op, path, open id, and result.
    fn exported(lines: &[&str]) -> (Value, Vec<String>) {
        let mut at: Vec<(f64, String)> = Vec::new();
        for l in lines {
            let mut w = l.splitn(4, ' ');
            let (pid, start, dur, call) = (w.next().unwrap(), w.next().unwrap(), w.next().unwrap(), w.next().unwrap());
            let (start, dur) = (1_000_001.0 + start.parse::<f64>().unwrap(), dur.parse::<f64>().unwrap());
            let (head, ret) = call.rsplit_once(" = ").unwrap();
            let name = head.split('(').next().unwrap();
            let args = head.strip_suffix(')').unwrap();
            at.push((start, format!("{pid} {start:.6} {args} <unfinished ...>\n")));
            at.push((start + dur, format!("{pid} {:.6} <... {name} resumed>) = {ret} <{dur:.6}>\n", start + dur)));
        }
        at.sort_by(|a, b| a.0.total_cmp(&b.0));
        let text: String = at.into_iter().map(|(_, l)| l).collect();
        let write = || {
            let mut out = Vec::new();
            strace(&|| Ok(Box::new(text.as_bytes())), "/d", &[], Some("/d"), &mut out).unwrap();
            out
        };
        let out = write();
        assert_eq!(out, write(), "the same bytes every time");
        let docs: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let show = |v: &Value| {
            let _: Line = serde_json::from_value(v.clone()).unwrap();
            let end = v["t"].as_i64().unwrap() + v["dur"].as_i64().unwrap();
            format!("{} {} {}{} {end}", v["lane"], v["op"].as_str().unwrap(), v["path"].as_str().map(String::from).unwrap_or_else(|| v["fd"].to_string()), v["ret"].as_str().map(|r| format!(" {r}")).unwrap_or_default())
        };
        (docs[0].clone(), docs[1..].iter().map(show).collect())
    }

    /// RC7 (2026-12-30): of calls that raced to make one directory or file, one refused with
    /// `EEXIST` can return before the one that made it does, and a replay in the lines' order then
    /// made it by the first and failed the second. The call that made it is written before it, and
    /// no other line changes its place.
    #[test]
    fn a_call_that_made_a_path_is_written_before_those_refused_for_it() {
        let ms = |v: &[String]| v.iter().map(|l| l.rsplit_once("000000").map_or(l.clone(), |(a, _)| a.to_string())).collect::<Vec<_>>();
        // two refused before the maker returned, and what one did next in the directory
        let (h, l) = exported(&[
            "1 0.000 0.001 stat(\"/d\", {}) = 0",
            "1 0.010 0.020 mkdir(\"/d/ck\", 0777) = 0",
            "2 0.011 0.002 mkdir(\"/d/ck\", 0777) = -1 EEXIST (File exists)",
            "3 0.012 0.003 mkdir(\"/d/ck\", 0777) = -1 EEXIST (File exists)",
            "2 0.014 0.002 openat(AT_FDCWD</d>, \"/d/ck/x\", O_WRONLY|O_CREAT, 0644) = 3</d/ck/x>",
            "1 0.031 0.001 rmdir(\"/d/ck\") = -1 ENOTEMPTY (Directory not empty)",
        ]);
        assert_eq!(ms(&l), ["0 stat . 1", "0 mkdir ck 30", "1 mkdir ck EEXIST 13", "2 mkdir ck EEXIST 15", "1 open ck/x 16", "0 rmdir ck ENOTEMPTY 32"]);
        assert_eq!(h["creates"], json!(["ck/x", "ck"]));

        // a file made with O_EXCL: the open ids stay in the lines' order
        let (h, l) = exported(&[
            "1 0.010 0.020 openat(AT_FDCWD</d>, \"/d/lock\", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/lock>",
            "2 0.011 0.002 openat(AT_FDCWD</d>, \"/d/lock\", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)",
            "2 0.014 0.002 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT, 0644) = 3</d/a>",
            "2 0.017 0.002 write(3</d/a>, \"\"..., 10) = 10",
            "1 0.031 0.001 write(3</d/lock>, \"\"..., 10) = 10",
        ]);
        assert_eq!(ms(&l), ["1 open lock 20", "0 open lock EEXIST 3", "0 open a 6", "0 write 2 9", "1 write 0 22"]);
        assert_eq!(h["creates"], json!(["a", "lock"]));

        // the maker's lane had a line since, or its directory was made since: the refused go after
        // it, but for one whose lane has gone on; and an open's id goes with it
        let (_, l) = exported(&[
            "1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)",
            "3 0.001 0.001 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)",
            "3 0.003 0.001 stat(\"/d/b\", {}) = 0",
            "2 0.005 0.001 stat(\"/d/b\", {}) = 0",
            "4 0.006 0.002 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)",
            "2 0.007 0.003 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/a>",
            "1 0.011 0.001 stat(\"/d/a\", {}) = 0",
            "2 0.012 0.001 close(3</d/a>) = 0",
        ]);
        assert_eq!(ms(&l), ["1 open a EEXIST 2", "1 stat b 4", "2 stat b 6", "2 open a 10", "0 open a EEXIST 1", "3 open a EEXIST 8", "0 stat a 12", "2 close 1 13"]);
        let (_, l) = exported(&[
            "1 0.000 0.002 mkdir(\"/d/p/a\", 0777) = -1 EEXIST (File exists)",
            "2 0.001 0.004 mkdir(\"/d/p\", 0777) = 0",
            "3 0.0015 0.020 mkdir(\"/d/p/a\", 0777) = 0",
        ]);
        assert_eq!(l.iter().map(|l| l.rsplit_once(' ').unwrap().0).collect::<Vec<_>>(), ["1 mkdir p", "2 mkdir p/a", "0 mkdir p/a EEXIST"]);

        // lines that stay where they returned
        for (what, lines) in [
            ("the refused came after", vec!["1 0.010 0.002 mkdir(\"/d/a\", 0777) = 0", "2 0.011 0.009 mkdir(\"/d/a\", 0777) = -1 EEXIST (File exists)"]),
            ("it was there, was removed, and was made again", vec![
                "1 0.010 0.001 mkdir(\"/d/a\", 0777) = -1 EEXIST (File exists)",
                "2 0.009 0.004 rmdir(\"/d/a\") = 0",
                "3 0.005 0.020 mkdir(\"/d/a\", 0777) = 0",
            ]),
            ("another name took its place", vec![
                "1 0.010 0.001 mkdir(\"/d/a\", 0777) = -1 EEXIST (File exists)",
                "2 0.009 0.004 rename(\"/d/a\", \"/d/b\") = 0",
                "3 0.005 0.020 mkdir(\"/d/a\", 0777) = 0",
            ]),
            ("both lanes were elsewhere since", vec![
                "1 0.010 0.001 mkdir(\"/d/a\", 0777) = -1 EEXIST (File exists)",
                "1 0.012 0.001 stat(\"/d/b\", {}) = 0",
                "2 0.013 0.001 stat(\"/d/b\", {}) = 0",
                "2 0.015 0.001 mkdir(\"/d/a\", 0777) = 0",
            ]),
            ("not made to be new", vec![
                "1 0.010 0.001 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)",
                "2 0.009 0.004 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT, 0644) = 3</d/a>",
            ]),
        ] {
            let (_, l) = exported(&lines);
            let ends: Vec<i64> = l.iter().map(|l| l.rsplit(' ').next().unwrap().parse().unwrap()).collect();
            assert!(l.len() == lines.len() && ends.is_sorted(), "{what}: {l:?}");
        }
    }

    /// RC7: what any call showed to be there is no path of the trace's making, and
    /// `--clean-namespaces` must not remove it: a call refused because it was there shows it, whatever
    /// the trace makes at that name later, and so does its removal by a call that had begun before
    /// the one that made it returned.
    #[test]
    fn a_path_a_call_showed_there_is_not_created() {
        const X: &str = "O_WRONLY|O_CREAT|O_EXCL, 0644) =";
        let fails = "-1 EEXIST (File exists)";
        for (what, lines, want) in [
            ("a run's directory rotated away", vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/out/run.json\", {X} {fails}"),
                "1 0.002 0.001 rename(\"/d/out\", \"/d/out.old\") = 0".into(),
                "1 0.004 0.001 mkdir(\"/d/out\", 0777) = 0".into(),
                format!("1 0.006 0.001 openat(AT_FDCWD</d>, \"/d/out/run.json\", {X} 3</d/out/run.json>"),
                format!("1 0.008 0.001 openat(AT_FDCWD</d>, \"/d/out/new\", {X} 4</d/out/new>"),
            ], json!([[], ["out.old"]])),
            ("a directory in it", vec![
                format!("1 0.000 0.001 mkdir(\"/d/out/ckpt\", 0777) = {fails}"),
                "1 0.002 0.001 rename(\"/d/out\", \"/d/out.old\") = 0".into(),
                "1 0.004 0.001 mkdir(\"/d/out\", 0777) = 0".into(),
                "1 0.006 0.001 mkdir(\"/d/out/ckpt\", 0777) = 0".into(),
            ], json!([[], ["out.old"]])),
            ("a stale lock, its unlink returning after the next holder's open", vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/lock\", {X} {fails}"),
                "1 0.002 0.009 unlink(\"/d/lock\") = 0".into(),
                format!("2 0.003 0.002 openat(AT_FDCWD</d>, \"/d/lock\", {X} 3</d/lock>"),
            ], json!([])),
            ("refused before the call that made it began: what removed it is not shown", vec![
                format!("1 0.000 0.001 mkdir(\"/d/a\", 0777) = {fails}"),
                "2 0.002 0.001 mkdir(\"/d/a\", 0777) = 0".into(),
            ], json!([])),
            ("put aside and made again, by the same names", vec![
                "1 0.000 0.001 rename(\"/d/o\", \"/d/p\") = 0".into(),
                "1 0.002 0.001 mkdir(\"/d/o\", 0777) = 0".into(),
                "1 0.004 0.001 openat(AT_FDCWD</d>, \"/d/o/a\", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/o/a>".into(),
                "1 0.006 0.001 mkdir(\"/d/o/s\", 0777) = 0".into(),
                "1 0.008 0.001 openat(AT_FDCWD</d>, \"/d/o/s/a\", O_WRONLY|O_CREAT|O_EXCL, 0644) = 4</d/o/s/a>".into(),
                "1 0.010 0.001 mkdir(\"/d/oo\", 0777) = 0".into(),
            ], json!([["oo"], ["p"]])),
            ("written into what is then put aside", vec![
                "1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/o/a\", O_WRONLY|O_CREAT, 0644) = 3</d/o/a>".into(),
                "1 0.002 0.001 rename(\"/d/o\", \"/d/p\") = 0".into(),
            ], json!([[], ["p"]])),
            ("removed and made again: it was empty", vec![
                "1 0.000 0.001 rmdir(\"/d/o\") = 0".into(),
                "1 0.002 0.001 mkdir(\"/d/o\", 0777) = 0".into(),
                "1 0.004 0.001 openat(AT_FDCWD</d>, \"/d/o/a\", O_WRONLY|O_CREAT, 0644) = 3</d/o/a>".into(),
            ], json!(["o/a"])),
            ("refused while an open that may have found it there was under way", vec![
                "1 0.000 0.009 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT, 0644) = 3</d/a>".into(),
                format!("2 0.001 0.010 mkdir(\"/d/a\", 0777) = {fails}"),
            ], json!([])),
            ("ranks that raced to make one, and looked", vec![
                "1 0.000 0.009 mkdir(\"/d/a\", 0777) = 0".into(),
                format!("2 0.001 0.001 mkdir(\"/d/a\", 0777) = {fails}"),
                "2 0.003 0.001 stat(\"/d/a\", {}) = 0".into(),
            ], json!(["a"])),
            ("the same, but it was there, in a directory renamed away meanwhile", vec![
                "3 0.000 0.020 rename(\"/d/o\", \"/d/p\") = 0".into(),
                "1 0.001 0.009 mkdir(\"/d/o/a\", 0777) = 0".into(),
                format!("2 0.002 0.001 mkdir(\"/d/o/a\", 0777) = {fails}"),
            ], json!([[], ["p"]])),
            ("the same, no call refused", vec![
                "1 0.002 0.009 unlink(\"/d/lock\") = 0".into(),
                format!("2 0.003 0.002 openat(AT_FDCWD</d>, \"/d/lock\", {X} 3</d/lock>"),
            ], json!([])),
            ("a directory's rename returning after the next was made", vec![
                "1 0.002 0.009 rename(\"/d/out\", \"/d/out.old\") = 0".into(),
                "2 0.003 0.002 mkdir(\"/d/out\", 0777) = 0".into(),
            ], json!([[], ["out.old"]])),
            ("refused for what is in it, or for what it is", vec![
                "1 0.000 0.001 rmdir(\"/d/a\") = -1 ENOTEMPTY (Directory not empty)".into(),
                "1 0.002 0.001 unlink(\"/d/b\") = -1 EISDIR (Is a directory)".into(),
                "1 0.004 0.001 rename(\"/d/t\", \"/d/c\") = -1 ENOTEMPTY (Directory not empty)".into(),
                "2 0.006 0.001 mkdir(\"/d/a\", 0777) = 0".into(),
                "2 0.008 0.001 mkdir(\"/d/b\", 0777) = 0".into(),
                "2 0.010 0.001 mkdir(\"/d/c\", 0777) = 0".into(),
                "2 0.012 0.001 mkdir(\"/d/t\", 0777) = 0".into(),
            ], json!([])),
            // the trace's own: made, then refused, removed, and made again
            ("a directory of the trace's, and what is in it, but a file of the person's", vec![
                "1 0.000 0.001 mkdir(\"/d/t\", 0777) = 0".into(),
                format!("1 0.002 0.001 openat(AT_FDCWD</d>, \"/d/t/a\", {X} 3</d/t/a>"),
                "1 0.004 0.001 rename(\"/d/mine\", \"/d/t/m\") = 0".into(),
                "1 0.006 0.001 rename(\"/d/t\", \"/d/e\") = 0".into(),
                "1 0.008 0.001 openat(AT_FDCWD</d>, \"/d/e/m\", O_WRONLY|O_CREAT, 0644) = 4</d/e/m>".into(),
                "1 0.010 0.001 openat(AT_FDCWD</d>, \"/d/e/b\", O_WRONLY|O_CREAT, 0644) = 5</d/e/b>".into(),
            ], json!([["t", "t/a", "e", "e/a", "e/b"], ["t/m"]])),
            ("in a directory of the person's, renamed", vec![
                format!("1 0.002 0.001 openat(AT_FDCWD</d>, \"/d/o/a\", {X} 3</d/o/a>"),
                "1 0.004 0.001 rename(\"/d/o\", \"/d/p\") = 0".into(),
                "1 0.006 0.001 openat(AT_FDCWD</d>, \"/d/p/log\", O_WRONLY|O_CREAT, 0644) = 4</d/p/log>".into(),
                format!("1 0.008 0.001 openat(AT_FDCWD</d>, \"/d/p/new\", {X} 5</d/p/new>"),
            ], json!([["o/a", "p/a", "p/new"], ["p"]])),
            ("the person's renamed over the trace's", vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/a\", {X} 3</d/a>"),
                "1 0.002 0.001 rename(\"/d/mine\", \"/d/a\") = 0".into(),
            ], json!([[], ["a"]])),
            ("the person's at a name the trace's left", vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/a\", {X} 3</d/a>"),
                "1 0.002 0.001 rename(\"/d/a\", \"/d/b\") = 0".into(),
                "1 0.004 0.001 rename(\"/d/mine\", \"/d/a\") = 0".into(),
                "1 0.006 0.001 rename(\"/d/a\", \"/d/c\") = 0".into(),
            ], json!([["b"], ["a", "c"]])),
            ("a name taken again and again", vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/t\", {X} 3</d/t>"),
                "1 0.002 0.001 rename(\"/d/t\", \"/d/f\") = 0".into(),
                format!("1 0.004 0.001 openat(AT_FDCWD</d>, \"/d/t\", {X} 3</d/t>"),
                "1 0.006 0.001 rename(\"/d/t\", \"/d/f\") = 0".into(),
            ], json!(["t", "f"])),
            ("shown by calls no op covers", vec![
                "1 0.000 0.001 link(\"/d/a\", \"/d/z\") = 0".into(),
                "1 0.002 0.001 chmod(\"/d/b\", 0644) = 0".into(),
                "1 0.004 0.001 utimensat(AT_FDCWD</d>, \"/d/c\", NULL, 0) = 0".into(),
                "1 0.006 0.001 chmod(\"/d/e\", 0644) = -1 ENOENT (No such file or directory)".into(),
                "1 0.010 0.001 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT, 0644) = 3</d/a>".into(),
                "1 0.012 0.001 openat(AT_FDCWD</d>, \"/d/b\", O_WRONLY|O_CREAT, 0644) = 4</d/b>".into(),
                "1 0.014 0.001 openat(AT_FDCWD</d>, \"/d/c\", O_WRONLY|O_CREAT, 0644) = 5</d/c>".into(),
                "1 0.016 0.001 openat(AT_FDCWD</d>, \"/d/e\", O_WRONLY|O_CREAT, 0644) = 6</d/e>".into(),
            ], json!(["e"])),
            ("a file a call begun before the open returned found too", vec![
                "2 0.000 0.009 stat(\"/d/a\", {}) = 0".into(),
                "1 0.001 0.002 openat(AT_FDCWD</d>, \"/d/a\", O_WRONLY|O_CREAT, 0644) = 3</d/a>".into(),
                "2 0.010 0.009 stat(\"/d/b\", {}) = 0".into(),
                format!("1 0.011 0.002 openat(AT_FDCWD</d>, \"/d/b\", {X} 4</d/b>"),
            ], json!(["b"])),
            ("made here first", vec![
                "1 0.000 0.001 mkdir(\"/d/a\", 0777) = 0".into(),
                format!("2 0.002 0.001 mkdir(\"/d/a\", 0777) = {fails}"),
                "1 0.004 0.001 rmdir(\"/d/a\") = 0".into(),
                "1 0.006 0.001 mkdir(\"/d/a\", 0777) = 0".into(),
            ], json!(["a"])),
            ("refused for want of one", vec![
                "1 0.000 0.001 rmdir(\"/d/a\") = -1 ENOENT (No such file or directory)".into(),
                "1 0.002 0.001 mkdir(\"/d/a\", 0777) = 0".into(),
            ], json!(["a"])),
        ] {
            let (h, l) = exported(&lines.iter().map(String::as_str).collect::<Vec<_>>());
            // the paths listed, or those and the ones it renamed there and had not made
            let want = if want[0].is_array() { want } else { json!([want, null]) };
            assert_eq!(json!([h["creates"], h["moved_to"]]), want, "{what}: {l:?}");
        }
        // what was refused below a directory renamed since was not refused for what is there now,
        // and one refused for want of the path is not put after the call that made it
        for lines in [
            vec![
                format!("1 0.000 0.001 openat(AT_FDCWD</d>, \"/d/o/x\", {X} {fails}"),
                "2 0.002 0.001 rename(\"/d/o\", \"/d/p\") = 0".into(),
                "2 0.004 0.001 rename(\"/d/q\", \"/d/o\") = 0".into(),
                format!("3 0.006 0.001 openat(AT_FDCWD</d>, \"/d/o/x\", {X} 3</d/o/x>"),
            ],
            vec![
                format!("1 0.010 0.001 mkdir(\"/d/a\", 0777) = {fails}"),
                "2 0.005 0.010 rmdir(\"/d/a\") = -1 ENOENT (No such file or directory)".into(),
                "3 0.006 0.020 mkdir(\"/d/a\", 0777) = 0".into(),
            ],
        ] {
            let (_, l) = exported(&lines.iter().map(String::as_str).collect::<Vec<_>>());
            let ends: Vec<i64> = l.iter().map(|l| l.rsplit(' ').next().unwrap().parse().unwrap()).collect();
            assert!(l.len() == lines.len() && ends.is_sorted(), "{l:?}");
        }
    }

    #[test]
    fn a_line_writes_its_fields_in_order() {
        let e = Event {
            lane: 1,
            t: 2,
            dur: 3,
            op: "submit",
            ops: Some(vec![Member { op: "read", fd: 0, offset: 0, len: 4, ret: json!("EIO"), buffered: false }]),
            ..Default::default()
        };
        let mut b = Vec::new();
        e.write(&mut b);
        assert_eq!(String::from_utf8(b).unwrap(), r#"{"lane":1,"t":2,"dur":3,"op":"submit","ops":[{"op":"read","fd":0,"offset":0,"len":4,"ret":"EIO"}]}"#);
        let e = Event { op: "lseek", fd: Some(0), whence: Some("SET".into()), offset: Some(5), ret: json!(5), ..Default::default() };
        let mut b = Vec::new();
        e.write(&mut b);
        assert_eq!(String::from_utf8(b).unwrap(), r#"{"lane":0,"t":0,"dur":0,"op":"lseek","fd":0,"offset":5,"whence":"SET","ret":5}"#);
    }
}

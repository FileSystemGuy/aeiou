//! The `trace` node (`DESIGN_REVIEW.md` §3.58): a captured trace of a real application,
//! executed literally. The file is what `aeiou-trace export` writes (`builder/aeiou/trace.py`):
//! JSON Lines, a header, then one op per line in the order the calls returned. A **lane** is
//! a traced task (a thread or a process); an op names its open by id (`fd`), so lanes share
//! descriptors the way the application's tasks did; a sequential read or write on an open
//! that several lanes used was written positioned by the exporter, so a position here is
//! lane-local. `t` and `dur` are nanoseconds from the earliest start of an exported call and the call's
//! duration: the **gap** before a line is `t − (t_prev + dur_prev)` of its lane (its `t` for
//! the lane's first line) and is issued as `compute`, scaled by `--time-scale`.
//!
//! Two orders cross lanes, both from the trace: an op waits for the open it names, and the
//! last close of an open waits for the uses before it, the descriptor closing after the last
//! line that names it (the **open table**, `run.rs`); and on a path
//! the trace changes, a changing op (a creating or truncating open, a write, a truncate, an
//! allocate, a sync or close of a writable open, a rename, an unlink, a mkdir, a rmdir)
//! waits for every earlier op on that path and a reading op (an open to read, a read, a
//! stat, a listing) waits for every earlier changing op on it: **path order**, computed
//! here as dependencies per op (`Dep`) and kept by `run.rs`; and the same of a directory the
//! trace makes, renames, or removes: that op waits for every earlier op below the directory,
//! and an op below it waits for the earlier of those. Reads never wait for reads, so
//! the concurrency of readers is the trace's. Every wait is for something earlier in the
//! trace, so the lanes cannot deadlock.
//!
//! This module holds the file, builds the VM's `Op` for a line (one place, so the dry run,
//! the metrics walk, and the run agree), and does the checks before the gate. The walkers
//! are in `dryrun.rs` (line order), `metrics.rs` (line order, a lane as a context), and
//! `run.rs` (one thread per lane, an open table with the waits).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::ast::{Advice, Ast, FallocFlag, IoctlRequest, Node, OpenFlag, Whence};
use crate::endpoint::Place;
use crate::vm::{open_aux, Op, OpCtx, OpKind};

pub const FORMAT: u64 = 1;

/// The traced result: a count (0 when absent) or an errno name, which becomes the op's `expect`.
#[derive(Debug, Clone)]
pub enum Ret {
    Int(i64),
    Err(Vec<String>),
}

impl Default for Ret {
    fn default() -> Self {
        Ret::Int(0)
    }
}

impl<'de> Deserialize<'de> for Ret {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Int(i64),
            Err(String),
        }
        Ok(match Raw::deserialize(d)? {
            Raw::Int(n) => Ret::Int(n),
            Raw::Err(s) => Ret::Err(vec![s]),
        })
    }
}

impl Ret {
    pub fn count(&self) -> i64 {
        match self {
            Ret::Int(n) => *n,
            Ret::Err(_) => 0,
        }
    }
    pub fn expect(&self) -> &[String] {
        match self {
            Ret::Int(_) => &[],
            Ret::Err(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub enum LineOp {
    /// `synthesized`: an open the trace did not show, written by the exporter at the
    /// descriptor's first use (`Header::missing_opens`); run as any open.
    Open { fd: usize, path: String, flags: Vec<OpenFlag>, #[serde(default)] mode: Option<u32>, #[serde(default)] synthesized: bool, #[serde(default)] ret: Ret },
    Close { fd: usize, #[serde(default)] ret: Ret },
    /// `mapped`: an `mmap` of the range (`mmap_as_read`), which a file may end inside of; the run
    /// takes what is there (2026-12-30). `direct`, of a read or a write: false where the program had taken
    /// `O_DIRECT` off the open by then (`F_SETFL`), which the run does before it (`Built::undirect`).
    Read { fd: usize, #[serde(default)] offset: Option<i64>, len: i64, #[serde(default)] ret: Ret, #[serde(default)] mapped: bool, #[serde(default = "as_opened")] direct: bool },
    Write { fd: usize, #[serde(default)] offset: Option<i64>, len: i64, #[serde(default)] ret: Ret, #[serde(default = "as_opened")] direct: bool },
    Lseek { fd: usize, offset: i64, whence: Whence, #[serde(default)] ret: Ret },
    Fstat { fd: usize, #[serde(default)] ret: Ret },
    Fsync { fd: usize, #[serde(default)] ret: Ret },
    Fdatasync { fd: usize, #[serde(default)] ret: Ret },
    Readdir { fd: usize, #[serde(default)] ret: Ret },
    Ioctl { fd: usize, request: IoctlRequest, #[serde(default)] ret: Ret },
    Fadvise { fd: usize, #[serde(default)] offset: i64, #[serde(default)] len: i64, advice: Advice, #[serde(default)] ret: Ret },
    Ftruncate { fd: usize, len: i64, #[serde(default)] ret: Ret },
    Truncate { path: String, len: i64, #[serde(default)] ret: Ret },
    Fallocate { fd: usize, #[serde(default)] offset: i64, len: i64, #[serde(default)] mode: Vec<FallocFlag>, #[serde(default)] ret: Ret },
    Stat { path: String, #[serde(default)] ret: Ret },
    /// `access(2)` (contract 0.42).
    Access { path: String, mode: Vec<crate::ast::AccessMode>, #[serde(default)] ret: Ret },
    Unlink { path: String, #[serde(default)] ret: Ret },
    Mkdir { path: String, #[serde(default)] mode: Option<u32>, #[serde(default)] ret: Ret },
    Rmdir { path: String, #[serde(default)] ret: Ret },
    Rename { path: String, to: String, #[serde(default)] ret: Ret },
    /// An `io_submit`: positioned reads and writes issued together and reaped before the
    /// lane's next line.
    Submit { ops: Vec<LineOp> },
}

fn as_opened() -> bool {
    true
}

impl LineOp {
    /// The ops of a line: a group's members, else the op itself.
    fn members(&self) -> &[LineOp] {
        match self {
            LineOp::Submit { ops } => ops,
            op => std::slice::from_ref(op),
        }
    }

    /// The open id the op works on (`None` for a path op, an open, or a group).
    pub fn fd(&self) -> Option<usize> {
        match self {
            LineOp::Close { fd, .. } | LineOp::Read { fd, .. } | LineOp::Write { fd, .. } | LineOp::Lseek { fd, .. } | LineOp::Fstat { fd, .. } | LineOp::Fsync { fd, .. } | LineOp::Fdatasync { fd, .. } | LineOp::Readdir { fd, .. } | LineOp::Ioctl { fd, .. } | LineOp::Fadvise { fd, .. } | LineOp::Ftruncate { fd, .. } | LineOp::Fallocate { fd, .. } => Some(*fd),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Line {
    pub lane: usize,
    #[serde(default)]
    pub t: i64,
    #[serde(default)]
    pub dur: i64,
    #[serde(flatten)]
    pub op: LineOp,
    /// The ordinal of this line's first op among all ops of the file (members counted).
    #[serde(skip)]
    pub g0: usize,
    /// The line's number in the file (1 is the header), for messages.
    #[serde(skip)]
    pub no: usize,
}

/// Path order for one op (`TraceFile::deps`): `path` is the id of a path the trace changes, or
/// of what is below a directory it makes, renames, or removes (`dir/`), which such an op changes
/// and an op on a path below uses; `k` the op's index among those on it, `mk` the changing ones
/// before it.
#[derive(Debug, Clone, Copy)]
pub struct Dep {
    pub path: usize,
    pub k: usize,
    pub mk: usize,
    pub mutating: bool,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Header {
    pub aeiou_trace: u64,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub root: String,
    #[serde(default)]
    pub lanes: usize,
    #[serde(default)]
    pub lines: usize,
    #[serde(default)]
    pub opens: usize,
    #[serde(default)]
    pub creates: Vec<String>,
    /// The paths it made, or found and appended to, the trace not saying which (RC8): absent before
    /// the run as those of `creates`, and never removed. A file of v0.10.4 or before has them there.
    #[serde(default)]
    pub in_doubt: Vec<String>,
    /// The size each of those had before the trace's first write, where it shows that (RC10): one there of
    /// that size is taken for the file the trace found, and one of another is not.
    #[serde(default)]
    pub in_doubt_sizes: HashMap<String, u64>,
    /// The paths the trace renamed what it had not made to: absent before the run, never removed.
    #[serde(default)]
    pub moved_to: Vec<String>,
    #[serde(default)]
    pub notes: serde_json::Map<String, serde_json::Value>,
    /// The opens the trace did not show, which the exporter synthesized: `{path, lane, first}`.
    #[serde(default)]
    pub missing_opens: Vec<serde_json::Value>,
    /// The files read where only a call the file leaves out wrote them: `{path, call}` (RC8).
    #[serde(default)]
    pub unfilled: Vec<serde_json::Value>,
    /// The prefixes of an object store the trace put a directory's marker at, which a replay does not (RC12).
    #[serde(default)]
    pub marked: BTreeSet<String>,
    /// The objects a copy inside an object store made, which a replay does not make, each with the request (RC13).
    #[serde(default)]
    pub copied: BTreeMap<String, String>,
}

/// Why a trace whose header lists `unfilled` files cannot be replayed; `None` where it lists none.
pub fn unfilled(files: &[serde_json::Value]) -> Option<String> {
    let first = files.first()?;
    Some(format!("reads back what only a call no line covers wrote in {} file(s), `{}` by {} the first: a replay makes no such copy, so it would read what is not there. `aeiou-trace export --exclude` leaves such files out", files.len(), first["path"].as_str().unwrap_or(""), first["call"].as_str().unwrap_or("")))
}

impl Header {
    /// How many paths the trace made, those it may have found among them.
    pub fn made(&self) -> usize {
        self.creates.len() + self.in_doubt.len()
    }
}

/// How a note of a call that was refused, and left out, ends.
pub(crate) const REFUSED: &str = " refused";

/// The warning that a trace file is incomplete (`DESIGN_REVIEW.md` §3.92): the opens it was
/// missing, synthesized by its export, named. `None` for a complete one.
pub fn incomplete(t: &TraceFile) -> Option<String> {
    let m = &t.header.missing_opens;
    if m.is_empty() {
        return None;
    }
    let mut out = format!(
        "WARNING: trace `{}` is incomplete: {} descriptor(s) were used without the open that made them (held from before strace began); its export synthesized an open for each at its first use, which this run issues:\n",
        t.name,
        m.len()
    );
    for o in m {
        out += &format!("  {} (first used by {} in lane {})\n", o["path"].as_str().unwrap_or(""), o["first"].as_str().unwrap_or(""), o["lane"]);
    }
    Some(out)
}

/// The warning that a replay changes data the trace did not make (RC7, RC8): how many paths the
/// trace writes to, cuts, removes, renames away, or renames another over, and the first. `None`
/// where it does not.
pub fn changes(t: &TraceFile) -> Option<String> {
    let (n, first) = t.loses.as_ref()?;
    // a file linked to a second name and then replaced is in no file of the replay (RC12)
    let links: u64 = ["not_counted:link", "not_counted:linkat"].iter().filter_map(|k| t.header.notes.get(*k)?.as_u64()).sum();
    let made = if links > 0 { format!(" (it made {links}, and a replay makes none)") } else { String::new() };
    Some(format!("WARNING: trace `{}` writes to, cuts, removes, renames, or renames over {n} path(s) it did not make, `{first}` the first: each replay does so too, and writes bytes of its own, so what the program first kept of them, by a copy or a hard link{made}, is not kept: replay on a copy, or put the tree back before the next\n", t.name))
}

/// What the file says about one open id.
#[derive(Debug, Clone, Default)]
pub struct OpenInfo {
    pub path: String,
    /// Ops on the id other than the open and its closes (what a close waits for).
    pub uses: usize,
    /// Close lines on the id (one per descriptor the application held on it).
    pub closes: usize,
    /// Uses later in the file than the last close line: through a descriptor the trace shows no
    /// close of (a shell's `>` duplicates the one it opened, closes that, and leaves the other to
    /// the command's exit), or in flight as another thread closed. No close waits for them; the
    /// last of them to complete closes the descriptor (2026-12-30).
    pub after: usize,
    /// Opened to write.
    pub writable: bool,
    /// Set when the open itself failed in the trace (no fd ever exists).
    pub failed: bool,
    /// Opened with `DIRECT`.
    pub direct: bool,
    /// The end of the bytes its successful writes have written in order from 0, and the first
    /// write that was not at that end (its offset, and the end then): a file takes it, an
    /// object's upload does not (V18; `FS_API_SWEEP.md` S-29).
    pub written: i64,
    pub unordered: Option<(i64, i64)>,
}

/// Which paths the trace has made so far, and what the others were called before the run: a
/// rename takes a path, and everything below it, to another name.
#[derive(Default)]
struct Names {
    made: BTreeSet<String>,
    /// Paths a rename brought an input to, and its name before the run.
    from: BTreeMap<String, String>,
}

impl Names {
    fn make(&mut self, p: &str) {
        self.from.remove(p);
        self.made.insert(p.to_string());
    }

    /// The input `p` is, by its name before the run; `None` for a path the trace made.
    fn input(&self, p: &str) -> Option<String> {
        if self.made.contains(p) {
            return None;
        }
        let mut at = p;
        loop {
            if let Some(o) = self.from.get(at) {
                return Some(format!("{o}{}", &p[at.len()..]));
            }
            // a directory the trace made holds an input only where a rename brought one below it
            match at.rfind('/').filter(|_| !self.made.contains(at)) {
                Some(i) => at = &at[..i],
                None => return Some(p.to_string()),
            }
        }
    }

    /// Whether `p` is a new path in a directory the trace made, which it brought nothing to.
    fn in_made(&self, p: &str) -> bool {
        !self.made.contains(p) && self.input(p).as_deref() == Some(p) && p.match_indices('/').any(|(i, _)| self.made.contains(&p[..i]))
    }

    /// `p` and the paths below it in `keys`.
    fn tree<'k>(keys: impl Fn(Range<String>) -> Vec<&'k String>, p: &str) -> Vec<String> {
        // `0` is the character after `/`
        keys(format!("{p}/")..format!("{p}0")).into_iter().cloned().collect()
    }

    fn rename(&mut self, p: &str, to: &str) {
        if p == to {
            return;
        }
        let input = self.input(p);
        // what the new name named is gone, and with a directory (an empty one) nothing below it
        self.made.remove(to);
        self.from.remove(to);
        self.made.remove(p);
        self.from.remove(p);
        for k in Names::tree(|r| self.made.range(r).collect(), p) {
            self.made.remove(&k);
            self.made.insert(format!("{to}{}", &k[p.len()..]));
        }
        for k in Names::tree(|r| self.from.range(r).map(|(k, _)| k).collect(), p) {
            let o = self.from.remove(&k).unwrap();
            self.from.insert(format!("{to}{}", &k[p.len()..]), o);
        }
        match input {
            Some(o) => {
                self.from.insert(to.to_string(), o);
            }
            None => {
                self.made.insert(to.to_string());
            }
        }
    }
}

/// The ids of `Dep::path`, in the order the paths are first met.
#[derive(Default)]
struct PathIds {
    ids: HashMap<String, usize>,
    paths: Vec<String>,
    /// Per path met, the ids of what is below each directory above it that the trace changes.
    above: Vec<Vec<usize>>,
}

impl PathIds {
    fn id(&mut self, p: &str) -> usize {
        if let Some(i) = self.ids.get(p) {
            return *i;
        }
        self.paths.push(p.to_string());
        self.above.push(Vec::new());
        self.ids.insert(p.to_string(), self.paths.len() - 1);
        self.paths.len() - 1
    }

    fn path(&mut self, p: &str, dirs: &HashSet<&str>) -> usize {
        let new = !self.ids.contains_key(p);
        let i = self.id(p);
        if new {
            self.above[i] = p.match_indices('/').map(|(j, _)| &p[..j]).filter(|d| dirs.contains(d)).map(|d| self.id(&format!("{d}/"))).collect();
        }
        i
    }
}

/// A loaded trace file.
#[derive(Debug)]
pub struct TraceFile {
    /// The node's `file`, as written in the abstract.
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub header: Header,
    pub lines: Vec<Line>,
    /// Line indices per lane, in order.
    pub lanes: Vec<Vec<usize>>,
    pub opens: Vec<OpenInfo>,
    /// Per path read without being created by the trace, by its name before the run: the end of
    /// the farthest read past what the trace had written there, so the file under `--root` must
    /// be at least that long.
    pub read_extent: HashMap<String, i64>,
    /// The paths of `inputs` whose own bytes the trace reads, mapped or not, in order: what a
    /// run of it reads and did not make (`cold`).
    pub reads: Vec<String>,
    /// Paths the trace names without creating them (opens, stats, unlinks), each by its name
    /// before the run, whatever the trace renamed since: must exist.
    pub inputs: Vec<String>,
    /// Those of `inputs` the trace only lists, and below which it makes a file and reads, stats, and removes
    /// nothing it did not make: in an object store, where a prefix exists by its keys, its own keys make it
    /// (RC11), or its marker of a directory there or below, which a replay does not put (RC12). With each, whether it was listed before the first of them.
    filled: BTreeMap<String, bool>,
    /// The names the trace renames an input to, one the header does not say among them: an export
    /// before 2026-12-31 has it in `creates`.
    brought: BTreeSet<String>,
    /// The names it renames one from.
    taken: BTreeSet<String>,
    /// The inputs the trace writes to, cuts, removes, renames, or renames over: how many, and the first.
    loses: Option<(usize, String)>,
    /// A bound on the descriptors live at once: each lane's most, summed, however the lanes keep
    /// pace (2026-12-30, RC5: the most in line order, which a replay passes).
    pub peak_open: u64,
    /// Ops in the file, members of a group counted each.
    pub ops: u64,
    /// Path order, op by op, and where each op's begins (`deps`).
    deps: Vec<Dep>,
    dep_at: Vec<usize>,
    /// Every path the file names, and `dir/` for what is below a directory it changes
    /// (`Dep::path` indexes it).
    pub changed: Vec<String>,
}

impl TraceFile {
    /// Load `path` and check its sha256 against the node's.
    pub fn load(name: &str, path: &Path, sha256: &str) -> Result<TraceFile> {
        let bytes = std::fs::read(path).map_err(|e| anyhow!("trace `{name}`: {}: {e}", path.display()))?;
        let got = {
            let d = Sha256::digest(&bytes);
            let mut s = String::with_capacity(64);
            for b in d {
                s.push_str(&format!("{:02x}", b));
            }
            s
        };
        if got != sha256 {
            bail!("trace `{name}`: {} has sha256 {got}, the abstract names {sha256}", path.display());
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| anyhow!("trace `{name}`: not UTF-8: {e}"))?;
        let mut it = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
        let (h, first) = it.next().ok_or_else(|| anyhow!("trace `{name}`: empty file"))?;
        let header: Header = serde_json::from_str(first).map_err(|e| anyhow!("trace `{name}`: header: {e}"))?;
        if header.aeiou_trace != FORMAT {
            bail!("trace `{name}`: aeiou_trace {} is not {FORMAT}", header.aeiou_trace);
        }
        for p in header.creates.iter().chain(&header.in_doubt).chain(&header.moved_to) {
            check_path(name, h + 1, p, false)?;
        }
        // the header's count is a hint, never trusted for an allocation
        let mut lines = Vec::with_capacity(header.lines.min(text.len() / 32));
        for (i, l) in it {
            let mut line: Line = serde_json::from_str(l).map_err(|e| anyhow!("trace `{name}`: line {}: {e}", i + 1))?;
            line.no = i + 1;
            check_paths(name, i + 1, &line.op)?;
            check_shape(name, i + 1, &line)?;
            lines.push(line);
        }
        // a lane is numbered in order of first op, so there are at most as many as lines
        // (the header's count, when it gives one, is checked against the file's in `index`)
        let most = if header.lanes != 0 { header.lanes } else { lines.len() };
        if let Some(l) = lines.iter().find(|l| l.lane >= most) {
            bail!("trace `{name}`: line {}: lane {} out of range ({} lane(s){})", l.no, l.lane, most, if header.lanes != 0 { " in the header" } else { ", one per line at most" });
        }
        let mut tf = TraceFile { name: name.to_string(), path: path.to_path_buf(), sha256: got, header, lines, lanes: Vec::new(), opens: Vec::new(), read_extent: HashMap::new(), reads: Vec::new(), inputs: Vec::new(), filled: BTreeMap::new(), brought: BTreeSet::new(), taken: BTreeSet::new(), loses: None, peak_open: 0, ops: 0, deps: Vec::new(), dep_at: Vec::new(), changed: Vec::new() };
        tf.index()?;
        tf.path_order();
        Ok(tf)
    }

    /// Lanes, open ids, uses and closes, the read extents, and the peak of open descriptors.
    fn index(&mut self) -> Result<()> {
        let name = self.name.clone();
        let mut opens: Vec<OpenInfo> = Vec::new();
        let mut lanes: Vec<Vec<usize>> = Vec::new();
        let mut pos: Vec<i64> = Vec::new();
        let mut names = Names::default();
        // per open id, the input its file is, and per input the end of what the trace wrote
        let mut of: Vec<Option<String>> = Vec::new();
        let mut wrote: HashMap<String, i64> = HashMap::new();
        // per open id, the input an open with `CREAT` found there, which `names` has as made (RC11): what it
        // writes is the trace's to a reader that had the file open. `files` has what each name holds: one
        // removed or renamed away is the trace's when made again
        let mut adds: Vec<Option<String>> = Vec::new();
        let mut files = Names::default();
        // per open id, whether its writes go to the file's end; and per input, the bytes so added where the
        // file does not say at what offset: it held, before, no less than a read's end but for these
        let mut appends: Vec<bool> = Vec::new();
        let mut grown: HashMap<String, i64> = HashMap::new();
        let mut inputs: Vec<String> = Vec::new();
        let mut seen_input: HashSet<String> = HashSet::new();
        let mut extent: HashMap<String, i64> = HashMap::new();
        let mut reads: std::collections::BTreeSet<String> = Default::default();
        let mut ops = 0u64;
        // lanes run beside one another at whatever pace the storage gives, so the most open at
        // once is every lane at its own most: per lane, those its opens hold now, and the most
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut by: Vec<usize> = Vec::new(); // per open id, the lane that opened it
        // per input only listed as yet, whether the trace has made a file below it, and had before it was listed
        let mut filled: BTreeMap<String, (bool, bool)> = BTreeMap::new();
        let mut input = |p: &str, names: &Names, lists: bool, filled: &mut BTreeMap<String, (bool, bool)>| {
            if let Some(o) = names.input(p) {
                if !lists {
                    filled.remove(&o);
                }
                if seen_input.insert(o.clone()) {
                    if lists && o == p {
                        let made = !Names::tree(|r| names.made.range(r).take(1).collect(), p).is_empty();
                        let marked = self.header.marked.contains(&o) || !Names::tree(|r| self.header.marked.range(r).take(1).collect(), &o).is_empty();
                        filled.insert(o.clone(), (made || marked, made));
                    }
                    inputs.push(o);
                }
            }
        };
        // what was there before that an op takes away, by its name then; what a rename replaces
        // is known to be one only if an op named it (`false`)
        let mut lost: Vec<(String, bool)> = Vec::new();
        // per open id, the path there before that it holds, one its `CREAT` found there included
        // (`creates` and `in_doubt` have those it may have made, but for one whose size then is told), until
        // the first op that changes what is in it
        let doubt = self.header.in_doubt.iter().filter(|p| !self.header.in_doubt_sizes.contains_key(*p));
        let listed: HashSet<&str> = self.header.creates.iter().chain(doubt).map(String::as_str).collect();
        let mut holds: Vec<Option<String>> = Vec::new();
        // per path a `CREAT` open found in no list, its name before: `names` has it as made, so that it
        // is no input, and what a later call does to it is still done to what was there; one removed
        // or cut since may stay, its name in `lost` already
        let mut kept: BTreeMap<String, String> = BTreeMap::new();
        // per open id, the ordinal of the last op that names it, whether any closes it, and its
        // lane: its descriptor lives until then, or, never closed or let go by another lane,
        // which may come to it at any time, to the end
        let mut last: Vec<(u64, bool, usize)> = Vec::new();
        let mut g = 0u64;
        for line in &self.lines {
            for op in line.op.members() {
                g += 1;
                if let LineOp::Open { .. } = op {
                    last.push((g, false, line.lane));
                } else if let Some(l) = op.fd().and_then(|fd| last.get_mut(fd)) {
                    *l = (g, l.1 || matches!(op, LineOp::Close { .. }), line.lane);
                }
            }
        }
        for (i, line) in self.lines.iter_mut().enumerate() {
            while lanes.len() <= line.lane {
                lanes.push(Vec::new());
                live.push((0, 0));
            }
            lanes[line.lane].push(i);
            line.g0 = ops as usize;
            let no = line.no;
            let past = |what: &str| anyhow!("trace `{name}`: line {no}: the {what} passes the largest file offset (2^63 - 1)");
            for op in line.op.members() {
                ops += 1;
                if let LineOp::Open { fd, path, flags, ret, .. } = op {
                    if *fd != opens.len() {
                        bail!("trace `{name}`: line {}: open id {fd} out of order (expected {})", no, opens.len());
                    }
                    let failed = matches!(ret, Ret::Err(_));
                    opens.push(OpenInfo { path: path.clone(), uses: 0, closes: 0, after: 0, writable: flags.iter().any(|f| matches!(f, OpenFlag::WRONLY | OpenFlag::RDWR)), failed, direct: flags.contains(&OpenFlag::DIRECT), written: 0, unordered: None });
                    pos.push(0);
                    of.push(None);
                    holds.push(None);
                    adds.push(None);
                    appends.push(flags.contains(&OpenFlag::APPEND));
                    by.push(line.lane);
                    if !failed {
                        let made = flags.contains(&OpenFlag::CREAT) && (flags.contains(&OpenFlag::EXCL) || listed.contains(path.as_str()) || names.in_made(path));
                        if made {
                            kept.remove(path);
                        }
                        holds[*fd] = names.input(path).filter(|_| !made).or_else(|| kept.get(path).cloned());
                        if let (true, Some(o)) = (flags.contains(&OpenFlag::CREAT), &holds[*fd]) {
                            kept.insert(path.clone(), o.clone());
                        }
                        if flags.contains(&OpenFlag::TRUNC) {
                            lost.extend(holds[*fd].take().map(|o| (o, true)));
                        }
                        let (now, most) = &mut live[line.lane];
                        *now += 1;
                        *most = (*now).max(*most);
                        if flags.contains(&OpenFlag::CREAT) {
                            if made || files.in_made(path) {
                                files.make(path);
                            }
                            adds[*fd] = files.input(path);
                            names.make(path);
                            if !filled.is_empty() {
                                for (i, _) in path.match_indices('/') {
                                    filled.entry(path[..i].to_string()).and_modify(|f| f.0 = true);
                                }
                            }
                        } else {
                            input(path, &names, flags.contains(&OpenFlag::DIRECTORY), &mut filled);
                            of[*fd] = names.input(path);
                        }
                    }
                    continue;
                }
                if let Some(fd) = op.fd() {
                    let info = opens.get_mut(fd).ok_or_else(|| anyhow!("trace `{name}`: line {no}: open id {fd} before its open"))?;
                    if info.failed {
                        bail!("trace `{name}`: line {no}: open id {fd} is used, and its open failed in the trace");
                    }
                    match op {
                        LineOp::Close { .. } => {
                            info.closes += 1;
                            info.after = 0;
                        }
                        _ => {
                            info.uses += 1;
                            info.after += usize::from(info.closes > 0);
                        }
                    }
                    if last[fd] == (ops, true, by[fd]) {
                        live[by[fd]].0 = live[by[fd]].0.saturating_sub(1);
                    }
                    // a range only reserved changes nothing of the file's
                    if match op {
                        LineOp::Write { ret, .. } => ret.count() > 0,
                        LineOp::Ftruncate { ret, .. } => matches!(ret, Ret::Int(_)),
                        LineOp::Fallocate { mode, ret, .. } => matches!(ret, Ret::Int(_)) && mode[..] != [FallocFlag::KEEP_SIZE],
                        _ => false,
                    } {
                        lost.extend(holds[fd].take().map(|o| (o, true)));
                    }
                    match op {
                        LineOp::Write { offset, ret, .. } if ret.count() > 0 => {
                            let off = offset.unwrap_or(pos[fd]);
                            if off != info.written && info.unordered.is_none() {
                                info.unordered = Some((off, info.written));
                            }
                            let end = off.saturating_add(ret.count().max(0));
                            info.written = info.written.max(end);
                            if let Some(o) = of[fd].as_ref().or(adds[fd].as_ref()) {
                                if appends[fd] && offset.is_none() {
                                    let g = grown.entry(o.clone()).or_insert(0);
                                    *g = g.saturating_add(ret.count());
                                } else {
                                    let e = wrote.entry(o.clone()).or_insert(0);
                                    *e = (*e).max(end);
                                }
                            }
                        }
                        // a range reserved past the end is none of the file's
                        LineOp::Fallocate { mode, .. } if mode.contains(&FallocFlag::KEEP_SIZE) => {}
                        // a file made longer holds zeros there, not the application's data
                        LineOp::Ftruncate { len: end, ret: Ret::Int(_), .. } | LineOp::Fallocate { len: end, ret: Ret::Int(_), .. } => {
                            if let Some(o) = of[fd].as_ref().or(adds[fd].as_ref()) {
                                let from = if let LineOp::Fallocate { offset, .. } = op { *offset } else { 0 };
                                let e = wrote.entry(o.clone()).or_insert(0);
                                *e = (*e).max(end.saturating_add(from));
                            }
                        }
                        LineOp::Read { offset, ret, mapped, .. } => {
                            let off = offset.unwrap_or(pos[fd]);
                            let end = off.checked_add(ret.count().max(0)).ok_or_else(|| past("read's end"))?;
                            let end = end - of[fd].as_ref().and_then(|o| grown.get(o)).unwrap_or(&0);
                            let past = |o: &str| ret.count() > 0 && end > wrote.get(o).copied().unwrap_or(0);
                            // a read that returned nothing (at or past the end) says the file
                            // was no longer than its offset, not that it was at least that long
                            if let Some(o) = of[fd].as_ref().filter(|o| !mapped && past(o)) {
                                let e = extent.entry(o.clone()).or_insert(0);
                                *e = (*e).max(end);
                            }
                            if let Some(o) = of[fd].as_ref().filter(|o| past(o)) {
                                if !reads.contains(o) {
                                    reads.insert(o.clone());
                                }
                            }
                        }
                        _ => {}
                    }
                    if let Some(p) = moved(op, pos[fd]).map_err(past)? {
                        pos[fd] = p;
                    }
                    continue;
                }
                match op {
                    LineOp::Stat { path, ret } | LineOp::Access { path, ret, .. } | LineOp::Unlink { path, ret } | LineOp::Truncate { path, ret, .. } | LineOp::Rmdir { path, ret } => {
                        if !matches!(ret, Ret::Err(_)) {
                            input(path, &names, false, &mut filled);
                            if let (LineOp::Truncate { len, .. }, Some(o)) = (op, names.input(path)) {
                                let e = wrote.entry(o).or_insert(0);
                                *e = (*e).max(*len);
                            }
                            if let LineOp::Unlink { .. } | LineOp::Rmdir { .. } | LineOp::Truncate { .. } = op {
                                lost.extend(names.input(path).or_else(|| kept.get(path).cloned()).map(|o| (o, true)));
                            }
                            if let LineOp::Unlink { .. } | LineOp::Rmdir { .. } = op {
                                files.make(path);
                            }
                        }
                    }
                    LineOp::Mkdir { path, ret, .. } => {
                        if !matches!(ret, Ret::Err(_)) {
                            names.make(path);
                            files.make(path);
                        }
                    }
                    LineOp::Rename { path, to, ret } => {
                        if !matches!(ret, Ret::Err(_)) {
                            input(path, &names, false, &mut filled);
                            if names.input(path).is_some() && path != to {
                                self.brought.insert(to.clone());
                                self.taken.insert(path.clone());
                            }
                            if path != to {
                                lost.extend(names.input(path).map(|o| (o, true)));
                                lost.extend(names.input(to).map(|o| (o, false)));
                                lost.extend([path, to].into_iter().filter_map(|p| kept.get(p)).map(|o| (o.clone(), true)));
                                for k in kept.keys().filter(|k| *k == path || k.strip_prefix(path.as_str()).is_some_and(|r| r.starts_with('/'))).cloned().collect::<Vec<_>>() {
                                    let o = kept.remove(&k).unwrap();
                                    kept.insert(format!("{to}{}", &k[path.len()..]), o);
                                }
                                files.rename(path, to);
                                files.make(path);
                            }
                            names.rename(path, to);
                        }
                    }
                    _ => {}
                }
            }
        }
        if lanes.len() != self.header.lanes && self.header.lanes != 0 {
            bail!("trace `{name}`: {} lanes in the file, the header says {}", lanes.len(), self.header.lanes);
        }
        self.lanes = lanes;
        self.opens = opens;
        self.read_extent = extent;
        self.reads = reads.into_iter().collect();
        lost.retain(|(p, known)| *known || seen_input.contains(p));
        let mut each = HashSet::new();
        lost.retain(|(p, _)| each.insert(p.clone()));
        self.loses = lost.first().map(|(p, _)| (lost.len(), p.clone()));
        filled.retain(|_, f| f.0);
        let judged: BTreeSet<&String> = inputs.iter().filter(|p| !filled.contains_key(*p)).collect();
        self.filled = filled.iter().filter(|(p, _)| !judged.range(format!("{p}/")..).next().is_some_and(|i| i.starts_with(&format!("{p}/")))).map(|(p, f)| (p.clone(), !f.1)).collect();
        self.inputs = inputs;
        self.peak_open = live.iter().map(|l| l.1).sum();
        self.ops = ops;
        Ok(())
    }

    /// The most `submit` members in flight at once, a thread each under a blocking backend: every
    /// lane at its widest.
    pub fn members(&self) -> usize {
        let wide = |i: &usize| if let LineOp::Submit { ops } = &self.lines[*i].op { ops.len() } else { 0 };
        self.lanes.iter().map(|l| l.iter().map(wide).max().unwrap_or(0)).sum()
    }

    pub fn lanes(&self) -> usize {
        self.lanes.len()
    }

    /// The paths of `creates` the run needs absent and `--clean-namespaces` removes: none that is
    /// an input or holds one (an export before 2026-12-30 listed a file the trace read and then
    /// renamed another over), or that an input is renamed to; and none at or below one an input is
    /// renamed from, whose contents before the trace it does not show, nor, in such an older file,
    /// below one it is renamed to.
    fn made(&self) -> impl Iterator<Item = &String> {
        let old = self.header.creates.iter().any(|p| self.brought.contains(p));
        let within = |p: &str, of: &BTreeSet<String>| !of.is_empty() && p.char_indices().filter(|c| c.1 == '/').map(|c| &p[..c.0]).chain([p]).any(|d| of.contains(d));
        let inputs: BTreeSet<&str> = self.inputs.iter().map(String::as_str).collect();
        self.header.creates.iter().filter(move |p| {
            let below = format!("{p}/");
            !self.brought.contains(p.as_str()) && !within(p, &self.taken) && !(old && within(p, &self.brought)) && !inputs.contains(p.as_str()) && !inputs.range(below.as_str()..).next().is_some_and(|i| i.starts_with(&below))
        })
    }

    /// Whether a call follows the input `p`, a link to `made`, before the trace makes that: not one only on the
    /// link itself, nor one that finds there what the replay has made by then (`rm latest` looks at it first).
    fn goes_through(&self, p: &str, made: &str) -> bool {
        let mut names = Names::default();
        let ops = self.lines.iter().flat_map(|l| l.op.members());
        let makes = |op: &LineOp| match op {
            LineOp::Open { path, flags, ret: Ret::Int(_), .. } => flags.contains(&OpenFlag::CREAT) && path == made,
            LineOp::Mkdir { path, ret: Ret::Int(_), .. } | LineOp::Rename { to: path, ret: Ret::Int(_), .. } => path == made,
            _ => false,
        };
        ops.take_while(|op| !makes(op)).any(|op| {
            match op {
                LineOp::Open { path, ret: Ret::Int(_), .. } | LineOp::Stat { path, ret: Ret::Int(_) } | LineOp::Access { path, ret: Ret::Int(_), .. } | LineOp::Truncate { path, ret: Ret::Int(_), .. } => return follows(op) && names.input(path).as_deref() == Some(p),
                LineOp::Unlink { path, ret: Ret::Int(_) } | LineOp::Mkdir { path, ret: Ret::Int(_), .. } => names.make(path),
                LineOp::Rename { path, to, ret: Ret::Int(_) } if path != to => {
                    names.rename(path, to);
                    names.make(path);
                }
                _ => {}
            }
            false
        })
    }

    /// The opens written to after their last close line, or never closed: the application's exit
    /// closed them.
    pub fn left_open(&self) -> impl Iterator<Item = &OpenInfo> {
        self.opens.iter().filter(|o| o.writable && !o.failed && o.uses > 0 && (o.closes == 0 || o.after > 0))
    }

    /// What op `g` (its ordinal) waits for under path order: nothing for an op on a path the
    /// trace never changes, below no directory it changes.
    pub fn deps(&self, g: usize) -> &[Dep] {
        &self.deps[self.dep_at[g]..self.dep_at[g + 1]]
    }

    /// Path order (module doc): which ops change which paths, and what each op waits for.
    fn path_order(&mut self) {
        // the directories the trace makes, renames, or removes, with a path it names below them
        let mut dirs: HashSet<&str> = HashSet::new();
        let mut above: HashSet<&str> = HashSet::new();
        for line in &self.lines {
            let (a, b, moves) = match &line.op {
                LineOp::Mkdir { path, .. } | LineOp::Rmdir { path, .. } => (path, None, true),
                LineOp::Rename { path, to, .. } => (path, Some(to), true),
                LineOp::Open { path, .. } | LineOp::Stat { path, .. } | LineOp::Access { path, .. } | LineOp::Unlink { path, .. } | LineOp::Truncate { path, .. } => (path, None, false),
                _ => continue,
            };
            for p in [Some(a), b].into_iter().flatten() {
                above.extend(p.match_indices('/').map(|(i, _)| &p[..i]));
                if moves {
                    dirs.insert(p);
                }
            }
        }
        dirs.retain(|d| above.contains(d));
        let mut ids = PathIds::default();
        let mut writable = vec![false; self.opens.len()];
        // each open's file by its name now, where a rename moved it, and the opens by that name:
        // an op through one is on both its names (a log rotated under its writer, 2026-12-30)
        let mut now: Vec<Option<String>> = vec![None; self.opens.len()];
        let mut held: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        // per op: what it touches, whether it changes it, and whether it is through an open
        let mut touched: Vec<(usize, bool, bool)> = Vec::new();
        let mut at: Vec<usize> = vec![0];
        for line in &self.lines {
            let members: Vec<&LineOp> = match &line.op {
                LineOp::Submit { ops } => ops.iter().collect(),
                op => vec![op],
            };
            for op in members {
                // its paths, whether it changes them, and whether it changes what is below them
                // (a directory made that was there is not made)
                let (p, to, changes, tree) = match op {
                    LineOp::Open { fd, path, flags, .. } => {
                        writable[*fd] = flags.iter().any(|f| matches!(f, OpenFlag::WRONLY | OpenFlag::RDWR));
                        (path, None, flags.iter().any(|f| matches!(f, OpenFlag::CREAT | OpenFlag::TRUNC)), false)
                    }
                    LineOp::Write { fd, .. } | LineOp::Ftruncate { fd, .. } | LineOp::Fallocate { fd, .. } => (&self.opens[*fd].path, None, true, false),
                    LineOp::Close { fd, .. } | LineOp::Fsync { fd, .. } | LineOp::Fdatasync { fd, .. } => (&self.opens[*fd].path, None, writable[*fd], false),
                    LineOp::Read { fd, .. } | LineOp::Lseek { fd, .. } | LineOp::Fstat { fd, .. } | LineOp::Readdir { fd, .. } | LineOp::Ioctl { fd, .. } | LineOp::Fadvise { fd, .. } => (&self.opens[*fd].path, None, false, false),
                    LineOp::Stat { path, .. } | LineOp::Access { path, .. } => (path, None, false, false),
                    LineOp::Unlink { path, .. } | LineOp::Truncate { path, .. } => (path, None, true, false),
                    LineOp::Mkdir { path, ret, .. } => (path, None, true, matches!(ret, Ret::Int(_))),
                    LineOp::Rmdir { path, .. } => (path, None, true, true),
                    LineOp::Rename { path, to, .. } => (path, Some(to), true, true),
                    LineOp::Submit { .. } => unreachable!("a group holds no group"),
                };
                let from = touched.len();
                // each once, changed when any of the op's names says so
                let name = op.fd().and_then(|fd| now[fd].clone());
                let mut touch = |i: usize, m: bool| match touched[from..].iter_mut().find(|t| t.0 == i) {
                    Some(t) => t.1 |= m,
                    None => touched.push((i, m, op.fd().is_some())),
                };
                for p in [Some(p), to, name.as_ref()].into_iter().flatten() {
                    let i = ids.path(p, &dirs);
                    touch(i, changes);
                    ids.above[i].iter().for_each(|&d| touch(d, false));
                    if tree && dirs.contains(p.as_str()) {
                        touch(ids.id(&format!("{p}/")), true);
                    }
                }
                at.push(touched.len());
                match op {
                    LineOp::Open { fd, path, ret: Ret::Int(_), .. } => held.entry(path.clone()).or_default().push(*fd),
                    // the file is out of its directory: a later rename of the name is another's
                    LineOp::Unlink { path, ret: Ret::Int(_) } => {
                        held.remove(path);
                    }
                    LineOp::Rename { path, to, ret: Ret::Int(_) } if path != to => {
                        held.remove(to);
                        let below = held.range(format!("{path}/")..format!("{path}0")).map(|(k, _)| k.clone());
                        for k in std::iter::once(path.clone()).chain(below).collect::<Vec<_>>() {
                            let Some(fds) = held.remove(&k) else { continue };
                            let k = format!("{to}{}", &k[path.len()..]);
                            for &fd in &fds {
                                now[fd] = Some(k.clone());
                            }
                            held.entry(k).or_default().extend(fds);
                        }
                    }
                    _ => {}
                }
            }
        }
        let paths = ids.paths;
        let mut last = vec![None; paths.len()];
        for g in 0..at.len() - 1 {
            for (p, _, _) in touched[at[g]..at[g + 1]].iter().filter(|t| t.1) {
                last[*p] = Some(g);
            }
        }
        let mut count = vec![0usize; paths.len()];
        let mut mcount = vec![0usize; paths.len()];
        let mut deps = Vec::new();
        let mut dep_at = vec![0];
        for g in 0..at.len() - 1 {
            for &(p, m, open) in &touched[at[g]..at[g + 1]] {
                let Some(l) = last[p] else { continue };
                // through an open, what is below a directory is reached whatever is done to the
                // directory: only a later change of it waits for the op
                if open && !m && l < g && paths[p].ends_with('/') {
                    continue;
                }
                deps.push(Dep { path: p, k: count[p], mk: mcount[p], mutating: m });
                count[p] += 1;
                if m {
                    mcount[p] += 1;
                }
            }
            dep_at.push(deps.len());
        }
        self.deps = deps;
        self.dep_at = dep_at;
        self.changed = paths;
    }

    /// The VM's `Op` for one line op. `cur` gives an open id's current position for a
    /// sequential read or write; `pos_after` says what to set it to afterwards.
    pub fn build<'c>(&'c self, op: &'c LineOp, cur: impl Fn(usize) -> i64) -> Built<'c> {
        let path = |fd: &usize| self.opens[*fd].path.as_str();
        let mut oid = op.fd();
        let built = match op {
            LineOp::Open { fd, path: p, flags, mode, ret, .. } => {
                oid = Some(*fd);
                let aux = open_aux(flags, *mode);
                Op { kind: OpKind::Open, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None }
            }
            LineOp::Close { fd, ret } => Op { kind: OpKind::Close, path: path(fd), path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Read { fd, offset, len, ret, .. } => {
                let off = offset.unwrap_or_else(|| cur(*fd));
                Op { kind: OpKind::Read, path: path(fd), path2: None, offset: off, len: *len, bytes: ret.count().max(0), aux: 0, expect: ret.expect(), positioned: offset.is_some(), seed: 0, capped: false, content: None }
            }
            LineOp::Write { fd, offset, len, ret, .. } => {
                let off = offset.unwrap_or_else(|| cur(*fd));
                Op { kind: OpKind::Write, path: path(fd), path2: None, offset: off, len: *len, bytes: ret.count().max(0), aux: 0, expect: ret.expect(), positioned: offset.is_some(), seed: 0, capped: false, content: None }
            }
            LineOp::Lseek { fd, offset, whence, ret } => {
                Op { kind: OpKind::Lseek, path: path(fd), path2: None, offset: *offset, len: 0, bytes: ret.count(), aux: *whence as u64, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None }
            }
            LineOp::Fstat { fd, ret } => Op { kind: OpKind::Fstat, path: path(fd), path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Fsync { fd, ret } => Op { kind: OpKind::Fsync, path: path(fd), path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Fdatasync { fd, ret } => Op { kind: OpKind::Fdatasync, path: path(fd), path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Readdir { fd, ret } => Op { kind: OpKind::Readdir, path: path(fd), path2: None, offset: 0, len: 0, bytes: -1, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Ioctl { fd, request, ret } => Op { kind: OpKind::Ioctl, path: path(fd), path2: None, offset: 0, len: 0, bytes: 0, aux: *request as u64, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Fadvise { fd, offset, len, advice, ret } => Op { kind: OpKind::Fadvise, path: path(fd), path2: None, offset: *offset, len: *len, bytes: 0, aux: *advice as u64, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Ftruncate { fd, len, ret } => Op { kind: OpKind::Ftruncate, path: path(fd), path2: None, offset: 0, len: *len, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Fallocate { fd, offset, len, mode, ret } => Op { kind: OpKind::Fallocate, path: path(fd), path2: None, offset: *offset, len: *len, bytes: 0, aux: FallocFlag::mode(mode), expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Stat { path: p, ret } => Op { kind: OpKind::Stat, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Access { path: p, mode, ret } => Op { kind: OpKind::Access, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux: crate::ast::AccessMode::bits(mode) as u64, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Truncate { path: p, len, ret } => Op { kind: OpKind::Truncate, path: p, path2: None, offset: 0, len: *len, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Unlink { path: p, ret } => Op { kind: OpKind::Unlink, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Mkdir { path: p, mode, ret } => Op { kind: OpKind::Mkdir, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux: mode.unwrap_or(0o777) as u64, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Rmdir { path: p, ret } => Op { kind: OpKind::Rmdir, path: p, path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Rename { path: p, to, ret } => Op { kind: OpKind::Rename, path: p, path2: Some(to), offset: 0, len: 0, bytes: 0, aux: 0, expect: ret.expect(), positioned: false, seed: 0, capped: false, content: None },
            LineOp::Submit { .. } => unreachable!("build() on a group; build its members"),
        };
        // `index` walked the same ops in the same order and refused an overflow
        let pos_after = op.fd().and_then(|fd| moved(op, cur(fd)).expect("index checked every position"));
        Built { op: built, oid, pos_after, mapped: matches!(op, LineOp::Read { mapped: true, .. }), buffered: matches!(op, LineOp::Read { direct: false, .. } | LineOp::Write { direct: false, .. }) }
    }
}

/// Where `op` leaves its open id's position, `cur` before it (`None`: where it was). The one
/// rule for `index` (the extents the root check holds an input to) and `build` (the dry run's
/// walk and the run): a read or write without `offset` moves it by what the call returned, 0
/// when it failed; an `lseek` sets it to what it returned, and a failed one leaves it, as the
/// kernel does. `Err` names what passed the largest file offset.
fn moved(op: &LineOp, cur: i64) -> std::result::Result<Option<i64>, &'static str> {
    Ok(match op {
        LineOp::Read { offset: None, ret, .. } => Some(cur.checked_add(ret.count().max(0)).ok_or("read's end")?),
        LineOp::Write { offset: None, ret, .. } => Some(cur.checked_add(ret.count().max(0)).ok_or("write's end")?),
        LineOp::Lseek { ret: Ret::Int(n), .. } if *n >= 0 => Some(*n),
        _ => None,
    })
}

pub struct Built<'c> {
    pub op: Op<'c>,
    pub oid: Option<usize>,
    pub pos_after: Option<i64>,
    /// A mapping's read: fewer bytes than its range are the file's end (`LineOp::Read`).
    pub mapped: bool,
    /// `O_DIRECT` was off its open by then (`LineOp::Read`'s `direct`).
    pub buffered: bool,
}

impl Built<'_> {
    /// Before the op is issued on `file`: `O_DIRECT` taken off the descriptor where the program had
    /// it off, once an open, in no op's time; not where the backend makes every open direct.
    pub fn undirect(&self, file: &crate::backend::OpenFile, every: bool) -> Result<()> {
        if !self.buffered || every {
            return Ok(());
        }
        file.undirect().map_err(|e| anyhow!("taking O_DIRECT off {}: {e}", self.op.path))
    }
}

/// An `OpCtx` that owns its parts: the enclosing position of a `trace` node, from which each
/// op's context is made by appending the lane and the line's ordinal in it.
#[derive(Debug, Clone)]
pub struct OwnedCtx {
    pub template: String,
    pub actor: i64,
    pub indices: Vec<i64>,
    pub phase: Option<String>,
}

impl OwnedCtx {
    pub fn of(ctx: &OpCtx) -> Self {
        OwnedCtx { template: ctx.template.to_string(), actor: ctx.actor, indices: ctx.indices.to_vec(), phase: ctx.phase.map(|p| p.to_string()) }
    }
    pub fn ctx<'c>(&'c self, indices: &'c [i64]) -> OpCtx<'c> {
        OpCtx { template: &self.template, actor: self.actor, indices, phase: self.phase.as_deref() }
    }
}

/// One step of a walk in line order: what the dry run and the metrics walk consume.
pub enum Step<'c> {
    /// The think time before a line, as `compute`.
    Gap { lane: usize, ns: i64 },
    /// A group of `n` ops issued together follows (the members come as `Op`s).
    Group { lane: usize, n: usize },
    /// `oid`: the open id the op names, an open its own.
    /// `buffered` as `Built`'s.
    Op { lane: usize, op: Op<'c>, oid: Option<usize>, buffered: bool, indices: &'c [i64] },
}

/// Walk the file in line order (the order the calls returned), tracking positions per open
/// id, with each op's indices the enclosing ones plus `[lane, ordinal in lane]`.
pub fn walk(tf: &TraceFile, base: &[i64], mut f: impl FnMut(Step<'_>) -> Result<()>) -> Result<()> {
    let n = base.len();
    let mut idx: Vec<i64> = base.to_vec();
    idx.extend_from_slice(&[0, 0]);
    let mut pos = vec![0i64; tf.opens.len()];
    let mut ord = vec![0i64; tf.lanes()];
    let mut end = vec![0i64; tf.lanes()];
    let mut begun = vec![false; tf.lanes()];
    for line in &tf.lines {
        let lane = line.lane;
        let gap = if begun[lane] { line.t - end[lane] } else { line.t };
        begun[lane] = true;
        end[lane] = line.t + line.dur;
        f(Step::Gap { lane, ns: gap.max(0) })?;
        idx[n] = lane as i64;
        idx[n + 1] = ord[lane];
        ord[lane] += 1;
        let members: Vec<&LineOp> = match &line.op {
            LineOp::Submit { ops } => {
                f(Step::Group { lane, n: ops.len() })?;
                ops.iter().collect()
            }
            op => vec![op],
        };
        for op in members {
            let b = tf.build(op, |fd| pos[fd]);
            if let (Some(fd), Some(p)) = (b.oid, b.pos_after) {
                pos[fd] = p;
            }
            f(Step::Op { lane, op: b.op, oid: b.oid, buffered: b.buffered, indices: &idx })?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- the abstract's trace nodes

/// Every `trace` node of the AST: `(file, sha256, actor template)`.
pub fn refs(ast: &Ast) -> Vec<(&str, &str, &str)> {
    nodes(ast).into_iter().map(|(file, sha, template, _)| (file, sha, template)).collect()
}

/// `refs`, and whether the node is in a body that may run more than once.
fn nodes(ast: &Ast) -> Vec<(&str, &str, &str, bool)> {
    fn body<'a>(nodes: &'a [Node], template: &'a str, again: bool, out: &mut Vec<(&'a str, &'a str, &'a str, bool)>) {
        for n in nodes {
            match n {
                Node::Trace { file, sha256 } => out.push((file, sha256, template, again)),
                Node::Loop { body: b, .. } | Node::Parallel { body: b, .. } | Node::Loader { body: b, .. } => body(b, template, true, out),
                Node::Phase { body: b, .. } | Node::Submit { body: b, .. } | Node::Answered { body: b, .. } | Node::Span { body: b, .. } => body(b, template, again, out),
                Node::Cond { then, otherwise, .. } => {
                    body(then, template, again, out);
                    if let Some(o) = otherwise {
                        body(o, template, again, out);
                    }
                }
                Node::Answer { then, otherwise, .. } => {
                    body(then, template, again, out);
                    body(otherwise, template, again, out);
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    for (name, a) in &ast.actors {
        body(&a.body, name, false, &mut out);
    }
    out
}

/// Load every trace file an AST names, relative to `dir` (the document's directory).
pub fn load_all(ast: &Ast, dir: &Path) -> Result<HashMap<String, Arc<TraceFile>>> {
    let mut out: HashMap<String, Arc<TraceFile>> = HashMap::new();
    for (file, sha, _) in refs(ast) {
        if let Some(t) = out.get(file) {
            if t.sha256 != sha {
                bail!("trace `{file}` is named with two sha256 values");
            }
            continue;
        }
        let path = if Path::new(file).is_absolute() { PathBuf::from(file) } else { dir.join(file) };
        out.insert(file.to_string(), Arc::new(TraceFile::load(file, &path, sha)?));
    }
    Ok(out)
}

// ---------------------------------------------------------------- before the gate

/// A path in a trace file is taken under `--root`: it must be relative and stay below it
/// (no `..`, not absolute, not empty), so nothing a trace opens, changes, creates, or
/// `--clean-namespaces` removes is outside `--root`. The root itself (`.`, what the exporter
/// writes for it) may be read (opened without `CREAT` or `TRUNC`, listed, stat'ed), never
/// changed (`changes`).
fn check_path(name: &str, line: usize, p: &str, root_ok: bool) -> Result<()> {
    use std::path::Component;
    no_nul(p).map_err(|e| anyhow!("trace `{name}`: line {line}: {e}"))?;
    let mut below = false;
    for c in Path::new(p).components() {
        match c {
            Component::Normal(_) => below = true,
            Component::CurDir => {}
            Component::ParentDir => bail!("trace `{name}`: line {line}: path `{p}` has a `..` component: a trace's paths stay under --root"),
            Component::RootDir | Component::Prefix(_) => bail!("trace `{name}`: line {line}: path `{p}` is absolute: a trace's paths are relative to --root"),
        }
    }
    if p.is_empty() {
        bail!("trace `{name}`: line {line}: an empty path: a trace's paths are relative to --root");
    }
    if !below && !root_ok {
        bail!("trace `{name}`: line {line}: path `{p}` is --root itself, and the trace changes it");
    }
    Ok(())
}

/// A name no file can have: one with a NUL, which ends a path in every call, and which the digest
/// marks its fields with (2026-12-30, RC5).
pub(crate) fn no_nul(p: &str) -> Result<()> {
    if p.contains('\0') {
        bail!("path {p:?} holds a NUL: no file has such a name");
    }
    Ok(())
}

impl LineOp {
    /// The paths the op names (a group names none).
    pub(crate) fn paths(&self) -> impl Iterator<Item = &str> {
        let (a, b) = match self {
            LineOp::Open { path, .. } | LineOp::Stat { path, .. } | LineOp::Access { path, .. } | LineOp::Unlink { path, .. } | LineOp::Truncate { path, .. } | LineOp::Mkdir { path, .. } | LineOp::Rmdir { path, .. } => (Some(path), None),
            LineOp::Rename { path, to, .. } => (Some(path), Some(to)),
            _ => (None, None),
        };
        a.into_iter().chain(b).map(String::as_str)
    }
}

/// `check_path` for every path one line names (a group's members each).
fn check_paths(name: &str, line: usize, op: &LineOp) -> Result<()> {
    match op {
        LineOp::Open { path, flags, .. } => check_path(name, line, path, !flags.contains(&OpenFlag::CREAT) && !flags.contains(&OpenFlag::TRUNC)),
        LineOp::Stat { path, .. } | LineOp::Access { path, .. } => check_path(name, line, path, true),
        LineOp::Unlink { path, .. } | LineOp::Truncate { path, .. } | LineOp::Mkdir { path, .. } | LineOp::Rmdir { path, .. } => check_path(name, line, path, false),
        LineOp::Rename { path, to, .. } => {
            check_path(name, line, path, false)?;
            check_path(name, line, to, false)
        }
        LineOp::Submit { ops } => ops.iter().try_for_each(|o| check_paths(name, line, o)),
        _ => Ok(()),
    }
}

/// What one line may hold beyond its fields' types: a `submit` holds one or more positioned
/// reads and writes (an `io_submit` of `IOCB_CMD_PREAD`/`PWRITE`, all the exporter writes;
/// the members run together and leave the lane's positions alone, so nothing else has a
/// meaning there, and `build` never sees a group); a read or write has a length that is a
/// `size_t` (never negative); and `t` and `dur` are nanoseconds from the earliest start, never
/// negative, whose sum (the line's end, what the next gap is taken from) fits.
fn check_shape(name: &str, line: usize, l: &Line) -> Result<()> {
    if l.t < 0 || l.dur < 0 || l.t.checked_add(l.dur).is_none() {
        bail!("trace `{name}`: line {line}: `t` {} and `dur` {} must be nanoseconds, not negative, with a sum below 2^63", l.t, l.dur);
    }
    let len_ok = |op: &LineOp| match op {
        LineOp::Read { len, .. } | LineOp::Write { len, .. } if *len < 0 => bail!("trace `{name}`: line {line}: a {} of length {len}: a length is not negative", if matches!(op, LineOp::Read { .. }) { "read" } else { "write" }),
        _ => Ok(()),
    };
    match &l.op {
        LineOp::Submit { ops } if ops.is_empty() => bail!("trace `{name}`: line {line}: an empty `submit`: a group holds one or more positioned reads and writes"),
        LineOp::Submit { ops } => {
            for (j, op) in ops.iter().enumerate() {
                let kind = match op {
                    LineOp::Read { offset: Some(_), .. } | LineOp::Write { offset: Some(_), .. } => None,
                    LineOp::Read { .. } => Some("a sequential read (no `offset`)"),
                    LineOp::Write { .. } => Some("a sequential write (no `offset`)"),
                    LineOp::Submit { .. } => Some("a nested `submit`"),
                    _ => Some("an op other than a read or a write"),
                };
                if let Some(kind) = kind {
                    bail!("trace `{name}`: line {line}: `submit` member {j} is {kind}: a group holds positioned reads and writes only");
                }
                len_ok(op)?;
            }
            Ok(())
        }
        op => len_ok(op),
    }
}

/// What the check found about one trace file's paths under `--root`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RootCheck {
    pub file: String,
    pub inputs: usize,
    pub creates: usize,
    /// The prefixes of an object store that are not there, of those only the trace's own keys make
    /// (`TraceFile::filled`): how many were listed before the first of those keys, how many after, and the first's place.
    pub unfilled: (usize, usize, String),
}

impl RootCheck {
    /// The warning that a prefix the trace lists may have held keys it does not show (RC11); `None` where
    /// every prefix it lists is there.
    pub fn unshown(&self) -> Option<String> {
        let (before, after, first) = &self.unfilled;
        if before + after == 0 {
            return None;
        }
        Some(format!("WARNING: trace `{}` lists {} prefix(es) of an object store that hold nothing now, `{first}` the first, and writes keys of its own, or a directory's marker, which a replay leaves out, there or below: {before} listed before its first key there, {after} after. What else each held then the trace does not show, so a replay's listing may be shorter than the program's: put such keys back if there were any\n", self.file, before + after))
    }
}

/// What `found` gives: where the path is, and what is there.
type Found = (String, std::io::Result<Option<(bool, u64)>>);

/// What is at a trace's path where the run issues its ops (`place`: under `--root`, or at the
/// endpoint of the dataset or namespace whose root it falls under, a directory or an object
/// store), and where that is, for messages: `Ok(None)` when nothing is there, else whether it
/// is a regular file (an object) and its size.
fn found(place: &(impl Place + ?Sized), p: &str) -> Found {
    if let Some((store, rest)) = place.object(p) {
        let r = match crate::object::block(store.stat(&rest)) {
            Ok(n) => Ok(Some((true, n as u64))),
            Err(e) if crate::object::errno_of(&e) == Some(libc::ENOENT) => Ok(None),
            Err(e) => Err(e),
        };
        return (store.show(&rest), r);
    }
    let full = place.at(p);
    let r = match std::fs::symlink_metadata(&full) {
        Ok(md) => Ok(Some((md.is_file(), md.len()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    };
    (full.display().to_string(), r)
}

/// Where the file system puts what a trace changes, its symbolic links followed (RC12): under `--root`
/// the links are the person's, for a replay makes none, and one copied with its tree still leads to the
/// original. Names are walked as they stand at each line (`names`), a link the trace moves at its new one.
struct Led<'p, P: Place + ?Sized> {
    place: &'p P,
    /// By the names the links lead to, whichever name a call used.
    names: Names,
    /// The paths the trace at hand makes (`TraceFile::made`).
    made: HashSet<&'p str>,
    /// The links the trace removed, by their names before the run.
    gone: HashSet<String>,
    /// The names it took away and put nothing at since: a later execution's rename of one does nothing.
    absent: HashSet<String>,
    /// Per path walked, as a call named it, its last link followed too: where it is, and the first link on the
    /// way that led out of where the run may change files. Kept until a name it was found by changes.
    walked: BTreeMap<String, Walked>,
    /// Per name passed on the way to a path of `walked` and not a part of it, those paths.
    passed: HashMap<String, Vec<String>>,
    /// Each place a name falls under, by its root: where that is, its links followed.
    bases: HashMap<String, PathBuf>,
}

/// What a call does at a path: takes away or changes what is there, makes what is not, or puts there what it
/// takes from another path (a rename's second).
#[derive(Clone, Copy, PartialEq)]
enum At {
    Takes,
    Makes,
    Lands,
}

/// Where a walk ended, and the link that led out on the way with where it leads.
type Walked = (PathBuf, Option<(PathBuf, PathBuf)>);

impl<'p, P: Place + ?Sized> Led<'p, P> {
    fn new(place: &'p P) -> Self {
        Led { place, names: Names::default(), made: HashSet::new(), gone: HashSet::new(), absent: HashSet::new(), walked: BTreeMap::new(), passed: HashMap::new(), bases: HashMap::new() }
    }

    /// `p`'s place: the root it falls under, as the trace writes it, and where that is.
    fn base(&mut self, p: &str) -> (String, PathBuf) {
        let (root, dir) = self.place.base(p);
        let dir = self.bases.entry(root.clone()).or_insert_with(|| crate::endpoint::resolved(&dir)).clone();
        (root, dir)
    }

    /// What the trace calls `at`, which is below `p`'s place or `--root`; `None` outside both.
    fn name(&mut self, p: &str, at: &Path) -> Option<String> {
        [p, ""].into_iter().find_map(|p| {
            let (root, dir) = self.base(p);
            let rest = at.strip_prefix(&dir).ok()?.to_str()?;
            Some(if root.is_empty() || rest.is_empty() { format!("{root}{rest}") } else { format!("{root}/{rest}") })
        })
    }

    /// `to` from the directory `at`, each link on the way followed, the last one's too, and the first that
    /// led out of `p`'s place; for `p`, or a link on the way to it (`depth`).
    fn walk(&mut self, p: &str, mut at: PathBuf, to: &Path, depth: usize) -> Walked {
        use std::path::Component::*;
        let mut by = None;
        for c in to.components() {
            match c {
                Normal(n) => at.push(n),
                ParentDir => {
                    at.pop();
                    continue;
                }
                RootDir => {
                    at = PathBuf::from("/");
                    continue;
                }
                _ => continue,
            }
            // on disk it has its name before the run, and what the trace made there is no link
            let disk = match self.name(p, &at) {
                Some(n) => {
                    if n != p {
                        self.passed.entry(n.clone()).or_default().push(p.to_string());
                    }
                    match self.names.input(&n) {
                        Some(_) if self.names.in_made(&n) => continue,
                        Some(was) if was != n => self.place.at(&was),
                        Some(_) => at.clone(),
                        None => continue,
                    }
                }
                None => at.clone(),
            };
            let Ok(target) = std::fs::read_link(&disk) else { continue };
            // a loop of links, which the op finds too
            if depth == 40 {
                continue;
            }
            at.pop();
            at = self.walk(p, at, &target, depth + 1).0;
            if by.is_none() && self.name(p, &at).is_none() {
                by = Some((disk, target));
            }
        }
        (at, by)
    }

    /// Where `p` leads, walked once.
    fn leads(&mut self, p: &str) -> Walked {
        if let Some(d) = self.walked.get(p) {
            return d.clone();
        }
        let (root, base) = self.base(p);
        let d = if p == root || p.is_empty() {
            (base, None)
        } else {
            let (up, n) = p.rsplit_once('/').unwrap_or(("", p));
            let (at, by) = self.leads(up);
            let (at, here) = self.walk(p, at, Path::new(n), 0);
            (at, by.or(here))
        };
        self.walked.insert(p.to_string(), d.clone());
        d
    }

    /// Refuses a change of `p`, by a call that returned `ret` in the trace, that a link leads out of `p`'s
    /// place; else its name by where it is. `last`: the call follows a link at `p` itself.
    fn check(&mut self, tf: &TraceFile, p: &str, does: At, last: bool, ret: &Ret) -> Result<Option<String>> {
        if self.place.object(p).is_some() || p == self.base(p).0 {
            return Ok(None);
        }
        let (up, n) = p.rsplit_once('/').unwrap_or(("", p));
        let (mut at, mut by) = self.leads(up);
        at.push(n);
        let mut name = self.name(p, &at);
        // a link the trace removed is not followed: the two calls are on one path, so in order
        if let Some(was) = name.as_ref().filter(|_| last).and_then(|n| self.names.input(n)).filter(|was| !self.gone.contains(was)) {
            // nor is any at a path of `creates` by its name before the run: none may be there, or the clean removes it
            if !self.made.contains(was.as_str()) && !(name.as_ref() == Some(&was) && self.made.contains(p)) {
                (at, by) = self.leads(p);
                name = self.name(p, &at);
            }
        }
        if name.is_some() {
            return Ok(name);
        }
        // one refused then, that what is there, or the lack of it, refuses again, changes nothing
        if let Ret::Err(e) = ret {
            let there = |at: &Path| std::fs::symlink_metadata(at).is_ok();
            let again = |e: &String| match e.as_str() {
                "ENOENT" if does == At::Takes => !there(&at),
                "ENOENT" => !at.parent().is_some_and(there),
                "EEXIST" => does == At::Makes && there(&at),
                _ => false,
            };
            if e.iter().any(again) {
                return Ok(None);
            }
        }
        let (link, to) = by.unwrap_or_default();
        bail!(
            "trace `{}`: {p} is {}, which the replay would change, and a link leads out of {} to it: {} is a symbolic link to {}. In a copy of the tree (`cp -a`) such a link still leads to the original's files, so the run is refused, with nothing changed yet. Put a copy of what it leads to in the link's place, or a relative link to somewhere inside; or, for the replay to write there, declare a namespace in the abstract with that directory of the trace as its root and give --endpoint NAME=DIR, DIR an empty directory there, where the trace needs nothing that was in it. What the trace only reads through such a link may stay as it is",
            tf.name, at.display(), if self.base(p).0.is_empty() { "--root".to_string() } else { format!("the endpoint of {}", self.base(p).0) }, link.display(), to.display()
        )
    }

    /// The name changed: what was walked by it is walked again when next asked for.
    fn changed(&mut self, name: &str) {
        for p in self.passed.remove(name).into_iter().flatten().chain([name.to_string()]) {
            self.walked.remove(&p);
            for k in Names::tree(|r| self.walked.range(r).map(|(k, _)| k).collect(), &p) {
                self.walked.remove(&k);
            }
        }
    }

    /// One execution of `tf`, from the names as they stand.
    fn pass(&mut self, tf: &'p TraceFile) -> Result<()> {
        self.made = tf.made().map(String::as_str).collect();
        let changing = |op: &LineOp| matches!(op, LineOp::Write { .. } | LineOp::Ftruncate { .. } | LineOp::Fallocate { .. });
        let written: HashSet<usize> = tf.lines.iter().flat_map(|l| l.op.members()).filter(|op| changing(op)).filter_map(LineOp::fd).collect();
        for op in tf.lines.iter().flat_map(|l| l.op.members()) {
            match op {
                LineOp::Open { fd, path, flags, ret, .. } if written.contains(fd) || flags.iter().any(|f| matches!(f, OpenFlag::CREAT | OpenFlag::TRUNC)) => {
                    if let (Some(n), Ret::Int(_)) = (self.check(tf, path, if flags.contains(&OpenFlag::CREAT) { At::Makes } else { At::Takes }, follows(op), ret)?, ret) {
                        self.absent.remove(&n);
                    }
                }
                LineOp::Truncate { path, ret, .. } => {
                    self.check(tf, path, At::Takes, true, ret)?;
                }
                LineOp::Unlink { path, ret } => {
                    if let (Some(n), Ret::Int(_)) = (self.check(tf, path, At::Takes, false, ret)?, ret) {
                        self.gone.extend(self.names.input(&n));
                        self.absent.insert(n);
                    }
                }
                LineOp::Rmdir { path, ret } => {
                    self.check(tf, path, At::Takes, false, ret)?;
                }
                LineOp::Mkdir { path, ret, .. } => {
                    if let (Some(n), Ret::Int(_)) = (self.check(tf, path, At::Makes, false, ret)?, ret) {
                        self.names.make(&n);
                        self.changed(&n);
                        self.absent.remove(&n);
                    }
                }
                LineOp::Rename { path, to, ret } => {
                    let from = self.check(tf, path, At::Takes, false, ret)?;
                    // nor does one of what is not there, as it was not then, whatever it was to go to
                    if let Ret::Err(e) = ret {
                        let none = |n: &String| self.names.input(n).is_some_and(|was| std::fs::symlink_metadata(self.place.at(&was)).is_err());
                        if e.iter().any(|e| e == "ENOENT") && from.as_ref().is_none_or(none) {
                            continue;
                        }
                    }
                    let to = self.check(tf, to, At::Lands, false, ret)?;
                    if let (Some(from), Some(to), Ret::Int(_)) = (from, to, ret) {
                        if from != to && !self.absent.contains(&from) {
                            self.names.rename(&from, &to);
                            self.names.make(&from);
                            self.changed(&from);
                            self.changed(&to);
                            self.absent.remove(&to);
                            self.absent.insert(from);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Whether the op follows a link that is its path's last name.
fn follows(op: &LineOp) -> bool {
    match op {
        LineOp::Open { flags, .. } => !flags.contains(&OpenFlag::NOFOLLOW) && !(flags.contains(&OpenFlag::CREAT) && flags.contains(&OpenFlag::EXCL)),
        LineOp::Stat { .. } | LineOp::Access { .. } | LineOp::Truncate { .. } => true,
        _ => false,
    }
}

/// Every path a trace changes, and every one `clean` would remove, is below `--root`, or the endpoint of
/// the name it falls under, by where the file system's links lead and not by its spelling (RC12); refused
/// by the link that leads out. On every host, before any removes or makes anything.
pub fn check_links(ast: &Ast, traces: &[&Arc<TraceFile>], place: &(impl Place + ?Sized)) -> Result<()> {
    for tf in traces {
        let mut led = Led::new(place);
        // one that is not there is not removed, and is made by a line below
        for p in tf.made() {
            led.check(tf, p, At::Takes, false, &Ret::Err(vec!["ENOENT".to_string()]))?;
        }
        led.pass(tf)?;
    }
    // a link one execution moves is at its new name for those that may come after it: the trace itself in
    // a loop, one further on in its actor, and any of another actor
    let nodes: Vec<_> = nodes(ast).into_iter().filter_map(|(file, _, actor, again)| Some((traces.iter().find(|t| t.name == file)?, actor, again))).collect();
    for (i, (mover, actor, again)) in nodes.iter().enumerate().filter(|(_, n)| !n.0.brought.is_empty()) {
        let mut led = Led::new(place);
        led.pass(mover)?;
        // until no name moves further
        for _ in 0..if *again { 8 } else { 0 } {
            let before = led.names.from.clone();
            led.pass(mover)?;
            if led.names.from == before {
                break;
            }
        }
        for (j, (tf, a, g)) in nodes.iter().enumerate().skip(i + 1).chain(nodes.iter().enumerate().take(i)) {
            if j > i || a != actor || *again && *g {
                led.pass(tf)?;
            }
        }
    }
    Ok(())
}

/// Every path the trace reads without creating must exist with at least the farthest read's
/// extent; with `creates`, every path it creates must not exist (after `--clean-namespaces`
/// removed them). Each is looked for where the run issues it (`place`: `--root`, or the
/// endpoint of the name whose root it falls under). `--root` is shared by every host and only
/// rank 0 prepares it, so only rank 0 checks the creates, after its clean; another host
/// checking them would race that clean.
pub fn check_root(tf: &TraceFile, place: &(impl Place + ?Sized), creates: bool) -> Result<RootCheck> {
    let absent = check_kept(tf, place, creates, &|_| false)?;
    for p in tf.made().filter(|_| creates) {
        if let (at, Ok(Some(_))) = found(place, p) {
            check_two_names(&[tf], place)?;
            return Err(made_exists(tf, p, &at));
        }
    }
    Ok(RootCheck { file: tf.name.clone(), inputs: tf.inputs.len() - absent.len(), creates: tf.made().count() + tf.header.in_doubt.len(), unfilled: {
        let before = absent.iter().filter(|p| tf.filled[**p]).count();
        (before, absent.len() - before, absent.first().map_or(String::new(), |p| found(place, p).0))
    } })
}

/// What `check_root` would still refuse once `clean` has removed what each of `traces` made, in
/// turn, and the output namespaces' roots are emptied (`run::prepare_marked`): looked for before
/// anything is removed, so that a run that is refused removes nothing (RC8).
pub fn check_clean(ast: &Ast, traces: &[&Arc<TraceFile>], place: &(impl Place + ?Sized)) -> Result<()> {
    // each declared root, and whether the clean empties it: a path is its nearest one's
    let mut roots: Vec<(String, bool)> = Vec::new();
    for name in ast.datasets.keys() {
        roots.push((crate::payload::dataset_root(ast, name)?, false));
    }
    for (name, n) in &ast.namespaces {
        roots.push((crate::payload::namespace_root(ast, name)?, !n.input.unwrap_or(false) && n.state != Some(true)));
    }
    let emptied = |p: &str| {
        let over = roots.iter().filter(|(r, _)| r.is_empty() || p.strip_prefix(r.as_str()).is_some_and(|b| b.starts_with('/')));
        over.min_by_key(|(r, out)| (std::cmp::Reverse(r.len()), *out)).is_some_and(|r| r.1)
    };
    let every: HashSet<&str> = traces.iter().flat_map(|t| t.made()).map(String::as_str).collect();
    let mut made: HashSet<&str> = HashSet::new();
    let mut there = false;
    for tf in traces {
        check_kept(tf, place, true, &|p| every.contains(p) || emptied(p))?;
        made.extend(tf.made().map(String::as_str));
        for p in tf.made().filter(|p| place.object(p).is_none()) {
            // a directory stays with anything in it that is not to go
            let dir = place.at(p);
            let Ok(md) = std::fs::symlink_metadata(&dir) else { continue };
            there = true;
            if !md.is_dir() || emptied(p) {
                continue;
            }
            for e in std::fs::read_dir(&dir).with_context(|| format!("trace `{}`: listing {}", tf.name, dir.display()))? {
                if !e?.file_name().to_str().is_some_and(|n| made.contains(format!("{p}/{n}").as_str())) {
                    return Err(made_exists(tf, p, &dir.display().to_string()));
                }
            }
        }
    }
    if there {
        check_two_names(&traces.iter().map(|t| &***t).collect::<Vec<_>>(), place)?;
    }
    Ok(())
}

/// Refuses a file a trace makes by one name and one of them found by another, a link of the person's
/// between the two: the clean would remove what the run then lacks, their own it may be (RC12). By where the
/// names lead, not by inode: a hard link is another entry, which the clean of the first leaves whole.
fn check_two_names(traces: &[&TraceFile], place: &(impl Place + ?Sized)) -> Result<()> {
    // where a directory is, its links followed, each looked at once
    fn real(dir: &Path, dirs: &mut HashMap<PathBuf, PathBuf>) -> PathBuf {
        if let Some(d) = dirs.get(dir) {
            return d.clone();
        }
        let d = match (dir.parent(), dir.file_name()) {
            (Some(up), Some(n)) if std::fs::read_link(dir).is_err() => real(up, dirs).join(n),
            _ => dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()),
        };
        dirs.insert(dir.to_path_buf(), d.clone());
        d
    }
    let mut dirs = HashMap::new();
    let mut entry = |p: &str| {
        let at = std::path::absolute(place.at(p)).ok()?;
        Some(real(at.parent()?, &mut dirs).join(at.file_name()?))
    };
    let here = |p: &str| place.object(p).is_none();
    let made: HashMap<PathBuf, &str> = traces.iter().flat_map(|t| t.made()).filter(|p| here(p)).filter_map(|p| Some((entry(p)?, p.as_str()))).collect();
    for (tf, p) in traces.iter().flat_map(|t| t.inputs.iter().chain(&t.header.in_doubt).map(move |p| (t, p))).filter(|(_, p)| here(p)) {
        let at = place.at(p);
        let same = entry(p).and_then(|e| made.get(&e)).filter(|q| *q != p);
        // where it is a link itself, what it leads to, if the trace goes through it before it makes that
        let leads = || std::fs::read_link(&at).ok().and_then(|_| made.get(&at.canonicalize().ok()?)).filter(|q| tf.goes_through(p, q));
        if let Some(q) = same.or_else(leads) {
            bail!("trace `{}`: {p} ({}), which the trace found there, and {q}, which it makes, are the same file, by a link between the two names: it may be your own, so --clean-namespaces does not remove it, and nothing was removed. If a replay changed the tree, put it back as it was before the trace; if it is as it was, the trace cannot be replayed with that link: capture it again with a directory (or a file) in the link's place", tf.name, at.display());
        }
    }
    Ok(())
}

/// The refusal of `p`, which the trace makes, for being there, at `at`.
fn made_exists(tf: &TraceFile, p: &str, at: &str) -> anyhow::Error {
    if tf.header.notes.contains_key(MV_LEFT_OUT) {
        return anyhow!("trace `{}`: {} ({at}) exists, and the file says the trace creates it, but it leaves out renames of `mv`'s, as v0.10.3 and before did, and {} may be the application's own data: export the trace again", tf.name, p, p);
    }
    let again = if tf.lines.iter().any(|l| matches!(&l.op, LineOp::Rename { to, .. } if to == p || to.strip_prefix(p).is_some_and(|r| r.starts_with('/')))) { " (or export the trace again: a file of v0.10.3 or before does not list what is in a directory it renamed)" } else { "" };
    anyhow!("trace `{}`: {} ({at}) exists, and the trace creates it: remove it or pass --clean-namespaces, which leaves a directory that holds what the trace did not make{again}", tf.name, p)
}

/// The note of `mv`'s renames, which an export before 2026-12-31 left out.
const MV_LEFT_OUT: &str = "not_exported:renameat2:RENAME_NOREPLACE";

/// The first object the trace needs that a copy inside the store had made (`Header::copied`), and that is not
/// there when it does, or is shorter than what it reads: neither is what the replay finds. `looked` gets the
/// inputs looked up, and no other object is: one the trace makes first is absent at its start, and one it does
/// not use is no matter (a job that commits by copies has one for each of its objects).
fn uncopied<'t>(tf: &'t TraceFile, place: &(impl Place + ?Sized), looked: &mut HashMap<&'t str, Found>) -> Option<&'t String> {
    if tf.header.copied.is_empty() {
        return None;
    }
    for p in tf.inputs.iter().filter(|p| tf.header.copied.contains_key(*p)) {
        looked.insert(p, found(place, p));
    }
    // per such object, the bytes there now, and after each line: none when it is not there
    let mut have: HashMap<&str, Option<i64>> = HashMap::new();
    for p in tf.header.copied.keys() {
        let there = match looked.get(p.as_str()) {
            Some((_, Ok(f))) => f.map(|f| f.1 as i64),
            // what the check of the inputs says
            Some((_, Err(_))) => continue,
            None => None,
        };
        have.insert(p, there);
    }
    for op in tf.lines.iter().flat_map(|l| l.op.members()) {
        let Some(path) = op.fd().map(|fd| tf.opens[fd].path.as_str()).or(op.paths().next()) else { continue };
        let Some(now) = have.get_mut(path) else { continue };
        let lacks = match op {
            LineOp::Open { ret: Ret::Err(_), .. } | LineOp::Stat { ret: Ret::Err(_), .. } | LineOp::Unlink { ret: Ret::Err(_), .. } => false,
            LineOp::Open { flags, .. } if flags.contains(&OpenFlag::CREAT) => {
                *now = Some(0);
                false
            }
            LineOp::Write { offset, ret, .. } => {
                *now = now.map(|n| n.max(offset.unwrap_or(n).saturating_add(ret.count().max(0))));
                false
            }
            LineOp::Read { offset, ret, .. } => now.is_some_and(|n| ret.count() > 0 && offset.unwrap_or(0).saturating_add(ret.count()) > n),
            LineOp::Open { .. } | LineOp::Stat { .. } => now.is_none(),
            // a store answers the delete of an absent object as any other; an input's absence is refused all the same
            LineOp::Unlink { .. } => now.take().is_none() && (place.object(path).is_none() || matches!(looked.get(path), Some((_, Ok(None))))),
            _ => false,
        };
        if lacks {
            return tf.header.copied.get_key_value(path).map(|k| k.0);
        }
    }
    None
}

/// `check_root` but for the paths the trace makes, which a clean may remove, and those that are
/// `going` by another right. The prefixes that are not there, and need not be (`TraceFile::filled`).
fn check_kept<'t>(tf: &'t TraceFile, place: &(impl Place + ?Sized), creates: bool, going: &dyn Fn(&str) -> bool) -> Result<Vec<&'t String>> {
    // first, since after a replay what was renamed is missing where it was
    let old = tf.header.creates.iter().filter(|p| tf.brought.contains(*p) && !tf.inputs.contains(p));
    for p in tf.header.moved_to.iter().chain(old).filter(|p| creates && !going(p)) {
        if let (at, Ok(Some(_))) = found(place, p) {
            bail!("trace `{}`: {} ({at}) exists, and the trace renames over it what it did not make: if it was there before the trace, move it aside; if an earlier replay left it, it is the application's own data under its new name: put the tree back as it was (--clean-namespaces removes neither)", tf.name, p);
        }
    }
    // the calls the file leaves out that give a file a name, which the trace may then have used
    let left: Vec<String> = tf.header.notes.iter().filter(|(k, _)| matches!(k.as_str(), "not_counted:link" | "not_counted:linkat" | "not_counted:symlink" | "not_counted:symlinkat") || k.starts_with("not_exported:rename") && !k.ends_with(REFUSED)).map(|(k, n)| format!("{} ({n})", k.split_once(':').map_or("", |x| x.1))).collect();
    // neither the inputs nor `creates` are right then
    let mv = tf.header.notes.contains_key(MV_LEFT_OUT);
    let left = if mv { "; or a rename of `mv`'s made it, which this file, of v0.10.3 or before, leaves out: export the trace again".to_string() } else if left.is_empty() { String::new() } else { format!("; or a call the trace file leaves out made it, of {}, and it cannot be replayed", left.join(", ")) };
    let by_copy = |k: &str| format!("the program made `{k}` by a copy inside the store ({}), which a replay does not make: put that object there, under a data set's root (an output namespace starts empty, and --clean-namespaces deletes what is put in one), or leave the calls on it out (`aeiou-trace export --exclude`)", tf.header.copied[k]);
    let mut looked = HashMap::new();
    if let Some(p) = uncopied(tf, place, &mut looked) {
        bail!("trace `{}`: {} ({}) is not there when the trace comes to it, or is shorter than what it reads: {}", tf.name, p, found(place, p).0, by_copy(p));
    }
    let mut absent = Vec::new();
    for p in &tf.inputs {
        let (at, r) = looked.remove(p.as_str()).unwrap_or_else(|| found(place, p));
        if matches!(r, Ok(None)) && tf.filled.contains_key(p) && place.object(p).is_some() {
            absent.push(p);
            continue;
        }
        let missing = |e: String| {
            if let Some((k, _)) = tf.header.copied.range(format!("{p}/")..).next().filter(|(k, _)| k.strip_prefix(p.as_str()).is_some_and(|r| r.starts_with('/'))) {
                return anyhow!("trace `{}`: {} ({at}): {e}: the application's data must be there, and {}", tf.name, p, by_copy(k));
            }
            // one the trace takes away is missing after a replay, whatever the file leaves out
            let taken = tf.lines.iter().flat_map(|l| l.op.members()).any(|op| matches!(op, LineOp::Rename { path, ret, .. } | LineOp::Unlink { path, ret } | LineOp::Rmdir { path, ret } if !matches!(ret, Ret::Err(_)) && p.strip_prefix(path.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('/'))));
            let took = if taken && !mv { "; the trace renames or removes it, so an earlier replay may have: put the tree back as it was" } else { "" };
            let named = if crate::strace::is_redacted(p) { "; the export wrote REDACTED-N in the place of a secret in this name: the file is there under its own, so give the replay a hard link to the file, or a copy, under the name as written" } else { "" };
            anyhow!("trace `{}`: {} ({at}): {e}: the application's data must be under --root (or the endpoint of the name it falls under){named}{took}{left}", tf.name, p)
        };
        let (is_file, len) = r.map_err(|e| missing(e.to_string()))?.ok_or_else(|| missing(std::io::Error::from_raw_os_error(libc::ENOENT).to_string()))?;
        if let Some(need) = tf.read_extent.get(p) {
            if is_file && (len as i64) < *need {
                bail!("trace `{}`: {} is {} bytes, the trace reads to {need}", tf.name, p, len);
            }
        }
    }
    // an object's upload is written in order from 0 (V18): a trace that writes one otherwise
    // would fail at its first write out of order, after the gate
    for o in &tf.opens {
        if let (Some((off, end)), Some(_)) = (o.unordered, place.object(&o.path)) {
            let (at, _) = found(place, &o.path);
            bail!("trace `{}`: {} ({at}) is written out of order (a write at {off} after the end at {end}), and an object's upload is written in order from 0 (V18): a multipart upload's parts as they came wait on brief item 58", tf.name, o.path);
        }
    }
    // and is sent by its close, so one the trace writes and leaves to the application's exit
    // would never be made
    for o in tf.left_open() {
        if place.object(&o.path).is_some() {
            let (at, _) = found(place, &o.path);
            bail!("trace `{}`: {} ({at}) is written and left open to the application's exit, with no close after its last op, and an object is sent by its close: replay it under a directory", tf.name, o.path);
        }
    }
    // all at once, to be removed or moved aside by hand
    let (mut there, mut more) = (Vec::new(), 0);
    for p in tf.header.in_doubt.iter().filter(|p| creates && !going(p)) {
        if let (at, Ok(Some((is_file, len)))) = found(place, p) {
            let was = tf.header.in_doubt_sizes.get(p);
            if is_file && was == Some(&len) {
                continue;
            }
            if there.len() == 10 {
                more += 1;
                continue;
            }
            let was = was.map_or(String::new(), |n| format!(" (it is {len} bytes, and the one the trace may have found was {n}: put that back, if it is yours)"));
            there.push(format!("{p} ({at}){was}"));
        }
    }
    if !there.is_empty() {
        let exist = if there.len() == 1 { "exists" } else { "exist" };
        let more = if more > 0 { format!(", and {more} more") } else { String::new() };
        let ring = if tf.header.notes.contains_key("not_counted:io_uring_setup") { ". An io_uring of the program's, whose requests strace does not show, can be why: a capture with --source ebpf shows them" } else { "" };
        let swap = if tf.header.notes.contains_key("not_exported:renameat2:RENAME_EXCHANGE") { ". A name it exchanged with another (RENAME_EXCHANGE), which a replay leaves out, may hold what that one held" } else { "" };
        let link = if tf.header.notes.contains_key(crate::strace::LINKED_TAKES) { ". The program renamed or removed files by the name of a symbolic link, which the trace file leaves out, so what was there may have been yours, and the replay is not the program's: capture it again with the program given its directories by their own names" } else { "" };
        let kept = if tf.header.notes.contains_key(crate::strace::LINKED_KEPT) { ". A rename or a removal of the program's by what may be a symbolic link's name may have been of a file at such a name" } else { "" };
        let [file, it, it_is, which] = if there.len() == 1 { ["a file", "it", "it is", "it may be"] } else { ["files", "them", "they are", "each may be"] };
        bail!("trace `{}`: {}{more} {exist}, and the trace writes to {file} it found there or made, and does not show which: {which} your own, so --clean-namespaces does not remove {it}, unless another trace of this abstract makes {it} or {it_is} in an output namespace's root. Remove {it} if a replay left {it}; else move {it} aside, or replay on a copy without {it}{ring}{swap}{link}{kept}", tf.name, there.join(", "));
    }
    Ok(absent)
}

/// `--clean-namespaces` for a trace: remove what the trace creates, what is in a directory before
/// it, nothing else, and so no directory that still holds anything (`check_root` then refuses it),
/// where the run issues it (`place`, as for `check_root`).
pub fn clean(tf: &TraceFile, place: &(impl Place + ?Sized)) -> Result<usize> {
    let mut removed = 0;
    let mut made: Vec<&String> = tf.made().collect();
    made.sort_unstable();
    for p in made.into_iter().rev() {
        if let Some((store, rest)) = place.object(p) {
            if let (_, Ok(None)) = found(place, p) {
                continue;
            }
            crate::object::block(store.delete(&rest)).with_context(|| format!("trace `{}`: removing {}", tf.name, store.show(&rest)))?;
            removed += 1;
            continue;
        }
        let full = place.at(p);
        let r = match std::fs::symlink_metadata(&full) {
            Ok(md) if md.is_dir() => match std::fs::remove_dir(&full) {
                Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty => continue,
                r => r,
            },
            Ok(_) => std::fs::remove_file(&full),
            // (below a name that is a file by now, which was a directory: gone with it, RC13)
            Err(e) if e.kind() == std::io::ErrorKind::NotFound || e.kind() == std::io::ErrorKind::NotADirectory => continue,
            Err(e) => Err(e),
        };
        r.with_context(|| format!("trace `{}`: removing {}", tf.name, full.display()))?;
        removed += 1;
    }
    Ok(removed)
}

/// V16: a `trace` that creates paths may not run in an actor template with more than one
/// instance (the copies would write the same files). Checked with the resolved counts.
pub fn check_counts(ast: &Ast, traces: &HashMap<String, Arc<TraceFile>>, counts: &[(&str, i64)]) -> Result<()> {
    for (file, _, template) in refs(ast) {
        let Some(tf) = traces.get(file) else { continue };
        let count = counts.iter().find(|(t, _)| *t == template).map(|(_, c)| *c).unwrap_or(0);
        let creates = tf.header.made() + tf.header.moved_to.len();
        if count > 1 && creates > 0 {
            bail!("V16: trace `{file}` creates {} path(s) and actor `{template}` has {count} instances; a trace that writes runs in one instance (set the actor's count to 1)", creates);
        }
    }
    Ok(())
}

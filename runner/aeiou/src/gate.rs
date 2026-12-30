//! The gate after a run on several hosts (brief item 84's stage 3; `DESIGN_REVIEW.md` §3.100,
//! the notes "The books and the gate of a shared cache: the rules", D5 of "Item 84's contract:
//! designed and approved", and "Item 84's stage 3: the gate, decided").
//!
//! In a timeline whose order follows the run, the storage's answers steer the walk (contract
//! 0.34), so a run is valid only when those answers are ones storage could give. Every host
//! records, at each fed op's completion, the answer of each op that asks whether a name exists
//! (`stat`, an `open` that does not create, `unlink`, the source of a `rename`) and each change
//! of a name (an `open` that creates, an `unlink` done, a `rename` done, a `mkdir` and a `rmdir`
//! done), with the wall-clock
//! interval from the op's dispatch to its completion, which holds the op's true interval. The
//! answers stay on the host, a file an actor instance beside its order log; the changes go to
//! rank 0 before the host's report, in pieces and with each name as its hash (`Change`), and
//! rank 0 gives every host all of them, in the same pieces, with each host's clock offset
//! against its own and the bound on it. Each host keeps the changes of the names its answers
//! ask of and judges its own answers, and rank 0 sums the verdicts. The paths stay with the
//! host that made the changes; rank 0 asks for those of the illegal answers it prints.
//!
//! An answer is legal when some order of the calls explains it, every interval widened by the
//! bound on the two hosts' clocks (none between two ops of one host): "present" is illegal when
//! no create of the name can have come before it, or a removal surely came between each such
//! create and it; "absent" when a create surely came before it and no removal can have come
//! between. An illegal answer is stale by how long before it was issued the name was last
//! possibly in the state it answered; stale by no more than `--stale-window` it is legal,
//! counted and reported (a client's attribute cache errs both ways), and stale by more, or
//! answering a state the name was never in, makes the run invalid. A name in the root of a dataset
//! or of an `input` namespace, which no op of a run makes or removes, is judged by that (`Kept`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::plan::Record;
use crate::vm::OpKind;

const MAGIC: &str = "aeiou-answers 1";
const REC: usize = 32;

/// The ops an answer is recorded of, by code in the file.
pub const STAT: u8 = 0;
pub const OPEN: u8 = 1;
pub const UNLINK: u8 = 2;
pub const RENAME: u8 = 3;

/// The time of a change made before the run: a name the history left alive at time zero.
pub const BEFORE: i64 = i64::MIN / 4;

fn kind_name(k: u8) -> &'static str {
    match k {
        STAT => "stat",
        OPEN => "open",
        UNLINK => "unlink",
        _ => "rename",
    }
}

/// A name's identity across hosts: its path's XXH3-64.
pub fn name_of(path: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(path.as_bytes())
}

/// The wall clock in ns as a run reads it (`clock::wall_ns_at`): the same clock the coordinator
/// measures the hosts' offsets on, so a host's own intervals never run backwards.
pub fn wall_ns(at: Instant) -> i64 {
    crate::clock::wall_ns_at(at)
}

/// What a name is to the run: one its ops may make and remove, a dataset's, there before the run
/// (V12), or an `input` namespace's (V14), which its writer made or never did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Kept {
    #[default]
    Run = 0,
    Dataset = 1,
    Input = 2,
}

/// The roots of an abstract's datasets and namespaces, which say of a name whether the run can
/// change it (`Kept`). A predicate over a name, never a table of them.
#[derive(Debug, Clone, Default)]
pub struct Given {
    roots: Vec<String>,
    /// Of each of `roots`; a name is of the deepest root that holds it.
    kept: Vec<Kept>,
}

impl Given {
    pub fn of(ast: &crate::ast::Ast) -> Given {
        let mut g = Given::default();
        for d in ast.datasets.values() {
            g.roots.push(crate::validate::dataset_root(d));
            g.kept.push(Kept::Dataset);
        }
        for n in ast.namespaces.values() {
            g.roots.push(crate::validate::namespace_root(&n.pattern));
            g.kept.push(if n.input.unwrap_or(false) { Kept::Input } else { Kept::Run });
        }
        g
    }

    /// Of the names that share a root, the one of which least is known.
    pub fn kept(&self, path: &str) -> Kept {
        let Some(root) = crate::state::root_of(&self.roots, path) else { return Kept::Run };
        let mine = || self.roots.iter().zip(&self.kept).filter(|(x, _)| *x == root).map(|(_, k)| *k);
        [Kept::Run, Kept::Input].into_iter().find(|k| mine().any(|m| m == *k)).unwrap_or(Kept::Dataset)
    }
}

/// An answer: whether `name` existed, as op `kind` found it between `issued` and `done`;
/// `kept`, what the name is to the run (`Given`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Answer {
    pub name: u64,
    pub kind: u8,
    pub present: bool,
    pub kept: Kept,
    pub issued: i64,
    pub done: i64,
}

impl Answer {
    fn bytes(&self) -> [u8; REC] {
        let mut b = [0u8; REC];
        b[0..8].copy_from_slice(&self.name.to_le_bytes());
        b[8..16].copy_from_slice(&self.issued.to_le_bytes());
        b[16..24].copy_from_slice(&self.done.to_le_bytes());
        b[24] = self.kind;
        b[25] = self.present as u8;
        b[26] = self.kept as u8;
        b
    }

    fn from_bytes(b: &[u8; REC]) -> Answer {
        let w = |i: usize| <[u8; 8]>::try_from(&b[i..i + 8]).unwrap();
        Answer { name: u64::from_le_bytes(w(0)), issued: i64::from_le_bytes(w(8)), done: i64::from_le_bytes(w(16)), kind: b[24], present: b[25] != 0, kept: [Kept::Run, Kept::Dataset, Kept::Input][b[26].min(2) as usize] }
    }
}

/// A change of a name as the hosts exchange it and judge by it: 32 bytes held, and a JSON
/// array of 77 bytes at most sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(from = "(u64, i64, i64, i32, bool)", into = "(u64, i64, i64, i32, bool)")]
pub struct Change {
    pub name: u64,
    pub issued: i64,
    pub done: i64,
    pub rank: i32,
    pub creates: bool,
}

impl From<(u64, i64, i64, i32, bool)> for Change {
    fn from((name, issued, done, rank, creates): (u64, i64, i64, i32, bool)) -> Change {
        Change { name, issued, done, rank, creates }
    }
}

impl From<Change> for (u64, i64, i64, i32, bool) {
    fn from(c: Change) -> Self {
        (c.name, c.issued, c.done, c.rank, c.creates)
    }
}

/// A change of a name on the host whose op made it: made to exist (`creates`) or removed,
/// between `issued` and `done` on rank `rank`'s clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mutation {
    pub name: u64,
    pub path: String,
    pub creates: bool,
    pub issued: i64,
    pub done: i64,
    pub rank: i64,
}

impl Mutation {
    pub fn change(&self) -> Change {
        Change { name: self.name, issued: self.issued, done: self.done, rank: self.rank as i32, creates: self.creates }
    }
}

/// The paths `mutations` know of the names `of` (a state's file alive at time zero has none).
pub fn paths_of(mutations: &[Mutation], of: &[u64]) -> BTreeMap<u64, String> {
    mutations.iter().filter(|m| of.contains(&m.name) && !m.path.is_empty()).map(|m| (m.name, m.path.clone())).collect()
}

/// Each rank's clock against rank 0's, in ns: its offset (its clock less rank 0's) and the
/// bound on it. A rank not named is rank 0's clock exactly.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Clocks {
    pub offset: BTreeMap<i64, i64>,
    pub bound: BTreeMap<i64, i64>,
}

impl Clocks {
    /// From two measurements of `Server::clocks` (seconds), at the start and at the end: the
    /// start's offset, its bound widened by the larger round's bound and the drift between.
    pub fn from_rounds(start: &BTreeMap<i64, (f64, f64)>, end: &BTreeMap<i64, (f64, f64)>) -> Clocks {
        let mut c = Clocks::default();
        for (r, &(o, b)) in start {
            let (o2, b2) = end.get(r).copied().unwrap_or((o, b));
            c.offset.insert(*r, (o * 1e9).round() as i64);
            c.bound.insert(*r, ((b.max(b2) + (o2 - o).abs()) * 1e9).round() as i64);
        }
        c
    }

    fn offset(&self, rank: i64) -> i64 {
        self.offset.get(&rank).copied().unwrap_or(0)
    }

    /// The bound between two ranks' clocks: none within one host.
    fn between(&self, a: i64, b: i64) -> i64 {
        if a == b {
            0
        } else {
            self.bound.get(&a).copied().unwrap_or(0) + self.bound.get(&b).copied().unwrap_or(0)
        }
    }

    /// The line that says how true a time across hosts is; none of one host, whose times are its own.
    pub fn line(&self) -> Option<String> {
        let ranks = self.offset.keys().filter(|r| **r != 0).count();
        (ranks > 0).then(|| {
            let whose = if self.offset.contains_key(&0) { "the hosts' clocks are".to_string() } else { "this host's clock was, before the run,".to_string() };
            format!("clocks: {whose} within {:.3} ms of rank 0's: an instant, a phase's wall, and a barrier release across hosts are true to that", self.worst() as f64 / 1e6)
        })
    }

    /// The largest bound on any rank's clock.
    pub fn worst(&self) -> i64 {
        self.bound.values().copied().max().unwrap_or(0)
    }
}

/// What a host's judge found, summed over the hosts by rank 0.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    pub judged: u64,
    pub stale: u64,
    pub stale_max_ns: i64,
    pub illegal: u64,
    pub examples: Vec<String>,
    /// The name each of `examples` is of.
    #[serde(default)]
    pub names: Vec<u64>,
}

/// The illegal answers a verdict names, at most.
pub const EXAMPLES: usize = 5;

impl Verdict {
    pub fn merge(&mut self, o: &Verdict) {
        self.judged += o.judged;
        self.stale += o.stale;
        self.stale_max_ns = self.stale_max_ns.max(o.stale_max_ns);
        self.illegal += o.illegal;
        let room = EXAMPLES.saturating_sub(self.examples.len());
        self.examples.extend(o.examples.iter().take(room).cloned());
        self.names.extend(o.names.iter().take(room));
    }

    /// The names of the examples whose path is not yet given.
    pub fn unnamed(&self) -> Vec<u64> {
        self.names.iter().zip(&self.examples).filter(|(n, e)| e.contains(&hashed(**n))).map(|(n, _)| *n).collect()
    }

    /// Give the examples the paths of their names.
    pub fn name(&mut self, paths: &BTreeMap<u64, String>) {
        for (n, e) in self.names.iter().zip(&mut self.examples) {
            if let Some(p) = paths.get(n) {
                *e = e.replacen(&hashed(*n), &format!("`{p}`"), 1);
            }
        }
    }

    /// The line the run prints.
    pub fn line(&self, window_ns: i64) -> String {
        format!(
            "answers judged {}: {} legal, {} stale (most {:.3} s, window {:.3} s), {} illegal",
            self.judged,
            self.judged - self.stale - self.illegal,
            self.stale,
            self.stale_max_ns as f64 / 1e9,
            window_ns as f64 / 1e9,
            self.illegal
        )
    }
}

/// How an example names a name whose path is not known here.
fn hashed(name: u64) -> String {
    format!("name {name:016x}")
}

/// Every host's changes of names, on rank 0's clock, by name, each name's in order of issue.
pub struct Book {
    changes: Vec<Change>,
    clocks: Clocks,
    window_ns: i64,
    origin: i64,
}

impl Book {
    /// `origin`: the run's start on rank 0's clock (ns), which the examples' times count from.
    pub fn new(mut changes: Vec<Change>, clocks: Clocks, window_ns: i64, origin: i64) -> Book {
        for m in &mut changes {
            let o = clocks.offset(m.rank as i64);
            m.issued -= o;
            m.done -= o;
        }
        changes.sort_unstable();
        Book { changes, clocks, window_ns, origin }
    }

    /// The changes of `name`.
    fn of(&self, name: u64) -> &[Change] {
        let a = self.changes.partition_point(|c| c.name < name);
        let n = self.changes[a..].iter().take_while(|c| c.name == name).count();
        &self.changes[a..a + n]
    }

    /// Judge answer `a` of rank `rank` (its times on that rank's clock) into `v`.
    pub fn judge(&self, rank: i64, a: &Answer, v: &mut Verdict) {
        let o = self.clocks.offset(rank);
        let (ai, ad) = (a.issued - o, a.done - o);
        v.judged += 1;
        let muts = self.of(a.name);
        let b = |m: &Change| self.clocks.between(m.rank as i64, rank);
        let bb = |x: &Change, y: &Change| self.clocks.between(x.rank as i64, y.rank as i64);
        // when the name was last possibly in the state answered, if not throughout; `None`, never
        // an input's name found absent (`Recorder::completed` keeps that as its only change): its
        // writer may never have made it, but no op of the run then does
        let missed = muts.first().filter(|_| a.kept == Kept::Input && a.present);
        let last: Option<Option<i64>> = if a.kept == Kept::Input {
            missed.map(|_| None)
        } else if a.kept == Kept::Dataset {
            // there from before the run, and no op may remove it
            (!a.present).then_some(Some(BEFORE))
        } else if a.present {
            // a create that can precede the answer's end, not surely removed before its start
            let creates: Vec<&Change> = muts.iter().filter(|c| c.creates && c.issued - b(c) < ad).collect();
            let killed = |c: &Change| -> Option<i64> {
                muts.iter().filter(|r| !r.creates && r.issued - bb(r, c) > c.done && r.done + b(r) < ai).map(|r| r.done + b(r)).min()
            };
            if creates.is_empty() {
                Some(None)
            } else if creates.iter().any(|c| killed(c).is_none()) {
                None
            } else {
                Some(creates.iter().filter_map(|c| killed(c)).max())
            }
        } else {
            // a create surely before the answer's start with no removal possibly between
            let surely: Vec<i64> = muts
                .iter()
                .filter(|c| c.creates && c.done + b(c) < ai)
                .filter(|c| !muts.iter().any(|r| !r.creates && r.done + bb(r, c) > c.issued && r.issued - b(r) < ad))
                .map(|c| c.done + b(c))
                .collect();
            surely.into_iter().min().map(Some)
        };
        let Some(last) = last else { return };
        let stale = last.map(|t| ai - t);
        match stale {
            Some(s) if s <= self.window_ns => {
                v.stale += 1;
                v.stale_max_ns = v.stale_max_ns.max(s);
            }
            _ => {
                v.illegal += 1;
                if v.examples.len() < EXAMPLES {
                    let path = hashed(a.name);
                    // no time of the run's: the name was made before it
                    let before = last.is_some_and(|t| t < BEFORE / 2);
                    let why = match (a.present, stale) {
                        _ if missed.is_some() => {
                            let m = missed.unwrap();
                            format!("rank {} found it absent at {:.3} s, and no op of a run makes or removes an input's", m.rank, (m.issued - self.origin) as f64 / 1e9)
                        }
                        (false, _) if before => "it was there before the run began".to_string(),
                        (true, None) => "no create of it can have come before".to_string(),
                        (false, _) => format!("it surely existed from {:.3} s", (last.unwrap_or(ai) - self.origin) as f64 / 1e9),
                        (true, Some(_)) => format!("it was surely removed by {:.3} s", (last.unwrap_or(ai) - self.origin) as f64 / 1e9),
                    };
                    let by = stale.filter(|_| !before).map_or(String::new(), |s| format!(", stale by {:.3} s, past the window of {:.3} s", s as f64 / 1e9, self.window_ns as f64 / 1e9));
                    v.examples.push(format!(
                        "{} {path} answered {} at {:.3} s on rank {rank}: {why}{by}",
                        kind_name(a.kind),
                        if a.present { "present" } else { "absent" },
                        (ai - self.origin) as f64 / 1e9
                    ));
                    v.names.push(a.name);
                }
            }
        }
    }

    /// Judge every answer in the files of rank `rank`.
    pub fn judge_files(&self, rank: i64, files: &[PathBuf]) -> Result<Verdict> {
        let mut v = Verdict::default();
        each_answer(files, |a| self.judge(rank, a, &mut v))?;
        Ok(v)
    }
}

/// The names the answers in `files` are of: whose changes, of every host's, judge them.
pub fn names_asked(files: &[PathBuf]) -> Result<HashSet<u64>> {
    let mut names = HashSet::new();
    each_answer(files, |a| {
        names.insert(a.name);
    })?;
    Ok(names)
}

fn each_answer(files: &[PathBuf], mut f: impl FnMut(&Answer)) -> Result<()> {
    for file in files {
        let mut r = BufReader::new(std::fs::File::open(file).with_context(|| format!("answers: {}", file.display()))?);
        let mut head = String::new();
        r.read_line(&mut head).with_context(|| format!("answers: {}", file.display()))?;
        if !head.starts_with(MAGIC) {
            bail!("answers: {}: not a file of answers ({MAGIC})", file.display());
        }
        let mut b = [0u8; REC];
        loop {
            match r.read_exact(&mut b) {
                Ok(()) => f(&Answer::from_bytes(&b)),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e).with_context(|| format!("answers: {}", file.display())),
            }
        }
    }
    Ok(())
}

/// An actor instance's answers file, in the order log's directory.
pub fn path(dir: &Path, template: &str, actor: i64) -> PathBuf {
    dir.join(format!("{template}.{actor}.answers"))
}

/// A run's side: each fed op's dispatch and completion, its answer written and its change kept.
pub struct Recorder {
    file: PathBuf,
    header: String,
    out: Option<BufWriter<std::fs::File>>,
    pending: HashMap<u64, (i64, OpKind, Arc<str>, Option<Arc<str>>, bool)>,
    pub mutations: Vec<Mutation>,
    given: Given,
    /// The datasets' names answered absent whose paths are kept, for the examples that name them.
    gone: usize,
    /// The inputs' names answered absent, each a change once: "present" beside it is illegal.
    missed: HashSet<u64>,
}

impl Recorder {
    pub fn new(dir: &Path, template: &str, actor: i64, given: Given) -> Recorder {
        Recorder { file: path(dir, template, actor), header: format!("{MAGIC} {template} {actor}"), out: None, pending: HashMap::new(), mutations: Vec::new(), given, gone: 0, missed: HashSet::new() }
    }

    /// Record `r` handed to its lane now, when it is an op whose answer or change is judged.
    pub fn issued(&mut self, r: &Record) {
        // an op around the timeline changes names its lanes' answers are judged by
        if !(r.fed || r.outside) || !matches!(r.kind, OpKind::Stat | OpKind::Open | OpKind::Unlink | OpKind::Rename | OpKind::Mkdir | OpKind::Rmdir) {
            return;
        }
        let creates = r.kind == OpKind::Open && r.aux & (1 << crate::ast::OpenFlag::CREAT as u8) != 0;
        self.pending.insert(r.seq, (wall_ns(Instant::now()), r.kind, r.path.clone(), r.path2.clone(), creates));
    }

    /// Op `seq` completed now, answering `answer` (the error's name; `None` when it succeeded).
    pub fn completed(&mut self, seq: u64, answer: Option<&str>) -> Result<()> {
        let Some((issued, kind, path, path2, creates)) = self.pending.remove(&seq) else { return Ok(()) };
        let done = wall_ns(Instant::now());
        let ok = answer.is_none();
        let enoent = answer == Some("ENOENT");
        let name = name_of(&path);
        let change = |p: &str, creates: bool| Mutation { name: name_of(p), path: p.to_string(), creates, issued, done, rank: 0 };
        let code = match kind {
            OpKind::Stat => STAT,
            OpKind::Open => OPEN,
            OpKind::Unlink => UNLINK,
            _ => RENAME,
        };
        if creates || matches!(kind, OpKind::Mkdir | OpKind::Rmdir) {
            if ok {
                self.mutations.push(change(&path, kind != OpKind::Rmdir));
            }
            return Ok(());
        }
        if !ok && !enoent {
            return Ok(());
        }
        let kept = self.given.kept(&path);
        self.put(&Answer { name, kind: code, present: ok, kept, issued, done })?;
        if kept == Kept::Input && !ok && self.missed.insert(name) {
            self.mutations.push(change(&path, false));
        }
        if kept == Kept::Dataset && !ok && self.gone < EXAMPLES {
            self.gone += 1;
            self.mutations.push(Mutation { issued: BEFORE, done: BEFORE, ..change(&path, true) });
        }
        if ok && kind == OpKind::Unlink {
            self.mutations.push(change(&path, false));
        }
        if ok && kind == OpKind::Rename {
            self.mutations.push(change(&path, false));
            if let Some(to) = &path2 {
                self.mutations.push(change(to, true));
            }
        }
        Ok(())
    }

    pub(crate) fn put(&mut self, a: &Answer) -> Result<()> {
        if self.out.is_none() {
            // the order log's writer makes the directory too, but an answer may be written first
            if let Some(d) = self.file.parent() {
                std::fs::create_dir_all(d).with_context(|| format!("answers: {}", d.display()))?;
            }
            let mut out = BufWriter::new(std::fs::File::create(&self.file).with_context(|| format!("answers: {}", self.file.display()))?);
            writeln!(out, "{}", self.header).with_context(|| format!("answers: {}", self.file.display()))?;
            self.out = Some(out);
        }
        self.out.as_mut().unwrap().write_all(&a.bytes()).with_context(|| format!("answers: {}", self.file.display()))
    }

    /// The instance's timeline ended: the file flushed, and returned when there is one.
    pub fn finish(&mut self) -> Result<Option<PathBuf>> {
        match self.out.take() {
            Some(o) => {
                crate::saved::finish(o).with_context(|| format!("answers: {}", self.file.display()))?;
                Ok(Some(self.file.clone()))
            }
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    fn m(path: &str, creates: bool, issued: i64, done: i64, rank: i64) -> Change {
        Mutation { name: name_of(path), path: path.into(), creates, issued, done, rank }.change()
    }

    fn ans(path: &str, present: bool, issued: i64, done: i64) -> Answer {
        Answer { name: name_of(path), kind: STAT, present, kept: Kept::Run, issued, done }
    }

    fn judged(book: &Book, rank: i64, a: Answer) -> Verdict {
        let mut v = Verdict::default();
        book.judge(rank, &a, &mut v);
        assert_eq!(v.names.len(), v.examples.len());
        let known = Mutation { name: name_of("a"), path: "a".into(), creates: true, issued: 0, done: 0, rank: 0 };
        v.name(&paths_of(&[known], &v.unnamed()));
        v
    }

    fn legal(v: &Verdict) -> bool {
        v.judged == 1 && v.stale == 0 && v.illegal == 0
    }

    /// Present after a create, absent before it, and the order of a removal: each explained by
    /// some order of the calls is legal, and one no order explains is not.
    /// An input's name is there throughout or not at all; a dataset's is there.
    #[test]
    fn a_name_the_run_cannot_change_is_judged_by_its_kind() {
        let of = |kept, present| Answer { kept, ..ans("a", present, 5 * S, 6 * S) };
        let none = Book::new(vec![], Clocks::default(), 0, 0);
        for (kept, present, ok) in [(Kept::Input, true, true), (Kept::Input, false, true), (Kept::Dataset, true, true), (Kept::Dataset, false, false)] {
            assert_eq!(legal(&judged(&none, 1, of(kept, present))), ok, "{kept:?} {present}");
        }
        // found absent once, by any rank, before or after, and in no window
        for at in [2 * S, 9 * S] {
            let book = Book::new(vec![m("a", false, at, at + 1, 0)], Clocks::default(), 100 * S, 0);
            assert!(legal(&judged(&book, 1, of(Kept::Input, false))));
            let v = judged(&book, 1, of(Kept::Input, true));
            assert_eq!((v.illegal, v.stale), (1, 0));
            assert!(v.examples[0].contains(&format!("answered present at 5.000 s on rank 1: rank 0 found it absent at {}.000 s, and no op", at / S)), "{v:?}");
        }
        // a name is of the deepest root; of two names' one root, the one less is known of
        let given = |l: &[(&str, Kept)]| Given { roots: l.iter().map(|x| x.0.into()).collect(), kept: l.iter().map(|x| x.1).collect() };
        let g = given(&[("a", Kept::Dataset), ("a/b", Kept::Run), ("c", Kept::Dataset), ("c", Kept::Input)]);
        assert_eq!(["a/x", "a/b/x", "c/x", "d"].map(|p| g.kept(p)), [Kept::Dataset, Kept::Run, Kept::Input, Kept::Run]);
    }

    #[test]
    fn an_answer_is_legal_when_some_order_explains_it() {
        let book = Book::new(vec![m("a", true, 10 * S, 11 * S, 1), m("a", false, 20 * S, 21 * S, 1)], Clocks::default(), 0, 0);
        assert!(legal(&judged(&book, 1, ans("a", false, 5 * S, 6 * S))), "absent before the create");
        assert!(legal(&judged(&book, 1, ans("a", true, 12 * S, 13 * S))), "present between");
        assert!(legal(&judged(&book, 1, ans("a", false, 22 * S, 23 * S))), "absent after the removal");
        assert!(legal(&judged(&book, 1, ans("a", true, 10 * S + 1, 10 * S + 2))), "present while the create is in flight");
        assert!(legal(&judged(&book, 1, ans("a", false, 20 * S + 1, 20 * S + 2))), "absent while the removal is in flight");
        let v = judged(&book, 1, ans("a", true, 5 * S, 6 * S));
        assert_eq!((v.illegal, v.stale), (1, 0), "present before any create");
        assert!(v.examples[0].contains("stat `a` answered present at 5.000 s on rank 1: no create of it can have come before"), "{v:?}");
        let v = judged(&book, 1, ans("a", false, 15 * S, 16 * S));
        assert_eq!(v.illegal, 1, "absent while it surely existed");
        assert!(v.examples[0].contains("it surely existed from 11.000 s, stale by 4.000 s, past the window of 0.000 s"), "{v:?}");
        let v = judged(&book, 1, ans("a", true, 30 * S, 31 * S));
        assert_eq!(v.illegal, 1, "present after its removal");
        assert!(v.examples[0].contains("it was surely removed by 21.000 s, stale by 9.000 s"), "{v:?}");
        // a name nobody changed is absent throughout
        assert!(legal(&judged(&book, 1, ans("b", false, 5 * S, 6 * S))));
        let v = judged(&book, 1, ans("b", true, 5 * S, 6 * S));
        assert!(v.examples[0].contains(&format!("name {:016x}", name_of("b"))), "{v:?}");
    }

    /// A stale answer within the window is legal and counted, beyond it illegal; both ways.
    #[test]
    fn a_stale_answer_is_counted_within_the_window() {
        let book = Book::new(vec![m("a", true, 10 * S, 11 * S, 1), m("a", false, 40 * S, 41 * S, 1)], Clocks::default(), 60 * S, 0);
        let v = judged(&book, 1, ans("a", false, 30 * S, 31 * S));
        assert_eq!((v.stale, v.illegal, v.stale_max_ns), (1, 0, 19 * S));
        let v = judged(&book, 1, ans("a", true, 100 * S, 101 * S));
        assert_eq!((v.stale, v.illegal, v.stale_max_ns), (1, 0, 59 * S));
        let v = judged(&book, 1, ans("a", true, 102 * S, 103 * S));
        assert_eq!((v.stale, v.illegal), (0, 1));
        // present before any create is never stale
        let v = judged(&book, 1, ans("a", true, 1 * S, 2 * S));
        assert_eq!((v.stale, v.illegal), (0, 1));
    }

    /// Another host's clock: its offset is taken out, and the bound on the two clocks widens
    /// every interval, so an answer the skew may explain is legal; within one host, none.
    #[test]
    fn the_clocks_offsets_are_taken_out_and_their_bounds_widen() {
        let clocks = Clocks { offset: [(1, 0), (2, 5 * S)].into(), bound: [(1, S / 2), (2, S / 2)].into() };
        // rank 2's clock reads 5 s ahead: its create at 15..16 is rank 0's 10..11
        let book = Book::new(vec![m("a", true, 15 * S, 16 * S, 2)], clocks.clone(), 0, 0);
        assert!(legal(&judged(&book, 1, ans("a", true, 12 * S, 13 * S))));
        // absent at 11.5..12 on rank 1: the create may have ended as late as 12 (bound 1 s)
        assert!(legal(&judged(&book, 1, ans("a", false, 11 * S + S / 2, 12 * S))));
        assert_eq!(judged(&book, 1, ans("a", false, 12 * S + 1, 13 * S)).illegal, 1);
        // present at 9.2..9.5 on rank 1: the create may have begun as early as 9
        assert!(legal(&judged(&book, 1, ans("a", true, 9 * S + S / 5, 9 * S + S / 2))));
        // on rank 2 itself no bound: its own 14.5..14.9 is before its create
        assert_eq!(judged(&book, 2, ans("a", true, 14 * S + S / 2, 14 * S + 9 * S / 10)).illegal, 1);
        let c = Clocks::from_rounds(&[(1, (0.5, 0.001))].into(), &[(1, (0.502, 0.003))].into());
        assert_eq!((c.offset[&1], c.bound[&1], c.worst()), (500_000_000, 5_000_000, 5_000_000));
    }

    /// Verdicts sum, keeping the first examples; the line says each count.
    #[test]
    fn verdicts_sum_and_print() {
        let mut a = Verdict { judged: 10, stale: 2, stale_max_ns: S, illegal: 1, examples: vec!["x".into(); 4], names: vec![7; 4] };
        a.merge(&Verdict { judged: 5, stale: 1, stale_max_ns: 3 * S, illegal: 2, examples: vec!["y".into(), "z".into()], names: vec![8, 9] });
        assert_eq!((a.judged, a.stale, a.stale_max_ns, a.illegal, a.examples.len()), (15, 3, 3 * S, 3, 5));
        assert_eq!((a.examples[4].as_str(), a.names[4], a.names.len()), ("y", 8, 5));
        assert_eq!(a.line(60 * S), "answers judged 15: 9 legal, 3 stale (most 3.000 s, window 60.000 s), 3 illegal");
    }

    /// The recorder writes each answering op's answer and keeps each change; the judge reads
    /// the file back.
    #[test]
    fn a_recorders_answers_are_judged_from_its_file() {
        let dir = std::env::temp_dir().join(format!("aeiou-gate-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut r = Recorder::new(&dir, "node", 3, Given::default());
        let rec = |seq: u64, kind: OpKind, path: &str, path2: Option<&str>, aux: u64| Record {
            seq,
            lane: 0,
            plan: 0,
            outside: false,
            fed: true,
            kind,
            path: path.into(),
            path2: path2.map(Into::into),
            offset: 0,
            len: 0,
            bytes: 0,
            aux,
            expect: vec![],
            positioned: false,
            seed: 0,
            capped: false,
            content: None,
            ctx: crate::trace::OwnedCtx { template: "node".into(), actor: 3, indices: vec![], phase: None },
            edges: vec![],
        };
        let creat = crate::vm::open_aux(&[crate::ast::OpenFlag::WRONLY, crate::ast::OpenFlag::CREAT], None);
        for (seq, k, p, p2, aux, answer) in [
            (0, OpKind::Stat, "d/a", None, 0, Some("ENOENT")),
            (1, OpKind::Open, "d/a.tmp", None, creat, None),
            (2, OpKind::Rename, "d/a.tmp", Some("d/a"), 0, None),
            (3, OpKind::Stat, "d/a", None, 0, None),
            (4, OpKind::Open, "d/a", None, 0, None),
            (5, OpKind::Unlink, "d/a", None, 0, None),
            (6, OpKind::Unlink, "d/a", None, 0, Some("ENOENT")),
            (7, OpKind::Stat, "d/a", None, 0, Some("EACCES")),
            (9, OpKind::Mkdir, "d/b", None, 0, None),
            (10, OpKind::Stat, "d/b", None, 0, None),
            (11, OpKind::Rmdir, "d/b", None, 0, None),
            (12, OpKind::Mkdir, "d/c", None, 0, Some("EEXIST")),
        ] {
            r.issued(&rec(seq, k, p, p2, aux));
            std::thread::sleep(std::time::Duration::from_millis(1));
            r.completed(seq, answer).unwrap();
        }
        // an op not fed, or of another kind, is not recorded
        let mut w = rec(8, OpKind::Write, "d/a", None, 0);
        r.issued(&w);
        w.kind = OpKind::Stat;
        w.fed = false;
        r.issued(&w);
        r.completed(8, None).unwrap();
        let file = r.finish().unwrap().expect("a file");
        assert_eq!(file, path(&dir, "node", 3));
        let kinds: Vec<(String, bool)> = r.mutations.iter().map(|m| (m.path.clone(), m.creates)).collect();
        assert_eq!(kinds, [("d/a.tmp".to_string(), true), ("d/a.tmp".into(), false), ("d/a".into(), true), ("d/a".into(), false), ("d/b".into(), true), ("d/b".into(), false)]);
        let changes: Vec<Change> = r.mutations.iter().map(Mutation::change).collect();
        assert_eq!(serde_json::from_str::<Vec<Change>>(&serde_json::to_string(&changes).unwrap()).unwrap(), changes, "as they are sent");
        assert_eq!(names_asked(&[file.clone()]).unwrap(), ["d/a", "d/a.tmp", "d/b"].map(name_of).into());
        let book = Book::new(changes, Clocks::default(), 0, 0);
        let v = book.judge_files(0, &[file.clone()]).unwrap();
        // the stat, the rename's source, the stat, the open, both unlinks, the directory's stat:
        // seven, all legal
        assert_eq!(v, Verdict { judged: 7, ..Default::default() });
        // judged against no changes, every "present" is illegal
        let v = Book::new(vec![], Clocks::default(), 0, 0).judge_files(0, &[file.clone()]).unwrap();
        assert_eq!((v.judged, v.illegal), (7, 5));
        std::fs::write(&file, "aeiou-order 2 node 3\n").unwrap();
        assert!(format!("{:#}", book.judge_files(0, &[file]).unwrap_err()).contains("not a file of answers"));
        assert!(Recorder::new(&dir, "node", 4, Given::default()).finish().unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

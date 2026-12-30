//! What a run will write, stated and checked against the free space before its start gate (RC2
//! review, 2026-12-29), as `datagen::check_space` does for a corpus, under the same
//! `--ignore-space`; and what a full file system met during the run is called.
//!
//! The number is made to be too large rather than too small. Each instance's plan is walked as
//! the run will walk it, and every byte it writes to a namespace is counted, one it writes over
//! another too; a `fallocate` counts its range, and a write into the range of the last one on the
//! same file nothing more. What an `unlink` frees is taken off only in a template with a
//! timeline, whose walk is in the plan's order, and only where the namespace's `size` is one
//! number for all its objects (a KV chunk's), since no size is kept a file; the need is then the
//! most the walk holds above what was there at time zero. Every instance is taken to be at its
//! largest at once. A timeline of `order: run` follows the storage under test, so its number is the
//! plan's and is said to be.
//!
//! A plan may take minutes to walk, so the walk before the gate has a budget (`WALK`). What it has
//! counted by then is a lower bound of the need, each instance's largest so far, and is only ever
//! said to be one (`Extent`): it refuses a run it alone shows not to fit, and else the run goes on
//! under a warning. No upper bound stands in for the rest, a timeline's caches' capacity least of
//! all: a victim leaves its cache's count at its tick and its file only when the storage has done
//! the `unlink`, the lanes for which may fall behind without limit while new entries take its
//! room (the run reports it, `timeline evictions: ... overage`), and nothing in an abstract says
//! which files are a cache's.
//!
//! Bytes are as sent: file-system metadata, the run's own directory (`--results`), and what a
//! system saves by deduplicating or compressing are not counted.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::ast::{body_has_timeline, Ast, Node};
use crate::datagen::{free_space, SPACE_WARN};
use crate::dryrun::human_bytes;
use crate::endpoint::Place;
use crate::eval::Model;
use crate::state::{instances, root_of};
use crate::vm::{Control, Op, OpCtx, OpKind, Sink, Vm};

/// Below this much free, a write cut short or refused is the file system's being full.
const FULL: u64 = 64 << 20;

/// Of one namespace root: the bytes written, and the most of them held at once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Need {
    pub written: u64,
    pub held: u64,
}

/// The wall time the walk before the gate may take.
pub const WALK: std::time::Duration = std::time::Duration::from_secs(10);

/// How much of the plan was walked: `whole` of `of` instances to their end, and the planned time
/// (ns) every other one's timeline reached, none where one was not begun or has no timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extent {
    pub whole: i64,
    pub of: i64,
    pub to: Option<i64>,
}

impl Extent {
    /// Whether every instance was walked to its end, so that what was counted is the need.
    pub fn all(&self) -> bool {
        self.whole >= self.of
    }

    /// Of two hosts' instances together.
    pub fn and(self, o: Extent) -> Extent {
        let to = match (self.all(), o.all()) {
            (true, _) => o.to,
            (_, true) => self.to,
            _ => self.to.zip(o.to).map(|(a, b)| a.min(b)),
        };
        Extent { whole: self.whole + o.whole, of: self.of + o.of, to }
    }

    /// Where what was counted was written.
    fn within(&self) -> String {
        match self.to {
            Some(ns) if ns < 0 => "before the plan's time zero (its history, which is not written)".into(),
            Some(ns) => format!("in the first {} s of the plan", ns / 1_000_000_000),
            None => format!("in the part of the plan walked, {} of {} instance(s) to the end", self.whole, self.of),
        }
    }
}

/// What the walk of a host's instances counted, by root: their needs where `extent` is all, else
/// a lower bound of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Walk {
    pub needs: Vec<Need>,
    pub extent: Extent,
}

/// The roots a run of `ast` writes under (relative to `--root`), with the names there; empty for
/// one that writes nothing. A `trace` node's paths are `--root`'s own.
pub fn roots(ast: &Ast) -> Result<BTreeMap<String, Vec<String>>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if ast.any_node(&|n| matches!(n, Node::Write { .. } | Node::Fallocate { .. })) {
        for (name, n) in &ast.namespaces {
            if !n.input.unwrap_or(false) {
                out.entry(crate::payload::namespace_root(ast, name)?).or_default().push(format!("namespace `{name}`"));
            }
        }
    }
    if ast.any_node(&|n| matches!(n, Node::Trace { .. })) {
        out.entry(String::new()).or_default().push("the trace's files".into());
    }
    Ok(out)
}

/// The walk of one instance.
struct Count<'r> {
    roots: &'r [String],
    /// By namespace seed, the size of its objects where it is one number.
    sizes: &'r HashMap<u64, i64>,
    /// Whether an unlink frees: the template has a timeline.
    frees: bool,
    stop: &'r AtomicBool,
    /// Whether the walk's budget is spent, and that it ended this one.
    spent: &'r (dyn Fn() -> bool + Sync),
    cut: &'r Cell<bool>,
    /// The planned time its timeline has reached.
    reached: &'r Cell<Option<i64>>,
    /// By root: bytes written, held now above the start (may be negative), the most held.
    sums: &'r RefCell<Vec<(u64, i64, i64)>>,
    /// The last `fallocate`: its path and range.
    reserved: Option<(String, i64, i64)>,
}

impl Count<'_> {
    fn root(&self, path: &str) -> Option<usize> {
        root_of(self.roots, path).and_then(|r| self.roots.iter().position(|x| x == r))
    }

    fn add(&mut self, path: &str, written: i64, held: i64) {
        if let Some(i) = self.root(path) {
            let s = &mut self.sums.borrow_mut()[i];
            s.0 += written.max(0) as u64;
            s.1 += held;
            s.2 = s.2.max(s.1);
        }
    }

    fn halted(&self) -> Result<()> {
        if self.stop.load(Ordering::Relaxed) {
            bail!("stopped while the run's writes were counted, before the start gate");
        }
        if (self.spent)() {
            self.cut.set(true);
            bail!("the walk's budget is spent");
        }
        Ok(())
    }
}

impl<'m, 'a> Sink<'m, 'a> for Count<'_> {
    fn op(&mut self, op: &Op, _ctx: &OpCtx) -> Result<()> {
        self.halted()?;
        let end = op.offset.saturating_add(op.len);
        match op.kind {
            OpKind::Write => {
                let there = self.reserved.as_ref().is_some_and(|(p, a, b)| p == op.path && *a <= op.offset && end <= *b);
                self.add(op.path, op.bytes, if there { 0 } else { op.bytes.max(0) });
            }
            // a hole punched or a range collapsed takes no space
            OpKind::Fallocate if op.aux & (libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_COLLAPSE_RANGE) as u64 == 0 => {
                self.add(op.path, 0, op.len);
                self.reserved = Some((op.path.to_string(), op.offset, end));
            }
            // one that may fail (`expect`) may free nothing
            OpKind::Unlink if self.frees && op.expect.is_empty() => {
                if let Some(n) = self.sizes.get(&op.seed) {
                    self.add(op.path, 0, -n);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn reached(&mut self, plan: i64) -> Result<()> {
        self.reached.set(Some(plan));
        Ok(())
    }

    fn history(&mut self, _op: &Op, _plan: i64) -> Result<()> {
        self.halted()
    }

    fn control(&mut self, _c: Control<'a>, _ctx: &OpCtx) -> Result<()> {
        self.halted()
    }

    fn trace(&mut self, t: &Arc<crate::trace::TraceFile>, ctx: &OpCtx) -> Result<()> {
        let base = crate::trace::OwnedCtx::of(ctx);
        crate::trace::walk(t, &base.indices, |step| match step {
            crate::trace::Step::Op { op, indices, .. } => self.op(&op, &base.ctx(indices)),
            _ => Ok(()),
        })
    }
}

/// What this host's instances write under each of `roots`, in its order: their plans walked, on
/// every core, until `stop` is set (an error) or `spent` says the budget is (a lower bound).
pub fn needs(model: &Model<'_>, roots: &[String], ranks: i64, rank: i64, rotate: i64, stop: &AtomicBool, spent: &(dyn Fn() -> bool + Sync)) -> Result<Walk> {
    let mut sizes: HashMap<u64, i64> = HashMap::new();
    for n in &model.namespaces {
        // a size that reads a field is not one number, and has no value here
        let size = n.size.and_then(|e| Vm::new(model, "", 0, 1).eval_int(e).ok()).unwrap_or(0).max(0);
        // two namespaces of one seed: the smaller, so no more is freed than was held
        sizes.entry(n.seed).and_modify(|s| *s = (*s).min(size)).or_insert(size);
    }
    let jobs = instances(model, ranks, rank, rotate)?;
    let next = AtomicUsize::new(0);
    let total = Mutex::new(vec![Need::default(); roots.len()]);
    // the instances walked whole, and the planned times the others reached
    let ends: Mutex<(i64, Vec<Option<i64>>)> = Mutex::default();
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(jobs.len().max(1));
    // this thread walks too, beside as many as the kernel starts (RC4)
    let walk = || {
        while let Some((template, actor, count)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let frees = body_has_timeline(&model.ast.actors[*template].body);
            let (cut, reached, sums) = (Cell::new(spent()), Cell::new(None), RefCell::new(vec![(0, 0, 0); roots.len()]));
            if !cut.get() {
                let sink = Count { roots, sizes: &sizes, frees, stop, spent, cut: &cut, reached: &reached, sums: &sums, reserved: None };
                let walked = crate::vm::run_actor(model, template, *actor, *count, sink).map(|_| ());
                if let (Err(e), false) = (walked, cut.get()) {
                    failed.lock().unwrap().get_or_insert(e);
                    break;
                }
            }
            for (t, s) in total.lock().unwrap().iter_mut().zip(sums.borrow().iter()) {
                t.written = t.written.saturating_add(s.0);
                t.held = t.held.saturating_add(s.2 as u64);
            }
            let mut g = ends.lock().unwrap();
            match cut.get() {
                true => g.1.push(reached.get()),
                false => g.0 += 1,
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            if std::thread::Builder::new().spawn_scoped(s, &walk).is_err() {
                break;
            }
        }
        walk();
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => {
            let (whole, cut) = ends.into_inner().unwrap();
            let to = cut.into_iter().collect::<Option<Vec<i64>>>().and_then(|v| v.into_iter().min());
            Ok(Walk { needs: total.into_inner().unwrap(), extent: Extent { whole, of: jobs.len() as i64, to } })
        }
    }
}

/// One root to check: the names there, the root, and its need over the hosts that write there,
/// a lower bound of it where `extent` is not all.
pub struct Root {
    pub names: Vec<String>,
    pub rel: String,
    pub need: Need,
    pub extent: Extent,
}

/// Root `i`'s need over these hosts, with how much of their plans it is of.
pub fn over(hosts: &[Walk], i: usize) -> (Need, Extent) {
    let mut need = Need::default();
    for n in hosts.iter().map(|h| h.needs[i]) {
        need = Need { written: need.written.saturating_add(n.written), held: need.held.saturating_add(n.held) };
    }
    let none = Extent { whole: 0, of: 0, to: None };
    (need, hosts.iter().fold(none, |x, h| x.and(h.extent)))
}

/// What a run under `--ignore-space` says in place of a check: nothing was counted.
pub fn ignored(roots: &BTreeMap<String, Vec<String>>) -> (String, Vec<Value>) {
    let names: Vec<&String> = roots.values().flatten().collect();
    ("space: IGNORED: what the run writes was not counted nor checked (--ignore-space)".into(), vec![json!({"names": names, "counted": "none"})])
}

/// The needs summed per file system against what `statvfs` reports free there to an unprivileged
/// writer: the lines to print and the report's rows, or the refusal. `planned`: a timeline of
/// `order: run` is among the writers.
pub fn check(roots: &[Root], place: &dyn Place, planned: bool) -> Result<(Vec<String>, Vec<Value>)> {
    struct Fs {
        dev: u64,
        names: Vec<String>,
        dirs: Vec<PathBuf>,
        need: Need,
        extent: Extent,
        free: u64,
    }
    let (mut lines, mut rows) = (Vec::new(), Vec::new());
    let mut fs: Vec<Fs> = Vec::new();
    let how = |n: Need, x: Extent| {
        let mut s = if n.held < n.written {
            let so_far = if x.all() { "it writes" } else { "written there" };
            format!("the most the plan holds at once of the {} {so_far}: a file unlinked is counted as freed, one overwritten is not, and every instance is taken at its largest", human_bytes(n.written))
        } else {
            "every write counted, one over another or to a file unlinked later too".to_string()
        };
        if planned {
            s += "; a timeline here follows the storage (`order: run`), so this is the plan's and the run may write more or less";
        }
        s
    };
    // a lower bound is never said to be the need, in the lines or in the report
    let to_write = |n: Need, x: Extent| match x.all() {
        true => format!("{} to write", human_bytes(n.held)),
        false => format!("at least {} to write {}, the rest not counted", human_bytes(n.held), x.within()),
    };
    let row = |names: &[String], at: Value, n: Need, x: Extent, free: Option<u64>| {
        let mut r = json!({"names": names, "at": at, "free": free, "planned": planned});
        if x.all() {
            (r["counted"], r["need"], r["written"]) = (json!("whole"), json!(n.held), json!(n.written));
        } else {
            (r["counted"], r["need_at_least"], r["written_at_least"]) = (json!("part"), json!(n.held), json!(n.written));
            r["walked"] = json!({"instances": x.whole, "of": x.of, "plan_s": x.to.map(|ns| ns as f64 / 1e9)});
        }
        r
    };
    for r in roots.iter().filter(|r| r.need.written > 0 || r.need.held > 0 || !r.extent.all()) {
        if let Some((store, rest)) = place.object(&r.rel) {
            lines.push(format!("space: {}: {} to {}; an object store reports no free space, not checked", r.names.join(", "), to_write(r.need, r.extent), store.show(&rest)));
            rows.push(row(&r.names, json!(store.show(&rest)), r.need, r.extent, None));
            continue;
        }
        let dir = place.at(&r.rel);
        let (dev, free) = free_space(&dir)?;
        let i = fs.iter().position(|f| f.dev == dev).unwrap_or_else(|| {
            fs.push(Fs { dev, names: Vec::new(), dirs: Vec::new(), need: Need::default(), extent: r.extent, free });
            fs.len() - 1
        });
        let f = &mut fs[i];
        f.names.extend(r.names.iter().cloned());
        f.dirs.push(dir);
        f.need = Need { written: f.need.written.saturating_add(r.need.written), held: f.need.held.saturating_add(r.need.held) };
        // a root of this host's own beside one the hosts share: theirs has its instances too
        if r.extent.of > f.extent.of {
            f.extent = r.extent;
        }
    }
    for f in fs {
        let (need, x) = (f.need, f.extent);
        let what = format!("{}: {}, {} free", f.names.join(", "), to_write(need, x), human_bytes(f.free));
        if need.held > f.free {
            bail!("space: {what}: the run does not fit ({}; --ignore-space runs anyway, for a system that stores less than it is sent)", how(need, x));
        }
        if !x.all() {
            lines.push(format!("space: WARNING: {what}: the space was checked only so far ({})", how(need, x)));
        } else if need.held as f64 > SPACE_WARN * f.free as f64 {
            lines.push(format!("space: {what}: above {:.0}% of the free space ({})", SPACE_WARN * 100.0, how(need, x)));
        } else {
            lines.push(format!("space: {what} ({})", how(need, x)));
        }
        rows.push(row(&f.names, json!(f.dirs), need, x, Some(f.free)));
    }
    Ok((lines, rows))
}

/// What `run::ActorState::settle` says of a write the storage took part of.
pub const SHORT_WRITE: &str = "short write";

/// A run's failure `e`, said to be a full file system where it is one: a write cut short, or an op
/// refused for space, with what is free under each root the run writes to.
pub fn explain(e: anyhow::Error, ast: &Ast, place: &dyn Place) -> anyhow::Error {
    let text = format!("{e:#}");
    if ![SHORT_WRITE, "(ENOSPC)", "(EDQUOT)"].iter().any(|k| text.contains(k)) {
        return e;
    }
    let mut free = Vec::new();
    for (rel, names) in roots(ast).unwrap_or_default() {
        if place.object(&rel).is_none() {
            let dir = place.at(&rel);
            if let Ok((_, n)) = free_space(&dir) {
                free.push((n, format!("{} at {}: {} free", names.join(", "), dir.display(), human_bytes(n))));
            }
        }
    }
    let least = free.iter().map(|f| f.0).min();
    let list = free.into_iter().map(|f| f.1).collect::<Vec<_>>().join("; ");
    match least {
        Some(n) if n < FULL => e.context(format!("the file system is full ({list})")),
        Some(_) => e.context(format!("the storage did not take a write whole and is not full ({list}): a quota or a file-size limit, or space freed since")),
        None => e,
    }
}

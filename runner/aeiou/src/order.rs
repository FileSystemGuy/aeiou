//! The log of a run-ordered timeline's fed clocks (contract 0.30, `order: "run"`;
//! `DESIGN_REVIEW.md` §3.100, the note "The planner fed by the run: designed and approved";
//! brief item 83 (i)): for an actor instance, one number an op of such a timeline in planned
//! order, the clock the op's completion was fed as less the clock the op was planned at, in
//! nanoseconds. A run writes it (in `order/` of the run's directory, `--results`, a file an instance); a walk given it
//! (`Vm::order_from_log`) makes the walk of the run.
//!
//! The file is text: a first line `aeiou-order 2 TEMPLATE ACTOR`, then an op a line: the decimal,
//! and, for an op that answered an error, a space and the error's name (contract 0.34, brief item
//! 84's stage 2: the storage's answers a walk given the log is fed with; `aeiou-order 1` had the
//! decimal alone, and a reader of 2 refuses it).
//! Completions arrive out of planned order, so the writer holds those that came early: as
//! many as the ops planned and not yet completed, never the run's.
//!
//! A run that stops may have ops in flight, and the log has no entry past the first of them,
//! though other lanes went on. So it ends with a line `stopped N` and then N paths, a JSON string
//! a line: those the ops it lacks may have changed, for the reset of a state (RC4). A log that
//! ends early without that line, a killed run's, does not tell all its run did.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};

use crate::ast::OpenFlag;
use crate::vm::OpKind;

const MAGIC: &str = "aeiou-order 2";
/// The line after a stopped run's last op, then a space and how many paths follow.
const STOPPED: &str = "stopped";

/// The paths of an op handed to its lane that may change them.
type Paths = (Arc<str>, Option<Arc<str>>);

/// What the log holds for an op: the clock fed less the op's planned time, and its answer, the
/// error it answered by name, `None` when it succeeded (contract 0.34).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fed {
    pub delta: i64,
    pub answer: Option<Arc<str>>,
}

impl From<i64> for Fed {
    fn from(delta: i64) -> Fed {
        Fed { delta, answer: None }
    }
}

/// The log's file for an actor instance, in the run's `order/` directory.
pub fn path(dir: &Path, template: &str, actor: i64) -> PathBuf {
    dir.join(format!("{template}.{actor}.order"))
}

pub struct Writer {
    out: std::io::BufWriter<std::fs::File>,
    file: PathBuf,
    next: u64,
    held: BTreeMap<u64, (Fed, Option<Paths>)>,
}

impl Writer {
    pub fn create(dir: &Path, template: &str, actor: i64) -> Result<Writer> {
        std::fs::create_dir_all(dir).with_context(|| format!("the order log {}", dir.display()))?;
        let file = path(dir, template, actor);
        let mut out = std::io::BufWriter::new(std::fs::File::create(&file).with_context(|| format!("the order log: {}", file.display()))?);
        writeln!(out, "{MAGIC} {template} {actor}").with_context(|| format!("the order log: {}", file.display()))?;
        Ok(Writer { out, file, next: 0, held: BTreeMap::new() })
    }

    /// Op `ord` (its place among the instance's fed ops, in planned order) was fed `delta` ns
    /// past its planned time, and answered `answer`.
    pub fn put(&mut self, ord: u64, fed: Fed) -> Result<()> {
        self.put_op(ord, fed, None)
    }

    /// `put`, `paths` what the op may have changed, kept while an op before it has no entry.
    fn put_op(&mut self, ord: u64, fed: Fed, paths: Option<Paths>) -> Result<()> {
        self.held.insert(ord, (fed, paths));
        while let Some((f, _)) = self.held.remove(&self.next) {
            match &f.answer {
                Some(a) => writeln!(self.out, "{} {a}", f.delta),
                None => writeln!(self.out, "{}", f.delta),
            }
            .with_context(|| format!("the order log: {}", self.file.display()))?;
            self.next += 1;
        }
        Ok(())
    }

    /// The run stopped before its plan ended: the log is as far as it goes without a gap, and then
    /// the paths of the ops past it, `open` those that have not completed.
    fn stop(mut self, open: impl Iterator<Item = Paths>) -> Result<()> {
        let held = std::mem::take(&mut self.held).into_values().filter_map(|(_, p)| p);
        let paths: BTreeSet<Arc<str>> = open.chain(held).flat_map(|(a, b)| [Some(a), b]).flatten().collect();
        let mut text = format!("{STOPPED} {}\n", paths.len());
        for p in &paths {
            text.push_str(&serde_json::to_string(&**p)?);
            text.push('\n');
        }
        self.out.write_all(text.as_bytes()).and_then(|_| crate::saved::finish(self.out)).with_context(|| format!("the order log: {}", self.file.display()))
    }

    /// The log is whole: every op planned was fed. `planned`: how many were.
    pub fn finish(self, planned: u64) -> Result<()> {
        if !self.held.is_empty() || self.next != planned {
            bail!("the order log: {}: {} of {planned} fed ops are in the log, and {} wait behind one never fed", self.file.display(), self.next, self.held.len());
        }
        crate::saved::finish(self.out).with_context(|| format!("the order log: {}", self.file.display()))
    }
}

/// A run's side of the log for one actor instance: each completion given to the plan, and
/// the fed ones written. The file is made at the first fed completion, so an instance with
/// no timeline of run order leaves none.
pub struct Feed {
    dir: Option<PathBuf>,
    template: String,
    actor: i64,
    writer: Option<Writer>,
    /// The fed ops handed to their lanes that may change a file and have not completed, by `seq`.
    open: HashMap<u64, Paths>,
    /// The answers and the changes of names its ops made, for the gate after the run (brief
    /// item 84's stage 3, `gate.rs`), in the same directory.
    gate: Option<crate::gate::Recorder>,
}

impl Feed {
    pub fn new(dir: Option<&Path>, ast: &crate::ast::Ast, template: &str, actor: i64) -> Feed {
        let gate = dir.map(|d| crate::gate::Recorder::new(d, template, actor, crate::gate::Given::of(ast)));
        Feed { dir: dir.map(Path::to_path_buf), template: template.to_string(), actor, writer: None, open: HashMap::new(), gate }
    }

    /// Record `r` handed to its lane now (its answer is judged after the run).
    pub fn issued(&mut self, r: &crate::plan::Record) {
        if r.fed && changes(r.kind, r.aux) {
            self.open.insert(r.seq, (r.path.clone(), r.path2.clone()));
        }
        if let Some(g) = &mut self.gate {
            g.issued(r);
        }
    }

    /// What the gate after the run is given of this instance: its answers' file, when it wrote
    /// one, and the changes of names its ops made, each tagged `rank`.
    pub fn take_gate(&mut self, rank: i64) -> Result<(Option<PathBuf>, Vec<crate::gate::Mutation>)> {
        let Some(g) = &mut self.gate else { return Ok((None, Vec::new())) };
        let file = g.finish()?;
        let mut m = std::mem::take(&mut g.mutations);
        for x in &mut m {
            x.rank = rank;
        }
        Ok((file, m))
    }

    /// Record `seq` completed at `at` ns from the timeline's start, answering `answer` (the
    /// error's name; `None` when it succeeded).
    pub fn completed(&mut self, plan: &mut crate::plan::Plan, seq: u64, at: i64, answer: Option<&str>) -> Result<()> {
        if let Some(g) = &mut self.gate {
            g.completed(seq, answer)?;
        }
        let Some((ord, delta)) = plan.completed(seq, at, answer)? else { return Ok(()) };
        let paths = self.open.remove(&seq);
        if self.writer.is_none() {
            let Some(dir) = &self.dir else { bail!("a timeline whose order follows the run is run with --results PREFIX: a run that leaves no log of the order cannot be checked") };
            self.writer = Some(Writer::create(dir, &self.template, self.actor)?);
        }
        self.writer.as_mut().unwrap().put_op(ord, Fed { delta, answer: answer.map(Arc::from) }, paths)
    }

    /// The timeline ended with every op issued: the log is whole, or the run failed.
    pub fn finish(&mut self, plan: &crate::plan::Plan) -> Result<()> {
        self.alive(plan);
        // the log is what it is from here on, whole or not: never begun again by `close`
        self.dir = None;
        match self.writer.take() {
            Some(w) => w.finish(plan.fed()),
            None if plan.fed() > 0 => bail!("the order log: {} fed ops planned and none completed", plan.fed()),
            None => Ok(()),
        }
    }

    /// The timeline stopped at a certain failure, nothing in flight: its answers and changes
    /// of names are the gate's as any run's are, and its log holds what was fed.
    pub fn stop(&mut self, plan: &crate::plan::Plan) -> Result<()> {
        self.alive(plan);
        self.close()
    }

    /// The log of a run that stopped ended with what it lacks; none when no op was handed over.
    fn close(&mut self) -> Result<()> {
        let open = std::mem::take(&mut self.open);
        let w = match (self.writer.take(), &self.dir) {
            (Some(w), _) => w,
            (None, Some(dir)) if !open.is_empty() => Writer::create(dir, &self.template, self.actor)?,
            _ => return Ok(()),
        };
        w.stop(open.into_values())
    }

    fn alive(&mut self, plan: &crate::plan::Plan) {
        // the names the history left at time zero were made before the run, as far as the
        // gate after it is concerned (a state's files, brief item 59)
        if let Some(g) = &mut self.gate {
            g.mutations.extend(plan.alive().map(|name| crate::gate::Mutation { name, path: String::new(), creates: true, issued: crate::gate::BEFORE, done: crate::gate::BEFORE, rank: 0 }));
        }
    }
}

/// A run that fails, or that Ctrl-C ends, leaves its timeline where it is: its log is closed as a
/// stopped run's (after `finish` and `stop` there is nothing left to close). One that cannot be
/// written is a log that does not say it stopped, a killed run's.
impl Drop for Feed {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Whether an op of `kind` (`aux`: an open's flags) may change a file or a name.
fn changes(kind: OpKind, aux: u64) -> bool {
    let flag = |f: OpenFlag| aux & (1 << f as u8) != 0;
    match kind {
        OpKind::Open => flag(OpenFlag::CREAT) || flag(OpenFlag::TRUNC),
        OpKind::Write | OpKind::Unlink | OpKind::Rename | OpKind::Truncate | OpKind::Ftruncate | OpKind::Fallocate | OpKind::Mkdir | OpKind::Rmdir => true,
        _ => false,
    }
}

/// The log of an actor instance as a walk reads it. A file that is no log of this instance
/// is refused when opened; none at all, in an `order/` that is there, is what an instance that
/// fed no op leaves (`Feed`), and refused at the first op a walk asks of it.
pub struct Reader {
    lines: Option<std::io::BufReader<std::fs::File>>,
    file: PathBuf,
    read: u64,
    /// The paths a stopped run's log ends with, once its last op has been read.
    stopped: Option<Vec<String>>,
}

impl Reader {
    pub fn open(dir: &Path, template: &str, actor: i64) -> Result<Reader> {
        let file = path(dir, template, actor);
        let opened = match std::fs::File::open(&file) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && dir.is_dir() => return Ok(Reader { lines: None, file, read: 0, stopped: None }),
            r => r.with_context(|| format!("--order: {}", file.display()))?,
        };
        let mut lines = std::io::BufReader::new(opened);
        let mut head = String::new();
        lines.read_line(&mut head).with_context(|| format!("--order: {}", file.display()))?;
        let head = head.trim_end_matches('\n');
        if head != format!("{MAGIC} {template} {actor}") {
            bail!("--order: {}: not the order log of `{template}` instance {actor}: its first line is `{head}`", file.display());
        }
        Ok(Reader { lines: Some(lines), file, read: 0, stopped: None })
    }

    /// The next line, whole: one with no newline is what a killed run left of it, though its part
    /// may read as a number.
    fn line(&mut self) -> Option<std::io::Result<String>> {
        let mut l = String::new();
        match self.lines.as_mut()?.read_line(&mut l) {
            Ok(0) => None,
            Ok(_) if l.pop() == Some('\n') => Some(Ok(l)),
            Ok(_) => Some(Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, format!("line {} is cut", self.read + 2)))),
            Err(e) => Some(Err(e)),
        }
    }

    /// The paths after a `stopped N` line, every one of them; `None` when they are not all there.
    fn paths(&mut self, line: &str) -> Option<Vec<String>> {
        let n: usize = line.strip_prefix(STOPPED)?.strip_prefix(' ')?.parse().ok()?;
        (0..n).map(|_| serde_json::from_str(&self.line()?.ok()?).ok()).collect()
    }

    /// The paths that ops the log lacks may have changed, once `next` found it ended: `None` when
    /// it does not say, a killed run's.
    pub fn stopped(&mut self) -> Option<Vec<String>> {
        self.stopped.take()
    }

    /// The next op's entry; an error once the log has ended.
    pub fn next(&mut self) -> Result<Fed> {
        let line = match self.line() {
            Some(Ok(l)) if l.starts_with(STOPPED) => {
                self.stopped = self.paths(&l);
                None
            }
            l => l,
        };
        match line {
            None if self.lines.is_none() => Err(anyhow!("--order: {}: not there, and the walk has an op of its instance to feed: only an instance that issued none leaves no log", self.file.display())),
            None => Err(anyhow!("--order: {}: the log ends after {} ops, before the walk does: not the log of this workload's run", self.file.display(), self.read)),
            Some(Err(e)) => Err(anyhow!("--order: {}: {e}", self.file.display())),
            Some(Ok(l)) => {
                self.read += 1;
                let mut it = l.split_whitespace();
                let delta = it.next().and_then(|d| d.parse::<i64>().ok());
                let answer = it.next();
                match (delta, answer, it.next()) {
                    (Some(delta), a, None) if a.is_none_or(|a| a.starts_with('E') && a.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())) => Ok(Fed { delta, answer: a.map(Arc::from) }),
                    _ => Err(anyhow!("--order: {}: line {}: `{l}` is not a number and an error's name", self.file.display(), self.read + 1)),
                }
            }
        }
    }

    /// The walk has ended: so has the log, or it is not this workload's run.
    pub fn finish(&mut self) -> Result<()> {
        match self.line() {
            None => Ok(()),
            // the run was stopped with every op the walk has in the log
            Some(Ok(l)) if l.starts_with(STOPPED) => Ok(()),
            Some(_) => bail!("--order: {}: the log goes on past the walk's {} ops: not the log of this workload's run", self.file.display(), self.read),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("aeiou-order-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Completions out of planned order are written in planned order, and read back so.
    #[test]
    fn the_log_is_in_planned_order_whatever_order_it_was_put_in() {
        let d = dir("order");
        let mut w = Writer::create(&d, "gpu", 3).unwrap();
        for (ord, delta) in [(2, 20), (0, 5), (3, 30), (1, 10)] {
            let answer = (ord == 1).then(|| Arc::from("ENOENT"));
            w.put(ord, Fed { delta, answer }).unwrap();
        }
        w.finish(4).unwrap();
        assert_eq!(std::fs::read_to_string(path(&d, "gpu", 3)).unwrap(), "aeiou-order 2 gpu 3\n5\n10 ENOENT\n20\n30\n");
        let mut r = Reader::open(&d, "gpu", 3).unwrap();
        assert_eq!((0..3).map(|_| r.next().unwrap()).collect::<Vec<_>>(), [5.into(), Fed { delta: 10, answer: Some(Arc::from("ENOENT")) }, 20.into()]);
        assert!(format!("{:#}", r.finish().unwrap_err()).contains("the log goes on past the walk's 3 ops"));
        let mut r = Reader::open(&d, "gpu", 3).unwrap();
        assert_eq!((0..4).map(|_| r.next().unwrap().delta).collect::<Vec<_>>(), [5, 10, 20, 30]);
        r.finish().unwrap();
        let e = format!("{:#}", r.next().unwrap_err());
        assert!(e.contains("the log ends after 4 ops"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A log with an op never fed is not whole; another instance's file, or one that is no
    /// log, is refused; so is a line that is no number.
    #[test]
    fn a_log_not_whole_or_not_this_instances_is_refused() {
        let d = dir("refused");
        let mut w = Writer::create(&d, "gpu", 0).unwrap();
        w.put(1, 7.into()).unwrap();
        let e = format!("{:#}", w.finish(2).unwrap_err());
        assert!(e.contains("0 of 2 fed ops are in the log, and 1 wait behind one never fed"), "{e}");
        let mut w = Writer::create(&d, "gpu", 0).unwrap();
        w.put(0, 7.into()).unwrap();
        assert!(w.finish(2).is_err());
        // no log is an instance's that fed no op, and no other's
        let mut r = Reader::open(&d, "gpu", 1).unwrap();
        r.finish().unwrap();
        let e = format!("{:#}", r.next().unwrap_err());
        assert!(e.contains("gpu.1.order: not there, and the walk has an op"), "{e}");
        assert!(format!("{:#}", Reader::open(&d.join("none"), "gpu", 1).err().unwrap()).contains("gpu.1.order"));
        std::fs::write(path(&d, "gpu", 1), "something else\n").unwrap();
        assert!(format!("{:#}", Reader::open(&d, "gpu", 1).err().unwrap()).contains("not the order log of `gpu` instance 1"));
        std::fs::write(path(&d, "gpu", 1), "aeiou-order 2 gpu 1\nx\n1 enoent\n1 ENOENT x\n").unwrap();
        let mut r = Reader::open(&d, "gpu", 1).unwrap();
        for (line, text) in [(2, "x"), (3, "1 enoent"), (4, "1 ENOENT x")] {
            assert!(format!("{:#}", r.next().unwrap_err()).contains(&format!("line {line}: `{text}` is not a number and an error's name")));
        }
        // a log of version 1, which has no answers, is not one this reader takes
        std::fs::write(path(&d, "gpu", 1), "aeiou-order 1 gpu 1\n5\n").unwrap();
        assert!(format!("{:#}", Reader::open(&d, "gpu", 1).err().unwrap()).contains("not the order log of `gpu` instance 1"));
        let file = d.join("a-file");
        std::fs::write(&file, "x").unwrap();
        assert!(format!("{:#}", Writer::create(&file.join("under"), "gpu", 0).err().unwrap()).contains("the order log"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A stopped run's log ends with the paths of the ops it lacks, those that completed behind one
    /// in flight and those in flight; one cut anywhere in them does not say so.
    #[test]
    fn a_stopped_log_names_what_it_lacks() {
        let d = dir("stopped");
        let p = |s: &str| Some((Arc::from(s), None));
        let mut w = Writer::create(&d, "gpu", 0).unwrap();
        w.put_op(0, 5.into(), p("kv/logged")).unwrap();
        w.put_op(2, 6.into(), p("kv/b \"q\"")).unwrap();
        w.stop([(Arc::from("kv/a"), Some(Arc::from("kv/c")))].into_iter()).unwrap();
        let text = std::fs::read_to_string(path(&d, "gpu", 0)).unwrap();
        assert_eq!(text, "aeiou-order 2 gpu 0\n5\nstopped 3\n\"kv/a\"\n\"kv/b \\\"q\\\"\"\n\"kv/c\"\n");
        let read = || {
            let mut r = Reader::open(&d, "gpu", 0).unwrap();
            assert_eq!(r.next().unwrap(), 5.into());
            (format!("{:#}", r.next().unwrap_err()), r.stopped())
        };
        let (e, paths) = read();
        assert!(e.contains("the log ends after 1 ops"), "{e}");
        assert_eq!(paths, Some(vec!["kv/a".to_string(), "kv/b \"q\"".into(), "kv/c".into()]));
        for cut in [7, 20, 21, text.len() - 28] {
            std::fs::write(path(&d, "gpu", 0), &text[..text.len() - cut]).unwrap();
            assert_eq!(read().1, None, "{:?}", &text[..text.len() - cut]);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The first op a feed is given may be one whose answer is recorded, before anything has
    /// made `order/` (GitHub issue 2: the run ended with ENOENT on its own answers file).
    #[test]
    fn an_answer_recorded_first_makes_the_directory() {
        let d = dir("answer_first").join("run/order");
        assert!(!d.exists());
        let mut g = crate::gate::Recorder::new(&d, "node", 0, Default::default());
        g.put(&crate::gate::Answer { name: 7, kind: 0, present: true, kept: Default::default(), issued: 1, done: 2 }).unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(g.finish().unwrap(), Some(crate::gate::path(&d, "node", 0)));
        assert!(crate::gate::path(&d, "node", 0).exists());
    }
}

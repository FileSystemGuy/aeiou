//! The planner of a timeline's run (`DESIGN_REVIEW.md` §3.99, the note "The run side of
//! timelines", step 2; brief item 72 (7)): the walk `dry-run` makes (`Vm::next` through
//! `tl_step`), each op turned into an owned **record**: its number in planned order, its
//! **executor lane**, its planned time, the op, and the **edges** it waits on. An executor
//! (step 3) holds the records a horizon of planned time ahead of the wall clock and issues a
//! lane's ops one at a time at `max(plan + L, the previous completion, its edges)`.
//!
//! An executor lane (`vm::TlAt::exec`) is a lane of the timeline's body (the root and each
//! sub-actor of a `parallel`), a worker lane (a `workers` declaration's lane, submission i on
//! lane i mod `lanes`), or an eviction lane (a tier's, victim i of a batch on lane i mod `lanes`,
//! the same lanes batch after batch); ops outside a timeline have one lane of their own. Lanes are
//! numbered in the order their first event is planned.
//!
//! Edges are the `trace` node's **path order** (`trace.rs`, `runner/REFERENCE.md` §13) across the
//! executor lanes, in planned order: a changing op (a creating or truncating open, a write, a
//! truncate, an allocate, a sync or close of a writable open, a rename, an unlink, a mkdir, a
//! rmdir) waits for every earlier op on its path, and a reading op (any other) for every earlier
//! changing op on it; reads never wait for reads. Since an executor lane issues its ops one after
//! another and a changing op issues only once the path's earlier ops have completed, an op's
//! edges name only the path's last change and, for a change, each other lane's latest read since:
//! never an op of its own lane, which completes first anyway. A path's entry is kept until the
//! executor says what it names has completed (`retire`), so memory follows the paths in flight.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{bail, Result};

use crate::eval::Model;
use crate::trace::OwnedCtx;
use crate::vm::{Control, Event, Notes, Op, OpCtx, OpKind, TlAt, TlNote, Vm};

/// The executor lane of ops outside a timeline.
const LINE: (u8, i64, i64) = (u8::MAX, 0, 0);

/// One op as planned, owned.
#[derive(Debug, Clone)]
pub struct Record {
    /// Its place in planned order, from 0.
    pub seq: u64,
    /// Its executor lane.
    pub lane: usize,
    /// Its planned time, ns from the timeline's start (outside a timeline, 0).
    pub plan: i64,
    /// Issued outside a timeline.
    pub outside: bool,
    /// An op of a timeline whose order follows the run (contract 0.30): its completion is fed
    /// to the plan (`Plan::feed`), its planned time holds what the run did before it, and its
    /// lane carries no lag.
    pub fed: bool,
    pub kind: OpKind,
    pub path: Arc<str>,
    pub path2: Option<Arc<str>>,
    pub offset: i64,
    pub len: i64,
    pub bytes: i64,
    pub aux: u64,
    pub expect: Vec<String>,
    pub positioned: bool,
    pub seed: u64,
    pub capped: bool,
    /// A write's declared content (contract 0.41).
    pub content: Option<Arc<[u8]>>,
    pub ctx: OwnedCtx,
    /// The records (by `seq`) it waits for, ascending.
    pub edges: Vec<u64>,
}

impl Record {
    pub fn op(&self) -> Op<'_> {
        Op { kind: self.kind, path: &self.path, path2: self.path2.as_deref(), offset: self.offset, len: self.len, bytes: self.bytes, aux: self.aux, expect: &self.expect, positioned: self.positioned, seed: self.seed, capped: self.capped, content: self.content.as_ref() }
    }

    pub fn ctx(&self) -> OpCtx<'_> {
        self.ctx.ctx(&self.ctx.indices)
    }
}

/// What the planner gives, in planned order. Lanes are executor lanes; a lane event comes
/// before every op of the lanes it names that it orders.
#[derive(Debug, Clone)]
pub enum Planned {
    Op(Record),
    /// A `compute` of `ns` on `lane`, starting at planned time `plan`.
    Compute { lane: usize, plan: i64, ns: i64 },
    /// `parent` forked `kids` at `plan`: they start no earlier than the parent reaches this
    /// point, with its L; a joined parent goes on once they have ended.
    Fork { parent: usize, kids: Vec<usize>, join: bool, plan: i64 },
    /// `parent` submitted a body to worker lane `worker` (of the timeline's workers `workers`,
    /// `staging` bytes): its ops start no earlier than the parent reaches this point.
    /// With `join` (contract 0.26) the span `parent` is in waits for the body.
    Submit { parent: usize, worker: usize, workers: usize, name: Arc<str>, staging: i64, join: bool, plan: i64 },
    /// A submitted body's end on its worker lane, after its ops; `parent`: the lane whose span
    /// waits for it.
    BodyEnd { parent: Option<usize>, worker: usize, plan: i64 },
    /// An eviction batch on `lanes` at `plan`, started by a store of `parent` or at a tick.
    Evict { parent: Option<usize>, lanes: Vec<usize>, plan: i64 },
    /// A lane of the timeline's body ended at `plan`.
    End { lane: usize, plan: i64 },
    /// `lane` entered span `name` at `plan`, its reads drawing on the staging of workers
    /// `staging` (index, name, bytes; contract 0.21), or left the span it entered last.
    /// `judged` (contract 0.37): it counts toward its measure's results.
    /// `key`: a keyed measured group's key and close (contract 0.39).
    SpanBegin { lane: usize, name: Arc<str>, staging: Option<(usize, Arc<str>, i64)>, plan: i64, judged: bool, key: Option<(i64, bool)> },
    /// `demand`: the span's D on its lane's demand clock (P7 (h)).
    SpanEnd { lane: usize, plan: i64, demand: i64 },
}

/// A path's ops not yet retired: its last change and each lane's latest read since.
#[derive(Default)]
struct PathState {
    change: Option<(usize, u64)>,
    reads: Vec<(usize, u64)>,
}

/// The planner's tables: executor lanes, the paths in flight, and which opens are writable.
#[derive(Default)]
pub struct Planner {
    seq: u64,
    lanes: HashMap<(u8, i64, i64), usize>,
    paths: HashMap<Arc<str>, PathState>,
    /// The writability of the latest open of a path on an executor lane, and on any lane.
    open_lane: HashMap<(usize, Arc<str>), bool>,
    open_any: HashMap<Arc<str>, bool>,
}

const O_WRONLY: u64 = 1 << 1;
const O_RDWR: u64 = 1 << 2;
const O_CREAT: u64 = 1 << 3;
const O_TRUNC: u64 = 1 << 4;

impl Planner {
    /// The executor lane of key `exec`, numbered when first seen.
    pub fn lane(&mut self, exec: (u8, i64, i64)) -> usize {
        let n = self.lanes.len();
        *self.lanes.entry(exec).or_insert(n)
    }

    /// The record of `op`, issued from `at` (`None`: outside a timeline), with its edges.
    pub fn record(&mut self, at: Option<TlAt>, op: &Op, ctx: &OpCtx) -> Record {
        let (exec, plan) = at.map_or((LINE, 0), |a| (a.exec, a.plan));
        let lane = self.lane(exec);
        let seq = self.seq;
        self.seq += 1;
        let path: Arc<str> = Arc::from(op.path);
        let path2: Option<Arc<str>> = op.path2.map(Arc::from);
        let changes = self.changes(lane, op, &path);
        let mut edges = self.touch(lane, seq, &path, changes);
        if let Some(p2) = &path2 {
            edges.extend(self.touch(lane, seq, p2, true));
            edges.sort_unstable();
            edges.dedup();
        }
        Record {
            seq,
            lane,
            plan,
            outside: at.is_none(),
            fed: at.is_some_and(|a| a.fed),
            kind: op.kind,
            path,
            path2,
            offset: op.offset,
            len: op.len,
            bytes: op.bytes,
            aux: op.aux,
            expect: op.expect.to_vec(),
            positioned: op.positioned,
            seed: op.seed,
            capped: op.capped,
            content: op.content.cloned(),
            ctx: OwnedCtx::of(ctx),
            edges,
        }
    }

    /// Whether `op` changes its path (the module doc), keeping the opens' writability.
    fn changes(&mut self, lane: usize, op: &Op, path: &Arc<str>) -> bool {
        match op.kind {
            OpKind::Open => {
                let w = op.aux & (O_WRONLY | O_RDWR) != 0;
                self.open_lane.insert((lane, path.clone()), w);
                self.open_any.insert(path.clone(), w);
                op.aux & (O_CREAT | O_TRUNC) != 0
            }
            OpKind::Close | OpKind::Fsync | OpKind::Fdatasync => {
                let key = (lane, path.clone());
                let w = self.open_lane.get(&key).or_else(|| self.open_any.get(path)).copied().unwrap_or(false);
                if op.kind == OpKind::Close {
                    self.open_lane.remove(&key);
                }
                w
            }
            OpKind::Write | OpKind::Ftruncate | OpKind::Fallocate | OpKind::Unlink | OpKind::Truncate | OpKind::Mkdir | OpKind::Rmdir | OpKind::Rename => true,
            OpKind::Read | OpKind::Lseek | OpKind::Fstat | OpKind::Readdir | OpKind::Ioctl | OpKind::Fadvise | OpKind::Stat | OpKind::Access => false,
        }
    }

    /// Path order for one path: what an op of `lane` waits for, and the path's entry after it.
    fn touch(&mut self, lane: usize, seq: u64, path: &Arc<str>, changes: bool) -> Vec<u64> {
        let st = self.paths.entry(path.clone()).or_default();
        let mut edges: Vec<u64> = Vec::new();
        if let Some((l, s)) = st.change {
            if l != lane {
                edges.push(s);
            }
        }
        if changes {
            edges.extend(st.reads.iter().filter(|(l, _)| *l != lane).map(|(_, s)| *s));
            st.change = Some((lane, seq));
            st.reads.clear();
        } else {
            match st.reads.iter_mut().find(|(l, _)| *l == lane) {
                Some(r) => r.1 = seq,
                None => st.reads.push((lane, seq)),
            }
        }
        edges.sort_unstable();
        edges
    }

    /// Forget what has completed (`done`, by `seq`): a path's entry goes once every op it
    /// names is done, so a later op on it waits for nothing.
    pub fn retire(&mut self, done: impl Fn(u64) -> bool) {
        self.paths.retain(|_, st| {
            st.reads.retain(|(_, s)| !done(*s));
            if st.change.is_some_and(|(_, s)| done(s)) {
                st.change = None;
            }
            st.change.is_some() || !st.reads.is_empty()
        });
        self.open_any.retain(|p, _| self.paths.contains_key(p));
    }

    /// The paths with ops not yet retired.
    pub fn paths(&self) -> usize {
        self.paths.len()
    }
}

/// An actor instance's plan: its walk, each op a record. A fork outside a timeline is walked
/// inline, as the dry run walks it; a `trace` node and the controls that wait across actors
/// (`barrier`, `put`, `take`, `channel`) are not planned.
pub struct Plan<'m, 'a> {
    vm: Vm<'m, 'a>,
    planner: Planner,
    /// Lane events and the event after them, not yet given.
    ahead: std::collections::VecDeque<Planned>,
    notes: Notes,
    /// The fed ops in the run, by `seq`: the lane of the timeline each is of, its planned
    /// time, and its place among the fed ops in planned order.
    flight: HashMap<u64, (usize, i64, u64)>,
    /// The fed ops planned so far.
    fed: u64,
    /// The walk has ended: `next` gave `None` and waits for nothing.
    ended: bool,
    /// The names the history leaves alive at time zero (`gate::name_of`), which the gate after
    /// the run takes as made before it (a state's files, brief item 59): 8 bytes a name.
    alive: std::collections::HashSet<u64>,
}

impl<'m, 'a: 'm> Plan<'m, 'a> {
    pub fn new(model: &'m Model<'a>, template: &'a str, actor: i64, count: i64) -> Plan<'m, 'a> {
        let body = &model.ast.actors[template].body;
        let mut vm = Vm::new(model, template, actor, count);
        let notes = Notes::default();
        vm.note_lanes(notes.clone());
        vm.start(body);
        Plan { vm, planner: Planner::default(), ahead: Default::default(), notes, flight: HashMap::new(), fed: 0, ended: false, alive: Default::default() }
    }

    /// The run feeds the timelines of `order: "run"` (`Vm::order_from_run`): `next` gives
    /// `None` while the walk waits (`waiting`), and `feed` takes each such op's completion.
    pub fn order_from_run(&mut self) {
        self.vm.order_from_run()
    }

    /// A run's log feeds them (`Vm::order_from_log`).
    pub fn order_from_log(&mut self, next: crate::vm::OrderLog) {
        self.vm.order_from_log(next)
    }

    /// See `Vm::set_bound`.
    pub fn set_bound(&mut self, now: i64) {
        self.vm.set_bound(now)
    }

    /// After `next` gave `None`: what the walk waits for (`Vm::waiting`), `None` when it ended.
    pub fn waiting(&self) -> Option<Option<i64>> {
        self.vm.waiting()
    }

    /// Record `seq`, a fed op, completed at `at` (ns from the timeline's start) answering
    /// `answer` (contract 0.34): the clock its lane has for it.
    pub fn feed(&mut self, seq: u64, at: i64, answer: Option<&str>) -> Result<i64> {
        let Some((lane, ..)) = self.flight.remove(&seq) else { bail!("op {seq} fed, which is not a fed op in the run") };
        self.vm.feed(lane, at, answer)
    }

    /// Record `seq` completed at `at`: when it is a fed op its lane is fed, and its place among
    /// the fed ops in planned order and the log's number for it, the clock fed less its
    /// planned time, are given; `None` for any other op.
    pub fn completed(&mut self, seq: u64, at: i64, answer: Option<&str>) -> Result<Option<(u64, i64)>> {
        let Some((lane, plan, ord)) = self.flight.remove(&seq) else { return Ok(None) };
        Ok(Some((ord, self.vm.feed(lane, at, answer)? - plan)))
    }

    /// The fed ops planned so far: what a whole log holds when the walk has ended.
    pub fn fed(&self) -> u64 {
        self.fed
    }

    /// The next planned event, `None` once the walk has ended.
    pub fn next(&mut self) -> Result<Option<Planned>> {
        if let Some(p) = self.ahead.pop_front() {
            return Ok(Some(p));
        }
        let ev = self.step()?;
        self.ahead.extend(ev);
        let p = self.ahead.pop_front();
        self.ended = p.is_none() && self.vm.waiting().is_none();
        Ok(p)
    }

    /// `next`, no lane of a timeline of run order stepped past `now` (`Vm::set_bound`): `None`
    /// is the walk's end when `ended`, and otherwise a wait (`waiting`).
    pub fn pull(&mut self, now: i64) -> Result<Option<Planned>> {
        self.vm.set_bound(now);
        self.next()
    }

    /// See `Vm::take_tally`.
    pub fn take_tally(&mut self) -> crate::vm::Tally {
        self.vm.take_tally()
    }

    /// See `Vm::demand`.
    pub fn demand(&self) -> (u64, u64) {
        self.vm.demand()
    }

    /// The walk has ended: the last `next` gave `None` and it waits for nothing.
    pub fn ended(&self) -> bool {
        self.ended
    }

    fn note(p: &mut Planner, n: TlNote) -> Planned {
        // what the history did before time zero was done in memory: a lane it started, a body,
        // a batch, or a span it began is at zero for the executor, so no lane starts late
        let n = match n {
            TlNote::Fork { parent, kids, join, plan } => TlNote::Fork { parent, kids, join, plan: plan.max(0) },
            TlNote::Submit { parent, worker, workers, name, staging, join, plan } => TlNote::Submit { parent, worker, workers, name, staging, join, plan: plan.max(0) },
            TlNote::BodyEnd { parent, worker, plan } => TlNote::BodyEnd { parent, worker, plan: plan.max(0) },
            TlNote::Evict { parent, lanes, plan } => TlNote::Evict { parent, lanes, plan: plan.max(0) },
            TlNote::End { lane, plan } => TlNote::End { lane, plan: plan.max(0) },
            TlNote::SpanBegin { lane, name, staging, plan, judged, key } => TlNote::SpanBegin { lane, name, staging, plan: plan.max(0), judged, key },
            TlNote::SpanEnd { lane, plan, demand } => TlNote::SpanEnd { lane, plan: plan.max(0), demand },
        };
        match n {
            // a parent numbered before the lanes it starts
            TlNote::Fork { parent, kids, join, plan } => {
                let parent = p.lane(parent);
                Planned::Fork { parent, kids: kids.into_iter().map(|k| p.lane(k)).collect(), join, plan }
            }
            TlNote::Submit { parent, worker, workers, name, staging, join, plan } => {
                let parent = p.lane(parent);
                Planned::Submit { parent, worker: p.lane(worker), workers, name, staging, join, plan }
            }
            TlNote::BodyEnd { parent, worker, plan } => Planned::BodyEnd { parent: parent.map(|x| p.lane(x)), worker: p.lane(worker), plan },
            TlNote::Evict { parent, lanes, plan } => {
                let parent = parent.map(|x| p.lane(x));
                Planned::Evict { parent, lanes: lanes.into_iter().map(|k| p.lane(k)).collect(), plan }
            }
            TlNote::End { lane, plan } => Planned::End { lane: p.lane(lane), plan },
            TlNote::SpanBegin { lane, name, staging, plan, judged, key } => Planned::SpanBegin { lane: p.lane(lane), name, staging, plan, judged, key },
            TlNote::SpanEnd { lane, plan, demand } => Planned::SpanEnd { lane: p.lane(lane), plan, demand },
        }
    }

    fn step(&mut self) -> Result<Option<Planned>> {
        loop {
            let (ev, at) = match self.vm.next_at()? {
                Some((ev, at)) => (Some(ev), at),
                None => (None, None),
            };
            // the walk's notes so far go before the event, numbering the lanes they name first
            {
                let notes = std::mem::take(&mut *self.notes.lock().unwrap());
                for n in notes {
                    let p = Self::note(&mut self.planner, n);
                    self.ahead.push_back(p);
                }
            }
            return Ok(Some(match ev {
                None => return Ok(None),
                // the history's ops, planned before zero, are done in memory and never issued
                // (contract 0.37; a run of one since stage 5), so neither recorded nor given
                Some(Event::Op(op, _)) if at.is_some_and(|a| a.plan < 0) => {
                    Self::alive_at_zero(&mut self.alive, &op);
                    continue;
                }
                // a compute of the history: begun before zero and ended by it
                Some(Event::Control(Control::Compute { ns }, _)) if at.is_some_and(|a| a.plan <= 0 && a.plan - ns < 0) => continue,
                Some(Event::Op(op, ctx)) => {
                    let r = self.planner.record(at, &op, &ctx);
                    if let Some(a) = at.filter(|a| a.fed) {
                        self.flight.insert(r.seq, (a.lane, a.plan, self.fed));
                        self.fed += 1;
                    }
                    Planned::Op(r)
                }
                Some(Event::Control(Control::Compute { ns }, _)) => {
                    let (exec, plan) = at.map_or((LINE, 0), |a| (a.exec, a.plan - ns));
                    Planned::Compute { lane: self.planner.lane(exec), plan, ns }
                }
                Some(Event::Control(c, _)) => bail!("a `{}` is not planned: a planned run is one actor's timeline", control_name(&c)),
                Some(Event::Trace(..)) => bail!("a `trace` node is not planned: it runs as the trace's own lanes"),
                Some(Event::Span(_)) => bail!("a `span` outside the timeline of an actor that has one is not measured: a planned run is one actor's timeline"),
                Some(Event::Fork(_)) => {
                    self.vm.inline_fork();
                    continue;
                }
            }));
        }
    }

    /// A history op's change of a name: made (a create, a `mkdir`, a rename's destination) or
    /// removed.
    fn alive_at_zero(alive: &mut std::collections::HashSet<u64>, op: &Op) {
        use crate::gate::name_of;
        match op.kind {
            OpKind::Open if crate::backend::open_flags(op.aux) & libc::O_CREAT != 0 => {
                alive.insert(name_of(op.path));
            }
            OpKind::Mkdir => {
                alive.insert(name_of(op.path));
            }
            OpKind::Unlink | OpKind::Rmdir => {
                alive.remove(&name_of(op.path));
            }
            OpKind::Rename => {
                if alive.remove(&name_of(op.path)) {
                    alive.insert(name_of(op.path2.unwrap_or_default()));
                }
            }
            _ => {}
        }
    }

    /// The names the history left alive at time zero, each once.
    pub fn alive(&self) -> impl Iterator<Item = u64> + '_ {
        self.alive.iter().copied()
    }

    /// See `Planner::retire`.
    pub fn retire(&mut self, done: impl Fn(u64) -> bool) {
        self.planner.retire(done)
    }

    pub fn paths(&self) -> usize {
        self.planner.paths()
    }
}

fn control_name(c: &Control) -> &'static str {
    match c {
        Control::Barrier { .. } => "barrier",
        Control::Put { .. } => "put",
        Control::Take { .. } => "take",
        Control::Channel { .. } => "channel",
        Control::Compute { .. } => "compute",
        Control::Hook { .. } => "hook",
        Control::Emit { .. } => "emit",
    }
}

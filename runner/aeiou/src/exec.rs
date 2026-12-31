//! The executor of a timeline's run (`DESIGN_REVIEW.md` §3.99, the note "The run side of
//! timelines", step 3; brief item 72 (7)): the planner's records (`plan.rs`), issued lane by
//! lane, one op in flight a lane, each at `ready = max(plan + L, the lane's previous completion,
//! its edges' completions)`, after which `L := ready − plan`: L, the lane's lag behind its plan,
//! never shrinks.
//!
//! The planner's lane events order lanes beyond path order. A fork starts its sub-lanes once the
//! parent reaches it (its `max(plan + L, previous completion)`), with the parent's L; a joined
//! parent then goes on at `max(plan + L, its sub-lanes' last completions)`. A submission starts
//! its body on its worker lane, and an eviction batch a store started its victims on their
//! eviction lanes, no earlier than the submitting or storing lane reaches it; worker and
//! eviction lanes are queues that go on from batch to batch: an op there issues at `max(plan,
//! the lane's previous completion, its gate, its edges)`, so a batch past its tick delays the
//! next by its overage and no more, and its L is reported, never carried (carried, the ops of
//! one batch, issued back to back, would add their times to every later batch's). The bytes a submission writes
//! are staged from when it is submitted until each write completes: past the workers'
//! `staging`, a would-be drop (a gate failure: the plan never drops a submitted store).
//! A body submitted with `join` (contract 0.26) is waited for by the span it was submitted in:
//! the span's end is a join of those bodies and no other's (spans nest), as a joined fork's is of
//! its sub-lanes, so its D and its lane's L hold their wait, and the body's reads draw on the staging the span names.
//! A worker lane's bodies arrive one after another, each ended by the planner's mark, and each
//! queues behind its own submission's gate alone.
//!
//! `Exec` is the core, a state machine over a clock it is given (ns from the run's start, the
//! timeline's planned 0): `push` the planner's events in planned order, `poll` for the records
//! to issue now, `complete` each when it completes, `next_wake` for when to poll again.
//! `simulate` drives it on a simulated clock and storage (the tests, and what-if); the event
//! loops drive it on the wall clock.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use anyhow::Result;

use crate::plan::{Plan, Planned, Record};
use crate::vm::OpKind;

/// A lane event's place in a lane's queue.
enum Item {
    Op(Record),
    /// The lane reaches a fork, submission, or eviction batch of planned time `plan`: gate `gate`
    /// opens for the lanes it starts.
    Spawn { gate: usize, plan: i64 },
    /// The lanes started at gate `gate` begin no earlier than it opens; a sub-lane of a fork
    /// (`fresh`) takes its parent's L; a submission's (`workers`) stages its writes.
    /// A joined submission's reads draw on its span's staging, `loads`, and its end is told to
    /// that span, `join` (`Lane::span_joins`).
    Gate { gate: usize, plan: i64, fresh: bool, workers: Option<usize>, loads: Option<usize>, join: Option<u64> },
    /// A joined parent goes on once the `kids` sub-lanes of its fork have ended, at its plan the
    /// latest of their planned ends. A parent's forks are joined one at a time: the next fork
    /// is behind this join in its queue, so its sub-lanes end after it.
    Join { plan: i64, kids: usize },
    /// A span's end waits for the `n` bodies span `span` submitted with `join`, its own alone:
    /// one an enclosing span submitted, still running or ended, is that span's to wait for.
    JoinBodies { plan: i64, span: u64, n: usize },
    End { plan: i64 },
    /// The lane enters span `name` (planned at `plan`), its reads drawing on the staging of
    /// workers `staging`, or leaves the one it entered last.
    SpanBegin { name: Arc<str>, staging: Option<usize>, plan: i64, judged: bool, key: Option<(i64, bool)> },
    /// A span's end at its planned instant: past its last op when a `compute` ends it
    /// (contract 0.36); `demand` its D on the demand clock, -1 outside a timeline.
    SpanEnd { plan: i64, demand: i64 },
    /// A worker lane: the body lane `parent` submitted with `join` in its span `span` ends here
    /// (contract 0.26); that span counts it done at the lane's previous completion. `gate` is the
    /// body's submission's.
    Joined { parent: usize, span: u64, gate: Option<usize> },
}

impl Item {
    /// Its planned time; `None` for a mark that has none.
    fn plan(&self) -> Option<i64> {
        match self {
            Item::Op(r) => Some(r.plan),
            Item::Spawn { plan, .. } | Item::Gate { plan, .. } | Item::Join { plan, .. } | Item::JoinBodies { plan, .. } | Item::End { plan } | Item::SpanBegin { plan, .. } | Item::SpanEnd { plan, .. } => Some(*plan),
            Item::Joined { .. } => None,
        }
    }
}

/// A span a lane is in: its name, planned start, launch, the workers whose staging its reads
/// draw on, whether it is judged (contract 0.37), and the host's lateness on its lane's ops so
/// far.
struct OpenSpan {
    name: Arc<str>,
    plan: i64,
    launch: i64,
    staging: Option<usize>,
    judged: bool,
    late: i64,
    /// The host's time in its waits for bodies it submitted with `join` (`Exec::waits`), once it
    /// has waited for one.
    waited: Option<i64>,
    /// A keyed measured group's key and close (contract 0.39).
    key: Option<(i64, bool)>,
}

#[derive(Default)]
struct Lane {
    q: VecDeque<Item>,
    /// Its lag behind its plan, ns.
    l: i64,
    /// The op in flight.
    busy: Option<u64>,
    /// Its previous completion, or the time a gate let it start.
    last: i64,
    /// The latest completion of an edge it waited for.
    edge_t: i64,
    /// Sub-lanes of a joined fork that have ended, their latest completion, and their latest
    /// planned end, since the last join.
    kids_done: usize,
    kids_end: i64,
    kids_plan: i64,
    parent: Option<usize>,
    /// A worker lane: its workers, whose staging its writes draw on.
    workers: Option<usize>,
    /// A worker or eviction lane: a queue, its L reported, not carried.
    queue: bool,
    /// Gates in its queue not yet passed.
    gates_queued: usize,
    timer: Option<i64>,
    ended: bool,
    /// The spans it is in, innermost last.
    spans: Vec<OpenSpan>,
    /// A keyed measured group's instances so far, one instance (contract 0.39), by measure and
    /// key: the first's planned start, its launch, and whether it is judged, and the lateness
    /// and the host's time in their waits summed over the instances ended.
    keyed: HashMap<(Arc<str>, i64), (i64, i64, bool, i64, Option<i64>)>,
    /// It has issued an op.
    issued: bool,
    /// The stagings of the spans pushed to it and not ended, and the bodies the innermost has
    /// submitted with `join` (contract 0.26): its end waits for them.
    span_stagings: Vec<Option<usize>>,
    /// For each span pushed and not ended, innermost last, its number on the lane and the bodies
    /// it submitted with `join` (contract 0.36: measured groups nest, each waiting for its own);
    /// and the spans pushed so far.
    span_joins: Vec<(u64, usize)>,
    spans_pushed: u64,
    /// For each span with such bodies ended and not yet waited for: its number, how many have
    /// ended, the latest completion among them, and the host's time in the wait for that one.
    bodies_ended: Vec<(u64, usize, i64, i64)>,
    /// A worker lane: the host's lateness on its ops so far, summed, and the submissions with
    /// `join` made while its op in flight was not yet done, each its gate and time (`Exec::waits`).
    host: i64,
    made_during: Vec<(usize, i64)>,
    /// A worker lane: the staging the reads of the body at its head draw on, its span's.
    load_staging: Option<usize>,
    /// A worker lane: the gates of the submissions whose bodies have not begun to arrive, in
    /// the order submitted, and whether the body arriving has its gate. A body's gate goes into
    /// the queue just before its first op (or its end): the planner gives a lane's bodies one
    /// after another, each whole, but notes every submission of an instant before any of them,
    /// and a gate queued when submitted would hold an earlier body's ops behind a later
    /// submission, which the submitting lane may reach only after waiting for those ops.
    gates_pending: VecDeque<Item>,
    body_open: bool,
    /// The span the body arriving was submitted in with `join`.
    body_join: Option<u64>,
    /// The gate of the body arriving, and the workers whose staging its writes draw on.
    body_gate: Option<(usize, usize)>,
    /// An eviction lane: its batches by planned start, not yet past; an op pushed belongs to the
    /// latest planned at or before it (the planner may push a batch before the previous one's ops).
    batches: VecDeque<(i64, usize)>,
}

impl Lane {
    /// Its lag is at least `by` from here on; never in a timeline of run order, whose planned
    /// times hold what the run did before them (2026-12-29, RC2: a group's wait for its bodies
    /// was counted again in what its lane did next).
    fn lag(&mut self, fed: bool, by: i64) {
        if !fed {
            self.l = self.l.max(by);
        }
    }
}

/// An eviction batch (brief item 72 (7), the smoke run of 2026-11-14): its planned start, when it
/// started (its tick, or the storing lane reaching it), its ops not yet completed, its last
/// completion, and the next batch's planned start on the same lanes once pushed. Its duration
/// is its last completion less its start; past the next batch's planned start, its overage.
struct Batch {
    plan: i64,
    open: Option<i64>,
    left: usize,
    end: i64,
    next_plan: Option<i64>,
    done: bool,
}

/// The workers' staging: bytes submitted and not yet written, and the bytes of the loads in
/// flight that draw on it (a span naming it, contract 0.21); its peak, and the would-be drops.
#[derive(Debug, Default, Clone)]
pub struct Staging {
    /// The workers' name.
    pub name: String,
    pub capacity: i64,
    pub held: i64,
    pub peak: i64,
    /// (time, bytes held) each time a submission or a load took it past its capacity.
    pub drops: Vec<(i64, i64)>,
    /// Its backlog: writes submitted and not yet written, and their bytes; and the most of each.
    pub queued: i64,
    pub queued_bytes: i64,
    pub queued_peak: i64,
    pub queued_bytes_peak: i64,
}

/// What the run measured of the executor (step 5 reports it).
#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub issued: u64,
    /// Each lane's L at the end, ns, by executor lane.
    pub lag: Vec<i64>,
    /// Ops whose edges made them later than their lane alone would have been, and by how much.
    pub edge_waits: u64,
    pub edge_wait_ns: i64,
    /// Ops handed over later than their `ready` (`lateness`), and the latest.
    pub late: u64,
    pub late_max_ns: i64,
    pub staging: Vec<Staging>,
    /// The most paths the planner held (`Plan::paths`), sampled as it retires them.
    pub paths_peak: usize,
    /// Each judged span's (planned start, D, the host's lateness summed over its lane's ops, D
    /// on the demand clock) by name, ns, in the order they ended.
    pub spans: BTreeMap<Arc<str>, Vec<(i64, i64, i64, i64)>>,
    /// For each judged span that waited for bodies it submitted with `join`, by name: the host's
    /// time in those waits, ns, summed (brief item 102). Of a wait it is the host's lateness, as a
    /// group's own ops' is counted, on every op of the worker lane whose body ended last, what the
    /// body queued behind included, from its submission to its end. Reported, never judged.
    pub waited: BTreeMap<Arc<str>, Vec<i64>>,
    /// The final L of each lane of the timeline's body that issued an op (a session's; worker
    /// and eviction lanes' L is reported, never carried, so not here).
    pub body_lag: Vec<i64>,
    /// In a timeline of run order, those lanes, which have no L: their number, `body_lag` empty.
    pub unlagged: u64,
    /// Each op's lateness, when `poll` handed it to the driver less its `ready`: the host's, not
    /// the system under test's (`DESIGN_REVIEW.md` §3.99 point 7; a run is invalid past a p99 of
    /// `LATENESS_P99_MAX_NS`). What the driver does before the op's latency starts, a write's
    /// bytes above all, is in its groups' lateness (`complete`) and not here.
    pub lateness: crate::run::LatHist,
    /// When a body lane's L first passed the lag ceiling: the time, the lane, and its L.
    pub ceiling: Option<(i64, usize, i64)>,
    /// The first certain failure, and whether the timeline stopped at it.
    pub certain: Option<String>,
    pub stopped: bool,
    /// With a series: its summary, and (`simulate` alone) its rows.
    pub series: Option<SeriesSummary>,
    pub rows: Vec<SeriesRow>,
    /// Each eviction batch's (planned start, duration, overage past the next batch's planned
    /// start), ns, in the order they were known.
    pub evictions: Vec<(i64, i64, i64)>,
}

/// One second of a timeline's run, of run time (by when its ops completed) or of planned time
/// (by when they were planned): what `--series` writes a line of (brief item 72 (7) step 5, the
/// user's choice of 2026-11-14). Live lanes, staging, and the planner's lead are sampled on the
/// run's clock alone; eviction batches are counted on the planned one.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SeriesRow {
    pub planned: bool,
    pub s: i64,
    pub ops: BTreeMap<&'static str, u64>,
    /// Opens that create (`O_CREAT`).
    pub creates: u64,
    pub read_bytes: i64,
    pub write_bytes: i64,
    /// Writes completed, their latency summed and largest, ns.
    pub writes: u64,
    pub write_ns: i64,
    pub write_max_ns: i64,
    pub edge_waits: u64,
    pub edge_wait_ns: i64,
    pub lateness_max_ns: i64,
    /// Eviction batches started.
    pub evictions: u64,
    /// The longest of the eviction batches planned in the second, once each has ended.
    pub eviction_max_ns: i64,
    /// Lanes live: a body lane that has issued an op and not ended, a worker or eviction lane
    /// with an op in flight or due; the most in the second.
    pub live_lanes: Option<u64>,
    /// Each workers' staging held, its most in the second.
    pub staging: BTreeMap<String, i64>,
    /// Each workers' backlog, writes submitted and not yet written and their bytes, the most of
    /// each in the second; and the eviction lanes' ops due and not completed.
    pub backlog: BTreeMap<String, (i64, i64)>,
    pub evict_queued: u64,
    /// The planner's lead over the clock, its least in the second, ns.
    pub lead_ns: Option<i64>,
}

impl SeriesRow {
    /// The row as a JSON line's object, for the instance `actor`.
    pub fn json(&self, actor: &str) -> serde_json::Value {
        let mut v = serde_json::json!({
            "clock": if self.planned { "planned" } else { "run" }, "actor": actor, "s": self.s,
            "ops": self.ops, "creates": self.creates, "read_bytes": self.read_bytes, "write_bytes": self.write_bytes,
            "writes": self.writes, "write_ns": self.write_ns, "write_max_ns": self.write_max_ns,
            "edge_waits": self.edge_waits, "edge_wait_ns": self.edge_wait_ns, "lateness_max_ns": self.lateness_max_ns,
        });
        if self.planned {
            v["evictions"] = serde_json::json!(self.evictions);
            v["eviction_max_ns"] = serde_json::json!(self.eviction_max_ns);
        } else {
            v["live_lanes"] = serde_json::json!(self.live_lanes.unwrap_or(0));
            v["staging"] = serde_json::json!(self.staging);
            let backlog: serde_json::Map<String, serde_json::Value> =
                self.backlog.iter().map(|(k, (n, b))| (k.clone(), serde_json::json!({"writes": n, "bytes": b}))).collect();
            v["backlog"] = serde_json::Value::Object(backlog);
            v["evict_queued"] = serde_json::json!(self.evict_queued);
            v["planner_lead_ns"] = serde_json::json!(self.lead_ns);
        }
        v
    }
}

/// What a series keeps between its seconds: the rows not yet complete, the issued records'
/// planned time, kind, and bytes, and the records not completed by second of planned time.
#[derive(Default)]
struct SeriesAcc {
    run: BTreeMap<i64, SeriesRow>,
    planned: BTreeMap<i64, SeriesRow>,
    info: HashMap<u64, (i64, OpKind, i64, bool)>,
    open_planned: BTreeMap<i64, usize>,
}

/// An op's entry in flight: its lane, and `(bytes held in a staging, whose, a submitted write)`.
fn held_with(l: usize, h: (i64, Option<usize>, bool)) -> (usize, i64, Option<usize>, bool) {
    (l, h.0, h.1, h.2)
}

/// The second of `ns`.
fn sec(ns: i64) -> i64 {
    ns.div_euclid(1_000_000_000)
}

impl SeriesAcc {
    fn row(&mut self, planned: bool, s: i64) -> &mut SeriesRow {
        let m = if planned { &mut self.planned } else { &mut self.run };
        m.entry(s).or_insert_with(|| SeriesRow { planned, s, ..Default::default() })
    }
}

/// A run's series, summed as it went: its seconds of run time, and their peaks.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SeriesSummary {
    pub seconds: u64,
    pub peak_read_bytes: (i64, i64),
    pub peak_write_bytes: (i64, i64),
    pub peak_ops: (i64, u64),
    pub peak_live_lanes: (i64, u64),
    /// The most writes any workers had submitted and not written, and the most eviction ops due.
    pub peak_backlog: (i64, i64),
    pub peak_evict_queued: (i64, u64),
}

/// A run's host lateness p99 past which it is invalid: 10 ms (`DESIGN_REVIEW.md` §3.99 point 7,
/// the user's choice of 2026-11-14).
pub const LATENESS_P99_MAX_NS: u64 = 10_000_000;

/// A case's constraint that is certain to fail once a window closes above it (the user's choice
/// of 2026-11-14): `result.span.SPAN.window_p99_s` (or `.max_s` when `max`) at most `limit_ns`
/// (below it when `strict`). Its `text` is the constraint's.
#[derive(Debug, Clone, PartialEq)]
pub struct Watch {
    pub span: String,
    pub max: bool,
    pub limit_ns: i64,
    pub strict: bool,
    pub text: String,
}

impl Watch {
    fn lost(&self, value: i64) -> bool {
        if self.strict {
            value >= self.limit_ns
        } else {
            value > self.limit_ns
        }
    }
}

/// What a run of a timeline is told to stop on (`--on-certain-failure`, `--lag-ceiling`, and the
/// watches from a case's constraints).
#[derive(Debug, Clone, Default)]
pub struct TimelineOpts {
    /// Stop at the first certain failure (`--on-certain-failure stop`, the default), or go on.
    pub keep_going: bool,
    pub lag_ceiling_ns: Option<i64>,
    pub watches: Vec<Watch>,
    /// Keep a per-second series, and the file it is written to (`--series`, `rank-R.series.jsonl` in the run's directory; `simulate`
    /// keeps its rows and needs none).
    pub series: bool,
    pub series_file: Option<std::path::PathBuf>,
    /// Where a run writes the fed clocks of its timelines of run order (`order/` in the run's directory, `--results`,
    /// `order.rs`), a file an actor instance.
    pub order_log: Option<std::path::PathBuf>,
}

pub struct Exec {
    lanes: Vec<Lane>,
    /// Pushed and not completed.
    outstanding: HashSet<u64>,
    /// One past the last record pushed.
    next_seq: u64,
    /// The timeline's order is the run's: its ops are fed (`Record::fed`).
    fed: bool,
    /// In flight: lane, the bytes it holds in a staging and whose, and whether it is a submitted
    /// write (in its workers' backlog).
    flight: HashMap<u64, (usize, i64, Option<usize>, bool)>,
    /// When each op in flight could issue: its groups' lateness is counted from there (`complete`).
    ready: HashMap<u64, i64>,
    /// Writes staged at their submission, not yet issued.
    staged: HashMap<u64, i64>,
    /// The writes of the bodies whose gates have not opened, by gate, with their workers.
    gate_writes: HashMap<usize, (usize, Vec<(u64, i64)>)>,
    waiters: HashMap<u64, Vec<usize>>,
    /// The time each gate opened, and the lanes it starts.
    gates: Vec<(Option<i64>, Vec<usize>)>,
    timers: BinaryHeap<Reverse<(i64, usize)>>,
    dirty: Vec<usize>,
    /// Lanes that have ended since `take_ended`.
    ended: Vec<usize>,
    /// A body lane's L past this is a certain failure (`--lag-ceiling`).
    pub ceiling_ns: Option<i64>,
    /// A constraint is watched: D is kept by window until the window closes.
    pub watching: bool,
    /// The latest planned time pushed, and whether the planner has ended: a window is closed
    /// once it is past and its spans have ended.
    pushed_to: i64,
    /// Spans pushed and not ended, by window of planned start; D by window and span name, kept
    /// until the window closes.
    open_win: HashMap<i64, usize>,
    win_d: BTreeMap<(i64, Arc<str>), Vec<i64>>,
    /// Body lanes that have issued an op and not ended.
    live: u64,
    /// The worker and eviction lanes, live while an op is in flight or due.
    queue_lanes: Vec<usize>,
    /// Eviction batches not yet reported, the batch of each op pushed and not completed, the
    /// latest batch on each set of eviction lanes (by its first), and the batch a gate starts.
    batches: HashMap<usize, Batch>,
    batch_n: usize,
    batch_of: HashMap<u64, usize>,
    last_batch: HashMap<usize, usize>,
    gate_batch: HashMap<usize, usize>,
    /// By the gate of a submission with `join`: its worker lane, and, once made, that lane's
    /// `Lane::host` at that instant, so what the lane has more at the body's end is the host's
    /// time in the wait for it.
    waits: HashMap<usize, (usize, i64)>,
    series: Option<SeriesAcc>,
    /// The computes pushed that the clock had not reached when last looked (lane, planned start,
    /// ns), and how many are held before the next look (`unreached`).
    computes: Vec<(usize, i64, i64)>,
    computes_keep: usize,
    pub stats: Stats,
}

impl Exec {
    pub fn new() -> Self {
        Exec { lanes: Vec::new(), outstanding: HashSet::new(), next_seq: 0, fed: false, flight: HashMap::new(), ready: HashMap::new(), staged: HashMap::new(), gate_writes: HashMap::new(), waiters: HashMap::new(), gates: Vec::new(), timers: BinaryHeap::new(), dirty: Vec::new(), ended: Vec::new(), ceiling_ns: None, watching: false, pushed_to: 0, open_win: HashMap::new(), win_d: BTreeMap::new(), live: 0, queue_lanes: Vec::new(), batches: HashMap::new(), batch_n: 0, batch_of: HashMap::new(), last_batch: HashMap::new(), gate_batch: HashMap::new(), waits: HashMap::new(), series: None, computes: Vec::new(), computes_keep: 1024, stats: Stats::default() }
    }

    fn lane(&mut self, l: usize) -> &mut Lane {
        if l >= self.lanes.len() {
            self.lanes.resize_with(l + 1, Lane::default);
        }
        &mut self.lanes[l]
    }

    /// Workers `w`'s staging, named `name`, of `capacity` bytes.
    fn staging(&mut self, w: usize, name: &str, capacity: i64) {
        if self.stats.staging.len() <= w {
            self.stats.staging.resize_with(w + 1, Staging::default);
        }
        let s = &mut self.stats.staging[w];
        s.capacity = capacity;
        if s.name.is_empty() {
            s.name = name.to_string();
        }
    }

    /// Lane `l` is a worker or eviction lane: a queue.
    fn queue(&mut self, l: usize) {
        let lane = self.lane(l);
        if !lane.queue {
            lane.queue = true;
            self.queue_lanes.push(l);
        }
    }

    /// A new eviction batch planned at `plan` on `lanes`, started at `open` when known; the
    /// previous batch on the same lanes learns its successor's planned start.
    fn batch(&mut self, lanes: &[usize], plan: i64, open: Option<i64>) -> usize {
        let b = self.batch_n;
        self.batch_n += 1;
        self.batches.insert(b, Batch { plan, open, left: 0, end: open.unwrap_or(0), next_plan: None, done: false });
        for &k in lanes {
            self.queue(k);
            self.lane(k).batches.push_back((plan, b));
        }
        if let Some(&first) = lanes.first() {
            if let Some(prev) = self.last_batch.insert(first, b) {
                if let Some(p) = self.batches.get_mut(&prev) {
                    p.next_plan = Some(plan);
                }
                self.report_batch(prev, false);
            }
        }
        b
    }

    /// Report batch `b` once it has ended and its successor's planned start is known, or, at
    /// the timeline's end (`last`), once it has ended.
    fn report_batch(&mut self, b: usize, last: bool) {
        let Some(bt) = self.batches.get(&b) else { return };
        if !bt.done || (bt.next_plan.is_none() && !last) {
            return;
        }
        let bt = self.batches.remove(&b).unwrap();
        let open = bt.open.unwrap_or(bt.plan);
        self.stats.evictions.push((bt.plan, bt.end.max(open) - open, bt.next_plan.map_or(0, |n| (bt.end - n).max(0))));
    }

    /// Batch `b` has ended at `now`: its duration in its planned second's series row.
    fn batch_done(&mut self, b: usize, now: i64) {
        let Some(bt) = self.batches.get_mut(&b) else { return };
        bt.done = true;
        bt.end = bt.end.max(now);
        let (plan, d) = (bt.plan, bt.end - bt.open.unwrap_or(bt.plan));
        if let Some(row) = self.series.as_mut().and_then(|acc| acc.planned.get_mut(&sec(plan))) {
            row.eviction_max_ns = row.eviction_max_ns.max(d);
        }
        self.report_batch(b, false);
    }

    fn gate(&mut self, lanes: Vec<usize>) -> usize {
        self.gates.push((None, lanes));
        self.gates.len() - 1
    }

    /// The planner's next event, in planned order.
    pub fn push(&mut self, p: Planned) {
        self.pushed_to = self.pushed_to.max(planned_at(&p));
        if let (Some(acc), Planned::Evict { plan, .. }) = (&mut self.series, &p) {
            acc.row(true, sec(*plan)).evictions += 1;
        }
        match p {
            Planned::Op(r) => {
                let l = r.lane;
                self.outstanding.insert(r.seq);
                self.next_seq = self.next_seq.max(r.seq + 1);
                self.fed |= r.fed;
                if let Some(acc) = &mut self.series {
                    *acc.open_planned.entry(sec(r.plan)).or_default() += 1;
                }
                self.open_body(l);
                let lane = self.lane(l);
                // a submission's write is staged when its gate opens, wherever its lane is; one
                // that arrives after that (a planner pulled behind the clock), as it arrives
                let body = if r.kind == OpKind::Write { lane.body_gate } else { None };
                while lane.batches.len() > 1 && lane.batches[1].0 <= r.plan {
                    lane.batches.pop_front();
                }
                let batch = lane.batches.front().filter(|x| x.0 <= r.plan).map(|x| x.1);
                let (seq, len) = (r.seq, r.len);
                lane.q.push_back(Item::Op(r));
                if let Some(bt) = batch.and_then(|b| self.batches.get_mut(&b)) {
                    bt.left += 1;
                    self.batch_of.insert(seq, batch.unwrap());
                }
                if let Some((g, w)) = body {
                    if self.gates[g].0.is_some() {
                        self.stage(w, &[(seq, len)], None);
                    } else {
                        self.gate_writes.entry(g).or_insert_with(|| (w, Vec::new())).1.push((seq, len));
                    }
                }
                self.dirty.push(l);
            }
            Planned::Compute { lane, plan, ns } => {
                self.lane(lane);
                self.computes.push((lane, plan, ns));
            }
            Planned::Fork { parent, kids, join, plan } => {
                let g = self.gate(kids.clone());
                self.lane(parent).q.push_back(Item::Spawn { gate: g, plan });
                for &k in &kids {
                    let kid = self.lane(k);
                    kid.q.push_back(Item::Gate { gate: g, plan, fresh: true, workers: None, loads: None, join: None });
                    kid.gates_queued += 1;
                    if join {
                        kid.parent = Some(parent);
                    }
                }
                if join {
                    let n = kids.len();
                    self.lane(parent).q.push_back(Item::Join { plan, kids: n });
                }
                self.dirty.push(parent);
            }
            Planned::Submit { parent, worker, workers, name, staging, join, plan } => {
                self.staging(workers, &name, staging);
                let g = self.gate(vec![worker]);
                let p = self.lane(parent);
                p.q.push_back(Item::Spawn { gate: g, plan });
                // V36 holds that a joined submission is in a span
                let loads = if join { p.span_stagings.last().copied().flatten() } else { None };
                let span = p.span_joins.last_mut().filter(|_| join).map(|(id, n)| {
                    *n += 1;
                    *id
                });
                self.queue(worker);
                if span.is_some() {
                    self.waits.insert(g, (worker, 0));
                }
                let w = self.lane(worker);
                w.workers = Some(workers);
                w.gates_pending.push_back(Item::Gate { gate: g, plan, fresh: false, workers: Some(workers), loads, join: span });
                self.dirty.push(parent);
            }
            Planned::BodyEnd { parent, worker, .. } => {
                // a body with no op has its gate too
                self.open_body(worker);
                let w = self.lane(worker);
                w.body_open = false;
                let gate = w.body_gate.take().map(|g| g.0);
                if let (Some(parent), Some(span)) = (parent, w.body_join.take()) {
                    w.q.push_back(Item::Joined { parent, span, gate });
                }
                self.dirty.push(worker);
            }
            Planned::Evict { parent: Some(parent), lanes, plan } => {
                let g = self.gate(lanes.clone());
                let b = self.batch(&lanes, plan, None);
                self.gate_batch.insert(g, b);
                self.lane(parent).q.push_back(Item::Spawn { gate: g, plan });
                for &k in &lanes {
                    let e = self.lane(k);
                    e.q.push_back(Item::Gate { gate: g, plan, fresh: false, workers: None, loads: None, join: None });
                    e.gates_queued += 1;
                }
                self.dirty.push(parent);
            }
            Planned::Evict { parent: None, lanes, plan } => {
                // a timed batch starts at its tick
                self.batch(&lanes, plan, Some(plan));
            }
            Planned::End { lane, plan } => {
                self.lane(lane).q.push_back(Item::End { plan });
                self.dirty.push(lane);
            }
            Planned::SpanBegin { lane, name, staging, plan, judged, key } => {
                *self.open_win.entry(plan.div_euclid(WINDOW_NS)).or_default() += 1;
                if let Some((w, wname, bytes)) = &staging {
                    self.staging(*w, wname, *bytes);
                }
                let staging = staging.map(|s| s.0);
                let l = self.lane(lane);
                l.span_stagings.push(staging);
                l.span_joins.push((l.spans_pushed, 0));
                l.spans_pushed += 1;
                l.q.push_back(Item::SpanBegin { name, staging, plan, judged, key });
                self.dirty.push(lane);
            }
            Planned::SpanEnd { lane, plan, demand } => {
                let l = self.lane(lane);
                l.span_stagings.pop();
                // the bodies it submitted with `join`: the span ends, and the lane goes on, once
                // they have
                if let Some((span, n)) = l.span_joins.pop().filter(|x| x.1 > 0) {
                    l.q.push_back(Item::JoinBodies { plan, span, n });
                }
                l.q.push_back(Item::SpanEnd { plan, demand });
                self.dirty.push(lane);
            }
        }
    }

    /// A worker lane's body begins to arrive: its submission's gate goes into the queue.
    fn open_body(&mut self, l: usize) {
        let lane = self.lane(l);
        if lane.body_open {
            return;
        }
        if let Some(g) = lane.gates_pending.pop_front() {
            lane.body_open = true;
            if let Item::Gate { gate, workers: Some(w), join, .. } = &g {
                lane.body_gate = Some((*gate, *w));
                lane.body_join = *join;
            }
            lane.q.push_back(g);
            lane.gates_queued += 1;
        }
    }

    /// Stage a submission's writes (`(seq, bytes)`) on workers `w` at `at` (`None`: now, which a
    /// write pushed after its gate opened is staged at; its gate's time is past).
    fn stage(&mut self, w: usize, writes: &[(u64, i64)], at: Option<i64>) {
        let bytes: i64 = writes.iter().map(|x| x.1).sum();
        for &(s, b) in writes {
            self.staged.insert(s, b);
        }
        let st = &mut self.stats.staging[w];
        st.held += bytes;
        st.peak = st.peak.max(st.held);
        st.queued += writes.len() as i64;
        st.queued_bytes += bytes;
        st.queued_peak = st.queued_peak.max(st.queued);
        st.queued_bytes_peak = st.queued_bytes_peak.max(st.queued_bytes);
        if st.held > st.capacity && bytes > 0 {
            st.drops.push((at.unwrap_or(-1), st.held));
        }
    }

    /// The records to issue at `now`, each once.
    pub fn poll(&mut self, now: i64) -> Vec<Record> {
        if self.computes.len() >= self.computes_keep {
            self.unreached(now);
        }
        while let Some(Reverse((t, l))) = self.timers.peek().copied() {
            if t > now {
                break;
            }
            self.timers.pop();
            if self.lanes[l].timer == Some(t) {
                self.lanes[l].timer = None;
                self.dirty.push(l);
            }
        }
        let mut out = Vec::new();
        while let Some(l) = self.dirty.pop() {
            self.advance(l, now, &mut out);
        }
        out
    }

    /// When to poll next for a lane waiting on its plan, `None` when none is.
    pub fn next_wake(&self) -> Option<i64> {
        self.timers.peek().map(|Reverse((t, _))| *t)
    }

    fn wake_at(&mut self, l: usize, t: i64) {
        let lane = &mut self.lanes[l];
        if lane.timer != Some(t) {
            lane.timer = Some(t);
            self.timers.push(Reverse((t, l)));
        }
    }

    /// Take lane `l` as far as it goes at `now`. In a timeline of run order no lane carries a
    /// lag (`Lane::lag`).
    fn advance(&mut self, l: usize, now: i64, out: &mut Vec<Record>) {
        loop {
            let lane = &mut self.lanes[l];
            if lane.busy.is_some() || lane.ended {
                return;
            }
            let Some(item) = lane.q.front() else { return };
            match item {
                Item::Op(r) => {
                    if let Some(&e) = r.edges.iter().find(|e| self.outstanding.contains(e)) {
                        let w = self.waiters.entry(e).or_default();
                        if !w.contains(&l) {
                            w.push(l);
                        }
                        return;
                    }
                    // a fed op's plan holds what the run did before it: no lag is added to it
                    let own = (r.plan + if lane.queue || r.fed { 0 } else { lane.l }).max(lane.last);
                    let ready = own.max(lane.edge_t);
                    if now < ready {
                        self.wake_at(l, ready);
                        return;
                    }
                    let Some(Item::Op(r)) = lane.q.pop_front() else { unreachable!() };
                    if !r.fed {
                        lane.l = lane.l.max(ready - r.plan);
                    }
                    self.stats.lateness.add((now - ready).max(0) as u64);
                    if let (false, Some(c), None) = (lane.queue, self.ceiling_ns, self.stats.ceiling) {
                        if lane.l > c {
                            self.stats.ceiling = Some((now, l, lane.l));
                        }
                    }
                    lane.busy = Some(r.seq);
                    lane.edge_t = 0;
                    if ready > own {
                        self.stats.edge_waits += 1;
                        self.stats.edge_wait_ns += ready - own;
                    }
                    if now > ready {
                        self.stats.late += 1;
                        self.stats.late_max_ns = self.stats.late_max_ns.max(now - ready);
                    }
                    self.stats.issued += 1;
                    if !lane.issued && !lane.queue {
                        self.live += 1;
                    }
                    lane.issued = true;
                    if let Some(acc) = &mut self.series {
                        let creates = r.kind == OpKind::Open && r.aux & (1 << 3) != 0;
                        acc.info.insert(r.seq, (r.plan, r.kind, if r.kind == OpKind::Read { r.bytes } else { r.len }, creates));
                        for (planned, s) in [(false, sec(now)), (true, sec(r.plan))] {
                            let row = acc.row(planned, s);
                            if ready > own {
                                row.edge_waits += 1;
                                row.edge_wait_ns += ready - own;
                            }
                            row.lateness_max_ns = row.lateness_max_ns.max(now - ready);
                        }
                    }
                    // a write's bytes were staged at its submission; a load's, a read in a span
                    // naming a staging, are from now until it completes
                    let load = if r.kind == OpKind::Read { lane.spans.last().and_then(|s| s.staging).or(lane.load_staging) } else { None };
                    let held = match load {
                        Some(w) => {
                            let st = &mut self.stats.staging[w];
                            st.held += r.len;
                            st.peak = st.peak.max(st.held);
                            if st.held > st.capacity && r.len > 0 {
                                st.drops.push((now, st.held));
                            }
                            (r.len, Some(w), false)
                        }
                        None => match self.staged.remove(&r.seq) {
                            Some(b) => (b, lane.workers, true),
                            None => (0, lane.workers, false),
                        },
                    };
                    self.flight.insert(r.seq, held_with(l, held));
                    self.ready.insert(r.seq, ready);
                    out.push(r);
                    return;
                }
                Item::Spawn { gate, plan } => {
                    let fire = (plan + lane.l).max(lane.last);
                    if now < fire {
                        self.wake_at(l, fire);
                        return;
                    }
                    let gate = *gate;
                    lane.lag(self.fed, fire - plan);
                    lane.q.pop_front();
                    self.gates[gate].0 = Some(fire);
                    let started = self.gates[gate].1.clone();
                    self.dirty.extend(started);
                    if let Some((w, host)) = self.waits.get_mut(&gate) {
                        let w = &mut self.lanes[*w];
                        *host = w.host;
                        // its op in flight, or one due before now and handed over after this
                        w.made_during.push((gate, fire));
                    }
                    if let Some((w, writes)) = self.gate_writes.remove(&gate) {
                        self.stage(w, &writes, Some(fire));
                    }
                    if let Some(b) = self.gate_batch.remove(&gate) {
                        let bt = self.batches.get_mut(&b).expect("a gate's batch is kept until reported");
                        bt.open = Some(fire);
                        bt.end = fire;
                        if bt.left == 0 {
                            self.batch_done(b, fire);
                        }
                    }
                }
                Item::Gate { gate, plan, fresh, loads, .. } => {
                    let Some(t) = self.gates[*gate].0 else { return };
                    let (plan, fresh) = (*plan, *fresh);
                    lane.load_staging = *loads;
                    lane.q.pop_front();
                    lane.gates_queued -= 1;
                    if fresh {
                        lane.lag(self.fed, t - plan);
                    }
                    lane.last = lane.last.max(t);
                }
                Item::Join { plan, kids } => {
                    if lane.kids_done < *kids {
                        return;
                    }
                    let plan = (*plan).max(lane.kids_plan);
                    let fire = (plan + lane.l).max(lane.last).max(lane.kids_end);
                    if now < fire {
                        self.wake_at(l, fire);
                        return;
                    }
                    let Some(Item::Join { kids, .. }) = lane.q.pop_front() else { unreachable!() };
                    lane.lag(self.fed, fire - plan);
                    lane.last = lane.last.max(fire);
                    lane.kids_done -= kids;
                    lane.kids_end = 0;
                    lane.kids_plan = 0;
                }
                Item::JoinBodies { plan, span, n } => {
                    let Some(i) = lane.bodies_ended.iter().position(|b| b.0 == *span && b.1 == *n) else { return };
                    let plan = *plan;
                    let fire = (plan + lane.l).max(lane.last).max(lane.bodies_ended[i].2);
                    if now < fire {
                        self.wake_at(l, fire);
                        return;
                    }
                    let (.., host) = lane.bodies_ended.swap_remove(i);
                    for s in &mut lane.spans {
                        *s.waited.get_or_insert(0) += host;
                    }
                    lane.q.pop_front();
                    lane.lag(self.fed, fire - plan);
                    lane.last = lane.last.max(fire);
                }
                Item::Joined { parent, span, gate } => {
                    let (parent, span, last) = (*parent, *span, lane.last);
                    let host = gate.and_then(|g| self.waits.remove(&g)).map_or(0, |(_, at)| lane.host - at);
                    lane.q.pop_front();
                    let p = &mut self.lanes[parent];
                    match p.bodies_ended.iter_mut().find(|b| b.0 == span) {
                        Some(b) => *b = (span, b.1 + 1, b.2.max(last), if last > b.2 { host } else { b.3 }),
                        None => p.bodies_ended.push((span, 1, last, host)),
                    }
                    self.dirty.push(parent);
                }
                Item::SpanBegin { plan, .. } => {
                    // launched when the lane reaches it: its plan plus L, or its previous completion
                    let launch = (plan + if lane.queue { 0 } else { lane.l }).max(lane.last);
                    let Some(Item::SpanBegin { name, staging, plan, judged, key }) = lane.q.pop_front() else { unreachable!() };
                    if let Some((k, _)) = key {
                        lane.keyed.entry((name.clone(), k)).or_insert((plan, launch, judged, 0, None));
                    }
                    lane.spans.push(OpenSpan { name, plan, launch, staging, judged, late: 0, waited: None, key });
                }
                Item::SpanEnd { plan: end, demand } => {
                    let demand = *demand;
                    // its end: its last op's completion, or, when a `compute` stands last in it
                    // (contract 0.36), its planned end plus the lane's lag, as the next op's
                    // launch would be
                    let end = (*end + if lane.queue { 0 } else { lane.l }).max(lane.last);
                    lane.q.pop_front();
                    let OpenSpan { name, plan, launch, judged, late, waited, key, .. } = lane.spans.pop().expect("a span's end follows its begin");
                    let w = plan.div_euclid(WINDOW_NS);
                    if let Some(n) = self.open_win.get_mut(&w) {
                        *n -= 1;
                    }
                    // a keyed group's instances are one (contract 0.39): from the first's launch to
                    // the end of the one that closes it, their lateness summed; never watched by
                    // window, its windows having closed before it may
                    let (plan, launch, judged, late, waited) = match key {
                        None => (plan, launch, judged, late, waited),
                        Some((k, close)) => {
                            let acc = lane.keyed.get_mut(&(name.clone(), k)).expect("a keyed group's first instance began it");
                            acc.3 += late;
                            if let Some(x) = waited {
                                *acc.4.get_or_insert(0) += x;
                            }
                            if !close {
                                continue;
                            }
                            lane.keyed.remove(&(name.clone(), k)).unwrap()
                        }
                    };
                    let d = end.max(launch) - launch;
                    if !judged {
                        continue;
                    }
                    if self.watching && key.is_none() {
                        self.win_d.entry((w, name.clone())).or_default().push(d);
                    }
                    if let Some(x) = waited {
                        self.stats.waited.entry(name.clone()).or_default().push(x.min(d));
                    }
                    self.stats.spans.entry(name).or_default().push((plan, d, late, demand));
                }
                Item::End { plan } => {
                    let plan = *plan;
                    lane.q.pop_front();
                    lane.ended = true;
                    if lane.issued && !lane.queue {
                        self.live -= 1;
                    }
                    self.ended.push(l);
                    let (parent, last) = (lane.parent, lane.last);
                    if let Some(p) = parent {
                        let p = &mut self.lanes[p];
                        p.kids_done += 1;
                        p.kids_end = p.kids_end.max(last);
                        p.kids_plan = p.kids_plan.max(plan);
                        self.dirty.push(parent.unwrap());
                    }
                    return;
                }
            }
        }
    }

    /// Record `seq` completed at `now`, issued at `issued`: the start of its latency, so what a
    /// measured group's D holds is its ops' latencies, the host's time before each, and the waits
    /// between them. The host's, in the group's lateness, is from when the op could issue to
    /// `issued`: the driver reaching it (`Stats::lateness`, alone held to the limit), then a
    /// thread waking and a write's bytes made (2026-12-29, RC2: these were in D and in no number).
    pub fn complete(&mut self, seq: u64, issued: i64, now: i64) {
        self.outstanding.remove(&seq);
        let late = self.ready.remove(&seq).map_or(0, |ready| (issued - ready).max(0));
        if let Some(&(l, ..)) = self.flight.get(&seq) {
            let lane = &mut self.lanes[l];
            for s in &mut lane.spans {
                s.late += late;
            }
            // of a submission made while this op was late, only what came after it
            for (gate, t) in lane.made_during.drain(..) {
                if let Some(w) = self.waits.get_mut(&gate) {
                    w.1 = lane.host + (t - (issued - late)).clamp(0, late);
                }
            }
            lane.host += late;
        }
        if let Some(acc) = &mut self.series {
            if let Some((plan, kind, bytes, creates)) = acc.info.remove(&seq) {
                if let Some(n) = acc.open_planned.get_mut(&sec(plan)) {
                    *n -= 1;
                    if *n == 0 {
                        acc.open_planned.remove(&sec(plan));
                    }
                }
                for (planned, s) in [(false, sec(now)), (true, sec(plan))] {
                    let row = acc.row(planned, s);
                    *row.ops.entry(kind.name()).or_default() += 1;
                    row.creates += creates as u64;
                    match kind {
                        OpKind::Read => row.read_bytes += bytes,
                        OpKind::Write => {
                            row.write_bytes += bytes;
                            row.writes += 1;
                            row.write_ns += now - issued;
                            row.write_max_ns = row.write_max_ns.max(now - issued);
                        }
                        _ => {}
                    }
                }
            }
        }
        if let Some((l, staged, w, write)) = self.flight.remove(&seq) {
            let lane = &mut self.lanes[l];
            lane.busy = None;
            lane.last = lane.last.max(now);
            if let Some(w) = w {
                let st = &mut self.stats.staging[w];
                if staged > 0 {
                    st.held -= staged;
                }
                if write {
                    st.queued -= 1;
                    st.queued_bytes -= staged;
                }
            }
            self.dirty.push(l);
        }
        if let Some(b) = self.batch_of.remove(&seq) {
            if let Some(bt) = self.batches.get_mut(&b) {
                bt.left -= 1;
                bt.end = bt.end.max(now);
                if bt.left == 0 && bt.open.is_some() {
                    self.batch_done(b, now);
                }
            }
        }
        if let Some(ws) = self.waiters.remove(&seq) {
            for w in ws {
                let lane = &mut self.lanes[w];
                lane.edge_t = lane.edge_t.max(now);
                self.dirty.push(w);
            }
        }
    }

    /// The lanes that have ended since the last call: a driver frees what it holds for them (a
    /// lane's task on the event loops, its thread under a blocking backend). Worker and eviction
    /// lanes never end; they go on until the timeline does.
    pub fn take_ended(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.ended)
    }

    /// Take `opts`' lag ceiling, keep D by window when it watches a constraint, and keep a
    /// series when asked.
    pub fn configure(&mut self, opts: &TimelineOpts) {
        self.ceiling_ns = opts.lag_ceiling_ns;
        self.watching = !opts.watches.is_empty();
        if opts.series {
            self.series = Some(SeriesAcc::default());
            self.stats.series = Some(SeriesSummary::default());
        }
    }

    /// The series' seconds that are complete at `now` (a run second once a second has passed
    /// its end, for completions a lane's thread times; a planned second once every op planned in
    /// it has completed), or every one when `done`; the planner's lead over the clock `lead_ns`
    /// is sampled into the current run second with the live lanes and the staging held.
    pub fn series_rows(&mut self, now: i64, lead_ns: Option<i64>, done: bool) -> Vec<SeriesRow> {
        let due = |l: &Lane| l.busy.is_some() || matches!(l.q.front(), Some(Item::Op(r)) if r.plan <= now);
        let live = self.live + self.queue_lanes.iter().filter(|&&l| due(&self.lanes[l])).count() as u64;
        let staging: Vec<(String, i64)> = self.stats.staging.iter().filter(|s| !s.name.is_empty()).map(|s| (s.name.clone(), s.held)).collect();
        let backlog: Vec<(String, i64, i64)> = self.stats.staging.iter().filter(|s| !s.name.is_empty()).map(|s| (s.name.clone(), s.queued, s.queued_bytes)).collect();
        let evict_queued: u64 = self.batches.values().filter(|b| !b.done && b.open.is_some_and(|t| t <= now)).map(|b| b.left as u64).sum();
        let pushed = sec(self.pushed_to);
        let Some(acc) = &mut self.series else { return Vec::new() };
        if !done {
            let r = acc.row(false, sec(now));
            r.live_lanes = Some(r.live_lanes.unwrap_or(0).max(live));
            for (k, h) in staging {
                let e = r.staging.entry(k).or_default();
                *e = (*e).max(h);
            }
            for (k, n, b) in backlog {
                let e = r.backlog.entry(k).or_default();
                *e = (e.0.max(n), e.1.max(b));
            }
            r.evict_queued = r.evict_queued.max(evict_queued);
            if let Some(l) = lead_ns {
                r.lead_ns = Some(r.lead_ns.map_or(l, |x| x.min(l)));
            }
        }
        let mut out = Vec::new();
        let run_upto = if done { i64::MAX } else { sec(now) - 1 };
        while let Some((&s, _)) = acc.run.first_key_value() {
            if s >= run_upto {
                break;
            }
            out.push(acc.run.pop_first().unwrap().1);
        }
        let open = acc.open_planned.keys().next().copied().unwrap_or(i64::MAX);
        let planned_upto = if done { i64::MAX } else { open.min(pushed) };
        while let Some((&s, _)) = acc.planned.first_key_value() {
            if s >= planned_upto {
                break;
            }
            out.push(acc.planned.pop_first().unwrap().1);
        }
        if let Some(sum) = &mut self.stats.series {
            for r in out.iter().filter(|r| !r.planned) {
                sum.seconds += 1;
                let ops: u64 = r.ops.values().sum();
                if r.read_bytes > sum.peak_read_bytes.1 {
                    sum.peak_read_bytes = (r.s, r.read_bytes);
                }
                if r.write_bytes > sum.peak_write_bytes.1 {
                    sum.peak_write_bytes = (r.s, r.write_bytes);
                }
                if ops > sum.peak_ops.1 {
                    sum.peak_ops = (r.s, ops);
                }
                if r.live_lanes.unwrap_or(0) > sum.peak_live_lanes.1 {
                    sum.peak_live_lanes = (r.s, r.live_lanes.unwrap_or(0));
                }
                let backlog = r.backlog.values().map(|x| x.0).max().unwrap_or(0);
                if backlog > sum.peak_backlog.1 {
                    sum.peak_backlog = (r.s, backlog);
                }
                if r.evict_queued > sum.peak_evict_queued.1 {
                    sum.peak_evict_queued = (r.s, r.evict_queued);
                }
            }
        }
        out
    }

    /// The windows of planned start that have closed since the last call (the planner past their
    /// end, or ended, and their spans ended): each span name's (window, count, p99, maximum) of D.
    pub fn closed_windows(&mut self, planner_done: bool) -> Vec<(Arc<str>, i64, u64, i64, i64)> {
        let closed: Vec<(i64, Arc<str>)> = self
            .win_d
            .keys()
            .filter(|(w, _)| (planner_done || self.pushed_to >= (w + 1).saturating_mul(WINDOW_NS)) && self.open_win.get(w).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();
        let mut out = Vec::new();
        for k in closed {
            let mut v = self.win_d.remove(&k).unwrap_or_default();
            v.sort_unstable();
            out.push((k.1.clone(), k.0, v.len() as u64, quantile(&v, 0.99), v.last().copied().unwrap_or(0)));
        }
        out.retain(|x| x.2 > 0);
        out
    }

    /// The first certain failure since the run began, if there is one now: a would-be drop, the
    /// lag ceiling crossed, or a watched constraint lost in a window that has closed. Recorded in
    /// the stats once.
    pub fn certain_failure(&mut self, watches: &[Watch], planner_done: bool) -> Option<String> {
        if let Some(c) = &self.stats.certain {
            return Some(c.clone());
        }
        let mut why = None;
        if let Some((at, held, st)) = self.stats.staging.iter().find_map(|s| s.drops.first().map(|d| (d.0, d.1, s))) {
            why = Some(format!("staging of workers `{}` held {held} bytes, past its {}, at {:.3} s into the timeline: a store would have been dropped", st.name, st.capacity, at.max(0) as f64 / 1e9));
        } else if let Some((at, lane, l)) = self.stats.ceiling {
            why = Some(format!("lane {lane}'s lag reached {:.3} s, past the lag ceiling of {:.3} s, at {:.3} s into the timeline", l as f64 / 1e9, self.ceiling_ns.unwrap_or(0) as f64 / 1e9, at as f64 / 1e9));
        } else if !watches.is_empty() {
            for (name, w, n, p99, max) in self.closed_windows(planner_done) {
                for x in watches.iter().filter(|x| x.span == *name) {
                    let v = if x.max { max } else { p99 };
                    if x.lost(v) && why.is_none() {
                        let what = if x.max { "a D of" } else { "a p99 of" };
                        why = Some(format!("constraint `{}` lost: measured group `{name}`'s window {w} (planned {} s to {} s) closed with {what} {:.3} s over {n} of them", x.text, w * (WINDOW_NS / 1_000_000_000), (w + 1) * (WINDOW_NS / 1_000_000_000), v as f64 / 1e9));
                    }
                }
            }
        }
        if why.is_some() {
            self.stats.certain = why.clone();
        }
        why
    }

    /// Whether `seq` has completed: for the planner's `retire`. One past the last pushed has not:
    /// the planner knows it and the driver still holds it, past its horizon (2026-12-29, RC2: it
    /// was taken for done, and a later op on its path did not wait for it).
    pub fn done(&self, seq: u64) -> bool {
        seq < self.next_seq && !self.outstanding.contains(&seq)
    }

    /// The time of the computes pushed that no lane has reached at `now`, ns: a driver counts a
    /// compute as it pushes it, a horizon ahead, and a run that stops takes these back. A lane
    /// has reached one when nothing before it is left and its planned start, with the lane's lag,
    /// is past.
    pub fn unreached(&mut self, now: i64) -> i64 {
        let lanes = &self.lanes;
        self.computes.retain(|&(l, plan, _)| {
            let lane = &lanes[l];
            let due = plan.saturating_add(if lane.queue { 0 } else { lane.l });
            lane.busy.is_some() || due > now || lane.q.front().is_some_and(|i| i.plan().is_none_or(|p| p <= plan))
        });
        self.computes_keep = (2 * self.computes.len()).max(1024);
        self.computes.iter().map(|c| c.2.max(0)).sum()
    }

    /// Ops in flight.
    pub fn in_flight(&self) -> usize {
        self.flight.len()
    }

    /// Nothing queued or in flight.
    pub fn idle(&self) -> bool {
        self.flight.is_empty() && self.lanes.iter().all(|l| l.q.is_empty())
    }

    /// Each lane's L, into `stats.lag`.
    pub fn finish(&mut self) -> Stats {
        // the batches that ended with no successor, or with no op (started, nothing to do)
        let mut left: Vec<usize> = self.batches.iter().filter(|(_, b)| b.done || (b.left == 0 && b.open.is_some())).map(|(k, _)| *k).collect();
        left.sort_unstable();
        for b in left {
            if let Some(bt) = self.batches.get_mut(&b) {
                bt.done = true;
            }
            self.report_batch(b, true);
        }
        self.stats.lag = self.lanes.iter().map(|l| l.l).collect();
        let body: Vec<i64> = self.lanes.iter().filter(|l| !l.queue && l.issued).map(|l| l.l).collect();
        (self.stats.unlagged, self.stats.body_lag) = if self.fed { (body.len() as u64, Vec::new()) } else { (0, body) };
        self.stats.clone()
    }

    /// A lane that cannot go on, and what it waits for: for a run that ends with work queued.
    pub fn stuck(&self) -> Option<String> {
        // a joined parent waits because a sub-lane does: name the lane at the bottom
        let waiting = |l: &&Lane| !l.q.is_empty() && l.busy.is_none();
        let (i, l) = self.lanes.iter().enumerate().find(|(_, l)| waiting(l) && !matches!(l.q.front(), Some(Item::Join { .. } | Item::JoinBodies { .. }))).or_else(|| self.lanes.iter().enumerate().find(|(_, l)| waiting(l)))?;
        let what = match l.q.front()? {
            Item::Op(r) => format!("op {} on `{}`, its edges {:?} of which outstanding {:?}", r.seq, r.path, r.edges, r.edges.iter().filter(|e| self.outstanding.contains(e)).collect::<Vec<_>>()),
            Item::Spawn { gate, .. } => format!("its fork, submission, or eviction batch (gate {gate})"),
            Item::Gate { gate, .. } => format!("gate {gate}, never opened"),
            Item::Join { kids, .. } => format!("its {} sub-lanes, {} ended", kids, l.kids_done),
            Item::JoinBodies { n, span, .. } => format!("the {n} bodies its span joined, {} ended", l.bodies_ended.iter().find(|b| b.0 == *span).map_or(0, |b| b.1)),
            Item::End { .. } => "its end".into(),
            Item::SpanBegin { .. } | Item::SpanEnd { .. } => "a span's mark".into(),
            Item::Joined { parent, .. } => format!("the end of a body lane {parent} joined"),
        };
        let mut out = format!("lane {i} waits on {what}");
        // an outstanding edge: the lane that holds it, and what that lane waits on
        if let Some(Item::Op(r)) = l.q.front() {
            let held = r.edges.iter().filter(|e| self.outstanding.contains(e)).find_map(|e| self.lanes.iter().enumerate().find(|(_, m)| m.q.iter().any(|x| matches!(x, Item::Op(o) if o.seq == *e))).map(|(j, m)| (*e, j, m)));
            if let Some((e, j, m)) = held {
                let head = match m.q.front() {
                    Some(Item::Gate { gate, .. }) => format!("gate {gate}, never opened"),
                    Some(Item::Op(o)) => format!("op {}", o.seq),
                    _ => "a lane event".into(),
                };
                out += &format!("; op {e} is queued on lane {j}, which waits on {head}");
            }
        }
        Some(out)
    }
}

/// How far ahead of the wall clock a driver pulls the planner (`DESIGN_REVIEW.md` §3.99, the note
/// "The run side of timelines": a horizon of planned time).
pub const HORIZON_NS: i64 = 10_000_000_000;

/// The paths a driver lets the planner hold before it first retires them.
pub const RETIRE_FLOOR: usize = 1024;

/// The planned time of a planner's event.
pub fn planned_at(p: &Planned) -> i64 {
    match p {
        Planned::Op(r) => r.plan,
        Planned::Compute { plan, .. } | Planned::Fork { plan, .. } | Planned::Submit { plan, .. } | Planned::BodyEnd { plan, .. } | Planned::Evict { plan, .. } | Planned::End { plan, .. } => *plan,
        Planned::SpanBegin { plan, .. } | Planned::SpanEnd { plan, .. } => *plan,
    }
}

/// When `p` is due, ns from the timeline's start; `None` for an op around the timeline, which has
/// no time of its own: it issues alone, once nothing before it is left (`Exec::idle`).
pub fn due_at(p: &Planned) -> Option<i64> {
    match p {
        Planned::Op(r) if r.outside => None,
        p => Some(planned_at(p)),
    }
}

/// The window D is judged by, a span assigned to one by its planned start (`DESIGN_REVIEW.md`
/// §3.99, the note "The run side of timelines", point 3): 5 minutes.
pub const WINDOW_NS: i64 = 300_000_000_000;

/// A span name's D, summarized: count, sum, nearest-rank p50 and p99, maximum; each window's
/// (index, count, p99), by planned start; and the worst window's p99.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpanSummary {
    pub count: u64,
    pub sum: i64,
    pub p50: i64,
    pub p90: i64,
    pub p99: i64,
    pub max: i64,
    pub windows: Vec<(i64, u64, i64)>,
    pub window_p99: i64,
    /// The host's lateness summed, and its share of D summed (P7 (h)).
    pub late_sum: i64,
    pub late_share: f64,
    /// What each instance took past its D on the demand clock, nearest-rank; the maximum `None`
    /// outside a timeline, where there is no demand clock.
    pub added_p50: i64,
    pub added_p90: i64,
    pub added_p99: i64,
    pub added_max: Option<i64>,
}

/// Eviction batches summarized: their count, their durations' nearest-rank p50 and p99 and
/// maximum, and those past the next batch's planned start, the most and the sum of the overage.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct EvictionSummary {
    pub batches: usize,
    pub p50: i64,
    pub p99: i64,
    pub max: i64,
    pub late: usize,
    pub late_max: i64,
    pub late_sum: i64,
}

/// `batches`, each (planned start, duration, overage), summarized.
pub fn summarize_evictions(batches: &[(i64, i64, i64)]) -> EvictionSummary {
    let mut d: Vec<i64> = batches.iter().map(|b| b.1).collect();
    d.sort_unstable();
    let late: Vec<i64> = batches.iter().map(|b| b.2).filter(|&o| o > 0).collect();
    EvictionSummary {
        batches: d.len(),
        p50: quantile(&d, 0.5),
        p99: quantile(&d, 0.99),
        max: d.last().copied().unwrap_or(0),
        late: late.len(),
        late_max: late.iter().copied().max().unwrap_or(0),
        late_sum: late.iter().sum(),
    }
}

/// The nearest rank, from 1, of quantile `q` among `n` values, ceil(q × n), in integers: `q` is
/// taken to its millionth (as floats 0.28 × 25 is 7.000000000000001, whose rank was 8). Every
/// quantile the runner and its tools report has its rank here.
pub fn rank(n: u64, q: f64) -> u64 {
    const PARTS: u128 = 1_000_000;
    let q = (q * PARTS as f64).round() as u128;
    (q * n as u128).div_ceil(PARTS).clamp(1, n.max(1) as u128) as u64
}

/// The nearest-rank quantile `q` of `sorted` (ascending); 0 when empty.
pub fn quantile(sorted: &[i64], q: f64) -> i64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[rank(sorted.len() as u64, q) as usize - 1]
}

/// Summarize spans given as (planned start, D, lateness, D on the demand clock or -1).
pub fn summarize(ds: &[(i64, i64, i64, i64)]) -> SpanSummary {
    let mut all: Vec<i64> = ds.iter().map(|x| x.1).collect();
    all.sort_unstable();
    let mut by: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for x in ds {
        by.entry(x.0.div_euclid(WINDOW_NS)).or_default().push(x.1);
    }
    let windows: Vec<(i64, u64, i64)> = by
        .into_iter()
        .map(|(w, mut v)| {
            v.sort_unstable();
            (w, v.len() as u64, quantile(&v, 0.99))
        })
        .collect();
    let sum: i64 = all.iter().sum();
    let late_sum: i64 = ds.iter().map(|x| x.2).sum();
    let mut added: Vec<i64> = ds.iter().filter(|x| x.3 >= 0).map(|x| (x.1 - x.3).max(0)).collect();
    added.sort_unstable();
    SpanSummary {
        count: all.len() as u64,
        sum,
        p50: quantile(&all, 0.5),
        p90: quantile(&all, 0.9),
        p99: quantile(&all, 0.99),
        max: all.last().copied().unwrap_or(0),
        window_p99: windows.iter().map(|w| w.2).max().unwrap_or(0),
        windows,
        late_sum,
        late_share: if sum > 0 { late_sum as f64 / sum as f64 } else { 0.0 },
        added_p50: quantile(&added, 0.5),
        added_p90: quantile(&added, 0.9),
        added_p99: quantile(&added, 0.99),
        added_max: added.last().copied(),
    }
}

/// One op as `simulate` issued it: the record, and when it was issued and completed.
#[derive(Debug, Clone)]
pub struct Simulated {
    pub record: Record,
    pub issued: i64,
    pub completed: i64,
}

/// The host's time in the waits of a group's instances (`Stats::waited`), ns: how many waited, the
/// sum, and the nearest-rank p50 and p99 and the largest. `None` where none waited.
pub fn summarize_waited(w: &[i64]) -> Option<(usize, i64, i64, i64, i64)> {
    let mut w = w.to_vec();
    w.sort_unstable();
    w.last().map(|&max| (w.len(), w.iter().sum(), quantile(&w, 0.5), quantile(&w, 0.99), max))
}

/// Run `plan` through an executor on a simulated clock: each op completes `latency(record,
/// issued)` ns after it is issued; the planner is pulled `horizon` ns of planned time ahead
/// of the clock. Returns the ops in the order issued, and the executor's stats.
pub fn simulate(plan: &mut Plan, horizon: i64, latency: impl FnMut(&Record, i64) -> i64) -> Result<(Vec<Simulated>, Stats)> {
    simulate_with(plan, horizon, &TimelineOpts { keep_going: true, ..Default::default() }, latency)
}

/// `simulate` told what to stop on: at the first certain failure, unless `opts.keep_going`, the
/// planner is left and no record is issued again; what is in flight completes.
pub fn simulate_with(plan: &mut Plan, horizon: i64, opts: &TimelineOpts, mut latency: impl FnMut(&Record, i64) -> i64) -> Result<(Vec<Simulated>, Stats)> {
    let mut ex = Exec::new();
    ex.configure(opts);
    let mut stopping = false;
    let mut rows = Vec::new();
    let mut now = 0i64;
    let mut ahead: Option<Planned> = plan.next()?;
    let mut flight: BinaryHeap<Reverse<(i64, u64)>> = BinaryHeap::new();
    let mut issued: HashMap<u64, usize> = HashMap::new();
    let mut out: Vec<Simulated> = Vec::new();
    // the planner's paths are retired when they have doubled since the last time
    let mut keep = RETIRE_FLOOR;
    let mut peak = 0;
    loop {
        while let Some(p) = ahead.take() {
            if planned_at(&p) > now.saturating_add(horizon) {
                ahead = Some(p);
                break;
            }
            ex.push(p);
            ahead = plan.next()?;
        }
        if !stopping {
            for r in ex.poll(now) {
                let done = now + latency(&r, now).max(0);
                flight.push(Reverse((done, r.seq)));
                issued.insert(r.seq, out.len());
                out.push(Simulated { record: r, issued: now, completed: -1 });
            }
            if ex.certain_failure(&opts.watches, ahead.is_none()).is_some() && !opts.keep_going {
                stopping = true;
                ex.stats.stopped = true;
                ahead = None;
            }
        }
        let lead = ahead.as_ref().map(|p| planned_at(p) - now);
        rows.extend(ex.series_rows(now, lead, false));
        if (stopping || (ahead.is_none() && ex.idle())) && flight.is_empty() {
            break;
        }
        if stopping {
            // what is in flight completes; nothing more issues
            let Some(Reverse((t, seq))) = flight.pop() else { break };
            now = t.max(now);
            let i = issued.remove(&seq).expect("an op in flight was issued");
            ex.complete(seq, out[i].issued, now);
            out[i].completed = now;
            continue;
        }
        let mut next = [flight.peek().map(|Reverse((t, _))| *t), ex.next_wake(), ahead.as_ref().map(|p| planned_at(p).saturating_sub(horizon))]
            .into_iter()
            .flatten()
            .min();
        if next.is_none() {
            anyhow::bail!("the executor stopped: {}", ex.stuck().unwrap_or_else(|| "no lane able to go on".into()));
        }
        let t = next.take().unwrap().max(now);
        now = t;
        while let Some(Reverse((t, seq))) = flight.peek().copied() {
            if t > now {
                break;
            }
            flight.pop();
            let i = issued.remove(&seq).expect("an op in flight was issued");
            ex.complete(seq, out[i].issued, now);
            out[i].completed = now;
        }
        if plan.paths() >= keep {
            peak = peak.max(plan.paths());
            plan.retire(|s| ex.done(s));
            keep = (2 * plan.paths()).max(RETIRE_FLOOR);
        }
    }
    // the last windows close with the plan
    ex.certain_failure(&opts.watches, true);
    rows.extend(ex.series_rows(now, None, true));
    let mut st = ex.finish();
    st.rows = rows;
    st.paths_peak = peak.max(plan.paths());
    Ok((out, st))
}

/// Run `plan`, a timeline whose order follows the run (`Plan::order_from_run`), through an
/// executor on a simulated clock: each op completes `latency(record, issued)` ns after it is
/// issued and its completion is fed to the plan, which is pulled no further than the clock.
/// An op of no latency is completed and fed before the plan is pulled again, so storage that
/// answers at once gives the planned walk. Returns the ops in the order issued, the
/// executor's stats, and the run's log: for each op in planned order, the clock fed less its
/// planned time.
pub fn simulate_fed(plan: &mut Plan, opts: &TimelineOpts, latency: impl FnMut(&Record, i64) -> i64) -> Result<(Vec<Simulated>, Stats, Vec<i64>)> {
    let (out, st, log) = simulate_fed_answering(plan, opts, latency, |_| None)?;
    Ok((out, st, log.into_iter().map(|f| f.delta).collect()))
}

/// `simulate_fed` on storage that answers each op `answer(record)`: an error's name, or `None`
/// when it succeeds (contract 0.34). The log holds each op's answer.
pub fn simulate_fed_answering(
    plan: &mut Plan,
    opts: &TimelineOpts,
    mut latency: impl FnMut(&Record, i64) -> i64,
    mut answer: impl FnMut(&Record) -> Option<&'static str>,
) -> Result<(Vec<Simulated>, Stats, Vec<crate::order::Fed>)> {
    plan.order_from_run();
    let mut ex = Exec::new();
    ex.configure(opts);
    let mut now = 0i64;
    let mut flight: BinaryHeap<Reverse<(i64, u64)>> = BinaryHeap::new();
    let mut issued: HashMap<u64, usize> = HashMap::new();
    let mut out: Vec<Simulated> = Vec::new();
    let mut log: Vec<crate::order::Fed> = Vec::new();
    let mut keep = RETIRE_FLOOR;
    let mut peak = 0;
    fn fed(plan: &mut Plan, log: &mut Vec<crate::order::Fed>, r: &Record, at: i64, answer: Option<&'static str>) -> Result<()> {
        if let Some((ord, delta)) = plan.completed(r.seq, at, answer)? {
            let i = ord as usize;
            if log.len() <= i {
                log.resize(i + 1, 0.into());
            }
            log[i] = crate::order::Fed { delta, answer: answer.map(Arc::from) };
        }
        Ok(())
    }
    loop {
        // what is due completes, in the order of its times; then whatever can issue issues,
        // and an op of no latency completes where it stands
        loop {
            let mut moved = false;
            while let Some(Reverse((t, seq))) = flight.peek().copied() {
                if t > now {
                    break;
                }
                flight.pop();
                let i = issued.remove(&seq).expect("an op in flight was issued");
                ex.complete(seq, out[i].issued, now);
                out[i].completed = now;
                let r = out[i].record.clone();
                let a = answer(&r);
                fed(plan, &mut log, &r, now, a)?;
                moved = true;
            }
            for r in ex.poll(now) {
                let lat = latency(&r, now).max(0);
                if lat == 0 {
                    ex.complete(r.seq, now, now);
                    let a = answer(&r);
                    fed(plan, &mut log, &r, now, a)?;
                    out.push(Simulated { record: r, issued: now, completed: now });
                } else {
                    flight.push(Reverse((now + lat, r.seq)));
                    issued.insert(r.seq, out.len());
                    out.push(Simulated { record: r, issued: now, completed: -1 });
                }
                moved = true;
            }
            if moved {
                continue;
            }
            // one event of the plan at a time, so an op is issued, and fed if it completes at
            // once, before the walk steps again
            plan.set_bound(now);
            match plan.next()? {
                Some(p) => ex.push(p),
                None => break,
            }
        }
        let ended = plan.waiting().is_none();
        if ended && ex.idle() && flight.is_empty() {
            break;
        }
        let next = [flight.peek().map(|Reverse((t, _))| *t), ex.next_wake(), plan.waiting().flatten()].into_iter().flatten().min();
        let Some(t) = next else {
            anyhow::bail!("the executor stopped: {}", ex.stuck().unwrap_or_else(|| "no lane able to go on".into()));
        };
        now = t.max(now);
        if plan.paths() >= keep {
            peak = peak.max(plan.paths());
            plan.retire(|s| ex.done(s));
            keep = (2 * plan.paths()).max(RETIRE_FLOOR);
        }
    }
    ex.certain_failure(&opts.watches, true);
    let mut st = ex.finish();
    st.paths_peak = peak.max(plan.paths());
    Ok((out, st, log))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::OwnedCtx;
    use std::sync::Arc;

    fn rec(seq: u64, lane: usize, plan: i64, kind: OpKind, edges: &[u64]) -> Planned {
        Planned::Op(Record {
            seq, lane, plan, outside: false, fed: false, kind, path: Arc::from(format!("p{seq}")), path2: None, offset: 0, len: 4096, bytes: 4096, aux: 0,
            expect: vec![], positioned: true, seed: 0, capped: false, content: None,
            ctx: OwnedCtx { template: "gpu".into(), actor: 0, indices: vec![], phase: None }, edges: edges.to_vec(),
        })
    }

    /// An executor that cannot go on names the lane and what it waits for, down to a gate never
    /// opened: lane 0 waits on op 1, queued on worker lane 1 behind a submission lane 0 has not
    /// reached (a plan that could not be: the planner's edges point to earlier ops).
    #[test]
    fn a_stuck_executor_says_what_waits_on_what() {
        let mut ex = Exec::new();
        ex.push(rec(0, 0, 0, OpKind::Stat, &[1]));
        ex.push(Planned::Submit { parent: 0, worker: 1, workers: 0, name: "w".into(), staging: 1 << 20, join: false, plan: 0 });
        ex.push(rec(1, 1, 0, OpKind::Write, &[]));
        assert!(ex.poll(0).is_empty());
        assert_eq!(ex.in_flight(), 0);
        assert!(!ex.idle());
        assert_eq!(ex.stuck().unwrap(), "lane 0 waits on op 0 on `p0`, its edges [1] of which outstanding [1]; op 1 is queued on lane 1, which waits on gate 0, never opened");
    }

    /// The making of a write's bytes is in its group's lateness and never in the lateness the
    /// limit judges (RC2 review: a run of 128 MiB writes, 90 ms each to make, was called invalid
    /// as if the host had not kept the plan). The clock is the test's: 100 writes each handed
    /// over 1 us after it was ready, 90 ms made, 10 ms in the call.
    #[test]
    fn the_making_of_a_writes_bytes_is_not_held_to_the_limit() {
        let mut ex = Exec::new();
        let sec = 1_000_000_000;
        for i in 0..100 {
            ex.push(Planned::SpanBegin { lane: 0, name: "store".into(), staging: None, plan: i * sec, judged: true, key: None });
            ex.push(rec(i as u64, 0, i * sec, OpKind::Write, &[]));
            ex.push(Planned::SpanEnd { lane: 0, plan: i * sec, demand: -1 });
        }
        for i in 0..100 {
            let handed = i * sec + 1_000;
            let r = ex.poll(handed);
            assert_eq!(r.len(), 1, "write {i}");
            ex.complete(r[0].seq, handed + 90_000_000, handed + 100_000_000);
            ex.poll(handed + 100_000_000);
        }
        assert_eq!((ex.stats.lateness.count, ex.stats.lateness.max, ex.stats.late_max_ns), (100, 1_000, 1_000));
        let mut s = crate::run::Stats::default();
        s.add_timeline(&ex.stats);
        assert_eq!(crate::run::lateness_failure(&s), None);
        let g = &ex.stats.spans["store"];
        assert_eq!(g.len(), 100);
        assert!(g.iter().all(|&(_, d, late, _)| (d, late) == (100_001_000, 90_001_000)), "D less the lateness is the call's 10 ms: {g:?}");
    }

    /// The host's time in a request's wait for its workers (brief item 102): the lateness on the
    /// lane whose body ended last, from the submission to the body's end, another body's op ahead
    /// of it in the queue included, what was late before the submission not, and in no number that
    /// judges the run (`late` stays the lane's own ops', here none).
    #[test]
    fn the_hosts_time_in_a_wait_for_workers_is_counted_beside_the_lateness() {
        let mut ex = Exec::new();
        let submit = |worker, join, plan| Planned::Submit { parent: 0, worker, workers: 0, name: "w".into(), staging: 1 << 20, join, plan };
        let end = |worker, plan| Planned::BodyEnd { parent: Some(0), worker, plan };
        // lane 1: a store nobody waits for, late from 0 to 60; the request at 40 waits behind it
        ex.push(submit(1, false, 0));
        ex.push(rec(0, 1, 0, OpKind::Write, &[]));
        ex.push(end(1, 0));
        ex.push(Planned::SpanBegin { lane: 0, name: "ttft".into(), staging: None, plan: 40, judged: true, key: None });
        ex.push(submit(1, true, 40));
        ex.push(rec(1, 1, 40, OpKind::Read, &[]));
        ex.push(end(1, 40));
        // lane 2: a body that ends first, its lateness no part of the wait
        ex.push(submit(2, true, 40));
        ex.push(rec(2, 2, 40, OpKind::Read, &[]));
        ex.push(end(2, 40));
        ex.push(Planned::SpanEnd { lane: 0, plan: 40, demand: -1 });
        assert_eq!(ex.poll(0).iter().map(|r| r.seq).collect::<Vec<_>>(), [0]);
        assert_eq!(ex.poll(40).iter().map(|r| r.seq).collect::<Vec<_>>(), [2]);
        ex.complete(2, 55, 58);
        ex.poll(58);
        ex.complete(0, 60, 100);
        assert_eq!(ex.poll(107).iter().map(|r| r.seq).collect::<Vec<_>>(), [1]);
        ex.complete(1, 110, 150);
        ex.poll(150);
        // D 40 to 150: the store's bytes from 40 to 60 and the read's 100 to 110 are the host's
        assert_eq!(ex.stats.spans["ttft"], [(40, 110, 0, -1)]);
        assert_eq!(ex.stats.waited["ttft"], [30]);
        assert!(ex.waits.is_empty() && ex.idle());
    }

    /// A driver that wakes late finds a worker's op due at 206 and a submission behind it made at
    /// 213: the op's lateness before the submission is no part of the wait (RC6: 37 was counted).
    #[test]
    fn what_was_late_before_a_submission_is_not_in_its_wait_whichever_the_driver_reached_first() {
        let mut ex = Exec::new();
        let submit = |join, plan| Planned::Submit { parent: 0, worker: 1, workers: 0, name: "w".into(), staging: 1 << 20, join, plan };
        ex.push(submit(false, 206));
        ex.push(rec(0, 1, 206, OpKind::Write, &[]));
        ex.push(Planned::BodyEnd { parent: Some(0), worker: 1, plan: 206 });
        ex.push(Planned::SpanBegin { lane: 0, name: "ttft".into(), staging: None, plan: 213, judged: true, key: None });
        ex.push(submit(true, 213));
        ex.push(rec(1, 1, 213, OpKind::Read, &[]));
        ex.push(Planned::BodyEnd { parent: Some(0), worker: 1, plan: 213 });
        ex.push(Planned::SpanEnd { lane: 0, plan: 213, demand: -1 });
        for (seq, at, issued, done) in [(0, 243, 243, 250), (1, 250, 250, 260)] {
            assert_eq!(ex.poll(at).iter().map(|r| r.seq).collect::<Vec<_>>(), [seq]);
            ex.complete(seq, issued, done);
        }
        ex.poll(260);
        assert_eq!(ex.stats.waited["ttft"], [30]);
    }

    /// A lane's end is said once, after its last op completed; a lane with no end (a worker
    /// lane) is never said to have ended.
    #[test]
    fn ended_lanes_are_taken_once() {
        let mut ex = Exec::new();
        ex.push(Planned::Fork { parent: 0, kids: vec![1], join: true, plan: 0 });
        ex.push(rec(0, 1, 0, OpKind::Stat, &[]));
        ex.push(Planned::End { lane: 1, plan: 0 });
        ex.push(Planned::Submit { parent: 0, worker: 2, workers: 0, name: "w".into(), staging: 1 << 20, join: false, plan: 0 });
        ex.push(rec(1, 2, 0, OpKind::Stat, &[]));
        ex.push(Planned::End { lane: 0, plan: 0 });
        let r = ex.poll(0);
        assert_eq!(r.len(), 1);
        assert!(ex.take_ended().is_empty(), "lane 1 has an op in flight");
        ex.complete(r[0].seq, 0, 1);
        // lane 1 ends; its parent joins it, submits, and ends; the worker lane does not
        let r = ex.poll(1);
        assert_eq!(r.len(), 1);
        assert_eq!(ex.take_ended(), [1, 0]);
        assert!(ex.take_ended().is_empty());
        ex.complete(r[0].seq, 1, 2);
        assert!(ex.poll(2).is_empty());
        assert!(ex.take_ended().is_empty());
        assert!(ex.idle());
    }

    /// A write that reaches its worker lane after its submission's gate has opened (a planner
    /// pulled behind the clock) is staged as it arrives.
    #[test]
    fn a_write_pushed_after_its_gate_opened_is_staged_at_once() {
        let mut ex = Exec::new();
        ex.push(Planned::Submit { parent: 0, worker: 1, workers: 0, name: "w".into(), staging: 4096, join: false, plan: 0 });
        assert!(ex.poll(0).is_empty());
        ex.push(rec(0, 1, 0, OpKind::Write, &[]));
        ex.push(rec(1, 1, 0, OpKind::Write, &[]));
        assert_eq!(ex.stats.staging[0].held, 8192);
        assert_eq!(ex.stats.staging[0].drops, [(-1, 8192)]);
        let r = ex.poll(0);
        assert_eq!(r.len(), 1);
        ex.complete(r[0].seq, 0, 5);
        let r = ex.poll(5);
        ex.complete(r[0].seq, 5, 9);
        assert_eq!(ex.stats.staging[0].held, 0);
        assert!(ex.idle());
    }
}

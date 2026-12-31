//! `aeiou dry-run`: walk every actor instance without doing I/O, count ops and bytes, sum the
//! fingerprint, and optionally print one instance's op stream. Instances run in parallel and
//! in any order; the fingerprint is a sum, so the result does not depend on either. With a
//! `Filter` the one instance it names is walked alone.

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::eval::Model;
use crate::vm::{actor_counts, op_hash, run_actor, Control, Op, OpCtx, OpKind, Sink};

/// Where a filter's lines go as they are walked.
#[derive(Clone)]
pub struct Lines(std::sync::Arc<Mutex<dyn Write + Send>>);

impl Lines {
    pub fn to(out: impl Write + Send + 'static) -> Lines {
        Lines(std::sync::Arc::new(Mutex::new(out)))
    }

    pub fn flush(&self) -> std::io::Result<()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).flush()
    }
}

impl std::fmt::Debug for Lines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Lines")
    }
}

/// Which ops to print: one actor instance's, optionally a range of its outermost loop index.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub actor: i64,
    pub steps: Option<(i64, i64)>,
    pub limit: Option<usize>,
    /// Written there a line at a time; `None` keeps them (`DryRun::take_lines`).
    pub to: Option<Lines>,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub ops: u64,
    pub counts: BTreeMap<OpKind, u64>,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub expect_ops: u64,
}

impl Stats {
    fn add(&mut self, op: &Op) {
        self.ops += 1;
        *self.counts.entry(op.kind).or_insert(0) += 1;
        match op.kind {
            OpKind::Read => self.bytes_read += op.bytes as u64,
            OpKind::Write => self.bytes_written += op.bytes as u64,
            _ => {}
        }
        if !op.expect.is_empty() {
            self.expect_ops += 1;
        }
    }

    fn merge(&mut self, o: &Stats) {
        self.ops += o.ops;
        for (k, v) in &o.counts {
            *self.counts.entry(*k).or_insert(0) += v;
        }
        self.bytes_read += o.bytes_read;
        self.bytes_written += o.bytes_written;
        self.expect_ops += o.expect_ops;
    }
}

#[derive(Debug, Clone, Default)]
pub struct DryRun {
    pub total: Stats,
    pub phases: BTreeMap<String, Stats>,
    pub fingerprint: u64,
    /// The demand's fingerprint and its statements (contract 0.30, `Vm::demand`).
    pub demand: u64,
    pub demands: u64,
    /// A timeline's ops planned before time zero, in its window's history (contract 0.37):
    /// counted apart, never issued, not in the fingerprint.
    pub history: Stats,
    /// Each measured group's judged instances as planned, (D on the planned clock, D on the
    /// demand clock), by measure (contract 0.37): the first the floor on ideal storage, the
    /// slots' waits in it; the second what the demand alone takes.
    pub groups: BTreeMap<String, Vec<(i64, i64)>>,
    /// Its timelines' tally (`vm::Tally`): the `count`s and the keyed groups left open
    /// (contract 0.39), as the plan has them.
    pub tally: crate::vm::Tally,
    pub compute_ns: i128,
    pub barriers: u64,
    pub takes: u64,
    pub puts: u64,
    pub instances: u64,
    /// Bytes read and written per instance, for the per-host estimate.
    pub per_instance: Vec<(i64, u64, u64)>,
    /// The locality metrics, under `--metrics` (`metrics.rs`).
    pub metrics: Option<Box<crate::metrics::Metrics>>,
    filter: Option<Filter>,
    printed: usize,
    lines: Vec<String>,
    /// The lane of the context whose op comes next (`metrics.rs` sets it), and the next one
    /// to give out: an instance's contexts, numbered as the walk meets them.
    pub lane: usize,
    /// Of each lane given out, the one of the context that forked it.
    forked: Vec<Option<usize>>,
    /// Under `--emit-trace`: the ops walked since the emitter last took them, with their lanes.
    pub emitted: Option<Vec<crate::emit::Walked>>,
    /// The planned time of the op that comes next, when it is a timeline's (`metrics.rs` sets
    /// it), and each executor lane's context lane.
    pub plan: Option<i64>,
    tl_lanes: std::collections::HashMap<crate::vm::Exec, usize>,
    /// The ops walked, a window's history among them, for `Progress`.
    walked: u64,
}

/// The ops every walk of this process has walked, added in thousands (`DryRun::walked`), the rest
/// as an instance's walk ends.
static WALKED: AtomicU64 = AtomicU64::new(0);
/// How often a long walk says that it goes on.
pub const PROGRESS: Duration = Duration::from_secs(10);

/// While it lives, a line every `every` of how long a walk has taken and the ops it has walked: a
/// case's walk is minutes, and says nothing else until it is over (RC3 review). A walk shorter
/// than `every` has none.
pub struct Progress(Option<(std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>)>);

impl Progress {
    pub fn start(every: Duration, say: impl Fn(&str) + Send + 'static) -> Progress {
        let from = WALKED.load(Ordering::Relaxed);
        Progress::of(every, move |s| format!("walking, {s} s, {} ops so far", WALKED.load(Ordering::Relaxed) - from), say)
    }

    /// The same of other work, `line` what it says after so many seconds.
    pub fn of(every: Duration, line: impl Fn(u64) -> String + Send + 'static, say: impl Fn(&str) + Send + 'static) -> Progress {
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let t0 = Instant::now();
        // where the kernel starts no thread, a walk that says nothing until it is over (RC4)
        let told = std::thread::Builder::new().spawn(move || {
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(every) {
                say(&line(t0.elapsed().as_secs()));
            }
        });
        Progress(told.ok().map(|told| (done, told)))
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        if let Some((done, told)) = self.0.take() {
            drop(done);
            let _ = told.join();
        }
    }
}

impl DryRun {
    fn count_walked(&mut self) {
        self.walked += 1;
        if self.walked % 1024 == 0 {
            WALKED.fetch_add(1024, Ordering::Relaxed);
        }
    }

    pub fn new(filter: Option<Filter>) -> Self {
        DryRun { filter, ..Default::default() }
    }

    pub fn with_metrics(mut self, opts: Option<crate::metrics::Opts>) -> Self {
        self.metrics = opts.map(|o| Box::new(crate::metrics::Metrics::new(o)));
        self
    }

    pub fn merge(&mut self, o: &DryRun) {
        self.total.merge(&o.total);
        for (k, v) in &o.phases {
            self.phases.entry(k.clone()).or_default().merge(v);
        }
        self.fingerprint = self.fingerprint.wrapping_add(o.fingerprint);
        self.demand = self.demand.wrapping_add(o.demand);
        self.demands += o.demands;
        self.history.merge(&o.history);
        for (k, v) in &o.groups {
            self.groups.entry(k.clone()).or_default().extend_from_slice(v);
        }
        self.tally.add(&o.tally);
        self.compute_ns += o.compute_ns;
        self.barriers += o.barriers;
        self.takes += o.takes;
        self.puts += o.puts;
        self.instances += o.instances;
        self.per_instance.extend_from_slice(&o.per_instance);
        self.printed += o.printed;
        self.lines.extend_from_slice(&o.lines); // none where they were written as walked
        if let Some(om) = &o.metrics {
            match &mut self.metrics {
                Some(m) => m.merge(om),
                None => self.metrics = Some(om.clone()),
            }
        }
    }

    /// The lane of a new context, `from` that of the one that forked it.
    pub fn new_lane(&mut self, from: Option<usize>) -> usize {
        self.forked.push(from);
        self.forked.len() - 1
    }

    /// The context lane of a timeline's executor lane, given out when first met; `from`, its actor's.
    pub fn tl_lane(&mut self, exec: crate::vm::Exec, from: usize) -> usize {
        if let Some(&l) = self.tl_lanes.get(&exec) {
            return l;
        }
        let l = self.new_lane(Some(from));
        self.tl_lanes.insert(exec, l);
        l
    }

    pub fn take_lines(&mut self) -> Vec<String> {
        std::mem::take(&mut self.lines)
    }

    fn wants(&self, ctx: &OpCtx) -> bool {
        let Some(f) = &self.filter else { return false };
        if f.actor != ctx.actor {
            return false;
        }
        if let Some((lo, hi)) = f.steps {
            match ctx.indices.first() {
                Some(i) if *i >= lo && *i < hi => {}
                _ => return false,
            }
        }
        f.limit.map_or(true, |n| self.printed < n)
    }
}

impl<'m, 'a> Sink<'m, 'a> for DryRun {
    fn demand(&mut self, sum: u64, n: u64) {
        self.demand = self.demand.wrapping_add(sum);
        self.demands += n;
    }

    fn groups(&mut self, groups: BTreeMap<String, Vec<(i64, i64)>>) {
        for (k, v) in groups {
            self.groups.entry(k).or_default().extend(v);
        }
    }

    fn tally(&mut self, t: crate::vm::Tally) {
        self.tally.add(&t);
    }

    fn history(&mut self, op: &Op, _plan: i64) -> Result<()> {
        self.history.add(op);
        self.count_walked();
        Ok(())
    }

    fn op(&mut self, op: &Op, ctx: &OpCtx) -> Result<()> {
        self.total.add(op);
        self.count_walked();
        if let Some(e) = &mut self.emitted {
            let mut w = crate::emit::Walked::of(self.lane, op);
            w.plan = self.plan;
            w.above = std::iter::successors(self.forked.get(self.lane).copied().flatten(), |l| self.forked[*l]).collect();
            e.push(w);
        }
        if let Some(p) = ctx.phase {
            self.phases.entry(p.to_string()).or_default().add(op);
        }
        self.fingerprint = self.fingerprint.wrapping_add(op_hash(op, ctx));
        if self.wants(ctx) {
            self.printed += 1;
            let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
            let mut line = format!("{}#{} [{}]", ctx.template, ctx.actor, idx.join(","));
            if let Some(p) = ctx.phase {
                line.push_str(&format!(" {p}:"));
            }
            line.push_str(&format!(" {} {}", op.kind.name(), op.path));
            match op.kind {
                OpKind::Read => line.push_str(&format!(" off={} len={} -> {}", op.offset, op.len, op.bytes)),
                OpKind::Write => line.push_str(&format!(" off={} len={}", op.offset, op.len)),
                OpKind::Open => line.push_str(&format!(" flags={}", crate::emit::flag_names(op.aux))),
                OpKind::Lseek => line.push_str(&format!(" off={} whence={}", op.offset, op.aux)),
                OpKind::Fadvise => line.push_str(&format!(" off={} len={} advice={:?}", op.offset, op.len, crate::ast::Advice::from_code(op.aux))),
                OpKind::Ftruncate | OpKind::Truncate => line.push_str(&format!(" len={}", op.len)),
                OpKind::Fallocate if op.aux != 0 => line.push_str(&format!(" off={} len={} mode={:#x}", op.offset, op.len, op.aux)),
                OpKind::Fallocate => line.push_str(&format!(" off={} len={}", op.offset, op.len)),
                OpKind::Rename => line.push_str(&format!(" -> {}", op.path2.unwrap_or("?"))),
                _ => {}
            }
            if !op.expect.is_empty() {
                line.push_str(&format!(" (expect {})", op.expect.join("|")));
            }
            match self.filter.as_ref().and_then(|f| f.to.as_ref()) {
                Some(to) => writeln!(to.0.lock().unwrap_or_else(|e| e.into_inner()), "{line}")?,
                None => self.lines.push(line),
            }
        }
        Ok(())
    }

    fn control(&mut self, c: Control<'a>, _ctx: &OpCtx) -> Result<()> {
        match c {
            Control::Compute { ns } => self.compute_ns += ns as i128,
            Control::Barrier { .. } => self.barriers += 1,
            Control::Take { .. } => self.takes += 1,
            Control::Put { .. } => self.puts += 1,
            Control::Channel { .. } => {}
            // contract 0.41: a dry run calls nothing out and reads no clock
            Control::Hook { .. } | Control::Emit { .. } => {}
        }
        Ok(())
    }

    /// A `trace` node, walked in the file's line order (`trace.rs`): each op with the lane
    /// and its ordinal in the lane as its indices, the gaps as compute.
    fn trace(&mut self, t: &std::sync::Arc<crate::trace::TraceFile>, ctx: &OpCtx) -> Result<()> {
        let base = crate::trace::OwnedCtx::of(ctx);
        crate::trace::walk(t, &base.indices, |step| match step {
            crate::trace::Step::Gap { ns, .. } => {
                self.compute_ns += ns as i128;
                Ok(())
            }
            crate::trace::Step::Group { .. } => Ok(()),
            crate::trace::Step::Op { op, indices, .. } => self.op(&op, &base.ctx(indices)),
        })
    }
}

pub struct TemplateReport {
    pub name: String,
    pub count: i64,
    pub run: DryRun,
}

pub struct Report {
    pub templates: Vec<TemplateReport>,
    pub total: DryRun,
    /// Its timelines of run order were walked by a run's log (`--order`), so what it says of
    /// them is that run's and not ideal storage's.
    pub ordered: bool,
    /// The one instance walked, of each template that has it, when it was not all of them.
    pub one: Option<i64>,
    /// The threads that walked.
    pub threads: usize,
}

/// Run the dry run over every instance of every template with `threads` worker threads; with a
/// `filter`, over its instance alone, of each template that has it, in turn.
pub fn run(model: &Model<'_>, threads: usize, filter: Option<Filter>) -> Result<Report> {
    run_with(model, threads, filter, None)
}

/// `run`, with the locality metrics when `metrics` is given: each instance is then walked in
/// the round-robin order of its sub-actors (`metrics.rs`); counts and fingerprint are the same.
pub fn run_with(model: &Model<'_>, threads: usize, filter: Option<Filter>, metrics: Option<crate::metrics::Opts>) -> Result<Report> {
    run_ordered(model, threads, filter, metrics, None)
}

/// `run_with`, the timelines of run order (contract 0.30) walked as the run whose log is in
/// `order` walked them (`--order DIR`, `order.rs`); without one, as the plan. Not with the
/// metrics, whose walk is its own.
pub fn run_ordered(model: &Model<'_>, threads: usize, filter: Option<Filter>, metrics: Option<crate::metrics::Opts>, order: Option<&std::path::Path>) -> Result<Report> {
    let counts = actor_counts(model)?;
    // the instances numbered template by template, each found from its number: a count is the
    // document's or `--replicas`'s, and a list of them took memory for all before the first. Per
    // template: the first of those walked, how many, and the template's count
    let parts: Vec<(usize, i64, i64, i64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(t, (_, count))| match &filter {
            Some(f) => (0..*count).contains(&f.actor).then_some((t, f.actor, 1, *count)),
            None => Some((t, 0, *count, *count)),
        })
        .collect();
    let jobs = parts.iter().fold(0u64, |n, (_, _, c, _)| n.saturating_add(*c as u64));
    let job = |j: u64| {
        let mut j = j as i64;
        parts.iter().find_map(|(t, first, n, count)| if j < *n { Some((*t, first + j, *count)) } else { j -= n; None }).expect("a job below their number")
    };
    let threads = if filter.is_some() { 1 } else { threads.clamp(1, usize::try_from(jobs).unwrap_or(usize::MAX).max(1)) };
    let next = AtomicU64::new(0);
    let results: Mutex<Vec<(usize, DryRun)>> = Mutex::new(Vec::new());
    let errors: Mutex<Vec<anyhow::Error>> = Mutex::new(Vec::new());

    // this thread walks too, beside as many as the kernel starts (RC4, as `space::needs`)
    let walk = || {
        let mut per_template: BTreeMap<usize, DryRun> = BTreeMap::new();
        loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            if j >= jobs {
                break;
            }
            let (t, actor, count) = job(j);
            let (name, _) = counts[t];
            let mut sink = DryRun::new(filter.clone()).with_metrics(metrics);
            if let Some(m) = sink.metrics.as_mut() {
                // this instance's own keys apart from every other's in the merge
                m.salt = j + 1;
            }
            let walked = match (metrics, order) {
                (Some(_), _) => crate::metrics::walk(model, name, actor, count, sink),
                (None, Some(dir)) => crate::vm::run_actor_ordered(model, name, actor, count, sink, dir),
                (None, None) => run_actor(model, name, actor, count, sink),
            };
            match walked {
                Ok(mut r) => {
                    WALKED.fetch_add(r.walked % 1024, Ordering::Relaxed);
                    r.instances = 1;
                    r.per_instance = vec![(actor, r.total.bytes_read, r.total.bytes_written)];
                    per_template.entry(t).or_insert_with(|| DryRun::new(None)).merge(&r);
                }
                Err(e) => {
                    errors.lock().unwrap().push(e);
                    // no instance after a refusal
                    next.store(jobs, Ordering::Relaxed);
                    break;
                }
            }
        }
        let mut out = results.lock().unwrap();
        for (t, r) in per_template {
            out.push((t, r));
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

    if let Some(e) = errors.into_inner().unwrap().into_iter().next() {
        return Err(e);
    }
    let mut templates: Vec<TemplateReport> = counts
        .iter()
        .map(|(name, count)| TemplateReport { name: name.to_string(), count: *count, run: DryRun::new(None) })
        .collect();
    for (t, r) in results.into_inner().unwrap() {
        templates[t].run.merge(&r);
    }
    let mut total = DryRun::new(None);
    for t in &templates {
        total.merge(&t.run);
    }
    // a `count` that never fires is 0, not left out
    for n in model.ast.count_names() {
        total.tally.counts.entry(n).or_default();
    }
    for t in &mut templates {
        t.run.per_instance.sort();
    }
    Ok(Report { templates, total, ordered: order.is_some(), one: filter.map(|f| f.actor), threads })
}

/// Total memory of this host in bytes, from `/proc/meminfo`.
pub fn host_dram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

pub fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut x = b as f64;
    let mut u = 0;
    while x >= 1024.0 && u < UNITS.len() - 1 {
        x /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{b} B") } else { format!("{x:.2} {}", UNITS[u]) }
}

pub fn human_ns(ns: i128) -> String {
    let s = ns as f64 / 1e9;
    if s >= 3600.0 {
        format!("{:.2} h", s / 3600.0)
    } else if s >= 60.0 {
        format!("{:.2} min", s / 60.0)
    } else {
        format!("{s:.3} s")
    }
}

/// The most instances, and the most bytes read, of any of `ranks` hosts, each over all its
/// templates. A template's instances are the hosts' as `aeiou run` splits them, by its own count
/// (`run::gpu_range`): it was the replicas' until the RC2 review, 2026-12-29, `tp` × `pp` too few.
fn per_host(templates: &[TemplateReport], ranks: i64) -> (i64, u64) {
    let (mut actors, mut read) = (BTreeMap::<i64, i64>::new(), BTreeMap::<i64, u64>::new());
    for t in templates {
        let per = ((t.count + ranks - 1) / ranks).max(1);
        for (actor, rd, _) in &t.run.per_instance {
            *actors.entry(actor / per).or_insert(0) += 1;
            *read.entry(actor / per).or_insert(0) += rd;
        }
    }
    (actors.into_values().max().unwrap_or(0), read.into_values().max().unwrap_or(0))
}

pub fn write_report(out: &mut impl Write, r: &Report, ranks: Option<i64>) -> std::io::Result<()> {
    for t in &r.templates {
        match r.one {
            None => writeln!(out, "actor {}: {} instance(s)", t.name, t.count)?,
            Some(g) if g < t.count => writeln!(out, "actor {}: instance {g} alone, of {}", t.name, t.count)?,
            Some(g) => {
                writeln!(out, "actor {}: no instance {g}, of {}", t.name, t.count)?;
                continue;
            }
        }
        write_stats(out, &t.run, "  ")?;
        crate::metrics::write_text(out, &t.run, "  ")?;
        let mut phases: Vec<_> = t.run.phases.iter().collect();
        phases.sort_by(|a, b| b.1.ops.cmp(&a.1.ops).then(a.0.cmp(b.0)));
        for (name, s) in phases {
            writeln!(
                out,
                "  phase {:<16} ops={:<12} read={:<12} written={}",
                name,
                s.ops,
                human_bytes(s.bytes_read),
                human_bytes(s.bytes_written)
            )?;
        }
    }
    if r.templates.len() > 1 {
        match r.one {
            None => writeln!(out, "total")?,
            Some(g) => writeln!(out, "total of instance {g}")?,
        }
        write_stats(out, &r.total, "  ")?;
        crate::metrics::write_text(out, &r.total, "  ")?;
    }
    // one instance's are parts of the run's sums, and never written as the run's
    let part = r.one.map(|g| format!("instance {g}'s part of the "));
    let (part, colon) = part.as_deref().map_or(("", ""), |p| (p, ":"));
    writeln!(out, "{part}fingerprint{colon} {:016x}", r.total.fingerprint)?;
    if r.total.demands > 0 {
        writeln!(out, "{part}demand{colon} {:016x} ({} statements)", r.total.demand, r.total.demands)?;
    }
    let mut windowed = Vec::new();
    write_windowed(&mut windowed, &r.total, r.ordered)?;
    if let Some(g) = r.one.filter(|_| !windowed.is_empty()) {
        writeln!(out, "of instance {g} alone:")?;
    }
    out.write_all(&windowed)?;
    if let Some(ranks) = ranks.map(|r| r.max(1)) {
        let (actors, worst) = per_host(&r.templates, ranks);
        write!(out, "per host: up to {actors} actors, up to {} read", human_bytes(worst))?;
        if let Some(dram) = host_dram() {
            writeln!(out, "; this host has {} DRAM ({:.2}×)", human_bytes(dram), worst as f64 / dram as f64)?;
        } else {
            writeln!(out)?;
        }
    }
    Ok(())
}

/// One dataset's projection (`project.rs`): what `aeiou datagen` writes for it.
pub fn write_projection(out: &mut impl Write, p: &crate::project::Projection) -> std::io::Result<()> {
    let inv = if p.inventory_bytes > 0 { format!(" (inventory {})", human_bytes(p.inventory_bytes)) } else { String::new() };
    writeln!(
        out,
        "dataset {}: samples {}  files {}  directories {}  mean file {}  total {}{inv}",
        p.name,
        p.samples,
        p.files,
        p.directories,
        human_bytes(p.mean_file()),
        human_bytes(p.bytes)
    )
}

/// When a timeline's last lane ends (a run lasts at least so long), and
/// a window's history and the measured groups as planned (contract 0.37): each group's D on the
/// planned clock, the floor ideal storage gives it with the slots' waits, and on the demand
/// clock, what the demand alone takes, over its judged instances. `ordered`: walked by a run's
/// log, whose clocks follow the storage the run was on, so the first is no floor.
fn write_windowed(out: &mut impl Write, d: &DryRun, ordered: bool) -> std::io::Result<()> {
    let h = &d.history;
    if h.ops > 0 {
        writeln!(out, "history: ops {}  read {}  written {}, planned before time zero and never issued", h.ops, human_bytes(h.bytes_read), human_bytes(h.bytes_written))?;
        let kinds: Vec<String> = OpKind::ALL.iter().filter_map(|k| h.counts.get(k).map(|n| format!("{}={}", k.name(), n))).collect();
        if !kinds.is_empty() {
            writeln!(out, "  history by kind: {}", kinds.join(" "))?;
        }
    }
    for (name, v) in &d.groups {
        let (mut p, mut q): (Vec<i64>, Vec<i64>) = v.iter().copied().unzip();
        p.sort_unstable();
        q.sort_unstable();
        let ms = |ns: i64| format!("{:.3} s", ns as f64 / 1e9);
        let mean = if q.is_empty() { 0 } else { (q.iter().map(|&x| x as i128).sum::<i128>() / q.len() as i128) as i64 };
        let qn = |x: &[i64], f: f64| ms(crate::exec::quantile(x, f));
        writeln!(
            out,
            "group {name}: n={}  {} p50 {}  p99 {}  max {}  demand-clock D mean {}  p50 {}  p99 {}",
            v.len(),
            if ordered { "D by the run's log" } else { "floor (planned D)" },
            qn(&p, 0.5),
            qn(&p, 0.99),
            ms(p.last().copied().unwrap_or(0)),
            ms(mean),
            qn(&q, 0.5),
            qn(&q, 0.99)
        )?;
    }
    for (name, n) in &d.tally.open {
        writeln!(out, "group {name}: {n} judged instance(s) nothing closed (left open by the cut), not counted")?;
    }
    for (name, c) in &d.tally.counts {
        writeln!(out, "count {name}: {} from time zero, {} in the judged window, as {}", c.total, c.judged, if ordered { "the run's log has it" } else { "planned" })?;
    }
    if d.tally.last_end > 0 {
        writeln!(out, "timeline: the last lane ends {:.1} s after time zero, {}", d.tally.last_end as f64 / 1e9, if ordered { "by the run's log" } else { "on ideal storage" })?;
    }
    Ok(())
}

/// The measured groups as `dry-run --metrics-json` writes them (stage 4 of brief item 83 (i)):
/// each one's judged instances, and its D as planned (the floor on ideal storage, the slots'
/// waits in it) and on the demand clock, in nanoseconds: the mean, p50, p90, p95, p99, p99.9, and
/// the max.
pub fn groups_json(d: &DryRun) -> serde_json::Value {
    let stats = |mut x: Vec<i64>| {
        x.sort_unstable();
        let mean = if x.is_empty() { 0 } else { (x.iter().map(|&v| v as i128).sum::<i128>() / x.len() as i128) as i64 };
        let q = |f: f64| crate::exec::quantile(&x, f);
        serde_json::json!({"mean": mean, "p50": q(0.5), "p90": q(0.9), "p95": q(0.95), "p99": q(0.99), "p999": q(0.999),
            "max": x.last().copied().unwrap_or(0)})
    };
    serde_json::Value::Object(
        d.groups
            .iter()
            .map(|(name, v)| {
                let (p, q): (Vec<i64>, Vec<i64>) = v.iter().copied().unzip();
                (name.clone(), serde_json::json!({"n": v.len(), "open": d.tally.open.get(name).copied().unwrap_or(0), "planned_ns": stats(p), "demand_ns": stats(q)}))
            })
            .collect(),
    )
}

/// A window's history as `dry-run --metrics-json` writes it: the ops planned before time zero.
pub fn history_json(d: &DryRun) -> serde_json::Value {
    let h = &d.history;
    serde_json::json!({"ops": h.ops, "bytes_read": h.bytes_read, "bytes_written": h.bytes_written})
}

fn write_stats(out: &mut impl Write, d: &DryRun, indent: &str) -> std::io::Result<()> {
    let s = &d.total;
    writeln!(out, "{indent}ops {}  read {}  written {}", s.ops, human_bytes(s.bytes_read), human_bytes(s.bytes_written))?;
    let counts: Vec<String> = OpKind::ALL
        .iter()
        .filter_map(|k| s.counts.get(k).map(|n| format!("{}={}", k.name(), n)))
        .collect();
    writeln!(out, "{indent}by kind: {}", counts.join(" "))?;
    writeln!(
        out,
        "{indent}compute {}  barriers {}  takes {}  puts {}  expect-ops {}",
        human_ns(d.compute_ns),
        d.barriers,
        d.takes,
        d.puts,
        s.expect_ops
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Instances of fewer ops than are added at a time are in the count the progress line gives
    /// (RC5: 20 million instances of one op were `0 ops so far` to the end).
    #[test]
    fn short_instances_are_in_the_progress() {
        let doc = r#"{"ast": "0.36", "name": "t", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": 1, "seed": 1}},
            "actors": {"a": {"count": 1000, "body": [{"loop": {"index": "i", "to": 3, "body": [{"stat": {"file": {"object": {"namespace": "o", "fields": {"k": 0}}}}}]}}]}}}"#;
        let loaded = crate::load_str(doc).unwrap();
        let cfg = crate::eval::Config { replicas: 1, ..Default::default() };
        let params = crate::eval::Params::new(&loaded.ast, &cfg).unwrap();
        let model = crate::eval::build_model(&loaded.ast, &cfg, &params).unwrap();
        let from = WALKED.load(Ordering::Relaxed);
        run(&model, 2, None).unwrap();
        assert!(WALKED.load(Ordering::Relaxed) - from >= 3000, "{} of 3000 ops", WALKED.load(Ordering::Relaxed) - from);
    }

    /// RC3 review: a walk past the period says that it goes on, with what it has walked, each
    /// period; one under it says nothing.
    #[test]
    fn a_long_walk_says_that_it_goes_on() {
        let said = std::sync::Arc::new(Mutex::new(Vec::new()));
        let keep = said.clone();
        let p = Progress::start(Duration::from_millis(20), move |l| keep.lock().unwrap().push(l.to_string()));
        while said.lock().unwrap().len() < 2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(p);
        let n = said.lock().unwrap().len();
        assert!(said.lock().unwrap().iter().all(|l| l.starts_with("walking, ") && l.ends_with(" ops so far")), "{said:?}");
        let keep = said.clone();
        drop(Progress::start(PROGRESS, move |l| keep.lock().unwrap().push(l.to_string())));
        assert_eq!(said.lock().unwrap().len(), n);
    }
}

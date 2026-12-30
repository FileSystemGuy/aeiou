//! Resource limits before the start gate (`NAPKIN_MATH.md` R8, `runner/REFERENCE.md` §11): an
//! estimate of the files a host will hold open and the threads it will run, compared with
//! `RLIMIT_NOFILE`, `RLIMIT_NPROC`, `kernel.threads-max`, and `vm.max_map_count`, so that a
//! run that cannot fit is refused with the limit named instead of failing at hour two with
//! `EMFILE`. The soft limits are raised to the hard ones first.
//!
//! The need is an **estimate**: the first instance of each template on this host is walked
//! without I/O for at most `BUDGET` ops, its concurrent contexts are counted (the
//! sub-actors of a `parallel` are all live at once, a `loader`'s workers live beside the
//! line that forked them), and the result is multiplied by the instances this host runs.
//! A `timeline`'s contexts are its executor lanes, each from a lead before its first op to its
//! end (`Walk::timeline`), and what their buffers take is held against the host's memory, as
//! are the part buffers of the objects being written at once (`Uploads`).
//! Opens that come later than the budget, or that differ between instances, are not seen;
//! the measured peak is in the report (`HostCounters::open_files_peak`).

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::ast::MAX_MEMBERS;
use crate::dryrun::human_bytes as hb;
use crate::eval::Model;
use crate::run::{gpu_range, RunOpts};
use crate::vm::{actor_counts, Event, ForkKind, Op, OpKind, Snapshot, Vm};

/// Ops walked per template for the estimate.
pub const BUDGET: u64 = 1 << 20;

/// What one context and everything it forks holds at its peak.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Peak {
    files: u64,
    threads: u64,
    /// Part buffers of the objects being written at once (`Uploads`).
    parts: u64,
}

/// The objects a context is writing, each with the part buffers it takes: those the bytes of one
/// write fill or begin, held until they are sent, one for a small object.
struct Uploads<'e> {
    endpoints: &'e crate::endpoint::Endpoints,
    part: u64,
    open: std::collections::HashMap<String, u64>,
    /// What they take together.
    held: u64,
}

impl Uploads<'_> {
    /// Note `op`; `held` after it.
    fn note(&mut self, op: &Op) -> u64 {
        match op.kind {
            OpKind::Write if op.len > 0 && self.endpoints.object(op.path).is_some() => {
                let took = (op.offset.max(0) as u64 % self.part).saturating_add(op.len as u64).div_ceil(self.part);
                let held = self.open.entry(op.path.to_string()).or_default();
                self.held += took.saturating_sub(*held);
                *held = took.max(*held);
            }
            OpKind::Close if self.held > 0 => self.held -= self.open.remove(op.path).unwrap_or(0),
            _ => {}
        }
        self.held
    }
}

struct Walk<'e> {
    left: u64,
    truncated: bool,
    opts: &'e RunOpts,
}

impl<'e> Walk<'e> {
    fn uploads(&self) -> Uploads<'e> {
        Uploads { endpoints: &self.opts.endpoints, part: crate::object::part_size(), open: Default::default(), held: 0 }
    }

    /// An op no run can do whole, refused here where the plan is walked anyway: a read or write
    /// over what one call moves. An object's and a mapping's read are no such call.
    fn possible(&self, op: &Op) -> Result<()> {
        let bytes = match op.kind {
            OpKind::Read if !self.opts.backend.mmap() => op.bytes,
            OpKind::Write => op.len,
            _ => return Ok(()),
        };
        match crate::run::over_one_call(op.kind, bytes) {
            Some(e) if self.opts.endpoints.object(op.path).is_none() => bail!("{}: {e}", op.path),
            _ => Ok(()),
        }
    }

    /// Walk the body the VM has started; `Peak` of this context with its sub-actors.
    fn context<'m, 'a: 'm>(&mut self, vm: &mut Vm<'m, 'a>) -> Result<Peak> {
        let mut own: u64 = 0; // files this context has opened and not closed
        let mut beside = Peak::default(); // loader workers, live until the context ends
        let mut loaders: std::collections::HashMap<&str, Peak> = Default::default();
        let mut peak = Peak { files: 0, threads: 1, parts: 0 };
        let mut uploads = self.uploads();
        loop {
            if self.left == 0 {
                self.truncated = true;
                break;
            }
            enum Step<'a> {
                End,
                Open,
                Close,
                Other,
                Fork(ForkKind<'a>),
                /// A `trace` node: its lanes and their `submit`s' members are threads at once beside
                /// the actor's own, its peak of open descriptors, its ops.
                Trace(u64, u64, u64),
            }
            let step = match vm.next()? {
                None => Step::End,
                Some(Event::Op(op, _)) => {
                    self.possible(&op)?;
                    peak.parts = peak.parts.max(uploads.note(&op) + beside.parts);
                    match op.kind {
                        OpKind::Open => Step::Open,
                        OpKind::Close => Step::Close,
                        _ => Step::Other,
                    }
                }
                Some(Event::Control(..)) | Some(Event::Span(_)) => continue,
                Some(Event::Fork(k)) => Step::Fork(k),
                Some(Event::Trace(t, _)) => Step::Trace((t.lanes() + t.members()) as u64, t.peak_open, t.ops),
            };
            match step {
                Step::End => break,
                Step::Trace(threads, files, ops) => {
                    self.left = self.left.saturating_sub(ops);
                    peak.files = peak.files.max(own + beside.files + files);
                    peak.threads = peak.threads.max(1 + threads + beside.threads);
                }
                Step::Open => {
                    self.left -= 1;
                    own += 1;
                    peak.files = peak.files.max(own + beside.files);
                }
                Step::Close => {
                    self.left -= 1;
                    // closing an inherited file hides it from this context; the parent holds it
                    own = own.saturating_sub(1);
                }
                Step::Other => self.left -= 1,
                Step::Fork(kind) => {
                    let held = uploads.held;
                    let snap = vm.snapshot();
                    vm.accept_fork();
                    let at_once = |what: String, n: i64| match n > MAX_MEMBERS {
                        true => Err(anyhow!("{what} {n}, past the {MAX_MEMBERS} a run may start at once")),
                        false => Ok(()),
                    };
                    match kind {
                        ForkKind::Parallel { index, width } => {
                            at_once(format!("parallel `{index}`: width"), width)?;
                            let sum = self.subs(&snap, (0..width.max(0)).collect(), width.max(0) as u64)?;
                            peak.files = peak.files.max(own + beside.files + sum.files);
                            peak.parts = peak.parts.max(held + beside.parts + sum.parts);
                            // sub-actor 0 runs on the forking thread
                            peak.threads = peak.threads.max(sum.threads + beside.threads);
                        }
                        ForkKind::Loader { name, workers, prefetch, batches, .. } => {
                            at_once(format!("loader `{name}`: workers"), workers)?;
                            if workers.checked_mul(prefetch).is_none() {
                                bail!("loader `{name}`: workers {workers} × prefetch {prefetch} passes 2^63-1");
                            }
                            // the first batch of every worker stands for its later ones
                            let n = workers.min(batches).max(0);
                            let sum = self.subs(&snap, (0..n).collect(), n as u64)?;
                            // one declared again (a loop's next iteration) takes the last one's
                            // place, whose workers have ended (`Runner::retire_loader`)
                            let was = loaders.insert(name, sum).unwrap_or_default();
                            beside.files = beside.files + sum.files - was.files;
                            beside.threads = beside.threads + sum.threads - was.threads;
                            beside.parts = beside.parts + sum.parts - was.parts;
                            peak.parts = peak.parts.max(held + beside.parts);
                            peak.files = peak.files.max(own + beside.files);
                            peak.threads = peak.threads.max(1 + beside.threads);
                        }
                    }
                }
            }
        }
        Ok(peak)
    }

    /// Walk an instance whose body is a timeline. A lane holds a thread from
    /// `run::BIND_LEAD_NS` before its first op to its end, a worker or eviction lane to the
    /// timeline's; the threads are the most held at one planned time, beside the actor's own.
    /// Lanes that end late, the storage or the host behind the plan, hold more. The history's
    /// ops, before time zero, spend the budget and hold nothing.
    fn timeline<'m, 'a: 'm>(&mut self, vm: &mut Vm<'m, 'a>) -> Result<Peak> {
        let notes = crate::vm::Notes::default();
        vm.note_lanes(notes.clone());
        let (mut own, mut files, mut parts) = (0u64, 0u64, 0u64);
        let mut uploads = self.uploads();
        let mut lanes: std::collections::HashMap<(u8, i64, i64), (i64, i64)> = Default::default();
        loop {
            let ev = vm.next_at()?;
            for n in std::mem::take(&mut *notes.lock().unwrap()) {
                if let crate::vm::TlNote::End { lane, plan } = n {
                    if let Some(l) = lanes.get_mut(&lane) {
                        l.1 = plan;
                    }
                }
            }
            let (kind, at) = match ev {
                None => break,
                Some((Event::Op(op, _), at)) => {
                    self.possible(&op)?;
                    parts = parts.max(uploads.note(&op));
                    (op.kind, at)
                }
                Some((Event::Fork(_), _)) => {
                    vm.inline_fork();
                    continue;
                }
                Some(_) => continue,
            };
            if self.left == 0 {
                self.truncated = true;
                break;
            }
            self.left -= 1;
            // one around the timeline is issued by the actor itself
            let at = at.filter(|a| a.plan >= 0);
            if let Some(a) = &at {
                lanes.entry(a.exec).or_insert((a.plan.saturating_sub(crate::run::BIND_LEAD_NS).max(0), i64::MAX));
            }
            match kind {
                OpKind::Open => own += 1,
                OpKind::Close => own = own.saturating_sub(1),
                _ => {}
            }
            files = files.max(own);
        }
        // a thread given back at an instant is not yet another's then
        let mut marks: Vec<(i64, i64)> = lanes.values().flat_map(|&(from, to)| [(from, 1), (to.saturating_add(1), -1)]).collect();
        marks.sort_unstable();
        let (mut held, mut most) = (0i64, 0i64);
        for (_, d) in marks {
            held += d;
            most = most.max(held);
        }
        Ok(Peak { files, threads: 1 + most as u64, parts })
    }

    /// The sum over the sub-actors at `indices`, scaled to `width` when the budget ends first.
    fn subs<'m, 'a: 'm>(&mut self, snap: &Snapshot<'m, 'a>, indices: Vec<i64>, width: u64) -> Result<Peak> {
        let mut sum = Peak::default();
        let mut walked = 0u64;
        let mut vm = Vm::resume(snap.clone());
        for k in indices {
            if walked > 0 {
                if self.left == 0 {
                    self.truncated = true;
                    break;
                }
                vm.resume_from(snap);
            }
            vm.start_sub(k);
            let p = self.context(&mut vm)?;
            sum.files += p.files;
            sum.threads += p.threads;
            sum.parts += p.parts;
            walked += 1;
        }
        if walked > 0 && walked < width {
            sum.files = (sum.files * width).div_ceil(walked);
            sum.threads = (sum.threads * width).div_ceil(walked);
            sum.parts = (sum.parts * width).div_ceil(walked);
        }
        Ok(sum)
    }
}

/// What this host is estimated to need.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Need {
    /// Files the actors hold open at once.
    pub open_files: u64,
    /// Sequential contexts live at once: the threads of a thread-per-actor backend.
    pub contexts: u64,
    /// Bytes the threads of timelines' lanes allocate for their buffers (0 on event loops, whose
    /// lanes hold none).
    #[serde(default)]
    pub lane_buffers: u64,
    /// Bytes of the part buffers of the objects written at once (`object.rs`), under either
    /// S3 API.
    #[serde(default)]
    pub object_parts: u64,
    /// The budget ended before a walked instance did.
    pub truncated: bool,
}

/// Walk the first instance of each template on this host and scale by the instances it runs.
pub fn estimate(model: &Model<'_>, opts: &RunOpts) -> Result<Need> {
    let mut need = Need::default();
    for (name, count) in actor_counts(model)? {
        let (lo, hi) = gpu_range(count, opts.ranks, opts.rank, opts.rank_rotate);
        if hi <= lo {
            continue;
        }
        let mut w = Walk { left: BUDGET, truncated: false, opts };
        let body = &model.ast.actors[name].body;
        let n = (hi - lo) as u64;
        let mut vm = Vm::new(model, name, lo, count);
        vm.start(body);
        let p = if crate::ast::body_has_timeline(body) {
            let mut p = w.timeline(&mut vm);
            if let (Ok(p), true) = (&mut p, crate::ast::body_has_run_order(body)) {
                p.threads += crate::run::SPARE_LANES as u64;
            }
            if let (Ok(p), false) = (&p, opts.event_loop()) {
                need.lane_buffers += (p.threads - 1) * n * crate::run::lane_buffer_bytes(body, opts.buffer_bytes);
            }
            p
        } else {
            w.context(&mut vm)
        };
        let p = p.with_context(|| format!("actor `{name}` instance {lo}"))?;
        need.open_files += p.files * n;
        need.contexts += p.threads * n;
        need.object_parts += p.parts * n * crate::object::part_size();
        need.truncated |= w.truncated;
    }
    Ok(need)
}

fn rlimit(res: libc::__rlimit_resource_t) -> (u64, u64) {
    let mut l = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `l` is a valid rlimit for the call to fill
    unsafe { libc::getrlimit(res, &mut l) };
    (l.rlim_cur, l.rlim_max)
}

/// Raise the soft limit to the hard one; returns `(soft before, soft now, hard)`.
fn raise(res: libc::__rlimit_resource_t) -> (u64, u64, u64) {
    let (soft, hard) = rlimit(res);
    if soft < hard {
        let l = libc::rlimit { rlim_cur: hard, rlim_max: hard };
        // SAFETY: a valid rlimit; raising the soft limit to the hard one needs no privilege
        unsafe { libc::setrlimit(res, &l) };
    }
    (soft, rlimit(res).0, hard)
}

/// The descriptors rank `rank` of `ranks` holds for the coordinator: each end of a connection has
/// two, one read by its thread and one written by whoever has something to say, and rank 0, a host
/// like every other, has the other end of all of them and the socket it listens on (RC5: one a
/// host was counted).
fn coordinator_fds(rank: i64, ranks: i64) -> u64 {
    match ranks {
        ..=1 => 0,
        _ => 2 + if rank == 0 { 2 * ranks as u64 + 1 } else { 0 },
    }
}

/// Before rank 0 listens: its soft limit of open files raised, and an error when the hard one has
/// no room for the connections of `ranks` hosts, which would else come out as a host refused in
/// the middle of their coming (RC5). `run` has counted its own files beside them (`check`).
pub fn room_for_hosts(ranks: i64) -> Result<()> {
    let (_, soft, _) = raise(libc::RLIMIT_NOFILE);
    let open_now = std::fs::read_dir("/proc/self/fd").map(|d| d.count() as u64).unwrap_or(16);
    let need = open_now + coordinator_fds(0, ranks);
    if need > soft {
        bail!("{ranks} hosts need {need} open files on rank 0, whose limit is {soft} (hard): raise it (`ulimit -n`, `nofile` in /etc/security/limits.conf)");
    }
    Ok(())
}

fn sysctl(path: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn show(v: u64) -> String {
    if v == libc::RLIM_INFINITY { "unlimited".into() } else { v.to_string() }
}

/// The limits of this host against the estimate, as checked before the gate.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Limits {
    pub need: Need,
    /// Descriptors the process needs: the estimate plus what was open at the check and the
    /// event loops' own.
    pub fds_needed: u64,
    pub nofile_soft_before: u64,
    pub nofile_soft: u64,
    pub nofile_hard: u64,
    pub threads_needed: u64,
    pub nproc_soft_before: u64,
    pub nproc_soft: u64,
    pub nproc_hard: u64,
    pub threads_max: Option<u64>,
    pub maps_needed: u64,
    pub max_map_count: Option<u64>,
    /// The memory there is to take, bytes (`run::memory_available`).
    #[serde(default)]
    pub memory: Option<u64>,
}

impl Limits {
    pub fn lines(&self) -> Vec<String> {
        let raised = |before: u64, now: u64| if before != now { format!(" (raised from {})", show(before)) } else { String::new() };
        let mut v = vec![
            format!(
                "limits: open files ~{} (+{} of the process){}; RLIMIT_NOFILE soft {}{} hard {}",
                self.need.open_files,
                self.fds_needed - self.need.open_files,
                if self.need.truncated { format!(", estimate from the first {BUDGET} ops") } else { String::new() },
                show(self.nofile_soft),
                raised(self.nofile_soft_before, self.nofile_soft),
                show(self.nofile_hard)
            ),
            format!(
                "limits: threads ~{}; RLIMIT_NPROC soft {}{} hard {}, kernel.threads-max {}; mappings ~{}, vm.max_map_count {}",
                self.threads_needed,
                show(self.nproc_soft),
                raised(self.nproc_soft_before, self.nproc_soft),
                show(self.nproc_hard),
                self.threads_max.map_or("?".into(), |v| v.to_string()),
                self.maps_needed,
                self.max_map_count.map_or("?".into(), |v| v.to_string())
            ),
        ];
        if self.need.lane_buffers > 0 {
            v.push(format!("limits: timeline lanes' buffers ~{}; memory available {}", hb(self.need.lane_buffers), self.memory.map_or("?".into(), hb)));
        }
        if self.need.object_parts > 0 {
            v.push(format!("limits: part buffers of the objects written at once ~{}; memory available {}", hb(self.need.object_parts), self.memory.map_or("?".into(), hb)));
        }
        v
    }

    /// What does not fit, each with the limit and how to raise it.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.fds_needed > self.nofile_soft {
            out.push(format!(
                "about {} open files needed, RLIMIT_NOFILE is {} (hard): raise it (`ulimit -Hn`, `nofile` in /etc/security/limits.conf, or `LimitNOFILE=` for a service; `fs.nr_open` bounds it)",
                self.fds_needed,
                show(self.nofile_hard)
            ));
        }
        // SAFETY: no arguments, no side effects
        let root = unsafe { libc::geteuid() } == 0;
        if !root && self.threads_needed > self.nproc_soft {
            out.push(format!(
                "about {} threads needed, RLIMIT_NPROC is {} (hard; it counts every task of this user): raise it (`ulimit -Hu`, `nproc` in limits.conf), or use an event-loop backend (`io_uring`, `libaio`)",
                self.threads_needed,
                show(self.nproc_hard)
            ));
        }
        if let Some(max) = self.threads_max {
            if self.threads_needed > max {
                out.push(format!("about {} threads needed, kernel.threads-max is {max}: raise the sysctl, or use an event-loop backend", self.threads_needed));
            }
        }
        if let Some(max) = self.max_map_count {
            if self.maps_needed > max {
                out.push(format!(
                    "about {} memory mappings needed (two per thread{}), vm.max_map_count is {max}: raise the sysctl",
                    self.maps_needed,
                    ", one per open file under `mmap`"
                ));
            }
        }
        if let Some(m) = self.memory.filter(|m| self.need.lane_buffers > *m) {
            out.push(format!("about {} of buffers needed for timeline lanes, a thread each, {} of memory available: lower `--buffer-mib`, or use an event-loop backend (`io_uring`, `libaio`)", hb(self.need.lane_buffers), hb(m)));
        }
        let held = self.need.lane_buffers + self.need.object_parts;
        if let Some(m) = self.memory.filter(|m| self.need.object_parts > 0 && held > *m) {
            let lanes = if self.need.lane_buffers > 0 { format!(" (and {} for timeline lanes)", hb(self.need.lane_buffers)) } else { String::new() };
            out.push(format!("about {} of part buffers needed for the objects written at once{lanes}, {} of memory available: lower `--object-part-mib` (5 at least), or spread the writers over more hosts", hb(self.need.object_parts), hb(m)));
        }
        out
    }
}

/// Estimate, raise the soft limits, and compare. `loops` is the event-loop thread count of
/// an event-loop backend (0 for the thread-per-actor backends); `mmap` adds a mapping per
/// open file.
pub fn measure(model: &Model<'_>, opts: &RunOpts, loops: u64) -> Result<Limits> {
    let need = estimate(model, opts)?;
    let open_now = std::fs::read_dir("/proc/self/fd").map(|d| d.count() as u64).unwrap_or(16);
    let tasks_now = std::fs::read_dir("/proc/self/task").map(|d| d.count() as u64).unwrap_or(1);
    let (nofile_soft_before, nofile_soft, nofile_hard) = raise(libc::RLIMIT_NOFILE);
    let (nproc_soft_before, nproc_soft, nproc_hard) = raise(libc::RLIMIT_NPROC);
    // a ring and an eventfd per loop; the connections between hosts; slack for the report,
    // the manifests, and the sampler's reads of /proc
    let fds_needed = need.open_files + open_now + 4 * loops + coordinator_fds(opts.rank, opts.ranks) + 16;
    let object = if opts.endpoints.any_object() { crate::object::threads() as u64 } else { 0 };
    let threads_needed = tasks_now + if opts.event_loop() { loops } else { need.contexts } + object + 2;
    let maps_now = std::fs::read_to_string("/proc/self/maps").map(|s| s.lines().count() as u64).unwrap_or(256);
    let maps_needed = maps_now + 2 * threads_needed + if opts.backend.mmap() { need.open_files } else { 0 };
    Ok(Limits {
        need,
        fds_needed,
        nofile_soft_before,
        nofile_soft,
        nofile_hard,
        threads_needed,
        nproc_soft_before,
        nproc_soft,
        nproc_hard,
        threads_max: sysctl("/proc/sys/kernel/threads-max"),
        maps_needed,
        max_map_count: sysctl("/proc/sys/vm/max_map_count"),
        memory: crate::run::memory_available(),
    })
}

/// `measure`, refusing the run when something does not fit unless `ignore` is set.
pub fn check(model: &Model<'_>, opts: &RunOpts, loops: u64, ignore: bool) -> Result<Limits> {
    let l = measure(model, opts, loops)?;
    let problems = l.problems();
    if !problems.is_empty() && !ignore {
        bail!("this host's limits do not fit the run (estimates; --ignore-limits starts anyway):\n  {}", problems.join("\n  "));
    }
    Ok(l)
}

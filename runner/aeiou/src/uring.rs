//! The `io_uring` backends: one event loop per thread, many actors per loop, one ring per
//! loop (`NAPKIN_MATH.md` §4.2). Each actor instance (and every sub-actor it forks) is a
//! `Task`: a resumable `Vm` parked at its current event plus its `ActorState`. The loop
//! advances runnable tasks until each one blocks (an op on the ring, a `compute` timer, a
//! channel, a barrier, a join), submits the queued SQEs with `io_uring_enter`, waits for a
//! completion or the next timer, and dispatches completions back to their tasks by
//! `user_data`. The op stream and the fingerprint are what the `sync` sink produces; only
//! the API that carries each op changes (`PROJECT_BRIEF.md` §4).
//!
//! Where an op has no opcode (`lseek`, `ioctl`, `readdir`/`getdents64`) or the kernel lacks
//! one (probed at startup; `ftruncate` needs 6.9), the loop issues it inline with the
//! blocking backend, which is what an `io_uring` application has to do too. `close` drops
//! the actor's reference as under `sync` (the descriptor closes with the last reference).
//! Every actor keeps at most one op in flight: an actor is a sequential program, and a
//! PyTorch worker blocks in `read`. Concurrency comes from the actors on the loop, so the
//! read and write buffers are a pool of aligned chunks, one per op in flight, rotated FIFO so
//! the aggregate exceeds the cache (`--buffer-mib` sets the floor).
//!
//! Every read and write goes on the ring at its effective offset, the one the VM computed
//! and the fingerprint hashes, never at the kernel's file position (`offset = -1`): on Linux
//! 6.18 a `-1` read of an `O_DIRECT` file through the ring does not advance the position
//! (a buffered one does), so the sequential `until_eof` idiom read the first megabyte over
//! and over. An `io_uring` application keeps its own positions, and so does this backend; the
//! op stream is unchanged, and under the interposition test (`PROJECT_BRIEF.md` §5) turning
//! `read` into `pread` at the known position is exactly what a shim may do.
//!
//! An instance's sub-actors run on its loop, so channels are loop-local and lock-free.
//! Barriers go through the `Coordinator`'s non-blocking half: `arrive`, then a read posted on
//! the loop's eventfd, which every release writes (`NAPKIN_MATH.md` §8.A). Kernel 5.11 or
//! later: `IORING_ENTER_EXT_ARG` carries the wait timeout.
//!
//! A `trace` node (`DESIGN_REVIEW.md` §3.58, `trace.rs`) runs as one task per lane on the
//! loop that reached it, joined like a `parallel`'s sub-actors: a lane task walks its lane
//! of the file with one op in flight, and a `submit` group puts its members in flight
//! together as member tasks, so they leave in one `io_uring_enter` (or `io_submit`) as the
//! application's did. The open table and the path order of `run.rs` are loop-local here,
//! without locks, since every lane of an instance is on its loop; a lane that must wait
//! parks on its instance and is woken by every change to its tables.
//!
//! A path placed in an object store (`object.rs`) goes to the object engine rather than to
//! the engine below: the op is begun on the loop, what it sends runs on the engine's tokio
//! runtime, and the answer wakes the loop through its eventfd (`Objects`).
//!
//! The loop itself (tasks, channels, timers, barriers) is generic over an `Engine`, the part
//! that carries ops to the kernel and brings completions back: the ring here, an AIO context
//! in `aio.rs`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::ffi::CString;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use io_uring::{opcode, squeue, types, IoUring, Probe};

use crate::backend::{open_flags, Backend, OpenFile, ALIGN};
use crate::eval::Model;
use crate::run::{admits, fill, issue_timed, one_taker, ring_need, round_out, untaken, ActorState, ForkPath, Ring, Seqs, Shared, UringReport};
use crate::trace::{Built, LineOp, OwnedCtx, TraceFile};
use crate::vm::{Control, Event, ForkKind, Op, OpKind, Vm};
use crate::waits::{Counts, On, Waits};

/// `user_data` of the read posted on the loop's eventfd.
pub(crate) const EFD: u64 = u64::MAX;
/// `user_data` of a cancellation a loop asks for as it ends (`LoopIo::drain`).
const CANCEL: u64 = u64::MAX - 1;
/// Rings closed with a request of theirs still in the kernel: none, since every loop drains
/// its ring before it lets go of the buffers its requests name (`LoopIo::drain`).
static UNDRAINED: AtomicU64 = AtomicU64::new(0);

/// How many rings were closed with requests in the kernel (for the tests: always 0).
pub fn undrained() -> u64 {
    UNDRAINED.load(Ordering::Relaxed)
}

/// How long a loop sleeps with nothing to wake it, so the abort flag is seen.
const IDLE: Duration = Duration::from_millis(50);

/// What one of a loop's tasks may do in a turn of the loop before the loop looks at its
/// completions and its timers again: steps, and time in ops done inline (`access`, `readdir`,
/// `close`: no opcode carries them). A task that has more to do then waits for the next turn.
/// Without a bound a task whose ops are all inline kept the loop to itself to its body's end, and
/// Ctrl-C, SIGTERM, and another actor's failure went unseen (2026-12-29, RC2). A task's bound and
/// not the turn's: every other task has its step before the loop submits, so how many ops a loop
/// hands over at once is what it was.
const TURN_STEPS: u32 = 1024;
const TURN_INLINE_NS: u64 = 1_000_000;

/// The first loop's ring, for the other loops to attach to under `sqpoll_shared`; the error
/// when that ring could not be built, so nobody waits for it. A descriptor of its own, held to
/// the end of the run: a loop of few ops ends, its ring closed, before a later one has built its
/// own on it (RC4).
#[derive(Default)]
struct Gate(Mutex<Option<std::result::Result<OwnedFd, String>>>, Condvar);

impl Gate {
    fn publish(&self, ring: std::result::Result<RawFd, String>) {
        // SAFETY: the ring's owner holds it open across this call
        let ring = ring.and_then(|fd| unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned().map_err(|e| format!("a second descriptor of its ring: {e}")));
        *self.0.lock().unwrap() = Some(ring);
        self.1.notify_all();
    }

    /// Loop 0's ring, once it is built.
    fn ring(&self) -> std::result::Result<RawFd, String> {
        let mut g = self.0.lock().unwrap();
        while g.is_none() {
            g = self.1.wait(g).unwrap();
        }
        g.as_ref().unwrap().as_ref().map(|fd| fd.as_raw_fd()).map_err(String::clone)
    }
}

/// This host's instances `(template, actor, count)` dealt round-robin over the event loops
/// (`--threads`, or one per core, at most one per instance); an instance's sub-actors follow
/// it. Empty when the host has no instance.
pub(crate) fn spread(sh: &Shared, counts: &[(&'static str, i64)], ranges: &[(i64, i64)]) -> Vec<Vec<(&'static str, i64, i64)>> {
    let mut instances: Vec<(&'static str, i64, i64)> = Vec::new();
    for ((template, count), (lo, hi)) in counts.iter().zip(ranges) {
        for actor in *lo..*hi {
            instances.push((template, actor, *count));
        }
    }
    if instances.is_empty() {
        return Vec::new();
    }
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let threads = if sh.opts.threads == 0 { cores } else { sh.opts.threads }.clamp(1, instances.len());
    let mut per: Vec<Vec<(&'static str, i64, i64)>> = vec![Vec::new(); threads];
    for (i, inst) in instances.into_iter().enumerate() {
        per[i % threads].push(inst);
    }
    per
}

/// The `SQPOLL` thread of a ring, as the kernel states it in the ring's `fdinfo`
/// (`SqThread:`); `None` without `SQPOLL`. Rings that share a poll thread state the same one.
/// Read when the loop's work is done and its ring still open, because two things make an
/// earlier reading unreliable: the thread names itself `iou-sqp-*` only when it first runs
/// (so the thread list cannot be trusted just after setup), and kernels up to 6.8 or so
/// state the pid of the ring's creator until then. By the end of a run the thread has
/// carried every submission. The kernel fills the field under a trylock of the ring and
/// states -1 when it loses, hence the few tries.
fn sq_thread(ring: RawFd, expected: bool) -> Option<i64> {
    for _ in 0..if expected { 50 } else { 1 } {
        let s = std::fs::read_to_string(format!("/proc/self/fdinfo/{ring}")).ok()?;
        let pid: Option<i64> = s.lines().find_map(|l| l.strip_prefix("SqThread:")).and_then(|v| v.trim().parse().ok());
        match pid {
            Some(p) if p > 0 => return Some(p),
            Some(_) => std::thread::yield_now(),
            None => return None,
        }
    }
    None
}

/// When the first loop, its buffers taken, began its instances, and when the last one's had ended:
/// the run's time, before any teardown that is the backend's.
#[derive(Default)]
pub(crate) struct Ran(pub(crate) Option<(Instant, Instant)>);

impl Ran {
    pub(crate) fn add(&mut self, (began, ended): (Instant, Instant)) {
        let (b, e) = self.0.unwrap_or((began, ended));
        self.0 = Some((b.min(began), e.max(ended)));
    }
}

/// Run this host's instances over the event loops; returns how many loop threads ran and
/// what the rings were set up with, and the distinct `SQPOLL` threads the rings stated.
pub(crate) fn run(model: &'static Model<'static>, sh: &Arc<Shared>, counts: &[(&'static str, i64)], ranges: &[(i64, i64)], ran: &mut Ran) -> Result<(UringReport, u64)> {
    sh.opts.uring.check()?;
    let per = spread(sh, counts, ranges);
    if per.is_empty() {
        return Ok((UringReport { loops: 0, opts: sh.opts.uring.clone(), iowq_defaults: None, in_flight_peak: 0 }, 0));
    }
    let threads = per.len();
    let shared = sh.opts.uring.sqpoll_shared;
    let gate = Gate::default();
    let start = crate::run::StartGate::new(threads);
    let refused = |e| {
        start.call_off();
        crate::run::no_thread(sh, "an event loop", e)
    };
    std::thread::scope(|s| {
        let mut first: Option<anyhow::Error> = None;
        let handles: Vec<_> = per
            .into_iter()
            .enumerate()
            .map_while(|(i, insts)| {
                let sh = sh.clone();
                let (gate, start) = (&gate, &start);
                std::thread::Builder::new()
                    .name(format!("io_uring loop {i}"))
                    .spawn_scoped(s, move || {
                        // the rings are built on their own threads (SINGLE_ISSUER binds a
                        // ring to the task that built it); under `sqpoll_shared` loops 1.. wait
                        // for loop 0's ring and attach to it
                        let attach = if shared && i > 0 {
                            match gate.ring() {
                                Ok(fd) => Some(fd),
                                Err(e) => {
                                    sh.aborted.store(true, Ordering::Relaxed);
                                    start.call_off();
                                    return Err(anyhow!("io_uring loop 0: {e}"));
                                }
                            }
                        } else {
                            None
                        };
                        let built = Loop::new(sh.clone(), i, attach);
                        if shared && i == 0 {
                            gate.publish(built.as_ref().map(|(l, _)| l.io.ring.as_raw_fd()).map_err(|e| format!("{e:#}")));
                        }
                        let r = built.and_then(|(mut l, defaults)| {
                            let began = l.warm(model, &insts, start)?;
                            l.run(model, insts)?;
                            let span = (began, Instant::now());
                            let sq = sq_thread(l.io.ring.as_raw_fd(), sh.opts.uring.sqpoll_idle_ms.is_some());
                            Ok((defaults, l.io.in_flight_peak as u64, sq, span))
                        });
                        if r.is_err() {
                            sh.aborted.store(true, Ordering::Relaxed);
                            start.call_off();
                        }
                        r
                    })
                    // no loop after one refused: one could wait for a first that is not there
                    .map_err(|e| first = Some(refused(e)))
                    .ok()
            })
            .collect();
        let mut defaults = None;
        let mut in_flight_peak = 0;
        let mut sq_threads = std::collections::BTreeSet::new();
        for (i, h) in handles.into_iter().enumerate() {
            match h.join() {
                Ok(Ok((d, peak, sq, span))) => {
                    ran.add(span);
                    sq_threads.extend(sq);
                    if i == 0 {
                        defaults = d;
                    }
                    in_flight_peak = in_flight_peak.max(peak);
                }
                Ok(Err(e)) => {
                    crate::run::keep_cause(&mut first, e);
                }
                Err(_) => {
                    crate::run::keep_cause(&mut first, anyhow!("an event loop panicked"));
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok((UringReport { loops: threads as u64, opts: sh.opts.uring.clone(), iowq_defaults: defaults, in_flight_peak }, sq_threads.len() as u64)),
        }
    })
}

// ---------------------------------------------------------------- buffers

/// A buffer a `Pool` hands out.
pub(crate) trait Buffer: Sized {
    /// One of `size` bytes, a multiple of `ALIGN`.
    fn take(size: usize) -> std::io::Result<Self>;
    /// Its first `hot` bytes faulted in, those not yet.
    fn fault(&mut self, _hot: usize) {}
    fn size(&self) -> usize;
    fn give_back(self);
}

/// Page-aligned memory the kernel reads into and writes from. Dropped with an op in flight it is
/// left as it is, for the kernel may still write there.
pub(crate) struct Chunk {
    pub(crate) ptr: *mut u8,
    size: usize,
    /// Its faulted bytes, whole pages from its start.
    hot: usize,
}

impl Buffer for Chunk {
    fn take(size: usize) -> std::io::Result<Self> {
        let layout = std::alloc::Layout::from_size_align(size, ALIGN).map_err(|_| crate::run::alloc_failed(size))?;
        // SAFETY: `size` is a multiple of `ALIGN` above 0 (`Pool::get`)
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(crate::run::alloc_failed(size));
        }
        Ok(Chunk { ptr, size, hot: 0 })
    }

    fn fault(&mut self, hot: usize) {
        let hot = hot.next_multiple_of(ALIGN).min(self.size);
        if hot > self.hot {
            // SAFETY: `[self.hot, hot)` is inside the allocation
            crate::run::prefault(unsafe { self.ptr.add(self.hot) }, hot - self.hot);
            self.hot = hot;
        }
    }

    fn size(&self) -> usize {
        self.size
    }

    fn give_back(self) {
        // SAFETY: allocated in `take` with this layout, and in no op's hands
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.size, ALIGN).unwrap()) };
    }
}

/// What the object engine reads into: owned by the op while it is in flight, whose future may
/// outlive the loop.
impl Buffer for Vec<u8> {
    fn take(size: usize) -> std::io::Result<Self> {
        let mut v = Vec::new();
        v.try_reserve_exact(size).map_err(|_| crate::run::alloc_failed(size))?;
        v.resize(size, 0);
        Ok(v)
    }

    fn size(&self) -> usize {
        self.len()
    }

    fn give_back(self) {}
}

/// Aligned buffers, one per op in flight. A freed chunk goes behind the others of its size and
/// is reused only once the pool holds `target` bytes, so successive I/Os land in different
/// memory the way a loader's copies do (`NAPKIN_MATH.md` §2.2). At the target an op takes the
/// smallest free chunk that holds it, and where none does, free chunks are given back until the
/// pool is under its target again: it holds the target and the ops in flight, whatever their
/// sizes (2026-12-29, RC2: a chunk served its own size alone and was never given back). A chunk
/// counts whole, what a read asks past what it returns too, though that is not faulted in (RC6).
pub(crate) struct Pool<B: Buffer = Chunk> {
    /// By size, each size's in the order they were freed; no size without a chunk.
    free: BTreeMap<usize, VecDeque<B>>,
    total: usize,
    target: usize,
}

impl<B: Buffer> Pool<B> {
    pub(crate) fn new(target: usize) -> Self {
        Pool { free: BTreeMap::new(), total: 0, target }
    }

    pub(crate) fn get(&mut self, len: usize) -> std::io::Result<B> {
        self.get_for(len, len)
    }

    /// A buffer for an op of `len` bytes that moves `hot` of them: those are faulted in, and the
    /// rest up to the target, for the op that has the buffer next.
    pub(crate) fn get_for(&mut self, len: usize, hot: usize) -> std::io::Result<B> {
        let mut c = self.find(len)?;
        c.fault(hot.max(len.min(self.target)));
        Ok(c)
    }

    fn find(&mut self, len: usize) -> std::io::Result<B> {
        let size = (len.max(1) + ALIGN - 1) / ALIGN * ALIGN;
        if self.total >= self.target {
            if let Some((&size, q)) = self.free.range_mut(size..).next() {
                let c = q.pop_front().expect("no size without a chunk");
                if q.is_empty() {
                    self.free.remove(&size);
                }
                return Ok(c);
            }
            while self.total >= self.target {
                let Some(mut e) = self.free.first_entry() else { break };
                let c = e.get_mut().pop_front().expect("no size without a chunk");
                if e.get().is_empty() {
                    e.remove();
                }
                self.lost(c.size());
                c.give_back();
            }
        }
        let c = B::take(size)?;
        self.total += size;
        Ok(c)
    }

    pub(crate) fn put(&mut self, c: B) {
        self.free.entry(c.size()).or_default().push_back(c);
    }

    /// Takes buffers up to the target ahead of the ops, of the sizes `sizes` has in turn, as the
    /// first ops would: their page faults are then in no phase's wall time (RC5).
    pub(crate) fn fill(&mut self, sizes: &[(usize, usize)]) -> std::io::Result<()> {
        for &(len, hot) in sizes.iter().filter(|n| n.0 > 0).cycle() {
            if self.total >= self.target {
                break;
            }
            let c = self.get_for(len, hot)?;
            self.put(c);
        }
        Ok(())
    }

    /// `size` bytes this pool handed out are gone, and do not come back by `put`.
    fn lost(&mut self, size: usize) {
        self.total -= size;
    }
}

impl<B: Buffer> Drop for Pool<B> {
    fn drop(&mut self) {
        while let Some((_, q)) = self.free.pop_first() {
            q.into_iter().for_each(B::give_back);
        }
    }
}

/// The length a ring read or write is issued with: at most `MAX_RW_COUNT`, `INT_MAX` rounded
/// down to a page, the most one `read`, `write`, or AIO request moves (the kernel clamps a
/// longer one to it, so `sync` and `libaio` return that much). An SQE carries its length in
/// 32 bits, so a longer op cast whole would be issued at its length modulo 4 GiB; clamped, it
/// moves what `sync` moves, and the settle check judges it the same way. The buffer is the
/// op's whole length, as `sync`'s is (an allocation that fails there fails here).
pub(crate) fn rw_len(len: i64) -> i64 {
    let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as i64).max(4096);
    len.min(i32::MAX as i64 & !(page - 1))
}

// ---------------------------------------------------------------- channels

/// A loop-local channel with the semantics of `run::Channel`: a `loader` bounds batches
/// started, a `channel` bounds items delivered by position (`run::admits`), `take` is in
/// order unless unordered.
struct Chan {
    capacity: i64,
    ordered: bool,
    total: Option<i64>,
    next_take: i64,
    done: BTreeSet<i64>,
    seqs: Seqs,
    /// The fork path of the last `take` (`run::one_taker`).
    taker: Option<ForkPath>,
    closed: bool,
    /// Tasks parked on this channel; woken (all of them) on every change.
    waiters: Vec<usize>,
}

impl Chan {
    fn new(capacity: i64, ordered: bool, total: Option<i64>) -> Self {
        Chan { capacity: capacity.max(1), ordered, total, next_take: 0, done: BTreeSet::new(), seqs: Seqs::default(), taker: None, closed: false, waiters: Vec::new() }
    }

    /// `Ok(true)`: batch `b` may start; `Ok(false)`: wait; `Err`: closed.
    fn try_begin(&self, b: i64) -> Result<bool> {
        if self.closed {
            bail!("channel closed before batch {b} started");
        }
        Ok(b < self.next_take + self.capacity)
    }

    fn end(&mut self, b: i64) {
        self.done.insert(b);
    }

    fn try_put(&mut self, seq: i64) -> Result<bool> {
        if self.closed {
            bail!("put {seq} on a closed channel");
        }
        self.seqs.check(seq)?;
        if admits(self.capacity, self.seqs.window(self.next_take), seq) {
            self.seqs.record(seq);
            self.done.insert(seq);
            return Ok(true);
        }
        Ok(false)
    }

    fn try_take(&mut self) -> Result<Option<i64>> {
        if let Some(total) = self.total {
            if self.next_take >= total {
                bail!("take after the last of {total} items");
            }
        }
        let got = if self.ordered {
            let want = self.next_take;
            if self.done.remove(&want) { Some(want) } else { None }
        } else {
            self.done.iter().next().copied().map(|x| {
                self.done.remove(&x);
                x
            })
        };
        if let Some(x) = got {
            self.next_take += 1;
            return Ok(Some(x));
        }
        if self.closed {
            bail!("take on a closed channel with nothing delivered");
        }
        Ok(None)
    }
}

/// A `stat` or `fstat` as a ring carries it: `statx`, asked what `stat(2)` and `fstat(2)` ask
/// (`vfs_fstatat`, `vfs_fstat` in fs/stat.c: `STATX_BASIC_STATS`, no automount). Asked the size
/// alone, as it was, an NFS client skips what the application's call makes it do: the flush of
/// the file's dirty pages, which `nfs_getattr` does where the times are asked for, and the
/// `GETATTR` where only they are stale (2026-12-29, RC2).
fn stat_entry(dir: types::Fd, path: &CString, buf: &mut libc::statx, flags: i32) -> squeue::Entry {
    opcode::Statx::new(dir, path.as_ptr(), buf as *mut libc::statx as *mut types::statx).flags(flags | libc::AT_NO_AUTOMOUNT).mask(libc::STATX_BASIC_STATS).build()
}

// ---------------------------------------------------------------- tasks

#[derive(Clone, Copy)]
enum Role {
    Main,
    Parallel { parent: usize },
    /// Loader worker `w` of `workers`: builds batches `w, w + workers, …` below `batches`.
    Worker { parent: usize, chan: usize, workers: i64, batches: i64, b: i64 },
}

#[derive(Clone, Copy)]
enum ChanWait {
    Begin(i64),
    Put(i64, &'static str),
    Take,
}

#[derive(Clone, Copy)]
enum Wait {
    None,
    Io,
    Timer,
    Chan { chan: usize, what: ChanWait, since: Instant },
    Barrier { scope: &'static str, generation: u64, since: Instant },
    /// A `parallel` parent (or a trace node, or a lane at a `submit` group): sub-actors
    /// still running.
    JoinParallel { remaining: usize },
    /// A main line that has ended its body: loader workers still running.
    JoinLoaders,
    /// A trace lane parked on a table of its instance (an open not yet published, a close
    /// with uses outstanding, path order).
    Trace,
    /// A hook it called out, on a thread of its own (`Hooks`).
    Hook,
}

/// The hooks called out from a loop and not yet ended: each on a thread of its own, which puts
/// its outcome here and writes the loop's eventfd, as the object engine's answers come. Called
/// on the loop's thread, one stopped the loop, and its time was in the latency of every op the
/// other instances had in flight and in their computes (RC4).
struct Hooks {
    done: Arc<Mutex<Vec<(usize, &'static str, Result<Duration>)>>>,
    efd: Arc<OwnedFd>,
    out: Vec<std::thread::JoinHandle<()>>,
}

impl Hooks {
    fn call(&mut self, id: usize, name: &'static str, place: crate::hook::Place) -> Result<()> {
        let (done, efd) = (self.done.clone(), self.efd.clone());
        let h = std::thread::Builder::new().name(format!("hook {name}")).spawn(move || {
            let r = std::panic::catch_unwind(|| crate::hook::call(name, &place)).unwrap_or_else(|p| Err(crate::run::panicked(p)));
            done.lock().unwrap().push((id, name, r));
            let one = 1u64;
            // SAFETY: an eventfd takes an 8-byte count; `efd` lives while this does
            unsafe { libc::write(efd.as_raw_fd(), &one as *const u64 as *const libc::c_void, 8) };
        });
        self.out.push(h.map_err(|e| crate::run::refused_thread(&format!("hook `{name}`"), e))?);
        Ok(())
    }

    /// Those that have ended.
    fn take(&mut self) -> Vec<(usize, &'static str, Result<Duration>)> {
        let got = std::mem::take(&mut *self.done.lock().unwrap());
        self.out.retain(|h| !h.is_finished());
        got
    }
}

impl Drop for Hooks {
    /// A loop that fails waits for its hooks, as a thread that calls one does: a command is not
    /// left running behind the run.
    fn drop(&mut self) {
        for h in self.out.drain(..) {
            let _ = h.join();
        }
    }
}

/// What an op in flight needs kept alive and remembered until its completion.
pub(crate) struct TaskIo {
    pub(crate) id: usize,
    pub(crate) a: ActorState,
    cpath: Option<CString>,
    cpath2: Option<CString>,
    statx: Box<libc::statx>,
    pub(crate) buf: Option<Chunk>,
    pub(crate) fd: Option<Arc<crate::backend::OpenFile>>,
    /// A direct read rounded out: the aligned start it was issued at.
    pub(crate) round: Option<i64>,
    pub(crate) started: Instant,
}

/// What a task runs: an actor's VM, or a lane of a `trace`; nothing once a sub-actor has
/// ended and its slot is free.
enum Prog {
    Vm(Vm<'static, 'static>),
    Lane(Lane),
    /// An instance whose body is a timeline: its planner and executor (`exec.rs`).
    Tl(Box<TlDrive>),
    /// One of its executor lanes, and the record it has in flight.
    XLane { coord: usize, rec: Option<crate::plan::Record> },
    Ended,
}

use crate::exec::HORIZON_NS;

/// A timeline's run on this loop: the planner, the executor, the planner's next event, the
/// wall-clock instant of planned time 0 (`None` until its first horizon is planned), each
/// executor lane's task, and the timer set.
struct TlDrive {
    plan: crate::plan::Plan<'static, 'static>,
    ex: crate::exec::Exec,
    ahead: Option<crate::plan::Planned>,
    start: Option<Instant>,
    lanes: Vec<Option<usize>>,
    /// The task of the actor's own ops, around the timeline: what they open is the actor's, which
    /// every lane begins with (2026-12-30, RC5; lane 0's until then).
    own: Option<usize>,
    keep: usize,
    timer: Option<Instant>,
    /// At a certain failure (unless told to keep going): nothing more issues, what is in
    /// flight completes, and the timeline ends.
    stopping: bool,
    /// A timeline of run order's completions, fed to the plan and logged (`order.rs`).
    feed: crate::order::Feed,
    /// The op around the timeline now in flight, by `seq`: nothing else issues, or is pulled.
    around: Option<u64>,
    /// The first horizon is planned: the clock starts at this task's next step, so every
    /// timeline of the loop has planned its own by then.
    planned: bool,
}

impl TlDrive {
    /// Record `seq` completed at `at` after `ns` of its own latency, answering `answer`: the
    /// executor and the plan's feed told. An op before the timeline is before time zero.
    fn completed(&mut self, seq: u64, at: Instant, ns: u64, answer: Option<&str>) -> Result<()> {
        let now = self.start.map_or(0, |t0| at.saturating_duration_since(t0).as_nanos() as i64);
        self.ex.complete(seq, now - ns as i64, now);
        self.feed.completed(&mut self.plan, seq, now, answer)?;
        if self.around == Some(seq) {
            self.around = None;
        }
        Ok(())
    }
}

struct Task {
    prog: Prog,
    io: TaskIo,
    /// The main task of the instance this task belongs to (channels are per instance).
    inst: usize,
    role: Role,
    wait: Wait,
    /// A walk is in progress (between `start`/`start_sub` and its end).
    active: bool,
    queued: bool,
    done: bool,
    /// The last turn it was stepped in, and its steps and nanoseconds in inline ops there.
    turn: (u64, u32, u64),
    /// Main line: loader workers alive, and the loader channels (checked at the end).
    workers_live: usize,
    loaders: Vec<usize>,
}

pub(crate) enum Issued {
    /// Done inline: the result and the nanoseconds it took.
    Done(std::io::Result<i64>, u64),
    /// On the ring (or in the AIO context).
    Pending,
}

/// What carries a loop's ops to the kernel and brings their completions back.
pub(crate) trait Engine {
    /// Queue the op for the kernel, or do it inline.
    fn issue(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op) -> Result<Issued>;
    /// Take the buffers of ops of these sizes, before the run's time begins (`Pool::fill`).
    fn fill(&mut self, _sizes: &[(usize, usize)]) -> std::io::Result<()> {
        Ok(())
    }
    /// Interpret a completion the way the blocking path interprets a return value.
    fn complete(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op, res: i32) -> std::io::Result<i64>;
    /// Ops queued or in the kernel.
    fn in_flight(&self) -> usize;
    /// Ask for one completion with `user_data` `EFD` when the eventfd is next written; the
    /// engine consumes the eventfd's count (`buf` is the loop's, alive until then).
    fn post_wake(&mut self, efd: RawFd, buf: *mut u64) -> Result<()>;
    /// Submit what is queued, wait up to `timeout` for a completion, and append every
    /// completion that is ready as `(user_data, result)`.
    fn wait(&mut self, timeout: Duration, out: &mut Vec<(u64, i32)>) -> Result<()>;
    /// Every request handed to the kernel since the last call, with the instant before the call
    /// that handed it over: where its op's clock starts. What the loop does between making a
    /// request and that call (the other tasks' steps, their writes' bytes) is aeiou's time, not
    /// the op's (2026-12-29, RC2).
    fn submitted(&mut self, _each: &mut dyn FnMut(u64, Instant)) {}
    /// As the loop ends, before it frees what its requests name (a read's buffer, a `statx`
    /// result, the eventfd's count): cancel the requests of tasks `ids` and the eventfd's
    /// read, and reap every completion still due. An AIO context needs nothing here: its
    /// `io_destroy` waits out every request, and the context goes before the tasks do.
    fn drain(&mut self, _ids: &[u64]) -> Result<()> {
        Ok(())
    }
}

/// The ring and what issuing needs; disjoint from the tasks so a parked task's op can be
/// borrowed while it is issued.
struct LoopIo {
    ring: IoUring,
    inline: Box<dyn Backend>,
    rbuf: Ring,
    wbuf: Ring,
    pool: Pool,
    supported: Vec<bool>,
    in_flight: usize,
    in_flight_peak: usize,
    /// The read on the loop's eventfd is in the kernel.
    efd_pending: bool,
    stamps: Stamps,
}

/// When each request was handed to the kernel (`Engine::submitted`).
#[derive(Default)]
pub(crate) struct Stamps {
    queued: Vec<u64>,
    at: Vec<(u64, Instant)>,
}

impl Stamps {
    pub(crate) fn queue(&mut self, id: u64) {
        self.queued.push(id);
    }

    /// What is queued is being handed over now: called before the call that does it, so a wait
    /// inside that call is the op's.
    pub(crate) fn now(&mut self) {
        if !self.queued.is_empty() {
            let now = Instant::now();
            self.at.extend(self.queued.drain(..).map(|id| (id, now)));
        }
    }

    pub(crate) fn take(&mut self, each: &mut dyn FnMut(u64, Instant)) {
        self.at.drain(..).for_each(|(id, at)| each(id, at));
    }
}

impl Drop for LoopIo {
    fn drop(&mut self) {
        if self.in_flight > 0 || self.efd_pending {
            UNDRAINED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl LoopIo {
    fn supported(&self, code: u8) -> bool {
        self.supported.get(code as usize).copied().unwrap_or(false)
    }

    fn push(&mut self, e: squeue::Entry) -> Result<()> {
        loop {
            {
                let mut sq = self.ring.submission();
                if unsafe { sq.push(&e) }.is_ok() {
                    return Ok(());
                }
            }
            self.stamps.now();
            self.ring.submit().context("io_uring_enter (submission queue full)")?;
        }
    }

    fn inline_op(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op) -> Issued {
        let (r, ns) = issue_timed(&mut *self.inline, sh, &mut t.a, &mut self.rbuf, &mut self.wbuf, op);
        Issued::Done(r, ns)
    }

}

impl Engine for LoopIo {
    fn fill(&mut self, sizes: &[(usize, usize)]) -> std::io::Result<()> {
        self.pool.fill(sizes)
    }

    fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Closing a ring only begins the kernel's teardown, which cancels and reaps its requests
    /// later, on a worker: a request still running then (a read in the io-wq, a `statx`, the
    /// eventfd's read when a release comes) writes into memory the loop has freed by then. So
    /// a loop that ends with requests in the kernel (another actor failed, the run was aborted)
    /// cancels them (`IORING_OP_ASYNC_CANCEL`, Linux 5.5) and waits for their completions; one
    /// that cannot be cancelled (a read the device is carrying out) is waited out.
    fn drain(&mut self, ids: &[u64]) -> Result<()> {
        if self.in_flight == 0 && !self.efd_pending {
            return Ok(());
        }
        if !self.supported(opcode::AsyncCancel::CODE) {
            bail!("io_uring: the kernel cannot cancel the loop's requests (IORING_OP_ASYNC_CANCEL needs Linux 5.5)");
        }
        let efd = self.efd_pending.then_some(EFD);
        for &ud in ids.iter().chain(efd.iter()) {
            self.push(opcode::AsyncCancel::new(ud).build().user_data(CANCEL))?;
        }
        let mut out = Vec::new();
        while self.in_flight > 0 || self.efd_pending {
            self.wait(IDLE, &mut out)?;
            out.clear();
        }
        Ok(())
    }

    fn post_wake(&mut self, efd: RawFd, buf: *mut u64) -> Result<()> {
        self.push(opcode::Read::new(types::Fd(efd), buf as *mut u8, 8).build().user_data(EFD))?;
        self.efd_pending = true;
        Ok(())
    }

    fn wait(&mut self, timeout: Duration, out: &mut Vec<(u64, i32)>) -> Result<()> {
        let ts = types::Timespec::new().sec(timeout.as_secs()).nsec(timeout.subsec_nanos());
        let args = types::SubmitArgs::new().timespec(&ts);
        self.stamps.now();
        let r = if timeout.is_zero() {
            // a timer is due already (a `compute` behind its deadline, `ActorState::pace`):
            // submit and reap without sleeping. An enter that waits, even for 0 ns, arms an
            // hrtimer and sleeps until its interrupt, tens of µs on a VM, so a run of short
            // computes behind schedule paid that per compute and never caught up; the blocking
            // path does not sleep at all past a deadline (`run::sleep_until`). GETEVENTS with
            // `min_complete` 0 runs deferred task work (`DEFER_TASKRUN`) and returns at once.
            const GETEVENTS: u32 = 1; // IORING_ENTER_GETEVENTS
            const SQ_WAKEUP: u32 = 2; // IORING_ENTER_SQ_WAKEUP
            let sq = self.ring.submission();
            let (len, wake) = (sq.len() as u32, sq.need_wakeup());
            drop(sq);
            let flags = if wake { GETEVENTS | SQ_WAKEUP } else { GETEVENTS };
            // SAFETY: no argument is passed; the entries counted are on the ring
            unsafe { self.ring.submitter().enter::<libc::sigset_t>(len, 0, flags, None) }
        } else {
            self.ring.submitter().submit_with_args(1, &args)
        };
        match r {
            Ok(_) => {}
            Err(e) if matches!(e.raw_os_error(), Some(libc::ETIME) | Some(libc::EINTR) | Some(libc::EBUSY) | Some(libc::EAGAIN)) => {}
            Err(e) => return Err(e).context("io_uring_enter"),
        }
        for c in self.ring.completion() {
            match c.user_data() {
                CANCEL => continue,
                EFD => self.efd_pending = false,
                _ => self.in_flight -= 1,
            }
            out.push((c.user_data(), c.result()));
        }
        Ok(())
    }

    fn submitted(&mut self, each: &mut dyn FnMut(u64, Instant)) {
        self.stamps.take(each);
    }

    /// Put the op on the ring, or do it inline.
    fn issue(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op) -> Result<Issued> {
        let direct = sh.opts.backend.direct();
        let cwd = types::Fd(libc::AT_FDCWD);
        let fd = |t: &mut TaskIo| -> std::io::Result<types::Fd> {
            let f = t.a.fd(op.path)?;
            let raw = f.as_raw_fd();
            t.fd = Some(f);
            Ok(types::Fd(raw))
        };
        macro_rules! try_fd {
            ($t:expr) => {
                match fd($t) {
                    Ok(f) => f,
                    Err(e) => return Ok(Issued::Done(Err(e), 0)),
                }
            };
        }
        let path = |rel: &str| -> Result<CString> {
            use std::os::unix::ffi::OsStrExt;
            CString::new(sh.opts.path(rel).as_os_str().as_bytes()).map_err(|_| anyhow!("path contains NUL: {rel}"))
        };
        t.started = Instant::now();
        let entry: squeue::Entry = match op.kind {
            OpKind::Lseek | OpKind::Ioctl | OpKind::Readdir => return Ok(self.inline_op(sh, t, op)),
            // the last reference's descriptor, which no op in flight can be using (each holds a
            // reference); it is the kernel's from here, gone whatever the answer is
            OpKind::Close => {
                if !self.supported(opcode::Close::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                match t.a.give_up(op.path).map(|f| f.and_then(crate::backend::last)) {
                    Ok(Some(fd)) => opcode::Close::new(types::Fd(std::os::fd::IntoRawFd::into_raw_fd(fd))).build(),
                    r => return Ok(Issued::Done(r.map(|_| 0), t.started.elapsed().as_nanos() as u64)),
                }
            }
            OpKind::Open => {
                if !self.supported(opcode::OpenAt::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let mode = crate::vm::open_mode(op.aux).unwrap_or(0o644);
                let mut flags = open_flags(op.aux & 0xffff_ffff);
                if direct && flags & libc::O_DIRECTORY == 0 {
                    flags |= libc::O_DIRECT;
                }
                let c = path(op.path)?;
                let e = opcode::OpenAt::new(cwd, c.as_ptr()).flags(flags).mode(mode).build();
                t.cpath = Some(c);
                e
            }
            OpKind::Read => {
                if !self.supported(opcode::Read::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                let al = ALIGN as i64;
                let n = op.issue_len();
                let (lo, len, rounded) = if direct && (op.offset % al != 0 || n % al != 0) {
                    let (lo, hi) = round_out(op.offset, n);
                    (lo, hi - lo, true)
                } else {
                    (op.offset, n, false)
                };
                let chunk = match self.pool.get_for(len as usize, ring_need(&sh.opts, op).0) {
                    Ok(c) => c,
                    Err(e) => return Ok(Issued::Done(Err(e), 0)),
                };
                // a fresh chunk's allocation and faults are the runner's, not the op's
                t.started = Instant::now();
                t.round = rounded.then_some(lo);
                let e = opcode::Read::new(f, chunk.ptr, rw_len(len) as u32).offset(lo as u64).build();
                t.buf = Some(chunk);
                e
            }
            OpKind::Write => {
                if !self.supported(opcode::Write::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                let chunk = match self.pool.get(op.len as usize) {
                    Ok(c) => c,
                    Err(e) => return Ok(Issued::Done(Err(e), 0)),
                };
                let len = rw_len(op.len);
                let buf = unsafe { std::slice::from_raw_parts_mut(chunk.ptr, len as usize) };
                // the bytes made before the op's clock starts (A4)
                fill(&mut t.a, op, buf);
                t.started = Instant::now();
                let e = opcode::Write::new(f, chunk.ptr, len as u32).offset(op.offset as u64).build();
                t.buf = Some(chunk);
                e
            }
            OpKind::Fadvise => {
                // the SQE carries an fadvise's length in 32 bits (`sqe->len`; the 64-bit form
                // in `sqe->addr` is Linux 6.7 and the crate does not write it), so a range of
                // 4 GiB or more would be advised at its length modulo 4 GiB (exactly 4 GiB: to
                // the end of the file): such a range is advised inline, at its whole length
                if !self.supported(opcode::Fadvise::CODE) || op.len > u32::MAX as i64 {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                opcode::Fadvise::new(f, op.len as libc::off_t, op.aux as i32).offset(op.offset as u64).build()
            }
            OpKind::Fstat => {
                if !self.supported(opcode::Statx::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                let c = CString::new("").unwrap();
                let e = stat_entry(f, &c, &mut t.statx, libc::AT_EMPTY_PATH);
                t.cpath = Some(c);
                e
            }
            OpKind::Stat => {
                if !self.supported(opcode::Statx::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let c = path(op.path)?;
                let e = stat_entry(cwd, &c, &mut t.statx, 0);
                t.cpath = Some(c);
                e
            }
            OpKind::Fsync | OpKind::Fdatasync => {
                if !self.supported(opcode::Fsync::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                let flags = if op.kind == OpKind::Fdatasync { types::FsyncFlags::DATASYNC } else { types::FsyncFlags::empty() };
                opcode::Fsync::new(f).flags(flags).build()
            }
            OpKind::Unlink | OpKind::Rmdir => {
                if !self.supported(opcode::UnlinkAt::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let c = path(op.path)?;
                let flags = if op.kind == OpKind::Rmdir { libc::AT_REMOVEDIR } else { 0 };
                let e = opcode::UnlinkAt::new(cwd, c.as_ptr()).flags(flags).build();
                t.cpath = Some(c);
                e
            }
            // no opcode takes a path: issued inline, as the application would call it
            OpKind::Truncate | OpKind::Access => return Ok(self.inline_op(sh, t, op)),
            OpKind::Ftruncate => {
                if !self.supported(opcode::Ftruncate::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                opcode::Ftruncate::new(f, op.len as u64).build()
            }
            OpKind::Fallocate => {
                if !self.supported(opcode::Fallocate::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let f = try_fd!(t);
                opcode::Fallocate::new(f, op.len as u64).offset(op.offset as u64).mode(op.aux as i32).build()
            }
            OpKind::Mkdir => {
                if !self.supported(opcode::MkDirAt::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let c = path(op.path)?;
                let e = opcode::MkDirAt::new(cwd, c.as_ptr()).mode(op.aux as libc::mode_t).build();
                t.cpath = Some(c);
                e
            }
            OpKind::Rename => {
                if !self.supported(opcode::RenameAt::CODE) {
                    return Ok(self.inline_op(sh, t, op));
                }
                let c1 = path(op.path)?;
                let c2 = path(op.path2.unwrap_or(""))?;
                let e = opcode::RenameAt::new(cwd, c1.as_ptr(), cwd, c2.as_ptr()).build();
                t.cpath = Some(c1);
                t.cpath2 = Some(c2);
                e
            }
        };
        self.push(entry.user_data(t.id as u64))?;
        // a poll thread that is awake (`SQPOLL`) takes the entry as it is put there, and
        // `t.started` stands; a ring without one, or one asleep, waits for the loop's enter
        if self.ring.params().is_setup_sqpoll() && !self.ring.submission().need_wakeup() {
            t.started = Instant::now();
        } else {
            self.stamps.queue(t.id as u64);
        }
        self.in_flight += 1;
        self.in_flight_peak = self.in_flight_peak.max(self.in_flight);
        Ok(Issued::Pending)
    }

    fn complete(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op, res: i32) -> std::io::Result<i64> {
        t.cpath = None;
        t.cpath2 = None;
        t.fd = None;
        if let Some(c) = t.buf.take() {
            self.pool.put(c);
        }
        let round = t.round.take();
        if res < 0 {
            return Err(std::io::Error::from_raw_os_error(-res));
        }
        match op.kind {
            OpKind::Open => {
                let fd = unsafe { OwnedFd::from_raw_fd(res) };
                t.a.opened(sh, op.path, op.aux, OpenFile::from(fd));
                Ok(0)
            }
            OpKind::Read => {
                let n = res as i64;
                match round {
                    Some(lo) => Ok((n - (op.offset - lo)).clamp(0, op.issue_len())),
                    None => Ok(n),
                }
            }
            OpKind::Write => Ok(res as i64),
            OpKind::Fstat | OpKind::Stat => Ok(t.statx.stx_size as i64),
            OpKind::Unlink | OpKind::Mkdir | OpKind::Rename | OpKind::Rmdir => Ok(0),
            _ => Ok(0),
        }
    }
}

// ---------------------------------------------------------------- the object engine

/// How an op in flight ended: a completion of the engine's, or the object engine's answer.
enum Completion {
    Kernel(i32),
    Object(crate::object::Answer),
}

/// The bridge from a loop to the object engine (`object.rs`, `DESIGN_REVIEW.md` §3.65): an
/// op whose path lives in an object store is begun on the loop (`object::start`), and what
/// it sends runs on the engine's runtime, whose worker puts the answer here and writes the
/// loop's eventfd, which the loop keeps a read posted on (as for a barrier's release) while
/// any is in flight. The loop then settles each answer on its own thread, so the actor's
/// state is never touched by a worker. A read's buffer is owned by the op while it is in
/// flight, from a pool of the engine's kind (`Pool`; 2026-12-30, RC5: a FIFO, whose small buffers
/// each grew in turn to the largest read, and none was given back).
/// A loop that ends with ops in flight (the run failed) cancels them and waits, a bounded
/// while, for the aborts of the uploads they held (`Drop`): the process would otherwise exit
/// first and leave their parts on the store.
struct Objects {
    done: Arc<Mutex<Vec<(usize, crate::object::Answer)>>>,
    efd: Arc<OwnedFd>,
    in_flight: usize,
    /// The ops in flight, by task.
    spawned: Vec<(usize, crate::object::Spawned)>,
    pool: Pool<Vec<u8>>,
}

impl Drop for Objects {
    fn drop(&mut self) {
        if self.in_flight == 0 {
            return;
        }
        for (_, s) in self.spawned.drain(..) {
            s.cancel();
        }
        crate::object::aborts();
    }
}

impl Objects {
    fn new(efd: Arc<OwnedFd>, target: usize) -> Self {
        Objects { done: Arc::new(Mutex::new(Vec::new())), efd, in_flight: 0, spawned: Vec::new(), pool: Pool::new(target) }
    }

    fn issue(&mut self, sh: &Shared, t: &mut TaskIo, op: &Op, store: &Arc<crate::object::Store>, rest: String) -> Issued {
        use crate::object::{Sink, Step};
        // the buffer is the runner's, taken before the op's clock starts
        let (mut sink, mut held) = (None, 0);
        if op.kind == OpKind::Read {
            let len = op.issue_len() as usize;
            match self.pool.get(len) {
                Ok(v) => (held, sink) = (v.len(), Some(Sink::Owned(v, len))),
                Err(e) => return Issued::Done(Err(e), 0),
            }
        }
        // and a write's bytes made, as on POSIX (`run::issue_timed`)
        let made = (op.kind == OpKind::Write).then(|| crate::object::make(&mut t.a, op));
        t.started = Instant::now();
        match crate::object::start(store, rest, sh, &mut t.a, op, sink, made) {
            // a read answered without a request took its buffer with it
            Step::Done(r) => {
                self.pool.lost(held);
                Issued::Done(r, t.started.elapsed().as_nanos() as u64)
            }
            Step::Send(f) => {
                let (done, efd, id) = (self.done.clone(), self.efd.clone(), t.id);
                let spawned = crate::object::spawn(
                    f,
                    Box::new(move |answer| {
                        done.lock().unwrap().push((id, answer));
                        let one = 1u64;
                        // SAFETY: an eventfd takes an 8-byte count; `efd` lives while this does
                        unsafe { libc::write(efd.as_raw_fd(), &one as *const u64 as *const libc::c_void, 8) };
                    }),
                );
                let spawned = match spawned {
                    Ok(s) => s,
                    Err(e) => {
                        self.pool.lost(held);
                        return Issued::Done(Err(e), t.started.elapsed().as_nanos() as u64);
                    }
                };
                self.spawned.push((id, spawned));
                self.in_flight += 1;
                Issued::Pending
            }
        }
    }

    /// The answers that have come back.
    fn take(&mut self) -> Vec<(usize, crate::object::Answer)> {
        let got = std::mem::take(&mut *self.done.lock().unwrap());
        self.in_flight -= got.len();
        self.spawned.retain(|(id, _)| !got.iter().any(|(g, _)| g == id));
        got
    }

    fn settle(&mut self, t: &mut TaskIo, op: &Op, answer: crate::object::Answer) -> std::io::Result<i64> {
        let (r, buf) = crate::object::settle(&mut t.a, op, answer);
        if let Some(v) = buf {
            self.pool.put(v);
        }
        r
    }
}

/// The engine of a loop with no POSIX API: a run of S3 names alone under `--s3 async`.
/// Every op goes to the object engine, so this carries none; it only waits for the loop's
/// eventfd (`ppoll(2)`), which the runtime's workers write, or for the next timer.
pub(crate) struct WaitIo {
    efd: Option<RawFd>,
}

impl Engine for WaitIo {
    fn issue(&mut self, _: &Shared, _: &mut TaskIo, op: &Op) -> Result<Issued> {
        bail!("{} {}: a POSIX op on a loop with no POSIX API (every name of the abstract is `protocol: s3`)", op.kind.name(), op.path)
    }

    fn complete(&mut self, _: &Shared, _: &mut TaskIo, op: &Op, _: i32) -> std::io::Result<i64> {
        unreachable!("{} {}: no op is in flight on a loop with no POSIX API", op.kind.name(), op.path)
    }

    fn in_flight(&self) -> usize {
        0
    }

    fn post_wake(&mut self, efd: RawFd, _: *mut u64) -> Result<()> {
        self.efd = Some(efd);
        Ok(())
    }

    fn wait(&mut self, timeout: Duration, out: &mut Vec<(u64, i32)>) -> Result<()> {
        let Some(efd) = self.efd else {
            std::thread::sleep(timeout);
            return Ok(());
        };
        let mut p = libc::pollfd { fd: efd, events: libc::POLLIN, revents: 0 };
        // `ppoll`, to the ns: `poll`'s whole ms made a timer under 1 ms `poll(0)`, and the loop
        // spun a CPU to it (taken from the host under test and the runtime's workers); 0 is a
        // timer due already, a poll that does not sleep
        let ts = libc::timespec { tv_sec: timeout.as_secs().min(i32::MAX as u64) as libc::time_t, tv_nsec: timeout.subsec_nanos() as libc::c_long };
        // SAFETY: one live pollfd and timespec; no signal mask
        let n = unsafe { libc::ppoll(&mut p, 1, &ts, std::ptr::null()) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            return if e.raw_os_error() == Some(libc::EINTR) { Ok(()) } else { Err(e).context("ppoll") };
        }
        if n > 0 {
            // take the count, so the next poll waits for the next write
            let mut v = 0u64;
            unsafe { libc::read(efd, &mut v as *mut u64 as *mut libc::c_void, 8) };
            self.efd = None;
            out.push((EFD, 0));
        }
        Ok(())
    }
}

/// Run this host's instances over loops of `WaitIo`; returns how many loop threads ran.
pub(crate) fn run_s3(model: &'static Model<'static>, sh: &Arc<Shared>, counts: &[(&'static str, i64)], ranges: &[(i64, i64)], ran: &mut Ran) -> Result<usize> {
    let per = spread(sh, counts, ranges);
    let loops = per.len();
    let start = crate::run::StartGate::new(loops);
    let refused = |e| {
        start.call_off();
        crate::run::no_thread(sh, "an event loop", e)
    };
    std::thread::scope(|s| {
        let mut first: Option<anyhow::Error> = None;
        let handles: Vec<_> = per
            .into_iter()
            .enumerate()
            .map_while(|(i, insts)| {
                let (sh, start) = (sh.clone(), &start);
                std::thread::Builder::new()
                    .name(format!("s3 loop {i}"))
                    .spawn_scoped(s, move || {
                        let r = Loop::with(sh.clone(), i, WaitIo { efd: None }).and_then(|mut l| {
                            let began = l.warm(model, &insts, start)?;
                            l.run(model, insts)?;
                            Ok((began, Instant::now()))
                        });
                        if r.is_err() {
                            sh.aborted.store(true, Ordering::Relaxed);
                            start.call_off();
                        }
                        r
                    })
                    // no loop after one refused: one could wait for a first that is not there
                    .map_err(|e| first = Some(refused(e)))
                    .ok()
            })
            .collect();
        for h in handles {
            match h.join() {
                Ok(Ok(span)) => ran.add(span),
                Ok(Err(e)) => {
                    crate::run::keep_cause(&mut first, e);
                }
                Err(_) => {
                    crate::run::keep_cause(&mut first, anyhow!("an event loop panicked"));
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(loops),
        }
    })
}

/// Issue `op` through the object engine when its path lives in an object store, through the
/// loop's engine otherwise.
fn issue<E: Engine>(io: &mut E, objects: &mut Objects, sh: &Shared, t: &mut TaskIo, op: &Op) -> Result<Issued> {
    match sh.opts.endpoints.object(op.path) {
        Some((store, rest)) => Ok(objects.issue(sh, t, op, &store, rest)),
        None => io.issue(sh, t, op),
    }
}

// ---------------------------------------------------------------- the loop

pub(crate) struct Loop<E: Engine> {
    sh: Arc<Shared>,
    index: usize,
    pub(crate) io: E,
    tasks: Vec<Task>,
    /// Slots of ended sub-actors, for the next fork (`add_task`, `end_child`).
    free: Vec<usize>,
    runnable: VecDeque<usize>,
    timers: BinaryHeap<Reverse<(Instant, usize)>>,
    chans: Vec<Chan>,
    chan_names: HashMap<(usize, String), usize>,
    /// Forks made so far on this loop, numbering each (`ActorState::fork`).
    forks: u64,
    barrier_waiters: Vec<usize>,
    /// The `trace` instances begun on this loop.
    traces: Vec<TraceInst>,
    /// The `trace` instances that have ended, their slots to use again.
    traces_free: Vec<usize>,
    efd: Arc<OwnedFd>,
    efd_buf: Box<u64>,
    efd_posted: bool,
    /// The object engine's ops in flight from this loop.
    objects: Objects,
    hooks: Hooks,
    /// Its tasks at a hook.
    hooked: usize,
    live: usize,
    /// The turn's number, and the tasks past their bound in it (`TURN_STEPS`, `TURN_INLINE_NS`).
    turn: u64,
    later: Vec<usize>,
    /// When `serve` next looks for an instance no task of which can go on (`stuck_instance`).
    next_scan: Instant,
}

impl Loop<LoopIo> {
    /// Build the loop's ring with the knobs of `RunOpts::uring` (`attach`: the ring whose
    /// `SQPOLL` thread to share) and cap its io-wq; returns the caps the kernel had before.
    fn new(sh: Arc<Shared>, index: usize, attach: Option<RawFd>) -> Result<(Self, Option<[u32; 2]>)> {
        let k = &sh.opts.uring;
        let mut b = IoUring::builder();
        b.setup_cqsize(4096);
        if let Some(idle) = k.sqpoll_idle_ms {
            b.setup_sqpoll(idle);
        }
        if let Some(fd) = attach {
            b.setup_attach_wq(fd);
        }
        if k.defer_taskrun {
            b.setup_single_issuer().setup_defer_taskrun();
        }
        if k.coop_taskrun {
            b.setup_coop_taskrun();
        }
        let ring = b.build(1024).with_context(|| format!("io_uring_setup with {} (is `kernel.io_uring_disabled` set? SQPOLL needs 5.13 unprivileged, DEFER_TASKRUN 6.1)", k.describe()))?;
        // one call reads the kernel's io-wq caps and sets ours: a 0 leaves that cap alone,
        // and the previous values come back in the array. Under SQPOLL the caps go to the
        // poll thread's io-wq, the one that runs this ring's punted ops.
        let mut caps = [k.iowq_max_workers, 0];
        let defaults = match ring.submitter().register_iowq_max_workers(&mut caps) {
            Ok(()) => Some(caps),
            Err(_) if k.iowq_max_workers == 0 => None,
            Err(e) => return Err(e).context("IORING_REGISTER_IOWQ_MAX_WORKERS (needs Linux 5.15)"),
        };
        let mut probe = Probe::new();
        ring.submitter().register_probe(&mut probe).context("io_uring probe")?;
        let supported: Vec<bool> = (0..=255u8).map(|c| probe.is_supported(c)).collect();
        let buf = sh.opts.buffer_bytes;
        let io = LoopIo { ring, inline: sh.backend(), rbuf: Ring::new(buf), wbuf: Ring::new(buf), pool: Pool::new(buf), supported, in_flight: 0, in_flight_peak: 0, efd_pending: false, stamps: Stamps::default() };
        Ok((Loop::with(sh, index, io)?, defaults))
    }
}

impl<E: Engine> Loop<E> {
    /// A loop over `io`, with its eventfd subscribed to the coordinator's releases.
    pub(crate) fn with(sh: Arc<Shared>, index: usize, io: E) -> Result<Self> {
        let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if efd < 0 {
            return Err(std::io::Error::last_os_error()).context("eventfd");
        }
        let efd = Arc::new(unsafe { OwnedFd::from_raw_fd(efd) });
        sh.coord.subscribe(efd.as_raw_fd());
        let objects = Objects::new(efd.clone(), sh.opts.buffer_bytes);
        let hooks = Hooks { done: Default::default(), efd: efd.clone(), out: Vec::new() };
        Ok(Loop {
            io,
            sh,
            index,
            tasks: Vec::new(),
            free: Vec::new(),
            runnable: VecDeque::new(),
            timers: BinaryHeap::new(),
            chans: Vec::new(),
            chan_names: HashMap::new(),
            forks: 0,
            barrier_waiters: Vec::new(),
            traces: Vec::new(),
            traces_free: Vec::new(),
            efd,
            efd_buf: Box::new(0),
            efd_posted: false,
            objects,
            hooks,
            hooked: 0,
            live: 0,
            turn: 0,
            later: Vec::new(),
            next_scan: Instant::now(),
        })
    }

    /// A task in the slot of an ended sub-actor, or a new one. A slot is free only once its
    /// task has ended, which it does with no op in flight and no timer set, so no completion
    /// (`user_data`, the object engine's answers) can name it; a wake left over in a channel's
    /// waiters is a spurious `ready`, which every wait tolerates. `queued` is kept: the old
    /// task may still be in `runnable`, and that entry now runs the new one.
    fn add_task(&mut self, prog: Prog, a: ActorState, inst: Option<usize>, role: Role, active: bool) -> usize {
        let (id, statx, queued) = match self.free.pop() {
            Some(id) => {
                let t = &mut self.tasks[id];
                (id, std::mem::replace(&mut t.io.statx, Box::new(unsafe { std::mem::zeroed() })), t.queued)
            }
            None => (self.tasks.len(), Box::new(unsafe { std::mem::zeroed() }), false),
        };
        let task = Task {
            prog,
            io: TaskIo { id, a, cpath: None, cpath2: None, statx, buf: None, fd: None, round: None, started: Instant::now() },
            inst: inst.unwrap_or(id),
            role,
            wait: Wait::None,
            active,
            queued,
            done: false,
            turn: (0, 0, 0),
            workers_live: 0,
            loaders: Vec::new(),
        };
        if id == self.tasks.len() {
            self.tasks.push(task);
        } else {
            self.tasks[id] = task;
        }
        self.live += 1;
        self.ready(id);
        id
    }

    /// Whether task `id`, which has more to do, has done what it may in this turn; it is then
    /// stepped again in the next.
    fn turn_over(&mut self, id: usize) -> bool {
        let t = &mut self.tasks[id];
        if t.turn.0 != self.turn {
            t.turn = (self.turn, 0, 0);
        }
        if t.turn.1 < TURN_STEPS && t.turn.2 < TURN_INLINE_NS {
            t.turn.1 += 1;
            return false;
        }
        if !t.queued {
            t.queued = true;
            self.later.push(id);
        }
        true
    }

    fn aborted(&self) -> Result<()> {
        if self.sh.aborted.load(Ordering::Relaxed) {
            bail!("run aborted: {}", self.sh.coord.abort_reason().unwrap_or_else(|| "another actor failed".into()));
        }
        Ok(())
    }

    fn ready(&mut self, id: usize) {
        let t = &mut self.tasks[id];
        if !t.queued && !t.done {
            t.queued = true;
            self.runnable.push_back(id);
        }
    }

    /// Declare channel `name` of instance `inst`. One declared before under that name (the
    /// last iteration's, which the caller has found finished) is reset in place, unless a task
    /// is still parked on it: then it is closed, its waiters woken to fail, and a new one taken.
    fn declare(&mut self, inst: usize, name: &str, ch: Chan) -> usize {
        if let Some(&old) = self.chan_names.get(&(inst, name.to_string())) {
            if self.chans[old].waiters.is_empty() {
                self.chans[old] = ch;
                return old;
            }
            self.chans[old].closed = true;
            self.wake(old);
        }
        self.chans.push(ch);
        let c = self.chans.len() - 1;
        self.chan_names.insert((inst, name.to_string()), c);
        c
    }

    fn wake(&mut self, chan: usize) {
        let waiters = std::mem::take(&mut self.chans[chan].waiters);
        for id in waiters {
            self.ready(id);
        }
    }

    /// A task in the error of a wait nothing ends: its label and, for a put, what it waits for
    /// in the thread runner's words (`Seqs::put_wait`: its window, or a seq not yet put).
    fn parked_label(&self, id: usize) -> String {
        match self.tasks[id].wait {
            Wait::Chan { chan, what: ChanWait::Put(seq, name), .. } => {
                let c = &self.chans[chan];
                format!("{} on `{name}` waits {}", self.label(id), c.seqs.put_wait(c.capacity, c.next_take, seq))
            }
            _ => self.label(id),
        }
    }

    /// An error of task `id`'s op, said as the thread runner says it: in its actor instance.
    fn in_actor(&self, id: usize, e: anyhow::Error) -> anyhow::Error {
        let a = &self.tasks[id].io.a;
        e.context(format!("actor `{}` instance {}", a.template, a.actor))
    }

    fn label(&self, id: usize) -> String {
        match &self.tasks[id].prog {
            Prog::Vm(vm) => {
                let (_, ctx) = vm.current();
                let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
                format!("{}#{} [{}]", ctx.template, ctx.actor, idx.join(","))
            }
            Prog::Lane(l) => l.label(),
            Prog::Tl(_) => format!("{}#{} timeline", self.tasks[id].io.a.template, self.tasks[id].io.a.actor),
            Prog::XLane { rec, .. } => format!("{}#{} timeline lane{}", self.tasks[id].io.a.template, self.tasks[id].io.a.actor, rec.as_ref().map_or(String::new(), |r| format!(" {} {}", r.op().kind.name(), r.path))),
            Prog::Ended => format!("ended task {id}"),
        }
    }

    /// The task of an instance's main line, or of its timeline.
    fn add_instance(&mut self, model: &'static Model<'static>, template: &'static str, actor: i64, count: i64) -> usize {
        let a = ActorState::new(&self.sh, template, actor, true, None, 0);
        let body = &model.ast.actors[template].body;
        if crate::ast::body_has_timeline(body) {
            let mut plan = crate::plan::Plan::new(model, template, actor, count);
            plan.order_from_run();
            let feed = crate::order::Feed::new(self.sh.opts.timeline.order_log.as_deref(), model.ast, template, actor);
            let mut ex = crate::exec::Exec::new();
            ex.configure(&self.sh.opts.timeline);
            let d = TlDrive { plan, ex, ahead: None, start: None, lanes: Vec::new(), own: None, keep: crate::exec::RETIRE_FLOOR, timer: None, stopping: false, feed, around: None, planned: false };
            return self.add_task(Prog::Tl(Box::new(d)), a, None, Role::Main, true);
        }
        let mut vm = Vm::new(model, template, actor, count);
        vm.start(body);
        self.add_task(Prog::Vm(vm), a, None, Role::Main, true)
    }

    /// Takes the buffers the first ops of these instances need, then waits at `start` for the
    /// other loops, and says when the run's time began for this one. Whatever goes wrong in the
    /// look at them is the run's to meet and say where it stands, as on a thread (`Runner::ready`).
    pub(crate) fn warm(&mut self, model: &'static Model<'static>, insts: &[(&'static str, i64, i64)], start: &crate::run::StartGate) -> Result<Instant> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (posix, object) = crate::run::loop_buffers(&self.sh, model, insts);
            let _ = self.io.fill(&posix);
            let _ = self.objects.pool.fill(&object);
        }));
        if !start.wait() {
            return Err(self.sh.abort_error());
        }
        Ok(Instant::now())
    }

    pub(crate) fn run(&mut self, model: &'static Model<'static>, insts: Vec<(&'static str, i64, i64)>) -> Result<()> {
        for (template, actor, count) in insts {
            self.add_instance(model, template, actor, count);
        }
        // a panic is this loop's error, as an actor thread's is: its caller sets the abort flag,
        // so no other loop waits at a barrier for it, and the requests are drained below before
        // their buffers go (2026-12-29, RC2)
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.serve())).unwrap_or_else(|p| Err(crate::run::panicked(p).context(format!("event loop {}", self.index))));
        self.sh.coord.unsubscribe(self.efd.as_raw_fd());
        // a loop that failed returns with its other tasks' requests still in the kernel
        let ids: Vec<u64> = (0..self.tasks.len()).filter(|&i| matches!(self.tasks[i].wait, Wait::Io)).map(|i| i as u64).collect();
        if let Err(e) = self.io.drain(&ids) {
            // the kernel may still write into what the requests name: keep it all
            std::mem::forget(std::mem::take(&mut self.tasks));
            std::mem::forget(std::mem::replace(&mut self.efd_buf, Box::new(0)));
            return r.and(Err(e.context("draining the event loop")));
        }
        self.efd_posted = false;
        r
    }

    fn serve(&mut self) -> Result<()> {
        loop {
            self.aborted()?;
            self.turn += 1;
            while let Some(id) = self.runnable.pop_front() {
                self.aborted()?;
                self.tasks[id].queued = false;
                if !self.tasks[id].done {
                    self.step(id).map_err(|e| self.in_actor(id, e))?;
                }
            }
            self.runnable.extend(self.later.drain(..));
            if self.live == 0 {
                return Ok(());
            }
            if (!self.barrier_waiters.is_empty() || self.objects.in_flight > 0 || self.hooked > 0) && !self.efd_posted {
                self.io.post_wake(self.efd.as_raw_fd(), &mut *self.efd_buf as *mut u64)?;
                self.efd_posted = true;
            }
            if self.runnable.is_empty() && self.io.in_flight() == 0 && self.timers.is_empty() && !self.efd_posted {
                let parked: Vec<String> = (0..self.tasks.len()).filter(|i| !self.tasks[*i].done).map(|i| self.parked_label(i)).collect();
                bail!("event loop {}: {} actor(s) wait on channels or trace order nothing will complete: {}", self.index, parked.len(), parked.join(", "));
            }
            let now = Instant::now();
            if now >= self.next_scan {
                self.next_scan = now + IDLE;
                self.stuck_instance()?;
            }
            let timeout = match self.timers.peek() {
                _ if !self.runnable.is_empty() => Duration::ZERO,
                Some(Reverse((t, _))) => t.saturating_duration_since(now).min(IDLE),
                None => IDLE,
            };
            let mut cqes: Vec<(u64, i32)> = Vec::new();
            self.io.wait(timeout, &mut cqes)?;
            // one instant for every completion found: judging one is not the next one's time
            let found = Instant::now();
            let (io, tasks) = (&mut self.io, &mut self.tasks);
            io.submitted(&mut |id, at| tasks[id as usize].io.started = at);
            for (ud, res) in cqes {
                if ud == EFD {
                    self.efd_posted = false;
                } else {
                    self.complete(ud as usize, Completion::Kernel(res), found).map_err(|e| self.in_actor(ud as usize, e))?;
                }
            }
            if self.objects.in_flight > 0 {
                let answers = self.objects.take();
                let found = Instant::now();
                for (id, answer) in answers {
                    self.complete(id, Completion::Object(answer), found).map_err(|e| self.in_actor(id, e))?;
                }
            }
            if self.hooked > 0 {
                for (id, name, took) in self.hooks.take() {
                    self.hooked -= 1;
                    self.tasks[id].wait = Wait::None;
                    self.tasks[id].io.a.called(name, took).map_err(|e| self.in_actor(id, e))?;
                    self.ready(id);
                }
            }
            let now = Instant::now();
            while let Some(Reverse((t, id))) = self.timers.peek() {
                if *t > now {
                    break;
                }
                let id = *id;
                self.timers.pop();
                self.tasks[id].wait = Wait::None;
                self.tasks[id].io.a.compute_end();
                self.ready(id);
            }
            if !self.barrier_waiters.is_empty() {
                let waiters = std::mem::take(&mut self.barrier_waiters);
                for id in waiters {
                    let Wait::Barrier { scope, generation, since } = self.tasks[id].wait else { continue };
                    if self.sh.coord.released(scope, generation) {
                        let t = &mut self.tasks[id];
                        t.io.a.st.barriers += 1;
                        t.io.a.st.barrier_wait_ns += since.elapsed().as_nanos() as u64;
                        t.wait = Wait::None;
                        self.ready(id);
                    } else {
                        self.barrier_waiters.push(id);
                    }
                }
            }
        }
    }

    /// An instance every task of which waits on its own channels, sub-actors, or trace order
    /// is an error, whatever the loop's other instances do: channels and trace tables are per
    /// instance, so only a task of the instance could end such a wait. The loop's check above
    /// sees only the loop as a whole, and a barrier waiter or an object request keeps it from
    /// looking, so a sibling at a barrier the stuck one must reach waited with it forever
    /// (2026-10-15, RC1 review; the thread runner's `Watch` judges per instance alike). A task
    /// with an op in flight, a timer, a barrier, or a step pending counts as able to go on.
    /// Called once `runnable` is drained, every IDLE.
    fn stuck_instance(&self) -> Result<()> {
        // per instance (its main task's slot): 1 a task parked, 2 a task able to go on
        let mut seen = vec![0u8; self.tasks.len()];
        for t in self.tasks.iter().filter(|t| !t.done) {
            let parked = !t.queued && matches!(t.wait, Wait::Chan { .. } | Wait::JoinParallel { .. } | Wait::JoinLoaders | Wait::Trace);
            seen[t.inst] = seen[t.inst].max(if parked { 1 } else { 2 });
        }
        let Some(inst) = seen.iter().position(|&s| s == 1) else { return Ok(()) };
        let parked: Vec<String> = (0..self.tasks.len()).filter(|&i| !self.tasks[i].done && self.tasks[i].inst == inst).map(|i| self.parked_label(i)).collect();
        bail!("event loop {}: {} actor(s) wait on channels or trace order nothing will complete: {}", self.index, parked.len(), parked.join(", "));
    }

    /// A completion for task `id`, found at `found`.
    fn complete(&mut self, id: usize, c: Completion, found: Instant) -> Result<()> {
        let t = &mut self.tasks[id];
        let ns = found.saturating_duration_since(t.io.started).as_nanos() as u64;
        let (io, objects, sh) = (&mut self.io, &mut self.objects, &self.sh);
        let done = |t: &mut TaskIo, op: &Op| match c {
            Completion::Kernel(res) => io.complete(sh, t, op, res),
            Completion::Object(answer) => objects.settle(t, op, answer),
        };
        match &t.prog {
            Prog::Vm(vm) => {
                let (op, ctx) = vm.current();
                let r = done(&mut t.io, &op);
                t.io.a.settle(&op, &ctx, r, ns)?;
                t.wait = Wait::None;
                self.ready(id);
            }
            Prog::Lane(l) => {
                let r = {
                    let b = l.built();
                    done(&mut t.io, &b.op)
                };
                t.wait = Wait::None;
                match self.lane_finish(id, r, ns)? {
                    Advance::Ended => self.finished(id)?,
                    _ => self.ready(id),
                }
            }
            Prog::XLane { coord, rec } => {
                let coord = *coord;
                let r = rec.as_ref().expect("an executor lane's completion is of its record");
                let op = r.op();
                let res = done(&mut t.io, &op);
                let answer = crate::run::answer_of(&res);
                t.io.a.settle(&op, &r.ctx(), res, ns)?;
                let seq = r.seq;
                t.prog = Prog::XLane { coord, rec: None };
                t.wait = Wait::None;
                if let Prog::Tl(d) = &mut self.tasks[coord].prog {
                    d.completed(seq, found, ns, answer.as_deref())?;
                }
                self.ready(coord);
            }
            Prog::Tl(_) | Prog::Ended => unreachable!("a completion for a task with no op"),
        }
        Ok(())
    }

    /// A timeline's task (`exec.rs`): the planner pulled a horizon ahead, the records due issued
    /// on their lanes' tasks, a timer for the next one; the end once every lane has ended.
    fn step_tl(&mut self, id: usize) -> Result<()> {
        loop {
            // an op around it is in flight: its completion steps this task again
            if matches!(&self.tasks[id].prog, Prog::Tl(d) if d.around.is_some()) || self.turn_over(id) {
                return Ok(());
            }
            let t = &mut self.tasks[id];
            let Prog::Tl(d) = &mut t.prog else { unreachable!() };
            let d = &mut **d;
            if d.planned && d.start.is_none() {
                d.start = Some(Instant::now());
            }
            let now = d.start.map_or(0, |t0| t0.elapsed().as_nanos() as i64);
            if d.timer.is_some_and(|w| w <= Instant::now()) {
                d.timer = None;
            }
            if d.ahead.is_none() && !d.plan.ended() && !d.stopping {
                d.ahead = d.plan.pull(now)?;
            }
            let mut around = None;
            while let Some(p) = d.ahead.take() {
                if crate::exec::due_at(&p).map_or(!d.ex.idle(), |at| at > now.saturating_add(HORIZON_NS)) {
                    d.ahead = Some(p);
                    break;
                }
                // around the timeline: alone, before time zero or after the last lane's end
                let p = match p {
                    crate::plan::Planned::Op(r) if r.outside => {
                        around = Some(r);
                        break;
                    }
                    p => p,
                };
                match &p {
                    crate::plan::Planned::Compute { ns, .. } => t.io.a.computed((*ns).max(0) as u64),
                    _ => {}
                }
                d.ex.push(p);
                d.ahead = d.plan.pull(now)?;
            }
            if let Some(r) = around {
                d.around = Some(r.seq);
                d.feed.issued(&r);
                // after the lanes, a file they had is the actor's alone again: its `close` closes it
                let ended: Vec<usize> = d.lanes.iter_mut().filter_map(Option::take).collect();
                for tid in ended {
                    self.end_child(tid, id)?;
                }
                self.issue_x(id, r)?;
                continue; // done inline, or in flight and left to its completion
            }
            // planned time 0 is once the first horizon is planned, as under the thread backends:
            // planning it is aeiou's time, and was every early op's lateness (2026-12-29, RC2)
            let Some(t0) = d.start else {
                d.planned = true;
                self.ready(id);
                return Ok(());
            };
            if d.plan.paths() >= d.keep {
                let (plan, ex) = (&mut d.plan, &d.ex);
                plan.retire(|s| ex.done(s));
                d.keep = (2 * d.plan.paths()).max(crate::exec::RETIRE_FLOOR);
            }
            let recs = if d.stopping { Vec::new() } else { d.ex.poll(now) };
            for r in &recs {
                d.feed.issued(r);
            }
            // a lane that ended gives back its task (its files checked, its counts the timeline's)
            let ended: Vec<usize> = d.ex.take_ended().into_iter().filter_map(|l| d.lanes.get_mut(l).and_then(Option::take)).collect();
            for tid in ended {
                self.end_child(tid, id)?;
            }
            let t = &mut self.tasks[id];
            let Prog::Tl(d) = &mut t.prog else { unreachable!() };
            let d = &mut **d;
            let topts = &self.sh.opts.timeline;
            let ended = d.plan.ended() || d.stopping;
            // a walk waiting on a lane's clock is pulled again then
            let walk = if d.ahead.is_none() && !ended { d.plan.waiting().flatten() } else { None };
            if !d.stopping && d.ex.certain_failure(&topts.watches, ended).is_some() && !topts.keep_going {
                d.stopping = true;
                d.ex.stats.stopped = true;
                d.ahead = None;
            }
            let lead = d.ahead.as_ref().and_then(crate::exec::due_at).map(|at| at - now);
            let label = format!("{}#{}", t.io.a.template, t.io.a.actor);
            self.sh.put_series(&label, d.ex.series_rows(now, lead, false))?;
            if d.stopping && d.ex.in_flight() == 0 {
                t.io.a.st.compute_ns = t.io.a.st.compute_ns.saturating_sub(d.ex.unreached(now) as u64);
                // the ops it issued are judged with the other instances' (RC2)
                d.feed.stop(&d.plan)?;
                let (file, changes) = d.feed.take_gate(self.sh.opts.rank)?;
                t.io.a.st.answer_files.extend(file);
                t.io.a.st.mutations.extend(changes);
                return self.end_tl(id);
            }
            if recs.is_empty() {
                if ended && d.ex.idle() {
                    // the last windows close with the plan
                    d.ex.certain_failure(&topts.watches, true);
                    let (feed, plan) = (&mut d.feed, &mut d.plan);
                    feed.finish(plan)?;
                    let (sum, n) = plan.demand();
                    t.io.a.st.demand = t.io.a.st.demand.wrapping_add(sum);
                    t.io.a.st.demands += n;
                    t.io.a.st.tally.add(&plan.take_tally());
                    let (file, changes) = feed.take_gate(self.sh.opts.rank)?;
                    t.io.a.st.answer_files.extend(file);
                    t.io.a.st.mutations.extend(changes);
                    return self.end_tl(id);
                }
                // the timeline's last lane has just ended, and an op after it is held
                if d.ahead.as_ref().is_some_and(|p| crate::exec::due_at(p).is_none()) && d.ex.idle() {
                    continue;
                }
                let wake = [d.ex.next_wake(), walk, d.ahead.as_ref().and_then(crate::exec::due_at).map(|at| at.saturating_sub(HORIZON_NS))].into_iter().flatten().min();
                match wake {
                    Some(w) => {
                        let at = t0 + Duration::from_nanos(w.max(0) as u64);
                        if d.timer.is_none_or(|x| at < x) {
                            d.timer = Some(at);
                            self.timers.push(Reverse((at, id)));
                        }
                    }
                    None if d.ex.in_flight() == 0 => bail!("timeline stopped: {}", d.ex.stuck().unwrap_or_else(|| "no lane able to go on".into())),
                    None => {}
                }
                return Ok(());
            }
            let mut inline = false;
            for r in recs {
                inline |= self.issue_x(id, r)?;
            }
            if !inline {
                // the next completion steps this task again; a timer may be due before it
                let t = &mut self.tasks[id];
                let Prog::Tl(d) = &mut t.prog else { unreachable!() };
                let walk = if d.ahead.is_none() && !d.plan.ended() && !d.stopping { d.plan.waiting().flatten() } else { None };
                if let Some(w) = [d.ex.next_wake(), walk, d.ahead.as_ref().and_then(crate::exec::due_at).map(|at| at.saturating_sub(HORIZON_NS))].into_iter().flatten().min() {
                    let at = t0 + Duration::from_nanos(w.max(0) as u64);
                    if d.timer.is_none_or(|x| at < x) {
                        d.timer = Some(at);
                        self.timers.push(Reverse((at, id)));
                    }
                }
                return Ok(());
            }
        }
    }

    /// Issue record `r` on its executor lane's task (made when the lane first has an op);
    /// `true` when it completed inline (the executor then has more to give at once).
    fn issue_x(&mut self, coord: usize, r: crate::plan::Record) -> Result<bool> {
        let sh = self.sh.clone();
        let lane = if r.outside { None } else { Some(r.lane) };
        let (task, own) = {
            let Prog::Tl(d) = &self.tasks[coord].prog else { unreachable!() };
            (lane.map_or(d.own, |l| d.lanes.get(l).copied().flatten()), d.own)
        };
        let task = match task {
            Some(t) => t,
            None => {
                // with the files the actor had open where the timeline begins (2026-12-30)
                let a = self.tasks[own.unwrap_or(coord)].io.a.child(&sh, 0);
                let tid = self.add_task(Prog::XLane { coord, rec: None }, a, Some(coord), Role::Parallel { parent: coord }, true);
                let Prog::Tl(d) = &mut self.tasks[coord].prog else { unreachable!() };
                match lane {
                    None => d.own = Some(tid),
                    Some(lane) => {
                        if d.lanes.len() <= lane {
                            d.lanes.resize(lane + 1, None);
                        }
                        d.lanes[lane] = Some(tid);
                    }
                }
                tid
            }
        };
        let Task { prog, io, wait, .. } = &mut self.tasks[task];
        *prog = Prog::XLane { coord, rec: Some(r) };
        let Prog::XLane { rec: Some(r), .. } = &*prog else { unreachable!() };
        let op = r.op();
        io.a.check_align(&sh, &op)?;
        match issue(&mut self.io, &mut self.objects, &sh, io, &op)? {
            Issued::Done(res, ns) => {
                let at = Instant::now();
                let answer = crate::run::answer_of(&res);
                io.a.settle(&op, &r.ctx(), res, ns)?;
                let seq = r.seq;
                *prog = Prog::XLane { coord, rec: None };
                let Prog::Tl(d) = &mut self.tasks[coord].prog else { unreachable!() };
                d.completed(seq, at, ns, answer.as_deref())?;
                self.tasks[coord].turn.1 += 1;
                self.tasks[coord].turn.2 += ns;
                Ok(true)
            }
            Issued::Pending => {
                *wait = Wait::Io;
                Ok(false)
            }
        }
    }

    /// A timeline has ended: its lanes' counts go to its task, which ends as a main line does.
    fn end_tl(&mut self, id: usize) -> Result<()> {
        let lanes: Vec<usize> = {
            let t = &mut self.tasks[id];
            let Prog::Tl(d) = &mut t.prog else { unreachable!() };
            let label = format!("{}#{}", t.io.a.template, t.io.a.actor);
            self.sh.put_series(&label, d.ex.series_rows(0, None, true))?;
            t.io.a.st.add_timeline(&d.ex.finish());
            d.lanes.iter().flatten().copied().chain(d.own).collect()
        };
        let mut r = Ok(());
        for l in lanes {
            r = r.and(self.end_child(l, id));
        }
        self.tasks[id].active = false;
        r.and(self.finished(id))
    }

    /// A task parked on a channel tries again. `Ok(true)`: it may go on.
    fn retry_chan(&mut self, id: usize) -> Result<bool> {
        let Wait::Chan { chan, what, since } = self.tasks[id].wait else { return Ok(true) };
        match what {
            ChanWait::Begin(b) => match self.chans[chan].try_begin(b) {
                Ok(true) => {
                    let t = &mut self.tasks[id];
                    t.vm().start_sub(b);
                    t.active = true;
                }
                Ok(false) => {
                    self.chans[chan].waiters.push(id);
                    return Ok(false);
                }
                Err(_) => {
                    // closed by the consumer: this worker is done
                    let t = &mut self.tasks[id];
                    if let Role::Worker { ref mut b, batches, .. } = t.role {
                        *b = batches;
                    }
                }
            },
            ChanWait::Put(seq, name) => {
                if !self.chans[chan].try_put(seq).with_context(|| format!("{} put {seq} on `{name}`", self.label(id)))? {
                    self.chans[chan].waiters.push(id);
                    return Ok(false);
                }
                self.tasks[id].io.a.st.puts += 1;
                self.wake(chan);
            }
            ChanWait::Take => {
                let got = self.chans[chan].try_take().with_context(|| format!("{} take", self.label(id)))?;
                if got.is_none() {
                    self.chans[chan].waiters.push(id);
                    return Ok(false);
                }
                self.tasks[id].io.a.took(since.elapsed().as_nanos() as u64);
                self.wake(chan);
            }
        }
        self.tasks[id].wait = Wait::None;
        Ok(true)
    }

    /// Advance task `id` until it blocks or ends.
    fn step(&mut self, id: usize) -> Result<()> {
        match self.tasks[id].prog {
            Prog::Lane(_) => return self.step_lane(id),
            Prog::Tl(_) => return self.step_tl(id),
            // an executor lane is issued by its timeline's task
            Prog::XLane { .. } => return Ok(()),
            _ => {}
        }
        if let Wait::Chan { .. } = self.tasks[id].wait {
            if !self.retry_chan(id)? {
                return Ok(());
            }
        }
        loop {
            if !matches!(self.tasks[id].wait, Wait::None) || self.turn_over(id) {
                return Ok(());
            }
            if !self.tasks[id].active {
                // between walks: a worker needs its next batch; anything else has ended
                match self.tasks[id].role {
                    Role::Worker { .. } => {
                        if !self.worker_next(id)? {
                            return Ok(());
                        }
                        continue;
                    }
                    _ => return self.finished(id),
                }
            }
            let sh = self.sh.clone();
            let t = &mut self.tasks[id];
            let Prog::Vm(vm) = &mut t.prog else { unreachable!("a lane stepped as a VM") };
            let ev = vm.next()?;
            if !matches!(ev, Some(Event::Control(Control::Compute { .. }, _))) {
                // only consecutive computes are paced from one another (`ActorState::pace`)
                t.io.a.pace = None;
            }
            match ev {
                None => {
                    t.active = false;
                    if let Role::Worker { chan, ref mut b, workers, .. } = t.role {
                        let done = *b;
                        *b += workers;
                        self.chans[chan].end(done);
                        self.wake(chan);
                    }
                }
                Some(Event::Trace(tf, ctx)) => {
                    let base = OwnedCtx::of(&ctx);
                    if self.start_trace(id, tf, base) {
                        return Ok(());
                    }
                }
                Some(Event::Op(op, ctx)) => {
                    t.io.a.check_align(&sh, &op)?;
                    match issue(&mut self.io, &mut self.objects, &sh, &mut t.io, &op)? {
                        Issued::Done(r, ns) => {
                            t.turn.2 += ns;
                            t.io.a.settle(&op, &ctx, r, ns)?
                        }
                        Issued::Pending => {
                            t.wait = Wait::Io;
                            return Ok(());
                        }
                    }
                }
                Some(Event::Control(c, ctx)) => {
                    let inst = t.inst;
                    match c {
                        Control::Compute { ns } => {
                            let ns = ns.max(0) as u64;
                            t.io.a.computed(ns);
                            let scaled = (ns as f64 * sh.opts.time_scale) as u64;
                            if scaled > 0 {
                                t.wait = Wait::Timer;
                                t.io.a.compute_begin();
                                let d = t.io.a.pace(scaled);
                                self.timers.push(Reverse((d, id)));
                                return Ok(());
                            }
                        }
                        // contract 0.41: this instance alone waits for its callout (RC4)
                        Control::Hook { name, scope } => {
                            if t.io.a.claims(scope, &sh.opts) {
                                self.hooks.call(id, name, crate::hook::Place { instance: ctx.actor, rank: sh.opts.rank })?;
                                self.hooked += 1;
                                t.wait = Wait::Hook;
                                return Ok(());
                            }
                        }
                        Control::Emit { .. } => t.io.a.callout(&c, &ctx, &sh.opts)?,
                        Control::Barrier { scope } => {
                            if !t.io.a.main {
                                bail!("barrier `{scope}` inside a sub-actor is not supported");
                            }
                            let since = Instant::now();
                            let generation = sh.coord.arrive(scope)?;
                            if sh.coord.released(scope, generation) {
                                t.io.a.st.barriers += 1;
                            } else {
                                t.wait = Wait::Barrier { scope, generation, since };
                                self.barrier_waiters.push(id);
                                return Ok(());
                            }
                        }
                        Control::Channel { name, capacity, ordered } => {
                            // a channel in a loop is declared again each iteration: the last one is
                            // retired when nothing it delivered is left untaken (`run.rs`)
                            if let Some(&old) = self.chan_names.get(&(inst, name.to_string())) {
                                let left = self.chans[old].done.len();
                                if self.chans[old].total.is_some() {
                                    bail!("channel `{name}` declared twice");
                                } else if left > 0 {
                                    bail!("channel `{name}` declared again with {left} item(s) put and not taken");
                                }
                            }
                            self.declare(inst, name, Chan::new(capacity, ordered, None));
                        }
                        Control::Put { channel, seq } => {
                            let chan = *self.chan_names.get(&(inst, channel.to_string())).ok_or_else(|| anyhow!("put on undeclared channel `{channel}`"))?;
                            self.tasks[id].wait = Wait::Chan { chan, what: ChanWait::Put(seq, channel), since: Instant::now() };
                            if !self.retry_chan(id)? {
                                return Ok(());
                            }
                        }
                        Control::Take { channel } => {
                            let idx: Vec<String> = ctx.indices.iter().map(|i| i.to_string()).collect();
                            let chan = *self.chan_names.get(&(inst, channel.to_string())).ok_or_else(|| anyhow!("{}#{} [{}] take on undeclared channel `{channel}` (a loader declares one under its name)", ctx.template, ctx.actor, idx.join(",")))?;
                            one_taker(&mut self.chans[chan].taker, &t.io.a.fork).with_context(|| format!("{}#{} [{}] take `{channel}`", ctx.template, ctx.actor, idx.join(",")))?;
                            self.tasks[id].wait = Wait::Chan { chan, what: ChanWait::Take, since: Instant::now() };
                            if !self.retry_chan(id)? {
                                return Ok(());
                            }
                        }
                    }
                }
                Some(Event::Span(begin)) => t.io.a.span(&sh, begin),
                Some(Event::Fork(kind)) => {
                    let snap = vm.snapshot();
                    vm.accept_fork();
                    let inst = t.inst;
                    match kind {
                        ForkKind::Parallel { index, width } => {
                            let fork = self.forks;
                            self.forks += 1;
                            let t = &self.tasks[id];
                            let children: Vec<ActorState> = (0..width).map(|k| t.io.a.sub(&sh, 0, fork, index, k)).collect();
                            for (k, a) in children.into_iter().enumerate() {
                                let mut vm = Vm::resume(snap.clone());
                                vm.start_sub(k as i64);
                                self.add_task(Prog::Vm(vm), a, Some(inst), Role::Parallel { parent: id }, true);
                            }
                            if width > 0 {
                                self.tasks[id].wait = Wait::JoinParallel { remaining: width as usize };
                                return Ok(());
                            }
                        }
                        ForkKind::Loader { name, index, workers, prefetch, batches, ordered } => {
                            // a loader in a loop declares its channel again each iteration: the last
                            // one is retired once every batch is taken (its workers have ended)
                            if let Some(&old) = self.chan_names.get(&(inst, name.to_string())) {
                                let ch = &self.chans[old];
                                match ch.total {
                                    Some(total) if ch.next_take == total => {}
                                    Some(total) => bail!("loader `{name}`: a channel of that name exists, {} of its {total} batches taken", ch.next_take),
                                    None => bail!("loader `{name}`: a channel of that name exists"),
                                }
                            }
                            let chan = self.declare(inst, name, Chan::new(workers * prefetch, ordered, Some(batches)));
                            let fork = self.forks;
                            self.forks += 1;
                            let children: Vec<ActorState> = (0..workers).map(|w| self.tasks[id].io.a.sub(&sh, 0, fork, index, w)).collect();
                            for (w, a) in children.into_iter().enumerate() {
                                let w = w as i64;
                                let vm = Vm::resume(snap.clone());
                                self.add_task(Prog::Vm(vm), a, Some(inst), Role::Worker { parent: id, chan, workers, batches, b: w }, false);
                            }
                            let t = &mut self.tasks[id];
                            if !t.loaders.contains(&chan) {
                                t.loaders.push(chan);
                            }
                            t.workers_live += workers as usize;
                        }
                    }
                }
            }
        }
    }

    /// A worker between batches: start the next, park for a slot, or end.
    fn worker_next(&mut self, id: usize) -> Result<bool> {
        let Role::Worker { chan, b, batches, .. } = self.tasks[id].role else { unreachable!() };
        if b >= batches {
            self.finished(id)?;
            return Ok(false);
        }
        self.tasks[id].wait = Wait::Chan { chan, what: ChanWait::Begin(b), since: Instant::now() };
        if !self.retry_chan(id)? {
            return Ok(false);
        }
        // begun, or the channel was closed under it (then `b` is `batches` and the next round ends it)
        Ok(true)
    }

    /// Task `id` has walked its whole body (a main line) or its last batch (a sub-actor).
    fn finished(&mut self, id: usize) -> Result<()> {
        match self.tasks[id].role {
            Role::Main => {
                // close this instance's channels so a worker parked for a slot ends
                let chans: Vec<usize> = self.chan_names.iter().filter(|((i, _), _)| *i == id).map(|(_, c)| *c).collect();
                for c in chans {
                    self.chans[c].closed = true;
                    self.wake(c);
                }
                if self.tasks[id].workers_live > 0 {
                    self.tasks[id].wait = Wait::JoinLoaders;
                    return Ok(());
                }
                self.finalize_main(id)
            }
            Role::Parallel { parent } => {
                if let Prog::Lane(Lane { inst, prog: LaneProg::Lines { .. }, .. }) = &self.tasks[id].prog {
                    let inst = *inst;
                    self.trace_lane_ended(inst);
                }
                let r = self.end_child(id, parent);
                let p = &mut self.tasks[parent];
                if let Wait::JoinParallel { remaining } = p.wait {
                    if remaining <= 1 {
                        p.wait = Wait::None;
                        self.ready(parent);
                    } else {
                        p.wait = Wait::JoinParallel { remaining: remaining - 1 };
                    }
                }
                r
            }
            Role::Worker { parent, .. } => {
                let r = self.end_child(id, parent);
                let p = &mut self.tasks[parent];
                p.workers_live -= 1;
                if p.workers_live == 0 && matches!(p.wait, Wait::JoinLoaders) {
                    self.finalize_main(parent)?;
                }
                r
            }
        }
    }

    /// A sub-actor has ended: its counts go to its parent, and what it holds is dropped now,
    /// as the blocking path's thread drops it when it returns: its VM and its view of the
    /// parent's files (the references that would otherwise keep a file the parent has closed
    /// open until the run ends), and its slot goes to the next fork. An upload it never closed
    /// is its error (`ActorState::unclosed`).
    fn end_child(&mut self, id: usize, parent: usize) -> Result<()> {
        let t = &mut self.tasks[id];
        debug_assert!(!matches!(t.wait, Wait::Io | Wait::Timer), "a sub-actor ended with an op or a timer outstanding");
        t.done = true;
        self.live -= 1;
        let r = t.io.a.unclosed();
        t.io.a.finish_shared(&self.sh);
        let st = std::mem::take(&mut t.io.a.st);
        t.prog = Prog::Ended;
        t.io.a = ActorState::new(&self.sh, t.io.a.template, t.io.a.actor, false, None, 0);
        t.io.fd = None;
        self.free.push(id);
        self.tasks[parent].io.a.st.merge(&st);
        r
    }

    fn finalize_main(&mut self, id: usize) -> Result<()> {
        let t = &mut self.tasks[id];
        t.done = true;
        t.wait = Wait::None;
        self.live -= 1;
        for &c in &t.loaders {
            let ch = &self.chans[c];
            if let Some(total) = ch.total {
                if ch.next_take < total {
                    let name = self.chan_names.iter().find(|(_, v)| **v == c).map(|((_, n), _)| n.clone()).unwrap_or_default();
                    return Err(untaken(&name, ch.next_take, total));
                }
            }
        }
        let r = t.io.a.unclosed();
        t.io.a.finish_shared(&self.sh);
        r
    }
}

// ---------------------------------------------------------------- the `trace` node

impl Task {
    fn vm(&mut self) -> &mut Vm<'static, 'static> {
        match &mut self.prog {
            Prog::Vm(vm) => vm,
            Prog::Lane(_) | Prog::Tl(_) | Prog::XLane { .. } | Prog::Ended => unreachable!("a trace lane, a timeline, or an executor lane has no VM"),
        }
    }
}

/// One `trace` instance under way on this loop: the open table and the path order of
/// `run.rs` (`OpenTable`, `PathOrder`) without their locks, and the lanes parked on them.
struct TraceInst {
    slots: Vec<Slot>,
    /// What of each path the trace changes has completed.
    done: Counts,
    /// Lanes parked on a table of this instance, each woken by what it waits for (`waits.rs`).
    waiters: Waits<usize>,
    /// Lanes not yet ended; at none, the tables go, and with them what the trace left open.
    lanes_left: usize,
}

struct Slot {
    fd: Option<Arc<OpenFile>>,
    /// The open failed in this run (its uses, if any, cannot proceed).
    failed: bool,
    uses_left: usize,
    closes_left: usize,
    /// Uses come after the last close line (`OpenInfo::after`).
    after: bool,
}

impl TraceInst {
    fn new(tf: &TraceFile) -> Self {
        TraceInst {
            slots: tf.opens.iter().map(|o| Slot { fd: None, failed: false, uses_left: o.uses, closes_left: o.closes, after: o.after > 0 }).collect(),
            done: Counts::new(tf.changed.len()),
            waiters: Waits::default(),
            lanes_left: 0,
        }
    }

    /// Path order: what op `g` still waits for, `None` when it may go.
    fn unmet(&self, tf: &TraceFile, g: usize) -> Option<On> {
        tf.deps(g).iter().find_map(|d| self.done.unmet(d))
    }

    /// Op `g`, on open `oid` if any, has completed: the lanes that lets go on, or look again.
    fn completed(&mut self, tf: &TraceFile, g: usize, oid: Option<usize>, open: bool) -> Vec<usize> {
        let mut woken = Vec::new();
        for d in tf.deps(g) {
            for on in self.done.complete(d) {
                woken.extend(self.waiters.take(on));
            }
        }
        // made, for its uses, or the last of them over, for its close
        if let Some(oid) = oid.filter(|&o| open || self.slots[o].uses_left == 0) {
            woken.extend(self.waiters.take(On::Open(oid)));
        }
        woken
    }
}

/// What a lane task runs.
enum LaneProg {
    /// Lane `lane` of the file, its next line `tf.lanes[lane][next]`; `begun` and `end` are
    /// the gap's bookkeeping (whether a line has gone, and where the last one ended).
    Lines { lane: usize, next: usize, begun: bool, end: i64 },
    /// Member `j` of the `submit` on line `line`.
    Member { line: usize, j: usize },
}

/// Where a lane task is in its current line.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Between lines: the next line's gap goes out as `compute`.
    Next,
    /// The gap has elapsed: build the op (or fan a group out).
    Build,
    /// Built; path order.
    Order,
    /// Ordered; the open (or, for a close, its uses), then the engine.
    Acquire,
    /// On the engine.
    InFlight,
    /// A group's members are running as tasks.
    Join,
}

/// The op a lane has under way: enough to build it again at completion (`TraceFile::build`
/// is a function of the line and the position it was built at).
#[derive(Clone, Copy)]
struct Cur {
    line: usize,
    member: Option<usize>,
    /// The op's ordinal in the file (the key of its path order).
    g: usize,
    oid: Option<usize>,
    /// The position a sequential read or write was built at.
    off: i64,
    /// A close: counted against its open's closes already.
    counted: bool,
}

struct Lane {
    tf: Arc<TraceFile>,
    inst: usize,
    base: Arc<OwnedCtx>,
    prog: LaneProg,
    /// The enclosing indices plus `[lane, ordinal of the line]`.
    idx: Vec<i64>,
    /// Positions per open id, for the lane's sequential reads and writes.
    pos: HashMap<usize, i64>,
    stage: Stage,
    cur: Option<Cur>,
}

impl Lane {
    fn line_op<'c>(tf: &'c TraceFile, c: &Cur) -> &'c LineOp {
        match (c.member, &tf.lines[c.line].op) {
            (Some(j), LineOp::Submit { ops }) => &ops[j],
            (None, op) => op,
            _ => unreachable!("a member of a line that is not a group"),
        }
    }

    fn built_of(&self, c: &Cur) -> Built<'_> {
        self.tf.build(Self::line_op(&self.tf, c), |_| c.off)
    }

    /// The op under way, built again.
    fn built(&self) -> Built<'_> {
        self.built_of(self.cur.as_ref().expect("a lane with an op under way"))
    }

    fn lane(&self) -> usize {
        match self.prog {
            LaneProg::Lines { lane, .. } => lane,
            LaneProg::Member { line, .. } => self.tf.lines[line].lane,
        }
    }

    fn label(&self) -> String {
        let idx: Vec<String> = self.idx.iter().map(|i| i.to_string()).collect();
        format!("{}#{} [{}] trace `{}` lane {}", self.base.template, self.base.actor, idx.join(","), self.tf.name, self.lane())
    }
}

/// How a lane's step ended.
enum Advance {
    /// On to the next stage.
    Go,
    /// Parked: a timer, an op on the engine, a join.
    Parked,
    /// Parked on a table of its instance, until this comes.
    Blocked(On),
    /// The lane (or the member) has walked its program.
    Ended,
}

impl<E: Engine> Loop<E> {
    /// `Event::Trace` from task `id`: the instance's tables and one task per lane, which
    /// the task joins as a `parallel` parent does. `false` when the trace has no lane.
    fn start_trace(&mut self, id: usize, tf: Arc<TraceFile>, base: OwnedCtx) -> bool {
        let lanes = tf.lanes();
        if lanes == 0 {
            return false;
        }
        let ti = TraceInst { lanes_left: lanes, ..TraceInst::new(&tf) };
        let inst = match self.traces_free.pop() {
            Some(i) => {
                self.traces[i] = ti;
                i
            }
            None => {
                self.traces.push(ti);
                self.traces.len() - 1
            }
        };
        let base = Arc::new(base);
        let sh = self.sh.clone();
        let parent_inst = self.tasks[id].inst;
        let children: Vec<ActorState> = (0..lanes).map(|_| self.tasks[id].io.a.child(&sh, 0)).collect();
        for (lane, a) in children.into_iter().enumerate() {
            let mut idx = base.indices.clone();
            idx.extend_from_slice(&[lane as i64, 0]);
            let l = Lane { tf: tf.clone(), inst, base: base.clone(), prog: LaneProg::Lines { lane, next: 0, begun: false, end: 0 }, idx, pos: HashMap::new(), stage: Stage::Next, cur: None };
            self.add_task(Prog::Lane(l), a, Some(parent_inst), Role::Parallel { parent: id }, true);
        }
        self.tasks[id].wait = Wait::JoinParallel { remaining: lanes };
        true
    }

    fn lane(&mut self, id: usize) -> &mut Lane {
        match &mut self.tasks[id].prog {
            Prog::Lane(l) => l,
            Prog::Vm(_) | Prog::Tl(_) | Prog::XLane { .. } | Prog::Ended => unreachable!("a VM task stepped as a lane"),
        }
    }

    /// A lane of instance `inst` has ended. With the last, the node has: its tables are dropped,
    /// as the thread backends drop theirs, so a file the trace never closes is closed here and a
    /// trace in a loop holds one execution's.
    fn trace_lane_ended(&mut self, inst: usize) {
        let t = &mut self.traces[inst];
        t.lanes_left -= 1;
        if t.lanes_left == 0 {
            (t.slots, t.done) = (Vec::new(), Counts::new(0));
            self.traces_free.push(inst);
        }
    }

    /// Advance lane task `id` until it parks or ends.
    fn step_lane(&mut self, id: usize) -> Result<()> {
        loop {
            if !matches!(self.tasks[id].wait, Wait::None) || self.turn_over(id) {
                return Ok(());
            }
            match self.lane_advance(id)? {
                Advance::Go => {}
                Advance::Parked => return Ok(()),
                Advance::Blocked(on) => {
                    let inst = self.lane(id).inst;
                    self.tasks[id].wait = Wait::Trace;
                    self.traces[inst].waiters.park(on, id);
                    return Ok(());
                }
                Advance::Ended => return self.finished(id),
            }
        }
    }

    /// One stage of lane task `id`.
    fn lane_advance(&mut self, id: usize) -> Result<Advance> {
        let sh = self.sh.clone();
        let stage = self.lane(id).stage;
        match stage {
            Stage::Next => {
                let t = &mut self.tasks[id];
                let Prog::Lane(l) = &mut t.prog else { unreachable!() };
                match &mut l.prog {
                    LaneProg::Lines { lane, next, begun, end } => {
                        let Some(&li) = l.tf.lanes[*lane].get(*next) else { return Ok(Advance::Ended) };
                        let line = &l.tf.lines[li];
                        let gap = if *begun { line.t - *end } else { line.t };
                        *begun = true;
                        *end = line.t + line.dur;
                        let n = l.idx.len();
                        l.idx[n - 1] = *next as i64;
                        l.stage = Stage::Build;
                        // the gap before the line, as `compute` (`run.rs` `trace_lane`)
                        let ns = gap.max(0) as u64;
                        t.io.a.computed(ns);
                        let scaled = (ns as f64 * sh.opts.time_scale) as u64;
                        if scaled > 0 {
                            t.wait = Wait::Timer;
                            let d = t.io.a.pace(scaled);
                            self.timers.push(Reverse((d, id)));
                            return Ok(Advance::Parked);
                        }
                        Ok(Advance::Go)
                    }
                    LaneProg::Member { .. } => {
                        l.stage = Stage::Build;
                        Ok(Advance::Go)
                    }
                }
            }
            Stage::Build => {
                let t = &mut self.tasks[id];
                let Prog::Lane(l) = &mut t.prog else { unreachable!() };
                let (line_i, member) = match l.prog {
                    LaneProg::Lines { lane, next, .. } => (l.tf.lanes[lane][next], None),
                    LaneProg::Member { line, j } => (line, Some(j)),
                };
                let line = &l.tf.lines[line_i];
                if let (None, LineOp::Submit { ops }) = (member, &line.op) {
                    // a group: its members in flight together as member tasks, joined before
                    // the lane goes on; built at the lane's positions, which they leave alone
                    let n = ops.len();
                    l.stage = Stage::Join;
                    if n == 0 {
                        return Ok(Advance::Go);
                    }
                    let (tf, inst, base, idx, pos) = (l.tf.clone(), l.inst, l.base.clone(), l.idx.clone(), l.pos.clone());
                    let children: Vec<ActorState> = (0..n).map(|_| t.io.a.child(&sh, 0)).collect();
                    let parent_inst = t.inst;
                    for (j, a) in children.into_iter().enumerate() {
                        let m = Lane { tf: tf.clone(), inst, base: base.clone(), prog: LaneProg::Member { line: line_i, j }, idx: idx.clone(), pos: pos.clone(), stage: Stage::Next, cur: None };
                        self.add_task(Prog::Lane(m), a, Some(parent_inst), Role::Parallel { parent: id }, true);
                    }
                    self.tasks[id].wait = Wait::JoinParallel { remaining: n };
                    return Ok(Advance::Parked);
                }
                let lop = match (member, &line.op) {
                    (Some(j), LineOp::Submit { ops }) => &ops[j],
                    (None, op) => op,
                    _ => unreachable!(),
                };
                // `build` asks for the position of the op's own open id only
                let off = lop.fd().map(|fd| l.pos.get(&fd).copied().unwrap_or(0)).unwrap_or(0);
                let b = l.tf.build(lop, |_| off);
                let g = line.g0 + member.unwrap_or(0);
                t.io.a.check_align(&sh, &b.op)?;
                let (oid, pos_after) = (b.oid, b.pos_after);
                if let (Some(fd), Some(p), None) = (oid, pos_after, member) {
                    l.pos.insert(fd, p);
                }
                l.cur = Some(Cur { line: line_i, member, g, oid, off, counted: false });
                l.stage = Stage::Order;
                Ok(Advance::Go)
            }
            Stage::Order => {
                let Prog::Lane(l) = &self.tasks[id].prog else { unreachable!() };
                let g = l.cur.as_ref().expect("built").g;
                if let Some(on) = self.traces[l.inst].unmet(&l.tf, g) {
                    return Ok(Advance::Blocked(on));
                }
                self.lane(id).stage = Stage::Acquire;
                Ok(Advance::Go)
            }
            Stage::Acquire => {
                let t = &mut self.tasks[id];
                let Prog::Lane(l) = &mut t.prog else { unreachable!() };
                let mut c = l.cur.expect("built");
                let inst = &mut self.traces[l.inst];
                let b = l.built_of(&c);
                let kind = b.op.kind;
                match kind {
                    OpKind::Close => {
                        // the descriptor closes with the last close line, after every use
                        // (`OpenTable::close`); an earlier close line is just a line
                        let oid = c.oid.expect("a close has its id");
                        let path: Arc<str> = Arc::from(b.op.path);
                        let s = &mut inst.slots[oid];
                        if !c.counted {
                            s.closes_left = s.closes_left.saturating_sub(1);
                            c.counted = true;
                            l.cur = Some(c);
                        }
                        if s.closes_left > 0 {
                            return self.lane_finish(id, Ok(0), 0);
                        }
                        let open = s.fd.is_some() || s.failed;
                        if (s.uses_left > 0 || !open) && s.after {
                            // the last use closes (`OpenTable::release`)
                            return self.lane_finish(id, Ok(0), 0);
                        }
                        if s.uses_left > 0 || !open {
                            return Ok(Advance::Blocked(On::Open(oid)));
                        }
                        // the engine closes it, as every op's is, lent under its path as a use
                        // is: an object's close sends it (`object.rs`), and dropped, the upload
                        // was discarded and the namespace manifest listed an object the store
                        // never got (RC1 review)
                        match s.fd.take() {
                            Some(fd) => {
                                t.io.a.fds.own.insert(path, fd);
                            }
                            None => return self.lane_finish(id, Ok(0), 0),
                        }
                    }
                    OpKind::Open => {}
                    _ => {
                        if let Some(oid) = c.oid {
                            // the table's descriptor, lent to this task under the op's path
                            // for the engine's `fd(path)`; given back at completion
                            let s = &inst.slots[oid];
                            if s.failed {
                                bail!("{}: open #{oid} of {} {}", l.label(), b.op.path, crate::run::OPEN_FAILED);
                            }
                            let Some(fd) = s.fd.clone() else { return Ok(Advance::Blocked(On::Open(oid))) };
                            b.undirect(&fd, sh.opts.backend.direct())?;
                            t.io.a.fds.own.insert(Arc::from(b.op.path), fd);
                        }
                    }
                }
                let b = l.built_of(&c);
                match issue(&mut self.io, &mut self.objects, &sh, &mut t.io, &b.op)? {
                    Issued::Done(r, ns) => {
                        t.turn.2 += ns;
                        self.lane_finish(id, r, ns)
                    }
                    Issued::Pending => {
                        l.stage = Stage::InFlight;
                        t.wait = Wait::Io;
                        Ok(Advance::Parked)
                    }
                }
            }
            Stage::InFlight => unreachable!("a lane stepped with its op on the engine"),
            Stage::Join => {
                let l = self.lane(id);
                let LaneProg::Lines { next, .. } = &mut l.prog else { unreachable!("a member is one op") };
                *next += 1;
                l.stage = Stage::Next;
                Ok(Advance::Go)
            }
        }
    }

    /// The op under way has its result: give the descriptor back to the table, keep the
    /// tables, settle the op as every op is, and move the lane on.
    fn lane_finish(&mut self, id: usize, r: std::io::Result<i64>, ns: u64) -> Result<Advance> {
        let t = &mut self.tasks[id];
        let Prog::Lane(l) = &mut t.prog else { unreachable!() };
        let c = l.cur.take().expect("an op under way");
        let inst = &mut self.traces[l.inst];
        let b = l.built_of(&c);
        let key: Arc<str> = Arc::from(b.op.path);
        match b.op.kind {
            OpKind::Open => {
                // the descriptor belongs to the table, not to this task's own files
                let oid = c.oid.expect("an open has its id");
                let fd = t.io.a.fds.own.remove(&key);
                let s = &mut inst.slots[oid];
                s.failed = fd.is_none();
                s.fd = fd;
            }
            OpKind::Close => {}
            _ => {
                if let Some(oid) = c.oid {
                    t.io.a.fds.own.remove(&key);
                    let s = &mut inst.slots[oid];
                    s.uses_left = s.uses_left.saturating_sub(1);
                    if s.after && s.uses_left == 0 && s.closes_left == 0 {
                        s.fd.take().map_or(Ok(()), crate::backend::close).map_err(|e| anyhow!("closing open #{oid} of {} after its last use: {e}", b.op.path))?;
                    }
                }
            }
        }
        let woken = inst.completed(&l.tf, c.g, c.oid, b.op.kind == OpKind::Open);
        let ctx = l.base.ctx(&l.idx);
        t.io.a.settle_line(&b.op, b.mapped, &ctx, r, ns)?;
        let ended = match &mut l.prog {
            LaneProg::Lines { next, .. } => {
                *next += 1;
                l.stage = Stage::Next;
                false
            }
            LaneProg::Member { .. } => true,
        };
        for id in woken {
            self.tasks[id].wait = Wait::None;
            self.ready(id);
        }
        Ok(if ended { Advance::Ended } else { Advance::Go })
    }
}

#[cfg(test)]
mod tests {
    use super::{rw_len, Engine, Gate, Issued, Pool, TaskIo, WaitIo};
    use crate::run::Shared;
    use crate::vm::{Op, OpKind};
    use anyhow::Result;
    use std::os::fd::RawFd;
    use std::time::{Duration, Instant};

    #[test]
    fn a_read_or_write_over_max_rw_count_is_issued_at_it_never_at_its_low_32_bits() {
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as i64).max(4096);
        let max = i32::MAX as i64 & !(page - 1);
        assert_eq!(rw_len(4096), 4096);
        assert_eq!(rw_len(max), max);
        assert_eq!(rw_len(max + 1), max);
        assert_eq!(rw_len((1 << 32) + 4096), max, "not 4096");
        assert_eq!(rw_len(1 << 32), max, "not 0");
        assert!(rw_len(i64::MAX) <= u32::MAX as i64);
    }

    /// Loop 0 of few ops ended, its ring closed, before a later loop had built its own on it:
    /// EINVAL, or ENXIO where the number was another file's by then (RC4).
    #[test]
    fn a_ring_is_there_to_attach_to_after_loop_0_has_ended() {
        use std::os::fd::AsRawFd;
        let ring = |attach: Option<RawFd>| {
            let mut b = io_uring::IoUring::<io_uring::squeue::Entry, io_uring::cqueue::Entry>::builder();
            b.setup_sqpoll(50);
            if let Some(fd) = attach {
                b.setup_attach_wq(fd);
            }
            b.build(8)
        };
        let first = ring(None).unwrap();
        let gate = Gate::default();
        gate.publish(Ok(first.as_raw_fd()));
        drop(first);
        ring(Some(gate.ring().unwrap())).expect("a ring attached to loop 0's");
    }

    fn thread_cpu() -> Duration {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: one live rusage
        unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) };
        let t = |v: libc::timeval| Duration::new(v.tv_sec as u64, v.tv_usec as u32 * 1000);
        t(u.ru_utime) + t(u.ru_stime)
    }

    #[test]
    fn an_s3_loop_sleeps_to_a_sub_millisecond_timer_never_spins_to_it() {
        // SAFETY: a plain eventfd, closed below
        let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        assert!(efd >= 0);
        let mut w = WaitIo { efd: None };
        let mut buf = 0u64;
        let mut out = Vec::new();
        w.post_wake(efd, &mut buf).unwrap();
        // one wait of a timer under 1 ms sleeps to it (it was `poll(0)`: back at once)
        let t = Instant::now();
        w.wait(Duration::from_micros(500), &mut out).unwrap();
        assert!(t.elapsed() >= Duration::from_micros(500), "woke after {:?}", t.elapsed());
        // and one of 1.9 ms is not cut to 1 ms
        let t = Instant::now();
        w.wait(Duration::from_micros(1900), &mut out).unwrap();
        assert!(t.elapsed() >= Duration::from_micros(1900), "woke after {:?}", t.elapsed());
        // a timer due already is a poll that does not sleep
        let t = Instant::now();
        w.wait(Duration::ZERO, &mut out).unwrap();
        assert!(t.elapsed() < Duration::from_millis(50), "slept {:?}", t.elapsed());
        assert!(out.is_empty());
        // as the loop does: 300 computes of 200 µs, each waited out to its deadline; the
        // thread sleeps through them, it does not burn a CPU to them
        let (wall, cpu) = (Instant::now(), thread_cpu());
        for _ in 0..300 {
            let due = Instant::now() + Duration::from_micros(200);
            loop {
                let left = due.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                w.wait(left, &mut out).unwrap();
            }
        }
        let (wall, cpu) = (wall.elapsed(), thread_cpu() - cpu);
        assert!(cpu * 2 < wall, "{cpu:?} of CPU over {wall:?}");
        // the eventfd still wakes it
        let one = 1u64;
        unsafe { libc::write(efd, &one as *const u64 as *const libc::c_void, 8) };
        w.wait(Duration::from_secs(5), &mut out).unwrap();
        assert_eq!(out, vec![(super::EFD, 0)]);
        unsafe { libc::close(efd) };
    }

    /// An engine that carries nothing to a kernel: every op but `access` (inline, as a ring does
    /// it) is queued, handed over at the next wait, and answered 0 by it.
    struct Fake {
        queued: Vec<u64>,
        stamps: super::Stamps,
        /// Before a wait hands over what is queued.
        before: Box<dyn FnMut()>,
        /// Before an op is issued.
        issuing: Box<dyn FnMut(&Op)>,
        waits: usize,
        drained: Vec<u64>,
    }

    impl Fake {
        fn new() -> Self {
            Fake { queued: Vec::new(), stamps: Default::default(), before: Box::new(|| ()), issuing: Box::new(|_| ()), waits: 0, drained: Vec::new() }
        }
    }

    impl Engine for Fake {
        fn issue(&mut self, _: &Shared, t: &mut TaskIo, op: &Op) -> Result<Issued> {
            (self.issuing)(op);
            if op.kind == OpKind::Access {
                return Ok(Issued::Done(Ok(0), 1));
            }
            t.started = Instant::now();
            self.queued.push(t.id as u64);
            self.stamps.queue(t.id as u64);
            Ok(Issued::Pending)
        }
        fn complete(&mut self, _: &Shared, _: &mut TaskIo, op: &Op, _: i32) -> std::io::Result<i64> {
            Ok(op.bytes)
        }
        fn in_flight(&self) -> usize {
            self.queued.len()
        }
        fn post_wake(&mut self, _: RawFd, _: *mut u64) -> Result<()> {
            Ok(())
        }
        fn wait(&mut self, timeout: Duration, out: &mut Vec<(u64, i32)>) -> Result<()> {
            self.waits += 1;
            (self.before)();
            self.stamps.now();
            if self.queued.is_empty() {
                std::thread::sleep(timeout);
            }
            out.extend(self.queued.drain(..).map(|id| (id, 0)));
            Ok(())
        }
        fn submitted(&mut self, each: &mut dyn FnMut(u64, Instant)) {
            self.stamps.take(each);
        }
        fn drain(&mut self, ids: &[u64]) -> Result<()> {
            self.drained = ids.to_vec();
            Ok(())
        }
    }

    /// `width` instances of one actor whose body is `body`, over a dataset `d` of one file.
    fn doc(count: usize, body: &str) -> String {
        format!(r#"{{"ast":"0.36","name":"t","datasets":{{"d":{{"pattern":"d/f{{id}}","layout":"whole","access":"indexed","count":1,"size":{{"const":4096}},"seed":7}}}},"actors":{{"a":{{"count":{count},"body":{body}}}}}}}"#)
    }
    const FILE: &str = r#"{"file":{"dataset":"d","id":0}}"#;

    /// An op's clock starts as its request is handed to the kernel, not as the loop makes it
    /// (RC2 review: with 32 writers on a loop, the first write's latency held the making of the
    /// other 31's bytes: 57 ms where the same write alone took 2 ms).
    #[test]
    fn an_ops_clock_starts_when_the_ring_is_given_it() {
        let root = std::env::temp_dir();
        for backend in [crate::backend::BackendKind::Uring, crate::backend::BackendKind::LibAio] {
            let sh = crate::testing::shared(&root, backend);
            let path = format!("aeiou-stamp-{}", std::process::id());
            let _gone = crate::testing::Gone::at(&root.join(&path));
            std::fs::write(root.join(&path), [0u8; 4096]).unwrap();
            let mut io: Box<dyn Engine> = match backend.uring() {
                true => Box::new(super::Loop::new(sh.clone(), 0, None).unwrap().0.io),
                false => Box::new(crate::aio::AioIo::new(&sh).unwrap()),
            };
            let task = |id: usize| {
                let mut a = super::ActorState::new(&sh, "a", 0, false, None, 0);
                a.opened(&sh, &path, 0, std::os::fd::OwnedFd::from(std::fs::File::open(root.join(&path)).unwrap()).into());
                TaskIo { id, a, cpath: None, cpath2: None, statx: Box::new(unsafe { std::mem::zeroed() }), buf: None, fd: None, round: None, started: Instant::now() }
            };
            // one more than the ring's queue holds, which is submitted when it is full
            let n = if backend.uring() { 1025 } else { 3 };
            let op = Op { len: 4096, bytes: 4096, ..crate::testing::op(OpKind::Read, &path) };
            let mut tasks: Vec<TaskIo> = (0..n).map(task).collect();
            for t in &mut tasks {
                assert!(matches!(io.issue(&sh, t, &op).unwrap(), Issued::Pending));
            }
            let made = Instant::now();
            let (mut at, mut out) = (std::collections::BTreeMap::new(), Vec::new());
            while out.len() < n {
                io.wait(Duration::from_millis(50), &mut out).unwrap();
                io.submitted(&mut |id, t| assert!(at.insert(id, t).is_none(), "{id} handed over twice"));
            }
            assert_eq!(at.len(), n, "{backend:?}");
            let late: Vec<u64> = at.iter().filter(|(_, t)| **t >= made).map(|(id, _)| *id).collect();
            let want: Vec<u64> = if backend.uring() { vec![1024] } else { vec![0, 1, 2] };
            assert_eq!(late, want, "{backend:?}: handed over by the wait, the clocks start there");
            for (ud, res) in out {
                assert_eq!(io.complete(&sh, &mut tasks[ud as usize], &op, res).unwrap(), 4096);
            }
            std::fs::remove_file(root.join(&path)).unwrap();
        }
    }

    /// A `close` goes to the ring as the other calls do, so one the storage is slow to answer (a
    /// client that sends what it holds) holds up its own actor and not the loop (RC4 review: it was
    /// called on the loop's thread). An earlier reference's, or an inherited file's, closes nothing
    /// and is no call; the last one's descriptor is gone when it completes, and its error is the op's.
    #[test]
    fn a_close_is_the_rings() {
        let root = std::env::temp_dir();
        let sh = crate::testing::shared(&root, crate::backend::BackendKind::Uring);
        let path = format!("aeiou-close-{}", std::process::id());
        std::fs::write(root.join(&path), b"x").unwrap();
        let mut io = super::Loop::new(sh.clone(), 0, None).unwrap().0.io;
        assert!(io.supported(super::opcode::Close::CODE), "IORING_OP_CLOSE is Linux 5.6's");
        let op = crate::testing::op(OpKind::Close, &path);
        let open = || std::fs::File::open(root.join(&path)).unwrap();
        let task = |id: usize, a: super::ActorState| TaskIo { id, a, cpath: None, cpath2: None, statx: Box::new(unsafe { std::mem::zeroed() }), buf: None, fd: None, round: None, started: Instant::now() };
        let actor = || super::ActorState::new(&sh, "a", 0, false, None, 0);
        let done = |i: Issued| match i {
            Issued::Done(r, _) => r,
            Issued::Pending => panic!("a call for a close that closes nothing"),
        };
        // held by a child still: neither closes; then the parent's, the last
        let mut a = actor();
        a.opened(&sh, &path, 0, std::os::fd::OwnedFd::from(open()).into());
        let raw = std::os::fd::AsRawFd::as_raw_fd(&**a.fd(&path).unwrap());
        let mut child = task(1, a.child(&sh, 0));
        assert_eq!(done(io.issue(&sh, &mut child, &op).unwrap()).unwrap(), 0);
        drop(child);
        let mut t = task(0, a);
        assert!(matches!(io.issue(&sh, &mut t, &op).unwrap(), Issued::Pending));
        let mut out = Vec::new();
        while out.is_empty() {
            io.wait(Duration::from_millis(50), &mut out).unwrap();
        }
        assert_eq!(out, [(0, 0)]);
        assert_eq!(io.complete(&sh, &mut t, &op, out[0].1).unwrap(), 0);
        assert_ne!(std::fs::read_link(format!("/proc/self/fd/{raw}")).ok(), Some(root.join(&path)), "the descriptor is open still");
        assert_eq!(done(io.issue(&sh, &mut t, &op).unwrap()).unwrap_err().raw_os_error(), Some(libc::EBADF), "closed twice");
        // a descriptor the kernel refuses to close: its error is the op's
        t.a.opened(&sh, &path, 0, unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(i32::MAX - 1) }.into());
        assert!(matches!(io.issue(&sh, &mut t, &op).unwrap(), Issued::Pending));
        out.clear();
        while out.is_empty() {
            io.wait(Duration::from_millis(50), &mut out).unwrap();
        }
        assert_eq!(io.complete(&sh, &mut t, &op, out[0].1).unwrap_err().raw_os_error(), Some(libc::EBADF));
        std::fs::remove_file(root.join(&path)).unwrap();
    }

    /// A request the kernel cancels, refused an io-wq worker, names the limits on tasks as any
    /// refused thread does (RC5: `Operation canceled` and no more).
    #[test]
    fn a_request_cancelled_for_want_of_a_worker_names_the_limits() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
        let said = |res: i32| {
            let m = crate::testing::model(&doc(1, &format!(r#"[{{"stat":{{"file":{FILE}}}}}]"#)), 1);
            let mut l = super::Loop::new(sh.clone(), 0, None).unwrap().0;
            l.add_instance(m, "a", 0, 1);
            l.step(0).unwrap();
            // the kernel's own answer first: it is done with the op's memory
            let mut out = Vec::new();
            while out.is_empty() {
                l.io.wait(Duration::from_millis(50), &mut out).unwrap();
            }
            format!("{:#}", l.complete(0, super::Completion::Kernel(res), Instant::now()).unwrap_err())
        };
        let e = said(-libc::ECANCELED);
        assert!(e.contains("(ECANCELED)") && ["io-wq worker", "`ulimit -u`", "`pids.max`", "`kernel.threads-max`"].iter().all(|w| e.contains(w)), "{e}");
        let e = said(-libc::EIO);
        assert!(e.contains("(EIO)") && !e.contains("pids.max"), "{e}");
    }

    /// And the loop counts from there: the 100 ms the loop itself takes before it hands four
    /// ops over is in none of them.
    #[test]
    fn a_loop_counts_an_op_from_its_submission() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
        let m = crate::testing::model(&doc(4, &format!(r#"[{{"stat":{{"file":{FILE}}}}}]"#)), 1);
        let given = std::sync::Arc::new(std::sync::Mutex::new(None));
        let g = given.clone();
        let mut l = super::Loop::with(sh.clone(), 0, Fake { before: Box::new(move || {
            std::thread::sleep(Duration::from_millis(100));
            g.lock().unwrap().get_or_insert(Instant::now());
        }), ..Fake::new() }).unwrap();
        l.run(m, (0..4).map(|i| ("a", i, 4)).collect()).unwrap();
        let since = given.lock().unwrap().unwrap().elapsed();
        let h = sh.stats.lock().unwrap().lat[&OpKind::Stat].clone();
        assert_eq!(h.count, 4);
        assert!(h.max <= since.as_nanos() as u64, "an op of {} ns, handed over {since:?} before the loop's end", h.max);
    }

    /// Ops of many sizes, one in flight, keep the pool at its target and one op more, and a
    /// chunk freed serves a smaller op (RC2 review: a chunk was reused for its own size alone and
    /// never freed, so 400 reads of 400 sizes held 400 buffers, 1.9 GiB where `sync` held 27 MiB).
    /// One size rotates through the pool as before.
    #[test]
    fn a_pool_of_many_sizes_stays_at_its_target() {
        let (target, base) = (1usize << 20, 256usize << 10);
        for up in [true, false] {
            let mut p: Pool = Pool::new(target);
            for j in 0..400usize {
                let len = base + 4096 * if up { j } else { 399 - j };
                let c = p.get(len).unwrap();
                assert!(c.size >= len, "{len} bytes in a chunk of {}", c.size);
                assert!(p.total <= target + c.size, "{} bytes held after {} sizes (target {target})", p.total, j + 1);
                p.put(c);
            }
        }
        // ops in flight are never freed under them, and what they hold is given back after
        let mut p: Pool = Pool::new(target);
        let held: Vec<_> = (0..8).map(|j| p.get(base + 4096 * j).unwrap()).collect();
        assert!(p.total >= 8 * base);
        held.into_iter().for_each(|c| p.put(c));
        let c = p.get(4 * base).unwrap();
        assert!(p.total <= target + c.size, "{} bytes held", p.total);
        p.put(c);
        // one size: every chunk of the target used in turn before one is used again
        let mut p: Pool = Pool::new(target);
        let mut seen: Vec<*mut u8> = Vec::new();
        for _ in 0..8 {
            let c = p.get(base).unwrap();
            seen.push(c.ptr);
            p.put(c);
        }
        assert_eq!(seen[..4], seen[4..], "rotated");
        assert_eq!(seen[..4].iter().collect::<std::collections::BTreeSet<_>>().len(), 4, "through four chunks");
    }

    /// A loop has its buffers before the run's time begins, of the sizes of its first ops, a
    /// loader's batch and a fork's sub-actor among them, and none where nothing is read (RC5: each
    /// was faulted in at the op that took it, inside its phase's wall time).
    #[test]
    fn a_loop_takes_its_buffers_before_its_time_begins() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
        let read = |len: usize| format!(r#"{{"read":{{"file":{FILE},"len":{len},"offset":0}}}}"#);
        let open = format!(r#"{{"open":{{"file":{FILE},"flags":["RDONLY"]}}}}"#);
        let full = sh.opts.buffer_bytes;
        let fork = |head: &str, len: usize| format!(r#"[{{{head},"body":[{open},{}]}}}}]"#, read(len));
        for (body, sizes) in [
            (format!(r#"[{open},{},{{"loop":{{"index":"i","to":1000000,"body":[{}]}}}}]"#, read(5000), read(65536)), vec![8192, 65536]),
            (fork(r#""parallel":{"index":"p","width":4"#, 131072), vec![131072]),
            (fork(r#""loader":{"name":"q","index":"b","workers":2,"prefetch":1,"batches":9"#, 32768), vec![32768]),
            (format!(r#"[{{"stat":{{"file":{FILE}}}}}]"#), vec![]),
        ] {
            let m = crate::testing::model(&doc(2, &body), 1);
            let mut l = super::Loop::new(sh.clone(), 0, None).unwrap().0;
            l.warm(m, &[("a", 0, 2), ("a", 1, 2)], &crate::run::StartGate::new(1)).unwrap();
            assert_eq!(l.io.pool.free.keys().copied().collect::<Vec<_>>(), sizes, "{body}");
            let held = l.io.pool.total;
            assert!(if sizes.is_empty() { held == 0 } else { held >= full && held < full + 131072 }, "{held} bytes for a target of {full}: {body}");
        }
    }

    /// A timeline's clock starts once its first horizon is planned, and every timeline's of the
    /// loop (RC2 review: it started before, so planning a dense first 10 s made its first ops
    /// late, 200 to 500 ms, and the run invalid).
    #[test]
    fn a_timelines_clock_starts_once_its_first_horizon_is_planned() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
        let stat = format!(r#"{{"stat":{{"file":{FILE}}}}}"#);
        // an op before the timeline: it is before time zero too
        let m = crate::testing::model(&doc(2, &format!(r#"[{stat},{{"timeline":{{"name":"tl","body":[{{"loop":{{"index":"i","to":50,"body":[{stat},{{"compute":{{"ns":1000}}}}]}}}}]}}}}]"#)), 1);
        let mut l = super::Loop::with(sh, 0, Fake::new()).unwrap();
        for i in 0..2 {
            l.add_instance(m, "a", i, 2);
        }
        let start = |l: &super::Loop<Fake>, i: usize| match &l.tasks[i].prog {
            super::Prog::Tl(d) => (d.start, d.ex.idle()),
            _ => unreachable!(),
        };
        // the op before each timeline goes out, and comes back
        for i in 0..2 {
            l.step(i).unwrap();
            assert_eq!(start(&l, i), (None, true));
            let mut out = Vec::new();
            l.io.wait(Duration::ZERO, &mut out).unwrap();
            assert_eq!(out.len(), 1);
            l.complete(out[0].0 as usize, super::Completion::Kernel(0), Instant::now()).unwrap();
        }
        for i in 0..2 {
            l.step(i).unwrap();
            assert_eq!(start(&l, i), (None, false), "the horizon is planned, the clock not started");
        }
        let planned = Instant::now();
        for i in 0..2 {
            l.step(i).unwrap();
            assert!(start(&l, i).0.is_some_and(|t| t >= planned));
        }
    }

    /// An actor whose ops all complete inline gives the loop back within a turn: the abort flag
    /// is seen, and another actor's op in flight served (RC2 review: SIGINT over 20 M `access`
    /// calls was unseen 48 s later).
    #[test]
    fn a_task_of_inline_ops_gives_the_loop_back() {
        let access = format!(r#"{{"loop":{{"index":"i","to":20000,"body":[{{"access":{{"file":{FILE},"mode":["F_OK"]}}}}]}}}}"#);
        for body in [format!("[{access}]"), format!(r#"[{{"timeline":{{"name":"tl","body":[{access}]}}}}]"#)] {
            let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
            let m = crate::testing::model(&doc(1, &body).replace("0.36", "0.42"), 1);
            let n = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (count, stop) = (n.clone(), sh.aborted.clone());
            let mut l = super::Loop::with(sh.clone(), 0, Fake { issuing: Box::new(move |_| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }), ..Fake::new() }).unwrap();
            let e = format!("{:#}", l.run(m, vec![("a", 0, 1)]).unwrap_err());
            assert!(e.contains("run aborted"), "{e}");
            let n = n.load(std::sync::atomic::Ordering::Relaxed);
            assert!(n <= 2048, "{n} ops after the run was told to stop: {body}");
            // and told nothing, it does them all
            let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
            let mut l = super::Loop::with(sh.clone(), 0, Fake::new()).unwrap();
            l.run(m, vec![("a", 0, 1)]).unwrap();
            assert_eq!(sh.stats.lock().unwrap().ops, 20000);
            assert!(l.io.waits >= 9, "{} waits", l.io.waits);
        }
    }

    /// A loop that panics ends with an error, its requests drained (RC2 review: the panic went
    /// up the thread, the abort flag stayed down, and another loop at a barrier waited forever).
    #[test]
    fn a_loop_that_panics_ends_with_an_error_and_drains() {
        let sh = crate::testing::shared(std::path::Path::new("/nonexistent"), crate::backend::BackendKind::Uring);
        let m = crate::testing::model(&doc(2, &format!(r#"[{{"stat":{{"file":{FILE}}}}}]"#)), 1);
        let mut n = 0;
        let mut l = super::Loop::with(sh, 0, Fake { issuing: Box::new(move |_| {
            n += 1;
            assert!(n < 2, "the second op");
        }), ..Fake::new() }).unwrap();
        let e = format!("{:#}", l.run(m, vec![("a", 0, 2), ("a", 1, 2)]).unwrap_err());
        assert!(e.contains("event loop 0: panicked: the second op"), "{e}");
        assert_eq!(l.io.drained, [0], "the first op was in flight");
    }

    /// A ring's `stat` and `fstat` ask what the calls do, not the size alone (RC2 review).
    #[test]
    fn a_rings_stat_asks_what_stat_asks() {
        let mut buf: libc::statx = unsafe { std::mem::zeroed() };
        for flags in [0, libc::AT_EMPTY_PATH] {
            let e = super::stat_entry(super::types::Fd(libc::AT_FDCWD), &c"x".to_owned(), &mut buf, flags);
            // SAFETY: an entry is the kernel's 64-byte `io_uring_sqe`: `len`, here the mask, at 24
            // and `statx_flags` at 28
            let sqe: [u32; 16] = unsafe { std::mem::transmute_copy(&e) };
            assert_eq!((sqe[6], sqe[7]), (libc::STATX_BASIC_STATS, (flags | libc::AT_NO_AUTOMOUNT) as u32));
        }
    }
}

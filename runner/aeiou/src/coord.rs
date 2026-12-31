//! Cross-actor coordination behind the `Coordinator` trait (`NAPKIN_MATH.md` §8.A): named
//! barriers, departures, and (for several hosts) the start gate and the end-of-run reduction.
//! `Local` is the in-process implementation for a single host. `Tcp` is the client every host
//! of a multi-host run uses, and `Server` is the coordinator rank 0 runs in-process beside its
//! own client: star topology, blocking `std::net`, one reader thread per socket, frames of a
//! big-endian `u32` length and a JSON body (`Msg`), heartbeats while idle, a configuration
//! hash in `Hello` that refuses a host whose run differs before any I/O starts.
//!
//! A barrier's participants are fixed before the run: every instance of every actor template
//! whose body contains `barrier {scope}` (outside any `parallel` or `loader`). An instance
//! that finishes leaves its barriers; if the remaining arrivals then complete a generation,
//! it is released and counted as a departure release, which the report shows because it means
//! the abstract's instances did not all hit the barrier the same number of times. Across hosts
//! the barrier is two-level: a host's instances arrive locally, the last one tells the server
//! (`Arrive`), the server releases every host once each host with participants has arrived
//! (`Release`), and a host whose last participant left tells the server so (`Leave`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Read;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clock::wall_s as unix_now;
use crate::gate::Change;
use crate::run::Report;

pub trait Coordinator: Send + Sync {
    /// Wait until every participant of `scope` has arrived. Returns the time spent waiting.
    fn barrier(&self, scope: &str, aborted: &AtomicBool) -> Result<Duration>;
    /// The non-blocking half for an event loop: arrive, and get the generation this arrival
    /// belongs to; `released` says when it has completed. Every release and every abort
    /// writes to each eventfd given to `subscribe`, so a loop waiting in `io_uring_enter`
    /// with a read posted on its eventfd wakes up (`NAPKIN_MATH.md` §8.A).
    fn arrive(&self, scope: &str) -> Result<u64>;
    fn released(&self, scope: &str, generation: u64) -> bool;
    fn subscribe(&self, eventfd: RawFd);
    fn unsubscribe(&self, eventfd: RawFd);
    /// This participant will never arrive at `scope` again.
    fn leave(&self, scope: &str);
    /// Releases by departure so far, per scope.
    fn departure_releases(&self) -> Vec<(String, u64)>;
    /// Tell every other host the run failed here (nothing to do on one host).
    fn stop(&self, _reason: &str) {}
    /// Why the run was aborted from outside this process, if it was.
    fn abort_reason(&self) -> Option<String> {
        None
    }
    /// The releases this host received from rank 0 and how late (A4), and how many of them came
    /// out under 0, which only the clocks' error makes; none on one host.
    fn release_latency(&self) -> Option<(crate::run::LatHist, u64)> {
        None
    }
}

// ---------------------------------------------------------------- one host

struct Bar {
    /// Those registered, and those that have not left.
    all: usize,
    expected: usize,
    arrived: usize,
    generation: u64,
    departure_releases: u64,
}

pub struct Local {
    bars: Mutex<HashMap<String, Bar>>,
    cv: Condvar,
    efds: Eventfds,
}

/// The eventfds of the event loops waiting on this coordinator (`Coordinator::subscribe`).
#[derive(Default)]
pub(crate) struct Eventfds(Mutex<Vec<RawFd>>);

impl Eventfds {
    pub(crate) fn add(&self, fd: RawFd) {
        self.0.lock().unwrap().push(fd);
    }
    pub(crate) fn remove(&self, fd: RawFd) {
        self.0.lock().unwrap().retain(|f| *f != fd);
    }
    /// Wake every subscribed loop.
    pub(crate) fn kick(&self) {
        let one: u64 = 1;
        for fd in self.0.lock().unwrap().iter() {
            unsafe { libc::write(*fd, &one as *const u64 as *const libc::c_void, 8) };
        }
    }
}

impl Local {
    pub fn new(participants: &[(String, usize)]) -> Self {
        let bars = participants
            .iter()
            .map(|(s, n)| (s.clone(), Bar { all: *n, expected: *n, arrived: 0, generation: 0, departure_releases: 0 }))
            .collect();
        Local { bars: Mutex::new(bars), cv: Condvar::new(), efds: Eventfds::default() }
    }
}

impl Coordinator for Local {
    fn barrier(&self, scope: &str, aborted: &AtomicBool) -> Result<Duration> {
        let t = Instant::now();
        let my_gen = self.arrive(scope)?;
        let mut bars = self.bars.lock().unwrap();
        // Checked before waiting: the last arrival released the generation in `arrive` and
        // has no one left to notify it (waiting first cost it the whole timeout every barrier).
        loop {
            if bars.get(scope).map_or(true, |b| b.generation != my_gen) {
                return Ok(t.elapsed());
            }
            if aborted.load(Ordering::Relaxed) {
                bail!("barrier `{scope}`: run aborted while waiting");
            }
            bars = self.cv.wait_timeout(bars, Duration::from_millis(50)).unwrap().0;
        }
    }

    fn arrive(&self, scope: &str) -> Result<u64> {
        let mut bars = self.bars.lock().unwrap();
        let Some(bar) = bars.get_mut(scope) else { bail!("barrier `{scope}`: no participants registered") };
        let my_gen = bar.generation;
        bar.arrived += 1;
        if bar.arrived >= bar.expected {
            bar.arrived = 0;
            bar.generation += 1;
            // one that left before is as far from the others as one that leaves while they wait
            bar.departure_releases += (bar.expected < bar.all) as u64;
            self.cv.notify_all();
            self.efds.kick();
        }
        Ok(my_gen)
    }

    fn released(&self, scope: &str, generation: u64) -> bool {
        self.bars.lock().unwrap().get(scope).map_or(true, |b| b.generation != generation)
    }

    fn subscribe(&self, eventfd: RawFd) {
        self.efds.add(eventfd);
    }

    fn unsubscribe(&self, eventfd: RawFd) {
        self.efds.remove(eventfd);
    }

    fn leave(&self, scope: &str) {
        let mut bars = self.bars.lock().unwrap();
        if let Some(bar) = bars.get_mut(scope) {
            bar.expected = bar.expected.saturating_sub(1);
            if bar.arrived > 0 && bar.arrived >= bar.expected {
                bar.arrived = 0;
                bar.generation += 1;
                bar.departure_releases += 1;
                self.cv.notify_all();
                self.efds.kick();
            }
        }
    }

    fn departure_releases(&self) -> Vec<(String, u64)> {
        let bars = self.bars.lock().unwrap();
        let mut v: Vec<_> = bars.iter().filter(|(_, b)| b.departure_releases > 0).map(|(s, b)| (s.clone(), b.departure_releases)).collect();
        v.sort();
        v
    }
}

// ---------------------------------------------------------------- the wire

/// How long hosts may take to connect after the server (or the first client) is up.
pub const CONNECT_WINDOW: Duration = Duration::from_secs(120);
/// A heartbeat goes out on a connection once this side has sent nothing on it for this long,
/// whatever it receives (a host that only hears `Release`s, or a server that only hears a
/// datagen's `Progress`, still says it is there); a peer silent for `DEAD_AFTER` is gone and
/// the run aborts on every host. The reader wakes every `READ_TICK`, well inside `HEARTBEAT`,
/// so a beat is never late by more than that.
const HEARTBEAT: Duration = Duration::from_secs(5);
const DEAD_AFTER: Duration = Duration::from_secs(30);
const READ_TICK: Duration = Duration::from_secs(1);
const MAX_FRAME: usize = 256 << 20;

/// The largest frame either side sends or takes: `MAX_FRAME`, or what the test hook
/// `AEIOU_COORD_MAX_FRAME` (bytes, read once) says. Not an option; never set in a run.
fn max_frame() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("AEIOU_COORD_MAX_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_FRAME).min(MAX_FRAME))
}

/// The test hook: `AEIOU_COORD_HEARTBEAT_MS`, read once, scales the three times above
/// together (heartbeat N ms, dead after 6N, read tick N/5), so a test of a silent or a
/// one-way peer runs in a second instead of half a minute. Not an option; never set in a run.
fn timing() -> (Duration, Duration, Duration) {
    static T: std::sync::OnceLock<(Duration, Duration, Duration)> = std::sync::OnceLock::new();
    *T.get_or_init(|| match std::env::var("AEIOU_COORD_HEARTBEAT_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&n| n >= 5) {
        Some(n) => (Duration::from_millis(n), Duration::from_millis(6 * n), Duration::from_millis(n / 5)),
        None => (HEARTBEAT, DEAD_AFTER, READ_TICK),
    })
}

#[derive(Debug, Serialize, Deserialize)]
enum Msg {
    /// Client → server, first. `identity` is everything that shapes the run (the abstract,
    /// seed, G, parameters, dataset ids, backend, rotation), compared by its canonical hash
    /// and, when it differs, field by field; `layers` is the host's options block
    /// (`options::Layers::json`), recorded per rank and compared after the gate;
    /// `participants` are this host's barrier scopes with its instance counts; `facts` what
    /// the host brings (`run::host_facts`), recorded in rank 0's report.
    Hello { rank: i64, ranks: i64, host: String, identity: Value, layers: Value, participants: Vec<(String, usize)>, facts: Value },
    /// Server → client, the identity accepted: `doc`, what rank 0 gives every rank before it
    /// starts (`Server::start_held`; a datagen's manifest, which no other rank reads), absent
    /// when there is none.
    Welcome {
        #[serde(default, skip_serializing_if = "Value::is_null")]
        doc: Value,
    },
    /// Client → server once its startup checks are done.
    Ready,
    /// Server → all once every host is ready: the common start time and the host list by rank;
    /// `share`, what rank 0 made before the gate for every rank (a datagen's container
    /// headers, `Server::share`), absent when there is none.
    Start {
        t0: f64,
        hosts: Vec<String>,
        #[serde(default, skip_serializing_if = "Value::is_null")]
        share: Value,
        /// Each rank's wall clock less rank 0's, seconds, as rank 0 measured them before the
        /// gate (`Server::clocks`), and the bound on it: what a host puts its receipt of a release
        /// on rank 0's clock by (A4).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        offsets: BTreeMap<i64, (f64, f64)>,
    },
    Arrive { scope: String },
    Leave { scope: String },
    /// `sent`: rank 0's wall clock when it sent the release (Unix seconds; A4).
    Release {
        scope: String,
        generation: u64,
        #[serde(default)]
        sent: f64,
    },
    Report(Box<Report>),
    /// Client → server, before `Report`: some of the changes of names the host's ops made
    /// (`gate.rs`), at most `changes_a_frame` in one; server → all, before `Judge`: the same,
    /// every host's.
    Changes(Vec<Change>),
    /// Client → server: this host's part of a `datagen` is written (its counts and host); the
    /// reduction of a datagen, which has no report.
    Done(Value),
    /// Client → server every `--progress-secs` of a datagen: what this host has finished and
    /// flushed (`DESIGN_REVIEW.md` §3.70); the server keeps each host's latest.
    Progress(Value),
    /// Client → server: a datagen writer asks for the next run of `dataset`'s ids
    /// (`DESIGN_REVIEW.md` §3.70: one queue on rank 0, handed out in id order); `ticket`
    /// names the request in the `Grant` that answers it.
    Claim { dataset: String, ticket: u64 },
    /// Server → the client that asked: the run `[a, b)`, or none (nothing left, or stopping).
    Grant { dataset: String, ticket: u64, run: Option<(i64, i64)> },
    /// Either way: stop a datagen (Ctrl-C on some host). A client sends it to the server,
    /// which sends it to every client; each stops claiming, notes what it finished, and
    /// sends its `Done`.
    Halt,
    /// Server → all after the reduction of a run with a timeline whose order follows the run
    /// (brief item 84's stage 3, `gate.rs`), once every host's `Changes` are sent: the clocks
    /// and the window, for each host to judge its own answers by; each answers with `Done`,
    /// its verdict.
    Judge(Value),
    /// Server → the other hosts, when the verdicts name an illegal answer's name by its hash
    /// alone: its path, from whichever host changed it; each answers with `Named`.
    Names(Vec<u64>),
    Named(BTreeMap<u64, String>),
    /// Server → all after the reduction: the verdict rank 0 reached on the merged report;
    /// `error`, why the run is invalid, or, with `ok`, why a valid one did not pass.
    /// `stopped`: the run stopped at a certain failure, so its fingerprint is not the plan's.
    Result {
        ok: bool,
        fingerprint: u64,
        error: Option<String>,
        #[serde(default)]
        stopped: bool,
    },
    Stop { reason: String },
    Heartbeat,
    /// Server → one client: say what your wall clock reads (`Server::clocks`, a capture's clock
    /// offsets, `DESIGN_REVIEW.md` §3.96); `seq` names the round.
    Clock { seq: u64 },
    /// Client → server, at once, from the reader thread: the answer to round `seq`, `t` its
    /// wall clock (Unix seconds) when it read the question.
    ClockReply { seq: u64, t: f64 },
}

/// Run a coordinator's thread, its CPU time counted once it has ended too.
fn counted(f: impl FnOnce()) {
    let _cpu = crate::counters::CountedThread;
    f()
}

/// The most bytes `put_bulk` leaves waiting on one connection: what bounds a side's memory
/// while a peer takes many pieces slowly.
const WAITING: usize = 4 << 20;

/// The changes of names one `Changes` carries at most: about 1 MiB of JSON (one is 77 bytes
/// at most), and always inside a frame.
fn changes_a_frame() -> usize {
    (max_frame() / 128).clamp(1, 16384)
}

/// A connection's sending half. Sending never blocks (RC2): what the socket does not take at
/// once waits here, in order, for a thread that lives until it is gone (`drain`), so a peer
/// that reads slowly or not at all never holds up the thread that sends to it, nor the server's
/// lock, which that thread may hold. A peer that takes no byte of what waits for `DEAD_AFTER`
/// has stalled, and the connection is closed; one that takes some, however slowly, has not.
struct Wire {
    s: TcpStream,
    m: Mutex<Waiting>,
    cv: Condvar,
}

struct Waiting {
    /// When this side last sent on it (what the heartbeat is timed from).
    sent: Instant,
    frames: VecDeque<Vec<u8>>,
    /// Bytes of the first of `frames` already sent, and the bytes of all still to send.
    at: usize,
    bytes: usize,
    /// Why nothing more can be sent, and whether that is a stall found here.
    broken: Option<String>,
    stalled: bool,
}

/// Write what `s` takes of `f` without waiting.
fn push(s: &TcpStream, f: &[u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < f.len() {
        let k = unsafe { libc::send(s.as_raw_fd(), f[n..].as_ptr() as *const libc::c_void, f.len() - n, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
        if k >= 0 {
            n += k as usize;
            continue;
        }
        let e = std::io::Error::last_os_error();
        match e.kind() {
            std::io::ErrorKind::Interrupted => {}
            std::io::ErrorKind::WouldBlock => break,
            _ => return Err(e),
        }
    }
    Ok(n)
}

impl Wire {
    fn new(s: TcpStream) -> Wire {
        Wire { s, m: Mutex::new(Waiting { sent: Instant::now(), frames: VecDeque::new(), at: 0, bytes: 0, broken: None, stalled: false }), cv: Condvar::new() }
    }

    fn put(self: &Arc<Wire>, f: &[u8]) -> Result<()> {
        let mut w = self.m.lock().unwrap();
        if let Some(e) = &w.broken {
            bail!("{e}");
        }
        let n = if w.bytes == 0 { push(&self.s, f).inspect_err(|e| w.broken = Some(e.to_string()))? } else { 0 };
        if n > 0 {
            w.sent = Instant::now();
        }
        if n < f.len() {
            let idle = w.bytes == 0;
            w.frames.push_back(f[n..].to_vec());
            w.bytes += f.len() - n;
            if idle {
                let me = self.clone();
                std::thread::Builder::new().name("coord-drain".into()).spawn(move || counted(|| me.drain())).context("a coordinator connection's sending thread")?;
            }
        }
        Ok(())
    }

    /// `put` once no more than `WAITING` bytes wait: for a thread with many pieces to send,
    /// holding no lock. It ends when the peer has stalled, at the latest.
    fn put_bulk(self: &Arc<Wire>, f: &[u8]) -> Result<()> {
        self.until(WAITING, None);
        self.put(f)
    }

    /// Wait until at most `bytes` wait to be sent, nothing more can be, or `deadline` passes.
    fn until(&self, bytes: usize, deadline: Option<Instant>) {
        let mut w = self.m.lock().unwrap();
        while w.bytes > bytes && w.broken.is_none() && deadline.is_none_or(|d| Instant::now() < d) {
            w = self.cv.wait_timeout(w, Duration::from_millis(50)).unwrap().0;
        }
    }

    /// Send what waits, as the socket takes it.
    fn drain(&self) {
        let (_, dead_after, tick) = timing();
        let mut last = Instant::now();
        loop {
            let mut p = libc::pollfd { fd: self.s.as_raw_fd(), events: libc::POLLOUT, revents: 0 };
            unsafe { libc::poll(&mut p, 1, tick.as_millis().max(1) as libc::c_int) };
            let mut g = self.m.lock().unwrap();
            let w = &mut *g;
            while let Some(f) = w.frames.front() {
                match push(&self.s, &f[w.at..]) {
                    Ok(0) => break,
                    Ok(n) => {
                        last = Instant::now();
                        w.sent = last;
                        w.bytes -= n;
                        w.at += n;
                        if w.at == f.len() {
                            w.frames.pop_front();
                            w.at = 0;
                        }
                    }
                    Err(e) => {
                        w.broken = Some(e.to_string());
                        break;
                    }
                }
            }
            if w.broken.is_none() && w.bytes > 0 && last.elapsed() > dead_after {
                w.broken = Some(format!("took none of the {} bytes sent to it for {dead_after:?}", w.bytes));
                w.stalled = true;
                let _ = self.s.shutdown(std::net::Shutdown::Both);
            }
            if w.broken.is_some() {
                w.frames.clear();
                w.bytes = 0;
            }
            self.cv.notify_all();
            if w.bytes == 0 {
                return;
            }
        }
    }

    /// The stall this side closed the connection for: what its reader, which only sees the
    /// close, says in its place.
    fn stall(&self) -> Option<String> {
        let w = self.m.lock().unwrap();
        w.broken.clone().filter(|_| w.stalled)
    }
}

/// How long a side about to end waits for its last words to be taken by the socket.
const LAST_WORDS: Duration = Duration::from_secs(10);

fn send(w: &Arc<Wire>, m: &Msg) -> Result<()> {
    w.put(&frame(m)?)
}

/// `Msg::Report` of a report not owned.
#[derive(Serialize)]
enum ReportRef<'a> {
    Report(&'a Report),
}

/// A message's frame, length and body in one buffer, so it goes out in one `write` (one
/// segment under `TCP_NODELAY`) and a broadcast encodes it once. One larger than the peer
/// takes is refused here, where it can be said why, and never sent (RC2).
fn frame(m: &impl Serialize) -> Result<Vec<u8>> {
    let mut f = vec![0u8; 4];
    serde_json::to_writer(&mut f, m)?;
    let n = f.len() - 4;
    if n > max_frame() {
        let kind = String::from_utf8_lossy(&f[4..64.min(f.len())]).split('"').nth(1).unwrap_or("?").to_string();
        bail!("coordinator: this host's `{kind}` message is {n} bytes, more than the {} a message may be", max_frame());
    }
    f[..4].copy_from_slice(&(n as u32).to_be_bytes());
    Ok(f)
}

/// What a read of the socket came to: bytes, or none for a tick (`timing().2`).
enum Tick {
    Bytes,
    Quiet,
}

/// Fill `buf` from the socket, calling `tick` on every read (it counts the peer alive) and
/// every read timeout (it declares a silent one dead); either sends a heartbeat when one is due.
fn read_full(s: &mut TcpStream, buf: &mut [u8], tick: &mut dyn FnMut(Tick) -> Result<()>) -> Result<()> {
    let mut filled = 0;
    while filled < buf.len() {
        match s.read(&mut buf[filled..]) {
            Ok(0) => bail!("connection closed"),
            Ok(n) => {
                filled += n;
                tick(Tick::Bytes)?;
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted) => tick(Tick::Quiet)?,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn recv(s: &mut TcpStream, idle: &mut dyn FnMut(Tick) -> Result<()>) -> Result<Msg> {
    let mut hdr = [0u8; 4];
    read_full(s, &mut hdr, idle)?;
    let len = u32::from_be_bytes(hdr) as usize;
    if len > max_frame() {
        bail!("frame of {len} bytes");
    }
    let mut body = vec![0u8; len];
    read_full(s, &mut body, idle)?;
    Ok(serde_json::from_slice(&body)?)
}

/// The liveness of a reader thread's connection: heartbeat the peer whenever this side has
/// sent nothing for `HEARTBEAT` (checked on every read and read timeout, so a side that only
/// receives still beats), give up on it after `DEAD_AFTER` of hearing nothing, not a byte of a
/// message still arriving.
struct Liveness {
    last: Instant,
    writer: Arc<Wire>,
}

impl Liveness {
    fn tick(&mut self, t: Tick) -> Result<()> {
        if matches!(t, Tick::Bytes) {
            return self.seen();
        }
        let dead_after = timing().1;
        if self.last.elapsed() > dead_after {
            bail!("no message for {dead_after:?}");
        }
        self.beat()
    }
    /// Something arrived.
    fn seen(&mut self) -> Result<()> {
        self.last = Instant::now();
        self.beat()
    }
    /// Send a heartbeat if this side has been quiet for `HEARTBEAT`.
    fn beat(&self) -> Result<()> {
        {
            // what waits to be sent is a beat already, or the peer has stalled, which `drain` says
            let w = self.writer.m.lock().unwrap();
            if w.sent.elapsed() < timing().0 || w.bytes > 0 {
                return Ok(());
            }
        }
        send(&self.writer, &Msg::Heartbeat).context("heartbeat")
    }
}

fn configure(s: &TcpStream) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(timing().2))?;
    Ok(())
}

// ---------------------------------------------------------------- the client

struct TBar {
    /// This host's participants, and those that have not left.
    all: usize,
    expected: usize,
    arrived: usize,
    /// The server's release count for this scope, as last heard.
    generation: u64,
    departure_releases: u64,
    /// `Leave` sent: no participant of this host will arrive again.
    left: bool,
}

/// The runs rank 0 granted this host, by ticket, until a writer takes them.
#[derive(Default)]
struct Grants {
    next_ticket: u64,
    /// Runs received, per dataset, in the order the server sent them.
    seen: HashMap<String, u64>,
    untaken: HashMap<u64, (String, Option<(i64, i64)>)>,
}

/// Rank 0's verdict on the merged report (`Msg::Result`).
#[derive(Debug, Clone)]
pub struct End {
    pub ok: bool,
    pub fingerprint: u64,
    pub error: Option<String>,
    pub stopped: bool,
}

#[derive(Default)]
struct Events {
    welcome: Option<Value>,
    /// Rank 0 has asked this host's clock.
    clocked: bool,
    started: Option<(f64, Vec<String>, Value)>,
    result: Option<End>,
    judge: Option<Value>,
    /// The `Changes` received and not yet taken by `judge_wait`.
    changes: Vec<Vec<Change>>,
    /// The hashes rank 0 asked the paths of.
    names: Option<Vec<u64>>,
}

struct ClientState {
    bars: Mutex<HashMap<String, TBar>>,
    cv: Condvar,
    events: Mutex<Events>,
    ecv: Condvar,
    writer: Arc<Wire>,
    aborted: Arc<AtomicBool>,
    reason: Mutex<Option<String>>,
    efds: Eventfds,
    grants: Mutex<Grants>,
    /// The server said `Halt`.
    halted: AtomicBool,
    /// This host's rank, and its clock less rank 0's and the bound on it (seconds, from `Start`).
    rank: i64,
    offset: Mutex<(f64, f64)>,
    /// Each release received, from rank 0's sending to this host's receipt on rank 0's clock
    /// (A4: what carrying a barrier across hosts costs), and how many came out under 0.
    release: Mutex<(crate::run::LatHist, u64)>,
}

impl ClientState {
    fn fail(&self, reason: String) {
        let mut r = self.reason.lock().unwrap();
        if r.is_none() {
            *r = Some(reason);
        }
        self.aborted.store(true, Ordering::Relaxed);
        self.cv.notify_all();
        self.ecv.notify_all();
        self.efds.kick();
    }

    fn failure(&self) -> Option<String> {
        self.reason.lock().unwrap().clone()
    }

    /// `send`, but a send the server's going away broke reports why it went, once the reader
    /// has read it (the `Stop` before the close).
    fn tell(&self, m: &impl Serialize) -> Result<()> {
        self.writer.put_bulk(&frame(m)?).map_err(|e| {
            let until = Instant::now() + Duration::from_secs(2);
            while !self.aborted.load(Ordering::Relaxed) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
            self.failure().map_or(e, |r| anyhow!("{r}"))
        })
    }

    /// Wait until `done` holds or the run was aborted.
    fn wait_event<T>(&self, mut done: impl FnMut(&mut Events) -> Option<T>) -> Result<T> {
        let mut ev = self.events.lock().unwrap();
        loop {
            if let Some(t) = done(&mut ev) {
                return Ok(t);
            }
            if self.aborted.load(Ordering::Relaxed) {
                return Err(anyhow!("{}", self.failure().unwrap_or_else(|| "run aborted".into())));
            }
            ev = self.ecv.wait_timeout(ev, Duration::from_millis(50)).unwrap().0;
        }
    }
}

/// A host's connection to the coordinator.
pub struct Tcp {
    st: Arc<ClientState>,
    pub rank: i64,
    pub ranks: i64,
    pub addr: SocketAddr,
    /// What rank 0 gave every rank with `Welcome` (null when nothing).
    pub welcome: Value,
    _reader: JoinHandle<()>,
}

impl Tcp {
    /// Connect (retrying for `CONNECT_WINDOW`), send `Hello`, and wait for the server's
    /// `Welcome`, which it sends once the identity matches the first host's.
    #[allow(clippy::too_many_arguments)]
    pub fn connect(addr: &str, rank: i64, ranks: i64, host: &str, identity: &Value, layers: &Value, participants: &[(String, usize)], aborted: Arc<AtomicBool>) -> Result<Tcp> {
        let (stream, sock) = dial(&resolve(addr)?, CONNECT_WINDOW)?;
        configure(&stream)?;
        let writer = Arc::new(Wire::new(stream.try_clone()?));
        let bars = participants
            .iter()
            .map(|(s, n)| (s.clone(), TBar { all: *n, expected: *n, arrived: 0, generation: 0, departure_releases: 0, left: false }))
            .collect();
        let st = Arc::new(ClientState {
            bars: Mutex::new(bars),
            cv: Condvar::new(),
            events: Mutex::new(Events::default()),
            ecv: Condvar::new(),
            writer: writer.clone(),
            aborted,
            reason: Mutex::new(None),
            efds: Eventfds::default(),
            grants: Mutex::new(Grants::default()),
            halted: AtomicBool::new(false),
            rank,
            offset: Mutex::new((0.0, 0.0)),
            release: Mutex::new(Default::default()),
        });
        send(&writer, &Msg::Hello { rank, ranks, host: host.to_string(), identity: identity.clone(), layers: layers.clone(), participants: participants.to_vec(), facts: crate::run::host_facts() })?;
        let reader = {
            let st = st.clone();
            let mut stream = stream;
            let mut live = Liveness { last: Instant::now(), writer };
            std::thread::Builder::new()
                .name("coord-client".into())
                .spawn(move || {
                    let _cpu = crate::counters::CountedThread;
                    // the connection's own failure names its other end (RC3: "connection closed"
                    // alone, when rank 0 died); a `Stop`'s reason names who it is of
                    match client_loop(&st, &mut stream, &mut live) {
                        Ok(None) => {}
                        Ok(Some(reason)) => st.fail(reason),
                        Err(e) => st.fail(format!("coordinator {sock}: {}", st.writer.stall().unwrap_or_else(|| format!("{e:#}")))),
                    }
                })
                .map_err(|e| crate::run::refused_thread("the coordinator's client", e))?
        };
        let welcome = st.wait_event(|e| e.welcome.clone()).with_context(|| format!("coordinator {sock} refused rank {rank}"))?;
        Ok(Tcp { st, rank, ranks, addr: sock, welcome, _reader: reader })
    }

    /// This host's clock less rank 0's and the bound on it, by its rank (`Report::clocks`), as rank
    /// 0 measured them before the gate and `Start` brought them: known once `ready` has returned.
    pub fn clock(&self) -> crate::gate::Clocks {
        let at = BTreeMap::from([(self.rank, *self.st.offset.lock().unwrap())]);
        crate::gate::Clocks::from_rounds(&at, &at)
    }

    /// Waits until rank 0 asks this host's clock, which a run's does once every host is connected
    /// (each has checked its roots before) and it has marked its state roots.
    pub fn others_checked(&self) -> Result<()> {
        self.st.wait_event(|e| e.clocked.then_some(()))
    }

    /// Startup checks are done here; blocks until every host says so. Returns the common
    /// start time and the hosts by rank.
    pub fn ready(&self) -> Result<(f64, Vec<String>)> {
        self.ready_shared().map(|(t0, hosts, _)| (t0, hosts))
    }

    /// `ready`, and what rank 0 shared with every rank (`Server::share`; null when nothing).
    pub fn ready_shared(&self) -> Result<(f64, Vec<String>, Value)> {
        self.st.tell(&Msg::Ready)?;
        self.st.wait_event(|e| e.started.clone())
    }

    /// Send this host's report for the reduction, the changes of names its ops made first, in
    /// pieces (`Stats::mutations` is not in the report itself).
    pub fn report(&self, r: &Report) -> Result<()> {
        for piece in r.stats.mutations.chunks(changes_a_frame()) {
            self.st.tell(&Msg::Changes(piece.iter().map(|m| m.change()).collect()))?;
        }
        self.st.tell(&ReportRef::Report(r))
    }

    /// Send rank 0 what this host has finished so far (a datagen's progress).
    pub fn progress(&self, doc: &Value) -> Result<()> {
        self.st.tell(&Msg::Progress(doc.clone()))
    }

    /// Send this host's `Done` document (a datagen's counts) for rank 0 to gather.
    pub fn done(&self, doc: &Value) -> Result<()> {
        self.st.tell(&Msg::Done(doc.clone()))
    }

    /// Wait for what rank 0 gives every host to judge its answers by (`Server::judge`), giving
    /// `keep` each piece of every host's changes of names as it comes; `None` when rank 0's
    /// verdict came first (it failed before the judging), which `result` gives.
    pub fn judge_wait(&self, mut keep: impl FnMut(Vec<Change>)) -> Result<Option<Value>> {
        loop {
            let (pieces, end) = self.st.wait_event(|e| {
                // (the last round before the gate came by the same message)
                let end = e.judge.clone().filter(|v| v["round"].is_null()).map(Some).or_else(|| e.result.as_ref().map(|_| None));
                (end.is_some() || !e.changes.is_empty()).then(|| (std::mem::take(&mut e.changes), end))
            })?;
            pieces.into_iter().for_each(&mut keep);
            if let Some(v) = end {
                return Ok(v);
            }
        }
    }

    /// The documents rank 0 gave every host in round `n` of a datagen's state (`datagen::Rounds`),
    /// carried by the same message; an error when the run ended first.
    pub fn round(&self, n: u64) -> Result<Value> {
        self.st.wait_event(|e| match &e.judge {
            Some(v) if v["round"] == n => Some(Ok(v["docs"].clone())),
            _ => e.result.as_ref().map(|r| Err(anyhow!("{}", r.error.clone().unwrap_or_else(|| "the coordinator ended".into())))),
        })?
    }

    /// Wait for rank 0's verdict on the merged report: `(ok, fingerprint, error)`.
    pub fn result(&self) -> Result<(bool, u64, Option<String>)> {
        self.result_naming(|_| BTreeMap::new()).map(|e| (e.ok, e.fingerprint, e.error))
    }

    /// `result`, answering rank 0 meanwhile when it asks the paths of names (`Server::paths`).
    pub fn result_naming(&self, paths: impl Fn(&[u64]) -> BTreeMap<u64, String>) -> Result<End> {
        loop {
            let (names, end) = self.st.wait_event(|e| (e.names.is_some() || e.result.is_some()).then(|| (e.names.take(), e.result.clone())))?;
            if let Some(r) = end {
                return Ok(r);
            }
            if let Some(n) = names {
                self.st.tell(&Msg::Named(paths(&n)))?;
            }
        }
    }

    /// Ask rank 0 for the next run of `dataset`; the ticket names the answer.
    pub fn claim(&self, dataset: &str) -> Result<u64> {
        let ticket = {
            let mut g = self.st.grants.lock().unwrap();
            g.next_ticket += 1;
            g.next_ticket
        };
        self.st.tell(&Msg::Claim { dataset: dataset.to_string(), ticket })?;
        Ok(ticket)
    }

    /// Wait until the answer to `ticket` is in (it stays there for `take_grant`).
    pub fn wait_grant(&self, ticket: u64) -> Result<()> {
        self.st.wait_event(|_| self.st.grants.lock().unwrap().untaken.contains_key(&ticket).then_some(()))
    }

    /// The answer to `ticket`, taken (none when it is not in yet).
    pub fn take_grant(&self, ticket: u64) -> Option<Option<(i64, i64)>> {
        self.st.grants.lock().unwrap().untaken.remove(&ticket).map(|(_, run)| run)
    }

    /// The runs of `dataset` received so far, and those of them no writer has taken, read
    /// together.
    pub fn grant_book(&self, dataset: &str) -> (u64, Vec<(i64, i64)>) {
        let g = self.st.grants.lock().unwrap();
        (g.seen.get(dataset).copied().unwrap_or(0), g.untaken.values().filter(|(d, _)| d == dataset).filter_map(|(_, r)| *r).collect())
    }

    /// Stop the datagen on every host (Ctrl-C here).
    pub fn halt(&self) -> Result<()> {
        self.st.tell(&Msg::Halt)
    }

    /// The server said `Halt`.
    pub fn halted(&self) -> bool {
        self.st.halted.load(Ordering::Relaxed)
    }
}

/// A client's reader, to the `Result` (none) or a `Stop` (its reason).
fn client_loop(st: &ClientState, stream: &mut TcpStream, live: &mut Liveness) -> Result<Option<String>> {
    loop {
        let m = recv(stream, &mut |t| live.tick(t))?;
        match m {
            Msg::Welcome { doc } => {
                st.events.lock().unwrap().welcome = Some(doc);
                st.ecv.notify_all();
            }
            Msg::Start { t0, hosts, share, offsets } => {
                *st.offset.lock().unwrap() = offsets.get(&st.rank).copied().unwrap_or((0.0, 0.0));
                st.events.lock().unwrap().started = Some((t0, hosts, share));
                st.ecv.notify_all();
            }
            Msg::Release { scope, generation, sent } => {
                if sent > 0.0 {
                    let late = unix_now() - st.offset.lock().unwrap().0 - sent;
                    let mut r = st.release.lock().unwrap();
                    r.0.add((late.max(0.0) * 1e9) as u64);
                    r.1 += (late < 0.0) as u64;
                }
                if let Some(b) = st.bars.lock().unwrap().get_mut(&scope) {
                    b.generation = generation;
                }
                st.cv.notify_all();
                st.efds.kick();
            }
            Msg::Grant { dataset, ticket, run } => {
                // under the events lock, which `wait_grant` waits on
                let _ev = st.events.lock().unwrap();
                let mut g = st.grants.lock().unwrap();
                if run.is_some() {
                    *g.seen.entry(dataset.clone()).or_insert(0) += 1;
                }
                g.untaken.insert(ticket, (dataset, run));
                st.ecv.notify_all();
            }
            Msg::Halt => {
                st.halted.store(true, Ordering::Relaxed);
                st.ecv.notify_all();
            }
            Msg::Changes(c) => {
                st.events.lock().unwrap().changes.push(c);
                st.ecv.notify_all();
            }
            Msg::Names(n) => {
                st.events.lock().unwrap().names = Some(n);
                st.ecv.notify_all();
            }
            Msg::Judge(v) => {
                st.events.lock().unwrap().judge = Some(v);
                st.ecv.notify_all();
            }
            Msg::Result { ok, fingerprint, error, stopped } => {
                st.events.lock().unwrap().result = Some(End { ok, fingerprint, error, stopped });
                st.ecv.notify_all();
                return Ok(None);
            }
            Msg::Stop { reason } => return Ok(Some(reason)),
            Msg::Heartbeat => {}
            Msg::Clock { seq } => {
                send(&st.writer, &Msg::ClockReply { seq, t: unix_now() })?;
                let mut ev = st.events.lock().unwrap();
                if !ev.clocked {
                    ev.clocked = true;
                    st.ecv.notify_all();
                }
            }
            other => bail!("unexpected message from the coordinator: {other:?}"),
        }
    }
}

impl Coordinator for Tcp {
    fn release_latency(&self) -> Option<(crate::run::LatHist, u64)> {
        let r = self.st.release.lock().unwrap();
        (r.0.count > 0).then(|| r.clone())
    }

    fn barrier(&self, scope: &str, aborted: &AtomicBool) -> Result<Duration> {
        let t = Instant::now();
        let my_gen = self.arrive(scope)?;
        let mut bars = self.st.bars.lock().unwrap();
        loop {
            if bars.get(scope).map_or(true, |b| b.generation > my_gen) {
                return Ok(t.elapsed());
            }
            if aborted.load(Ordering::Relaxed) || self.st.aborted.load(Ordering::Relaxed) {
                bail!("barrier `{scope}`: {}", self.st.failure().unwrap_or_else(|| "run aborted while waiting".into()));
            }
            bars = self.st.cv.wait_timeout(bars, Duration::from_millis(50)).unwrap().0;
        }
    }

    fn arrive(&self, scope: &str) -> Result<u64> {
        let mut bars = self.st.bars.lock().unwrap();
        let Some(bar) = bars.get_mut(scope) else { bail!("barrier `{scope}`: no participants registered on this host") };
        let my_gen = bar.generation;
        bar.arrived += 1;
        if bar.arrived >= bar.expected {
            bar.arrived = 0;
            bar.departure_releases += (bar.expected < bar.all) as u64;
            send(&self.st.writer, &Msg::Arrive { scope: scope.to_string() }).with_context(|| format!("barrier `{scope}`"))?;
        }
        Ok(my_gen)
    }

    fn released(&self, scope: &str, generation: u64) -> bool {
        self.st.bars.lock().unwrap().get(scope).map_or(true, |b| b.generation > generation)
    }

    fn subscribe(&self, eventfd: RawFd) {
        self.st.efds.add(eventfd);
    }

    fn unsubscribe(&self, eventfd: RawFd) {
        self.st.efds.remove(eventfd);
    }

    fn leave(&self, scope: &str) {
        let mut bars = self.st.bars.lock().unwrap();
        let Some(bar) = bars.get_mut(scope) else { return };
        bar.expected = bar.expected.saturating_sub(1);
        if bar.arrived > 0 && bar.arrived >= bar.expected {
            bar.arrived = 0;
            bar.departure_releases += 1;
            if let Err(e) = send(&self.st.writer, &Msg::Arrive { scope: scope.to_string() }) {
                self.st.fail(format!("barrier `{scope}`: {e:#}"));
            }
        }
        if bar.expected == 0 && bar.arrived == 0 && !bar.left {
            bar.left = true;
            if let Err(e) = send(&self.st.writer, &Msg::Leave { scope: scope.to_string() }) {
                self.st.fail(format!("barrier `{scope}`: {e:#}"));
            }
        }
    }

    fn departure_releases(&self) -> Vec<(String, u64)> {
        let bars = self.st.bars.lock().unwrap();
        let mut v: Vec<_> = bars.iter().filter(|(_, b)| b.departure_releases > 0).map(|(s, b)| (s.clone(), b.departure_releases)).collect();
        v.sort();
        v
    }

    /// The process may end next, so the reason is waited for until the socket has it.
    fn stop(&self, reason: &str) {
        let _ = send(&self.st.writer, &Msg::Stop { reason: reason.to_string() });
        self.st.writer.until(0, Some(Instant::now() + LAST_WORDS));
    }

    fn abort_reason(&self) -> Option<String> {
        self.st.failure()
    }
}

/// Every address the coordinator's name gives, in the resolver's order.
fn resolve(addr: &str) -> Result<Vec<SocketAddr>> {
    let all: Vec<SocketAddr> = addr.to_socket_addrs().with_context(|| format!("coordinator address `{addr}`"))?.collect();
    if all.is_empty() {
        bail!("coordinator address `{addr}` resolves to nothing");
    }
    Ok(all)
}

/// Whether the host of `addr` (HOST:PORT) is one that means this machine alone: an address, which
/// is listened on as given, or `localhost`.
fn means_itself(addr: &str) -> bool {
    let host = addr.rsplit_once(':').map_or(addr, |(h, _)| h).trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_ascii_lowercase();
    host.parse::<std::net::IpAddr>().is_ok() || host.ends_with(".localhost") || matches!(host.as_str(), "localhost" | "localhost.localdomain" | "ip6-localhost" | "ip6-loopback")
}

/// The socket rank 0 listens on for `addr`, `at` as this host resolves it, and whether it is every
/// address of the host. A host's own name is often a loopback address to itself alone (Debian's
/// installer and cloud-init write `127.0.1.1 NAME` in /etc/hosts), where no other host would find
/// rank 0 (RC5: they tried for `CONNECT_WINDOW`); an address or `localhost` is taken as it is said.
fn listen(addr: &str, at: &[SocketAddr]) -> Result<(TcpListener, bool)> {
    match at.iter().find(|a| a.ip().is_loopback()) {
        Some(a) if !means_itself(addr) => Ok((listen_everywhere(a.port())?, true)),
        _ => Ok((TcpListener::bind(at)?, false)),
    }
}

/// Listen at `port` on every address, IPv4's and IPv6's, or IPv4's where there is no IPv6. A port
/// in use is an error, never a reason to try the other.
fn listen_everywhere(port: u16) -> std::io::Result<TcpListener> {
    use std::os::fd::{FromRawFd, OwnedFd};
    let check = |r: libc::c_int| if r < 0 { Err(std::io::Error::last_os_error()) } else { Ok(r) };
    let both = || -> std::io::Result<TcpListener> {
        // SAFETY: plain socket calls; the descriptor is owned from the start
        unsafe {
            let s = OwnedFd::from_raw_fd(check(libc::socket(libc::AF_INET6, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0))?);
            // IPv4 too whatever net.ipv6.bindv6only says, and the address again after a run just ended
            for (level, name, v) in [(libc::IPPROTO_IPV6, libc::IPV6_V6ONLY, 0), (libc::SOL_SOCKET, libc::SO_REUSEADDR, 1)] {
                let v: libc::c_int = v;
                check(libc::setsockopt(s.as_raw_fd(), level, name, &v as *const _ as *const libc::c_void, size_of::<libc::c_int>() as libc::socklen_t))?;
            }
            let mut a: libc::sockaddr_in6 = std::mem::zeroed();
            a.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            a.sin6_port = port.to_be();
            check(libc::bind(s.as_raw_fd(), &a as *const _ as *const libc::sockaddr, size_of::<libc::sockaddr_in6>() as libc::socklen_t))?;
            check(libc::listen(s.as_raw_fd(), 1024))?;
            Ok(TcpListener::from(s))
        }
    };
    match both() {
        Err(e) if matches!(e.raw_os_error(), Some(libc::EAFNOSUPPORT | libc::EADDRNOTAVAIL)) => TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port)),
        r => r,
    }
}

/// A connection to the first of `addrs` that takes one, each tried in turn until `window` is up:
/// a name with both AAAA and A records may give first the one the coordinator is not on (RC3).
fn dial(addrs: &[SocketAddr], window: Duration) -> Result<(TcpStream, SocketAddr)> {
    let deadline = Instant::now() + window;
    loop {
        let mut errors = Vec::new();
        for a in addrs {
            match TcpStream::connect_timeout(a, Duration::from_secs(2)) {
                Ok(s) => return Ok((s, *a)),
                Err(e) => errors.push(format!("{a}: {e}")),
            }
        }
        if Instant::now() >= deadline {
            bail!("coordinator {} (gave up after {window:?})", errors.join("; "));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

// ---------------------------------------------------------------- the server

struct SBar {
    /// Hosts with participants, and those of them that have not left.
    all: usize,
    expected: usize,
    arrived: HashSet<i64>,
    generation: u64,
    departure_releases: u64,
}

#[derive(Default)]
struct SState {
    conns: BTreeMap<i64, Arc<Wire>>,
    /// The first host's identity (its rank, its name, the canonical hash, the document).
    identity: Option<(i64, String, String, Value)>,
    /// The ranks whose `Hello` was accepted: what the accept loop counts (a connection that
    /// never sends one is no host).
    said_hello: BTreeMap<i64, String>,
    hosts: BTreeMap<i64, String>,
    /// Each host's options block, from its `Hello`.
    layers: BTreeMap<i64, Value>,
    /// Each host's facts (`run::host_facts`), from its `Hello`.
    facts: BTreeMap<i64, Value>,
    ready: HashSet<i64>,
    started: Option<f64>,
    /// What `Start` carries to every rank (`Server::share`).
    share: Value,
    /// What `Welcome` carries; none while rank 0 has not given it (`Server::start_held`),
    /// and a host whose identity matches waits for it.
    welcome: Option<Value>,
    bars: BTreeMap<String, SBar>,
    reports: BTreeMap<i64, Report>,
    /// Every host's changes of names, in the pieces they came in (32 bytes a change), until
    /// `Server::judge` has sent them on.
    changes: VecDeque<Vec<Change>>,
    /// The hosts' answers to `Names`, and how many have answered.
    named: BTreeMap<u64, String>,
    named_by: i64,
    /// Each host's `Done` document, by rank.
    done: BTreeMap<i64, Value>,
    /// Each host's latest `Progress` document, by rank.
    progress: BTreeMap<i64, Value>,
    failed: Option<String>,
    finished: bool,
    /// The ranks refused on their own socket, never among `conns`: what `refuse` counts.
    told: HashSet<i64>,
    /// The server is out of scope, or cannot accept: nobody more will hear anything.
    gone: bool,
    /// Connections that have gone away, and the ranks of those that had said `Hello`.
    closed: usize,
    closed_ranks: HashSet<i64>,
    /// A datagen's claims not yet answered: rank, dataset, ticket.
    claims: VecDeque<(i64, String, u64)>,
    /// Some host sent `Halt`: a datagen is stopping, and a host going away is no failure.
    halted: bool,
    /// Each rank's last `ClockReply`: its round, its clock, and this side's when it arrived.
    clock: BTreeMap<i64, (u64, f64, f64)>,
    clock_seq: u64,
    /// The offsets of the last clock rounds before the gate and their bounds, which `Start`
    /// carries (A4).
    offsets: BTreeMap<i64, (f64, f64)>,
    /// With --results, every host's verdict on the run's directory, read from its ready file
    /// before the gate opened (`results.rs`).
    results_ready: Vec<Value>,
}

struct ServerState {
    ranks: i64,
    m: Mutex<SState>,
    cv: Condvar,
}

impl ServerState {
    /// Send every host `m`. One that cannot be sent fails the run: a `Start` never sent would
    /// leave every host at the gate.
    fn broadcast(&self, s: &mut SState, m: &Msg) {
        match frame(m) {
            Ok(f) => {
                for w in s.conns.values() {
                    let _ = w.put(&f);
                }
            }
            Err(e) => self.fail(s, format!("{e:#}")),
        }
    }

    fn fail(&self, s: &mut SState, reason: String) {
        if s.finished {
            return;
        }
        if s.failed.is_none() {
            s.failed = Some(reason.clone());
            self.broadcast(s, &Msg::Stop { reason });
        }
        self.cv.notify_all();
    }

    fn check_release(&self, s: &mut SState, scope: &str) {
        let Some(b) = s.bars.get_mut(scope) else { return };
        if !b.arrived.is_empty() && b.arrived.len() >= b.expected {
            b.arrived.clear();
            b.generation += 1;
            b.departure_releases += (b.expected < b.all) as u64;
            let m = Msg::Release { scope: scope.to_string(), generation: b.generation, sent: unix_now() };
            self.broadcast(s, &m);
        }
    }
}

/// The coordinator rank 0 runs in-process. `start` binds and accepts `ranks` connections
/// in the background; `merged` waits for every host's report.
pub struct Server {
    st: Arc<ServerState>,
    pub addr: SocketAddr,
    /// The name given, when it is this host's loopback here and every address is listened on.
    wide: Option<String>,
    /// When the connect window ends.
    until: Instant,
}

impl Server {
    pub fn start(addr: &str, ranks: i64) -> Result<Server> {
        let s = Server::start_held(addr, ranks)?;
        s.welcome(Value::Null);
        Ok(s)
    }

    /// `start`, with every host's `Welcome` held until `welcome` gives what it carries (or
    /// `stop` refuses them all): rank 0 listens before it reads what only it reads, so a
    /// failure there reaches every host.
    pub fn start_held(addr: &str, ranks: i64) -> Result<Server> {
        crate::limits::room_for_hosts(ranks).context("coordinator")?;
        let (listener, wide) = listen(addr, &resolve(addr)?).with_context(|| format!("coordinator: binding {addr}"))?;
        let bound = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let st = Arc::new(ServerState { ranks, m: Mutex::new(SState::default()), cv: Condvar::new() });
        {
            let st = st.clone();
            std::thread::Builder::new()
                .name("coord-accept".into())
                .spawn(move || counted(|| accept_loop(st, listener, ranks)))
                .map_err(|e| crate::run::refused_thread("the coordinator", e))?;
        }
        Ok(Server { st, addr: bound, wide: wide.then(|| addr.rsplit_once(':').map_or(addr, |(h, _)| h).to_string()), until: Instant::now() + CONNECT_WINDOW })
    }

    /// Where rank 0 listens, as it is printed.
    pub fn listening(&self) -> String {
        match &self.wide {
            None => format!("coordinator listening on {}", self.addr),
            Some(name) => format!("coordinator listening on every address of this host, port {}: `{name}` is a loopback address here, which no other host reaches", self.addr.port()),
        }
    }

    /// Give every rank `v` with `Welcome`, releasing those waiting for it.
    pub fn welcome(&self, v: Value) {
        self.st.m.lock().unwrap().welcome = Some(v);
        self.st.cv.notify_all();
    }

    /// Rank 0's last word when it goes no further (a refusal, nothing to do): every other
    /// host gets `v` with `Welcome`, and this waits (up to `CONNECT_WINDOW`) until each has.
    /// Rank 0 does not connect, and a host leaving after it is no failure.
    pub fn last_word(&self, v: Value) {
        let mut s = self.st.m.lock().unwrap();
        s.finished = true;
        s.welcome = Some(v);
        self.st.cv.notify_all();
        let deadline = Instant::now() + CONNECT_WINDOW;
        while (s.conns.len() as i64) < self.st.ranks - 1 && Instant::now() < deadline {
            s = self.st.cv.wait_timeout(s, Duration::from_millis(20)).unwrap().0;
        }
    }

    /// Give every rank `v` with `Start`: rank 0 calls it before its own `ready`, so the gate
    /// cannot open without it.
    pub fn share(&self, v: Value) {
        self.st.m.lock().unwrap().share = v;
    }

    /// Every host's rank, name, and options block (`Hello`), by rank; complete once the start
    /// gate has opened.
    pub fn hosts(&self) -> Vec<(i64, String, Value)> {
        let s = self.st.m.lock().unwrap();
        s.hosts.iter().map(|(r, h)| (*r, h.clone(), s.layers.get(r).cloned().unwrap_or(Value::Null))).collect()
    }

    /// With --results, every host's verdict on the run's directory, as rank 0 read them from
    /// their ready files before the gate opened.
    pub fn results_ready(&self) -> Vec<Value> {
        self.st.m.lock().unwrap().results_ready.clone()
    }

    /// Every host's facts (`run::host_facts`, from its `Hello`), by rank.
    pub fn facts(&self) -> BTreeMap<i64, Value> {
        self.st.m.lock().unwrap().facts.clone()
    }

    /// Every host's facts once every host's `Hello` is in: rank 0 calls it before its own
    /// `ready`, so what it judges of them (a lock's constraints at the gate, contract 0.11) is
    /// judged before the gate can open. An error when the run failed meanwhile.
    pub fn all_facts(&self) -> Result<BTreeMap<i64, Value>> {
        let mut s = self.st.m.lock().unwrap();
        loop {
            if let Some(f) = &s.failed {
                bail!("{f}");
            }
            if s.facts.len() as i64 >= self.st.ranks {
                return Ok(s.facts.clone());
            }
            s = self.st.cv.wait_timeout(s, Duration::from_millis(100)).unwrap().0;
        }
    }

    /// Host-level departure releases (a generation completed without a host whose participants had
    /// all left), per scope.
    pub fn departure_releases(&self) -> Vec<(String, u64)> {
        let s = self.st.m.lock().unwrap();
        s.bars.iter().filter(|(_, b)| b.departure_releases > 0).map(|(k, b)| (k.clone(), b.departure_releases)).collect()
    }

    /// Wait for every host's report and merge them (`Report::merge_all`).
    pub fn merged(&self) -> Result<Report> {
        let mut s = self.st.m.lock().unwrap();
        loop {
            if let Some(r) = &s.failed {
                bail!("{r}");
            }
            if s.reports.len() as i64 == self.st.ranks {
                let reports: Vec<Report> = std::mem::take(&mut s.reports).into_values().collect();
                let departures = self.departure_releases_locked(&s);
                // no connection waits for the merge
                drop(s);
                let mut merged = Report::merge_all(reports);
                for (scope, n) in departures {
                    match merged.departure_releases.iter_mut().find(|(k, _)| *k == scope) {
                        Some(e) => e.1 += n,
                        None => merged.departure_releases.push((scope, n)),
                    }
                }
                merged.departure_releases.sort();
                return Ok(merged);
            }
            s = self.st.cv.wait_timeout(s, Duration::from_millis(50)).unwrap().0;
        }
    }

    /// Wait for every host's `Done` document, by rank; a host's failure ends the wait. Once
    /// halted, a host that went away without one counts as stopped.
    pub fn gathered(&self) -> Result<BTreeMap<i64, Value>> {
        let mut s = self.st.m.lock().unwrap();
        loop {
            if let Some(r) = &s.failed {
                bail!("{r}");
            }
            let gone = if s.halted { s.closed_ranks.iter().filter(|r| !s.done.contains_key(r)).count() } else { 0 };
            if (s.done.len() + gone) as i64 == self.st.ranks {
                return Ok(std::mem::take(&mut s.done));
            }
            s = self.st.cv.wait_timeout(s, Duration::from_millis(50)).unwrap().0;
        }
    }

    /// Each host's latest `Progress` document, by rank (the hosts heard from so far).
    pub fn progress(&self) -> BTreeMap<i64, Value> {
        self.st.m.lock().unwrap().progress.clone()
    }

    /// Wait until every host has said `Hello` and been welcomed.
    pub fn wait_connected(&self) -> Result<()> {
        let mut s = self.st.m.lock().unwrap();
        loop {
            if let Some(r) = &s.failed {
                bail!("{r}");
            }
            if s.conns.len() as i64 == self.st.ranks {
                return Ok(());
            }
            s = self.st.cv.wait_timeout(s, Duration::from_millis(20)).unwrap().0;
        }
    }

    /// The next claim to answer (rank, dataset, ticket), waiting up to `wait` for one.
    pub fn next_claim(&self, wait: Duration) -> Option<(i64, String, u64)> {
        let mut s = self.st.m.lock().unwrap();
        if s.claims.is_empty() {
            s = self.st.cv.wait_timeout(s, wait).unwrap().0;
        }
        s.claims.pop_front()
    }

    /// Answer rank `rank`'s claim `ticket`. Grants to one rank are sent in the order made.
    pub fn grant(&self, rank: i64, dataset: &str, ticket: u64, run: Option<(i64, i64)>) {
        let s = self.st.m.lock().unwrap();
        if let Some(w) = s.conns.get(&rank) {
            let _ = send(w, &Msg::Grant { dataset: dataset.to_string(), ticket, run });
        }
    }

    /// Every connected rank's clock against this one's, by rank: `(offset, bound)` in seconds,
    /// the rank's wall clock minus rank 0's, from the round of `rounds` with the shortest round
    /// trip, true to within `bound`, half that round trip (Cristian's method: the answer was
    /// read somewhere between the question and its reply). Rounds go to one rank at a time, so
    /// no rank's answer waits behind another's.
    pub fn clocks(&self, rounds: usize) -> Result<BTreeMap<i64, (f64, f64)>> {
        let ranks: Vec<i64> = self.st.m.lock().unwrap().conns.keys().copied().collect();
        let mut out = BTreeMap::new();
        for rank in ranks {
            let mut best: Option<(f64, f64)> = None;
            for _ in 0..rounds.max(1) {
                let mut s = self.st.m.lock().unwrap();
                s.clock_seq += 1;
                let seq = s.clock_seq;
                let Some(w) = s.conns.get(&rank).cloned() else { bail!("rank {rank}: not connected") };
                let t1 = unix_now();
                send(&w, &Msg::Clock { seq })?;
                let deadline = Instant::now() + timing().1;
                loop {
                    if let Some(f) = &s.failed {
                        bail!("{f}");
                    }
                    if let Some(&(got, t2, t4)) = s.clock.get(&rank) {
                        if got == seq {
                            let half = (t4 - t1).max(0.0) / 2.0;
                            if best.is_none_or(|(_, b)| half < b) {
                                best = Some((t2 - (t1 + t4) / 2.0, half));
                            }
                            break;
                        }
                    }
                    if Instant::now() >= deadline {
                        bail!("rank {rank}: no answer to the clock's round within {:?}", timing().1);
                    }
                    s = self.st.cv.wait_timeout(s, Duration::from_millis(20)).unwrap().0;
                }
            }
            out.insert(rank, best.expect("a round at least"));
        }
        let mut s = self.st.m.lock().unwrap();
        if s.started.is_none() {
            s.offsets = out.clone();
        }
        Ok(out)
    }

    /// The `Done` documents in so far, by rank (what a capture set records of a rank lost).
    pub fn done_so_far(&self) -> BTreeMap<i64, Value> {
        self.st.m.lock().unwrap().done.clone()
    }

    /// Some host sent `Halt`.
    pub fn halted(&self) -> bool {
        self.st.m.lock().unwrap().halted
    }

    fn departure_releases_locked(&self, s: &SState) -> Vec<(String, u64)> {
        s.bars.iter().filter(|(_, b)| b.departure_releases > 0).map(|(k, b)| (k.clone(), b.departure_releases)).collect()
    }

    /// Give every host the changes of names every host sent with its report, in pieces, each
    /// let go once sent, and then `v` to judge its answers by (brief item 84's stage 3); each
    /// answers with its `Done`, which `gathered` waits for. The state's lock is held for none of
    /// the sending, so every connection is read and beats meanwhile.
    pub fn judge(&self, v: Value) -> Result<()> {
        let conns: Vec<(String, Arc<Wire>)> = {
            let s = self.st.m.lock().unwrap();
            s.conns.iter().map(|(r, w)| (format!("rank {r} ({})", s.hosts[r]), w.clone())).collect()
        };
        let mut last = Some(Msg::Judge(v));
        loop {
            let piece = {
                let mut s = self.st.m.lock().unwrap();
                if let Some(f) = &s.failed {
                    bail!("{f}");
                }
                s.changes.pop_front().map(Msg::Changes)
            };
            let Some(m) = piece.or_else(|| last.take()) else { return Ok(()) };
            let f = frame(&m)?;
            for (who, w) in &conns {
                w.put_bulk(&f).map_err(|e| anyhow!("{}", self.st.m.lock().unwrap().failed.clone().unwrap_or_else(|| format!("{who}: {e:#}"))))?;
            }
        }
    }

    /// The paths of `names` (hashes) that hosts other than rank 0 changed: each is asked, and
    /// answers from `Tcp::result_naming`.
    pub fn paths(&self, names: Vec<u64>) -> Result<BTreeMap<u64, String>> {
        let f = frame(&Msg::Names(names))?;
        let mut s = self.st.m.lock().unwrap();
        for (_, w) in s.conns.iter().filter(|(r, _)| **r != 0) {
            let _ = w.put(&f);
        }
        loop {
            if let Some(f) = &s.failed {
                bail!("{f}");
            }
            if s.named_by == self.st.ranks - 1 {
                return Ok(std::mem::take(&mut s.named));
            }
            s = self.st.cv.wait_timeout(s, Duration::from_millis(50)).unwrap().0;
        }
    }

    /// Rank 0's verdict on the merged report, sent to every host; the last message. Waits
    /// (briefly) for the other hosts to close, so that rank 0 exiting with their heartbeats
    /// unread cannot reset a connection before its `Result` was read.
    pub fn finish(&self, ok: bool, fingerprint: u64, error: Option<String>) {
        let _ = self.end(End { ok, fingerprint, error, stopped: false });
    }

    /// `finish`, of a run that may have stopped at a certain failure. An error when a `Stop` came
    /// first, a signal here or another host's end: the hosts have been told that the run failed,
    /// so it failed here too (RC4: rank 0 passed it).
    pub fn end(&self, e: End) -> Result<()> {
        let End { ok, fingerprint, error, stopped } = e;
        let mut s = self.st.m.lock().unwrap();
        s.finished = true;
        let failed = s.failed.clone();
        if failed.is_none() {
            self.st.broadcast(&mut s, &Msg::Result { ok, fingerprint, error, stopped });
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while (s.closed as i64) < self.st.ranks - 1 && Instant::now() < deadline {
            s = self.st.cv.wait_timeout(s, Duration::from_millis(20)).unwrap().0;
        }
        failed.map_or(Ok(()), |f| Err(anyhow!("{f}")))
    }

    /// Abort every host (the server's own run failed before the reduction).
    pub fn stop(&self, reason: &str) {
        let mut s = self.st.m.lock().unwrap();
        self.st.fail(&mut s, reason.to_string());
    }

    /// `stop`, by a rank 0 about to exit: a host that has not connected yet would find nobody
    /// and wait out the connect window without the reason (RC2), so this waits for each, to the
    /// end of the window or until `quit` (Ctrl-C here), and each hears it in answer to its Hello.
    pub fn refuse(&self, reason: &str, quit: impl Fn() -> bool) {
        self.stop(reason);
        let mut s = self.st.m.lock().unwrap();
        let missing = |s: &SState| (1..self.st.ranks).filter(|r| !s.conns.contains_key(r) && !s.told.contains(r)).count();
        let waits = |s: &SState| missing(s) > 0 && !s.finished && !s.gone && Instant::now() < self.until && !quit();
        if waits(&s) {
            let why = s.failed.clone().unwrap_or_default();
            crate::eprintln_or_drop!("rank 0 goes no further: {why}\nwaiting up to {} s for {} host(s) not yet connected, to tell them (Ctrl-C ends the wait)", self.until.saturating_duration_since(Instant::now()).as_secs(), missing(&s));
        }
        while waits(&s) {
            s = self.st.cv.wait_timeout(s, Duration::from_millis(50)).unwrap().0;
        }
    }
}

/// Rank 0's process may end as soon as its own client hears a `Stop` (its run refused because
/// another host's `Hello` came first, or a third host refused): that frame went out from
/// inside a connection thread's turn under the state lock, which may still owe the same
/// `Stop` to the other hosts (a refused host's own, then the broadcast, in rank order).
/// Taking the lock once here, as the server goes out of scope, lets that turn finish, so no
/// host hears its socket close in place of the reason (2026-10-14); then what still waits on a
/// connection is given `LAST_WORDS` to be taken.
impl Drop for Server {
    fn drop(&mut self) {
        let conns: Vec<Arc<Wire>> = match self.st.m.lock() {
            Ok(mut s) => {
                s.gone = true;
                s.conns.values().cloned().collect()
            }
            Err(_) => return,
        };
        let until = Instant::now() + LAST_WORDS;
        for w in conns {
            w.until(0, Some(until));
        }
    }
}

/// Every host's Hello is in.
fn all_here(s: &SState, ranks: i64) -> bool {
    s.said_hello.len() as i64 >= ranks
}

/// The ranks of `ranks` that are not `here`, with the names of those that have connected, eight at
/// most and the count of the others.
fn missing(s: &SState, ranks: i64, here: impl Fn(&i64) -> bool) -> String {
    let all: Vec<i64> = (0..ranks).filter(|r| !here(r)).collect();
    let each: Vec<String> = all.iter().take(8).map(|r| match s.said_hello.get(r) {
        Some(h) => format!("{r} ({h})"),
        None => r.to_string(),
    }).collect();
    let more = if all.len() > each.len() { format!(", and {} more", all.len() - each.len()) } else { String::new() };
    format!("rank{} {}{more}", if all.len() == 1 { "" } else { "s" }, each.join(", "))
}

/// What the hosts wait for one another at, said on rank 0 once it has lasted twice a heartbeat
/// (10 s) and again each time that has doubled, with the ranks not there yet (RC5: a host that was
/// alive and got nowhere, its storage hung before the gate or after the run, held every other
/// without a word). It ends nothing: how long is too long is the user's to say.
#[derive(Default)]
struct Late {
    /// The wait, when it began, and when it is next said.
    at: Option<(&'static str, Instant, Duration)>,
}

impl Late {
    fn line(&mut self, s: &SState, ranks: i64) -> Option<String> {
        let full = |n: usize| n as i64 >= ranks;
        let wait = if s.failed.is_some() || s.finished || s.halted {
            None
        } else if !full(s.said_hello.len()) {
            Some("to connect")
        } else if s.started.is_none() {
            (!s.ready.is_empty()).then_some("to be ready to start")
        } else if !s.reports.is_empty() || !s.done.is_empty() {
            (!full(s.reports.len().max(s.done.len()))).then_some("to end its share")
        } else {
            None
        };
        let Some(what) = wait else {
            self.at = None;
            return None;
        };
        if self.at.is_none_or(|(w, _, _)| w != what) {
            self.at = Some((what, Instant::now(), timing().0 * 2));
        }
        let (_, since, next) = self.at.as_mut()?;
        let waited = since.elapsed();
        if waited < *next {
            return None;
        }
        *next = waited * 2;
        let who = missing(s, ranks, |r| match what {
            "to connect" => s.said_hello.contains_key(r),
            "to be ready to start" => s.ready.contains(r),
            _ => s.reports.contains_key(r) || s.done.contains_key(r),
        });
        Some(format!("coordinator: waiting {:.0} s so far for {who} {what}", waited.as_secs_f64()))
    }
}

/// To the server's end: a process that comes once every host has is told so (`serve`; RC3: the
/// listener was closed, and it tried for `CONNECT_WINDOW`).
fn accept_loop(st: Arc<ServerState>, listener: TcpListener, ranks: i64) {
    use std::os::fd::AsRawFd;
    let deadline = Instant::now() + CONNECT_WINDOW;
    let mut late = Late::default();
    loop {
        // a connection that sends no Hello (a port probe, a launcher's readiness check) is no host
        // and does not count (one that comes after a failure still hears why)
        let all = {
            let s = st.m.lock().unwrap();
            if s.gone {
                return;
            }
            let line = late.line(&s, ranks);
            let all = all_here(&s, ranks);
            drop(s);
            if let Some(l) = line {
                crate::eprintln_or_drop!("{l}");
            }
            all
        };
        if all {
            // the run is on: asleep until somebody comes, but for a look at `gone`
            let mut p = libc::pollfd { fd: listener.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            if unsafe { libc::poll(&mut p, 1, timing().2.as_millis() as i32) } <= 0 {
                continue;
            }
        }
        match listener.accept() {
            Ok((stream, peer)) => {
                // an IPv4 host as itself on a socket of both families
                let peer = SocketAddr::new(peer.ip().to_canonical(), peer.port());
                let of = st.clone();
                let started = std::thread::Builder::new().name(format!("coord-{peer}")).spawn(move || counted(|| serve(of, stream, peer)));
                if let Err(e) = started {
                    let why = format!("{:#}", crate::run::refused_thread(&format!("the coordinator's connection to {peer}"), e));
                    st.fail(&mut st.m.lock().unwrap(), why);
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => {
                if !all && Instant::now() >= deadline {
                    let mut s = st.m.lock().unwrap();
                    if all_here(&s, ranks) {
                        continue;
                    }
                    let n = s.said_hello.len();
                    let who = missing(&s, ranks, |r| s.said_hello.contains_key(r));
                    st.fail(&mut s, format!("coordinator: {n} of {ranks} hosts connected within {CONNECT_WINDOW:?}; not {who}"));
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            // every host is here: the run needs no other
            Err(_) if all => return,
            Err(e) => {
                let mut s = st.m.lock().unwrap();
                s.gone = true;
                let hint = if e.raw_os_error() == Some(libc::EMFILE) { " (rank 0's limit of open files, `ulimit -n`)" } else { "" };
                st.fail(&mut s, format!("coordinator: accept: {e}{hint}"));
                return;
            }
        }
    }
}

/// A connection's first message, which must be a `Hello` within `DEAD_AFTER`; anything else
/// (a close, bytes that are no frame, another message, silence) says it is no host.
fn read_hello(stream: &mut TcpStream) -> Result<Msg> {
    configure(stream)?;
    let (start, dead_after) = (Instant::now(), timing().1);
    let mut idle = |_| if start.elapsed() > dead_after { Err(anyhow!("no Hello within {dead_after:?}")) } else { Ok(()) };
    let m = recv(stream, &mut idle)?;
    if !matches!(m, Msg::Hello { .. }) {
        bail!("expected Hello, got {m:?}");
    }
    Ok(m)
}

fn serve(st: Arc<ServerState>, stream: TcpStream, peer: SocketAddr) {
    let mut stream = stream;
    let hello = match read_hello(&mut stream) {
        Ok(m) => m,
        Err(e) => {
            // no host (a port probe, a launcher's readiness check): dropped, and the run goes
            // on; only a Hello counts toward the ranks (2026-10-14)
            crate::eprintln_or_drop!("coordinator: ignored a connection from {peer} that sent no Hello: {e:#}");
            return;
        }
    };
    let writer = match stream.try_clone() {
        Ok(w) => Arc::new(Wire::new(w)),
        Err(e) => {
            let mut s = st.m.lock().unwrap();
            st.fail(&mut s, format!("coordinator: {peer}: {e}"));
            return;
        }
    };
    if let Msg::Hello { rank, host, .. } = &hello {
        // one too many is no host of this run, which goes on without a word of it on the others
        let s = st.m.lock().unwrap();
        if all_here(&s, st.ranks) {
            let who: Vec<String> = s.said_hello.iter().take(8).map(|(r, h)| format!("rank {r} is {h}")).collect();
            let more = if s.said_hello.len() > who.len() { ", …" } else { "" };
            let reason = format!("its {} hosts are all connected ({}{more}); give another run a --coordinator port of its own", st.ranks, who.join(", "));
            drop(s);
            crate::eprintln_or_drop!("coordinator: refused {host} ({peer}) as rank {rank}: every host is connected");
            let _ = send(&writer, &Msg::Stop { reason });
            writer.until(0, Some(Instant::now() + LAST_WORDS));
            return;
        }
    }
    let mut live = Liveness { last: Instant::now(), writer: writer.clone() };
    let mut who = peer.to_string();
    let mut rank = None;
    let r = serve_loop(&st, hello, &mut stream, &writer, &mut live, &mut who, &mut rank);
    let mut s = st.m.lock().unwrap();
    if let Err(e) = r {
        // a stopping datagen's host may go away; its last note stands
        if !s.finished && !s.halted {
            st.fail(&mut s, format!("{who}: {}", writer.stall().unwrap_or_else(|| format!("{e:#}"))));
        }
    }
    s.closed += 1;
    if let Some(r) = rank {
        s.closed_ranks.insert(r);
    }
    st.cv.notify_all();
}

/// The version of aeiou a host runs, in every identity: two versions may issue other ops, or
/// say other things to each other, for one abstract (RC2: they were merged in silence).
pub const VERSION: &str = "aeiou_version";

/// The fields of `mine` that differ from rank `r0`'s (host `name0`) `theirs`, one line each;
/// `params` is compared parameter by parameter.
fn identity_differences(mine: &Value, theirs: &Value, r0: i64, name0: &str) -> Vec<String> {
    let mut out = Vec::new();
    if mine[VERSION] != theirs[VERSION] {
        let v = |x: &Value| x[VERSION].as_str().unwrap_or("of an unknown version").to_string();
        out.push(format!("it runs aeiou {} and rank {r0} ({name0}) runs aeiou {}; run one version on every host", v(mine), v(theirs)));
        // what else differs may only be what the one says and the other does not
        return out;
    }
    let keys: std::collections::BTreeSet<&String> = mine.as_object().into_iter().chain(theirs.as_object()).flat_map(|o| o.keys()).collect();
    for k in keys {
        let (a, b) = (&mine[k], &theirs[k]);
        if a == b {
            continue;
        }
        if k == "params" && a.is_object() && b.is_object() {
            let names: std::collections::BTreeSet<&String> = a.as_object().into_iter().chain(b.as_object()).flat_map(|o| o.keys()).collect();
            for n in names {
                if a[n] != b[n] {
                    out.push(format!("params.{n} {} differs from rank {r0}'s {}", a[n], b[n]));
                }
            }
        } else if k == "hooks" {
            let (a, b) = (crate::hook::public(a), crate::hook::public(b));
            out.push(if a == b { format!("hooks {a} differs from rank {r0}'s only in what is redacted there") } else { format!("hooks {a} differs from rank {r0}'s {b}") });
        } else {
            out.push(format!("{k} {a} differs from rank {r0}'s {b}"));
        }
    }
    if out.is_empty() {
        out.push(format!("identity differs from rank {r0}'s"));
    }
    out
}

fn serve_loop(st: &ServerState, hello: Msg, stream: &mut TcpStream, writer: &Arc<Wire>, live: &mut Liveness, who: &mut String, rank_out: &mut Option<i64>) -> Result<()> {
    let rank = {
        live.seen()?;
        let Msg::Hello { rank, ranks, host, identity, layers, participants, facts } = hello else { bail!("expected Hello") };
        *who = format!("rank {rank} ({host})");
        let hash = crate::canon::sha256_hex(&identity);
        let mut s = st.m.lock().unwrap();
        let refusal = if ranks != st.ranks {
            Some(format!("{who}: --ranks {ranks}, the coordinator was started for {}", st.ranks))
        } else if rank < 0 || rank >= st.ranks {
            Some(format!("{who}: rank {rank} is out of range: {} hosts are ranks 0 to {}", st.ranks, st.ranks - 1))
        } else if let Some(first) = s.said_hello.get(&rank) {
            Some(format!("{who}: rank {rank} is already connected, from {first}: two processes were given `--rank {rank}`"))
        } else {
            match &s.identity {
                Some((r0, name, h0, id0)) if *h0 != hash => Some(format!("{who}: not the same run: {}", identity_differences(&identity, id0, *r0, name).join("; "))),
                _ => None,
            }
        };
        if let Some(e) = refusal {
            // the refused host is not registered, so it hears the reason on its own socket
            // (or why the run had failed already, if it had)
            let reason = s.failed.clone().unwrap_or_else(|| e.clone());
            let _ = send(writer, &Msg::Stop { reason });
            s.told.insert(rank);
            st.fail(&mut s, e.clone());
            bail!("{e}");
        }
        if s.identity.is_none() {
            s.identity = Some((rank, host.clone(), hash, identity));
        }
        s.said_hello.insert(rank, host.clone());
        st.cv.notify_all();
        // rank 0 may still be reading what Welcome carries; keep the host alive meanwhile (and
        // since nothing reads its socket here, its silence says nothing)
        while s.welcome.is_none() && s.failed.is_none() {
            s = st.cv.wait_timeout(s, Duration::from_millis(100)).unwrap().0;
            live.last = Instant::now();
            live.beat()?;
        }
        if let Some(e) = s.failed.clone() {
            // not registered, so not in the broadcast that carried the failure
            let _ = send(writer, &Msg::Stop { reason: e.clone() });
            s.told.insert(rank);
            st.cv.notify_all();
            bail!("{e}");
        }
        s.layers.insert(rank, layers);
        s.facts.insert(rank, facts);
        s.conns.insert(rank, writer.clone());
        s.hosts.insert(rank, host);
        for (scope, n) in participants {
            if n > 0 {
                let b = s.bars.entry(scope).or_insert_with(|| SBar { all: 0, expected: 0, arrived: HashSet::new(), generation: 0, departure_releases: 0 });
                b.all += 1;
                b.expected += 1;
            }
        }
        send(writer, &Msg::Welcome { doc: s.welcome.clone().unwrap_or_default() })?;
        st.cv.notify_all();
        *rank_out = Some(rank);
        rank
    };
    loop {
        let m = recv(stream, &mut |t| live.tick(t))?;
        let mut s = st.m.lock().unwrap();
        if s.failed.is_some() {
            return Ok(());
        }
        match m {
            Msg::Ready => {
                s.ready.insert(rank);
                if s.ready.len() as i64 == st.ranks {
                    // with --results, every host's ready file read where it wrote it: one not
                    // there is a host that does not share the run's directory (`results.rs`)
                    if let Some(dir) = s.welcome.as_ref().and_then(|w| w["results"]["dir"].as_str()).map(std::path::PathBuf::from) {
                        let hosts: Vec<(i64, String)> = s.hosts.iter().map(|(r, h)| (*r, h.clone())).collect();
                        match crate::results::read_ready(&dir, &hosts) {
                            Ok(v) => s.results_ready = v,
                            Err(e) => {
                                st.fail(&mut s, format!("{e:#}"));
                                return Ok(());
                            }
                        }
                    }
                    let t0 = unix_now();
                    s.started = Some(t0);
                    let hosts: Vec<String> = s.hosts.values().cloned().collect();
                    let start = Msg::Start { t0, hosts, share: s.share.clone(), offsets: s.offsets.clone() };
                    st.broadcast(&mut s, &start);
                }
            }
            Msg::Arrive { scope } => {
                let Some(b) = s.bars.get_mut(&scope) else { bail!("Arrive at `{scope}`, which no host registered") };
                b.arrived.insert(rank);
                st.check_release(&mut s, &scope);
            }
            Msg::Leave { scope } => {
                let Some(b) = s.bars.get_mut(&scope) else { bail!("Leave `{scope}`, which no host registered") };
                b.expected = b.expected.saturating_sub(1);
                b.arrived.remove(&rank);
                st.check_release(&mut s, &scope);
            }
            Msg::Report(r) => {
                s.reports.insert(rank, *r);
                st.cv.notify_all();
            }
            Msg::Changes(c) => s.changes.push_back(c),
            Msg::Named(n) => {
                s.named.extend(n);
                s.named_by += 1;
                st.cv.notify_all();
            }
            Msg::Done(d) => {
                s.done.insert(rank, d);
                st.cv.notify_all();
            }
            Msg::Progress(d) => {
                s.progress.insert(rank, d);
            }
            Msg::Claim { dataset, ticket } => {
                s.claims.push_back((rank, dataset, ticket));
                st.cv.notify_all();
            }
            Msg::Halt => {
                if !s.halted {
                    s.halted = true;
                    st.broadcast(&mut s, &Msg::Halt);
                }
                st.cv.notify_all();
            }
            Msg::Stop { reason } => {
                st.fail(&mut s, format!("{who}: {reason}"));
                return Ok(());
            }
            Msg::ClockReply { seq, t } => {
                s.clock.insert(rank, (seq, t, unix_now()));
                st.cv.notify_all();
            }
            Msg::Heartbeat => {}
            other => bail!("unexpected message: {other:?}"),
        }
        if s.finished {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A signal to rank 0 after the run and before its verdict had told the other hosts why their
    /// run failed, and rank 0 then passed it: one verdict, whichever came first (RC4).
    #[test]
    fn a_run_stopped_before_its_verdict_fails_on_every_host() {
        for stop_first in [true, false] {
            let s = Server::start("127.0.0.1:0", 2).unwrap();
            let addr = s.addr.to_string();
            let t = Tcp::connect(&addr, 1, 2, "h", &Value::Null, &Value::Null, &[], Arc::new(AtomicBool::new(false))).unwrap();
            if stop_first {
                s.stop("interrupted (SIGINT)");
            }
            // it hears the verdict and goes, as a host does
            let other = std::thread::spawn(move || t.result().map(|e| e.0).map_err(|e| format!("{e:#}")));
            let mine = s.end(End { ok: true, fingerprint: 1, error: None, stopped: false }).map(|()| true).map_err(|e| format!("{e:#}"));
            if !stop_first {
                s.stop("interrupted (SIGINT)");
            }
            let other = other.join().unwrap();
            assert_eq!(mine.is_ok(), other.is_ok(), "rank 0 {mine:?}, rank 1 {other:?}");
            assert_eq!(mine.is_ok(), !stop_first, "{mine:?}");
            assert!(mine.map_or_else(|e| e.contains("interrupted (SIGINT)"), |_| true));
        }
    }

    /// A host whose clock is a quarter second ahead of rank 0's, by the offset `Start` brings it,
    /// has the instants and phase marks of its own report on rank 0's clock.
    #[test]
    fn a_hosts_own_report_takes_off_its_clocks_offset() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let rank0 = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut idle = |_: Tick| Ok(());
            assert!(matches!(recv(&mut s, &mut idle).unwrap(), Msg::Hello { rank: 1, .. }));
            s.write_all(&frame(&Msg::Welcome { doc: Value::Null }).unwrap()).unwrap();
            while !matches!(recv(&mut s, &mut idle).unwrap(), Msg::Ready) {}
            s.write_all(&frame(&Msg::Start { t0: 0.0, hosts: vec![], share: Value::Null, offsets: BTreeMap::from([(0, (0.0, 0.0)), (1, (0.25, 0.001))]) }).unwrap()).unwrap();
            s
        });
        let t = Tcp::connect(&addr, 1, 2, "h", &Value::Null, &Value::Null, &[], Arc::new(AtomicBool::new(false))).unwrap();
        t.ready().unwrap();
        let mut r = Report::merge_all(vec![]);
        let mut e = crate::clock::Emitted::new(crate::ast::Reduce::Min, true);
        e.add(1_000_000_000);
        e.seal(1);
        r.stats.emits.insert("first".into(), e);
        let mut p = crate::run::PhaseStats::default();
        p.marks.add(500_000_000, 1_500_000_000);
        p.marks.seal(1);
        r.stats.phases.insert("p".into(), p);
        r.clocks = t.clock();
        assert_eq!((&r.clocks.offset, &r.clocks.bound), (&BTreeMap::from([(1, 250_000_000)]), &BTreeMap::from([(1, 1_000_000)])));
        let got = crate::run::emitted(&r);
        assert_eq!((got["emit.first"], got["emit.first.raw"]), (750_000_000.0, 1_000_000_000.0));
        assert_eq!((got["phase.p.start_s"], got["phase.p.end_s"], got["phase.p.wall_s"]), (0.25, 1.25, 1.0));
        drop(rank0.join().unwrap());
    }

    /// A name that gives several addresses (AAAA and A records) reaches the coordinator at the
    /// one it listens on, whichever comes first, and a failure names them all (RC3).
    #[test]
    fn every_address_of_the_coordinators_name_is_tried() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let there = l.local_addr().unwrap();
        let refused = {
            let gone = TcpListener::bind("127.0.0.1:0").unwrap();
            gone.local_addr().unwrap()
        };
        let window = Duration::from_millis(600);
        for addrs in [[refused, there], [there, refused]] {
            let (_, at) = dial(&addrs, window).unwrap();
            assert_eq!(at, there);
        }
        drop(l);
        let e = format!("{:#}", dial(&[refused, there], window).unwrap_err());
        assert!(e.contains(&refused.to_string()) && e.contains(&there.to_string()) && e.contains("gave up after 600ms"), "{e}");
    }

    /// A host whose own name is a loopback address to itself (Debian's `127.0.1.1 NAME`) is reached
    /// by its other addresses, IPv4's and IPv6's; an address or `localhost` is listened on as given,
    /// and a port another run holds is refused either way (RC5).
    #[test]
    fn a_name_that_is_loopback_here_is_listened_on_everywhere() {
        let at = |a: &str, p: u16| vec![SocketAddr::new(a.parse().unwrap(), p)];
        let (l, wide) = listen("node1:0", &at("127.0.1.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        assert!(wide && l.local_addr().unwrap().ip().is_unspecified(), "{l:?}");
        // 127.0.0.9 stands for the address the other hosts have of it
        for a in ["127.0.0.9", "127.0.1.1"] {
            TcpStream::connect((a, port)).unwrap_or_else(|e| panic!("{a}: {e}"));
        }
        if TcpListener::bind("[::1]:0").is_ok() {
            TcpStream::connect(("::1", port)).unwrap();
        }
        // the port is this run's, to a second one of either kind
        for (name, a) in [("node1", "127.0.1.1"), ("127.0.0.1", "127.0.0.1")] {
            let e = listen(&format!("{name}:{port}"), &at(a, port)).err().expect("in use");
            assert_eq!(e.downcast_ref::<std::io::Error>().map(|e| e.kind()), Some(std::io::ErrorKind::AddrInUse), "{e:#}");
        }
        // and one that holds the loopback address alone keeps a wide one off
        let held = TcpListener::bind("127.0.0.1:0").unwrap();
        let p = held.local_addr().unwrap().port();
        assert!(listen(&format!("node1:{p}"), &at("127.0.1.1", p)).is_err());
        for (name, a) in [("localhost:0", "127.0.0.1"), ("127.0.1.1:0", "127.0.1.1"), ("LOCALHOST.:0", "127.0.0.1")] {
            let (l, wide) = listen(name, &at(a, 0)).unwrap();
            assert!(!wide && l.local_addr().unwrap().ip() == at(a, 0)[0].ip(), "{name}: {l:?}");
        }
        let wide = Server { st: Server::start("127.0.0.1:0", 1).unwrap().st.clone(), addr: "0.0.0.0:7311".parse().unwrap(), wide: Some("node1".into()), until: Instant::now() };
        assert_eq!(wide.listening(), "coordinator listening on every address of this host, port 7311: `node1` is a loopback address here, which no other host reaches");
        assert!(means_itself("[::1]:7311") && !means_itself("node1.localdomain:7311"));
        let s = Server::start("127.0.0.1:0", 2).unwrap();
        assert_eq!(s.listening(), format!("coordinator listening on {}", s.addr));
    }
}

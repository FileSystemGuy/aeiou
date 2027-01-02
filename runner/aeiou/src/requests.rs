//! The capture's object requests (`DESIGN_REVIEW.md` §3.96, phase 2 of brief item 54): the
//! library `aeiou-trace capture --requests shim` preloads into the command
//! (`libaeiou_capture.so`, `runner/capture-shim/`), the log it records into (`requests.bin`,
//! `aeiou_interpose::log`, kept as it was written so a converter's bug is fixed by converting
//! again), and what this side makes of it after the run: `requests.jsonl`, one request a line
//! with its response, and the record's account of what the library reached and what it did not.
//! Also the anchors: an unsigned `HEAD` of a name of the capture's own sent to each `--endpoint`
//! at the start and the end, so the store's log, where it shows as a refusal, can be aligned
//! with the capture's clock.
//!
//! `requests.jsonl`: a first line `{"aeiou_requests": 1, ...}`, then a request a line in the
//! order they were sent: `start` (the wall clock when its head was sent, seconds), `end` (when
//! its response's head arrived; the body's end is not seen), `pid`, `tid` (as the process sees
//! them), `process` (its number in the log, where two processes had the pid, as in containers), `via` (`ssl` or
//! `socket`), `fd`, `peer` (from the `connect` that made the socket), `method`, `target`,
//! `request` (the kept headers, names in lower case), `status`, `response`, `received` (the bytes of
//! the body that had come when the client closed the connection, where fewer than the answer's
//! length says), and `truncated`
//! when either head was cut short. Responses are paired with requests in order on each
//! connection, as HTTP/1.1 answers them, a descriptor connected again or an `SSL` given up
//! another connection after it (`Connections`); an informational one (`100 Continue`) is no request's
//! answer and is passed over (`informational`).
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use aeiou_interpose::capture::{self as rec, Record};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Map, Value};

pub const LIBRARY: &str = "libaeiou_capture.so";
pub const LOG: &str = "requests.bin";
pub const FILE: &str = "requests.jsonl";
/// The log's size unless `--requests-buffer` says, all of it reserved before the command starts:
/// about half a million requests.
pub const DEFAULT_BUFFER: u64 = 256 << 20;

/// What a capture under the library still cannot see of object requests.
pub const NOT_SEEN: &str = "object-store requests of clients the library does not reach: TLS inside the program (python-build-standalone's Python, the AWS CRT's s2n, rustls, the JVM), Go's clients (no libc), HTTP/2, a static or setuid binary, and a process whose environment drops LD_PRELOAD (processes.not_reached names those it saw start); and, in a process it reaches, requests on a socket connected before an exec or received from another process, or connected by a call other than libc's connect, those of a thread after it left an SSL call by siglongjmp, those sent or answered through OpenSSL's BIO functions, stdio, sendmmsg, or io_uring, and a head whose first line does not come whole in one call (but the answer to a request sent with Expect), or neither begins one nor follows a message of a stated length (requests.answers_not_seen, requests_not_seen, responses_unpaired, and connections_not_seen count what shows of these)";

/// The calls of the library's own that the trace shows, outside every `--root`.
pub const VISIBLE: &str = "each process's start opens, maps, and closes requests.bin (openat, fstat, mmap, close), and the dynamic loader opens and maps libaeiou_capture.so: both outside every --root, so no reader counts them; and where a connection is closed before its answer has all come, a getsockopt (TCP_INFO) and an ioctl (FIONREAD) of that socket come before the close";

/// The library of the running binary: a build tree's (`target/release/deps/`, where a test
/// build leaves it, else `target/release/`), else the release's `lib/` beside its `bin/`; an
/// error too where its path cannot be written in `LD_PRELOAD`.
pub fn library() -> std::result::Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("the running binary: {e}"))?;
    let dir = exe.parent().unwrap_or(Path::new("/"));
    let near = [dir.join("deps").join(LIBRARY), dir.join(LIBRARY), dir.join("../lib").join(LIBRARY)];
    let found = near.iter().find(|p| p.is_file()).map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()));
    if let Some(p) = found.as_ref().filter(|p| p.to_string_lossy().contains([' ', ':'])) {
        return Err(format!("{}: the dynamic loader ends a name in LD_PRELOAD at a space or a colon, with no way to write one, so it would load nothing: move the release (its bin/ and lib/) to a path without them", p.display()));
    }
    found.ok_or_else(|| format!("{LIBRARY} is not beside {} nor in {}: the release's lib/ holds it (a build: cargo build --release -p aeiou-capture-shim)", dir.display(), dir.join("../lib").display()))
}

/// `--requests-buffer`'s size: bytes, or with `KiB`, `MiB`, `GiB` (or `K`, `M`, `G`, binary).
pub fn parse_size(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim();
    let split = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
    let (n, unit) = t.split_at(split);
    let n: u64 = n.parse().map_err(|_| format!("--requests-buffer {s}: expected a size, as 64MiB or 1GiB"))?;
    let shift = match unit {
        "" => 0,
        "K" | "KiB" => 10,
        "M" | "MiB" => 20,
        "G" | "GiB" => 30,
        _ => return Err(format!("--requests-buffer {s}: the unit is KiB, MiB, or GiB")),
    };
    let v = n.checked_shl(shift).filter(|v| v >> shift == n).ok_or_else(|| format!("--requests-buffer {s}: too large"))?;
    if v < aeiou_interpose::log::MIN_CAPACITY {
        return Err(format!("--requests-buffer {s}: at least {} bytes", aeiou_interpose::log::MIN_CAPACITY));
    }
    Ok(v)
}

/// Make the log the library records into, its blocks reserved: a disk that fills later never
/// reaches the application through it.
pub fn create_log(path: &Path, capacity: u64) -> Result<()> {
    aeiou_interpose::log::create(path, capacity).with_context(|| format!("{}: the request log's {} (--requests-buffer) could not be reserved, so nothing was started", path.display(), crate::dryrun::human_bytes(capacity)))
}

/// A program a process began, by the trace: and whether it opened a connection of the Internet's,
/// itself or a thread or child of its own, where the trace shows that.
#[derive(Debug, Clone, PartialEq)]
pub struct Exec {
    pub pid: u32,
    pub exe: String,
    pub connected: Option<bool>,
}

/// Which program each process and thread of a trace runs, an index of its `execve`s, and what
/// connected: a child's own lines may come before the answer of the call that made it.
#[derive(Default)]
struct Programs {
    of: HashMap<u32, usize>,
    /// those made by a process not known yet, by it
    made: HashMap<u32, Vec<u32>>,
    connected: HashSet<usize>,
    /// those that connected and are not known yet
    whose: HashSet<u32>,
}

impl Programs {
    fn runs(&mut self, pid: u32, program: usize) {
        let mut left = vec![pid];
        while let Some(p) = left.pop() {
            // what it did before it began a program of its own was its parent's program
            if self.whose.remove(&p) {
                self.connected.insert(program);
            }
            self.of.entry(p).or_insert(program);
            left.extend(self.made.remove(&p).unwrap_or_default());
        }
    }
}

/// The successful `execve`s of an strace's text (`-f`, so each line begins with its pid), in order.
pub fn execs(trace: &Path) -> Result<Vec<Exec>> {
    let mut out: Vec<Exec> = Vec::new();
    let mut pending: HashMap<u32, String> = HashMap::new();
    let (mut programs, mut lost) = (Programs::default(), false);
    // the first quoted argument: execve's path, execveat's after its descriptor
    let path_of = |s: &str| s.split('"').nth(1).unwrap_or("").to_string();
    let answer = |s: &str| s.rsplit_once(" = ").and_then(|(_, r)| r.split_whitespace().next()?.parse::<u32>().ok());
    let f = std::fs::File::open(trace).with_context(|| trace.display().to_string())?;
    crate::strace::for_each_line(Box::new(std::io::BufReader::new(f)), |line| {
        let Some((pid, rest)) = line.split_once(char::is_whitespace) else { return Ok(()) };
        let Ok(pid) = pid.parse::<u32>() else { return Ok(()) };
        let Some((_, rest)) = rest.trim_start().split_once(' ') else { return Ok(()) };
        let (call, resumed) = match rest.strip_prefix("<... ") {
            Some(r) => (r.split(' ').next().unwrap_or(""), true),
            None => (rest.split('(').next().unwrap_or(""), false),
        };
        match call {
            "execve" | "execveat" => {
                let path = if resumed { pending.remove(&pid) } else { Some(path_of(rest)) };
                let Some(exe) = path else { return Ok(()) };
                if rest.trim_end().ends_with("<unfinished ...>") {
                    pending.insert(pid, exe);
                } else if answer(rest) == Some(0) {
                    out.push(Exec { pid, exe, connected: None });
                    programs.of.insert(pid, out.len() - 1);
                }
            }
            "clone" | "clone3" | "fork" | "vfork" => {
                if let Some(child) = answer(rest).filter(|c| *c > 0) {
                    match programs.of.get(&pid) {
                        Some(&program) => programs.runs(child, program),
                        None => programs.made.entry(pid).or_default().push(child),
                    }
                }
            }
            "socket" | "connect" | "sendto" | "sendmsg" | "sendmmsg" if rest.contains("AF_INET") => match programs.of.get(&pid) {
                Some(&program) => drop(programs.connected.insert(program)),
                None => drop(programs.whose.insert(pid)),
            },
            // its calls are the ring's
            "io_uring_setup" => match programs.of.get(&pid) {
                Some(&program) => drop(programs.connected.insert(program)),
                None => drop(programs.whose.insert(pid)),
            },
            _ if rest.starts_with("+++ ") => drop(programs.of.remove(&pid)),
            _ => lost |= rest.starts_with("--- aeiou: ") && rest.contains(" event(s) lost "),
        }
        Ok(())
    })?;
    let known = !lost && programs.whose.is_empty();
    for (i, e) in out.iter_mut().enumerate() {
        e.connected = if programs.connected.contains(&i) { Some(true) } else { known.then_some(false) };
    }
    Ok(out)
}

/// What a conversion's account says was sent or answered and could not be followed: a line for
/// the person, or none.
pub fn not_followed(r: &Value) -> Option<String> {
    let of = |k: &str, what: &str| r[k].as_u64().filter(|n| *n > 0).map(|n| format!("{n} {what}"));
    let parts: Vec<String> = [
        of("answers_not_seen", "answer(s) whose head was not seen, their requests kept as unanswered"),
        of("requests_not_seen", "place(s) where a request was sent whose head was not seen"),
        of("responses_unpaired", "answer(s) to no request seen"),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!parts.is_empty()).then(|| format!("{}: a head is seen where one call carries its first line whole (aeiou-trace(1), Object requests)", parts.join("; ")))
}

/// Of the connections whose requests the library could not read (`connections_not_seen`), those to
/// the store, or those to others: a line for the person, or none.
pub fn connections_not_seen(r: &Value, store: bool) -> Option<String> {
    let of: Vec<&Value> = r["connections_not_seen"].as_array()?.iter().filter(|c| c["store"] == json!(store)).collect();
    let n: u64 = of.iter().filter_map(|c| c["connections"].as_u64()).sum();
    if n == 0 {
        return None;
    }
    let mut by: BTreeMap<(&str, &str), (u64, usize, &Value)> = BTreeMap::new();
    for c in &of {
        let e = by.entry((c["peer"].as_str().unwrap_or("?"), c["exe"].as_str().unwrap_or("?"))).or_insert((0, 0, &c["pid"]));
        (e.0, e.1) = (e.0 + c["connections"].as_u64().unwrap_or(0), e.1 + 1);
    }
    let mut who: Vec<String> = by.iter().take(8).map(|((peer, exe), (n, pids, pid))| format!("{n} to {peer} of {exe} ({})", if *pids > 1 { format!("{pids} processes") } else { format!("pid {pid}") })).collect();
    if by.len() > who.len() {
        who.push(format!("{} more, in capture.json", by.len() - who.len()));
    }
    Some(if store {
        format!("the requests on {n} connection(s) to the store were not seen, their TLS inside the program or HTTP/2: {} (only the store's own log has them)", who.join(", "))
    } else {
        format!("what was sent on {n} connection(s) to others than the store was not seen, TLS inside the program or HTTP/2: {}", who.join(", "))
    })
}

/// The processes the trace saw begin that the library did not: a line for the person, or none.
/// One known to have made no connection is not told of, nor, where that is not known, ldconfig,
/// which Python's `ctypes.util.find_library` runs. They leave the requests no less `complete`:
/// a connection is not one to the store.
pub fn not_reached_by(r: &Value) -> Option<String> {
    let ldconfig = |p: &Value| p["exe"].as_str().is_some_and(|e| e.rsplit('/').next().is_some_and(|n| n.starts_with("ldconfig")));
    let told = |p: &&Value| p["connected"].as_bool().unwrap_or(!ldconfig(p));
    let missed: Vec<&Value> = r["processes"]["not_reached"].as_array()?.iter().filter(told).collect();
    if missed.is_empty() {
        return None;
    }
    let names: Vec<String> = missed.iter().map(|p| format!("{} (pid {})", p["exe"].as_str().unwrap_or("?"), p["pid"])).collect();
    Some(format!("{} process(es) began without the library (LD_PRELOAD dropped from its environment, or a static or setuid binary); their requests are not in {FILE}: {}", missed.len(), names.join(", ")))
}

/// Why the requests a capture recorded are not all there, by the conversion's account of them
/// (`capture.json`'s `requests`, whose keys an older capture has too); none when they are.
pub fn incomplete_because(r: &Value) -> Vec<String> {
    let (l, n) = (&r["log"], |v: &Value| v.as_u64().filter(|n| *n > 0));
    let mut why: Vec<String> = r["error"].as_str().map(|e| format!("{LOG} could not be converted: {e} (aeiou-trace capture --convert converts it again)")).into_iter().collect();
    if let Some(d) = n(&l["dropped"]) {
        why.push(format!("{d} record(s) of the request log dropped ({} bytes), its {} bytes full: capture again with a larger --requests-buffer", l["dropped_bytes"], l["capacity"]));
    }
    if let Some(t) = n(&l["torn"]) {
        why.push(format!("{t} record(s) of the request log cut short, their process ended while writing them"));
    }
    if let Some(b) = n(&l["unreadable_bytes"]) {
        why.push(format!("{b} byte(s) at the end of the request log not read"));
    }
    why.extend(not_followed(r));
    why.extend(connections_not_seen(r, true));
    why
}

/// Whether a status is of an informational response, which the request's own answer follows
/// (`100 Continue` to a PUT sent with `Expect: 100-continue`, `103 Early Hints`); 101 is a last
/// answer, the connection another protocol's after it.
pub fn informational(status: i64) -> bool {
    (100..200).contains(&status) && status != 101
}

/// A head's text split: its first line, and its headers by lower-cased name (repeats joined
/// with `, `).
fn split_head(text: &str) -> (String, Map<String, Value>) {
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("").to_string();
    let mut h = Map::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
            match h.get_mut(&k) {
                Some(Value::String(s)) => {
                    s.push_str(", ");
                    s.push_str(v);
                }
                _ => {
                    h.insert(k, json!(v));
                }
            }
        }
    }
    (first, h)
}

/// A request line's method, target, and version (empty when it was cut before it): the target
/// is all between, a space some client sent raw in it included.
fn request_line(line: &str) -> (&str, &str, &str) {
    let (method, rest) = line.split_once(' ').unwrap_or((line, ""));
    let (target, version) = rest.rfind(" HTTP/").map_or((rest, ""), |i| (&rest[..i], &rest[i + 1..]));
    (method, target, version)
}

/// An address and port as a peer is written: an IPv4 one that an IPv6 socket has mapped
/// (`::ffff:10.0.0.1`, as Java's do) is the IPv4 one.
fn address(ip: std::net::IpAddr, port: u16) -> String {
    std::net::SocketAddr::new(ip.to_canonical(), port).to_string()
}

fn peer_of(family: u16, port: u16, addr: &[u8; 16]) -> Option<String> {
    match family as i32 {
        libc::AF_INET => Some(address(<[u8; 4]>::try_from(&addr[..4]).unwrap().into(), port)),
        libc::AF_INET6 => Some(address((*addr).into(), port)),
        libc::AF_UNIX => Some("unix".into()),
        _ => None,
    }
}

/// A connection of the command's, by its `connect`.
#[derive(Default)]
struct Socket {
    /// The process that connected it, and the address.
    who: Process,
    peer: String,
    /// The server its `ClientHello` names, and the one a proxy was asked for (`CONNECT`).
    name: Option<String>,
    tunnel: Option<String>,
    /// Whether data went over it in TLS no hooked SSL call wrote, and whether a hooked one was seen to.
    own_tls: bool,
    ssl: bool,
}

impl Socket {
    /// The servers it is to, `HOST:PORT`, the one to say first.
    fn to(&self) -> Vec<String> {
        if let Some(t) = &self.tunnel {
            return vec![t.to_ascii_lowercase()];
        }
        let port = self.peer.rsplit_once(':').map_or("", |(_, p)| p);
        self.name.iter().map(|n| format!("{}:{port}", n.to_ascii_lowercase())).chain([self.peer.clone()]).collect()
    }
}

/// `HOST[:PORT]` with its port, `tls`'s own where it has none, in lower case, an address as a peer's.
fn server(host: &str, tls: bool) -> String {
    let (h, p) = host.rsplit_once(':').filter(|(h, p)| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()) && (!h.contains(':') || h.ends_with(']'))).unwrap_or((host, if tls { "443" } else { "80" }));
    match (h.trim_start_matches('[').trim_end_matches(']').parse(), p.parse()) {
        (Ok(ip), Ok(port)) => address(ip, port),
        _ => format!("{}:{p}", h.to_ascii_lowercase()),
    }
}

/// Whether a server is Amazon S3's by its name, `s3.` or `s3-` at a label's start as `objectlog.rs` reads it.
fn is_s3(server: &str) -> bool {
    server.contains(".amazonaws.com") && server.split('.').any(|l| l == "s3" || l.starts_with("s3-") || l.starts_with("s3express"))
}

/// The servers that are the object store. Where every `--endpoint` names a host, those: by their
/// names, their addresses, and each name a request seen asked for at one of these. Else each that
/// was sent a request seen too, but Amazon's that is not S3 (STS, which gives a client its
/// credentials).
struct Store {
    endpoints: Vec<String>,
    /// By the names requests asked for, and by address.
    hosts: BTreeSet<String>,
    peers: BTreeSet<String>,
    /// An endpoint names no host (`s3://BUCKET`), or Amazon's: any name of S3's is the store's.
    amazon: bool,
}

impl Store {
    /// `addresses`: those the endpoints' names had when the capture sent its anchors; `proxies`, the
    /// peers that were asked for a tunnel, whose address is no server's.
    fn new(endpoints: &[String], addresses: &[String], proxies: &BTreeSet<&str>, reqs: &[Value]) -> Store {
        let named: Vec<Option<String>> = endpoints.iter().map(|u| http_parts(u).map(|(tls, h, p, _)| server(&format!("{h}:{p}"), tls))).collect();
        let decide = !named.is_empty() && named.iter().all(Option::is_some);
        let mut s = Store { amazon: named.iter().any(|h| h.as_deref().is_none_or(is_s3)), endpoints: named.into_iter().flatten().collect(), hosts: BTreeSet::new(), peers: addresses.iter().cloned().collect() };
        // each pair of a name asked for and the address it was asked at
        let mut asked: BTreeSet<(String, Option<&str>)> = BTreeSet::new();
        for q in reqs {
            let host = q["request"]["host"].as_str().map(|h| server(h, q["via"] == "ssl")).unwrap_or_default();
            if host.contains(".amazonaws.com") && !is_s3(&host) {
                continue;
            }
            let direct = q["target"].as_str().is_none_or(|t| !t.contains("://") || t.starts_with('/'));
            asked.insert((host, q["peer"].as_str().filter(|p| direct && !proxies.contains(p))));
        }
        // first the addresses of the endpoints' names, then the other names at these
        for named in [true, false] {
            for (host, peer) in &asked {
                let store = !decide || if named { s.named(host) } else { s.endpoints.iter().chain(&s.peers).any(|e| Some(e.as_str()) == *peer) };
                if store {
                    s.amazon |= is_s3(host);
                    s.hosts.insert(host.clone());
                    if named {
                        s.peers.extend(peer.map(str::to_string));
                    }
                }
            }
        }
        s
    }

    /// Whether `t` is an endpoint's name, or a bucket's own below its store's, either way.
    fn named(&self, t: &str) -> bool {
        let below = |a: &str, b: &str| a.strip_suffix(b).is_some_and(|p| p.ends_with('.'));
        self.amazon && is_s3(t) || self.endpoints.iter().any(|e| t == e || below(t, e) || below(e, t))
    }

    fn has(&self, s: &Socket) -> bool {
        let to = |t: &String| self.hosts.contains(t) || self.named(t);
        // many names may share an address: it alone tells only where no name was asked for
        s.to().iter().any(to) || s.name.is_none() && s.tunnel.is_none() && self.peers.contains(&s.peer)
    }
}

fn seconds(ns: u64) -> f64 {
    ns as f64 / 1e9
}

/// A process of the log: its id in its own PID namespace, and its number in the log, which tells
/// two containers' of one id apart (0 in a log from before 2026-12-30).
type Process = (u32, u32);

/// The connections of a log's processes. A descriptor's number, or an `SSL *`'s address, names
/// one connection after another: a request left unanswered on one (a keep-alive connection the
/// store had closed, a timeout) waits for no answer that arrives on the next.
#[derive(Default)]
struct Connections {
    /// By process, then by way and number (a head's `via` and `conn`), the last one in `waiting`.
    now: HashMap<Process, HashMap<(u8, u64), usize>>,
    /// The SSL connection last seen on a process's descriptor.
    ssl_on: HashMap<(Process, i32), u64>,
    waiting: Vec<Waiting>,
}

/// One connection's requests not answered yet, by their place in the list, and answers logged
/// before their request: the library records a send once the kernel has taken it, and another
/// thread may have read the answer by then.
#[derive(Default)]
struct Waiting {
    requests: VecDeque<Asked>,
    early: VecDeque<Answer>,
    /// The last request sent, answered or not.
    last: Option<Sent>,
    /// Where the message of the last answer ends, by its length.
    answered_to: Option<u64>,
    /// The request that answer is to, and where its body begins, until the connection is over.
    begun: Option<(usize, u64)>,
    /// The bytes received when the first of `requests` was sent, where no other then waited: its
    /// answer is past them.
    after: Option<u64>,
}

/// What waits for an answer.
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    /// The request at this place in the list.
    For(usize),
    /// A tunnel through a proxy (`CONNECT`), which is no request of a store's.
    Tunnel,
    /// Bytes sent where a request begins that the library did not take for one.
    Unseen,
}

/// A request sent: its place in the list, where its body ends, and whether it has one.
struct Sent {
    no: usize,
    ends: Option<u64>,
    body: bool,
}

impl Waiting {
    /// Whether a head sent at `place` is the last request's body, in which it looked like one: a
    /// body is owed by the bytes that went, or, where they were not counted or the body names no
    /// length (`chunked`), while the request is not answered. After its answer it is a request:
    /// bytes may have gone in a way the library does not count.
    fn in_body(&self, place: &rec::Place) -> bool {
        let Some(s) = self.last.as_ref().filter(|s| self.requests.back() == Some(&Asked::For(s.no))) else { return false };
        match (place.at, s.ends) {
            (Some(at), Some(ends)) => at < ends,
            _ => s.body,
        }
    }

    /// The first that waits left without its answer when a request is sent at `place`: bytes had
    /// come since it was sent, past the last answer, so its answer came, and its head was not seen
    /// as one. The next answer is not its.
    fn missed(&mut self, place: &rec::Place) -> Option<Asked> {
        let from = self.after?.max(self.answered_to.unwrap_or(0));
        if place.other? <= from {
            return None;
        }
        self.after = None;
        self.requests.pop_front()
    }

    /// Whether what was sent before `place`, past the last request's message, was a request not
    /// seen as one; one that waits for its answer yet waits in the line.
    fn unseen(&mut self, place: &rec::Place) -> bool {
        // an empty line some clients send after a body is none
        if !self.last.as_ref().and_then(|s| s.ends).zip(place.at).is_some_and(|(ends, at)| at > ends + 2) {
            return false;
        }
        if !self.requests.is_empty() || place.other.is_some() && place.other == self.answered_to {
            self.wait(Asked::Unseen, place);
        }
        true
    }

    fn wait(&mut self, who: Asked, place: &rec::Place) {
        if self.requests.is_empty() {
            self.after = place.other;
        }
        self.requests.push_back(who);
    }

    /// Whether a head received at `place` is the last answer's body. Not when a request was sent
    /// before it with nothing else waiting: its client had read the answer before.
    fn in_answer(&self, place: &rec::Place) -> bool {
        let (Some(at), Some(ends)) = (place.at, self.answered_to) else { return false };
        at < ends && !self.after.is_some_and(|n| at >= n)
    }
}

/// The length of a message's body by its headers: `None` when it has one of no stated length.
fn body_length(headers: &Map<String, Value>) -> Option<u64> {
    if headers.contains_key("transfer-encoding") {
        return None;
    }
    headers.get("content-length").map_or(Some(0), |v| v.as_str().and_then(|v| v.parse().ok()))
}

/// Where the message whose head stood at `place` ends, its body `body` bytes.
fn ends(place: &rec::Place, body: Option<u64>) -> Option<u64> {
    Some(place.at.filter(|_| place.len > 0)? + place.len as u64 + body?)
}

struct Answer {
    time_ns: u64,
    status: Option<u16>,
    reason: String,
    headers: Map<String, Value>,
    truncated: bool,
    place: rec::Place,
}

impl Answer {
    /// Where its message ends, the answer to a request of `method`.
    fn ends(&self, method: &Value) -> Option<u64> {
        let none = method == "HEAD" || matches!(self.status, Some(204 | 304));
        let stated = !self.truncated && self.headers.contains_key("content-length");
        ends(&self.place, if none { Some(0) } else { body_length(&self.headers).filter(|_| stated) })
    }

    /// Where its body begins, in the bytes received on its connection.
    fn body_at(&self) -> Option<u64> {
        ends(&self.place, Some(0))
    }

    fn to(self, q: &mut Value) {
        q["end"] = json!(seconds(self.time_ns));
        q["status"] = json!(self.status);
        q["reason"] = json!(self.reason);
        q["response"] = Value::Object(self.headers);
        if self.truncated {
            q["truncated"] = json!(true);
        }
    }
}

/// How much of the last answer on the connection `line` came, `received` bytes in all having come on
/// it when its client gave it up: kept where that is less than the answer's length says, and the
/// request returned.
fn given_up(line: &mut Waiting, received: Option<u64>, reqs: &mut [Value]) -> Option<usize> {
    let ((i, body), ends, got) = (line.begun.take()?, line.answered_to?, received?);
    if got < body || got >= ends {
        return None;
    }
    reqs[i]["received"] = json!(got - body);
    Some(i)
}

impl Connections {
    fn at(&mut self, pid: Process, via: u8, conn: u64) -> usize {
        *self.now.entry(pid).or_default().entry((via, conn)).or_insert_with(|| {
            self.waiting.push(Waiting::default());
            self.waiting.len() - 1
        })
    }

    fn of(&mut self, pid: Process, via: u8, conn: u64) -> &mut Waiting {
        let i = self.at(pid, via, conn);
        &mut self.waiting[i]
    }

    /// What `conn` names is over: the next head under that number is another connection's.
    fn ended(&mut self, pid: Process, via: u8, conn: u64) {
        if let Some(m) = self.now.get_mut(&pid) {
            m.remove(&(via, conn));
        }
    }

    /// `new` is `fd`'s connection too: a request sent on one may be answered on the other.
    fn duplicated(&mut self, pid: Process, fd: i32, new: i32) {
        self.connected(pid, new);
        let i = self.at(pid, rec::VIA_SOCKET, fd as u64);
        self.now.entry(pid).or_default().insert((rec::VIA_SOCKET, new as u64), i);
    }

    /// `fd` was connected: another socket than any before it, and what SSL was on it is over.
    fn connected(&mut self, pid: Process, fd: i32) {
        self.ended(pid, rec::VIA_SOCKET, fd as u64);
        if let Some(ssl) = self.ssl_on.remove(&(pid, fd)) {
            self.ended(pid, rec::VIA_SSL, ssl);
        }
    }
}

/// Read the log at `log`, keep it cut to what was recorded, write `requests.jsonl` at `out`, and
/// return the record's account: the requests, the log's counts, and the processes the library
/// reached against those the trace saw begin (`execs`).
/// `endpoints`, the capture's `--endpoint` URLs, and `anchors`, its record of those sent to them,
/// say which server is the store.
pub fn convert(log: &Path, out: &Path, execs: &[Exec], endpoints: &[String], anchors: &[Value]) -> Result<Value> {
    converted(log, out, execs, endpoints, anchors, true)
}

/// `convert`, the log left as it is unless `cut`: a killed capture's command may run on, and
/// would record into the file replaced.
pub fn converted(log: &Path, out: &Path, execs: &[Exec], endpoints: &[String], anchors: &[Value], cut: bool) -> Result<Value> {
    let mut f = std::fs::File::open(log).with_context(|| log.display().to_string())?;
    let mut header = [0u8; aeiou_interpose::log::HEADER as usize];
    f.read_exact(&mut header).with_context(|| log.display().to_string())?;
    let n = |at: usize| u64::from_ne_bytes(header[at..at + 8].try_into().unwrap());
    let limit = n(24).min(n(16));
    let mut buf = header.to_vec();
    Read::by_ref(&mut f).take(limit.saturating_sub(aeiou_interpose::log::HEADER)).read_to_end(&mut buf)?;
    drop(f);
    // a new file in its place, never this one cut: a process the capture left running may have
    // it mapped, and a store past a file's end is a SIGBUS. With no room for it, the log stays whole
    if cut && std::fs::metadata(log)?.len() > buf.len() as u64 {
        let cut = log.with_extension("bin.tmp");
        if crate::saved::write(&cut, &buf).and_then(|()| std::fs::rename(&cut, log)).is_err() {
            let _ = std::fs::remove_file(&cut);
        }
    }

    let mut records = Vec::new();
    let reading = aeiou_interpose::log::read(&buf, |k, p| records.push(rec::decode(k, p))).map_err(|e| anyhow!("{}: {e}", log.display()))?;

    struct Proc {
        exe: String,
        /// Whose sockets it began with: its parent, or itself before its `exec`.
        from: Option<Process>,
        loaded: bool,
        /// Another program was begun in it, by all that is seen: it recorded nothing since.
        replaced: bool,
        heads: u64,
        peers: Vec<String>,
    }
    let mut procs: BTreeMap<Process, Proc> = BTreeMap::new();
    let mut last_of: HashMap<u32, Process> = HashMap::new();
    // the command's connections, and the one each process's descriptor was last
    let mut socks: Vec<Socket> = Vec::new();
    let mut on: HashMap<(Process, i32), usize> = HashMap::new();
    // a process, itself before an exec, and its parent
    fn line_of(procs: &BTreeMap<Process, Proc>, who: Process) -> impl Iterator<Item = Process> + '_ {
        std::iter::successors(Some(who), |w| procs.get(w)?.from).take(3)
    }
    // a socket inherited over a fork was connected by the parent
    fn sock_on(procs: &BTreeMap<Process, Proc>, on: &HashMap<(Process, i32), usize>, who: Process, fd: i32) -> Option<usize> {
        line_of(procs, who).find_map(|w| on.get(&(w, fd)).copied())
    }
    // the SSL connections with no descriptor that sent a request: whose, and the server's name
    let mut in_memory: BTreeMap<usize, (Process, String)> = BTreeMap::new();
    let mut conns = Connections::default();
    // the request whose answer an SSL connection's end cut short, until another has its address
    let mut gave_up: HashMap<(Process, u64), usize> = HashMap::new();
    // every program begun with the library, by its process's id
    let mut loaded: Vec<(u32, String)> = Vec::new();
    let mut reqs: Vec<Value> = Vec::new();
    let (mut unpaired, mut cut, mut in_bodies, mut missed, mut unseen) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for r in records {
        match r {
            Record::Process { at, ppid, how, parent, exe } => {
                let who = (at.pid, at.process);
                let before = last_of.insert(at.pid, who);
                // a program begun in this process, or its id another's now
                conns.now.remove(&who);
                let from = if how == rec::LOADED {
                    loaded.push((at.pid, exe.clone()));
                    before.filter(|w| *w != who).inspect(|w| procs.get_mut(w).into_iter().for_each(|p| p.replaced = true))
                } else if parent == 0 {
                    last_of.get(&ppid).copied().filter(|w| *w != who)
                } else {
                    Some((ppid, parent))
                };
                let p = procs.entry(who).or_insert(Proc { exe: String::new(), from, loaded: false, replaced: false, heads: 0, peers: Vec::new() });
                p.exe = exe;
                p.loaded |= how == rec::LOADED;
            }
            Record::Ended { at, conn, received: Some(rec::READ_ON) } => {
                if let Some(i) = gave_up.remove(&((at.pid, at.process), conn)) {
                    reqs[i].as_object_mut().unwrap().remove("received");
                }
            }
            Record::Ended { at, conn, received } => {
                let who = (at.pid, at.process);
                match given_up(conns.of(who, rec::VIA_SSL, conn), received, &mut reqs) {
                    Some(i) => gave_up.insert((who, conn), i),
                    None => gave_up.remove(&(who, conn)),
                };
                conns.ended(who, rec::VIA_SSL, conn);
            }
            Record::Closed { at, fd, received } => {
                given_up(conns.of((at.pid, at.process), rec::VIA_SOCKET, fd as u64), Some(received), &mut reqs);
            }
            Record::Duplicated { at, fd, new } => {
                let who = (at.pid, at.process);
                conns.duplicated(who, fd, new);
                match sock_on(&procs, &on, who, fd) {
                    Some(s) => on.insert((who, new), s),
                    None => on.remove(&(who, new)),
                };
            }
            Record::Tls { at, fd, what, name } => {
                if let Some(s) = sock_on(&procs, &on, (at.pid, at.process), fd) {
                    if what == rec::HELLO {
                        socks[s].name = Some(name).filter(|n| !n.is_empty());
                    } else {
                        socks[s].own_tls = true;
                    }
                }
            }
            Record::Connect { at, fd, family, port, addr, .. } => {
                let who = (at.pid, at.process);
                conns.connected(who, fd);
                if let Some(peer) = peer_of(family, port, &addr) {
                    if let Some(p) = procs.get_mut(&who) {
                        p.replaced = false;
                        // a resolver's datagrams to port 53 are not the object client's
                        if port != 53 && family as i32 != libc::AF_UNIX && !p.peers.contains(&peer) {
                            p.peers.push(peer.clone());
                        }
                    }
                    on.insert((who, fd), socks.len());
                    socks.push(Socket { who, peer, ..Default::default() });
                }
            }
            Record::Head { at, fd, via, dir, truncated, conn, place, text } => {
                let (first, headers) = split_head(&text);
                let who = (at.pid, at.process);
                let line = conns.of(who, via, conn);
                if dir == rec::SENT {
                    while let Some(who) = line.missed(&place) {
                        missed += 1;
                        if let Asked::For(i) = who {
                            reqs[i]["answer_not_seen"] = json!(true);
                        }
                    }
                }
                if if dir == rec::SENT { line.in_body(&place) } else { line.in_answer(&place) } {
                    in_bodies += 1;
                    continue;
                }
                if let Some(p) = procs.get_mut(&who) {
                    (p.heads, p.replaced) = (p.heads + 1, false);
                }
                cut += truncated as u64;
                if via == rec::VIA_SSL && fd >= 0 {
                    conns.ssl_on.insert((who, fd), conn);
                    if let Some(s) = sock_on(&procs, &on, who, fd) {
                        socks[s].ssl = true;
                    }
                }
                if dir == rec::SENT {
                    let (method, target, version) = request_line(&first);
                    let line = conns.of(who, via, conn);
                    unseen += line.unseen(&place) as u64;
                    if method == "CONNECT" {
                        if let Some(s) = sock_on(&procs, &on, who, fd) {
                            socks[s].tunnel = Some(target.to_string());
                        }
                        line.last = None;
                        line.wait(Asked::Tunnel, &place);
                        continue;
                    }
                    let peer = sock_on(&procs, &on, who, fd).map(|s| &socks[s].peer);
                    if via == rec::VIA_SSL && fd < 0 {
                        let i = conns.at(who, via, conn);
                        in_memory.entry(i).or_insert_with(|| (who, server(headers.get("host").and_then(Value::as_str).unwrap_or(""), true)));
                    }
                    let line = conns.of(who, via, conn);
                    let body = if truncated { None } else { body_length(&headers) };
                    let sent = Sent { no: reqs.len(), ends: ends(&place, body), body: body.map_or(!["GET", "HEAD", "DELETE"].contains(&method), |n| n > 0) };
                    reqs.push(json!({
                        "start": seconds(at.time_ns),
                        "end": null,
                        "pid": at.pid,
                        "tid": at.tid,
                        "process": at.process,
                        "via": if via == rec::VIA_SSL { "ssl" } else { "socket" },
                        "fd": fd,
                        "peer": peer,
                        "method": method,
                        "target": target,
                        "version": version,
                        "request": headers,
                        "status": null,
                        "response": null,
                        "truncated": truncated,
                    }));
                    // an answer from before this request was sent is not its own
                    while line.early.front().is_some_and(|a| a.time_ns < at.time_ns) {
                        line.early.pop_front();
                        unpaired += 1;
                    }
                    match line.early.pop_front() {
                        Some(a) => {
                            line.answered_to = a.ends(&reqs[sent.no]["method"]);
                            line.begun = a.body_at().map(|at| (sent.no, at));
                            a.to(&mut reqs[sent.no]);
                        }
                        None => line.wait(Asked::For(sent.no), &place),
                    }
                    line.last = Some(sent);
                } else {
                    let mut parts = first.splitn(3, ' ');
                    let _version = parts.next();
                    let status = parts.next().and_then(|s| s.parse::<u16>().ok());
                    if status.is_some_and(|s| informational(s.into())) {
                        let line = conns.of(who, via, conn);
                        line.after = line.after.and_then(|_| ends(&place, Some(0)));
                        continue;
                    }
                    let a = Answer { time_ns: at.time_ns, status, reason: parts.next().unwrap_or("").into(), headers, truncated, place };
                    let line = conns.of(who, via, conn);
                    match line.requests.pop_front() {
                        Some(who) => {
                            line.answered_to = a.ends(if let Asked::For(i) = who { &reqs[i]["method"] } else { &Value::Null });
                            line.begun = if let Asked::For(i) = who { a.body_at().map(|at| (i, at)) } else { None };
                            line.after = line.answered_to.filter(|_| !line.requests.is_empty());
                            match who {
                                Asked::For(i) => a.to(&mut reqs[i]),
                                Asked::Unseen => unpaired += 1,
                                Asked::Tunnel => (),
                            }
                        }
                        None => line.early.push_back(a),
                    }
                }
            }
            Record::Other { .. } => {}
        }
    }
    unpaired += conns.waiting.iter().map(|l| l.early.len() as u64).sum::<u64>();
    reqs.sort_by(|a, b| a["start"].as_f64().partial_cmp(&b["start"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    let answered = reqs.iter().filter(|q| !q["status"].is_null()).count();
    // a process's number is told only where its id does not say which it is
    let mut of_id: HashMap<u64, u32> = HashMap::new();
    procs.iter().filter(|(_, p)| !p.replaced).for_each(|((pid, _), _)| *of_id.entry(*pid as u64).or_default() += 1);
    for q in reqs.iter_mut().filter(|q| q["pid"].as_u64().is_none_or(|p| of_id.get(&p).is_none_or(|n| *n < 2))) {
        q.as_object_mut().unwrap().remove("process");
    }

    let mut counts = json!({
        "requests": reqs.len(),
        "answered": answered,
        "unanswered": reqs.len() - answered,
        "responses_unpaired": unpaired,
        "heads_cut": cut,
        "heads_in_bodies": in_bodies,
        "answers_not_seen": missed,
        "requests_not_seen": unseen,
        "log": {
            "file": LOG,
            "capacity": reading.capacity,
            "used": reading.used,
            "records": reading.records,
            "dropped": reading.dropped,
            "dropped_bytes": reading.dropped_bytes,
            "torn": reading.torn,
            "unreadable_bytes": reading.unreadable_bytes,
        },
    });
    // the connections whose requests only the program saw. One of TLS in memory (Python's asyncio)
    // is a socket that carries TLS and an SSL connection with no descriptor: each such explains
    // one, its own server's where that is told, else any of its process
    let mut unseen: Vec<Option<&Socket>> = socks.iter().filter(|s| s.own_tls && !s.ssl).map(Some).collect();
    for by_name in [true, false] {
        // each process's, by the names it asked for (by none, the second time), in order
        let mut of: HashMap<(Process, String), VecDeque<usize>> = HashMap::new();
        for (i, s) in unseen.iter().enumerate().filter_map(|(i, s)| Some((i, (*s)?))) {
            let names = if by_name { s.to() } else { vec![String::new()] };
            names.into_iter().for_each(|n| of.entry((s.who, n)).or_default().push_back(i));
        }
        in_memory.retain(|_, (who, host)| {
            let name = if by_name { host.as_str() } else { "" };
            let one = line_of(&procs, *who).find_map(|w| {
                let left = of.get_mut(&(w, name.to_string()))?;
                std::iter::from_fn(|| left.pop_front()).find(|i| unseen[*i].is_some())
            });
            one.map(|i| unseen[i] = None).is_none()
        });
    }
    let unseen: Vec<&Socket> = unseen.into_iter().flatten().collect();
    if !unseen.is_empty() {
        let addresses: Vec<String> = anchors.iter().filter_map(|a| a["addresses"].as_array()).flatten().filter_map(|a| a.as_str().map(str::to_string)).collect();
        let proxies = socks.iter().filter(|s| s.tunnel.is_some()).map(|s| s.peer.as_str()).collect();
        let store = Store::new(endpoints, &addresses, &proxies, &reqs);
        let mut by: BTreeMap<(Process, String, bool), u64> = BTreeMap::new();
        unseen.iter().for_each(|s| *by.entry((s.who, s.to().swap_remove(0), store.has(s))).or_default() += 1);
        counts["connections_not_seen"] = by.iter().map(|((who, peer, store), n)| json!({"pid": who.0, "exe": procs.get(who).map(|p| &p.exe), "peer": peer, "connections": n, "store": store})).collect();
    }
    // every exec the trace saw is a program the library should have loaded in: known by its id
    // and its path, by its path alone in a PID namespace, whose ids are not the trace's, or by its
    // id alone, its path another way written
    let mut missed_execs: Vec<&Exec> = execs.iter().collect();
    let same: [fn(&Exec, &(u32, String)) -> bool; 3] = [|a, b| a.pid == b.0 && a.exe == b.1, |a, b| a.exe == b.1, |a, b| a.pid == b.0];
    for same in same {
        missed_execs.retain(|e| loaded.iter().position(|l| same(e, l)).map(|i| loaded.swap_remove(i)).is_none());
    }
    // a process is told of once, by its last program, or the one that connected
    let sure = |e: &Exec| match e.connected {
        Some(true) => 2,
        None => 1,
        Some(false) => 0,
    };
    let mut by_pid: BTreeMap<u32, &Exec> = BTreeMap::new();
    for e in missed_execs {
        let kept = by_pid.entry(e.pid).or_insert(e);
        if sure(e) >= sure(kept) {
            *kept = e;
        }
    }
    // a full log dropped processes' records too: which it missed is then unknown
    let not_reached: Value = if reading.dropped > 0 {
        json!(null)
    } else {
        by_pid.values().map(|e| json!({"pid": e.pid, "exe": e.exe, "connected": e.connected})).collect()
    };
    let missed = not_reached_by(&json!({"processes": {"not_reached": not_reached}}));
    let because = incomplete_because(&counts);
    let tmp = out.with_extension("jsonl.tmp");
    let write = || -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp).with_context(|| tmp.display().to_string())?);
        let mut head = json!({
            "aeiou_requests": 1,
            "clock": "CLOCK_REALTIME, seconds",
            "source": LIBRARY,
            "times": "start: the request's head was sent; end: the response's head arrived (the body's end is not seen)",
            "requests": reqs.len(),
        });
        // the file may leave its capture.json: what its readers must be told is in it
        if !because.is_empty() {
            head["incomplete_because"] = json!(because);
        }
        if let Some(w) = &missed {
            head["processes_not_reached"] = json!(w);
        }
        writeln!(w, "{head}")?;
        for q in &reqs {
            writeln!(w, "{q}")?;
        }
        crate::saved::finish(w).with_context(|| tmp.display().to_string())?;
        std::fs::rename(&tmp, out).with_context(|| out.display().to_string())
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;

    let silent: Vec<Value> = procs.iter().filter(|(_, p)| p.heads == 0 && !p.peers.is_empty()).map(|((pid, _), p)| json!({"pid": pid, "exe": p.exe, "peers": p.peers})).collect();
    counts["file"] = json!(FILE);
    counts["complete"] = json!(because.is_empty());
    if !because.is_empty() {
        counts["incomplete_because"] = json!(because);
    }
    counts["processes"] = json!({
        "reached": procs.values().filter(|p| p.loaded && !p.replaced).count(),
        "forked": procs.values().filter(|p| !p.loaded && !p.replaced).count(),
        "not_reached": not_reached,
        "not_reached_unknown": (reading.dropped > 0).then_some("the log was full, and a process's own record may be among those dropped"),
        "connected_without_heads": silent,
    });
    Ok(counts)
}

/// The host, port, and path of an `http://` or `https://` URL.
fn http_parts(url: &str) -> Option<(bool, String, u16, String)> {
    let (tls, rest) = if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else {
        return None;
    };
    let (hostport, path) = rest.split_once('/').map_or((rest, ""), |(h, p)| (h, p));
    let hostport = hostport.rsplit('@').next().unwrap_or(hostport); // a user and a password before it
    if hostport.is_empty() {
        return None;
    }
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) if !h.ends_with(']') || h.starts_with('[') => match p.parse::<u16>() {
            Ok(p) => (h.to_string(), p),
            Err(_) if hostport.starts_with('[') && hostport.ends_with(']') => (hostport.to_string(), if tls { 443 } else { 80 }),
            Err(_) => return None,
        },
        _ => (hostport.to_string(), if tls { 443 } else { 80 }),
    };
    Some((tls, host, port, path.trim_matches('/').to_string()))
}

/// The addresses `host` has, with `port`, as peers are written.
fn addresses(host: &str, port: u16) -> Vec<String> {
    use std::net::ToSocketAddrs;
    let of = (host.trim_start_matches('[').trim_end_matches(']'), port).to_socket_addrs();
    of.map(|a| a.map(|a| address(a.ip(), port)).collect::<BTreeSet<_>>().into_iter().collect()).unwrap_or_default()
}

/// A socket to `host:port`, five seconds to connect and to each read.
fn connect(host: &str, port: u16) -> std::result::Result<std::net::TcpStream, String> {
    use std::net::ToSocketAddrs;
    let addr = (host.trim_start_matches('[').trim_end_matches(']'), port).to_socket_addrs().map_err(|e| format!("{host}: {e}"))?.next().ok_or_else(|| format!("{host}: no address"))?;
    let t = std::time::Duration::from_secs(5);
    let s = std::net::TcpStream::connect_timeout(&addr, t).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(t)).map_err(|e| e.to_string())?;
    Ok(s)
}

/// The status of an unsigned `HEAD` of `target` sent over `s`.
fn head(mut s: impl Read + Write, host: &str, port: u16, default_port: u16, target: &str) -> std::result::Result<u16, String> {
    let hostport = if port == default_port { host.to_string() } else { format!("{host}:{port}") };
    write!(s, "HEAD {target} HTTP/1.1\r\nHost: {hostport}\r\nUser-Agent: aeiou-trace/{}\r\nConnection: close\r\n\r\n", env!("CARGO_PKG_VERSION")).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 512];
    while !buf.windows(2).any(|w| w == b"\r\n") {
        let n = s.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let line = String::from_utf8_lossy(&buf);
    line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).filter(|_| line.starts_with("HTTP/")).ok_or_else(|| format!("not an HTTP answer: {:?}", line.lines().next().unwrap_or("")))
}

/// The anchor carries nothing but its name: a store's certificate is not checked (its
/// signatures still are, by the provider's algorithms).
#[cfg(feature = "object")]
#[derive(Debug)]
struct AnyCertificate(std::sync::Arc<rustls::crypto::CryptoProvider>);

#[cfg(feature = "object")]
impl rustls::client::danger::ServerCertVerifier for AnyCertificate {
    fn verify_server_cert(&self, _: &rustls::pki_types::CertificateDer<'_>, _: &[rustls::pki_types::CertificateDer<'_>], _: &rustls::pki_types::ServerName<'_>, _: &[u8], _: rustls::pki_types::UnixTime) -> std::result::Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(&self, m: &[u8], c: &rustls::pki_types::CertificateDer<'_>, d: &rustls::DigitallySignedStruct) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(m, c, d, &self.0.signature_verification_algorithms)
    }

    fn verify_tls13_signature(&self, m: &[u8], c: &rustls::pki_types::CertificateDer<'_>, d: &rustls::DigitallySignedStruct) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(m, c, d, &self.0.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// `head` over TLS, blocking on the socket (rustls, the TLS the object engine brings).
#[cfg(feature = "object")]
fn https_head(host: &str, port: u16, target: &str) -> std::result::Result<u16, String> {
    use std::sync::Arc;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyCertificate(provider)))
        .with_no_client_auth();
    let name = rustls::pki_types::ServerName::try_from(host.trim_start_matches('[').trim_end_matches(']').to_string()).map_err(|e| format!("{host}: {e}"))?;
    let conn = rustls::ClientConnection::new(Arc::new(config), name).map_err(|e| e.to_string())?;
    head(rustls::StreamOwned::new(conn, connect(host, port)?), host, port, 443, target)
}

#[cfg(not(feature = "object"))]
fn https_head(_: &str, _: u16, _: &str) -> std::result::Result<u16, String> {
    Err("not sent: this build has no TLS client (built without the object engine)".into())
}

/// Send the anchor `name` to the endpoint `url`: an unsigned `HEAD` of `name` under the URL's
/// path, the times it was sent and answered on the wall clock, the status (a store refuses
/// it, 403, and logs it with its time), and the addresses its host's name had.
pub fn anchor(url: &str, name: &str) -> Value {
    let Some((tls, host, port, path)) = http_parts(url) else {
        return json!({"url": crate::capture::scrub_url(url), "name": name, "not_sent": "the URL names no HTTP host (s3://BUCKET does not): give the store's http:// or https:// URL to anchor its log"});
    };
    let target = if path.is_empty() { format!("/{name}") } else { format!("/{path}/{name}") };
    let sent = crate::run::unix_now();
    let r = if tls { https_head(&host, port, &target) } else { connect(&host, port).and_then(|s| head(s, &host, port, 80, &target)) };
    let received = crate::run::unix_now();
    let mut a = json!({"url": crate::capture::scrub_url(url), "name": name, "target": crate::capture::scrub_url(&target), "sent": sent, "addresses": addresses(&host, port)});
    match r {
        Ok(status) => (a["received"], a["status"]) = (json!(received), json!(status)),
        Err(e) => a["error"] = json!(e),
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn began(pid: u32, exe: &str) -> Exec {
        Exec { pid, exe: exe.to_string(), connected: None }
    }

    #[test]
    fn sizes_take_binary_units_and_a_floor() {
        assert_eq!(parse_size("1GiB").unwrap(), 1 << 30);
        assert_eq!(parse_size("64M").unwrap(), 64 << 20);
        assert_eq!(parse_size("8192").unwrap(), 8192);
        assert!(parse_size("4096").unwrap_err().contains("at least 4160 bytes"));
        assert!(parse_size("1TB").unwrap_err().contains("the unit is"));
        assert!(parse_size("x").unwrap_err().contains("expected a size"));
        assert!(parse_size("99999999999999GiB").unwrap_err().contains("too large"));
    }

    #[test]
    fn urls_split_into_host_port_and_path() {
        assert_eq!(http_parts("http://127.0.0.1:9000/bucket/p/"), Some((false, "127.0.0.1".into(), 9000, "bucket/p".into())));
        assert_eq!(http_parts("https://store.example"), Some((true, "store.example".into(), 443, String::new())));
        assert_eq!(http_parts("http://[::1]:9000"), Some((false, "[::1]".into(), 9000, String::new())));
        assert_eq!(http_parts("http://[::1]"), Some((false, "[::1]".into(), 80, String::new())));
        assert_eq!(http_parts("http://h:x"), None);
        assert_eq!(http_parts("http:///b"), None);
        assert_eq!(http_parts("s3://bucket"), None);
        assert!(anchor("s3://bucket", "n")["not_sent"].as_str().unwrap().contains("names no HTTP host"));
        // the record keeps no password a URL carries (brief item 62)
        assert_eq!(anchor("s3://u:pw@bucket", "n")["url"], "s3://u:<redacted>@bucket");
        // nothing listens on port 1
        let a = anchor("http://[::ffff:127.0.0.1]:1", "n");
        assert!(a["error"].is_string() && a["addresses"] == json!(["127.0.0.1:1"]), "{a}");
    }

    #[test]
    fn heads_split_into_their_line_and_headers() {
        let (first, h) = split_head("GET /b HTTP/1.1\nHost: h\nX-A: 1\nx-a: 2\nnot a header\n");
        assert_eq!(first, "GET /b HTTP/1.1");
        assert_eq!(Value::Object(h), json!({"host": "h", "x-a": "1, 2"}));
        assert_eq!(request_line("GET /b/my file?a=b HTTP/1.1"), ("GET", "/b/my file?a=b", "HTTP/1.1"));
        assert_eq!(request_line("PUT /b/k"), ("PUT", "/b/k", ""));
        assert_eq!(peer_of(libc::AF_INET6 as u16, 80, &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]).unwrap(), "[::1]:80");
        assert_eq!(server("[::FFFF:127.0.0.1]:9000", true), "127.0.0.1:9000");
        assert_eq!([server("Store", true), server("[::1]", false), server("h:81", true)], ["store:443", "[::1]:80", "h:81"]);
        assert_eq!(peer_of(99, 80, &[0; 16]), None);
    }

    #[test]
    fn a_process_still_running_after_the_capture_can_still_record() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-running-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        l.append(99, &[b"during"]);
        convert(&log, &d.join(FILE), &[], &[], &[]).unwrap();
        assert_eq!(std::fs::metadata(&log).unwrap().len(), aeiou_interpose::log::HEADER + 16);
        // a page past the end of the log as it was cut, still this process's to write
        assert!(l.append(99, &[&[1; 8192]]));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_log_cut_short_is_read_as_far_as_it_goes_and_called_incomplete() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-short-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        for i in 1..=3u64 {
            let (_, _, head) = sent(i, rec::VIA_SOCKET, 3, 3, "k");
            l.append(rec::HEAD, &[&rec::Stamp { time_ns: i, pid: 5, tid: 6, process: 0 }.bytes(), &head]);
        }
        // whole, and not replaced for a command that runs on; then cut in the third record
        let r = converted_as(&log, &d);
        assert_eq!((r["requests"].as_u64(), r["complete"].as_bool(), std::fs::metadata(&log).unwrap().len()), (Some(3), Some(true), 1 << 16), "{r}");
        let used = r["log"]["used"].as_u64().unwrap();
        f.set_len(used - 9).unwrap();
        let r = converted_as(&log, &d);
        assert_eq!((r["requests"].as_u64(), r["complete"].as_bool()), (Some(2), Some(false)), "{r}");
        assert!(r["incomplete_because"][0].as_str().unwrap().ends_with("at the end of the request log not read"), "{r}");
        assert!(!d.join("requests.jsonl.tmp").exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn converted_as(log: &Path, d: &Path) -> Value {
        super::converted(log, &d.join(FILE), &[], &[], &[], false).unwrap()
    }

    #[test]
    fn a_log_s_odd_records_are_counted_and_kept_apart() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-convert-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        let at = |ns: u64| rec::Stamp { time_ns: ns, pid: 5, tid: 6, process: 0 };
        l.append(rec::PROCESS, &[&at(1).bytes(), &rec::process(1, rec::LOADED, 0), b"/bin/c"]);
        l.append(rec::CONNECT, &[&at(2).bytes(), &rec::connect(3, 0, libc::AF_UNIX as u16, 0, &[0; 16])]);
        l.append(rec::HEAD, &[&at(3).bytes(), &rec::head(3, rec::VIA_SOCKET, rec::RECEIVED, false, 3), b"HTTP/1.1 200 OK\n"]);
        l.append(rec::HEAD, &[&at(4).bytes(), &rec::head(3, rec::VIA_SOCKET, rec::SENT, false, 3), b"GET /b/k HTTP/1.1\n"]);
        l.append(rec::HEAD, &[&at(5).bytes(), &rec::head(3, rec::VIA_SOCKET, rec::RECEIVED, true, 3), b"HTTP/1.1 200 OK\nContent-Le"]);
        l.append(99, &[b"later"]);
        let r = convert(&log, &d.join(FILE), &[began(5, "/bin/c"), began(8, "/static")], &[], &[]).unwrap();
        assert_eq!((r["requests"].as_u64(), r["answered"].as_u64(), r["responses_unpaired"].as_u64(), r["heads_cut"].as_u64()), (Some(1), Some(1), Some(1), Some(1)), "{r}");
        assert_eq!(r["processes"]["not_reached"], json!([{"pid": 8, "exe": "/static", "connected": null}]));
        // a Unix socket is no store's peer: no process connected without heads
        assert_eq!(r["processes"]["connected_without_heads"], json!([]));
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        let q: Value = serde_json::from_str(text.lines().nth(1).unwrap()).unwrap();
        assert_eq!((q["peer"].as_str(), q["truncated"].as_bool()), (Some("unix"), Some(true)), "{q}");
        // the file says of itself which process it has nothing of, and is no less whole for it
        let head: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert!(head["processes_not_reached"].as_str().is_some_and(|w| w.starts_with("1 process(es) began without the library") && w.ends_with("/static (pid 8)")), "{head}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The log of `records`, converted: the record's account, and the requests in order.
    fn converted(tag: &str, records: &[(u16, u64, Vec<u8>)]) -> (Value, Vec<Value>) {
        let d = std::env::temp_dir().join(format!("aeiou-requests-{tag}-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        for (kind, s, payload) in records {
            assert!(l.append(*kind, &[&rec::Stamp { time_ns: s * 1_000_000_000, pid: 5, tid: 6, process: 0 }.bytes(), payload]));
        }
        let r = convert(&log, &d.join(FILE), &[], &[], &[]).unwrap();
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        (r, text.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect())
    }

    /// A request for `k` sent at `s` on `conn` over `fd`, and an answer whose ETag is `k`.
    fn sent(s: u64, via: u8, fd: i32, conn: u64, k: &str) -> (u16, u64, Vec<u8>) {
        (rec::HEAD, s, [&rec::head(fd, via, rec::SENT, false, conn)[..], format!("GET /{k} HTTP/1.1\n").as_bytes()].concat())
    }

    fn answered(s: u64, via: u8, fd: i32, conn: u64, k: &str) -> (u16, u64, Vec<u8>) {
        (rec::HEAD, s, [&rec::head(fd, via, rec::RECEIVED, false, conn)[..], format!("HTTP/1.1 200 OK\nETag: /{k}\n").as_bytes()].concat())
    }

    fn connected(s: u64, fd: i32) -> (u16, u64, Vec<u8>) {
        (rec::CONNECT, s, rec::connect(fd, 0, libc::AF_INET as u16, 80, &[127; 16]).to_vec())
    }

    /// Each request's target and its answer's ETag, with nothing of another's.
    fn pairs(q: &[Value]) -> Vec<(&str, Option<&str>)> {
        q.iter().map(|q| (q["target"].as_str().unwrap(), q["response"]["etag"].as_str())).collect()
    }

    #[test]
    fn a_request_left_unanswered_takes_no_answer_of_the_next_connection_s() {
        let (sock, ssl) = (rec::VIA_SOCKET, rec::VIA_SSL);
        for (tag, records) in [
            // the same descriptor connected again, over HTTP and over TLS
            ("again", vec![connected(1, 3), sent(2, sock, 3, 3, "a"), connected(3, 3), sent(4, sock, 3, 3, "b"), answered(5, sock, 3, 3, "b")]),
            ("tls", vec![connected(1, 3), sent(2, ssl, 3, 99, "a"), connected(3, 3), sent(4, ssl, 3, 99, "b"), answered(5, ssl, 3, 99, "b")]),
            // an SSL connection with no descriptor, its address the next one's
            ("bio", vec![sent(2, ssl, -1, 99, "a"), (rec::ENDED, 3, 99u64.to_ne_bytes().to_vec()), sent(4, ssl, -1, 99, "b"), answered(5, ssl, -1, 99, "b")]),
            // another program in the same process
            ("exec", vec![sent(2, ssl, -1, 99, "a"), (rec::PROCESS, 3, rec::process(1, rec::LOADED, 0).to_vec()), sent(4, ssl, -1, 99, "b"), answered(5, ssl, -1, 99, "b")]),
        ] {
            let (r, q) = converted(tag, &records);
            assert_eq!(pairs(&q), [("/a", None), ("/b", Some("/b"))], "{tag}");
            assert_eq!((r["unanswered"].as_u64(), r["responses_unpaired"].as_u64()), (Some(1), Some(0)), "{tag}: {r}");
        }
        // another descriptor's connect ends nothing
        let (_, q) = converted("other", &[connected(1, 3), sent(2, sock, 3, 3, "a"), connected(3, 4), answered(4, sock, 3, 3, "a")]);
        assert_eq!(pairs(&q), [("/a", Some("/a"))]);
    }

    /// A head on descriptor 3 whose own way had carried `at` bytes before it and the other
    /// `other`, `len` long.
    fn placed(s: u64, dir: u8, at: u64, other: u64, len: u32, text: &str) -> (u16, u64, Vec<u8>) {
        let place = rec::Place { at: Some(at), other: Some(other), len };
        (rec::PLACED, s, [&rec::head(3, rec::VIA_SOCKET, dir, len == 0, 3)[..], &place.bytes(), text.as_bytes()].concat())
    }

    #[test]
    fn a_body_that_looks_like_a_head_is_none_while_it_is_owed() {
        let (s, r) = (rec::SENT, rec::RECEIVED);
        let get = |k: &str| format!("GET /{k} HTTP/1.1\n");
        let ok = |k: &str, n: u32| format!("HTTP/1.1 200 OK\nETag: /{k}\nContent-Length: {n}\n");
        let put = "PUT /a HTTP/1.1\nContent-Length: 100\n";
        let want = [("/a", Some("/a")), ("/b", Some("/b"))];
        // by its place in a body of a stated length, and the request right after that body
        let (acc, q) = converted("body-placed", &[connected(1, 3), placed(2, s, 0, 0, 50, put), placed(3, s, 50, 0, 20, &get("in")), placed(4, s, 150, 0, 20, &get("b")), placed(5, r, 0, 170, 40, &ok("a", 0)), placed(6, r, 40, 170, 40, &ok("b", 0))]);
        assert_eq!(pairs(&q), want);
        assert_eq!((acc["heads_in_bodies"].as_u64(), acc["unanswered"].as_u64(), acc["responses_unpaired"].as_u64()), (Some(1), Some(0), Some(0)), "{acc}");
        // where the bytes were not counted, and where the body states no length: until its answer
        let old = |t: u64, dir: u8, text: &str| (rec::HEAD, t, [&rec::head(3, rec::VIA_SOCKET, dir, false, 3)[..], text.as_bytes()].concat());
        let (_, q) = converted("body-old", &[connected(1, 3), old(2, s, put), old(3, s, &get("in")), old(4, r, &ok("a", 0)), old(5, s, &get("b")), old(6, r, &ok("b", 0))]);
        assert_eq!(pairs(&q), want);
        let (_, q) = converted("body-chunked", &[connected(1, 3), placed(2, s, 0, 0, 50, "PUT /a HTTP/1.1\nTransfer-Encoding: chunked\n"), placed(3, s, 54, 0, 20, &get("in")), placed(4, r, 0, 99, 40, &ok("a", 0)), placed(5, s, 99, 40, 20, &get("b")), placed(6, r, 40, 119, 40, &ok("b", 0))]);
        assert_eq!(pairs(&q), want);
        // an answer's body is no answer to the request sent behind it, and what a HEAD's length
        // says never comes
        let (_, q) = converted("body-answer", &[connected(1, 3), placed(2, s, 0, 0, 20, &get("a")), placed(3, s, 20, 0, 20, &get("b")), placed(4, r, 0, 40, 40, &ok("a", 100)), placed(5, r, 40, 40, 20, &ok("in", 0)), placed(6, r, 140, 40, 40, &ok("b", 0))]);
        assert_eq!(pairs(&q), want);
        let (_, q) = converted("body-head", &[connected(1, 3), placed(2, s, 0, 0, 20, "HEAD /a HTTP/1.1\n"), placed(3, s, 20, 0, 20, &get("b")), placed(4, r, 0, 40, 40, &ok("a", 100)), placed(5, r, 40, 40, 40, &ok("b", 0))]);
        assert_eq!(pairs(&q), want);
    }

    #[test]
    fn an_answer_or_a_request_not_seen_shifts_no_other_and_is_counted() {
        let (s, r) = (rec::SENT, rec::RECEIVED);
        let get = |k: &str| format!("GET /{k} HTTP/1.1\n");
        let ok = |k: &str, n: u32| format!("HTTP/1.1 200 OK\nETag: /{k}\nContent-Length: {n}\n");
        let counts = |r: &Value| ["answers_not_seen", "requests_not_seen", "responses_unpaired"].map(|k| r[k].as_u64().unwrap());
        // b's answer came, as bytes alone, before c was sent
        let (acc, q) = converted("lost-answer", &[connected(1, 3), placed(2, s, 0, 0, 20, &get("a")), placed(3, r, 0, 20, 40, &ok("a", 10)), placed(4, s, 20, 50, 20, &get("b")), placed(6, s, 40, 90, 20, &get("c")), placed(7, r, 90, 60, 40, &ok("c", 0))]);
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/b", None), ("/c", Some("/c"))]);
        assert_eq!((counts(&acc), q[1]["answer_not_seen"].as_bool()), ([1, 0, 0], Some(true)), "{acc}");
        assert!(not_followed(&acc).unwrap().starts_with("1 answer(s) whose head was not seen"), "{:?}", not_followed(&acc));
        // 20 bytes between a and c were b, all three sent before any answer
        let (acc, q) = converted("lost-request", &[connected(1, 3), placed(2, s, 0, 0, 20, &get("a")), placed(3, s, 40, 0, 20, &get("c")), placed(4, r, 0, 60, 40, &ok("a", 10)), placed(5, r, 50, 60, 40, &ok("b", 0)), placed(6, r, 90, 60, 40, &ok("c", 0))]);
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/c", Some("/c"))]);
        assert_eq!(counts(&acc), [0, 1, 1], "{acc}");
        // pipelined, an interim answer, and a proxy's tunnel lose nothing
        let (acc, q) = converted("pipelined", &[connected(1, 3), placed(1, s, 0, 0, 30, "CONNECT h:443 HTTP/1.1\n"), placed(1, r, 0, 30, 20, "HTTP/1.1 200 Connection established\n"),
            placed(2, s, 30, 20, 20, "PUT /a HTTP/1.1\nContent-Length: 5\nExpect: 100-continue\n"), placed(3, r, 20, 50, 25, "HTTP/1.1 100 Continue\n"), placed(3, s, 55, 45, 20, &get("b")), placed(4, r, 45, 75, 40, &ok("a", 10)), placed(5, r, 95, 75, 40, &ok("b", 0))]);
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/b", Some("/b"))]);
        assert_eq!((counts(&acc), not_followed(&acc)), ([0, 0, 0], None), "{acc}");
    }

    /// The log of connections that `of` describes, a descriptor each: what was sent on each, and the
    /// account's `connections_not_seen` as (peer, connections, the store's), with why. An address of
    /// `10.0.0.N`, from 100 on `N - 100`'s as an IPv6 socket has it (`::ffff:10.0.0.N`).
    fn unseen(tag: &str, endpoints: &[&str], of: &[(u8, &[&str])]) -> (Vec<(String, u64, bool)>, Vec<String>) {
        let d = std::env::temp_dir().join(format!("aeiou-requests-unseen-{tag}-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 24).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        let at = rec::Stamp { time_ns: 1, pid: 5, tid: 6, process: 1 }.bytes();
        l.append(rec::PROCESS, &[&at, &rec::process(1, rec::LOADED, 0), b"/bin/c"]);
        for (i, (last, sent)) in of.iter().enumerate() {
            let (fd, mut addr) = (i as i32 + 3, [0u8; 16]);
            let family = if *last < 100 {
                addr[..4].copy_from_slice(&[10, 0, 0, *last]);
                libc::AF_INET
            } else {
                addr[10..].copy_from_slice(&[255, 255, 10, 0, 0, *last - 100]);
                libc::AF_INET6
            };
            l.append(rec::CONNECT, &[&at, &rec::connect(fd, libc::EINPROGRESS, family as u16, 443, &addr)]);
            for s in *sent {
                let head = |via: u8, fd: i32, text: String| l.append(rec::HEAD, &[&at, &rec::head(fd, via, rec::SENT, false, 1000 + i as u64), text.as_bytes()]);
                let tls = |what: u32, name: &str| l.append(rec::TLS, &[&at, &fd.to_ne_bytes(), &what.to_ne_bytes(), name.as_bytes()]);
                match s.split_once(' ').unwrap_or((s, "")) {
                    ("hello", name) => tls(rec::HELLO, name),
                    ("data", _) => tls(rec::DATA, ""),
                    ("ssl", host) => head(rec::VIA_SSL, fd, format!("GET /b/k HTTP/1.1\nHost: {host}\n")),
                    ("memory", host) => head(rec::VIA_SSL, -1, format!("GET /b/k HTTP/1.1\nHost: {host}\n")),
                    ("tunnel", to) => l.append(rec::HEAD, &[&at, &rec::head(fd, rec::VIA_SOCKET, rec::SENT, false, fd as u64), format!("CONNECT {to} HTTP/1.1\n").as_bytes()]),
                    _ => unreachable!("{s}"),
                };
            }
        }
        // `URL=ADDRESS`: an endpoint whose name had that address at its anchor
        let urls: Vec<String> = endpoints.iter().map(|u| u.split('=').next().unwrap().to_string()).collect();
        let anchors: Vec<Value> = endpoints.iter().map(|u| json!({"addresses": u.split('=').skip(1).collect::<Vec<_>>()})).collect();
        let r = convert(&log, &d.join(FILE), &[], &urls, &anchors).unwrap();
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        let first: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(r["incomplete_because"], first["incomplete_because"]);
        std::fs::remove_dir_all(&d).unwrap();
        let c = r["connections_not_seen"].as_array().into_iter().flatten().map(|c| (c["peer"].as_str().unwrap().into(), c["connections"].as_u64().unwrap(), c["store"].as_bool().unwrap())).collect();
        (c, r["incomplete_because"].as_array().into_iter().flatten().map(|w| w.as_str().unwrap().into()).collect())
    }

    /// A connection whose requests only its program saw is counted, one to the store makes the
    /// requests incomplete, and no other does (RC13).
    #[test]
    fn a_connection_whose_requests_were_not_seen_is_named_and_the_store_s_makes_them_incomplete() {
        let none: Vec<(String, u64, bool)> = vec![];
        let own: &[&str] = &["hello store", "data"];
        let seen: &[&str] = &["hello store", "ssl store"];
        // beside a request seen, and with none at all; a worker's second connection is counted
        let (c, why) = unseen("beside", &[], &[(1, seen), (1, own), (2, own)]);
        assert_eq!(c, [("store:443".into(), 2, true)]);
        assert!(why.len() == 1 && why[0].starts_with("the requests on 2 connection(s) to the store were not seen") && why[0].contains("2 to store:443 of /bin/c (pid 5)"), "{why:?}");
        assert_eq!(unseen("alone", &["https://u:pw@store/train"], &[(1, own)]).0, [("store:443".into(), 1, true)]);
        // opened and never used, connected and no more, a shared libssl's, the same one's twice
        for (tag, what) in [("unused", &["hello store"][..]), ("failed", &[]), ("libssl", seen), ("two", &["hello store", "ssl store", "ssl store"])] {
            assert_eq!(unseen(tag, &["https://store"], &[(1, seen), (1, what)]), (none.clone(), vec![]), "{tag}");
        }
        // other servers are named, and the capture is whole: by another name at the store's address
        // (one ingress), by address, and the service a client's credentials come from
        for (tag, seen, other, peer) in [
            ("ingress", seen, &["hello logs", "data"][..], "logs:443"),
            ("database", seen, &["hello", "data"], "10.0.0.7:443"),
            ("sts", &["hello x", "ssl sts.us-east-1.amazonaws.com"], &["hello sts.us-east-1.amazonaws.com", "data"], "sts.us-east-1.amazonaws.com:443"),
        ] {
            let at = if tag == "ingress" { 1 } else { 7 };
            assert_eq!(unseen(tag, &["https://store:443/train"], &[(1, seen), (at, other)]), (vec![(peer.to_string(), 1, false)], vec![]), "{tag}");
        }
        // the store by its address, by a bucket's name below its own, and Amazon's by any of its names
        for (tag, endpoint, one, other) in [
            ("address", "s3://train", seen, &["hello", "data"][..]),
            ("bucket", "https://store", &[][..], &["hello train.store", "data"]),
            ("virtual", "https://train.s3.amazonaws.com", &[], &["hello s3.amazonaws.com", "data"]),
            ("amazon", "s3://train", &[], &["hello train.s3.us-east-1.amazonaws.com", "data"]),
        ] {
            let (c, why) = unseen(tag, &[endpoint], &[(1, one), (1, other)]);
            assert!(c.len() == 1 && c[0].2 && why.len() == 1, "{tag}: {c:?}");
        }
        // through a proxy the server is the one asked for, whoever showed the proxy a request
        let via = |to: &'static str| unseen("proxy", &["https://store"], &[(9, &["tunnel store:443", "hello store", "ssl store"]), (9, if to == "store" { &["tunnel store:443", "hello store", "data"] } else { &["tunnel logs:443", "hello logs", "data"] })]).0;
        assert_eq!((via("store"), via("logs")), (vec![("store:443".into(), 1, true)], vec![("logs:443".into(), 1, false)]));
        // Python's asyncio, its TLS in memory: seen, whatever host it names; one more is not
        let mem: &[&str] = &["hello store", "memory store", "data"];
        assert_eq!(unseen("memory", &["https://store"], &[(1, mem), (1, mem), (1, &["hello store", "memory other", "data"])]), (none, vec![]));
        assert_eq!(unseen("mixed", &["https://store"], &[(1, mem), (2, &["hello logs", "memory logs", "data"]), (1, own)]).0, [("store:443".into(), 1, true)]);
    }

    /// The attack on RC13's fix: where the endpoints name hosts, no other server is the store, whoever
    /// showed it a request (a model hub); and the store is one under its name, a second name, its
    /// address, and that as an IPv6 socket has it (Java's, which sends no name of an address, nor of
    /// a host without a dot).
    #[test]
    fn the_store_is_the_endpoints_by_any_name_and_address() {
        let (seen, hub): (&[&str], &[&str]) = (&["hello store", "ssl store"], &["hello hub", "ssl hub"]);
        let bare: &[&str] = &["hello", "data"];
        let is = |tag: &str, endpoint: &str, of: &[(u8, &[&str])], peer: &str, store: bool| {
            let (c, why) = unseen(tag, &[endpoint], of);
            assert_eq!((c, why.len()), (vec![(peer.to_string(), 1, store)], store as usize), "{tag}");
        };
        is("mapped", "https://10.0.0.1/train", &[(101, bare)], "10.0.0.1:443", true);
        is("mapped-endpoint", "https://[::ffff:10.0.0.1]/train", &[(1, bare)], "10.0.0.1:443", true);
        is("java-by-name", "https://store", &[(1, seen), (101, bare)], "10.0.0.1:443", true);
        is("java-alone", "https://store=10.0.0.1:443", &[(101, bare)], "10.0.0.1:443", true);
        is("one-ingress", "https://store=10.0.0.1:443", &[(1, &["hello logs", "data"])], "logs:443", false);
        is("hub", "https://store", &[(1, seen), (7, hub), (7, &["hello hub", "data"])], "hub:443", false);
        is("hub-bare", "https://store", &[(1, seen), (7, hub), (107, bare)], "10.0.0.7:443", false);
        is("hub-s3", "s3://train", &[(1, seen), (7, hub), (7, &["hello hub", "data"])], "hub:443", true);
        is("alias", "https://store", &[(1, seen), (1, &["hello alias", "ssl alias"]), (1, &["hello alias", "data"])], "alias:443", true);
        is("by-address-first", "https://10.0.0.1", &[(1, &["hello alias", "ssl alias"]), (2, &["hello alias", "data"])], "alias:443", true);
        is("proxied-hub", "https://store", &[(9, &["tunnel store:443", "hello store", "ssl store"]), (9, &["tunnel hub:443", "hello hub", "ssl hub"]), (9, &["tunnel hub:443", "hello hub", "data"])], "hub:443", false);
    }

    /// Many connections with TLS in memory, none of whose sockets has the name their requests ask for,
    /// are matched in no more than a few looks each (20,000 took a minute).
    #[test]
    fn connections_in_memory_are_matched_to_their_sockets_without_a_search() {
        let t = std::time::Instant::now();
        let of: Vec<(u8, &[&str])> = vec![(1, &["hello store", "memory other", "data"][..]); 20_000];
        assert_eq!(unseen("many", &["https://store"], &of), (vec![], vec![]));
        assert!(t.elapsed().as_secs() < 20, "{:?}", t.elapsed());
    }

    /// A client that reads the beginning of an object and closes the connection took no more than that
    /// (RC13: each was counted whole), over HTTP and TLS; what a `HEAD` states never comes, a request
    /// answered whole before is whole, and another process's close of an inherited socket says nothing.
    #[test]
    fn an_answer_s_bytes_are_those_that_came_before_its_connection_was_closed() {
        let (s, r) = (rec::SENT, rec::RECEIVED);
        let ok = |n: u32| format!("HTTP/1.1 200 OK\nContent-Length: {n}\n");
        let closed = |t: u64, got: u64| (rec::CLOSED, t, [3u64.to_ne_bytes(), got.to_ne_bytes()].concat());
        let got = |q: &[Value]| q.iter().map(|q| q["received"].as_u64()).collect::<Vec<_>>();
        let (_, q) = converted("early-close", &[connected(1, 3), placed(2, s, 0, 0, 20, "GET /a HTTP/1.1\n"), placed(3, r, 0, 20, 40, &ok(10)), placed(4, s, 20, 50, 20, "GET /b HTTP/1.1\n"), placed(5, r, 50, 40, 40, &ok(1_000_000)), closed(6, 5090), connected(7, 3), placed(8, s, 0, 0, 20, "GET /c HTTP/1.1\n"), placed(9, r, 0, 20, 40, &ok(10)), closed(10, 50)]);
        assert_eq!(got(&q), [None, Some(5000), None]);
        let (_, q) = converted("early-head", &[connected(1, 3), placed(2, s, 0, 0, 20, "HEAD /a HTTP/1.1\n"), placed(3, r, 0, 20, 40, &ok(1000)), closed(4, 40)]);
        assert_eq!(got(&q), [None]);
        let ssl = |t: u64, dir: u8, text: &str| (rec::PLACED, t, [&rec::head(3, rec::VIA_SSL, dir, false, 99)[..], &rec::Place { at: Some(0), other: Some(0), len: 40 }.bytes(), text.as_bytes()].concat());
        for (end, want) in [(Some(45u64), Some(5)), (Some(40), Some(0)), (None, None)] {
            let end = [Some(99u64), end].into_iter().flatten().flat_map(u64::to_ne_bytes).collect();
            let (_, q) = converted("early-tls", &[connected(1, 3), ssl(2, s, "GET /a HTTP/1.1\n"), ssl(3, r, &ok(1000)), (rec::ENDED, 4, end)]);
            assert_eq!(got(&q), [want]);
        }
        // one of two references given up, and read on by the other; not where another took its address
        let end = |t: u64, n: u64| (rec::ENDED, t, [99u64, n].into_iter().flat_map(u64::to_ne_bytes).collect::<Vec<u8>>());
        let cut = || vec![connected(1, 3), ssl(2, s, "GET /a HTTP/1.1\n"), ssl(3, r, &ok(1000)), end(4, 45)];
        for (more, want) in [(vec![end(5, rec::READ_ON)], None), (vec![end(5, 0), end(6, rec::READ_ON)], Some(5))] {
            let (_, q) = converted("read-on", &[cut(), more].concat());
            assert_eq!(got(&q), [want]);
        }
    }

    /// Two containers' processes have one id each in its own namespace: neither takes the other's
    /// answers, and a program the trace knows by another id was reached.
    #[test]
    fn two_processes_of_one_id_are_kept_apart() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-namesakes-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        let ns = std::cell::Cell::new(0);
        let put = |process: u32, kind: u16, fixed: &[u8], text: &str| {
            ns.set(ns.get() + 1);
            l.append(kind, &[&rec::Stamp { time_ns: ns.get(), pid: 1, tid: 1, process }.bytes(), fixed, text.as_bytes()]);
        };
        let head = |process: u32, dir: u8, text: &str| put(process, rec::HEAD, &rec::head(3, rec::VIA_SOCKET, dir, false, 3), text);
        put(1, rec::PROCESS, &rec::process(0, rec::LOADED, 0), "/bin/a");
        put(2, rec::PROCESS, &rec::process(0, rec::LOADED, 0), "/bin/b");
        for p in [1, 2] {
            put(p, rec::CONNECT, &rec::connect(3, 0, libc::AF_INET as u16, 80, &[p as u8; 16]), "");
        }
        head(1, rec::SENT, "GET /a HTTP/1.1\n");
        head(2, rec::SENT, "GET /b HTTP/1.1\n");
        head(2, rec::RECEIVED, "HTTP/1.1 200 OK\nETag: /b\n");
        head(1, rec::RECEIVED, "HTTP/1.1 200 OK\nETag: /a\n");
        // a fork's child, whose parent's id is as little its own
        put(3, rec::PROCESS, &rec::process(1, rec::FORKED, 1), "/bin/a");
        head(3, rec::SENT, "GET /c HTTP/1.1\n");
        let execs = [began(700, "/bin/a"), began(701, "/bin/b"), began(702, "/static")];
        let r = convert(&log, &d.join(FILE), &execs, &[], &[]).unwrap();
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        let q: Vec<Value> = text.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/b", Some("/b")), ("/c", None)]);
        assert_eq!(q.iter().map(|q| (q["process"].as_u64(), q["peer"].as_str().unwrap())).collect::<Vec<_>>(), [(Some(1), "1.1.1.1:80"), (Some(2), "2.2.2.2:80"), (Some(3), "1.1.1.1:80")]);
        assert_eq!((r["processes"]["reached"].as_u64(), r["processes"]["forked"].as_u64()), (Some(2), Some(1)), "{r}");
        assert_eq!(r["processes"]["not_reached"], json!([{"pid": 702, "exe": "/static", "connected": null}]));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_duplicate_s_requests_are_its_socket_s() {
        let v = rec::VIA_SOCKET;
        let dup = |s: u64, fd: i32, new: i32| (rec::DUPLICATED, s, [fd.to_ne_bytes(), new.to_ne_bytes()].concat());
        // sent on one, answered on the other; the first's number another connection's after it
        let records = [connected(1, 3), dup(2, 3, 9), sent(3, v, 9, 9, "a"), answered(4, v, 3, 3, "a"), sent(5, v, 9, 9, "b"), connected(6, 3), sent(7, v, 3, 3, "c"), answered(8, v, 9, 9, "b"), answered(9, v, 3, 3, "c")];
        let (r, q) = converted("dup", &records);
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/b", Some("/b")), ("/c", Some("/c"))]);
        assert!(q.iter().all(|q| q["peer"] == "127.127.127.127:80"), "{q:?}");
        assert_eq!(r["responses_unpaired"], 0, "{r}");
    }

    #[test]
    fn an_answer_logged_before_its_request_is_still_its_own() {
        let v = rec::VIA_SOCKET;
        // the second's answer read by another thread before its send was recorded; then an answer
        // to nothing seen, before the third was sent and after the last
        let records = [connected(1, 3), sent(2, v, 3, 3, "a"), answered(3, v, 3, 3, "a"), answered(5, v, 3, 3, "b"), sent(4, v, 3, 3, "b"), answered(6, v, 3, 3, "x"), sent(7, v, 3, 3, "c"), answered(8, v, 3, 3, "c"), answered(9, v, 3, 3, "y")];
        let (r, q) = converted("early", &records);
        assert_eq!(pairs(&q), [("/a", Some("/a")), ("/b", Some("/b")), ("/c", Some("/c"))]);
        assert_eq!((q[1]["start"].as_f64(), q[1]["end"].as_f64()), (Some(4.0), Some(5.0)));
        assert_eq!((r["unanswered"].as_u64(), r["responses_unpaired"].as_u64()), (Some(0), Some(2)), "{r}");
    }

    #[test]
    fn an_informational_response_answers_no_request() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-1xx-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        let log = d.join(LOG);
        create_log(&log, 1 << 16).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&log).unwrap();
        let l = unsafe { aeiou_interpose::log::Log::map(std::os::fd::AsRawFd::as_raw_fd(&f)) }.unwrap();
        let head = |ns: u64, dir: u8, cut: bool, text: &[u8]| l.append(rec::HEAD, &[&rec::Stamp { time_ns: ns, pid: 5, tid: 6, process: 0 }.bytes(), &rec::head(3, rec::VIA_SOCKET, dir, cut, 3), text]);
        head(1_000_000_000, rec::SENT, false, b"PUT /b/k HTTP/1.1\nexpect: 100-continue\n");
        head(2_000_000_000, rec::RECEIVED, true, b"HTTP/1.1 100 Continue\n");
        head(3_000_000_000, rec::RECEIVED, false, b"HTTP/1.1 200 OK\nETag: e\n");
        // 101 is a request's last answer: the connection is another protocol's after it
        head(4_000_000_000, rec::SENT, false, b"GET /b/k HTTP/1.1\n");
        head(5_000_000_000, rec::RECEIVED, false, b"HTTP/1.1 101 Switching Protocols\n");
        // the client gave up waiting: no answer was seen
        head(6_000_000_000, rec::SENT, false, b"PUT /b/j HTTP/1.1\n");
        head(7_000_000_000, rec::RECEIVED, false, b"HTTP/1.1 100 Continue\n");
        let r = convert(&log, &d.join(FILE), &[], &[], &[]).unwrap();
        assert_eq!((r["requests"].as_u64(), r["answered"].as_u64(), r["responses_unpaired"].as_u64()), (Some(3), Some(2), Some(0)), "{r}");
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        let q: Vec<Value> = text.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!((q[0]["status"].as_u64(), q[0]["reason"].as_str(), q[0]["end"].as_f64(), q[0]["response"]["etag"].as_str(), q[0]["truncated"].as_bool()), (Some(200), Some("OK"), Some(3.0), Some("e"), Some(false)), "{}", q[0]);
        assert_eq!(q[1]["status"], 101, "{}", q[1]);
        assert!(q[2]["status"].is_null(), "{}", q[2]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn an_anchor_answered_by_no_http_says_so() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            // the whole head read first: a close with bytes unread resets the connection, and
            // the client would see the reset instead of the answer
            let mut got = Vec::new();
            let mut b = [0u8; 256];
            while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                match c.read(&mut b) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got.extend_from_slice(&b[..n]),
                }
            }
            c.write_all(b"nope").unwrap();
        });
        let a = anchor(&format!("http://127.0.0.1:{port}/b"), "n");
        t.join().unwrap();
        assert_eq!(a["target"], "/b/n");
        assert!(a["error"].as_str().unwrap().contains("not an HTTP answer: \"nope\""), "{a}");
    }

    /// A process the library did not reach is warned of unless the trace shows that it, its threads,
    /// and its children opened no connection (`ctypes.util.find_library` runs ldconfig, a static
    /// program: RC13's attack); where the trace cannot tell, all but ldconfig are.
    #[test]
    fn a_process_known_to_have_made_no_connection_is_not_warned_of() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-quiet-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        let of = |more: &str| {
            let begun: String = [(10, "/a"), (20, "/b"), (30, "/sbin/ldconfig.real")].iter().map(|(p, e)| format!("{p} 1.0 execve(\"{e}\", 0x1, 0x2) = 0 <0.1>\n")).collect();
            std::fs::write(&d, begun + more).unwrap();
            execs(&d).unwrap().iter().map(|e| e.connected).collect::<Vec<_>>()
        };
        let to = "connect(3<socket:[1]>, {sa_family=AF_INET, sin_port=htons(80)}, 16) = 0 <0.1>\n";
        let (no, yes) = (Some(false), Some(true));
        assert_eq!(of("10 2.0 connect(3, {sa_family=AF_UNIX, sun_path=\"/run/nscd\"}, 110) = -1 ENOENT <0.1>\n"), [no, no, no]);
        assert_eq!(of(&format!("10 2.0 {to}")), [yes, no, no]);
        // a thread's, its line before its clone's answer, and its child's child's
        assert_eq!(of(&format!("20 2.0 clone3({{flags=CLONE_VM}}, 88 <unfinished ...>\n21 2.1 {to}20 2.2 <... clone3 resumed>) = 21 <0.1>\n")), [no, yes, no]);
        assert_eq!(of(&format!("21 2.0 fork() = 22 <0.1>\n22 2.1 {to}20 2.2 vfork() = 21 <0.1>\n")), [no, yes, no]);
        // one a later program of the same process made is that one's
        assert_eq!(of(&format!("10 2.0 execve(\"/c\", 0x1, 0x2) = 0 <0.1>\n10 2.1 {to}")), [no, no, no, yes]);
        // whose it is not known, or the trace lost some
        assert_eq!(of(&format!("77 2.0 {to}")), [None; 3]);
        assert_eq!(of("10 2.0 --- aeiou: 7 event(s) lost on cpu 2 from 1.0 to 2.0: the ring buffer was full ---\n"), [None; 3]);
        let named = |connected: Value| not_reached_by(&json!({"processes": {"not_reached": [{"pid": 1, "exe": "/s", "connected": connected}, {"pid": 2, "exe": "/sbin/ldconfig.real", "connected": connected}]}}));
        assert_eq!(named(json!(false)), None);
        assert!(named(json!(null)).is_some_and(|w| w.starts_with("1 process(es)") && w.ends_with(": /s (pid 1)")));
        assert!(named(json!(true)).is_some_and(|w| w.starts_with("2 process(es)")));
    }

    #[test]
    fn execs_are_read_from_an_strace_whole_or_resumed() {
        let d = std::env::temp_dir().join(format!("aeiou-requests-execs-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::write(
            &d,
            "10 1.0 execve(\"/usr/bin/env\", [\"env\"], 0x1 /* 3 vars */) = 0 <0.1>\n\
11 1.1 execve(\"/bin/true\", [\"true\"], 0x1 <unfinished ...>\n\
12 1.1 execve(\"/nope\", [\"nope\"], 0x1) = -1 ENOENT (No such file or directory) <0.1>\n\
11 1.2 <... execve resumed>) = 0 <0.1>\n\
14 1.25 <... execve resumed>) = 0 <0.1>\n\
13 1.3 execveat(3, \"x\", [], 0x1, 0) = 0 <0.1>\n\
not a line\n",
        )
        .unwrap();
        assert_eq!(execs(&d).unwrap().into_iter().map(|e| (e.pid, e.exe)).collect::<Vec<_>>(), vec![(10, "/usr/bin/env".into()), (11, "/bin/true".into()), (13, "x".into())]);
        std::fs::remove_file(&d).unwrap();
    }
}

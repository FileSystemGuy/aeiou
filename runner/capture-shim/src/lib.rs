//! The capture's `LD_PRELOAD` library, `libaeiou_capture.so` (`DESIGN_REVIEW.md` §3.96, phase 2
//! of brief item 54): `aeiou-trace capture --requests shim` starts the command with it, and it
//! records the heads of the HTTP requests an object client sends and the responses it gets,
//! where it can see them in plaintext: through a shared libssl (`SSL_write`, `SSL_read`, and
//! their `_ex` forms, the connection the `SSL *` until its `SSL_free`) and through libc's calls on a socket (`send`,
//! `write`, `recv`, `read`, their vector and fortified forms). It only observes: every hook
//! passes the call on unchanged, its result and `errno` the real one's.
//!
//! Nothing it does is a system call the application's trace would show, but for its start in
//! each process: the log (`AEIOU_CAPTURE_LOG`, made by the capture) opened, mapped, and closed.
//! Records go into the mapped log (`aeiou_interpose::log`); a descriptor is known for a socket
//! by the `connect` that made it one (never an `fstat`), or a duplicate of one, until this process closes it (`getpid`,
//! at a socket's `close` alone), the thread id is asked once per thread
//! (`gettid`; both outside every traced class), the time read through the vDSO. A head's text keeps
//! the request line, with what signs a presigned URL redacted, and only the headers that
//! describe the request (`KEEP`, by whole name), a redirect's `Location` redacted the same way:
//! never `Authorization`, a session token, a customer's encryption key, a cookie, or user metadata.
/// The most of a buffer looked at for a head.
pub const LOOK: usize = aeiou_interpose::pool::SIZE;
/// The most of a head's text kept.
pub const KEPT: usize = 2048;

const METHODS: [&[u8]; 8] = [b"GET ", b"PUT ", b"HEAD ", b"POST ", b"DELETE ", b"OPTIONS ", b"PATCH ", b"CONNECT "];

/// The headers kept, by their whole names: one a store or an SDK invents is dropped until it is
/// known to hold no secret (a rule on the prefix `x-amz-` kept `x-amz-s3session-token`). Those
/// `objectlog.rs` reads (`host`, the ranges and lengths, `x-amz-copy-source`), and those that
/// say what a request was or find it in the store's log.
const KEEP: [&str; 29] = [
    "host",
    "range",
    "content-length",
    "content-range",
    "content-type",
    "content-encoding",
    "transfer-encoding",
    "etag",
    "last-modified",
    "if-match",
    "if-none-match",
    "if-modified-since",
    "if-unmodified-since",
    "if-range",
    "expect",
    "connection",
    "location",
    "retry-after",
    "x-amz-bucket-region",
    "x-amz-copy-source",
    "x-amz-copy-source-range",
    "x-amz-date",
    "x-amz-decoded-content-length",
    "x-amz-delete-marker",
    "x-amz-id-2",
    "x-amz-mp-parts-count",
    "x-amz-request-id",
    "x-amz-storage-class",
    "x-amz-version-id",
];

/// The kept headers whose value is a URL, or a part of one, with a query of its own.
const URLS: [&str; 2] = ["location", "x-amz-copy-source"];

fn named(name: &[u8], list: &[&str]) -> bool {
    list.iter().any(|k| name.trim_ascii().eq_ignore_ascii_case(k.as_bytes()))
}

/// Whether `data` begins a head: a request line when sent, a status line when received. A
/// line that ends without the protocol's name is a body's or another protocol's; one whose end
/// is not here may be a request's.
pub fn starts_head(dir: u8, data: &[u8]) -> bool {
    may_start_head(dir, data)
        && (dir != aeiou_interpose::capture::SENT || data[..data.len().min(LOOK)].iter().position(|&c| c == b'\n').is_none_or(|e| data[..e].windows(8).any(|w| w == b" HTTP/1.")))
}

/// `starts_head` by the first 8 bytes.
pub fn may_start_head(dir: u8, data: &[u8]) -> bool {
    if dir == aeiou_interpose::capture::SENT {
        METHODS.iter().any(|m| data.starts_with(m))
    } else {
        data.starts_with(b"HTTP/1.")
    }
}

/// Where a head's kept text goes: at most `cap` bytes, into `buf`, or only counted.
struct Out<'a> {
    buf: Option<&'a mut [u8]>,
    cap: usize,
    len: usize,
    full: bool,
}

impl Out<'_> {
    fn put(&mut self, parts: &[&[u8]]) {
        let n: usize = parts.iter().map(|p| p.len()).sum();
        if self.full || self.len + n > self.cap {
            self.full = true;
            return;
        }
        for p in parts {
            if let Some(b) = &mut self.buf {
                b[self.len..self.len + p.len()].copy_from_slice(p);
            }
            self.len += p.len();
        }
    }
}

/// A line of `before`, the URL `u` with a presigned one's secrets redacted
/// (`aeiou_interpose::secret`), and `after`: whole, or, when it does not fit, not at all.
fn line_with(before: &[u8], u: &[u8], after: &[u8], out: &mut Out) {
    let at = out.len;
    out.put(&[before]);
    aeiou_interpose::secret::url(u, b"REDACTED", &mut |p| out.put(&[p]));
    out.put(&[after, b"\n"]);
    if out.full {
        out.len = at;
    }
}

/// The request line, its target redacted.
fn request_line(line: &[u8], out: &mut Out) {
    let start = line.iter().position(|&c| c == b' ').map_or(0, |i| i + 1);
    // the target ends at the space before the version, the last: one sent raw is the target's
    let end = line[start..].windows(6).rposition(|w| w == b" HTTP/").map_or(line.len(), |i| start + i);
    line_with(&line[..start], &line[start..end], &line[end..], out);
}

/// The kept text of the head `data` begins (`starts_head`), one line each, `\n`-ended, into
/// `out`: its length, and whether the head was cut short (its end not within `LOOK` bytes or
/// the buffer, or its text longer than `out`).
pub fn filter_head(dir: u8, data: &[u8], out: &mut [u8]) -> (usize, bool) {
    let cap = out.len();
    filter(dir, data, Out { buf: Some(out), cap, len: 0, full: false })
}

/// What `filter_head` would say with `KEPT` bytes to write to, writing nothing: a head is
/// measured, then written where it stays, and the application's stack holds no copy of it.
pub fn measure_head(dir: u8, data: &[u8]) -> (usize, bool) {
    filter(dir, data, Out { buf: None, cap: KEPT, len: 0, full: false })
}

fn filter(dir: u8, data: &[u8], mut o: Out) -> (usize, bool) {
    let data = &data[..data.len().min(LOOK)];
    let (head, ended) = match data.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(e) => (&data[..e], true),
        None => (data, false),
    };
    for (i, line) in head.split(|&c| c == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if i == 0 {
            if dir == aeiou_interpose::capture::SENT {
                request_line(line, &mut o);
            } else {
                o.put(&[line, b"\n"]);
            }
        } else if let Some(colon) = line.iter().position(|&c| c == b':') {
            if named(&line[..colon], &URLS) {
                line_with(&line[..=colon], &line[colon + 1..], b"", &mut o);
            } else if let Some(at) = line.iter().rposition(|&c| c == b'@').filter(|&at| at > colon && named(&line[..colon], &["host"])) {
                // a client given a URL with a user and a password in it may send them here
                o.put(&[&line[..=colon], b" ", &line[at + 1..], b"\n"]);
            } else if named(&line[..colon], &KEEP) {
                o.put(&[line, b"\n"]);
            }
        }
    }
    (o.len, !ended || o.full)
}

/// The length of the head `data` begins, its blank line included; 0 when its end is not within
/// `LOOK` bytes.
pub fn head_length(data: &[u8]) -> usize {
    data[..data.len().min(LOOK)].windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |e| e + 4)
}

/// The length of the body after the head `head`, whole, by its headers: `None` when it is not
/// stated (`chunked`, an answer that ends with its connection). What a `HEAD`'s answer states
/// never comes, which only the request says.
pub fn body_length(dir: u8, head: &[u8]) -> Option<usize> {
    let mut lines = head.split(|&c| c == b'\n');
    let status = lines.next().and_then(|l| l.split(|&c| c == b' ').nth(1)).unwrap_or(b"");
    let none = dir == aeiou_interpose::capture::SENT || status.starts_with(b"1") || status == b"204" || status == b"304";
    let mut length = none.then_some(0);
    for l in lines {
        let Some(colon) = l.iter().position(|&c| c == b':') else { continue };
        if named(&l[..colon], &["transfer-encoding"]) {
            return None;
        }
        if named(&l[..colon], &["content-length"]) {
            length = l[colon + 1..].trim_ascii().iter().try_fold(0usize, |n, &c| c.is_ascii_digit().then(|| n.checked_mul(10)?.checked_add((c - b'0') as usize)).flatten());
        }
    }
    length
}

/// Whether the request `head` begins waits for an answer before its body (`Expect`), which
/// botocore reads a byte a call, the status line of a last answer too.
pub fn expects(head: &[u8]) -> bool {
    head[..head.len().min(LOOK)].split(|&c| c == b'\n').skip(1).take_while(|l| !l.trim_ascii().is_empty()).any(|l| l.iter().position(|&c| c == b':').is_some_and(|i| named(&l[..i], &["expect"])))
}

/// Whether the answer `head` begins is one another follows (100, 103), not a last one.
pub fn informational(head: &[u8]) -> bool {
    head.get(9..12).is_some_and(|s| s[0] == b'1' && s != b"101")
}

/// Whether `data`, all that is here of an answer, may be a status line's beginning.
pub fn may_go_on(data: &[u8]) -> bool {
    let n = data.len().min(7);
    data[..n] == b"HTTP/1."[..n]
}

/// The lengths of a TLS 1.3 handshake's last record from the client, which looks like data and comes
/// before any: a `Finished` of 32 or 48 bytes, and one with an empty certificate before it. An alert, a
/// key update, and that certificate alone are shorter than `REQUEST`, and any request is longer.
const FINISHED: [usize; 4] = [53, 69, 61, 77];
const REQUEST: usize = 32;

/// How a client begins HTTP/2 (RFC 9113, 3.4), whose heads are no text.
pub const HTTP2: &[u8] = b"PRI * HTTP/2.0\r\n";

/// The server's name that the TLS `ClientHello` `data` begins asks for, empty when it says none
/// (an address) or not here; `None` when `data` begins no `ClientHello` (RFC 8446, 4.1.2).
pub fn client_hello(data: &[u8]) -> Option<&[u8]> {
    let n = |at: usize, len: usize| data.get(at..at + len).map(|b| b.iter().fold(0usize, |n, &c| n << 8 | c as usize));
    if data.len() < 9 || data[0] != 22 || data[1] != 3 || data[5] != 1 || n(6, 3)? + 4 < n(3, 2)? {
        return None;
    }
    let name = || {
        // past the versions and the random: the session, the ciphers, the compressions
        let mut at = 43;
        for len in [1, 2, 1] {
            at += len + n(at, len)?;
        }
        at += 2;
        loop {
            let (kind, len) = (n(at, 2)?, n(at + 2, 2)?);
            if kind == 0 {
                // a list of one: its length, the name's kind, the name's length
                let name = data.get(at + 9..at + 9 + n(at + 7, 2)?)?;
                return name.iter().all(|c| c.is_ascii_graphic()).then_some(name);
            }
            at += 4 + len;
        }
    };
    Some(name().unwrap_or(&[]))
}

/// What a TLS record a client sent is, by its first five bytes.
#[derive(Debug, PartialEq)]
pub enum Sent {
    /// Of data, a request's.
    Data,
    /// Of data too, by its length perhaps a handshake's end: one alone says nothing.
    Finished,
    Other,
}

/// What the record `head` begins is, and its whole length; `None` when it is no record of TLS.
pub fn tls_record(head: &[u8; 5]) -> Option<(Sent, usize)> {
    let len = (head[3] as usize) << 8 | head[4] as usize;
    let what = match head[0] {
        23 if FINISHED.contains(&len) => Sent::Finished,
        23 if len >= REQUEST => Sent::Data,
        _ => Sent::Other,
    };
    ((20..=23).contains(&head[0]) && head[1] == 3).then_some((what, 5 + len))
}

#[cfg(not(test))]
mod hooks {
    use super::*;
    use aeiou_interpose::capture::{self as rec, Stamp};
    use aeiou_interpose::log::Log;
    use aeiou_interpose::elf::{self, Object};
    use aeiou_interpose::pool::Buffer;
    use aeiou_interpose::{next, Guard};
    use libc::{c_char, c_int, c_uint, iovec, msghdr, size_t, sockaddr, socklen_t, ssize_t};
    use std::cell::Cell;
    use std::ffi::{c_void, CStr};
    use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering};

    static LOG: AtomicPtr<Log> = AtomicPtr::new(std::ptr::null_mut());
    static PID: AtomicU32 = AtomicU32::new(0);
    /// This process's number in the log.
    static NUMBER: AtomicU32 = AtomicU32::new(0);
    thread_local! {
        static TID: Cell<u32> = const { Cell::new(0) };
        /// The socket an SSL call of this thread wrote or read under it: an SSL connection's
        /// descriptor where `SSL_get_fd` has none (curl's own BIO).
        static UNDER: Cell<c_int> = const { Cell::new(-1) };
        /// The function of a libssl's an SSL hook of this thread is in.
        static CALLED: Cell<usize> = const { Cell::new(0) };
    }

    /// The descriptors a `connect` made sockets of, and their duplicates, one bit each, up to `MAX_FD`.
    const MAX_FD: usize = 1 << 20;
    static SOCKETS: [AtomicU64; MAX_FD / 64] = [const { AtomicU64::new(0) }; MAX_FD / 64];

    fn is_socket(fd: c_int) -> bool {
        (0..MAX_FD as c_int).contains(&fd) && SOCKETS[fd as usize / 64].load(Ordering::Relaxed) & (1 << (fd % 64)) != 0
    }

    fn mark(fd: c_int, on: bool) {
        if (0..MAX_FD as c_int).contains(&fd) {
            let bit = 1u64 << (fd % 64);
            if on {
                SOCKETS[fd as usize / 64].fetch_or(bit, Ordering::Relaxed);
            } else {
                SOCKETS[fd as usize / 64].fetch_and(!bit, Ordering::Relaxed);
            }
        }
    }

    /// The bytes a connection carried each way (`rec::SENT`, `rec::RECEIVED`), for `rec::Place`.
    /// The highest bit set where they are not known: they stay so until it is cleared.
    struct Carried {
        bytes: [AtomicU64; 2],
        /// Where the message of the last head seen ends, 0 when that is not known: the next head
        /// is there, be it in the middle of what a call carries.
        next: [AtomicU64; 2],
        /// The answer to a request that waits for one (`expects`): 0 when none is due, `DUE`
        /// before its first byte, then what came of its head, less than all: a buffer's number
        /// and 2, and above `HELD_BITS` its bytes. Whoever swaps it out has the buffer.
        answer: AtomicU32,
        /// Of a socket, the TLS sent on it outside the SSL calls hooked: none (0), a `ClientHello`
        /// (1), what may be its handshake's end (2), data too (3), which is then recorded.
        tls: AtomicU8,
    }
    const UNKNOWN: u64 = 1 << 63;
    const DUE: u32 = 1;
    const HELD_BITS: u32 = 8;

    /// What a call's bytes are to an answer that is due.
    enum Joined {
        /// A part of its head, kept.
        Part,
        /// The rest of its head, with what came before: the bytes, and how many were before.
        Head(Buffer, usize, usize),
        /// Nothing to be joined: looked at by themselves.
        No,
    }

    impl Carried {
        const fn new() -> Carried {
            Carried { bytes: [const { AtomicU64::new(0) }; 2], next: [const { AtomicU64::new(0) }; 2], answer: AtomicU32::new(0), tls: AtomicU8::new(0) }
        }

        /// `answer` put to `to`, the buffer it had given back, or returned with its bytes.
        fn answer_is(&self, to: u32) -> Option<(Buffer, usize)> {
            let was = self.answer.swap(to, Ordering::AcqRel);
            (was > DUE).then(|| (Buffer::kept((was & ((1 << HELD_BITS) - 1)) as usize - 2), (was >> HELD_BITS) as usize))
        }

        /// `data` from `from` on, received while an answer is due: joined to what came of its
        /// head, until that is whole or `LOOK` bytes.
        fn join(&self, data: &Data, from: usize) -> Joined {
            let (mut b, had) = match self.answer_is(0) {
                Some(held) => held,
                None => {
                    // a first line whole in one call needs no joining
                    let mut first = [0u8; 64];
                    let n = data.copy(from, &mut first);
                    if n < data.total() - from || !may_go_on(&first[..n]) || first[..n].contains(&b'\n') {
                        return Joined::No;
                    }
                    let Some(b) = Buffer::take() else { return Joined::No };
                    (b, 0)
                }
            };
            let n = had + data.copy(from, &mut b[had..]);
            if !may_go_on(&b[..n]) {
                return Joined::No;
            }
            if n < LOOK && !b[had.saturating_sub(3)..n].windows(4).any(|w| w == b"\r\n\r\n") {
                drop(self.answer_is((n as u32) << HELD_BITS | (b.keep() as u32 + 2)));
                return Joined::Part;
            }
            Joined::Head(b, n, had)
        }

        fn is(&self, dir: u8) -> Option<u64> {
            Some(self.bytes[dir as usize].load(Ordering::Relaxed)).filter(|n| n & UNKNOWN == 0)
        }

        fn add(&self, dir: u8, n: usize) {
            self.bytes[dir as usize].fetch_add(n as u64, Ordering::Relaxed);
        }

        fn set(&self, n: u64) {
            self.bytes.iter().for_each(|c| c.store(n, Ordering::Relaxed));
            self.next.iter().for_each(|c| c.store(0, Ordering::Relaxed));
            drop(self.answer_is(0));
            self.tls.store(0, Ordering::Relaxed);
        }

        /// How far into what is carried now the next head is, if it is known.
        fn next(&self, dir: u8) -> Option<usize> {
            let n = self.next[dir as usize].load(Ordering::Relaxed);
            n.checked_sub(self.is(dir)?).map(|n| n as usize)
        }

        fn next_is(&self, dir: u8, from_now: Option<usize>) {
            let n = self.is(dir).and_then(|b| Some(b + from_now? as u64)).unwrap_or(0);
            self.next[dir as usize].store(n, Ordering::Relaxed);
        }
    }

    /// By descriptor, since its `connect`; a duplicated socket's are under two numbers, and not
    /// counted. A descriptor past them is not counted either.
    static ON_FD: [Carried; 1 << 16] = [const { Carried::new() }; 1 << 16];

    fn on_fd(fd: c_int) -> Option<&'static Carried> {
        ON_FD.get(fd as usize)
    }

    /// By SSL connection, from its first call to its `SSL_free`: a slot is an `SSL`'s address
    /// (0 when free) and what it carried, looked for from the address's own place on.
    static ON_SSL: [(AtomicU64, Carried); 1 << 14] = [const { (AtomicU64::new(0), Carried::new()) }; 1 << 14];

    fn ssl_slots(ssl: u64) -> impl Iterator<Item = &'static (AtomicU64, Carried)> {
        let first = (ssl.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 50) as usize;
        (0..16).map(move |i| &ON_SSL[(first + i) % ON_SSL.len()])
    }

    /// `None` when every slot it may have is another's: it is not counted then.
    fn on_ssl(ssl: u64) -> Option<&'static Carried> {
        if let Some((_, c)) = ssl_slots(ssl).find(|(a, _)| a.load(Ordering::Acquire) == ssl) {
            return Some(c);
        }
        ssl_slots(ssl).find(|(a, _)| a.compare_exchange(0, ssl, Ordering::AcqRel, Ordering::Relaxed).is_ok()).map(|(_, c)| c)
    }

    /// What was received on it, where that was counted; its slot is free then.
    fn ssl_over_now(ssl: u64) -> Option<u64> {
        let (a, c) = ssl_slots(ssl).find(|(a, _)| a.load(Ordering::Acquire) == ssl)?;
        let got = c.is(rec::RECEIVED);
        c.set(0);
        a.store(0, Ordering::Release);
        got
    }

    /// The bytes that the kernel says were received on the TCP connection `fd`, and of them those
    /// taken from it, by whatever call and process: at least so many, what comes between the two
    /// questions being none of these. `None` of another socket. Both are async-signal-safe.
    fn taken(fd: c_int) -> Option<(u64, u64)> {
        // tcp_info's tcpi_bytes_received (Linux 4.1), its seventeenth 8 bytes
        const AT: usize = 16;
        let (mut info, mut len, mut waits) = ([0u64; AT + 1], std::mem::size_of::<[u64; AT + 1]>() as socklen_t, 0 as c_int);
        let whole = len;
        let r = unsafe { libc::getsockopt(fd, libc::IPPROTO_TCP, libc::TCP_INFO, info.as_mut_ptr().cast(), &mut len) };
        if r != 0 || len < whole || unsafe { libc::ioctl(fd, libc::FIONREAD, &mut waits) } != 0 {
            return None;
        }
        Some((info[AT], info[AT].saturating_sub(waits.max(0) as u64)))
    }

    /// Whether the count `n` of what was received on the socket `fd` is all that left it: none by
    /// `splice`, a system call of the program's own, `io_uring`, stdio, or another process that has
    /// the socket. Where the kernel does not say, it is not known to be.
    fn all_counted(fd: c_int, n: u64) -> bool {
        // the other side's end counts as a byte
        taken(fd).is_some_and(|(came, left)| came >= n && left <= n + 1)
    }

    /// Whether more left the socket `fd` than the `n` bytes an SSL connection on it gave can have
    /// been in TLS, its handshake, and a record read ahead: a forked child's, or kernel TLS's.
    fn more_left(fd: c_int, n: u64) -> bool {
        is_socket(fd) && taken(fd).is_some_and(|(_, left)| left > n + n / 8 + (64 << 10))
    }

    fn log() -> Option<&'static Log> {
        unsafe { LOG.load(Ordering::Acquire).as_ref() }
    }

    fn stamp() -> Stamp {
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
        let tid = TID.with(|t| {
            if t.get() == 0 {
                t.set(unsafe { libc::syscall(libc::SYS_gettid) } as u32);
            }
            t.get()
        });
        Stamp { time_ns: ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64, pid: PID.load(Ordering::Relaxed), tid, process: NUMBER.load(Ordering::Relaxed) }
    }

    fn process(how: u32) {
        let Some(log) = log() else { return };
        let parent = NUMBER.swap(log.number(), Ordering::Relaxed);
        let exe = unsafe { libc::getauxval(libc::AT_EXECFN) } as *const c_char;
        let exe = if exe.is_null() { &[][..] } else { unsafe { CStr::from_ptr(exe) }.to_bytes() };
        log.append(rec::PROCESS, &[&stamp().bytes(), &rec::process(unsafe { libc::getppid() } as u32, how, parent), exe]);
    }

    extern "C" fn forked() {
        PID.store(unsafe { libc::getpid() } as u32, Ordering::Relaxed);
        TID.with(|t| t.set(0));
        process(rec::FORKED);
    }

    /// At load: map the log the capture named, and say this process has the library.
    extern "C" fn init() {
        let Some(_g) = Guard::enter() else { return };
        PID.store(unsafe { libc::getpid() } as u32, Ordering::Relaxed);
        elf::prepare();
        resolve();
        ssl_over();
        let path = unsafe { libc::getenv(c"AEIOU_CAPTURE_LOG".as_ptr()) };
        if path.is_null() {
            return;
        }
        let fd = unsafe { libc::open(path, libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return;
        }
        let mapped = unsafe { Log::map(fd) };
        unsafe { libc::close(fd) };
        let Some(log) = mapped else { return };
        LOG.store(Box::into_raw(Box::new(log)), Ordering::Release);
        unsafe { libc::pthread_atfork(None, None, Some(forked)) };
        process(rec::LOADED);
    }

    #[used]
    #[link_section = ".init_array"]
    static INIT: extern "C" fn() = init;

    /// A call on a connection that carried bytes: which way, on what, as of when (now when
    /// `None`), and, for a request, the bytes received on it before the call.
    struct Call {
        via: u8,
        dir: u8,
        fd: c_int,
        conn: u64,
        at: Option<Stamp>,
        got: Option<u64>,
        carried: Option<&'static Carried>,
    }

    impl Call {
        fn on_socket(dir: u8, fd: c_int, at: Option<Stamp>, got: Option<u64>) -> Call {
            Call { via: rec::VIA_SOCKET, dir, fd, conn: fd as u64, at, got, carried: on_fd(fd) }
        }
    }

    /// What a call carried: in one buffer, or spread over an `iovec`'s, `total` bytes of them,
    /// with a buffer of the library's own to gather a head in, the caller's stack being perhaps
    /// a signal handler's.
    enum Data<'a> {
        One(&'a [u8]),
        Spread { iov: &'a [iovec], total: usize, own: Option<Buffer> },
    }

    impl Data<'_> {
        fn total(&self) -> usize {
            match self {
                Data::One(d) => d.len(),
                Data::Spread { total, .. } => *total,
            }
        }

        /// The bytes from `from` on into `out`: how many.
        fn copy(&self, from: usize, out: &mut [u8]) -> usize {
            match self {
                Data::One(d) => {
                    let n = (d.len() - from).min(out.len());
                    out[..n].copy_from_slice(&d[from..from + n]);
                    n
                }
                Data::Spread { iov, total, .. } => gathered(iov, from, *total, out),
            }
        }

        /// Whether a head begins at `from`, by its first bytes: most of a socket's calls carry
        /// bodies, or no HTTP.
        fn begins(&self, dir: u8, from: usize) -> bool {
            let mut first = [0u8; 8];
            let first = match self {
                Data::One(d) => &d[from..],
                Data::Spread { iov, total, .. } => {
                    let n = gathered(iov, from, *total, &mut first);
                    &first[..n]
                }
            };
            may_start_head(dir, first)
        }

        /// The bytes from `from` on, `LOOK` of them or all there are. With no buffer free, those
        /// in the first piece: a head is cut where it goes on in the next.
        fn at(&mut self, from: usize) -> &[u8] {
            let (iov, total, own) = match self {
                Data::One(d) => return &d[from..],
                Data::Spread { iov, total, own } => (*iov, *total, own),
            };
            let mut skip = from;
            let piece = iov.iter().find(|v| {
                let here = skip < v.iov_len;
                if !here {
                    skip -= v.iov_len;
                }
                here
            });
            let piece = piece.map_or(&[][..], |v| &bytes(v.iov_base, v.iov_len)[skip..]);
            let piece = &piece[..piece.len().min(total - from)];
            if piece.len() >= (total - from).min(LOOK) {
                return piece;
            }
            if own.is_none() {
                *own = Buffer::take();
            }
            match own {
                Some(b) => {
                    let n = gathered(iov, from, total, &mut b[..]);
                    &b[..n]
                }
                None => piece,
            }
        }
    }

    /// Up to `out`'s length of the `total` bytes spread over `iov`, from `from` on.
    fn gathered(iov: &[iovec], from: usize, total: usize, out: &mut [u8]) -> usize {
        let (mut n, mut skip) = (0, from);
        for v in iov {
            let here = skip.min(v.iov_len);
            skip -= here;
            let take = (v.iov_len - here).min(out.len() - n).min(total - from - n);
            if take > 0 {
                out[n..n + take].copy_from_slice(unsafe { std::slice::from_raw_parts((v.iov_base as *const u8).add(here), take) });
                n += take;
            }
        }
        n
    }

    /// Record the head `head` begins, `place` the bytes the connection carried before it: its
    /// length, 0 when its end is not here, and where its message ends, counted from its start.
    /// `due`: it may be the answer a request waits for.
    fn record(log: &Log, c: &Call, at: &Stamp, head: &[u8], place: Option<u64>, due: bool) -> (usize, Option<usize>) {
        let other = if c.dir == rec::SENT { c.got } else { c.carried.and_then(|n| n.is(rec::SENT)) };
        let (n, cut) = measure_head(c.dir, head);
        let len = head_length(head);
        let place = rec::Place { at: place, other, len: len as u32 };
        log.append_with(rec::PLACED, &[&at.bytes(), &rec::head(c.fd, c.via, c.dir, cut, c.conn), &place.bytes()], n, |out| {
            filter_head(c.dir, head, out);
        });
        if let Some(n) = c.carried.filter(|_| if c.dir == rec::SENT { expects(head) } else { due && informational(head) }) {
            drop(n.answer_is(DUE));
        }
        let body = if len == 0 { None } else { body_length(c.dir, &head[..len]) };
        (len, body.and_then(|b| b.checked_add(len)))
    }

    /// Record each head in `data`: one it begins with, one where the last message ends, and
    /// each that follows one of them, its body stepped over (requests pipelined in one write,
    /// their answers in one read); and the answer to a request that waits for it (`expects`),
    /// in however many calls. What was carried is counted after them: a count another
    /// thread reads covers no head that is not in the log.
    fn seen(c: Call, mut data: Data) {
        let Some(log) = log() else { return };
        if c.dir == rec::SENT {
            not_read(log, &c, &mut data);
        }
        let total = data.total();
        let before = c.carried.and_then(|n| n.is(c.dir));
        let mut due = c.carried.and_then(|n| n.next(c.dir));
        let mut at = None;
        let mut from = 0;
        while from < total {
            let answer = c.carried.filter(|n| c.dir == rec::RECEIVED && n.answer.load(Ordering::Relaxed) != 0);
            let joined = answer.map_or(Joined::No, |n| n.join(&data, from));
            // what came of the head before this call is before `from`
            let (head, had) = match &joined {
                Joined::Part => break,
                Joined::Head(b, n, had) => (&b[..*n], *had),
                Joined::No if data.begins(c.dir, from) && starts_head(c.dir, data.at(from)) => (data.at(from), 0),
                Joined::No => match due {
                    Some(d) if d > from => {
                        from = d;
                        continue;
                    }
                    _ => break,
                },
            };
            let at = at.get_or_insert_with(|| c.at.unwrap_or_else(stamp));
            let (len, ends) = record(log, &c, at, head, before.and_then(|b| (b + from as u64).checked_sub(had as u64)), answer.is_some());
            due = ends.and_then(|e| e.checked_add(from)).map(|e| e - had);
            if let Some(n) = c.carried {
                n.next_is(c.dir, due);
            }
            if len == 0 {
                break;
            }
            // right after the head: a body looked at, or, after a HEAD's answer, the next
            from += len - had;
        }
        if let Some(n) = c.carried {
            n.add(c.dir, total);
        }
    }

    /// Record what shows that a connection's requests are not read here: HTTP/2's beginning, and
    /// the TLS a socket's call sent that no SSL call hooked did, once a connection its
    /// `ClientHello`, which a shared libssl's own handshake sends so too, and once the first data:
    /// requests whose heads only the program saw, or a libssl that writes to memory.
    fn not_read(log: &Log, c: &Call, data: &mut Data) {
        let tell = |what: u32, name: &[u8]| {
            log.append(rec::TLS, &[&c.at.unwrap_or_else(stamp).bytes(), &c.fd.to_ne_bytes(), &what.to_ne_bytes(), name]);
        };
        let mut first = [0u8; HTTP2.len()];
        let n = data.copy(0, &mut first);
        let first = &first[..n];
        if first == HTTP2 {
            return tell(rec::DATA, b"");
        }
        let Some(n) = c.carried.filter(|_| c.via == rec::VIA_SOCKET) else { return };
        match n.tls.load(Ordering::Relaxed) {
            0 => {
                if first.first() == Some(&22) {
                    if let Some(name) = client_hello(data.at(0)) {
                        n.tls.store(1, Ordering::Relaxed);
                        tell(rec::HELLO, name);
                    }
                }
            }
            1 | 2 => {
                let (mut from, mut head) = (0, [0u8; 5]);
                while from < data.total() && data.copy(from, &mut head) == 5 {
                    let Some((what, len)) = tls_record(&head) else { break };
                    if what == Sent::Data || what == Sent::Finished && n.tls.swap(2, Ordering::Relaxed) == 2 {
                        if n.tls.swap(3, Ordering::Relaxed) != 3 {
                            tell(rec::DATA, b"");
                        }
                        break;
                    }
                    from += len;
                }
            }
            _ => (),
        }
    }

    /// `seen` of what a call carried spread over `iov`.
    fn seen_vec(c: Call, iov: *const iovec, count: usize, total: usize) {
        if !iov.is_null() {
            seen(c, Data::Spread { iov: unsafe { std::slice::from_raw_parts(iov, count) }, total, own: None });
        }
    }

    fn bytes<'a>(buf: *const c_void, n: usize) -> &'a [u8] {
        if buf.is_null() || n == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(buf as *const u8, n) }
    }

    fn errno() -> c_int {
        unsafe { *libc::__errno_location() }
    }

    fn set_errno(e: c_int) {
        unsafe { *libc::__errno_location() = e };
    }

    /// `at`, where each hooked function of libc's really is, and `resolve`, which finds them.
    macro_rules! hooked {
        ($($name:ident)*) => {
            #[allow(non_upper_case_globals)]
            mod at {
                use super::*;
                $(pub static $name: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());)*
            }

            /// Every hooked function of libc's found, at this library's start: found at its
            /// first call it would wait there for a lock another thread's `dlopen` holds.
            fn resolve() {
                $(find(&at::$name, concat!(stringify!($name), "\0"), $name as *const c_void);)*
            }
        };
    }
    hooked!(connect close fclose close_range closefrom dup dup2 dup3 fcntl fcntl64 write send sendto writev sendmsg read __read_chk recv __recv_chk recvfrom __recvfrom_chk readv recvmsg);

    fn find(at: &AtomicPtr<c_void>, name: &str, own: *const c_void) -> *mut c_void {
        let p = CStr::from_bytes_with_nul(name.as_bytes()).map_or(std::ptr::null_mut(), |n| next(n, own));
        at.store(p, Ordering::Relaxed);
        p
    }

    /// The real definition of a hooked function of libc's, from `at::NAME`.
    macro_rules! real {
        ($name:ident, fn($($t:ty),*)) => { real!($name, fn($($t),*) -> ()) };
        ($name:ident, fn($($t:ty),*) -> $r:ty) => {{
            let mut p = at::$name.load(Ordering::Relaxed);
            if p.is_null() {
                // before this library's start: another's constructor called
                p = find(&at::$name, concat!(stringify!($name), "\0"), $name as *const c_void);
            }
            if p.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($t),*) -> $r>(p) })
            }
        }};
    }

    /// A socket's call inside a hook (an SSL call's): the socket under it, for that hook.
    fn under(fd: c_int) {
        UNDER.with(|u| u.set(fd));
    }

    /// A socket's outgoing `call`, and `look` at the bytes it took, stamped as of its start. What
    /// the kernel refused (a full socket, a connection still being made or gone) was not sent,
    /// and its buffer may not even be readable.
    unsafe fn outgoing(fd: c_int, call: impl FnOnce() -> ssize_t, look: impl FnOnce(usize, Call)) -> ssize_t {
        if !is_socket(fd) || log().is_none() {
            return call();
        }
        let c = Call::on_socket(rec::SENT, fd, Some(stamp()), on_fd(fd).and_then(|n| n.is(rec::RECEIVED)));
        let r = call();
        let e = errno();
        match Guard::enter() {
            Some(_g) if r > 0 => look(r as usize, c),
            Some(_g) => (),
            None => under(fd),
        }
        set_errno(e);
        r
    }

    /// `outgoing` from one buffer.
    unsafe fn out(fd: c_int, buf: *const c_void, call: impl FnOnce() -> ssize_t) -> ssize_t {
        outgoing(fd, call, |r, c| seen(c, Data::One(bytes(buf, r))))
    }

    /// Whether a receive that returned `r` under `flags` put new bytes in its buffer: a peek's are
    /// read again, and of those `MSG_TRUNC` discards (`tcp(7)`) only the count is known.
    fn whole(fd: c_int, r: ssize_t, flags: c_int) -> bool {
        if flags & (libc::MSG_PEEK | libc::MSG_TRUNC) == libc::MSG_TRUNC && r > 0 && is_socket(fd) {
            if let Some(n) = on_fd(fd) {
                n.add(rec::RECEIVED, r as usize);
                drop(n.answer_is(0));
            }
        }
        flags & (libc::MSG_PEEK | libc::MSG_TRUNC) == 0
    }

    /// A socket's incoming call, after it: the head it read.
    macro_rules! inward {
        ($fd:expr, $buf:expr, $r:expr, $flags:expr) => {
            if whole($fd, $r, $flags) {
                inward!($fd, $buf, $r);
            }
        };
        ($fd:expr, $buf:expr, $r:expr) => {
            if $r > 0 && is_socket($fd) {
                let e = errno();
                match Guard::enter() {
                    Some(_g) => seen(Call::on_socket(rec::RECEIVED, $fd, None, None), Data::One(bytes($buf, $r as usize))),
                    None => under($fd),
                }
                set_errno(e);
            }
        };
    }

    #[no_mangle]
    pub unsafe extern "C" fn connect(fd: c_int, addr: *const sockaddr, len: socklen_t) -> c_int {
        let f = real!(connect, fn(c_int, *const sockaddr, socklen_t) -> c_int).unwrap();
        let r = f(fd, addr, len);
        let after = errno();
        let e = if r == 0 { 0 } else { after };
        if r == 0 || [libc::EINPROGRESS, libc::EALREADY, libc::EINTR, libc::EAGAIN].contains(&e) {
            if let Some(n) = on_fd(fd) {
                n.set(0);
            }
            mark(fd, true);
            if let (Some(log), Some(_g), false) = (log(), Guard::enter(), addr.is_null()) {
                let family = (*addr).sa_family;
                let mut a = [0u8; 16];
                let mut port = 0u16;
                if family as c_int == libc::AF_INET && len as usize >= std::mem::size_of::<libc::sockaddr_in>() {
                    let s = &*(addr as *const libc::sockaddr_in);
                    a[..4].copy_from_slice(&s.sin_addr.s_addr.to_ne_bytes());
                    port = u16::from_be(s.sin_port);
                } else if family as c_int == libc::AF_INET6 && len as usize >= std::mem::size_of::<libc::sockaddr_in6>() {
                    let s = &*(addr as *const libc::sockaddr_in6);
                    a = s.sin6_addr.s6_addr;
                    port = u16::from_be(s.sin6_port);
                }
                log.append(rec::CONNECT, &[&stamp().bytes(), &rec::connect(fd, e, family, port, &a)]);
            }
        }
        set_errno(after);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn close(fd: c_int) -> c_int {
        // a vfork child's closes are of its own descriptors, and this memory is its parent's
        // too; getpid is a call in no traced class
        if is_socket(fd) && libc::getpid() as u32 == PID.load(Ordering::Relaxed) {
            mark(fd, false);
            if let Some(n) = on_fd(fd) {
                drop(n.answer_is(0));
                let got = n.is(rec::RECEIVED).filter(|_| n.next(rec::RECEIVED).is_some_and(|owed| owed > 0));
                if let (Some(got), Some(log), Some(_g)) = (got, log(), Guard::enter()) {
                    let e = errno();
                    if all_counted(fd, got) {
                        log.append(rec::CLOSED, &[&stamp().bytes(), &(fd as u64).to_ne_bytes(), &got.to_ne_bytes()]);
                    }
                    set_errno(e);
                }
            }
        }
        real!(close, fn(c_int) -> c_int).unwrap()(fd)
    }

    /// The descriptors from `first` to `last` closed in this process: none is a socket after it.
    fn closed(first: usize, last: usize) {
        let (words, last) = (first / 64..=last.min(MAX_FD - 1) / 64, last.min(MAX_FD - 1));
        let of = |w: usize| (if w == first / 64 { u64::MAX << (first % 64) } else { u64::MAX }) & (if w == last / 64 { u64::MAX >> (63 - last % 64) } else { u64::MAX });
        if first <= last && words.clone().any(|w| SOCKETS[w].load(Ordering::Relaxed) & of(w) != 0) && unsafe { libc::getpid() } as u32 == PID.load(Ordering::Relaxed) {
            words.for_each(|w| {
                SOCKETS[w].fetch_and(!of(w), Ordering::Relaxed);
            });
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn fclose(f: *mut libc::FILE) -> c_int {
        if !f.is_null() {
            let e = errno();
            if let Ok(fd) = usize::try_from(libc::fileno(f)) {
                closed(fd, fd);
            }
            set_errno(e);
        }
        real!(fclose, fn(*mut libc::FILE) -> c_int).unwrap()(f)
    }

    #[no_mangle]
    pub unsafe extern "C" fn close_range(first: c_uint, last: c_uint, flags: c_int) -> c_int {
        let r = match real!(close_range, fn(c_uint, c_uint, c_int) -> c_int) {
            Some(f) => f(first, last, flags),
            // a C library before it (glibc 2.34)
            None => libc::syscall(libc::SYS_close_range, first, last, flags) as c_int,
        };
        // the descriptors stay with CLOEXEC, until an exec
        if r == 0 && flags & libc::CLOSE_RANGE_CLOEXEC as c_int == 0 {
            closed(first as usize, last as usize);
        }
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn closefrom(first: c_int) {
        closed(first.max(0) as usize, usize::MAX);
        match real!(closefrom, fn(c_int)) {
            Some(f) => f(first),
            None => {
                libc::syscall(libc::SYS_close_range, first.max(0), c_uint::MAX, 0);
            }
        }
    }

    /// After a call that made `new` a duplicate of `fd` (or failed, `new` negative): as much a
    /// socket as `fd` is, whatever the number was before.
    fn duplicated(fd: c_int, new: c_int) -> c_int {
        // a vfork child's are its own, as its closes are
        if new >= 0 && new != fd && (is_socket(fd) || is_socket(new)) && unsafe { libc::getpid() } as u32 == PID.load(Ordering::Relaxed) {
            mark(new, is_socket(fd));
            let tls = on_fd(fd).map_or(0, |n| n.tls.load(Ordering::Relaxed));
            [fd, new].into_iter().filter_map(on_fd).for_each(|n| {
                n.set(UNKNOWN);
                n.tls.store(tls, Ordering::Relaxed);
            });
            if let (true, Some(log), Some(_g)) = (is_socket(fd), log(), Guard::enter()) {
                let e = errno();
                log.append(rec::DUPLICATED, &[&stamp().bytes(), &fd.to_ne_bytes(), &new.to_ne_bytes()]);
                set_errno(e);
            }
        }
        new
    }

    #[no_mangle]
    pub unsafe extern "C" fn dup(fd: c_int) -> c_int {
        duplicated(fd, real!(dup, fn(c_int) -> c_int).unwrap()(fd))
    }

    #[no_mangle]
    pub unsafe extern "C" fn dup2(fd: c_int, new: c_int) -> c_int {
        duplicated(fd, real!(dup2, fn(c_int, c_int) -> c_int).unwrap()(fd, new))
    }

    #[no_mangle]
    pub unsafe extern "C" fn dup3(fd: c_int, new: c_int, flags: c_int) -> c_int {
        duplicated(fd, real!(dup3, fn(c_int, c_int, c_int) -> c_int).unwrap()(fd, new, flags))
    }

    /// `r`, what `fcntl`'s `cmd` on `fd` returned: a descriptor from the two that duplicate.
    fn controlled(fd: c_int, cmd: c_int, r: c_int) -> c_int {
        if [libc::F_DUPFD, libc::F_DUPFD_CLOEXEC].contains(&cmd) {
            duplicated(fd, r);
        }
        r
    }

    // variadic in C, its one argument more passed where a third fixed one is on x86-64 and
    // aarch64 Linux: a whole register, whatever the caller put there
    #[no_mangle]
    pub unsafe extern "C" fn fcntl(fd: c_int, cmd: c_int, arg: *mut c_void) -> c_int {
        controlled(fd, cmd, real!(fcntl, fn(c_int, c_int, *mut c_void) -> c_int).unwrap()(fd, cmd, arg))
    }

    /// `fcntl` as a program built for large files calls it (glibc 2.28 and later).
    #[no_mangle]
    pub unsafe extern "C" fn fcntl64(fd: c_int, cmd: c_int, arg: *mut c_void) -> c_int {
        let f = real!(fcntl64, fn(c_int, c_int, *mut c_void) -> c_int).or_else(|| real!(fcntl, fn(c_int, c_int, *mut c_void) -> c_int));
        controlled(fd, cmd, f.unwrap()(fd, cmd, arg))
    }

    #[no_mangle]
    pub unsafe extern "C" fn write(fd: c_int, buf: *const c_void, n: size_t) -> ssize_t {
        let f = real!(write, fn(c_int, *const c_void, size_t) -> ssize_t).unwrap();
        out(fd, buf, || f(fd, buf, n))
    }

    #[no_mangle]
    pub unsafe extern "C" fn send(fd: c_int, buf: *const c_void, n: size_t, flags: c_int) -> ssize_t {
        let f = real!(send, fn(c_int, *const c_void, size_t, c_int) -> ssize_t).unwrap();
        out(fd, buf, || f(fd, buf, n, flags))
    }

    #[no_mangle]
    pub unsafe extern "C" fn sendto(fd: c_int, buf: *const c_void, n: size_t, flags: c_int, addr: *const sockaddr, len: socklen_t) -> ssize_t {
        let f = real!(sendto, fn(c_int, *const c_void, size_t, c_int, *const sockaddr, socklen_t) -> ssize_t).unwrap();
        out(fd, buf, || f(fd, buf, n, flags, addr, len))
    }

    #[no_mangle]
    pub unsafe extern "C" fn writev(fd: c_int, iov: *const iovec, count: c_int) -> ssize_t {
        let f = real!(writev, fn(c_int, *const iovec, c_int) -> ssize_t).unwrap();
        outgoing(fd, || f(fd, iov, count), |r, c| seen_vec(c, iov, count.max(0) as usize, r))
    }

    #[no_mangle]
    pub unsafe extern "C" fn sendmsg(fd: c_int, msg: *const msghdr, flags: c_int) -> ssize_t {
        let f = real!(sendmsg, fn(c_int, *const msghdr, c_int) -> ssize_t).unwrap();
        outgoing(fd, || f(fd, msg, flags), |r, c| seen_vec(c, (*msg).msg_iov, (*msg).msg_iovlen, r))
    }

    #[no_mangle]
    pub unsafe extern "C" fn read(fd: c_int, buf: *mut c_void, n: size_t) -> ssize_t {
        let r = real!(read, fn(c_int, *mut c_void, size_t) -> ssize_t).unwrap()(fd, buf, n);
        inward!(fd, buf, r);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn __read_chk(fd: c_int, buf: *mut c_void, n: size_t, buflen: size_t) -> ssize_t {
        let r = real!(__read_chk, fn(c_int, *mut c_void, size_t, size_t) -> ssize_t).unwrap()(fd, buf, n, buflen);
        inward!(fd, buf, r);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn recv(fd: c_int, buf: *mut c_void, n: size_t, flags: c_int) -> ssize_t {
        let r = real!(recv, fn(c_int, *mut c_void, size_t, c_int) -> ssize_t).unwrap()(fd, buf, n, flags);
        inward!(fd, buf, r, flags);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn __recv_chk(fd: c_int, buf: *mut c_void, n: size_t, buflen: size_t, flags: c_int) -> ssize_t {
        let r = real!(__recv_chk, fn(c_int, *mut c_void, size_t, size_t, c_int) -> ssize_t).unwrap()(fd, buf, n, buflen, flags);
        inward!(fd, buf, r, flags);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn recvfrom(fd: c_int, buf: *mut c_void, n: size_t, flags: c_int, addr: *mut sockaddr, len: *mut socklen_t) -> ssize_t {
        let r = real!(recvfrom, fn(c_int, *mut c_void, size_t, c_int, *mut sockaddr, *mut socklen_t) -> ssize_t).unwrap()(fd, buf, n, flags, addr, len);
        inward!(fd, buf, r, flags);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn __recvfrom_chk(fd: c_int, buf: *mut c_void, n: size_t, buflen: size_t, flags: c_int, addr: *mut sockaddr, len: *mut socklen_t) -> ssize_t {
        let r = real!(__recvfrom_chk, fn(c_int, *mut c_void, size_t, size_t, c_int, *mut sockaddr, *mut socklen_t) -> ssize_t).unwrap()(fd, buf, n, buflen, flags, addr, len);
        inward!(fd, buf, r, flags);
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn readv(fd: c_int, iov: *const iovec, count: c_int) -> ssize_t {
        let r = real!(readv, fn(c_int, *const iovec, c_int) -> ssize_t).unwrap()(fd, iov, count);
        if r > 0 && is_socket(fd) {
            let e = errno();
            match Guard::enter() {
                Some(_g) => seen_vec(Call::on_socket(rec::RECEIVED, fd, None, None), iov, count.max(0) as usize, r as usize),
                None => under(fd),
            }
            set_errno(e);
        }
        r
    }

    #[no_mangle]
    pub unsafe extern "C" fn recvmsg(fd: c_int, msg: *mut msghdr, flags: c_int) -> ssize_t {
        let r = real!(recvmsg, fn(c_int, *mut msghdr, c_int) -> ssize_t).unwrap()(fd, msg, flags);
        if whole(fd, r, flags) && r > 0 && is_socket(fd) && !msg.is_null() {
            let e = errno();
            match Guard::enter() {
                Some(_g) => seen_vec(Call::on_socket(rec::RECEIVED, fd, None, None), (*msg).msg_iov, (*msg).msg_iovlen, r as usize),
                None => under(fd),
            }
            set_errno(e);
        }
        r
    }

    // ------------------------------------------------ a shared libssl

    /// The SSL functions hooked, in the order `ssl_real` numbers them.
    const SSL: [&CStr; 5] = [c"SSL_write", c"SSL_write_ex", c"SSL_read", c"SSL_read_ex", c"SSL_free"];

    /// Another preloaded library's hooks of them, which every call passes through first.
    static OVER: [AtomicPtr<c_void>; 5] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 5];

    /// Find `OVER`, at this library's start: a definition after this one in an object that is
    /// no libssl itself.
    fn ssl_over() {
        for (name, over) in SSL.iter().zip(&OVER) {
            let p = next(name, std::ptr::null());
            if !p.is_null() && elf::pointed_into(&[p as usize], |o| Some(unsafe { o.defines(c"SSL_new") }.is_none())) == Some(true) {
                over.store(p, Ordering::Relaxed);
            }
        }
    }

    /// Where an SSL call goes, the libssl it is in, and whether that is certain.
    struct Real {
        f: *mut c_void,
        of: Option<Object>,
        sure: bool,
    }

    /// The function `SSL[which]` a call on `ssl` from `caller` is for. A process may hold
    /// several libssls (a wheel bundles its own), each its callers' alone, and a connection
    /// given to another's is broken. The connection says whose it is: an `SSL` has its
    /// library's method table within its first four words (OpenSSL 1.0 to 3.5, LibreSSL,
    /// BoringSSL), whoever calls and however: a return address is another object's after a tail
    /// call. Where it does not say (no connection, another library), the caller's own.
    unsafe fn ssl_real(which: usize, ssl: *mut c_void, caller: usize) -> Option<Real> {
        let words = if ssl.is_null() || ssl as usize % 8 != 0 { [0; 4] } else { *(ssl as *const [usize; 4]) };
        let mut r = elf::pointed_into(&words, |o| o.defines(SSL[which]).map(|f| Real { f, of: Some(*o), sure: true }));
        let over = OVER[which].load(Ordering::Relaxed);
        if !over.is_null() {
            return Some(Real { f: over, of: r.and_then(|r| r.of), sure: true });
        }
        if r.is_none() {
            r = elf::for_caller(SSL[which], caller, CALLED.with(Cell::get), ssl_over as *const () as usize).map(|(f, o, sure)| Real { f, of: Some(o), sure });
        }
        r
    }

    /// The descriptor of an SSL connection, -1 when it has none (or its libssl no `SSL_get_fd`).
    unsafe fn ssl_fd(of: &Real, ssl: *mut c_void) -> c_int {
        match of.of.and_then(|o| o.defines(c"SSL_get_fd")) {
            Some(f) => std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> c_int>(f)(ssl),
            None => -1,
        }
    }

    /// An SSL call: held in the guard across the real call, so the ciphertext its socket calls
    /// carry is not looked at and the socket under it is learned; the head recorded after it,
    /// stamped as of its start (a request's) or its end (a response's). One whose library is a
    /// guess is only passed on.
    unsafe fn ssl_call(of: &Real, ssl: *mut c_void, dir: u8, call: impl FnOnce() -> (c_int, *const c_void, usize)) -> c_int {
        let outer = CALLED.with(|c| c.replace(of.f as usize));
        let call = || {
            let r = call();
            CALLED.with(|c| c.set(outer));
            r
        };
        let Some(g) = of.sure.then(Guard::enter).flatten() else { return call().0 };
        UNDER.with(|u| u.set(-1));
        let before = stamp();
        let carried = if log().is_some() && !ssl.is_null() { on_ssl(ssl as u64) } else { None };
        let got = carried.and_then(|n| n.is(rec::RECEIVED));
        let (r, buf, n) = call();
        if r > 0 && log().is_some() {
            let e = errno();
            let data = bytes(buf, n);
            let fd = match UNDER.with(Cell::get) {
                -1 if starts_head(dir, data) || data.starts_with(HTTP2) => ssl_fd(of, ssl),
                fd => fd,
            };
            // no HTTP client reads first: a connection whose slot `ssl_free` gave up reads on
            if dir == rec::RECEIVED && carried.is_some_and(|c| (c.is(rec::SENT), c.is(rec::RECEIVED)) == (Some(0), Some(0))) {
                if let Some(log) = log() {
                    log.append(rec::ENDED, &[&stamp().bytes(), &(ssl as u64).to_ne_bytes(), &rec::READ_ON.to_ne_bytes()]);
                }
            }
            seen(Call { via: rec::VIA_SSL, dir, fd, conn: ssl as u64, at: (dir == rec::SENT).then_some(before), got, carried }, Data::One(data));
            set_errno(e);
        }
        drop(g);
        r
    }

    /// An SSL hook: the exported function adds its return address, which only an instruction
    /// at its first can read, as one argument more and goes on in `$hook`, which returns to the
    /// caller. The registers named are where the calling convention puts that argument.
    macro_rules! ssl_hook {
        ($name:ident => $hook:ident($($a:ident: $t:ty),*), $x86:literal, $arm:literal) => {
            #[no_mangle]
            #[allow(non_snake_case)]
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($($a: $t),*) -> c_int {
                #[cfg(target_arch = "x86_64")]
                std::arch::naked_asm!(concat!("mov ", $x86, ", [rsp]"), "jmp {}", sym $hook);
                #[cfg(target_arch = "aarch64")]
                std::arch::naked_asm!(concat!("mov ", $arm, ", x30"), "b {}", sym $hook);
            }
        };
    }
    ssl_hook!(SSL_write => ssl_write(ssl: *mut c_void, buf: *const c_void, n: c_int), "rcx", "x3");
    ssl_hook!(SSL_write_ex => ssl_write_ex(ssl: *mut c_void, buf: *const c_void, n: size_t, written: *mut size_t), "r8", "x4");
    ssl_hook!(SSL_read => ssl_read(ssl: *mut c_void, buf: *mut c_void, n: c_int), "rcx", "x3");
    ssl_hook!(SSL_read_ex => ssl_read_ex(ssl: *mut c_void, buf: *mut c_void, n: size_t, got: *mut size_t), "r8", "x4");
    ssl_hook!(SSL_free => ssl_free(ssl: *mut c_void), "rsi", "x1");

    // where no loaded object has the function (a caller that tests a weak reference, defined
    // now by this library), the call fails as libssl's own does
    unsafe extern "C" fn ssl_write(ssl: *mut c_void, buf: *const c_void, n: c_int, caller: usize) -> c_int {
        let Some(of) = ssl_real(0, ssl, caller) else { return -1 };
        let f: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int = std::mem::transmute(of.f);
        ssl_call(&of, ssl, rec::SENT, || {
            let r = f(ssl, buf, n);
            (r, buf, r.max(0) as usize)
        })
    }

    unsafe extern "C" fn ssl_write_ex(ssl: *mut c_void, buf: *const c_void, n: size_t, written: *mut size_t, caller: usize) -> c_int {
        let Some(of) = ssl_real(1, ssl, caller) else { return 0 };
        let f: unsafe extern "C" fn(*mut c_void, *const c_void, size_t, *mut size_t) -> c_int = std::mem::transmute(of.f);
        ssl_call(&of, ssl, rec::SENT, || {
            let r = f(ssl, buf, n, written);
            (r, buf, if r > 0 && !written.is_null() { *written } else { 0 })
        })
    }

    unsafe extern "C" fn ssl_read(ssl: *mut c_void, buf: *mut c_void, n: c_int, caller: usize) -> c_int {
        let Some(of) = ssl_real(2, ssl, caller) else { return -1 };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int = std::mem::transmute(of.f);
        ssl_call(&of, ssl, rec::RECEIVED, || {
            let r = f(ssl, buf, n);
            (r, buf, r.max(0) as usize)
        })
    }

    unsafe extern "C" fn ssl_read_ex(ssl: *mut c_void, buf: *mut c_void, n: size_t, got: *mut size_t, caller: usize) -> c_int {
        let Some(of) = ssl_real(3, ssl, caller) else { return 0 };
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, size_t, *mut size_t) -> c_int = std::mem::transmute(of.f);
        ssl_call(&of, ssl, rec::RECEIVED, || {
            let r = f(ssl, buf, n, got);
            (r, buf, if r > 0 && !got.is_null() { *got } else { 0 })
        })
    }

    /// `SSL_free`: the connection's end recorded before the call, after which another's `SSL`
    /// may have the address. One of several references given up is recorded the same: what is
    /// sent on the connection later is only told from what was sent before.
    unsafe extern "C" fn ssl_free(ssl: *mut c_void, caller: usize) {
        let e = errno();
        let real = if ssl.is_null() { None } else { ssl_real(4, ssl, caller) };
        let Some(of) = real else { return };
        if let (true, Some(log), Some(_g)) = (of.sure, log(), Guard::enter()) {
            let at = stamp();
            let owed = ssl_slots(ssl as u64).find(|(a, _)| a.load(Ordering::Acquire) == ssl as u64).and_then(|(_, c)| c.next(rec::RECEIVED)).is_some_and(|n| n > 0);
            let got = ssl_over_now(ssl as u64).filter(|n| !owed || !more_left(ssl_fd(&of, ssl), *n)).unwrap_or(u64::MAX);
            log.append(rec::ENDED, &[&at.bytes(), &(ssl as u64).to_ne_bytes(), &got.to_ne_bytes()]);
        }
        let outer = CALLED.with(|c| c.replace(of.f as usize));
        set_errno(e);
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(of.f)(ssl);
        CALLED.with(|c| c.set(outer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aeiou_interpose::capture::{RECEIVED, SENT};

    fn kept(dir: u8, data: &[u8]) -> (String, bool) {
        let mut out = [0u8; KEPT];
        let (n, cut) = filter_head(dir, data, &mut out);
        assert_eq!(measure_head(dir, data), (n, cut));
        (String::from_utf8(out[..n].to_vec()).unwrap(), cut)
    }

    #[test]
    fn a_request_keeps_its_line_and_the_headers_that_describe_it_and_never_a_secret() {
        let req = b"GET /bucket/a/b.bin?partNumber=2&X-Amz-Credential=AKIA%2F1&X-Amz-S3session-Token=inquery&X-Amz-Signature=abc HTTP/1.1\r\n\
Host: 127.0.0.1:9000\r\n\
Authorization: AWS4-HMAC-SHA256 Credential=AKIA/x, Signature=deadbeef\r\n\
X-Amz-Security-Token: tok\r\n\
x-amz-content-sha256: UNSIGNED-PAYLOAD\r\n\
x-amz-date: 20261103T000000Z\r\n\
X-Amz-Meta-Owner: someone\r\n\
x-amz-s3session-token: express\r\n\
x-amz-sso_bearer_token: bearer\r\n\
x-amz-copy-source: /b/j?X-Amz-S3session-Token=copied\r\n\
x-goog-encryption-key: goog\r\n\
x-ms-copy-source: https://h/k?sig=sas\r\n\
x-amz-server-side-encryption-customer-key: c2VjcmV0\r\n\
x-amz-server-side-encryption-customer-key-MD5: bWQ1\r\n\
Cookie: s=1\r\n\
Range: bytes=0-99\r\n\
\r\nbody";
        assert!(starts_head(SENT, req));
        let (text, cut) = kept(SENT, req);
        assert!(!cut);
        assert_eq!(text, "GET /bucket/a/b.bin?partNumber=2&X-Amz-Credential=REDACTED&X-Amz-S3session-Token=REDACTED&X-Amz-Signature=REDACTED HTTP/1.1\nHost: 127.0.0.1:9000\nx-amz-date: 20261103T000000Z\nx-amz-copy-source: /b/j?X-Amz-S3session-Token=REDACTED\nRange: bytes=0-99\n");
        for secret in ["AKIA", "deadbeef", "tok", "UNSIGNED", "someone", "c2VjcmV0", "bWQ1", "s=1", "abc", "express", "bearer", "copied", "inquery", "goog", "sas"] {
            assert!(!text.contains(secret), "{secret} in {text}");
        }
    }

    /// Python's `http.client`, asked for `http://u:pw@h/k` whole, sends `Host: u:pw@h` (RC6).
    #[test]
    fn a_host_loses_its_user_and_password() {
        assert_eq!(kept(SENT, b"GET /k HTTP/1.1\r\nHost: u:p@w@h:80\r\nRange: bytes=0-9\r\n\r\n").0, "GET /k HTTP/1.1\nHost: h:80\nRange: bytes=0-9\n");
    }

    #[test]
    fn a_response_keeps_its_status_and_the_answer_s_headers() {
        let resp = b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-99/4096\r\nContent-Length: 100\r\nETag: \"e\"\r\nx-amz-request-id: R1\r\nSet-Cookie: k=v\r\nServer: MinIO\r\n\r\n";
        assert!(starts_head(RECEIVED, resp) && !starts_head(SENT, resp));
        assert_eq!(kept(RECEIVED, resp), ("HTTP/1.1 206 Partial Content\nContent-Range: bytes 0-99/4096\nContent-Length: 100\nETag: \"e\"\nx-amz-request-id: R1\n".into(), false));
    }

    #[test]
    fn a_redirect_to_a_presigned_url_keeps_where_and_not_what_signs_it() {
        let resp = b"HTTP/1.1 302 Found\r\nLocation: https://u:pw@cdn.example/x?X-Amz-Expires=60&X-Amz-Credential=AKIAX&X-Amz-Signature=beef\r\nContent-Length: 0\r\n\r\n";
        assert_eq!(kept(RECEIVED, resp).0, "HTTP/1.1 302 Found\nLocation: https://u:REDACTED@cdn.example/x?X-Amz-Expires=60&X-Amz-Credential=REDACTED&X-Amz-Signature=REDACTED\nContent-Length: 0\n");
    }

    #[test]
    fn a_head_says_where_its_message_ends_or_that_it_does_not_say() {
        for (dir, head, body) in [
            (SENT, &b"GET / HTTP/1.1\r\nHost: h\r\n\r\n"[..], Some(0)),
            (SENT, b"PUT /k HTTP/1.1\r\ncontent-length:  12 \r\n\r\n", Some(12)),
            (SENT, b"PUT /k HTTP/1.1\r\nContent-Length: 12\r\nTransfer-Encoding: chunked\r\n\r\n", None),
            (RECEIVED, b"HTTP/1.1 100 Continue\r\n\r\n", Some(0)),
            (RECEIVED, b"HTTP/1.1 204 No Content\r\n\r\n", Some(0)),
            (RECEIVED, b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n", Some(7)),
            (RECEIVED, b"HTTP/1.0 200 OK\r\n\r\n", None),
            (RECEIVED, b"HTTP/1.1 200 OK\r\nContent-Length: 99999999999999999999999\r\n\r\n", None),
            (RECEIVED, b"HTTP/1.1 200 OK\r\nContent-Length: x\r\n\r\n", None),
        ] {
            assert_eq!((head_length(head), body_length(dir, head)), (head.len(), body), "{}", String::from_utf8_lossy(head));
        }
        assert_eq!(head_length(b"HTTP/1.1 200 OK\r\nETag"), 0);
    }

    #[test]
    fn a_request_that_waits_for_an_answer_and_an_answer_another_follows_are_told() {
        assert!(expects(b"PUT /k HTTP/1.1\r\nHost: h\r\nexpect: 100-continue\r\n\r\n"));
        assert!(!expects(b"PUT /k?Expect:1 HTTP/1.1\r\nHost: h\r\n\r\nExpect: in the body\r\n"));
        for (head, more) in [("HTTP/1.1 100 Continue\r\n", true), ("HTTP/1.1 103 Early Hints\r\n", true), ("HTTP/1.1 101 Switching Protocols\r\n", false), ("HTTP/1.1 200 OK\r\n", false), ("HTTP/1.1 ", false)] {
            assert_eq!(informational(head.as_bytes()), more, "{head}");
        }
        assert!(may_go_on(b"") && may_go_on(b"H") && may_go_on(b"HTTP/1.1 20") && !may_go_on(b"h") && !may_go_on(b"HTTP/2"));
    }

    /// A `ClientHello` as the record layer sends it, `name` its server's, none when empty.
    fn hello(name: &str) -> Vec<u8> {
        let two = |n: usize| [(n >> 8) as u8, n as u8];
        let mut ext = vec![0, 10, 0, 2, 0, 29];
        if !name.is_empty() {
            let n = name.len();
            ext = [&ext[..], &[0, 0], &two(n + 5), &two(n + 3), &[0], &two(n), name.as_bytes()].concat();
        }
        let body = [&[3, 3][..], &[7; 32], &[2, 1, 1], &[0, 2, 19, 1], &[1, 0], &two(ext.len()), &ext].concat();
        [&[22, 3, 1][..], &two(body.len() + 4), &[1, 0], &two(body.len()), &body].concat()
    }

    #[test]
    fn a_client_hello_names_its_server_and_a_request_is_told_from_a_handshake_s_end() {
        let h = hello("store.example");
        assert_eq!(client_hello(&h), Some(&b"store.example"[..]));
        assert_eq!(client_hello(&hello("")), Some(&b""[..]));
        // cut anywhere, it reads nothing past its end and makes up no name
        for n in 0..h.len() {
            assert_eq!(client_hello(&h[..n]).unwrap_or(b""), b"", "{n}");
        }
        for no in [&b"\x16\x03\x01\xff\xff\x01\x00\x00\x10"[..], b"\x16\x03\x03\x00\x4a\x02\x00\x00\x46", b"GET / HTTP/1.1\r\n", b""] {
            assert_eq!(client_hello(no), None);
        }
        assert_eq!(tls_record(&[23, 3, 3, 0, 69]), Some((Sent::Finished, 74)));
        assert_eq!([19, 25, 53, 72].map(|n| tls_record(&[23, 3, 3, 0, n]).unwrap().0), [Sent::Other, Sent::Other, Sent::Finished, Sent::Data]);
        assert_eq!(tls_record(&[20, 3, 3, 0, 1]), Some((Sent::Other, 6)));
        assert_eq!(tls_record(&[23, 3, 3, 1, 0]), Some((Sent::Data, 261)));
        assert_eq!(tls_record(b"GET /"), None);
    }

    #[test]
    fn a_head_without_its_end_or_too_long_to_keep_is_cut_and_says_so() {
        let (text, cut) = kept(SENT, b"PUT /b/k HTTP/1.1\r\nHost: h\r\nContent-Le");
        assert!(cut);
        assert_eq!(text, "PUT /b/k HTTP/1.1\nHost: h\n");
        let mut long = b"GET /".to_vec();
        long.extend(vec![b'a'; KEPT]);
        long.extend(b" HTTP/1.1\r\nHost: h\r\n\r\n");
        let (text, cut) = kept(SENT, &long);
        assert!(cut && text.is_empty(), "nothing kept of a line that does not fit");
        // a query without a version, and an empty parameter
        assert_eq!(kept(SENT, b"GET /b?&sig=1\r\n\r\n").0, "GET /b?&sig=REDACTED\n");
        // a target with a space sent raw, whole and cut before its version
        assert_eq!(kept(SENT, b"GET /b/my file?X-Amz-Signature=SECRET&a=b c HTTP/1.1\r\n\r\n").0, "GET /b/my file?X-Amz-Signature=REDACTED&a=b c HTTP/1.1\n");
        assert_eq!(kept(SENT, b"GET /b/my file?a=b c&sig=SECRET").0, "GET /b/my file?a=b c&sig=REDACTED\n");
        assert!(!starts_head(SENT, b"GETX /") && !starts_head(RECEIVED, b"HTTP/2 200"));
        assert!(!named(&[0xff], &KEEP) && named(b" Content-Length ", &KEEP) && !named(b"x-amz-meta-a", &KEEP));
    }
}

//! The records of the capture's library (`libaeiou_capture.so`, phase 2 of brief item 54) in
//! its log: written by the library, read by `aeiou-trace capture`, one definition for both.
//! Every record starts with a stamp: the wall clock (`CLOCK_REALTIME`, read through the vDSO,
//! no system call) in nanoseconds, the process id and the thread id as the process sees them, and
//! the process's number in the log (`Log::number`), in the bits no id reaches.

pub const PROCESS: u16 = 1;
pub const CONNECT: u16 = 2;
pub const HEAD: u16 = 3;
/// An SSL connection given up (`SSL_free`), before its address can be another's (since
/// 2026-12-29). Its payload after the stamp is its address and, since 2027-01-01, the bytes it had
/// received (all ones where not counted), 8 bytes each; or `READ_ON`.
pub const ENDED: u16 = 4;
/// A connected socket's descriptor duplicated (`dup`, `dup2`, `dup3`, `fcntl`; since
/// 2026-12-29). Its payload after the stamp is the descriptor and the new one, 4 bytes each.
pub const DUPLICATED: u16 = 5;
/// A head, as `HEAD`, and where it stood on its connection (`Place`), between the fixed part
/// and the text (since 2026-12-30).
pub const PLACED: u16 = 6;
/// What a connection was sent that the library reads no request of (since 2027-01-01): TLS that
/// no hooked SSL call wrote, or HTTP/2. Its payload after the stamp is the descriptor and what was
/// sent, 4 bytes each, and, of a `HELLO`, the server's name.
pub const TLS: u16 = 7;

/// A socket closed before the last answer on it had all come (since 2027-01-01): its payload
/// after the stamp is the descriptor, 8 bytes, and the bytes received on it, 8 bytes.
pub const CLOSED: u16 = 8;

/// In an `ENDED` record's place of the bytes: the connection an earlier one ended reads on, by a
/// reference of its own (`SSL_up_ref`), so what had come then was not all its program took.
pub const READ_ON: u64 = u64::MAX - 1;

/// What a `TLS` record tells of: the handshake's first message, or the first record of data that
/// is no handshake's end, a request then, or HTTP/2's beginning.
pub const HELLO: u32 = 0;
pub const DATA: u32 = 1;

/// How a process came to have the library: loaded at its start (an `exec`), or a `fork`'s
/// child, which has its parent's mapping.
pub const LOADED: u32 = 0;
pub const FORKED: u32 = 1;

/// A head's way: through a shared libssl (`SSL_write`, `SSL_read`), or libc's calls on a socket.
pub const VIA_SSL: u8 = 1;
pub const VIA_SOCKET: u8 = 2;
pub const SENT: u8 = 0;
pub const RECEIVED: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Stamp {
    pub time_ns: u64,
    pub pid: u32,
    pub tid: u32,
    /// The process's number in the log, `NUMBERS` of them told apart; 0 in a log from before
    /// 2026-12-30, whose processes have only their ids.
    pub process: u32,
}

/// An id's bits: Linux gives none past 4,194,304 (`PID_MAX_LIMIT`).
const ID_BITS: u32 = 22;
const ID: u32 = (1 << ID_BITS) - 1;
/// The numbers a stamp tells apart; past them they come again, beside another id.
pub const NUMBERS: u32 = 1 << (2 * (32 - ID_BITS));

impl Stamp {
    pub fn bytes(&self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.time_ns.to_ne_bytes());
        b[8..12].copy_from_slice(&(self.pid & ID | self.process << ID_BITS).to_ne_bytes());
        b[12..].copy_from_slice(&(self.tid & ID | self.process >> (32 - ID_BITS) << ID_BITS).to_ne_bytes());
        b
    }

    fn of(b: &[u8]) -> Stamp {
        let (p, t) = (u32_of(b, 8), u32_of(b, 12));
        Stamp { time_ns: u64_of(b, 0), pid: p & ID, tid: t & ID, process: p >> ID_BITS | t >> ID_BITS << (32 - ID_BITS) }
    }
}

fn u64_of(b: &[u8], at: usize) -> u64 {
    u64::from_ne_bytes(b[at..at + 8].try_into().unwrap())
}

fn u32_of(b: &[u8], at: usize) -> u32 {
    u32::from_ne_bytes(b[at..at + 4].try_into().unwrap())
}

/// The fixed part of a process record after its stamp: the parent, how, and, for a `fork`'s
/// child, the parent's number.
pub fn process(ppid: u32, how: u32, parent: u32) -> [u8; 8] {
    let how = how | parent % NUMBERS << 8;
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&ppid.to_ne_bytes());
    b[4..].copy_from_slice(&how.to_ne_bytes());
    b
}

/// A connect record after its stamp: the descriptor, the call's error (0, or its errno), the
/// address family, the port, and the address (4 bytes of IPv4 or 16 of IPv6; a Unix socket's
/// path is not kept).
pub fn connect(fd: i32, errno: i32, family: u16, port: u16, addr: &[u8; 16]) -> [u8; 28] {
    let mut b = [0u8; 28];
    b[..4].copy_from_slice(&fd.to_ne_bytes());
    b[4..8].copy_from_slice(&errno.to_ne_bytes());
    b[8..10].copy_from_slice(&family.to_ne_bytes());
    b[10..12].copy_from_slice(&port.to_ne_bytes());
    b[12..].copy_from_slice(addr);
    b
}

/// The fixed part of a head record after its stamp: the descriptor (-1 when an SSL connection
/// has none), the way, the direction, whether the head was cut short, and the connection
/// (the `SSL *`, or the descriptor). The head's kept text follows.
pub fn head(fd: i32, via: u8, dir: u8, truncated: bool, conn: u64) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..4].copy_from_slice(&fd.to_ne_bytes());
    b[4] = via;
    b[5] = dir;
    b[6] = truncated as u8;
    b[8..].copy_from_slice(&conn.to_ne_bytes());
    b
}

/// Where a head stood on its connection, in the bytes the library saw go each way since the
/// connection was made: what of a message's body is still owed is known from it, so a body that
/// looks like a head is told from one.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Place {
    /// The bytes before it, its own way; `None` where they were not counted.
    pub at: Option<u64>,
    /// The bytes that had gone the other way before it.
    pub other: Option<u64>,
    /// The head's length, its blank line's end included; 0 when its end was not seen.
    pub len: u32,
}

impl Place {
    pub fn bytes(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[..8].copy_from_slice(&self.at.unwrap_or(u64::MAX).to_ne_bytes());
        b[8..16].copy_from_slice(&self.other.unwrap_or(u64::MAX).to_ne_bytes());
        b[16..20].copy_from_slice(&self.len.to_ne_bytes());
        b
    }

    fn of(b: &[u8], i: usize) -> Place {
        let n = |at| Some(u64_of(b, at)).filter(|n| *n != u64::MAX);
        Place { at: n(i), other: n(i + 8), len: u32_of(b, i + 16) }
    }
}

/// A record read back.
#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Process { at: Stamp, ppid: u32, how: u32, parent: u32, exe: String },
    Connect { at: Stamp, fd: i32, errno: i32, family: u16, port: u16, addr: [u8; 16] },
    Head { at: Stamp, fd: i32, via: u8, dir: u8, truncated: bool, conn: u64, place: Place, text: String },
    Ended { at: Stamp, conn: u64, received: Option<u64> },
    Closed { at: Stamp, fd: i32, received: u64 },
    Duplicated { at: Stamp, fd: i32, new: i32 },
    Tls { at: Stamp, fd: i32, what: u32, name: String },
    Other { kind: u16 },
}

/// A record's payload decoded; trailing padding (NULs) is dropped from its text.
pub fn decode(kind: u16, p: &[u8]) -> Record {
    let text = |b: &[u8]| {
        let end = b.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
        String::from_utf8_lossy(&b[..end]).into_owned()
    };
    match kind {
        PROCESS if p.len() >= 24 => Record::Process { at: Stamp::of(p), ppid: u32_of(p, 16), how: u32_of(p, 20) & 0xff, parent: u32_of(p, 20) >> 8, exe: text(&p[24..]) },
        CONNECT if p.len() >= 44 => Record::Connect {
            at: Stamp::of(p),
            fd: u32_of(p, 16) as i32,
            errno: u32_of(p, 20) as i32,
            family: u16::from_ne_bytes(p[24..26].try_into().unwrap()),
            port: u16::from_ne_bytes(p[26..28].try_into().unwrap()),
            addr: p[28..44].try_into().unwrap(),
        },
        HEAD if p.len() >= 32 => Record::Head { at: Stamp::of(p), fd: u32_of(p, 16) as i32, via: p[20], dir: p[21], truncated: p[22] != 0, conn: u64_of(p, 24), place: Place::default(), text: text(&p[32..]) },
        PLACED if p.len() >= 56 => Record::Head { at: Stamp::of(p), fd: u32_of(p, 16) as i32, via: p[20], dir: p[21], truncated: p[22] != 0, conn: u64_of(p, 24), place: Place::of(p, 32), text: text(&p[56..]) },
        ENDED if p.len() >= 24 => Record::Ended { at: Stamp::of(p), conn: u64_of(p, 16), received: (p.len() >= 32).then(|| u64_of(p, 24)).filter(|n| *n != u64::MAX) },
        CLOSED if p.len() >= 32 => Record::Closed { at: Stamp::of(p), fd: u64_of(p, 16) as i32, received: u64_of(p, 24) },
        DUPLICATED if p.len() >= 24 => Record::Duplicated { at: Stamp::of(p), fd: u32_of(p, 16) as i32, new: u32_of(p, 20) as i32 },
        TLS if p.len() >= 24 => Record::Tls { at: Stamp::of(p), fd: u32_of(p, 16) as i32, what: u32_of(p, 20), name: text(&p[24..]) },
        k => Record::Other { kind: k },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_record_reads_back_as_written() {
        let at = Stamp { time_ns: 1_700_000_000_123_456_789, pid: 42, tid: 4_194_304 - 1, process: NUMBERS - 2 };
        let mut p = at.bytes().to_vec();
        p.extend(process(1, FORKED, NUMBERS - 1));
        p.extend(b"/usr/bin/curl\0\0\0");
        assert_eq!(decode(PROCESS, &p), Record::Process { at, ppid: 1, how: FORKED, parent: NUMBERS - 1, exe: "/usr/bin/curl".into() });

        let mut addr = [0u8; 16];
        addr[..4].copy_from_slice(&[127, 0, 0, 1]);
        let mut p = at.bytes().to_vec();
        p.extend(connect(5, 115, libc::AF_INET as u16, 9000, &addr));
        assert_eq!(decode(CONNECT, &p), Record::Connect { at, fd: 5, errno: 115, family: libc::AF_INET as u16, port: 9000, addr });

        let mut p = at.bytes().to_vec();
        p.extend(head(-1, VIA_SSL, RECEIVED, true, 0xdead_beef));
        p.extend(b"HTTP/1.1 200 OK\n");
        assert_eq!(decode(HEAD, &p), Record::Head { at, fd: -1, via: VIA_SSL, dir: RECEIVED, truncated: true, conn: 0xdead_beef, place: Place::default(), text: "HTTP/1.1 200 OK\n".into() });

        let place = Place { at: Some(0), other: None, len: 19 };
        let q = [&at.bytes()[..], &head(7, VIA_SOCKET, SENT, false, 7), &place.bytes(), b"GET / HTTP/1.1\n\0"].concat();
        assert_eq!(decode(PLACED, &q), Record::Head { at, fd: 7, via: VIA_SOCKET, dir: SENT, truncated: false, conn: 7, place, text: "GET / HTTP/1.1\n".into() });

        let two = |a: u64, b: u64| [&at.bytes()[..], &a.to_ne_bytes(), &b.to_ne_bytes()].concat();
        assert_eq!(decode(ENDED, &two(7, 0)[..24]), Record::Ended { at, conn: 7, received: None });
        assert_eq!(decode(ENDED, &two(7, 5)), Record::Ended { at, conn: 7, received: Some(5) });
        assert_eq!(decode(ENDED, &two(7, u64::MAX)), Record::Ended { at, conn: 7, received: None });
        assert_eq!(decode(CLOSED, &two(3, 5)), Record::Closed { at, fd: 3, received: 5 });
        assert_eq!(decode(DUPLICATED, &[&at.bytes()[..], &3i32.to_ne_bytes(), &9i32.to_ne_bytes()].concat()), Record::Duplicated { at, fd: 3, new: 9 });
        assert_eq!(decode(TLS, &[&at.bytes()[..], &3i32.to_ne_bytes(), &HELLO.to_ne_bytes(), b"store\0\0\0"].concat()), Record::Tls { at, fd: 3, what: HELLO, name: "store".into() });
        assert_eq!(decode(HEAD, &p[..10]), Record::Other { kind: HEAD });
        assert_eq!(decode(77, &p), Record::Other { kind: 77 });
    }
}

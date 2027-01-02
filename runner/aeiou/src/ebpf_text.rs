//! The eBPF source's records (`syscalls.bin`, `ebpf.rs`) as the strace text every reader of the
//! suite reads (`strace -f -ttt -T -yy`, the capture's line; DESIGN_REVIEW.md §3.96 "Phase 3"):
//! the records put back in time order, each call printed as strace prints it, a whole line when
//! nothing came between its entry and its return and `<unfinished ...>` with `<... resumed>`
//! when something did, its descriptors annotated with their paths (`3</p>`) from the opens,
//! `dup`s, forks, `chdir`s, and `exec`s recorded before it, `+++` lines at each thread's end,
//! and a `--- aeiou: ... lost ---` line where the ring buffer lost records (a line every reader
//! skips). What the parser reads is printed as strace does; what it ignores (a `stat`'s
//! structure, a read's bytes, `execve`'s arguments and environment) as the address strace
//! prints when it cannot read one.
use crate::ebpf::{calls, record::*, Call, MAGIC};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write, Seek};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Records are put back in time order within this many: the ring buffer takes them in the
/// order their CPUs reserved space, which a record stamped a moment earlier on another CPU can
/// lose.
const WINDOW: usize = 1 << 16;
const AT_FDCWD: i64 = -100;

/// One record, decoded.
#[derive(Debug, Clone)]
enum Rec {
    Enter { h: Head, nr: u32, pad: u32, args: [u64; 6], blobs: Vec<(u8, u8, Vec<u8>)> },
    /// Requests of an `io_submit` whose `Enter` follows, the first at `at` in its array.
    Iocbs { h: Head, at: u32, blobs: Vec<(u8, u8, Vec<u8>)> },
    Exit { h: Head, nr: u32, ret: i64, blobs: Vec<(u8, u8, Vec<u8>)> },
    Gap { h: Head, lost: u64, first: u64, last: u64 },
    Gone { h: Head, code: i64 },
    Fork { h: Head, child: u32, thread: bool },
    Sqe { h: Head, ring: u64, req: u64, user_data: u64, flags: u64, fd: i32, opcode: u8, cmd: [u8; CMD_SIZE], blobs: Vec<(u8, u8, Vec<u8>)> },
    Cqe { h: Head, ring: u64, req: u64, user_data: u64, res: i32, cflags: u32 },
    UringCall { h: Head, nr: u32, ret: i64, args: [u64; 6], blobs: Vec<(u8, u8, Vec<u8>)> },
    Fault { h: Head, address: u64, vm_start: u64, pgoff: u64, ino: u64, dev: u32, flags: u32, ret: u32, end: u64 },
    AioIssue { h: Head, req: u64 },
    AioDone { h: Head, req: u64, ctx: u64, data: u64, res: i64 },
    PaioEnter { h: Head, func: u32, args: [u64; 6], blobs: Vec<(u8, u8, Vec<u8>)> },
    PaioExit { h: Head, func: u32, ret: i64 },
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn head_of(b: &[u8]) -> Head {
    Head { kind: u16_at(b, 0), len: u16_at(b, 2), cpu: u32_at(b, 4), ts: u64_at(b, 8), pid: u32_at(b, 16), tid: u32_at(b, 20) }
}

fn blobs_of(b: &[u8], mut at: usize) -> Result<Vec<(u8, u8, Vec<u8>)>> {
    let mut out = Vec::new();
    while at + 8 <= b.len() {
        let (arg, what, len) = (b[at], b[at + 1], u16_at(b, at + 2) as usize);
        let data = b.get(at + 8..at + 8 + len).ok_or_else(|| anyhow!("a blob past its record's end"))?;
        out.push((arg, what, data.to_vec()));
        at += 8 + ((len + 7) & !7);
    }
    Ok(out)
}

/// One record of `syscalls.bin`, its whole bytes.
fn decode(b: &[u8]) -> Result<Rec> {
    let h = head_of(b);
    let fixed = match h.kind {
        ENTER | PAIO_ENTER | IOCBS => std::mem::size_of::<Enter>(),
        EXIT | GONE | FORK | PAIO_EXIT => std::mem::size_of::<Exit>(),
        GAP => std::mem::size_of::<Gap>(),
        URING_SQE => std::mem::size_of::<Sqe>(),
        URING_CQE => std::mem::size_of::<Cqe>(),
        URING_CALL => std::mem::size_of::<UringCall>(),
        FAULT => std::mem::size_of::<Fault>(),
        AIO_DONE | AIO_ISSUE => std::mem::size_of::<AioRec>(),
        _ => 0,
    };
    if b.len() < fixed {
        bail!("a record of kind {} of {} bytes, shorter than its {fixed}", h.kind, b.len());
    }
    Ok(match h.kind {
        ENTER => {
            let mut args = [0u64; 6];
            for (i, a) in args.iter_mut().enumerate() {
                *a = u64_at(b, 32 + 8 * i);
            }
            Rec::Enter { h, nr: u32_at(b, 24), pad: u32_at(b, 28), args, blobs: blobs_of(b, std::mem::size_of::<Enter>())? }
        }
        IOCBS => Rec::Iocbs { h, at: u32_at(b, 28), blobs: blobs_of(b, std::mem::size_of::<Enter>())? },
        EXIT => Rec::Exit { h, nr: u32_at(b, 24), ret: u64_at(b, 32) as i64, blobs: blobs_of(b, std::mem::size_of::<Exit>())? },
        PAIO_ENTER => {
            let mut args = [0u64; 6];
            for (i, a) in args.iter_mut().enumerate() {
                *a = u64_at(b, 32 + 8 * i);
            }
            Rec::PaioEnter { h, func: u32_at(b, 24), args, blobs: blobs_of(b, std::mem::size_of::<Enter>())? }
        }
        PAIO_EXIT => Rec::PaioExit { h, func: u32_at(b, 24), ret: u64_at(b, 32) as i64 },
        GAP => Rec::Gap { h, lost: u64_at(b, 24), first: u64_at(b, 32), last: u64_at(b, 40) },
        GONE => Rec::Gone { h, code: u64_at(b, 32) as i64 },
        FORK => Rec::Fork { h, child: u32_at(b, 24), thread: u32_at(b, 28) == 1 },
        URING_SQE => Rec::Sqe {
            h,
            ring: u64_at(b, 24),
            req: u64_at(b, 32),
            user_data: u64_at(b, 40),
            flags: u64_at(b, 48),
            fd: u32_at(b, 56) as i32,
            opcode: b[60],
            cmd: b[64..64 + CMD_SIZE].try_into().unwrap(),
            blobs: blobs_of(b, std::mem::size_of::<Sqe>())?,
        },
        URING_CALL => {
            let mut args = [0u64; 6];
            for (i, a) in args.iter_mut().enumerate() {
                *a = u64_at(b, 40 + 8 * i);
            }
            Rec::UringCall { h, nr: u32_at(b, 24), ret: u64_at(b, 32) as i64, args, blobs: blobs_of(b, std::mem::size_of::<UringCall>())? }
        }
        FAULT => Rec::Fault { h, address: u64_at(b, 24), vm_start: u64_at(b, 32), pgoff: u64_at(b, 40), ino: u64_at(b, 48), dev: u32_at(b, 56), flags: u32_at(b, 60), ret: u32_at(b, 64), end: u64_at(b, 72) },
        AIO_ISSUE => Rec::AioIssue { h, req: u64_at(b, 24) },
        AIO_DONE => Rec::AioDone { h, req: u64_at(b, 24), ctx: u64_at(b, 32), data: u64_at(b, 40), res: u64_at(b, 48) as i64 },
        URING_CQE => Rec::Cqe { h, ring: u64_at(b, 24), req: u64_at(b, 32), user_data: u64_at(b, 40), res: u32_at(b, 48) as i32, cflags: u32_at(b, 52) },
        k => bail!("a record of kind {k}"),
    })
}

/// The quiet time between two faults of a thread past which the second begins another run
/// (`aeiou-trace capture --fault-gap`), when the header gives none.
pub const DEFAULT_FAULT_GAP_NS: u64 = 1_000_000;

/// Why a first touch of a page may not have faulted, in the trace's line saying so: the
/// capture's `fault-around` check waived (the header's `faults.first_touch` false), or passed at
/// the capture's start and failed at its end, taken again before the setting was put back
/// (capture.rs; found in CI 2026-11-05, a capture as root ending under another).
pub const FAULT_AROUND_WAIVED: &str = "the capture's fault-around check was waived";
pub const FAULT_AROUND_CHANGED: &str = "the capture's fault-around check passed at its start and failed at its end: the host's fault-around changed during the capture";

impl Rec {
    fn head(&self) -> &Head {
        match self {
            Rec::Enter { h, .. } | Rec::Iocbs { h, .. } | Rec::Exit { h, .. } | Rec::Gap { h, .. } | Rec::Gone { h, .. } | Rec::Fork { h, .. } | Rec::Sqe { h, .. } | Rec::Cqe { h, .. } | Rec::UringCall { h, .. } | Rec::Fault { h, .. } | Rec::AioIssue { h, .. } | Rec::AioDone { h, .. } | Rec::PaioEnter { h, .. } | Rec::PaioExit { h, .. } => h,
        }
    }
}

/// A descriptor: the path it names, or its kind (`PIPE`; `None` for what the trace does not
/// show), and whether an `exec` closes it.
#[derive(Debug, Clone)]
struct Fd {
    path: Option<String>,
    cloexec: bool,
    /// The `io_uring` ring it is (`Text::rings`' key), carried by a `dup` and a fork as the
    /// kernel's descriptor is, so a number means the ring its own process has there.
    ring: Option<u64>,
    /// Its name was removed, or another file renamed over it: a rename of the name is not its.
    gone: bool,
}

/// A registered file: the descriptor it was registered from (none for a file opened into its
/// slot) and its path.
type Slot = (Option<i64>, Option<String>);

/// A slot with requests in flight that change it: until the last is over, only their own chain
/// knows what is there, and nobody once anything else changed it (`lost`).
#[derive(Debug, Default)]
struct Flight {
    chain: u64,
    /// Each request (`Req::seq`) in its order, what the slot holds once it is done (none: empty, or
    /// not known), and whether it is over as far as the trace can tell (`Req::prompt`).
    todo: Vec<(u64, Option<Slot>, bool)>,
    /// What the slot holds by those that are over.
    held: Option<Slot>,
    lost: bool,
}

/// An `io_uring` ring (`io_uring_setup`'s, by its `io_ring_ctx`'s address): its descriptor,
/// and its registered files by index.
#[derive(Debug, Default)]
struct Ring {
    fd: Option<i64>,
    fixed: HashMap<u32, Slot>,
    /// Those of them in flight, in `fixed` once they no longer are.
    flight: HashMap<u32, Flight>,
    /// Its files may have been unregistered, by an index that several rings could have: a ring not
    /// known that registers files after it may be this one.
    emptied: bool,
    /// The threads that may have registered its descriptor (`IORING_REGISTER_RING_FDS`, made while
    /// they had it open): theirs by its index even once the descriptor is closed.
    by: HashSet<u32>,
}

impl Ring {
    /// `n` slots from `from` are of no known file.
    fn drop_slots(&mut self, from: u64, n: u64) {
        let of = from..from.saturating_add(n);
        if n == 1 {
            self.fixed.remove(&(from as u32));
        } else {
            self.fixed.retain(|k, _| !of.contains(&(*k as u64)));
        }
        self.flight.retain(|k, f| !(of.contains(&(*k as u64)) && f.over()));
        self.flight.iter_mut().filter(|(k, _)| of.contains(&(**k as u64))).for_each(|(_, f)| f.lost = true);
    }

    /// Slot `k` is `slot` from here on, unless a request in flight may change it.
    fn put(&mut self, k: u32, slot: Slot) {
        self.drop_slots(k as u64, 1);
        if !self.flight.contains_key(&k) {
            self.fixed.insert(k, slot);
        }
    }

    /// What a request of `chain` finds in slot `k`.
    fn at(&self, k: u32, chain: u64) -> Option<&Slot> {
        match self.flight.get(&k) {
            Some(f) if f.lost || f.chain != chain => None,
            Some(f) => f.todo.last().and_then(|t| t.1.as_ref()),
            None => self.fixed.get(&k),
        }
    }

    /// The request `seq` of `chain` is to leave `slot` in slot `k`.
    fn enter(&mut self, k: u32, chain: u64, seq: u64, slot: Option<Slot>) {
        if self.flight.get(&k).is_some_and(Flight::over) {
            self.flight.remove(&k);
        }
        let held = self.fixed.remove(&k);
        let f = self.flight.entry(k).or_insert_with(|| Flight { chain, held, ..Flight::default() });
        f.lost |= f.chain != chain;
        f.todo.push((seq, slot, false));
    }

    /// The request `seq` is over: whether it did what it was to do to slot `k`, none for not known.
    fn leave(&mut self, k: u32, seq: u64, did: Option<bool>) {
        let Some(f) = self.flight.get_mut(&k) else { return };
        let Some(i) = f.todo.iter().position(|t| t.0 == seq) else { return };
        let slot = f.todo.remove(i).1;
        f.lost |= did.is_none();
        if did == Some(true) {
            f.held = slot;
        }
        if f.todo.is_empty() {
            let f = self.flight.remove(&k).unwrap();
            if let Some(s) = f.held.filter(|_| !f.lost) {
                self.fixed.insert(k, s);
            }
        }
    }
}

impl Flight {
    /// Nothing is in flight but what is over: the slot is empty, or of no known file.
    fn over(&self) -> bool {
        self.todo.iter().all(|t| t.2)
    }
}

/// An `io_uring` request in flight: the number its records carry, the thread that submitted it,
/// its opcode, the application's own number for it, whether it asked for no completion where it
/// succeeds (`IOSQE_CQE_SKIP_SUCCESS`), and what its completion changes (an open's path, flags, and slot; a close's).
struct Req {
    id: u64,
    tid: u32,
    ring: u64,
    opcode: u8,
    user_data: u64,
    skips: bool,
    /// Its place among all requests, and its chain (`IOSQE_IO_LINK`), a number of its own for a
    /// request in none; whether it is linked hard, going on where one before it fails.
    seq: u64,
    chain: u64,
    hard: bool,
    /// One before it in its chain asked for no completion and failed: it was not done, unsaid.
    cut: bool,
    /// A read or a write of a file that asked for no completion: the bytes, or none for a vectored
    /// one, whose lengths are not copied.
    asks: Option<Option<u64>>,
    /// A read or a write of a registered file the trace cannot name.
    nameless: bool,
    /// The registered file a read or a write is of, and whether one before it in its chain is yet to
    /// end, or it was given to a worker or is after a drain (`late`): the kernel looks the file up
    /// only once it is issued.
    file: Option<u32>,
    waits: bool,
    late: bool,
    /// A close of a slot, or a FILES_UPDATE: done once it is issued, its completion recorded after.
    prompt: bool,
    /// It is one of several in its chain.
    linked: bool,
    /// The slots it changes, by ring.
    slots: Vec<(u64, u32)>,
    open: Option<(Option<String>, u64, u32)>,
    close: Option<(i64, u32)>,
}
/// A libaio request in flight (`aios`, by the kernel's request): the number its records carry
/// and the thread that submitted it; `quiet` for one `io_submit`'s line leaves out (vectored, or
/// past the requests the probe copied), so its completion is written as nothing.
struct AioReq {
    id: u64,
    tid: u32,
    quiet: bool,
}

/// A libaio completion posted before the `io_submit` that took its request returned (a buffered
/// request completes inside the call), held until that call's line and its requests' are
/// written.
struct Held {
    ts: u64,
    ctx: u64,
    data: u64,
    res: i64,
}

/// A POSIX AIO request in flight (`paio_reqs`, by its process and `struct aiocb`'s address,
/// which POSIX forbids reusing until the request is done): the number its records carry, the
/// thread that issued it and when (its order), what the helper's call that serves it names (a
/// read 0, a write 1, an fsync 2, an fdatasync 3; the descriptor, buffer, length, and offset),
/// the helper serving it now, and whether it was served; `retry` once a call serving it was
/// interrupted (`EINTR`) or refused its offset (`ESPIPE`: glibc reads or writes a pipe or socket
/// at none), so the next may be another.
struct PaioReq {
    id: u64,
    seq: u64,
    kind: u8,
    fd: i64,
    buf: u64,
    len: u64,
    off: i64,
    serving: Option<u32>,
    served: bool,
    retry: bool,
}

/// A POSIX AIO function between its entry and its return, by thread: the function, its entry's
/// time, arguments, and structures.
struct PaioCall {
    func: u32,
    ts: u64,
    args: [u64; 6],
    blobs: Vec<(u8, u8, Vec<u8>)>,
}

/// What a descriptor that names no file is printed as, its kind as the kernel names it and not
/// which (`-yy` prints its inode, `pipe:[7]`): with nothing there a reader takes the number for
/// the file it last named.
const PIPE: &str = "pipe:[?]";
const SOCKET: &str = "socket:[?]";
const ANON_INODE: &str = "anon_inode:[?]";

type Files = Rc<RefCell<HashMap<i64, Fd>>>;
type Cwd = Rc<RefCell<String>>;
type Maps = Rc<RefCell<Mappings>>;

#[derive(Debug, Clone)]
struct Task {
    files: Files,
    cwd: Cwd,
    /// The process's mappings of files (shared by its threads, copied at a fork).
    maps: Maps,
}

fn new_maps() -> Maps {
    Rc::new(RefCell::new(Mappings::default()))
}

/// A process's mappings of files, from its `mmap`s, `munmap`s, and `mremap`s, as the kernel
/// keeps them: by start, each its end, the file's path, and the file offset at its start. A
/// fault's file is the mapping its address is in (the probe has no path, and the descriptor the
/// `mmap` named may be closed or reused by then).
#[derive(Debug, Clone, Default)]
struct Mappings(std::collections::BTreeMap<u64, (u64, String, u64)>);

impl Mappings {
    /// `[start, start + len)` mapped to `path` from `off`, over whatever was there (`MAP_FIXED`).
    fn map(&mut self, start: u64, len: u64, path: Option<String>, off: u64) {
        self.unmap(start, len);
        if let Some(p) = path {
            self.0.insert(start, (start.saturating_add(len), p, off));
        }
    }

    /// `[start, start + len)` no longer mapped: the mappings over it cut, those across its ends kept in part.
    fn unmap(&mut self, start: u64, len: u64) {
        let end = start.saturating_add(len);
        let hit: Vec<u64> = self.0.range(..end).filter(|(_, (e, _, _))| *e > start).map(|(k, _)| *k).collect();
        for k in hit {
            let (e, p, off) = self.0.remove(&k).unwrap();
            if k < start {
                self.0.insert(k, (start, p.clone(), off));
            }
            if e > end {
                self.0.insert(end, (e, p, off + (end - k)));
            }
        }
    }

    /// The mapping `addr` is in: its path, and the file offset `addr` maps.
    fn at(&self, addr: u64) -> Option<(&str, u64)> {
        let (k, (e, p, off)) = self.0.range(..=addr).next_back()?;
        (*e > addr).then(|| (p.as_str(), off + (addr - k)))
    }

    /// `mremap`: `[old, old + old_len)` moved to `new` and made `new_len` long.
    fn remap(&mut self, old: u64, old_len: u64, new: u64, new_len: u64) {
        let Some((p, off)) = self.at(old).map(|(p, o)| (p.to_string(), o)) else { return };
        self.unmap(old, old_len);
        self.map(new, new_len, Some(p), off);
    }
}

/// A thread's faults on one file, of one kind, one after another at one stride, no quieter
/// between than the capture's `--fault-gap`: one `aeiou_fault` record (DESIGN_REVIEW.md §3.98
/// "Phase 4 step 2").
#[derive(Debug, Clone)]
struct FaultRun {
    path: String,
    /// The file's inode and device: a path renamed over while mapped is another file.
    ino: u64,
    dev: u32,
    write: bool,
    in_call: bool,
    addr: u64,
    first: u64,
    last: u64,
    stride: i64,
    count: u64,
    major: u64,
    start: u64,
    end: u64,
    busy: u64,
    gap_max: u64,
}

/// A call between its entry and its return.
struct Pending {
    nr: u32,
    ts: u64,
    args: [u64; 6],
    blobs: Vec<(u8, u8, Vec<u8>)>,
    /// Printed and cut short (`<unfinished ...>`).
    unfinished: bool,
    /// The POSIX AIO request this call serves (a glibc helper's), by its key in `paio_reqs`.
    serves: Option<(u32, u64)>,
    silent: bool,
    /// Its descriptor had no name at the entry (`unnamed`): whether only a file takes the call.
    unnamed: Option<bool>,
    /// The entry's text, `TID TIME NAME(ARGS`, a string the probe could not read yet a
    /// placeholder (`hole`) filled when the line is written.
    line: String,
}

/// The records of POSIX AIO (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"), as the header lists them.
pub const PAIO_RECORDS: [&str; 9] = ["aeiou_aio_read", "aeiou_aio_write", "aeiou_aio_fsync", "aeiou_lio_listio", "aeiou_aio_serve", "aeiou_aio_suspend", "aeiou_aio_return", "aeiou_aio_cancel", "aeiou_aio_refused"];

/// The descriptor a call moves data through, and whether only a file (or a block device) takes the
/// call: a pipe or a socket refuses an offset and has no directory entries.
fn moves_data(name: &str, a: &[u64; 6]) -> Option<(u64, bool)> {
    match name {
        "read" | "readv" | "write" | "writev" => Some((a[0], false)),
        "mmap" if a[3] & libc::MAP_ANONYMOUS as u64 == 0 => Some((a[4], false)),
        "lseek" | "pread64" | "pwrite64" | "preadv" | "pwritev" | "getdents" | "getdents64" | "copy_file_range" => Some((a[0], true)),
        // an offset of -1 is the descriptor's own, which a pipe takes
        "preadv2" | "pwritev2" => Some((a[0], a[3] != u64::MAX)),
        "sendfile" => Some((a[1], true)),
        _ => None,
    }
}

fn unnamed_fd(task: &Task, raw: u64) -> bool {
    let fd = raw as i32 as i64;
    fd >= 0 && task.files.borrow().get(&fd).is_none_or(|f| f.path.is_none())
}

/// Where a string argument the entry could not read goes in its line, until the return reads it.
fn hole(arg: usize) -> String {
    format!("\u{0}{arg}\u{0}")
}

/// A line's placeholders filled with the strings as they are now.
fn fill(line: &str, args: &[u64; 6], blobs: &[(u8, u8, Vec<u8>)]) -> String {
    if !line.contains('\u{0}') {
        return line.to_string();
    }
    let mut out = line.to_string();
    for i in 0..6 {
        let h = hole(i);
        if out.contains(&h) {
            out = out.replace(&h, &string(i as u8, args[i], blobs));
        }
    }
    out
}

/// What a conversion did, for `capture.json`.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub records: u64,
    pub calls: u64,
    /// The losses' windows: CPU, records lost, first and last on the monotonic clock.
    pub windows: Vec<(u32, u64, u64, u64)>,
    /// Paths the probe could read neither at the call nor at its return, of calls the kernel did
    /// not fail for it (`EFAULT`).
    pub paths_not_copied: u64,
    /// Opens through a symbolic link changed between the open and the conversion, which has the
    /// link's name for them (`Text::opened`).
    pub links_changed_since_opened: u64,
    pub exits_without_entry: u64,
    pub entries_without_exit: u64,
    pub descriptors_unresolved: u64,
    pub vectored_aio_left_out: u64,
    /// Elements of the calls' arrays the kernel took and the probe did not copy: past what it
    /// copies, or unreadable to it.
    pub array_elements_not_copied: u64,
    /// The end of `syscalls.bin` past its last whole record.
    pub bytes_not_read: u64,
    pub uring_requests: u64,
    pub uring_completions_unmatched: u64,
    pub uring_in_flight_at_end: u64,
    /// Reads, writes, and syncs whose completion was not recorded (the kernel gave the request's
    /// address to another), or was told by a `user_data` several in flight had.
    pub uring_completions_lost: u64,
    /// Reads and writes of files that asked for no completion and posted none, the bytes they asked
    /// for, and those of them that are vectored, whose lengths are not copied.
    pub uring_skipped: u64,
    pub uring_skipped_bytes: u64,
    pub uring_skipped_vectored: u64,
    /// Registrations of files with a ring named by its registered index, the calling thread having
    /// several rings (or none known).
    pub uring_registrations_unknown: u64,
    /// Requests that moved data on a registered file the trace cannot name: put in its slot by a
    /// registration of a ring not known, or by a request (`IORING_OP_FILES_UPDATE`) whose
    /// descriptors are not recorded.
    pub uring_files_unknown: u64,
    /// Calls that moved data on a descriptor the trace has no name for, most often one received
    /// over a socket: those only a file takes, and those a pipe or a socket does.
    pub files_unnamed: u64,
    pub calls_unnamed: u64,
    /// Maps of such a descriptor: shared memory, most often (a DataLoader's batches).
    pub maps_unnamed: u64,
    /// Faults on mappings: in all, those that read the disk, the records they were written as,
    /// those on no mapping of a file the trace showed (the program's own, mapped at its `exec`),
    /// those that failed (`SIGBUS`, `SIGSEGV`), and attempts retried and summed with their retry.
    pub faults: u64,
    pub faults_major: u64,
    pub fault_records: u64,
    pub faults_unresolved: u64,
    pub faults_failed: u64,
    pub faults_retried: u64,
    /// libaio's requests written with their completions to come (`aeiou_aio_issue`), the
    /// completions that matched no request, those posted before their `io_submit` returned, and
    /// the requests still in flight at the end.
    pub aio_requests: u64,
    pub aio_completions_unmatched: u64,
    pub aio_completed_in_submit: u64,
    pub aio_in_flight_at_end: u64,
    /// Requests whose completion was not recorded: the kernel, which frees a request once it has
    /// completed, gave its address to another, or every process had ended (which waits for them).
    pub aio_completions_lost: u64,
    /// POSIX AIO's requests (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"): written, served by a
    /// helper's call, served by one that would have served another too (the earlier issued
    /// taken), refused at once, canceled, done with no `aio_return` (their `aiocb` issued again,
    /// or the end), and not served by the end; and the C libraries the command's processes
    /// mapped that the probes were not on.
    pub posix_aio_requests: u64,
    pub posix_aio_served: u64,
    pub posix_aio_ambiguous: u64,
    pub posix_aio_refused: u64,
    pub posix_aio_canceled: u64,
    pub posix_aio_never_collected: u64,
    pub posix_aio_in_flight_at_end: u64,
    pub posix_aio_libraries_not_traced: Vec<String>,
    /// Why the conversion did not finish (a full disk), the rest then not its counts.
    pub error: Option<String>,
}

impl Stats {
    pub fn json(&self) -> Value {
        let mut v = json!({
            "records": self.records,
            "calls": self.calls,
            "paths_not_copied": self.paths_not_copied,
            "links_changed_since_opened": self.links_changed_since_opened,
            "exits_without_entry": self.exits_without_entry,
            "entries_without_exit": self.entries_without_exit,
            "descriptors_unresolved": self.descriptors_unresolved,
            "vectored_aio_left_out": self.vectored_aio_left_out,
            "array_elements_not_copied": self.array_elements_not_copied,
            "bytes_not_read": self.bytes_not_read,
            "uring_requests": self.uring_requests,
            "uring_completions_unmatched": self.uring_completions_unmatched,
            "uring_in_flight_at_end": self.uring_in_flight_at_end,
            "uring_completions_lost": self.uring_completions_lost,
            "uring_skipped": self.uring_skipped,
            "uring_skipped_bytes": self.uring_skipped_bytes,
            "uring_skipped_vectored": self.uring_skipped_vectored,
            "uring_registrations_unknown": self.uring_registrations_unknown,
            "uring_files_unknown": self.uring_files_unknown,
            "files_unnamed": self.files_unnamed,
            "calls_unnamed": self.calls_unnamed,
            "faults": self.faults,
            "faults_major": self.faults_major,
            "fault_records": self.fault_records,
            "faults_unresolved": self.faults_unresolved,
            "faults_failed": self.faults_failed,
            "faults_retried": self.faults_retried,
            "aio_requests": self.aio_requests,
            "aio_completions_unmatched": self.aio_completions_unmatched,
            "aio_completed_in_submit": self.aio_completed_in_submit,
            "aio_in_flight_at_end": self.aio_in_flight_at_end,
            "aio_completions_lost": self.aio_completions_lost,
            "posix_aio_requests": self.posix_aio_requests,
            "posix_aio_served": self.posix_aio_served,
            "posix_aio_ambiguous": self.posix_aio_ambiguous,
            "posix_aio_refused": self.posix_aio_refused,
            "posix_aio_canceled": self.posix_aio_canceled,
            "posix_aio_never_collected": self.posix_aio_never_collected,
            "posix_aio_in_flight_at_end": self.posix_aio_in_flight_at_end,
            "posix_aio_libraries_not_traced": self.posix_aio_libraries_not_traced,
            "error": self.error,
        });
        // json! takes no more keys at once
        v["maps_unnamed"] = json!(self.maps_unnamed);
        v
    }
}

/// `syscalls.bin`'s header line: the architecture, the clocks' offset at the start, the
/// process the capture started, its working directory, and the descriptors it inherited.
pub fn header(bin: &Path) -> Result<Value> {
    let mut r = BufReader::new(std::fs::File::open(bin).with_context(|| bin.display().to_string())?);
    read_header(&mut r, bin)
}

fn read_header(r: &mut impl BufRead, bin: &Path) -> Result<Value> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).with_context(|| format!("{}: shorter than its header", bin.display()))?;
    if &magic != MAGIC {
        bail!("{}: not the eBPF source's records (it begins {:?}, not {:?})", bin.display(), String::from_utf8_lossy(&magic), String::from_utf8_lossy(MAGIC));
    }
    let mut line = String::new();
    r.read_line(&mut line)?;
    serde_json::from_str(&line).with_context(|| format!("{}: its header line", bin.display()))
}

/// `bin` (`syscalls.bin`) converted to `out` (`trace.txt`); `first_touch_why`, where faults are
/// traced, why a first touch may not have faulted, in place of the header's
/// (`FAULT_AROUND_CHANGED`, which the header, written at the start, cannot know).
///
/// Read again where a link the trace changed had been followed before that as it is now: its
/// change time, by a file server's clock or the kernel's coarse one, said it was the same; or
/// where one the trace made leads elsewhere now, something outside the trace having moved it.
pub fn convert(bin: &Path, out: &Path, first_touch_why: Option<&str>) -> Result<Stats> {
    let (mut changed, mut outside) = (BTreeMap::new(), BTreeMap::new());
    loop {
        let (stats, more, moved) = convert_with(bin, out, first_touch_why, &changed, &outside)?;
        if more.is_empty() && moved.is_empty() {
            return Ok(stats);
        }
        changed.extend(more);
        outside.extend(moved);
    }
}

/// `convert`, told when the trace last `changed` each link that it must not follow before; and
/// the links it followed all the same, and when the trace then changed them; and those moved
/// from `outside` the trace, and the ones it found so (`Text::moved_outside`).
fn convert_with(bin: &Path, out: &Path, first_touch_why: Option<&str>, changed: &BTreeMap<String, u64>, outside: &BTreeMap<String, Outside>) -> Result<(Stats, BTreeMap<String, u64>, BTreeMap<String, Outside>)> {
    let mut r = BufReader::with_capacity(8 << 20, std::fs::File::open(bin).with_context(|| bin.display().to_string())?);
    let hdr = read_header(&mut r, bin)?;
    if hdr["arch"].as_str() != Some(crate::ebpf::ARCH) {
        bail!("{}: recorded on {}, and this aeiou-trace reads {} records (convert it on a host of its architecture)", bin.display(), hdr["arch"], crate::ebpf::ARCH);
    }
    let w = BufWriter::with_capacity(8 << 20, std::fs::File::create(out).with_context(|| out.display().to_string())?);
    let mut t = Text::new(&hdr, w);
    if let Some(why) = first_touch_why {
        t.first_touch_unseen = Some(why.to_string());
    }
    t.changed = changed.clone();
    t.outside = outside.clone();
    let mut heap: BinaryHeap<Reverse<(u64, u64, Vec<u8>)>> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut read = 0u64;
    // a record cut short ends a file whose writer was killed or had no room: what is before it is
    // whole, and what is left is counted
    let whole = |r: std::io::Result<()>| match r {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    };
    let first = r.stream_position()?;
    let records = std::fs::metadata(bin)?.len() - first;
    t.bin = bin.to_path_buf();
    t.read_to = first;
    loop {
        let mut head = [0u8; 24];
        if !whole(r.read_exact(&mut head))? {
            break;
        }
        let h = head_of(&head);
        if (h.len as usize) < 24 {
            bail!("{}: a record of {} bytes, after {} records", bin.display(), h.len, seq);
        }
        let mut b = head.to_vec();
        b.resize(h.len as usize, 0);
        if !whole(r.read_exact(&mut b[24..]))? {
            break;
        }
        read += b.len() as u64;
        t.read_to = first + read;
        t.taken(&h, &b)?;
        let ts = if h.kind == GAP { u64_at(&b, 32) } else { h.ts };
        heap.push(Reverse((ts, seq, b)));
        seq += 1;
        if heap.len() > WINDOW {
            let Reverse((_, _, b)) = heap.pop().unwrap();
            t.record(decode(&b)?)?;
        }
    }
    while let Some(Reverse((_, _, b))) = heap.pop() {
        t.record(decode(&b)?)?;
    }
    t.end()?;
    t.stats.bytes_not_read = records.saturating_sub(read);
    let moved = t.moved_outside();
    crate::saved::finish(t.w).with_context(|| out.display().to_string())?;
    t.followed.retain(|_, at| *at > 0);
    Ok((t.stats, t.followed, moved))
}

/// The names at `at` and below it.
fn names_below<V>(m: &BTreeMap<String, V>, at: &str) -> Vec<String> {
    let mut v: Vec<String> = m.get_key_value(at).map(|(k, _)| k.clone()).into_iter().collect();
    // '0' comes after '/'
    v.extend(m.range(format!("{at}/")..format!("{at}0")).map(|(k, _)| k.clone()));
    v
}

/// A link the trace made that something else moved after: when the trace last changed it, when
/// it was changed by its change time (both a record's time), and what it holds now.
type Outside = (u64, i128, String);

/// How early the kernel may stamp a change, in ns: its coarse clock's longest tick.
const TICK: i128 = 10_000_000;

/// What is at a name when a call goes through it.
enum Link {
    Not,
    To(String),
    /// A symbolic link that led the trace does not say where.
    Unknown,
}

/// The names `Text::links` holds at most.
const LINKS: usize = 1 << 16;

/// The CPU of a `GAP` for the records the reader could not write to `syscalls.bin`, any CPU's.
const NOT_WRITTEN: u32 = u32::MAX;

/// The records the reader could not write, as a `GAP` record to append to those it wrote.
pub fn not_written_gap(lost: &crate::ebpf::NotWritten) -> Vec<u8> {
    let mut b = trailing_gaps(&[Loss { pending: lost.records, first: lost.first, last: lost.last, ..Default::default() }]);
    if !b.is_empty() {
        b[4..8].copy_from_slice(&NOT_WRITTEN.to_le_bytes());
    }
    b
}

/// The losses no `GAP` record reported (after each CPU's last record), as `GAP` records to
/// append to `syscalls.bin`.
pub fn trailing_gaps(losses: &[Loss]) -> Vec<u8> {
    let mut out = Vec::new();
    for (cpu, l) in losses.iter().enumerate() {
        if l.pending == 0 {
            continue;
        }
        let g = Gap { head: Head { kind: GAP, len: std::mem::size_of::<Gap>() as u16, cpu: cpu as u32, ts: l.last, pid: 0, tid: 0 }, lost: l.pending, first: l.first, last: l.last };
        let b: [u8; std::mem::size_of::<Gap>()] = unsafe { std::mem::transmute(g) };
        out.extend_from_slice(&b);
    }
    out
}

struct Text<W: Write> {
    w: W,
    offset: f64,
    seed: u32,
    execd: bool,
    tasks: HashMap<u32, Task>,
    pending: HashMap<u32, Pending>,
    /// The line printed last, not yet ended: its thread.
    open: Option<u32>,
    stats: Stats,
    /// Names as they are at the conversion: what the symbolic link there holds and when it was
    /// changed (nanoseconds of the epoch), or `None` for no link.
    links: HashMap<String, Option<(String, i128)>>,
    /// The symbolic links the trace made, by their names since: what each holds, or `None` once
    /// it was removed or moved away, and when that became so (a record's time).
    trace_links: BTreeMap<String, (Option<String>, u64)>,
    /// The links followed as they are now, and when the trace changed one after that (0: never);
    /// and those of the conversion before this one (`convert`).
    followed: BTreeMap<String, u64>,
    changed: BTreeMap<String, u64>,
    /// The names of `trace_links` a call went through, and when the last did; and those found
    /// moved from outside the trace by the conversion before this one.
    asked: HashMap<String, u64>,
    outside: BTreeMap<String, Outside>,
    /// The time of the return being read.
    now: u64,
    /// Threads whose end the trace showed, so a later record of theirs is a new thread's.
    gone: HashSet<u32>,
    /// `io_uring`'s layout (the header's `uring.layout`), when its requests were traced; the
    /// header line not yet written.
    uring: Option<Value>,
    header_due: bool,
    rings: HashMap<u64, Ring>,
    /// The chain a ring's next request goes on, with the thread and the call (its start) that
    /// submit it: a chain ends with the call.
    chains: HashMap<u64, (u64, u32, u64)>,
    /// The ring each thread's `io_uring_setup` under way made, and its descriptor.
    made: HashMap<u32, (i64, u64)>,
    reqs: HashMap<u64, Req>,
    /// The numbers of requests no longer in flight, the smallest given first; then `next_id`.
    free_ids: BinaryHeap<Reverse<u64>>,
    next_id: u64,
    /// The faults' layout (the header's `faults.layout`) when they were traced, and the quiet
    /// time that ends a run (`faults.gap_ns`).
    faults: Option<Value>,
    fault_gap: u64,
    /// Why a first touch of a page may not have faulted (the capture's fault-around check), or
    /// `None` where every one did.
    first_touch_unseen: Option<String>,
    /// Each thread's run of faults not yet written, and its fault the kernel is retrying (its
    /// start, address, and whether it read the disk).
    runs: HashMap<u32, FaultRun>,
    retries: HashMap<u32, (u64, u64, bool)>,
    /// No run can go on past this time (the earliest end of one plus the gap): a record after it
    /// writes the runs that are over, so a thread gone quiet has its run where it ended.
    runs_due: u64,
    /// The function libaio's completions were traced at (the header's `aio.layout.complete`),
    /// when they were: `aio_complete` posts every request's, `aio_complete_rw` a read's or a
    /// write's alone, so only those wait for one.
    aio: Option<String>,
    aios: HashMap<u64, AioReq>,
    /// The requests an `io_submit` not yet returned has prepared, in its array's order, each with
    /// its completion when it was posted inside the call (the kernel frees a request it
    /// completed there, and the call's next one may take its address), by its thread.
    issued: HashMap<u32, Vec<(u64, Option<Held>)>>,
    /// The C libraries POSIX AIO's probes are on (the header's `posix_aio.layout.libraries`), when
    /// they are; its requests in flight, the functions not yet returned, and the issue count.
    paio: Option<Vec<String>>,
    paio_reqs: HashMap<(u32, u64), PaioReq>,
    paio_calls: HashMap<u32, PaioCall>,
    paio_seq: u64,
    /// The `struct iocb`s of an `io_submit` in records before its own, by thread.
    iocb_chunks: HashMap<u32, Vec<u8>>,
    /// The strings the returns read for calls whose entry could not, by the entry's thread and
    /// time, from when a return is taken from the file until it is reached; and each thread's
    /// such entry whose return has not come yet.
    returns: HashMap<(u32, u64), Vec<(u8, u8, Vec<u8>)>>,
    returns_due: HashMap<u32, u64>,
    /// The records' file, and how far into it they have been read.
    bin: PathBuf,
    read_to: u64,
}

/// The strings an entry could not read (`STR_FAULT`) that its return did, in their place.
fn read_again(blobs: &mut [(u8, u8, Vec<u8>)], at_return: &[(u8, u8, Vec<u8>)]) {
    for (arg, what, data) in at_return {
        if (*what == STR || *what == STR_CUT) && (*arg as usize) < 6 {
            if let Some(b) = blobs.iter_mut().find(|b| b.0 == *arg && b.1 == STR_FAULT) {
                *b = (*arg, *what, data.clone());
            }
        }
    }
}

impl Pending {
    /// The strings not read: a null pointer names none.
    fn not_copied(&self) -> usize {
        self.blobs.iter().filter(|b| b.1 == STR_FAULT && self.args.get(b.0 as usize).is_none_or(|a| *a != 0)).count()
    }
}

impl<W: Write> Text<W> {
    fn new(hdr: &Value, w: W) -> Text<W> {
        let cwd = hdr["cwd"].as_str().unwrap_or("/").to_string();
        let mut files = HashMap::new();
        for d in hdr["inherited"].as_array().cloned().unwrap_or_default() {
            let (Some(fd), Some(target)) = (d["fd"].as_i64(), d["target"].as_str()) else { continue };
            // a pipe's or socket's name too (`pipe:[123]`), as -yy prints it
            files.insert(fd, Fd { path: (!target.is_empty()).then(|| target.to_string()), cloexec: false, ring: None, gone: false });
        }
        let seed = hdr["seed"].as_u64().unwrap_or(0) as u32;
        let paio = (hdr["posix_aio"]["traced"] == json!(true)).then(|| hdr["posix_aio"]["layout"]["libraries"].as_array().map(|a| a.iter().filter_map(|l| l.as_str().map(str::to_string)).collect()).unwrap_or_default());
        let mut tasks = HashMap::new();
        tasks.insert(seed, Task { files: Rc::new(RefCell::new(files)), cwd: Rc::new(RefCell::new(cwd)), maps: new_maps() });
        Text {
            w,
            offset: hdr["realtime_minus_monotonic"].as_f64().unwrap_or(0.0),
            seed,
            execd: false,
            tasks,
            pending: HashMap::new(),
            open: None,
            stats: Stats::default(),
            links: HashMap::new(),
            trace_links: BTreeMap::new(),
            followed: BTreeMap::new(),
            changed: BTreeMap::new(),
            asked: HashMap::new(),
            outside: BTreeMap::new(),
            now: 0,
            gone: HashSet::new(),
            uring: hdr["uring"]["layout"].is_object().then(|| hdr["uring"]["layout"].clone()),
            header_due: hdr["uring"]["traced"] == json!(true) || hdr["faults"]["traced"] == json!(true) || hdr["aio"]["traced"] == json!(true) || paio.is_some(),
            rings: HashMap::new(),
            chains: HashMap::new(),
            made: HashMap::new(),
            reqs: HashMap::new(),
            free_ids: BinaryHeap::new(),
            next_id: 1,
            faults: hdr["faults"]["layout"].is_object().then(|| hdr["faults"]["layout"].clone()),
            fault_gap: hdr["faults"]["gap_ns"].as_u64().unwrap_or(DEFAULT_FAULT_GAP_NS),
            first_touch_unseen: (hdr["faults"]["first_touch"] == json!(false)).then(|| FAULT_AROUND_WAIVED.to_string()),
            runs: HashMap::new(),
            retries: HashMap::new(),
            runs_due: u64::MAX,
            aio: (hdr["aio"]["traced"] == json!(true)).then(|| hdr["aio"]["layout"]["complete"].as_str().unwrap_or("aio_complete").to_string()),
            aios: HashMap::new(),
            issued: HashMap::new(),
            paio,
            paio_reqs: HashMap::new(),
            paio_calls: HashMap::new(),
            paio_seq: 0,
            iocb_chunks: HashMap::new(),
            returns: HashMap::new(),
            returns_due: HashMap::new(),
            bin: PathBuf::new(),
            read_to: 0,
        }
    }

    fn when(&self, ns: u64) -> String {
        format!("{:.6}", ns as f64 / 1e9 + self.offset)
    }

    fn task(&mut self, tid: u32) -> Task {
        if let Some(t) = self.tasks.get(&tid) {
            return t.clone();
        }
        // a thread the trace showed no fork of (its record lost): what it holds is unknown
        let t = Task { files: Rc::new(RefCell::new(HashMap::new())), cwd: Rc::new(RefCell::new("/".into())), maps: new_maps() };
        self.tasks.insert(tid, t.clone());
        t
    }

    /// The line left open written and ended as strace ends one another thread interrupts.
    fn cut(&mut self) -> Result<()> {
        if let Some(tid) = self.open.take() {
            // a string read at the return, ahead of its record: the half of the line written now
            // is the one that names it
            if self.pending.get(&tid).is_some_and(|p| p.not_copied() > 0) {
                let ts = self.pending[&tid].ts;
                let ahead = match self.returns.get(&(tid, ts)) {
                    Some(b) => Some(b.clone()),
                    None if self.returns_due.get(&tid) == Some(&ts) => self.return_ahead(tid)?,
                    None => None,
                };
                if let Some(blobs) = ahead {
                    read_again(&mut self.pending.get_mut(&tid).expect("a call under way").blobs, &blobs);
                }
            }
            if let Some(p) = self.pending.get_mut(&tid) {
                p.unfinished = true;
                let l = fill(&p.line, &p.args, &p.blobs);
                self.w.write_all(l.as_bytes())?;
                self.w.write_all(b" <unfinished ...>\n")?;
            }
        }
        Ok(())
    }

    /// A record as it is taken from the file, before it waits its turn: a string an entry could
    /// not read, found at its return. A thread's own records are in order in the file.
    fn taken(&mut self, h: &Head, b: &[u8]) -> Result<()> {
        if h.kind == ENTER {
            self.returns_due.remove(&h.tid);
            if b.len() > std::mem::size_of::<Enter>() && blobs_of(b, std::mem::size_of::<Enter>())?.iter().any(|b| b.1 == STR_FAULT) {
                self.returns_due.insert(h.tid, h.ts);
            }
        } else if h.kind == EXIT {
            if let Some(ts) = self.returns_due.remove(&h.tid) {
                self.returns.insert((h.tid, ts), blobs_of(b, std::mem::size_of::<Exit>())?);
            }
        }
        Ok(())
    }

    /// The strings of the return `tid` waits for, in the part of the file not read yet: a call
    /// longer than the records held (`WINDOW`).
    fn return_ahead(&self, tid: u32) -> Result<Option<Vec<(u8, u8, Vec<u8>)>>> {
        let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(&self.bin)?);
        r.seek(std::io::SeekFrom::Start(self.read_to))?;
        let mut b = vec![0u8; 24];
        // to the end of the last whole record, as the reading itself goes
        while r.read_exact(&mut b[..24]).is_ok() {
            let h = head_of(&b);
            if (h.len as usize) < 24 {
                break;
            }
            b.resize((h.len as usize).max(b.len()), 0);
            if r.read_exact(&mut b[24..h.len as usize]).is_err() {
                break;
            }
            if h.tid == tid && h.kind == EXIT {
                return blobs_of(&b[..h.len as usize], std::mem::size_of::<Exit>()).map(Some);
            }
            if h.tid == tid && [ENTER, GONE].contains(&h.kind) {
                break;
            }
        }
        Ok(None)
    }

    fn record(&mut self, r: Rec) -> Result<()> {
        self.stats.records += 1;
        if self.header_due {
            // DESIGN_REVIEW.md §3.98: the format, and the kinds of record the trace may hold
            self.header_due = false;
            let ts = r.head().ts;
            let mut kinds = vec![];
            if self.uring.is_some() {
                kinds.extend(["aeiou_uring_sqe", "aeiou_uring_cqe"]);
            }
            if self.faults.is_some() {
                kinds.push("aeiou_fault");
            }
            if self.aio.is_some() {
                kinds.extend(["aeiou_aio_issue", "aeiou_aio_complete"]);
            }
            if self.paio.is_some() {
                kinds.extend(PAIO_RECORDS);
            }
            self.w.write_all(format!("0 {} --- aeiou: trace format {}, records {} ---\n", self.when(ts), crate::strace::TRACE_FORMAT, kinds.join(" ")).as_bytes())?;
            if let (Some(_), Some(why)) = (&self.faults, &self.first_touch_unseen) {
                self.w.write_all(format!("0 {} --- aeiou: faults: a first touch of a page may not fault ({why}) ---\n", self.when(ts)).as_bytes())?;
            }
        }
        // a thread's run of faults ends at its next record of any other kind, so its lines keep
        // their order; a loss ends every run, since what was lost is not known
        match &r {
            Rec::Fault { .. } | Rec::Cqe { .. } | Rec::AioIssue { .. } | Rec::AioDone { .. } => {}
            Rec::Gap { .. } => self.flush_runs()?,
            r => self.flush_run(r.head().tid)?,
        }
        if r.head().ts > self.runs_due {
            self.flush_over(r.head().ts)?;
        }
        match r {
            Rec::Fault { h, address, vm_start, pgoff, ino, dev, flags, ret, end } => self.fault(h, address, vm_start, pgoff, (ino, dev), flags, ret, end),
            Rec::Sqe { h, ring, req, user_data, flags, fd, opcode, cmd, blobs } => self.sqe(h, ring, req, user_data, flags, fd, opcode, &cmd, &blobs),
            Rec::Cqe { h, ring, req, user_data, res, cflags } => self.cqe(h, ring, req, user_data, res, cflags),
            Rec::AioIssue { h, req } => {
                // inside the thread's io_submit, whose line is not written yet
                if self.aio.is_some() && self.pending.get(&h.tid).is_some_and(|p| !p.silent && Some(p.nr) == nr_of("io_submit")) {
                    self.issued.entry(h.tid).or_default().push((req, None));
                }
                Ok(())
            }
            Rec::AioDone { h, req, ctx, data, res } => self.aio_done(h, req, ctx, data, res),
            Rec::PaioEnter { h, func, args, blobs } => self.paio_enter(h, func, args, blobs),
            Rec::PaioExit { h, func, ret } => self.paio_exit(h, func, ret),
            Rec::UringCall { h, nr, ret, args, blobs } => {
                if nr == NR_IO_URING_SETUP {
                    if let Some(b) = blob(&blobs, 0).filter(|b| b.len() == 8) {
                        let ring = u64_at(b, 0);
                        self.rings.insert(ring, Ring { fd: Some(ret), ..Ring::default() });
                        // before the call's own exit or after it, both probes being on it
                        let task = self.uring_task(&h);
                        task.files.borrow_mut().entry(ret).or_insert(Fd { path: Some(ANON_INODE.into()), cloexec: true, ring: None, gone: false }).ring = Some(ring);
                        self.made.insert(h.tid, (ret, ring));
                    }
                } else if nr == NR_IO_URING_REGISTER {
                    let task = self.uring_task(&h);
                    self.register(h.tid, &task, &args, &blobs);
                }
                Ok(())
            }
            Rec::Iocbs { h, at, blobs } => {
                let kept = self.iocb_chunks.entry(h.tid).or_default();
                if at == 0 {
                    kept.clear();
                }
                // one lost between: what follows it has not its place
                if at as usize * IOCB_SIZE == kept.len() {
                    kept.extend_from_slice(blob(&blobs, 2).unwrap_or(&[]));
                }
                Ok(())
            }
            Rec::Enter { h, nr, pad, args, mut blobs } => {
                if let Some(mut kept) = self.iocb_chunks.remove(&h.tid).filter(|_| pad > 0) {
                    if pad as usize * IOCB_SIZE == kept.len() {
                        kept.extend_from_slice(blob(&blobs, 2).unwrap_or(&[]));
                    }
                    blobs = vec![(2, BYTES, kept)];
                } else if pad > 0 {
                    // its first requests lost: none has its place
                    blobs = vec![(2, BYTES, vec![])];
                }
                self.enter(h, nr, args, blobs)
            }
            Rec::Exit { h, nr, ret, blobs } => self.exit(h, nr, ret, blobs),
            Rec::Gap { h, lost, first, last } => {
                self.cut()?;
                if h.cpu == NOT_WRITTEN {
                    let line = format!("{} {} --- aeiou: {lost} event(s) lost from {} to {}: syscalls.bin could not be written ---\n", h.tid, self.when(first), self.when(first), self.when(last));
                    self.w.write_all(line.as_bytes())?;
                    return Ok(());
                }
                self.stats.windows.push((h.cpu, lost, first, last));
                let line = format!("{} {} --- aeiou: {lost} event(s) lost on cpu {} from {} to {}: the ring buffer was full ---\n", h.tid, self.when(first), h.cpu, self.when(first), self.when(last));
                self.w.write_all(line.as_bytes())?;
                Ok(())
            }
            Rec::Gone { h, code } => {
                if self.silent(h.tid) {
                    return Ok(());
                }
                if self.open == Some(h.tid) {
                    // the thread's last call never returns: a whole line, as strace prints exit_group's
                    self.open = None;
                    if let Some(p) = self.pending.remove(&h.tid) {
                        self.stats.paths_not_copied += p.not_copied() as u64;
                        self.w.write_all(format!("{}) = ?\n", fill(&p.line, &p.args, &p.blobs)).as_bytes())?;
                    }
                }
                self.cut()?;
                if let Some(p) = self.pending.remove(&h.tid) {
                    if !p.silent {
                        self.stats.paths_not_copied += p.not_copied() as u64;
                        let name = calls().get(p.nr as usize).copied().flatten().map_or("?", |c| c.name);
                        let line = if p.unfinished { format!("{} {} <... {name} resumed>) = ?\n", h.tid, self.when(h.ts)) } else { format!("{} {} {name}() = ?\n", h.tid, self.when(p.ts)) };
                        self.w.write_all(line.as_bytes())?;
                    }
                }
                let code = code as i32;
                let how = if code & 0x7f == 0 {
                    format!("exited with {}", (code >> 8) & 0xff)
                } else {
                    format!("killed by {}{}", signal(code & 0x7f), if code & 0x80 != 0 { " (core dumped)" } else { "" })
                };
                self.w.write_all(format!("{} {} +++ {how} +++\n", h.tid, self.when(h.ts)).as_bytes())?;
                self.gone.insert(h.tid);
                self.let_go(h.pid, h.tid);
                Ok(())
            }
            Rec::Fork { h, child, thread } => {
                let parent = self.task(h.tid);
                let flags = self.pending.get(&h.tid).map_or(libc::SIGCHLD as u64, |p| clone_flags(p.nr, &p.args, &p.blobs));
                let files = if flags & libc::CLONE_FILES as u64 != 0 { parent.files.clone() } else { Rc::new(RefCell::new(parent.files.borrow().clone())) };
                let cwd = if flags & libc::CLONE_FS as u64 != 0 { parent.cwd.clone() } else { Rc::new(RefCell::new(parent.cwd.borrow().clone())) };
                let maps = if flags & libc::CLONE_VM as u64 != 0 { parent.maps.clone() } else { Rc::new(RefCell::new(parent.maps.borrow().clone())) };
                let _ = thread;
                self.gone.remove(&child);
                self.tasks.insert(child, Task { files, cwd, maps });
                Ok(())
            }
        }
    }

    /// Whether a thread's records are left out: the process the capture started, until it
    /// `exec`s the command (what came before is the capture's own, as under strace).
    fn silent(&self, tid: u32) -> bool {
        !self.execd && tid == self.seed
    }

    /// What an ended thread held goes, unless a request it submitted is in flight (an open's
    /// completion puts its descriptor there) or, the process's first thread, others that share
    /// its descriptors go on: a kernel thread's requests are found through it (`uring_task`).
    fn let_go(&mut self, pid: u32, tid: u32) {
        for t in [tid, pid] {
            let shared = |k: &Task| Rc::strong_count(&k.files) > 1;
            if self.gone.contains(&t) && self.tasks.get(&t).is_some_and(|k| t != pid || !shared(k)) && !self.reqs.values().any(|r| r.tid == t) {
                self.tasks.remove(&t);
            }
        }
    }

    fn call(&self, nr: u32) -> Option<Call> {
        calls().get(nr as usize).copied().flatten()
    }

    fn enter(&mut self, h: Head, nr: u32, args: [u64; 6], blobs: Vec<(u8, u8, Vec<u8>)>) -> Result<()> {
        let Some(c) = self.call(nr) else { return Ok(()) };
        if self.silent(h.tid) && (c.name == "execve" || c.name == "execveat") {
            self.execd = true;
        }
        let silent = self.silent(h.tid) || c.quiet;
        let mut line = String::new();
        let (mut serves, mut unnamed) = (None, None);
        if !silent {
            self.cut()?;
            self.stats.calls += 1;
            serves = self.paio_serve(h, c.name, &args)?;
            let task = self.task(h.tid);
            unnamed = moves_data(c.name, &args).filter(|(fd, _)| unnamed_fd(&task, *fd)).map(|(_, file)| file);
            let (head, _) = self.args(&c, &args, &blobs, &task, None);
            line = format!("{} {} {}({head}", h.tid, self.when(h.ts), c.name);
            self.open = Some(h.tid);
        }
        if c.name == "close" {
            // the kernel frees the descriptor as the close begins
            let task = self.task(h.tid);
            task.files.borrow_mut().remove(&(args[0] as i32 as i64));
        }
        if c.name == "io_uring_setup" {
            self.made.remove(&h.tid);
        }
        if c.name == "close_range" {
            // as close: at its start
            self.close_range(h.tid, args[0] as u32, args[1] as u32, args[2] as u32);
        }
        if let Some(old) = self.pending.insert(h.tid, Pending { nr, ts: h.ts, args, blobs, unfinished: false, serves, silent, unnamed, line }) {
            // an entry whose exit was lost
            if !old.silent {
                self.stats.entries_without_exit += 1;
            }
            self.stats.aio_completions_unmatched += self.issued.remove(&h.tid).map_or(0, |v| v.iter().filter(|i| i.1.is_some()).count() as u64);
        }
        Ok(())
    }

    /// `close_range(first, last, flags)`: the descriptors gone, or marked to close on `exec`, in
    /// the table the thread shares or, with `CLOSE_RANGE_UNSHARE`, its own from here. One the
    /// kernel refuses (a range backwards, a flag it does not know) does nothing.
    fn close_range(&mut self, tid: u32, first: u32, last: u32, flags: u32) {
        const UNSHARE: u32 = 2;
        const CLOEXEC: u32 = 4;
        if first > last || flags & !(UNSHARE | CLOEXEC) != 0 {
            return;
        }
        if flags & UNSHARE != 0 {
            self.unshare(tid, libc::CLONE_FILES as u64);
        }
        let task = self.task(tid);
        let range = first as i64..=last as i64;
        if flags & CLOEXEC != 0 {
            task.files.borrow_mut().iter_mut().filter(|(d, _)| range.contains(d)).for_each(|(_, f)| f.cloexec = true);
        } else {
            task.files.borrow_mut().retain(|d, _| !range.contains(d));
        }
    }

    /// The thread's descriptors (`CLONE_FILES`) and its working directory (`CLONE_FS`, which a new
    /// mount or user namespace takes too) its own from here, copies of those it shared.
    fn unshare(&mut self, tid: u32, flags: u64) {
        let mut task = self.task(tid);
        if flags & libc::CLONE_FILES as u64 != 0 {
            let own = task.files.borrow().clone();
            task.files = Rc::new(RefCell::new(own));
        }
        if flags & (libc::CLONE_FS | libc::CLONE_NEWNS | libc::CLONE_NEWUSER) as u64 != 0 {
            let own = task.cwd.borrow().clone();
            task.cwd = Rc::new(RefCell::new(own));
        }
        self.tasks.insert(tid, task);
    }

    fn exit(&mut self, h: Head, nr: u32, ret: i64, xblobs: Vec<(u8, u8, Vec<u8>)>) -> Result<()> {
        let Some(c) = self.call(nr) else { return Ok(()) };
        let Some(mut p) = self.pending.get(&h.tid).is_some_and(|p| p.nr == nr).then(|| self.pending.remove(&h.tid)).flatten() else {
            if !self.silent(h.tid) && !(ret == 0 && matches!(c.name, "clone" | "clone3" | "fork" | "vfork")) {
                // a child's own return from its clone is not a call strace prints
                self.stats.exits_without_entry += 1;
            }
            return Ok(());
        };
        self.returns.remove(&(h.tid, p.ts));
        // a string the entry could not read, read again at the exit
        read_again(&mut p.blobs, &xblobs);
        // one the kernel could not read either is the application's own bad address
        if ret != -(libc::EFAULT as i64) {
            self.stats.paths_not_copied += p.not_copied() as u64;
        }
        let task = self.task(h.tid);
        if let Some(r) = p.serves.and_then(|k| self.paio_reqs.get_mut(&k)) {
            // interrupted, or a pipe's or socket's offset refused: glibc calls again
            r.serving = None;
            if ret == -(libc::EINTR as i64) || ret == -(libc::ESPIPE as i64) {
                r.retry = true;
            } else {
                r.served = true;
                self.stats.posix_aio_served += 1;
            }
        }
        self.now = h.ts;
        let ret_path = self.apply(h.pid, h.tid, &c, &p, ret, &task, &xblobs);
        if ret > 0 || ret == 0 && c.name == "lseek" {
            match p.unnamed {
                Some(true) => self.stats.files_unnamed += 1,
                Some(false) if c.name == "mmap" => self.stats.maps_unnamed += 1,
                Some(false) => self.stats.calls_unnamed += 1,
                None => {}
            }
        }
        if !p.silent {
            self.stats.array_elements_not_copied += elements_not_copied(&c, &p, ret, &xblobs);
            let (_, tail) = self.args(&c, &p.args, &p.blobs, &task, Some((ret, &xblobs)));
            let r = self.ret(&c, ret, ret_path);
            let dur = format!("<{:.6}>", (h.ts.saturating_sub(p.ts)) as f64 / 1e9);
            if self.open == Some(h.tid) && !p.unfinished {
                self.open = None;
                self.w.write_all(format!("{}{tail}) = {r} {dur}\n", fill(&p.line, &p.args, &p.blobs)).as_bytes())?;
            } else {
                self.cut()?;
                p.unfinished = true;
                self.w.write_all(format!("{} {} <... {} resumed>{tail}) = {r} {dur}\n", h.tid, self.when(h.ts), c.name).as_bytes())?;
            }
            if c.name == "io_submit" {
                self.aio_issue(h.tid, &p, ret)?;
            }
        }
        Ok(())
    }

    // ---- libaio (DESIGN_REVIEW.md §3.98 "Phase 4 step 3")

    /// The requests an `io_submit` took (its first `ret`; the kernel prepares them in its array's
    /// order, each an `AIO_ISSUE`), after its line: each one a completion will come for,
    /// numbered, as an `aeiou_aio_issue` stamped with the call's start and naming the request by
    /// its place in the line's array (one the line leaves out, vectored or past those the probe
    /// copied, waited for in silence); then the completions posted before the call returned.
    fn aio_issue(&mut self, tid: u32, p: &Pending, ret: i64) -> Result<()> {
        let Some(at) = self.aio.clone() else { return Ok(()) };
        let issued = self.issued.remove(&tid).unwrap_or_default();
        let cbs = iocb_list(&p.blobs);
        let ctx = p.args[0];
        let mut member = 0usize;
        let mut held = Vec::new();
        for (k, (req, done)) in issued.into_iter().enumerate() {
            if k as i64 >= ret {
                // prepared and refused: the kernel drops it with no completion
                self.stats.aio_completions_unmatched += done.is_some() as u64;
                continue;
            }
            let op = cbs.get(k).map(|e| u16_at(e, 16));
            let quiet = matches!(op, None | Some(7 | 8));
            let printed = member;
            if !quiet {
                member += 1;
            }
            // aio_complete_rw sees a read's or a write's completion alone
            if at != "aio_complete" && !matches!(op, None | Some(0 | 1 | 7 | 8)) {
                continue;
            }
            let id = self.take_id();
            let rq = AioReq { id, tid, quiet };
            match done {
                // answered inside the call: written after the call's issues, never in flight
                Some(c) => held.push((rq, c)),
                None => {
                    if let Some(old) = self.aios.insert(req, rq) {
                        // its completion lost: the number is free again
                        self.stats.aio_completions_lost += 1;
                        self.free_ids.push(Reverse(old.id));
                    }
                }
            }
            if !quiet {
                self.stats.aio_requests += 1;
                self.cut()?;
                self.w.write_all(format!("{tid} {} aeiou_aio_issue(ctx={ctx:#x}, id={id}, member={printed}) = 0\n", self.when(p.ts)).as_bytes())?;
            }
        }
        for (rq, c) in held {
            self.aio_write(rq, c, true)?;
        }
        Ok(())
    }

    /// A completion of a request a traced thread issued: its record written, or held while the
    /// `io_submit` that took it has not returned.
    fn aio_done(&mut self, h: Head, req: u64, ctx: u64, data: u64, res: i64) -> Result<()> {
        if self.aio.is_none() {
            return Ok(());
        }
        let c = Held { ts: h.ts, ctx, data, res };
        if let Some(rq) = self.aios.remove(&req) {
            return self.aio_write(rq, c, false);
        }
        // the latest issue of this request not yet answered
        let slot = self.issued.values_mut().find_map(|v| v.iter_mut().rev().find(|i| i.0 == req && i.1.is_none()));
        match slot {
            Some(i) => i.1 = Some(c),
            None => self.stats.aio_completions_unmatched += 1,
        }
        Ok(())
    }

    /// A request's completion written under its submitting thread, its number freed.
    fn aio_write(&mut self, rq: AioReq, c: Held, in_submit: bool) -> Result<()> {
        self.free_ids.push(Reverse(rq.id));
        if rq.quiet {
            return Ok(());
        }
        self.stats.aio_completed_in_submit += in_submit as u64;
        let ret = if c.res < 0 { errno_text(-c.res as i32) } else { c.res.to_string() };
        self.cut()?;
        let line = format!("{} {} aeiou_aio_complete(ctx={:#x}, id={}, data={:#x}, in_submit={}) = {ret}\n", rq.tid, self.when(c.ts), c.ctx, rq.id, c.data, in_submit as u8);
        self.w.write_all(line.as_bytes())?;
        Ok(())
    }

    /// A number for a request in flight, `io_uring`'s or libaio's: the smallest free.
    fn take_id(&mut self) -> u64 {
        match self.free_ids.pop() {
            Some(Reverse(i)) => i,
            None => {
                self.next_id += 1;
                self.next_id - 1
            }
        }
    }

    // ---- POSIX AIO (DESIGN_REVIEW.md §3.98 "Phase 4 step 4")

    /// A POSIX AIO function's entry: each request it issues written now, numbered, since a
    /// helper may serve it before the function returns; the function kept for its return.
    fn paio_enter(&mut self, h: Head, func: u32, args: [u64; 6], blobs: Vec<(u8, u8, Vec<u8>)>) -> Result<()> {
        if self.paio.is_none() || self.silent(h.tid) {
            return Ok(());
        }
        let task = self.task(h.tid);
        let when = self.when(h.ts);
        match func {
            PAIO_READ | PAIO_WRITE | PAIO_FSYNC => {
                let (arg, at) = if func == PAIO_FSYNC { (1, args[1]) } else { (0, args[0]) };
                if let Some(cb) = blob(&blobs, arg).filter(|b| b.len() >= AIOCB_SIZE) {
                    let kind = match func {
                        PAIO_READ => 0,
                        PAIO_WRITE => 1,
                        _ if args[0] as i32 == libc::O_DSYNC => 3,
                        _ => 2,
                    };
                    let id = self.paio_issue(h.pid, at, kind, cb);
                    let fields = self.paio_fields(&task, kind, cb);
                    self.cut()?;
                    self.w.write_all(format!("{} {when} aeiou_{}(id={id}, aiocb={at:#x}, {fields}) = 0\n", h.tid, PAIO_FUNCTIONS[func as usize]).as_bytes())?;
                }
            }
            PAIO_LIO_LISTIO => {
                let ptrs = blob(&blobs, 1).unwrap_or(&[]).to_vec();
                let cbs = blob(&blobs, AIOCB_LIST).unwrap_or(&[]).to_vec();
                self.stats.array_elements_not_copied += (args[2] as i32 as i64 - (cbs.len() / AIOCB_SIZE) as i64).max(0) as u64;
                let mut list = Vec::new();
                for (i, p) in ptrs.chunks_exact(8).enumerate() {
                    let at = u64_at(p, 0);
                    let Some(cb) = cbs.get(i * AIOCB_SIZE..(i + 1) * AIOCB_SIZE) else { break };
                    let op = u32_at(cb, 4);
                    // a null entry, or LIO_NOP
                    if at == 0 || op > 1 {
                        continue;
                    }
                    let id = self.paio_issue(h.pid, at, op as u8, cb);
                    let fields = self.paio_fields(&task, op as u8, cb);
                    list.push(format!("{{id={id}, aiocb={at:#x}, op={}, {fields}}}", if op == 0 { "LIO_READ" } else { "LIO_WRITE" }));
                }
                let mode = match args[0] {
                    0 => "LIO_WAIT".to_string(),
                    1 => "LIO_NOWAIT".to_string(),
                    m => m.to_string(),
                };
                self.cut()?;
                self.w.write_all(format!("{} {when} aeiou_lio_listio(mode={mode}, list=[{}], nent={}) = 0\n", h.tid, list.join(", "), args[2] as i32).as_bytes())?;
            }
            PAIO_SUSPEND => self.stats.array_elements_not_copied += (args[1] as i32 as i64 - (blob(&blobs, 0).map_or(0, |b| b.len()) / 8) as i64).max(0) as u64,
            _ => {}
        }
        self.paio_calls.insert(h.tid, PaioCall { func, ts: h.ts, args, blobs });
        Ok(())
    }

    /// A request in flight from now, numbered; one its `aiocb` held before done with uncollected.
    fn paio_issue(&mut self, pid: u32, at: u64, kind: u8, cb: &[u8]) -> u64 {
        if let Some(old) = self.paio_reqs.remove(&(pid, at)) {
            self.paio_done(old);
        }
        let id = self.take_id();
        self.paio_seq += 1;
        self.stats.posix_aio_requests += 1;
        let r = PaioReq { id, seq: self.paio_seq, kind, fd: u32_at(cb, 0) as i32 as i64, buf: u64_at(cb, 16), len: u64_at(cb, 24), off: u64_at(cb, 128) as i64, serving: None, served: false, retry: false };
        self.paio_reqs.insert((pid, at), r);
        id
    }

    /// A request no `aio_return` collected, its number freed: served, never collected; not, in
    /// flight.
    fn paio_done(&mut self, r: PaioReq) {
        self.free_ids.push(Reverse(r.id));
        if r.served {
            self.stats.posix_aio_never_collected += 1;
        } else {
            self.stats.posix_aio_in_flight_at_end += 1;
        }
    }

    /// What a request's line says of its `struct aiocb`: the descriptor, then a read's or a
    /// write's offset and length or an fsync's kind, and how its completion is notified.
    fn paio_fields(&mut self, task: &Task, kind: u8, cb: &[u8]) -> String {
        let fd = self.fd(task, u32_at(cb, 0) as u64);
        let notify = match u32_at(cb, 44) {
            0 => "SIGEV_SIGNAL".to_string(),
            1 => "SIGEV_NONE".to_string(),
            2 => "SIGEV_THREAD".to_string(),
            4 => "SIGEV_THREAD_ID".to_string(),
            n => n.to_string(),
        };
        match kind {
            2 => format!("fd={fd}, op=O_SYNC, notify={notify}"),
            3 => format!("fd={fd}, op=O_DSYNC, notify={notify}"),
            _ => format!("fd={fd}, off={}, len={}, notify={notify}", u64_at(cb, 128) as i64, u64_at(cb, 24)),
        }
    }

    /// A POSIX AIO function's return: a request refused (glibc could not queue it), collected
    /// (`aio_return`), waited for (`aio_suspend`), or canceled (`aio_cancel`, those of its
    /// descriptor or its `aiocb` no helper had taken), each written stamped with its entry.
    fn paio_exit(&mut self, h: Head, func: u32, ret: i64) -> Result<()> {
        if self.paio.is_none() {
            return Ok(());
        }
        let Some(c) = self.paio_calls.remove(&h.tid).filter(|c| c.func == func) else { return Ok(()) };
        let (when, dur) = (self.when(c.ts), format!("<{:.6}>", h.ts.saturating_sub(c.ts) as f64 / 1e9));
        let line = match func {
            PAIO_READ | PAIO_WRITE | PAIO_FSYNC if ret != 0 => {
                let at = if func == PAIO_FSYNC { c.args[1] } else { c.args[0] };
                let Some(r) = self.paio_reqs.remove(&(h.pid, at)) else { return Ok(()) };
                self.free_ids.push(Reverse(r.id));
                self.stats.posix_aio_refused += 1;
                format!("aeiou_aio_refused(id={}) = {ret}", r.id)
            }
            PAIO_RETURN => {
                let Some(r) = self.paio_reqs.remove(&(h.pid, c.args[0])) else { return Ok(()) };
                self.free_ids.push(Reverse(r.id));
                format!("aeiou_aio_return(id={}) = {ret}", r.id)
            }
            PAIO_SUSPEND => {
                let ids: Vec<String> = blob(&c.blobs, 0).unwrap_or(&[]).chunks_exact(8).filter_map(|p| self.paio_reqs.get(&(h.pid, u64_at(p, 0)))).map(|r| r.id.to_string()).collect();
                let timeout = match blob(&c.blobs, 2) {
                    Some(t) if t.len() >= TIMESPEC_SIZE => format!("{{tv_sec={}, tv_nsec={}}}", u64_at(t, 0) as i64, u64_at(t, 8) as i64),
                    _ => ptr(c.args[2]),
                };
                format!("aeiou_aio_suspend(ids=[{}], timeout={timeout}) = {ret} {dur}", ids.join(", "))
            }
            PAIO_CANCEL => {
                let (fd, at) = (c.args[0] as i32 as i64, c.args[1]);
                let mut gone: Vec<(u64, (u32, u64))> = Vec::new();
                if ret == 0 || ret == 1 {
                    gone = self.paio_reqs.iter().filter(|(k, r)| k.0 == h.pid && r.fd == fd && (at == 0 || k.1 == at) && !r.served && r.serving.is_none()).map(|(k, r)| (r.seq, *k)).collect();
                    gone.sort();
                }
                let mut ids = Vec::new();
                for (_, k) in gone {
                    let r = self.paio_reqs.remove(&k).unwrap();
                    self.free_ids.push(Reverse(r.id));
                    self.stats.posix_aio_canceled += 1;
                    ids.push(r.id.to_string());
                }
                // as strace prints a return it decodes (fcntl's F_GETFL)
                let what = match ret {
                    0 => "0 (AIO_CANCELED)".to_string(),
                    1 => "1 (AIO_NOTCANCELED)".to_string(),
                    2 => "2 (AIO_ALLDONE)".to_string(),
                    r => r.to_string(),
                };
                let task = self.task(h.tid);
                format!("aeiou_aio_cancel(fd={}, aiocb={}, canceled=[{}]) = {what} {dur}", self.fd(&task, fd as u64), ptr(at), ids.join(", "))
            }
            _ => return Ok(()),
        };
        self.cut()?;
        self.w.write_all(format!("{} {when} {line}\n", h.tid).as_bytes())?;
        Ok(())
    }

    /// The request a call of a helper thread serves, its line written before the call's: one
    /// of the call's process in flight and not taken that names what the call does (a
    /// `pread64` or `pwrite64` the descriptor, buffer, length, and offset; after `ESPIPE` a `read`
    /// or `write` without the offset; an `fsync` or `fdatasync` the descriptor), the earliest
    /// issued when several do.
    fn paio_serve(&mut self, h: Head, name: &str, a: &[u64; 6]) -> Result<Option<(u32, u64)>> {
        if self.paio_reqs.is_empty() {
            return Ok(None);
        }
        let fits = |r: &PaioReq| {
            let same = r.buf == a[1] && r.len == a[2];
            !r.served
                && r.serving.is_none()
                && r.fd == a[0] as i32 as i64
                && match name {
                    "pread64" => r.kind == 0 && same && r.off == a[3] as i64,
                    "pwrite64" => r.kind == 1 && same && r.off == a[3] as i64,
                    "read" => r.kind == 0 && r.retry && same,
                    "write" => r.kind == 1 && r.retry && same,
                    "fsync" => r.kind == 2,
                    "fdatasync" => r.kind == 3,
                    _ => false,
                }
        };
        let hits: Vec<(u64, (u32, u64))> = self.paio_reqs.iter().filter(|(k, r)| k.0 == h.pid && fits(r)).map(|(k, r)| (r.seq, *k)).collect();
        let Some(&(_, key)) = hits.iter().min() else { return Ok(None) };
        if hits.len() > 1 {
            self.stats.posix_aio_ambiguous += 1;
        }
        let r = self.paio_reqs.get_mut(&key).unwrap();
        r.serving = Some(h.tid);
        let id = r.id;
        self.w.write_all(format!("{} {} aeiou_aio_serve(id={id}) = 0\n", h.tid, self.when(h.ts)).as_bytes())?;
        Ok(Some(key))
    }

    fn end(&mut self) -> Result<()> {
        let mut left: Vec<PaioReq> = self.paio_reqs.drain().map(|(_, r)| r).collect();
        left.sort_by_key(|r| r.seq);
        for r in left {
            self.paio_done(r);
        }
        self.flush_runs()?;
        self.cut()?;
        self.stats.uring_in_flight_at_end += self.reqs.len() as u64;
        for r in std::mem::take(&mut self.reqs).values() {
            self.skipped(r);
        }
        if self.tasks.keys().all(|t| self.gone.contains(t)) {
            // a process ends once the kernel has completed its requests
            self.stats.aio_completions_lost += self.aios.values().filter(|r| !r.quiet).count() as u64;
        }
        self.stats.aio_in_flight_at_end += self.aios.values().filter(|r| !r.quiet).count() as u64;
        self.stats.aio_completions_unmatched += self.issued.drain().map(|(_, v)| v.iter().filter(|i| i.1.is_some()).count() as u64).sum::<u64>();
        let mut left: Vec<(u32, Pending)> = self.pending.drain().collect();
        left.sort_by_key(|(t, p)| (p.ts, *t));
        for (tid, p) in left {
            if p.silent {
                continue;
            }
            self.stats.entries_without_exit += 1;
            let name = self.call(p.nr).map_or("?", |c| c.name);
            if p.unfinished {
                self.w.write_all(format!("{tid} {} <... {name} resumed>) = ?\n", self.when(p.ts)).as_bytes())?;
            }
        }
        Ok(())
    }

    // ---- faults on mappings (DESIGN_REVIEW.md §3.98 "Phase 4 step 2")

    /// A fault: its file the mapping its address is in, its offset the kernel's (the mapping's
    /// first page in the file and the address's distance from its start), folded into its
    /// thread's run, or ending it and beginning another.
    #[allow(clippy::too_many_arguments)]
    fn fault(&mut self, h: Head, address: u64, vm_start: u64, pgoff: u64, (ino, dev): (u64, u32), flags: u32, ret: u32, end: u64) -> Result<()> {
        let Some(l) = self.faults.clone() else { return Ok(()) };
        if self.silent(h.tid) {
            return Ok(());
        }
        let v = |k: &str| l[k].as_u64().unwrap_or(0) as u32;
        let page = l["page"].as_u64().unwrap_or(4096).max(1);
        if ret & v("error") != 0 {
            self.stats.faults_failed += 1;
            return Ok(());
        }
        let mut major = ret & v("major") != 0;
        if ret & v("retry") != 0 {
            // the kernel dropped the lock to wait (for the disk, most often) and takes the fault again
            self.retries.insert(h.tid, (h.ts, address, major));
            self.stats.faults_retried += 1;
            return Ok(());
        }
        let mut start = h.ts;
        if let Some((s, a, m)) = self.retries.remove(&h.tid) {
            if a == address {
                start = s;
                major |= m;
            }
        }
        self.stats.faults += 1;
        self.stats.faults_major += major as u64;
        let task = self.uring_task(&h);
        let Some(path) = task.maps.borrow().at(address).map(|(p, _)| p.to_string()) else {
            self.stats.faults_unresolved += 1;
            return Ok(());
        };
        let off = (pgoff.wrapping_mul(page)).wrapping_add(address.wrapping_sub(vm_start)) / page * page;
        let (write, in_call) = (flags & v("flag_write") != 0, flags & v("flag_user") == 0);
        let (gap, busy) = (self.fault_gap, end.saturating_sub(start));
        if let Some(r) = self.runs.get_mut(&h.tid) {
            let stride = off as i64 - r.last as i64;
            let quiet = start.saturating_sub(r.end);
            if r.path == path && (r.ino, r.dev) == (ino, dev) && r.write == write && r.in_call == in_call && stride != 0 && (r.count == 1 || stride == r.stride) && quiet <= gap {
                r.stride = stride;
                r.last = off;
                r.count += 1;
                r.major += major as u64;
                r.end = r.end.max(end);
                r.busy += busy;
                r.gap_max = r.gap_max.max(quiet);
                return Ok(());
            }
            self.flush_run(h.tid)?;
        }
        self.runs_due = self.runs_due.min(end.saturating_add(gap));
        self.runs.insert(h.tid, FaultRun { path, ino, dev, write, in_call, addr: address, first: off, last: off, stride: 0, count: 1, major: major as u64, start, end, busy, gap_max: 0 });
        Ok(())
    }

    /// A thread's run of faults written: stamped with its first fault's start, its duration the
    /// time its faults took (`span_ns` the time from the first's start to the last's end).
    fn flush_run(&mut self, tid: u32) -> Result<()> {
        let Some(r) = self.runs.remove(&tid) else { return Ok(()) };
        let page = self.faults.as_ref().and_then(|l| l["page"].as_u64()).unwrap_or(4096);
        self.cut()?;
        self.stats.fault_records += 1;
        let path = string(0, 1, &[(0, STR, r.path.as_bytes().to_vec())]);
        let line = format!(
            "{tid} {} aeiou_fault(path={path}, off={}, stride={}, count={}, major={}, write={}, in_call={}, page={page}, span_ns={}, gap_max_ns={}, addr={:#x}) = 0 <{:.6}>\n",
            self.when(r.start),
            r.first,
            r.stride,
            r.count,
            r.major,
            r.write as u8,
            r.in_call as u8,
            r.end.saturating_sub(r.start),
            r.gap_max,
            r.addr,
            r.busy as f64 / 1e9
        );
        self.w.write_all(line.as_bytes())?;
        Ok(())
    }

    /// The runs no fault after `now` can go on, written, the earliest first.
    fn flush_over(&mut self, now: u64) -> Result<()> {
        let gap = self.fault_gap;
        let mut over: Vec<(u64, u32)> = self.runs.iter().filter(|(_, r)| r.end.saturating_add(gap) < now).map(|(t, r)| (r.start, *t)).collect();
        over.sort_unstable();
        for (_, t) in over {
            self.flush_run(t)?;
        }
        self.runs_due = self.runs.values().map(|r| r.end.saturating_add(gap)).min().unwrap_or(u64::MAX);
        Ok(())
    }

    /// Every thread's run written, the earliest first.
    fn flush_runs(&mut self) -> Result<()> {
        let mut tids: Vec<(u64, u32)> = self.runs.iter().map(|(t, r)| (r.start, *t)).collect();
        tids.sort_unstable();
        for (_, t) in tids {
            self.flush_run(t)?;
        }
        Ok(())
    }

    // ---- io_uring (DESIGN_REVIEW.md §3.98)

    /// The ring an `io_uring_register` names, and the files it registers, updates, or drops. Where
    /// the ring is not known, the slots it may have changed are of no known file from here, in
    /// every ring it can be: a read is never said to be of the slot's old one.
    fn register(&mut self, tid: u32, task: &Task, args: &[u64; 6], blobs: &[(u8, u8, Vec<u8>)]) {
        let (fd, op) = (args[0] as i32 as i64, args[1] & 0x7fff_ffff);
        let open: Vec<u64> = task.files.borrow().values().filter_map(|f| f.ring).filter(|r| self.rings.contains_key(r)).collect();
        if op == 20 {
            // IORING_REGISTER_RING_FDS: which rings its array holds is not recorded, and any the
            // thread has open can be
            for r in &open {
                self.rings.get_mut(r).unwrap().by.insert(tid);
            }
            return;
        }
        let mut by: Vec<u64> = self.rings.iter().filter(|(_, r)| r.by.contains(&tid)).map(|(k, _)| *k).collect();
        if op == 21 {
            // IORING_UNREGISTER_RING_FDS: of several, which is not known
            if let [r] = by[..] {
                self.rings.get_mut(&r).unwrap().by.remove(&tid);
            }
            return;
        }
        let ring = if args[1] & 0x8000_0000 == 0 {
            // by its descriptor
            let Some(r) = task.files.borrow().get(&fd).and_then(|f| f.ring).filter(|r| self.rings.contains_key(r)) else { return };
            Some(r)
        } else if by.len() == 1 {
            by.pop()
        } else {
            None
        };
        let fds = |arg: u8| -> Vec<i32> { blob(blobs, arg).map(|b| b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()).unwrap_or_default() };
        let (offset, list) = match op {
            2 => (Some(0), fds(2)),
            // IORING_UNREGISTER_FILES
            3 => (None, vec![]),
            6 | 14 => (blob(blobs, 2).filter(|b| b.len() >= 4).map(|b| u32_at(b, 0)), fds(3)),
            13 => (Some(0), fds(3)),
            _ => return,
        };
        // the descriptors given, as the probe finds their count (`put_files`)
        let given = match op {
            3 => 0,
            // IORING_RSRC_REGISTER_SPARSE: empty slots, and no array
            13 if blob(blobs, 2).is_some_and(|b| b.len() >= 8 && u32_at(b, 4) & 1 != 0) => 0,
            13 => blob(blobs, 2).filter(|b| b.len() >= 4).map_or(0, |b| u32_at(b, 0) as u64),
            14 => blob(blobs, 2).filter(|b| b.len() >= 28).map_or(0, |b| u32_at(b, 24) as u64),
            _ => args[3] as u32 as u64,
        };
        self.stats.array_elements_not_copied += given.saturating_sub(list.len() as u64);
        let files = task.files.borrow();
        if ring.is_none() {
            // it matters where a file is registered (not a socket, nor an empty slot)
            let file = |d: i32| d >= 0 && files.get(&(d as i64)).and_then(|f| f.path.clone()).is_none_or(|p| p.starts_with('/'));
            self.stats.uring_registrations_unknown += list.iter().any(|d| file(*d)) as u64;
            by.extend(open);
            if op == 3 {
                // it has nothing to read until it registers files again, and the others keep theirs
                by.iter().for_each(|r| self.rings.get_mut(r).unwrap().emptied = true);
                return;
            }
            if op == 2 || op == 13 {
                // a ring that has files takes no others until they are unregistered
                by.retain(|r| self.rings[r].emptied);
            }
        }
        by.extend(ring);
        for r in by {
            match offset.filter(|_| op != 2 && op != 13) {
                Some(o) => self.unsure(r, o as u64, given, 0),
                None => self.unsure(r, 0, 1 << 32, 0),
            }
            let r = self.rings.get_mut(&r).unwrap();
            if ring.is_some() && matches!(op, 2 | 3 | 13) {
                r.emptied = false;
            }
            let Some(offset) = offset.filter(|_| op != 2 && op != 13) else {
                r.drop_slots(0, 1 << 32);
                continue;
            };
            // those past what the probe copied
            r.drop_slots(offset as u64 + list.len() as u64, given.saturating_sub(list.len() as u64));
            // IORING_REGISTER_FILES_SKIP: left as it is
            for (i, _) in list.iter().enumerate().filter(|(_, d)| **d != -2) {
                r.drop_slots(offset as u64 + i as u64, 1);
            }
        }
        if let (Some(r), Some(offset)) = (ring, offset) {
            let r = self.rings.get_mut(&r).unwrap();
            for (i, &d) in list.iter().enumerate().filter(|(_, d)| **d >= 0) {
                r.put(offset + i as u32, (Some(d as i64), files.get(&(d as i64)).and_then(|f| f.path.clone())));
            }
        }
    }

    /// `n` slots of `ring` from `from` are changed, by a request of `chain` (0: by a call): a read
    /// or a write of another chain that is yet to be issued finds the one file or the other.
    fn unsure(&mut self, ring: u64, from: u64, n: u64, chain: u64) {
        let of = from..from.saturating_add(n);
        for r in self.reqs.values_mut().filter(|r| r.waits && r.ring == ring && r.chain != chain) {
            r.nameless |= r.file.is_some_and(|k| of.contains(&(k as u64)));
        }
    }

    /// The request `seq` is over: whether it did what it was to do to its slots.
    fn settle(&mut self, slots: Vec<(u64, u32)>, seq: u64, did: Option<bool>) {
        for (ring, k) in slots {
            if let Some(r) = self.rings.get_mut(&ring) {
                r.leave(k, seq, did);
            }
        }
    }

    /// The request `seq` of a chain is over: those before it that asked for no completion are done
    /// (one that failed posts one), and where the chain goes `on` the next is issued.
    fn passed(&mut self, ring: u64, chain: u64, seq: u64, on: bool) {
        let (mut done, mut next) = (Vec::new(), None);
        for (k, r) in self.reqs.iter_mut().filter(|(_, r)| r.ring == ring && r.chain == chain) {
            if r.seq > seq {
                next = next.min(Some((r.seq, *k))).or(Some((r.seq, *k)));
                continue;
            }
            r.waits = false;
            if r.skips {
                done.push((r.seq, std::mem::take(&mut r.slots)));
            }
        }
        done.sort_unstable();
        for (seq, slots) in done {
            self.settle(slots, seq, Some(true));
        }
        if let Some((_, k)) = next.filter(|_| on) {
            self.issued(k);
        }
    }

    /// The request is issued, or may be from here on (`late`).
    fn issued(&mut self, req: u64) {
        let Some(r) = self.reqs.get_mut(&req).filter(|r| !r.late) else { return };
        r.waits = false;
        for (ring, k) in r.slots.iter().filter(|_| r.prompt) {
            let f = self.rings.get_mut(ring).and_then(|g| g.flight.get_mut(k));
            f.into_iter().flat_map(|f| &mut f.todo).filter(|t| t.0 == r.seq).for_each(|t| t.2 = true);
        }
    }

    /// The table of the thread that submitted a request: its own, or, for a thread the trace
    /// saw no fork of (`io_uring`'s SQPOLL thread), its process's.
    fn uring_task(&mut self, h: &Head) -> Task {
        if !self.tasks.contains_key(&h.tid) {
            if let Some(t) = self.tasks.get(&h.pid) {
                return t.clone();
            }
        }
        self.task(h.tid)
    }

    /// A request's file: `fd=` its descriptor, or for a registered file (`REQ_F_FIXED_FILE`)
    /// `fixed=` its index with its path, after the descriptor it was registered from.
    fn uring_file(&mut self, task: &Task, ring: u64, chain: u64, fixed: bool, fd: i32) -> String {
        if !fixed {
            return format!("fd={}", self.fd(task, fd as i64 as u64));
        }
        let f = self.rings.get(&ring).and_then(|r| r.at(fd as u32, chain)).cloned();
        let ann = |p: &Option<String>| p.as_ref().map_or(String::new(), |p| format!("<{}>", annotation(p)));
        match f {
            Some((Some(d), p)) => format!("fd={d}{}, fixed={fd}{}", ann(&p), ann(&p)),
            Some((None, p)) => format!("fixed={fd}{}", ann(&p)),
            None => {
                self.stats.descriptors_unresolved += 1;
                format!("fixed={fd}")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sqe(&mut self, h: Head, ring: u64, req: u64, user_data: u64, flags: u64, fd: i32, opcode: u8, cmd: &[u8; CMD_SIZE], blobs: &[(u8, u8, Vec<u8>)]) -> Result<()> {
        let Some(l) = self.uring.clone() else { return Ok(()) };
        let at = |k: &str, f: &str| l[k][f].as_u64().unwrap_or(0) as usize;
        let i32_at = |o: usize| u32_at(cmd, o.min(CMD_SIZE - 4)) as i32;
        let u64c = |o: usize| u64_at(cmd, o.min(CMD_SIZE - 8));
        self.stats.uring_requests += 1;
        let id = self.take_id();
        let task = self.uring_task(&h);
        let fixed = flags & 1 != 0;
        // the one that had its number is over: its completion lost, but where it asked for none
        // (IOSQE_CQE_SKIP_SUCCESS)
        let old = self.reqs.remove(&req);
        if let Some(old) = &old {
            self.stats.uring_completions_lost += (matches!(old.opcode, 1..=5 | 22 | 23 | 60 | 61) && !old.skips && !old.cut) as u64;
            self.skipped(old);
            if !old.cut {
                if old.linked {
                    self.passed(old.ring, old.chain, old.seq, false);
                }
                self.settle(old.slots.clone(), old.seq, old.skips.then_some(true));
            }
        }
        // IOSQE_IO_LINK, IOSQE_IO_HARDLINK: the next request of the call is of its chain
        let call = self.pending.get(&h.tid).map_or(0, |p| p.ts);
        let chain = self.chains.remove(&ring).filter(|c| (c.1, c.2) == (h.tid, call)).map_or(self.stats.uring_requests, |c| c.0);
        if flags & (1 << 2 | 1 << 3) != 0 {
            self.chains.insert(ring, (chain, h.tid, call));
        }
        let mut a = vec![format!("ring={}", self.ring_name(ring)), format!("id={id}"), format!("op={}", uring_op(opcode))];
        let (mut open, mut close, mut asks, mut nameless) = (None, None, None, false);
        let skips = flags & 1 << 6 != 0;
        match opcode {
            // the reads and writes, vectored (a count of iovecs, `iovcnt`) or not
            1 | 2 | 4 | 5 | 22 | 23 | 49 | 60 | 61 => {
                let slot = self.rings.get(&ring).and_then(|r| r.at(fd as u32, chain)).filter(|_| fixed);
                let named = if fixed { slot.is_some_and(|f| f.1.is_some()) } else { !unnamed_fd(&task, fd as i64 as u64) };
                let slot_path = slot.and_then(|f| f.1.clone());
                // a pipe's or a socket's offset is 0 or -1
                let file = u64c(at("rw", "pos")) as i64 > 0;
                nameless = fixed && slot.is_none();
                if !named && !nameless {
                    *(if file { &mut self.stats.files_unnamed } else { &mut self.stats.calls_unnamed }) += 1;
                }
                a.push(self.uring_file(&task, ring, chain, fixed, fd));
                a.push(format!("off={}", u64c(at("rw", "pos")) as i64));
                let n = u32_at(cmd, at("rw", "len").min(CMD_SIZE - 4));
                let vectored = matches!(opcode, 1 | 2 | 60 | 61);
                // a pipe's or a socket's bytes are in no number; one of no name is counted above;
                // one of no length asks for none, but where the kernel picks the buffer
                // (IOSQE_BUFFER_SELECT)
                let path = if fixed { slot_path } else { task.files.borrow().get(&(fd as i64)).and_then(|f| f.path.clone()) };
                if skips && path.is_some_and(|p| p.starts_with('/')) && (n > 0 || flags & 1 << 5 != 0) {
                    asks = Some((!vectored).then_some(n as u64));
                }
                a.push(if vectored { format!("iovcnt={n}") } else { format!("len={n}") });
                let rwf = u32_at(cmd, at("rw", "flags").min(CMD_SIZE - 4)) as u64;
                if rwf != 0 {
                    a.push(format!("rw_flags={}", bits(rwf, &RWF)));
                }
            }
            IORING_OP_OPENAT | IORING_OP_OPENAT2 => {
                let dfd = i32_at(at("open", "dfd")) as i64 as u64;
                let of = u64c(at("open", "flags"));
                let slot = u32_at(cmd, at("open", "file_slot").min(CMD_SIZE - 4));
                a.push(format!("dirfd={}", self.dirfd(&task, dfd)));
                a.push(format!("path={}", string(0, 1, blobs)));
                a.push(format!("flags={}", open_flags(of)));
                if of & (libc::O_CREAT as u64 | 0o20000000) != 0 || opcode == IORING_OP_OPENAT2 {
                    a.push(format!("mode={}", mode(u64c(at("open", "mode")))));
                }
                if opcode == IORING_OP_OPENAT2 {
                    a.push(format!("resolve={}", hex0(u64c(at("open", "resolve")))));
                }
                if slot != 0 {
                    a.push(format!("file_slot={slot}"));
                }
                let resolve = if opcode == IORING_OP_OPENAT2 { u64c(at("open", "resolve")) } else { 0 };
                let path = str_of(blobs, 0).map(|s| in_root(s, resolve)).and_then(|s| self.opened(h.pid, h.tid, &task, dfd, &s, of, h.ts));
                open = Some((path, of, slot));
            }
            19 => {
                let (cfd, slot) = (i32_at(at("close", "fd")) as i64, u32_at(cmd, at("close", "file_slot").min(CMD_SIZE - 4)));
                if slot != 0 {
                    a.push(format!("file_slot={slot}"));
                    a.push(self.uring_file(&task, ring, chain, true, slot as i32 - 1));
                } else {
                    a.push(format!("fd={}", self.fd(&task, cfd as u64)));
                }
                close = Some((cfd, slot));
            }
            3 => {
                a.push(self.uring_file(&task, ring, chain, fixed, fd));
                let f = i32_at(at("sync", "flags")) as u64;
                a.push(format!("fsync_flags={}", bits(f, &[(1, "IORING_FSYNC_DATASYNC")])));
            }
            IORING_OP_STATX => {
                let dfd = i32_at(at("statx", "dfd")) as i64 as u64;
                a.push(format!("dirfd={}", self.dirfd(&task, dfd)));
                // AT_EMPTY_PATH's "" the kernel may keep as no name at all
                a.push(format!("path={}", if str_of(blobs, 0).is_some() { string(0, 1, blobs) } else { "\"\"".into() }));
                a.push(format!("flags={}", bits(u32_at(cmd, at("statx", "flags").min(CMD_SIZE - 4)) as u64, &AT_FLAGS)));
                a.push(format!("mask={:#x}", u32_at(cmd, at("statx", "mask").min(CMD_SIZE - 4))));
            }
            // the request's descriptor is the kernel's only for an operation that takes a file
            op if uring_takes_file(op) => a.push(self.uring_file(&task, ring, chain, fixed, fd)),
            _ => {}
        }
        // IORING_OP_ACCEPT and IORING_OP_SOCKET, to a descriptor or into a slot
        if let Some(o) = match opcode { 13 => l["accept"]["file_slot"].as_u64(), 45 => l["socket"]["file_slot"].as_u64(), _ => None } {
            open = Some((Some(SOCKET.into()), 0, u32_at(cmd, (o as usize).min(CMD_SIZE - 4))));
        }
        // the slots it changes, and what it leaves there; one of the kernel's choice was empty, and
        // of an open is its result
        let (mut slots, mut left) = (Vec::new(), None);
        match (&open, close) {
            (Some((path, _, slot)), _) if !matches!(*slot, 0 | u32::MAX) => {
                slots.push((ring, slot - 1));
                left = Some((None, path.clone()));
            }
            (_, Some((_, slot))) if slot != 0 => slots.push((ring, slot - 1)),
            _ => {}
        }
        // IORING_OP_MSG_RING's IORING_MSG_SEND_FD: a file of this ring's into a slot of another's
        if let (40, Some(c), Some(d)) = (opcode, l["msg"]["cmd"].as_u64(), l["msg"]["slot"].as_u64()) {
            let slot = u32_at(cmd, d as usize);
            if u32_at(cmd, c as usize) == 1 && !matches!(slot, 0 | u32::MAX) {
                let to = task.files.borrow().get(&(fd as i64)).and_then(|f| f.ring).filter(|_| !fixed);
                slots.extend(self.rings.keys().filter(|k| to.is_none_or(|t| t == **k)).map(|k| (*k, slot - 1)));
            }
        }
        // IORING_OP_FILES_UPDATE: its descriptors are read later, from memory the record has not
        if opcode == 20 {
            match (l["update"]["offset"].as_u64(), l["update"]["nr"].as_u64()) {
                // IORING_FILE_INDEX_ALLOC
                (Some(o), Some(_)) if u32_at(cmd, o as usize) == u32::MAX => {}
                (Some(o), Some(n)) => {
                    // no more than a table holds (IORING_MAX_FIXED_FILES)
                    let (o, n) = (u32_at(cmd, o as usize), u32_at(cmd, n as usize).min(1 << 20));
                    slots.extend((o..o.saturating_add(n)).map(|k| (ring, k)));
                }
                _ => {
                    self.unsure(ring, 0, 1 << 32, chain);
                    self.rings.get_mut(&ring).into_iter().for_each(|r| r.drop_slots(0, 1 << 32));
                }
            }
        }
        let seq = self.stats.uring_requests;
        if let (Some(a), Some(b)) = (slots.iter().map(|s| s.1).min(), slots.iter().map(|s| s.1).max()) {
            for to in slots.iter().map(|s| s.0).collect::<HashSet<_>>() {
                self.unsure(to, a as u64, (b - a) as u64 + 1, chain);
            }
            for (to, k) in &slots {
                self.rings.get_mut(to).into_iter().for_each(|r| r.enter(*k, chain, seq, left.clone()));
            }
        }
        a.push(format!("user_data={user_data:#x}"));
        if asks.is_some() {
            a.push("sqe_flags=IOSQE_CQE_SKIP_SUCCESS".into());
        }
        self.cut()?;
        self.w.write_all(format!("{} {} aeiou_uring_sqe({}) = 0\n", h.tid, self.when(h.ts), a.join(", ")).as_bytes())?;
        // IOSQE_IO_DRAIN, IOSQE_ASYNC
        let late = flags & (1 << 1 | 1 << 4) != 0;
        let prompt = matches!(opcode, 19 | 20);
        let file = (fixed && matches!(opcode, 1 | 2 | 4 | 5 | 22 | 23 | 49 | 60 | 61)).then_some(fd as u32);
        self.reqs.insert(req, Req { id, tid: h.tid, ring, opcode, user_data, skips, seq, chain, hard: flags & 1 << 3 != 0, cut: false, asks, nameless, file, waits: true, late, prompt, linked: seq != chain || flags & (1 << 2 | 1 << 3) != 0, slots, open, close });
        if seq == chain {
            self.issued(req);
        }
        // the number is free again
        self.free_ids.extend(old.map(|o| Reverse(o.id)));
        Ok(())
    }

    /// A request that is over with no completion: what a read or a write that asked for none moved
    /// is not known (one that fails, or moves less than it asked, posts one).
    fn skipped(&mut self, r: &Req) {
        self.stats.uring_files_unknown += (r.nameless && r.skips && !r.cut) as u64;
        if let Some(n) = r.asks.filter(|_| !r.cut) {
            self.stats.uring_skipped += 1;
            self.stats.uring_skipped_bytes += n.unwrap_or(0);
            self.stats.uring_skipped_vectored += n.is_none() as u64;
        }
    }

    /// `fd` of `task` is `f` from here on: a close of the number still in flight, its completion
    /// recorded after, was of the file before (RC5).
    fn takes(&mut self, task: &Task, fd: i64, f: Fd) {
        for r in self.reqs.values_mut().filter(|r| r.close == Some((fd, 0))) {
            if self.tasks.get(&r.tid).is_none_or(|t| Rc::ptr_eq(&t.files, &task.files)) {
                r.close = None;
            }
        }
        task.files.borrow_mut().insert(fd, f);
    }

    fn ring_name(&self, ring: u64) -> String {
        self.rings.get(&ring).and_then(|r| r.fd).map_or("?".to_string(), |f| f.to_string())
    }

    fn cqe(&mut self, h: Head, ring: u64, req: u64, user_data: u64, res: i32, cflags: u32) -> Result<()> {
        let mut req = req;
        if req == OVERFLOWED {
            // the earliest numbered of those with its `user_data`: which it is of several is not known
            let of: Vec<(u64, u64)> = self.reqs.iter().filter(|(_, r)| r.ring == ring && r.user_data == user_data).map(|(k, r)| (r.id, *k)).collect();
            self.stats.uring_completions_lost += (of.len() > 1) as u64;
            req = of.iter().min().map_or(req, |m| m.1);
        }
        let Some(rq) = self.reqs.get(&req).filter(|r| r.ring == ring) else {
            self.stats.uring_completions_unmatched += 1;
            return Ok(());
        };
        let nameless = rq.nameless && res > 0;
        let (seq, chain, linked, on) = (rq.seq, rq.chain, rq.linked, res >= 0 || rq.hard && res != -libc::ECANCELED);
        let (id, tid, opcode, open, close) = (rq.id, rq.tid, rq.opcode, rq.open.clone(), rq.close);
        // it failed, having asked for no completion otherwise: the rest of its chain is not done and
        // has none, but after a hard link, unless the chain was refused whole (ECANCELED)
        if rq.skips && (!rq.hard || res == -libc::ECANCELED) {
            let mut cut = Vec::new();
            for r in self.reqs.values_mut().filter(|r| r.ring == ring && r.chain == chain && r.seq > seq && !r.cut) {
                r.cut = true;
                cut.push((r.seq, std::mem::take(&mut r.slots)));
            }
            for (seq, slots) in cut {
                self.settle(slots, seq, Some(false));
            }
        }
        // one cancelled says nothing of those before it
        if linked && res != -libc::ECANCELED {
            self.passed(ring, chain, seq, on);
        }
        if nameless {
            self.stats.uring_files_unknown += 1;
            self.reqs.get_mut(&req).unwrap().nameless = false;
        }
        // IORING_CQE_F_MORE: the request goes on (a multishot's)
        if cflags & 2 == 0 {
            let slots = self.reqs.remove(&req).map(|r| r.slots).unwrap_or_default();
            // an open that failed left the slot as it was, for those a hard link goes on to as well;
            // a close fails of an empty one
            let did = res >= 0 || open.is_none() && (close.is_none() || res != -libc::ECANCELED);
            for r in self.reqs.values_mut().filter(|r| linked && !did && r.chain == chain && r.seq > seq) {
                r.nameless |= r.file.is_some_and(|k| slots.contains(&(ring, k)));
            }
            self.settle(slots, seq, Some(did));
            self.free_ids.push(Reverse(id));
        }
        let task = self.tasks.get(&tid).cloned().unwrap_or_else(|| self.uring_task(&Head { tid, pid: h.pid, ..h }));
        let mut ret = res.to_string();
        if res < 0 {
            ret = errno_text(-res);
        } else if let Some((path, of, slot)) = open {
            if slot == 0 {
                self.takes(&task, res as i64, Fd { path: path.clone(), cloexec: of & libc::O_CLOEXEC as u64 != 0, ring: None, gone: false });
                if let Some(p) = &path {
                    ret = format!("{res}<{}>", annotation(p));
                }
            } else if slot == u32::MAX {
                // IORING_FILE_INDEX_ALLOC: the slot the kernel chose is the result
                self.unsure(ring, res as u64, 1, chain);
                if let Some(r) = self.rings.get_mut(&ring) {
                    // it was empty: a file known there came after, or before a change not seen
                    match r.fixed.contains_key(&(res as u32)) {
                        true => r.drop_slots(res as u64, 1),
                        false => r.put(res as u32, (None, path)),
                    }
                }
            }
        } else if let Some((cfd, slot)) = close {
            if slot == 0 {
                task.files.borrow_mut().remove(&cfd);
            }
        }
        let _ = opcode;
        let f = bits((cflags & 0xffff) as u64, &[(1, "IORING_CQE_F_BUFFER"), (2, "IORING_CQE_F_MORE"), (4, "IORING_CQE_F_SOCK_NONEMPTY"), (8, "IORING_CQE_F_NOTIF"), (16, "IORING_CQE_F_BUF_MORE")]);
        self.cut()?;
        self.w.write_all(format!("{tid} {} aeiou_uring_cqe(ring={}, id={id}, user_data={user_data:#x}, flags={f}) = {ret}\n", self.when(h.ts), self.ring_name(ring)).as_bytes())?;
        Ok(())
    }

    /// A descriptor as `-yy` prints it.
    fn fd(&mut self, task: &Task, raw: u64) -> String {
        let fd = raw as i32 as i64;
        if fd < 0 {
            return fd.to_string();
        }
        match task.files.borrow().get(&fd) {
            Some(Fd { path: Some(p), .. }) => format!("{fd}<{}>", annotation(p)),
            Some(_) => fd.to_string(),
            None => {
                self.stats.descriptors_unresolved += 1;
                fd.to_string()
            }
        }
    }

    fn dirfd(&mut self, task: &Task, raw: u64) -> String {
        if raw as i32 as i64 == AT_FDCWD {
            return format!("AT_FDCWD<{}>", annotation(&task.cwd.borrow()));
        }
        self.fd(task, raw)
    }

    /// The arguments strace prints before the call returns, and those it prints at its return
    /// (`e`, and what follows it); `exit` is `Some` at the return.
    fn args(&mut self, c: &Call, a: &[u64; 6], blobs: &[(u8, u8, Vec<u8>)], task: &Task, exit: Option<(i64, &[(u8, u8, Vec<u8>)])>) -> (String, String) {
        if c.name == "clone" {
            #[cfg(target_arch = "x86_64")]
            let (ptid, ctid, tls) = (a[2], a[3], a[4]);
            #[cfg(target_arch = "aarch64")]
            let (ptid, tls, ctid) = (a[2], a[3], a[4]);
            return (format!("child_stack={}, flags={}, parent_tid={}, child_tidptr={}, tls={}", ptr(a[1]), clone_names(a[0]), ptr(ptid), ptr(ctid), ptr(tls)), String::new());
        }
        let mut head = Vec::new();
        let mut tail = Vec::new();
        let mut at_exit = false;
        let kinds: Vec<char> = c.kinds.chars().collect();
        for (raw, &k) in kinds.iter().enumerate() {
            if k == '_' {
                continue;
            }
            if k == 'e' {
                at_exit = true;
            }
            // at the return only what strace prints there; the rest was printed at the entry
            if exit.is_some() != at_exit {
                continue;
            }
            let v = a[raw];
            if k == 'm' && matches!(c.name, "open" | "openat") && a[raw - 1] & (libc::O_CREAT as u64 | 0o20000000) == 0 {
                // strace prints the mode only when the open can create
                continue;
            }
            let s = match k {
                'd' => self.fd(task, v),
                // a descriptor the call makes: its path if it was open, never one unresolved
                'n' => match task.files.borrow().get(&(v as i32 as i64)) {
                    Some(Fd { path: Some(p), .. }) => format!("{}<{}>", v as i32, annotation(p)),
                    _ => (v as i32).to_string(),
                },
                'D' => self.dirfd(task, v),
                'p' | 's' if exit.is_none() && blobs.iter().any(|b| b.0 == raw as u8 && b.1 == STR_FAULT) => hole(raw),
                'p' | 's' => string(raw as u8, v, blobs),
                'i' => (v as i64).to_string(),
                'u' => v.to_string(),
                // two the readers go by
                'x' if c.name == "renameat2" => bits(v, &[(1, "RENAME_NOREPLACE"), (2, "RENAME_EXCHANGE"), (4, "RENAME_WHITEOUT")]),
                'x' if c.name == "fcntl" && a[1] as i32 == libc::F_SETFL => open_flags(v),
                'x' => ptr(v),
                'o' => open_flags(v),
                'm' => mode(v),
                'K' => access_mode(v),
                'w' => whence(v),
                'C' => self.clone_args(blobs, v),
                'F' => fcntl_cmd(v),
                'a' => bits(v, &AT_FLAGS),
                'U' => bits(v, &[(0x200, "AT_REMOVEDIR")]),
                'f' => bits(v, &FALLOC),
                'r' => bits(v, &RWF),
                'v' => iovs(blobs, v, a.get(raw + 1).copied().unwrap_or(0)),
                'A' => advice(v),
                'I' => ioctl(v),
                'P' => prot(v),
                'M' => map_flags(v),
                'b' => self.iocbs(blobs, task, v, a[1]),
                'e' => match exit {
                    Some((ret, xb)) => events(xb, v, ret),
                    None => String::new(),
                },
                'H' => match blob(blobs, 2) {
                    Some(b) if b.len() >= 24 => {
                        // as strace: the mode where the open can create or gives one, no `0x` on a 0
                        let (flags, m, resolve) = (u64_at(b, 0), u64_at(b, 8), u64_at(b, 16));
                        let creates = flags & (libc::O_CREAT as u64 | 0o20000000) != 0;
                        let m = if creates || m != 0 { format!(", mode={}", mode(m)) } else { String::new() };
                        format!("{{flags={}{m}, resolve={}}}", open_flags(flags), hex0(resolve))
                    }
                    _ => ptr(v),
                },
                'c' => clone_names(v),
                _ => ptr(v),
            };
            if at_exit { tail.push(s) } else { head.push(s) }
        }
        let mut h = head.join(", ");
        if kinds.contains(&'e') && !h.is_empty() {
            // strace ends the entry's text before what it prints at the return
            h += ", ";
        }
        (h, if exit.is_some() { tail.join(", ") } else { String::new() })
    }

    fn clone_args(&self, blobs: &[(u8, u8, Vec<u8>)], v: u64) -> String {
        match blob(blobs, 0) {
            Some(b) if b.len() >= 64 => format!(
                "{{flags={}, child_tid={}, parent_tid={}, exit_signal={}, stack={}, stack_size={:#x}, tls={}}}",
                clone_names(u64_at(b, 0) & !0xff),
                ptr(u64_at(b, 16)),
                ptr(u64_at(b, 24)),
                match u64_at(b, 32) { 0 => "0".to_string(), s => signal(s as i32) },
                ptr(u64_at(b, 40)),
                u64_at(b, 48),
                ptr(u64_at(b, 56))
            ),
            _ => ptr(v),
        }
    }

    fn iocbs(&mut self, blobs: &[(u8, u8, Vec<u8>)], task: &Task, v: u64, count: u64) -> String {
        if blob(blobs, 2).is_none() {
            return ptr(v);
        }
        let mut out = Vec::new();
        for e in iocb_list(blobs) {
            let (data, rw, op, fd, buf, n, off) = (u64_at(e, 0), u32_at(e, 12), u16_at(e, 16), u32_at(e, 20), u64_at(e, 24), u64_at(e, 32), u64_at(e, 40) as i64);
            let name = match op {
                0 => "PREAD",
                1 => "PWRITE",
                2 => "FSYNC",
                3 => "FDSYNC",
                5 => "POLL",
                6 => "NOOP",
                7 | 8 => {
                    // the iovec array inside a request is not copied: left out, and counted
                    self.stats.vectored_aio_left_out += 1;
                    continue;
                }
                _ => "",
            };
            if op < 2 && unnamed_fd(task, fd as u64) {
                self.stats.files_unnamed += 1;
            }
            let mut s = format!("{{aio_data={data:#x}");
            if rw != 0 {
                s += &format!(", aio_rw_flags={}", bits(rw as u64, &RWF));
            }
            s += &format!(", aio_lio_opcode={}, aio_fildes={}", if name.is_empty() { op.to_string() } else { format!("IOCB_CMD_{name}") }, self.fd(task, fd as u64));
            match op {
                0 | 1 => s += &format!(", aio_buf={}, aio_nbytes={n}, aio_offset={off}", ptr(buf)),
                5 => s += &format!(", aio_buf={}", ptr(buf)),
                _ => {}
            }
            out.push(s + "}");
        }
        if iocb_list(blobs).len() < count as usize {
            out.push("...".into());
        }
        format!("[{}]", out.join(", "))
    }

    /// The state a call's return changes; the path of the descriptor it returned.
    #[allow(clippy::too_many_arguments)]
    fn apply(&mut self, pid: u32, tid: u32, c: &Call, p: &Pending, ret: i64, task: &Task, xblobs: &[(u8, u8, Vec<u8>)]) -> Option<String> {
        if ret < 0 {
            return None;
        }
        let a = &p.args;
        let fd_path = |t: &Task, fd: u64| t.files.borrow().get(&(fd as i32 as i64)).and_then(|f| f.path.clone());
        let fd_gone = |t: &Task, fd: u64| t.files.borrow().get(&(fd as i32 as i64)).is_some_and(|f| f.gone);
        let fd_ring = |t: &Task, fd: u64| t.files.borrow().get(&(fd as i32 as i64)).and_then(|f| f.ring);
        match c.name {
            "open" | "creat" | "openat" | "openat2" => {
                let (dirfd, path, flags) = match c.name {
                    "open" => (AT_FDCWD as u64, str_of(&p.blobs, 0), a[1]),
                    "creat" => (AT_FDCWD as u64, str_of(&p.blobs, 0), (libc::O_CREAT | libc::O_WRONLY | libc::O_TRUNC) as u64),
                    "openat" => (a[0], str_of(&p.blobs, 1), a[2]),
                    _ => (a[0], str_of(&p.blobs, 1), blob(&p.blobs, 2).filter(|b| b.len() >= 8).map_or(0, |b| u64_at(b, 0))),
                };
                let resolve = if c.name == "openat2" { blob(&p.blobs, 2).filter(|b| b.len() >= 24).map_or(0, |b| u64_at(b, 16)) } else { 0 };
                let path = path.map(|s| in_root(s, resolve)).and_then(|s| self.opened(pid, tid, task, dirfd, &s, flags, p.ts));
                self.takes(task, ret, Fd { path: path.clone(), cloexec: flags & libc::O_CLOEXEC as u64 != 0, ring: None, gone: false });
                path
            }
            "dup" | "dup2" | "dup3" => {
                let path = fd_path(task, a[0]);
                let cloexec = c.name == "dup3" && a[2] & libc::O_CLOEXEC as u64 != 0;
                let (ring, gone) = (fd_ring(task, a[0]), fd_gone(task, a[0]));
                self.takes(task, ret, Fd { path: path.clone(), cloexec, ring, gone });
                path
            }
            "fcntl" => {
                let cmd = a[1] as i32;
                if cmd == libc::F_DUPFD || cmd == libc::F_DUPFD_CLOEXEC {
                    let path = fd_path(task, a[0]);
                    let (ring, gone) = (fd_ring(task, a[0]), fd_gone(task, a[0]));
                    self.takes(task, ret, Fd { path: path.clone(), cloexec: cmd == libc::F_DUPFD_CLOEXEC, ring, gone });
                    return path;
                }
                if cmd == libc::F_SETFD {
                    if let Some(f) = task.files.borrow_mut().get_mut(&(a[0] as i32 as i64)) {
                        f.cloexec = a[2] & libc::FD_CLOEXEC as u64 != 0;
                    }
                }
                None
            }
            "ioctl" => {
                // FIOCLEX, FIONCLEX: fcntl's F_SETFD by another name
                if matches!(a[1] as u32, 0x5451 | 0x5450) {
                    if let Some(f) = task.files.borrow_mut().get_mut(&(a[0] as i32 as i64)) {
                        f.cloexec = a[1] as u32 == 0x5451;
                    }
                }
                None
            }
            "unshare" => {
                self.unshare(tid, a[0]);
                None
            }
            "pipe" | "pipe2" | "socketpair" => {
                // two descriptors that name no path, whatever their numbers named before
                let (arg, flags) = match c.name {
                    "socketpair" => (3, a[1]),
                    "pipe2" => (0, a[1]),
                    _ => (0, 0),
                };
                for d in blob(xblobs, arg).unwrap_or(&[]).chunks_exact(4) {
                    // SOCK_CLOEXEC is O_CLOEXEC
                    let kind = if c.name == "socketpair" { SOCKET } else { PIPE };
                    self.takes(task, u32_at(d, 0) as i32 as i64, Fd { path: Some(kind.into()), cloexec: flags & libc::O_CLOEXEC as u64 != 0, ring: None, gone: false });
                }
                None
            }
            "chdir" => {
                if let Some(d) = str_of(&p.blobs, 0).and_then(|s| self.opened(pid, tid, task, AT_FDCWD as u64, &s, 0, p.ts)) {
                    *task.cwd.borrow_mut() = d;
                }
                None
            }
            "rename" | "renameat" | "renameat2" => {
                let ((d, p1), (e, q)) = if c.name == "rename" { ((AT_FDCWD as u64, 0), (AT_FDCWD as u64, 1)) } else { ((a[0], 1), (a[2], 3)) };
                let mut at = |d: u64, i: u8| str_of(&p.blobs, i).and_then(|s| self.resolve(pid, tid, task, d, &s, false, p.ts)).map(|r| r.0);
                if let (Some(from), Some(to)) = (at(d, p1), at(e, q)) {
                    const EXCHANGE: u64 = 2;
                    let exchange = c.name == "renameat2" && a[4] & EXCHANGE != 0;
                    self.renamed(&from, &to, exchange);
                    self.links_renamed(&from, &to, exchange);
                }
                None
            }
            "symlink" | "symlinkat" | "link" | "linkat" => {
                let (d, i) = match c.name {
                    "symlink" | "link" => (AT_FDCWD as u64, 1),
                    "symlinkat" => (a[1], 2),
                    _ => (a[2], 3),
                };
                if let Some((at, _)) = str_of(&p.blobs, i).and_then(|s| self.resolve(pid, tid, task, d, &s, false, p.ts)) {
                    self.link_changed(&at);
                    // a hard link may be one to a symbolic link: as it is found now
                    match str_of(&p.blobs, 0).filter(|_| c.name.starts_with("symlink")) {
                        Some(to) => self.trace_links.insert(at, (Some(to), self.now)),
                        None => self.trace_links.remove(&at),
                    };
                }
                None
            }
            "unlink" | "rmdir" | "unlinkat" => {
                let (d, i) = if c.name == "unlinkat" { (a[0], 1) } else { (AT_FDCWD as u64, 0) };
                if let Some((at, _)) = str_of(&p.blobs, i).and_then(|s| self.resolve(pid, tid, task, d, &s, false, p.ts)) {
                    self.link_changed(&at);
                    if let Some(l) = self.trace_links.get_mut(&at) {
                        *l = (None, self.now);
                    }
                    self.tables().iter().for_each(|t| t.borrow_mut().values_mut().filter(|f| f.path.as_ref() == Some(&at)).for_each(|f| f.gone = true));
                }
                None
            }
            "fchdir" => {
                if let Some(d) = fd_path(task, a[0]) {
                    *task.cwd.borrow_mut() = d;
                }
                None
            }
            "execve" | "execveat" => {
                // the table is the process's own from here, without what closes on exec
                let kept: HashMap<i64, Fd> = task.files.borrow().iter().filter(|(_, f)| !f.cloexec).map(|(k, v)| (*k, v.clone())).collect();
                let t = Task { files: Rc::new(RefCell::new(kept)), cwd: Rc::new(RefCell::new(task.cwd.borrow().clone())), maps: new_maps() };
                // every thread of the process is gone but this one
                self.tasks.insert(tid, t);
                None
            }
            "mmap" => {
                // a file's mapping kept, an anonymous one over it taking its place
                let file = a[3] & libc::MAP_ANONYMOUS as u64 == 0 && (a[4] as i32) >= 0;
                let path = if file { fd_path(task, a[4]) } else { None };
                if let (Some(libs), Some(p)) = (&self.paio, &path) {
                    // a C library the probes are not on: its POSIX AIO is not seen
                    if is_c_library(p) && !libs.contains(p) && !self.stats.posix_aio_libraries_not_traced.contains(p) {
                        self.stats.posix_aio_libraries_not_traced.push(p.clone());
                    }
                }
                task.maps.borrow_mut().map(ret as u64, a[1], path, a[5]);
                None
            }
            "munmap" => {
                task.maps.borrow_mut().unmap(a[0], a[1]);
                None
            }
            "mremap" => {
                task.maps.borrow_mut().remap(a[0], a[1], ret as u64, a[2]);
                None
            }
            "pidfd_getfd" => {
                // another process's descriptor: of what is not known
                self.takes(task, ret, Fd { path: None, cloexec: true, ring: None, gone: false });
                None
            }
            "socket" | "eventfd" | "eventfd2" | "epoll_create" | "epoll_create1" | "accept" | "accept4" | "memfd_create" | "timerfd_create" | "signalfd" | "signalfd4" | "inotify_init" | "inotify_init1" | "io_uring_setup" | "userfaultfd" | "perf_event_open" | "fanotify_init" | "pidfd_open" | "bpf" | "memfd_secret" | "fsopen" | "fsmount" | "fspick" | "open_tree" | "landlock_create_ruleset" | "mq_open" => {
                // a descriptor that names no path
                if c.name != "bpf" {
                    let kind = if matches!(c.name, "socket" | "accept" | "accept4") { SOCKET } else { ANON_INODE };
                    let ring = self.made.remove(&tid).filter(|m| c.name == "io_uring_setup" && m.0 == ret).map(|m| m.1);
                    // the kernel makes a ring's descriptor close on exec, whatever it is asked
                    self.takes(task, ret, Fd { path: Some(kind.into()), cloexec: c.name == "io_uring_setup", ring, gone: false });
                }
                None
            }
            _ => None,
        }
    }

    /// Every descriptor table there is, each once.
    fn tables(&self) -> Vec<Files> {
        let mut seen = HashSet::new();
        self.tasks.values().filter(|t| seen.insert(Rc::as_ptr(&t.files))).map(|t| t.files.clone()).collect()
    }

    /// `from` renamed `to` (`exchange`: each to the other): what is open, mapped, or a working
    /// directory there, or below it, goes by its new name from here, as `-yy` prints it: the
    /// kernel's descriptors hold the file, not the name (2026-12-30).
    fn renamed(&mut self, from: &str, to: &str, exchange: bool) {
        if from == to {
            return;
        }
        let new = |p: &str| {
            let n = crate::strace::moved(p, from, to);
            if exchange { n.or_else(|| crate::strace::moved(p, to, from)) } else { n }
        };
        for t in self.tables() {
            for f in t.borrow_mut().values_mut() {
                let Some(p) = f.path.as_deref() else { continue };
                if !exchange && p == to {
                    f.gone = true;
                } else if let Some(n) = new(p).filter(|_| !f.gone) {
                    f.path = Some(n);
                }
            }
        }
        let mut seen = HashSet::new();
        for c in self.tasks.values().map(|t| &t.cwd).filter(|c| seen.insert(Rc::as_ptr(c))) {
            let n = new(&c.borrow());
            if let Some(n) = n {
                *c.borrow_mut() = n;
            }
        }
        let mut seen = HashSet::new();
        for m in self.tasks.values().map(|t| &t.maps).filter(|m| seen.insert(Rc::as_ptr(m))) {
            for (_, p, _) in m.borrow_mut().0.values_mut() {
                if let Some(n) = new(p) {
                    *p = n;
                }
            }
        }
        let slots = self.rings.values_mut().flat_map(|r| r.fixed.values_mut().chain(r.flight.values_mut().flat_map(|f| f.todo.iter_mut().filter_map(|t| t.1.as_mut()).chain(f.held.as_mut()))));
        for (_, p) in slots {
            if let Some(n) = p.as_deref().and_then(&new) {
                *p = Some(n);
            }
        }
    }

    /// The symbolic links the trace made that a rename moved, as `renamed` has the descriptors.
    fn links_renamed(&mut self, from: &str, to: &str, exchange: bool) {
        if from == to {
            return;
        }
        self.link_changed(from);
        self.link_changed(to);
        let mut take = |at: &str| -> Vec<(String, Option<String>)> { names_below(&self.trace_links, at).into_iter().filter_map(|k| self.trace_links.remove(&k).map(|l| (k, l.0))).collect() };
        let (moved, over) = (take(from), take(to));
        for (k, l) in &moved {
            self.trace_links.insert(k.clone(), (None, self.now));
            self.trace_links.extend(crate::strace::moved(k, from, to).map(|n| (n, (l.clone(), self.now))));
        }
        for (k, l) in over.into_iter().filter(|_| exchange) {
            self.trace_links.extend(crate::strace::moved(&k, to, from).map(|n| (n, (l, self.now))));
        }
    }

    /// The trace changed what is at `at`: a link followed there, or below it, was another before.
    fn link_changed(&mut self, at: &str) {
        for k in names_below(&self.followed, at) {
            self.followed.insert(k, self.now);
        }
    }

    /// The path a call made at `ts` names, as `-yy` would print it: absolute, its directories'
    /// symbolic links resolved as the kernel resolved them then (`link`), and with `follow` one
    /// that is its own last part; `.` and `..` gone; `/proc/self` the traced process's own, and
    /// nothing under `/proc` looked up (it is the converter's own there). `true` with it where a
    /// link on the way led the trace does not say where: it has that link's name.
    fn resolve(&mut self, pid: u32, tid: u32, task: &Task, dirfd: u64, path: &str, follow: bool, ts: u64) -> Option<(String, bool)> {
        let base = if path.starts_with('/') {
            String::new()
        } else if dirfd as i32 as i64 == AT_FDCWD {
            task.cwd.borrow().clone()
        } else {
            task.files.borrow().get(&(dirfd as i32 as i64))?.path.clone()?
        };
        let joined = crate::strace::normpath(&if base.is_empty() { path.to_string() } else { format!("{base}/{path}") });
        let joined = proc_self(&joined, pid, tid);
        if let Some(p) = self.behind_proc(task, pid, tid, &joined) {
            return Some((p, false));
        }
        let in_proc = |p: &str| p == "/proc" || p.starts_with("/proc/");
        if in_proc(&joined) {
            return Some((joined, false));
        }
        // the directory it is named from was resolved when it was opened or entered
        let mut at = base.trim_end_matches('/').to_string();
        let mut parts: Vec<String> = path.split('/').rev().map(str::to_string).collect();
        let (mut links, mut unknown) = (0, false);
        while let Some(c) = parts.pop() {
            if c.is_empty() || c == "." {
                continue;
            }
            if c == ".." {
                at.truncate(at.rfind('/').unwrap_or(0));
                continue;
            }
            let next = format!("{at}/{c}");
            let l = if unknown || links == 40 || in_proc(&next) || parts.is_empty() && !follow { Link::Not } else { self.link(&next, ts) };
            match l {
                // one into `/proc`, the converter's own, keeps its name
                Link::To(to) if !in_proc(&crate::strace::normpath(&if to.starts_with('/') { to.clone() } else { format!("{at}/{to}") })) => {
                    links += 1;
                    if to.starts_with('/') {
                        at.clear();
                    }
                    parts.extend(to.split('/').rev().map(str::to_string));
                }
                l => {
                    unknown |= matches!(l, Link::Unknown);
                    at = next;
                }
            }
        }
        Some((if at.is_empty() { "/".into() } else { at }, unknown))
    }

    /// The file a name under `/proc/PID/fd/N` or `/proc/PID/cwd` leads to: the traced process's
    /// descriptor's, or its directory, and what follows it (RC5). `None` for any other name.
    fn behind_proc(&self, task: &Task, pid: u32, tid: u32, path: &str) -> Option<String> {
        let (of, rest) = path.strip_prefix("/proc/")?.split_once('/')?;
        let of: u32 = of.parse().ok()?;
        let (of, rest) = match rest.strip_prefix("task/").and_then(|r| r.split_once('/')) {
            Some((t, r)) => (t.parse().ok()?, r),
            None => (of, rest),
        };
        let task = if of == pid || of == tid { task } else { self.tasks.get(&of)? };
        let (at, below) = if let Some(n) = rest.strip_prefix("fd/") {
            let (n, below) = n.split_once('/').unwrap_or((n, ""));
            (task.files.borrow().get(&n.parse().ok()?)?.path.clone()?, below)
        } else {
            let below = rest.strip_prefix("cwd")?;
            (task.cwd.borrow().clone(), if below.is_empty() { "" } else { below.strip_prefix('/')? })
        };
        Some(if below.is_empty() { at } else { crate::strace::normpath(&format!("{at}/{below}")) })
    }

    /// The file an open that succeeded at `ts` was of, by `resolve`: that a symbolic link there
    /// leads to, as `-yy` prints it, but where the open follows none; one through a link that led
    /// the trace does not say where has the link's name, and is counted.
    fn opened(&mut self, pid: u32, tid: u32, task: &Task, dirfd: u64, path: &str, flags: u64, ts: u64) -> Option<String> {
        let excl = (libc::O_CREAT | libc::O_EXCL) as u64;
        let follow = flags & libc::O_NOFOLLOW as u64 == 0 && flags & excl != excl;
        let (path, unknown) = self.resolve(pid, tid, task, dirfd, path, follow, ts)?;
        self.stats.links_changed_since_opened += unknown as u64;
        Some(path)
    }

    /// The symbolic link at `at` when a call was made at `ts`: as the trace made it; or, of one it
    /// did not, as it is now (read after the command has ended, never while it runs), where it is
    /// still the one it was: not changed since, by the trace or by its change time (the kernel's,
    /// and a rename sets it; the kernel's own links in `/sys` have the time they were looked at).
    fn link(&mut self, at: &str, ts: u64) -> Link {
        if let Some((to, since)) = self.trace_links.get(at) {
            // changed while the call was under way: it may have met either
            if *since > ts || self.changing(at) {
                return Link::Unknown;
            }
            // moved by something else after the trace's last change of it: as it is now from then on
            if let Some((_, changed, to)) = self.outside.get(at).filter(|o| o.0 == *since) {
                return if *changed + TICK > *since as i128 && *changed + TICK <= ts as i128 { Link::To(to.clone()) } else { Link::Unknown };
            }
            match self.asked.get_mut(at) {
                Some(t) => *t = ts,
                None => drop(self.asked.insert(at.to_string(), ts)),
            }
            return to.clone().map_or(Link::Not, Link::To);
        }
        self.on_disk(at);
        match &self.links[at] {
            None => Link::Not,
            Some((to, changed)) if (at.starts_with("/sys/") || *changed <= ts as i128 + (self.offset * 1e9) as i128) && self.changed.get(at).is_none_or(|c| *c <= ts) => {
                let to = to.clone();
                self.followed.entry(at.to_string()).or_insert(0);
                Link::To(to)
            }
            Some(_) => Link::Unknown,
        }
    }

    /// `links` told of the name `at`.
    fn on_disk(&mut self, at: &str) {
        if !self.links.contains_key(at) {
            if self.links.len() >= LINKS {
                self.links.clear();
            }
            use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
            let l = std::fs::symlink_metadata(at).ok().filter(|m| m.file_type().is_symlink());
            let l = l.and_then(|m| Some((crate::strace::name_text(std::fs::read_link(at).ok()?.as_os_str().as_bytes()), m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128)));
            self.links.insert(at.to_string(), l);
        }
    }

    /// The links a call went through after the trace's last change of them that hold something
    /// else now: another program moved them, another node, or an `io_uring` request. By what they
    /// hold and not their change time alone, which a server's clock may set after the trace's own
    /// change. One moved after the trace's last return says nothing of the calls before it.
    fn moved_outside(&mut self) -> BTreeMap<String, Outside> {
        let mut found = BTreeMap::new();
        for (at, last) in std::mem::take(&mut self.asked) {
            let Some((to, since)) = self.trace_links.get(&at).filter(|l| last >= l.1).cloned() else { continue };
            self.on_disk(&at);
            if let Some((is, changed)) = self.links[&at].as_ref().filter(|l| to.as_ref() != Some(&l.0)) {
                let changed = changed - (self.offset * 1e9) as i128;
                if changed <= self.now as i128 {
                    found.insert(at, (since, changed, is.clone()));
                }
            }
        }
        found
    }

    /// Whether a call under way may be changing the link at `at`, by its name.
    fn changing(&self, at: &str) -> bool {
        let name = |p: &str| p.trim_end_matches('/').rsplit('/').next().map(str::to_string);
        let of = name(at);
        self.pending.values().any(|p| {
            let c = self.call(p.nr).map_or("", |c| c.name);
            matches!(c, "rename" | "renameat" | "renameat2" | "symlink" | "symlinkat" | "unlink" | "unlinkat") && (0..4).any(|i| str_of(&p.blobs, i).is_some_and(|s| name(&s) == of))
        })
    }

    fn ret(&self, c: &Call, ret: i64, path: Option<String>) -> String {
        if (-516..=-512).contains(&ret) {
            // interrupted, to be restarted: strace prints no return value
            return format!("? {}", errno_name((-ret) as i32));
        }
        if (-4095..0).contains(&ret) {
            let e = (-ret) as i32;
            return errno_text(e);
        }
        match c.name {
            "mmap" | "mremap" => format!("{ret:#x}"),
            _ => match path {
                Some(p) => format!("{ret}<{}>", annotation(&p)),
                None => ret.to_string(),
            },
        }
    }
}

/// Whether an `io_uring` operation takes a file (`io_issue_defs`' `needs_file`), so its
/// request's descriptor is the submission's; for any other the kernel leaves it unset.
fn uring_takes_file(op: u8) -> bool {
    matches!(op, 1..=6 | 8..=10 | 13 | 16 | 17 | 22..=24 | 26 | 27 | 29 | 30 | 33 | 34 | 40 | 41 | 43 | 46..=49 | 54..=61)
}

/// Whether a file is a C library a program's POSIX AIO may be in: glibc's `libc.so.6`
/// (before 2.34 a link to `libc-2.33.so` and its like), musl's.
fn is_c_library(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.starts_with("libc.so") || name.starts_with("libc-2.") || name.starts_with("ld-musl-") || name.starts_with("libc.musl-")
}

/// An `io_uring` opcode's name (`include/uapi/linux/io_uring.h`, `enum io_uring_op`, as this
/// box's kernel's BTF lists it to Linux 6.18), its number for a later one.
fn uring_op(op: u8) -> String {
    const OPS: [&str; 63] = [
        "NOP", "READV", "WRITEV", "FSYNC", "READ_FIXED", "WRITE_FIXED", "POLL_ADD", "POLL_REMOVE", "SYNC_FILE_RANGE", "SENDMSG", "RECVMSG", "TIMEOUT", "TIMEOUT_REMOVE", "ACCEPT", "ASYNC_CANCEL", "LINK_TIMEOUT", "CONNECT", "FALLOCATE", "OPENAT", "CLOSE", "FILES_UPDATE",
        "STATX", "READ", "WRITE", "FADVISE", "MADVISE", "SEND", "RECV", "OPENAT2", "EPOLL_CTL", "SPLICE", "PROVIDE_BUFFERS", "REMOVE_BUFFERS", "TEE", "SHUTDOWN", "RENAMEAT", "UNLINKAT", "MKDIRAT", "SYMLINKAT", "LINKAT", "MSG_RING", "FSETXATTR",
        "SETXATTR", "FGETXATTR", "GETXATTR", "SOCKET", "URING_CMD", "SEND_ZC", "SENDMSG_ZC", "READ_MULTISHOT", "WAITID", "FUTEX_WAIT", "FUTEX_WAKE", "FUTEX_WAITV", "FIXED_FD_INSTALL", "FTRUNCATE", "BIND", "LISTEN", "RECV_ZC", "EPOLL_WAIT", "READV_FIXED", "WRITEV_FIXED", "PIPE",
    ];
    match OPS.get(op as usize) {
        Some(n) => format!("IORING_OP_{n}"),
        None => op.to_string(),
    }
}

/// A byte in octal as strace prints it: as short as it is, but three digits before a digit the
/// reader would take for its next (`\0740`, `<` and then `0`).
fn octal(c: u8, next: Option<&u8>) -> String {
    if next.is_some_and(|n| (b'0'..=b'7').contains(n)) { format!("\\{c:03o}") } else { format!("\\{c:o}") }
}

/// A path inside a descriptor's `<...>`, as `-yy` prints it: a quoted string's escapes without
/// the quotes, `<` and `>` in octal so no raw angle bracket is part of it (`strace::fd_path`).
fn annotation(p: &str) -> String {
    let mut s = String::new();
    let b = p.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'\\' => s += "\\\\",
            b'\n' => s += "\\n",
            b'\t' => s += "\\t",
            b'\r' => s += "\\r",
            b'<' | b'>' => s += &octal(c, b.get(i + 1)),
            0x20..=0x7e => s.push(c as char),
            _ => s += &octal(c, b.get(i + 1)),
        }
    }
    s
}

/// `path` as an `openat2` of this `resolve` takes it: under `RESOLVE_IN_ROOT` its `/`, and a `..`
/// past it, are the directory it is opened from (RC5).
fn in_root(path: String, resolve: u64) -> String {
    if resolve & 0x10 == 0 {
        return path;
    }
    match crate::strace::normpath(&format!("/{path}")).trim_start_matches('/') {
        "" => ".".into(),
        p => p.into(),
    }
}

/// `/proc/self` and `/proc/thread-self` as the traced thread's own, and `/dev/fd`, a link there.
fn proc_self(path: &str, pid: u32, tid: u32) -> String {
    for (link, real) in [("/proc/thread-self", format!("/proc/{pid}/task/{tid}")), ("/proc/self", format!("/proc/{pid}")), ("/dev/fd", format!("/proc/{pid}/fd"))] {
        if path == link {
            return real;
        }
        if let Some(rest) = path.strip_prefix(link).filter(|r| r.starts_with('/')) {
            return format!("{real}{rest}");
        }
    }
    path.to_string()
}

/// The elements of a returned call's array the kernel took and the probe did not copy:
/// `io_submit`'s requests taken, a vectored call's segments, `io_getevents`' results.
fn elements_not_copied(c: &Call, p: &Pending, ret: i64, xblobs: &[(u8, u8, Vec<u8>)]) -> u64 {
    if ret < 0 {
        return 0;
    }
    let spec = crate::ebpf::spec(c);
    let copied = |b: &[(u8, u8, Vec<u8>)], arg: u8, size: usize| blob(b, arg).map_or(0, |b| b.len() / size) as u64;
    match (entry_special(spec), exit_special(spec)) {
        (IOCB, _) => (ret as u64).saturating_sub(copied(&p.blobs, 2, IOCB_SIZE)),
        (IOV, _) => p.args[2].saturating_sub(copied(&p.blobs, 1, IOVEC_SIZE)),
        (_, IO_EVENTS) => (ret as u64).saturating_sub(copied(xblobs, 3, IO_EVENT_SIZE)),
        _ => 0,
    }
}

/// `io_submit`'s requests as the probe copied them, each its `struct iocb`.
fn iocb_list(blobs: &[(u8, u8, Vec<u8>)]) -> Vec<&[u8]> {
    blob(blobs, 2).map(|b| b.chunks_exact(IOCB_SIZE).collect()).unwrap_or_default()
}

/// A call's number by its name.
fn nr_of(name: &str) -> Option<u32> {
    calls().iter().flatten().find(|c| c.name == name).map(|c| c.nr)
}

/// A failed request's result as strace prints a call's: `-1 EIO (Input/output error)`.
fn errno_text(e: i32) -> String {
    format!("-1 {} ({})", errno_name(e), errno_message(e))
}

/// An errno's text, `strerror`'s.
pub fn errno_message(e: i32) -> String {
    std::io::Error::from_raw_os_error(e).to_string().split(" (os error").next().unwrap_or("").to_string()
}

fn blob(blobs: &[(u8, u8, Vec<u8>)], arg: u8) -> Option<&[u8]> {
    blobs.iter().find(|b| b.0 == arg && b.1 == BYTES).map(|b| b.2.as_slice())
}

fn str_of(blobs: &[(u8, u8, Vec<u8>)], arg: u8) -> Option<String> {
    blobs.iter().find(|b| b.0 == arg && (b.1 == STR || b.1 == STR_CUT)).map(|b| crate::strace::name_text(&b.2))
}

/// The flags a call that makes a task passes (`clone`, `clone3`, `fork`, `vfork`).
fn clone_flags(nr: u32, a: &[u64; 6], blobs: &[(u8, u8, Vec<u8>)]) -> u64 {
    match calls().get(nr as usize).copied().flatten().map(|c| c.name) {
        Some("clone") => a[0],
        Some("clone3") => blob(blobs, 0).filter(|b| b.len() >= 8).map_or(0, |b| u64_at(b, 0)),
        Some("vfork") => (libc::CLONE_VM | libc::CLONE_VFORK) as u64,
        _ => 0,
    }
}

/// Flags in hex as strace prints them, none as `0`.
fn hex0(v: u64) -> String {
    if v == 0 { "0".into() } else { format!("{v:#x}") }
}

fn ptr(v: u64) -> String {
    if v == 0 { "NULL".into() } else { format!("{v:#x}") }
}

/// A string argument as strace prints it: quoted, escaped, `...` after one cut at `PATH_MAX`;
/// the address when the probe could not read it.
fn string(arg: u8, v: u64, blobs: &[(u8, u8, Vec<u8>)]) -> String {
    if v == 0 {
        return "NULL".into();
    }
    match blobs.iter().find(|b| b.0 == arg && b.1 != BYTES && b.1 != BYTES_FAULT) {
        Some((_, w, data)) if *w == STR || *w == STR_CUT => {
            let mut s = String::from("\"");
            for (i, &c) in data.iter().enumerate() {
                match c {
                    b'"' => s += "\\\"",
                    b'\\' => s += "\\\\",
                    b'\n' => s += "\\n",
                    b'\t' => s += "\\t",
                    b'\r' => s += "\\r",
                    0x0b => s += "\\v",
                    0x0c => s += "\\f",
                    0x20..=0x7e => s.push(c as char),
                    _ => s += &octal(c, data.get(i + 1)),
                }
            }
            s.push('"');
            if *w == STR_CUT {
                s += "...";
            }
            s
        }
        _ => ptr(v),
    }
}

fn bits(v: u64, names: &[(u64, &str)]) -> String {
    if v == 0 {
        return "0".into();
    }
    let mut left = v;
    let mut out = Vec::new();
    for &(b, n) in names {
        if left & b == b && b != 0 {
            out.push(n.to_string());
            left &= !b;
        }
    }
    if left != 0 {
        out.push(format!("{left:#x}"));
    }
    out.join("|")
}

const AT_FLAGS: [(u64, &str); 6] = [(0x100, "AT_SYMLINK_NOFOLLOW"), (0x200, "AT_EACCESS"), (0x400, "AT_SYMLINK_FOLLOW"), (0x800, "AT_NO_AUTOMOUNT"), (0x1000, "AT_EMPTY_PATH"), (0x8000, "AT_RECURSIVE")];
const FALLOC: [(u64, &str); 6] = [(0x1, "FALLOC_FL_KEEP_SIZE"), (0x2, "FALLOC_FL_PUNCH_HOLE"), (0x8, "FALLOC_FL_COLLAPSE_RANGE"), (0x10, "FALLOC_FL_ZERO_RANGE"), (0x20, "FALLOC_FL_INSERT_RANGE"), (0x40, "FALLOC_FL_UNSHARE_RANGE")];
const RWF: [(u64, &str); 7] = [(0x1, "RWF_HIPRI"), (0x2, "RWF_DSYNC"), (0x4, "RWF_SYNC"), (0x8, "RWF_NOWAIT"), (0x10, "RWF_APPEND"), (0x20, "RWF_NOAPPEND"), (0x40, "RWF_ATOMIC")];

/// The open flags as the kernel defines them on this architecture, in the order strace 6.8
/// prints them (`src/xlat/open_mode_flags.in`), which the export keeps.
fn open_flags(v: u64) -> String {
    #[cfg(target_arch = "x86_64")]
    let (direct, largefile, directory, nofollow) = (0o40000u64, 0o100000u64, 0o200000u64, 0o400000u64);
    #[cfg(target_arch = "aarch64")]
    let (direct, largefile, directory, nofollow) = (0o200000u64, 0o400000u64, 0o40000u64, 0o100000u64);
    let (dsync, sync_, tmpfile_) = (0o10000u64, 0o4000000u64, 0o20000000u64);
    let order: [(u64, &str); 20] = [
        (0o100, "O_CREAT"),
        (0o200, "O_EXCL"),
        (0o400, "O_NOCTTY"),
        (0o1000, "O_TRUNC"),
        (0o2000, "O_APPEND"),
        (0o4000, "O_NONBLOCK"),
        (sync_ | dsync, "O_SYNC"),
        (sync_, "__O_SYNC"),
        (dsync, "O_DSYNC"),
        (direct, "O_DIRECT"),
        (largefile, "O_LARGEFILE"),
        (nofollow, "O_NOFOLLOW"),
        (0o1000000, "O_NOATIME"),
        (0o2000000, "O_CLOEXEC"),
        (0o10000000, "O_PATH"),
        (tmpfile_ | directory, "O_TMPFILE"),
        (tmpfile_, "__O_TMPFILE"),
        (directory, "O_DIRECTORY"),
        (0o20000, "FASYNC"),
        (0, ""),
    ];
    let mode = match v & 3 {
        0 => "O_RDONLY",
        1 => "O_WRONLY",
        2 => "O_RDWR",
        _ => "0x3",
    };
    let mut out = vec![mode.to_string()];
    let mut left = v & !3;
    for &(b, n) in order.iter().filter(|o| o.0 != 0) {
        if left & b == b {
            out.push(n.to_string());
            left &= !b;
        }
    }
    if left != 0 {
        out.push(format!("{left:#x}"));
    }
    out.join("|")
}

/// An `access(2)` mode as strace prints it: `F_OK`, `R_OK|W_OK` (contract 0.42).
fn access_mode(v: u64) -> String {
    if v == 0 { "F_OK".into() } else { bits(v, &[(4, "R_OK"), (2, "W_OK"), (1, "X_OK")]) }
}

/// A mode as strace prints it: `0644`, `000`.
fn mode(v: u64) -> String {
    if v == 0 { "000".into() } else { format!("0{:o}", v as u32) }
}

fn whence(v: u64) -> String {
    match v {
        0 => "SEEK_SET",
        1 => "SEEK_CUR",
        2 => "SEEK_END",
        3 => "SEEK_DATA",
        4 => "SEEK_HOLE",
        _ => return v.to_string(),
    }
    .into()
}

fn fcntl_cmd(v: u64) -> String {
    match v as i32 {
        0 => "F_DUPFD",
        1 => "F_GETFD",
        2 => "F_SETFD",
        3 => "F_GETFL",
        4 => "F_SETFL",
        5 => "F_GETLK",
        6 => "F_SETLK",
        7 => "F_SETLKW",
        36 => "F_OFD_GETLK",
        37 => "F_OFD_SETLK",
        38 => "F_OFD_SETLKW",
        1024 => "F_SETLEASE",
        1025 => "F_GETLEASE",
        1030 => "F_DUPFD_CLOEXEC",
        1031 => "F_SETPIPE_SZ",
        1032 => "F_GETPIPE_SZ",
        1033 => "F_ADD_SEALS",
        1034 => "F_GET_SEALS",
        _ => return format!("{v:#x}"),
    }
    .into()
}

fn advice(v: u64) -> String {
    match v {
        0 => "POSIX_FADV_NORMAL",
        1 => "POSIX_FADV_RANDOM",
        2 => "POSIX_FADV_SEQUENTIAL",
        3 => "POSIX_FADV_WILLNEED",
        4 => "POSIX_FADV_DONTNEED",
        5 => "POSIX_FADV_NOREUSE",
        _ => return v.to_string(),
    }
    .into()
}

fn ioctl(v: u64) -> String {
    match v as u32 {
        0x5401 => "TCGETS",
        0x5413 => "TIOCGWINSZ",
        0x541b => "FIONREAD",
        0x5421 => "FIONBIO",
        0x5450 => "FIONCLEX",
        0x5451 => "FIOCLEX",
        0x8008_1272 => "BLKGETSIZE64",
        0x4004_9409 => "FICLONE",
        _ => return format!("{:#x}", v as u32),
    }
    .into()
}

fn prot(v: u64) -> String {
    if v == 0 {
        return "PROT_NONE".into();
    }
    bits(v, &[(1, "PROT_READ"), (2, "PROT_WRITE"), (4, "PROT_EXEC"), (0x0100_0000, "PROT_GROWSDOWN"), (0x0200_0000, "PROT_GROWSUP")])
}

fn map_flags(v: u64) -> String {
    let kind = match v & 0xf {
        1 => "MAP_SHARED",
        2 => "MAP_PRIVATE",
        3 => "MAP_SHARED_VALIDATE",
        _ => "",
    };
    let rest = bits(v & !0xf, &[(0x10, "MAP_FIXED"), (0x20, "MAP_ANONYMOUS"), (0x40, "MAP_32BIT"), (0x100, "MAP_GROWSDOWN"), (0x800, "MAP_DENYWRITE"), (0x1000, "MAP_EXECUTABLE"), (0x2000, "MAP_LOCKED"), (0x4000, "MAP_NORESERVE"), (0x8000, "MAP_POPULATE"), (0x10000, "MAP_NONBLOCK"), (0x20000, "MAP_STACK"), (0x40000, "MAP_HUGETLB"), (0x80000, "MAP_SYNC"), (0x100000, "MAP_FIXED_NOREPLACE")]);
    match (kind, rest.as_str()) {
        ("", r) => r.to_string(),
        (k, "0") => k.to_string(),
        (k, r) => format!("{k}|{r}"),
    }
}

const CLONE: [(u64, &str); 24] = [
    (0x100, "CLONE_VM"),
    (0x200, "CLONE_FS"),
    (0x400, "CLONE_FILES"),
    (0x800, "CLONE_SIGHAND"),
    (0x1000, "CLONE_PIDFD"),
    (0x2000, "CLONE_PTRACE"),
    (0x4000, "CLONE_VFORK"),
    (0x8000, "CLONE_PARENT"),
    (0x10000, "CLONE_THREAD"),
    (0x20000, "CLONE_NEWNS"),
    (0x40000, "CLONE_SYSVSEM"),
    (0x80000, "CLONE_SETTLS"),
    (0x100000, "CLONE_PARENT_SETTID"),
    (0x200000, "CLONE_CHILD_CLEARTID"),
    (0x400000, "CLONE_DETACHED"),
    (0x800000, "CLONE_UNTRACED"),
    (0x1000000, "CLONE_CHILD_SETTID"),
    (0x2000000, "CLONE_NEWCGROUP"),
    (0x4000000, "CLONE_NEWUTS"),
    (0x8000000, "CLONE_NEWIPC"),
    (0x10000000, "CLONE_NEWUSER"),
    (0x20000000, "CLONE_NEWPID"),
    (0x40000000, "CLONE_NEWNET"),
    (0x80000000, "CLONE_IO"),
];

/// clone's flags, its exit signal (the low byte) last as strace prints it.
fn clone_names(v: u64) -> String {
    let sig = (v & 0xff) as i32;
    let mut s = bits(v & !0xff, &CLONE);
    if sig != 0 {
        s = if s == "0" { signal(sig) } else { format!("{s}|{}", signal(sig)) };
    }
    s
}

fn iovs(blobs: &[(u8, u8, Vec<u8>)], v: u64, count: u64) -> String {
    let Some(b) = blob(blobs, 1) else { return ptr(v) };
    let mut out: Vec<String> = b.chunks_exact(IOVEC_SIZE).map(|e| format!("{{iov_base={}, iov_len={}}}", ptr(u64_at(e, 0)), u64_at(e, 8))).collect();
    if count as usize > out.len() {
        out.push("...".into());
    }
    format!("[{}]", out.join(", "))
}

fn events(xblobs: &[(u8, u8, Vec<u8>)], v: u64, ret: i64) -> String {
    if ret < 0 {
        return ptr(v);
    }
    let b = blob(xblobs, 3).unwrap_or(&[]);
    let mut out: Vec<String> = b.chunks_exact(IO_EVENT_SIZE).map(|e| format!("{{data={:#x}, obj={:#x}, res={}, res2={}}}", u64_at(e, 0), u64_at(e, 8), u64_at(e, 16) as i64, u64_at(e, 24) as i64)).collect();
    if ret as usize > out.len() {
        out.push("...".into());
    }
    format!("[{}]", out.join(", "))
}

fn signal(n: i32) -> String {
    const NAMES: [&str; 32] = [
        "0", "SIGHUP", "SIGINT", "SIGQUIT", "SIGILL", "SIGTRAP", "SIGABRT", "SIGBUS", "SIGFPE", "SIGKILL", "SIGUSR1", "SIGSEGV", "SIGUSR2", "SIGPIPE", "SIGALRM", "SIGTERM", "SIGSTKFLT", "SIGCHLD", "SIGCONT", "SIGSTOP", "SIGTSTP", "SIGTTIN",
        "SIGTTOU", "SIGURG", "SIGXCPU", "SIGXFSZ", "SIGVTALRM", "SIGPROF", "SIGWINCH", "SIGIO", "SIGPWR", "SIGSYS",
    ];
    NAMES.get(n as usize).map_or_else(|| format!("SIGRT_{}", n - 32), |s| s.to_string())
}

/// Linux's errno names (asm-generic, the same on x86_64 and aarch64).
fn errno_name(e: i32) -> String {
    const NAMES: [&str; 134] = [
        "0", "EPERM", "ENOENT", "ESRCH", "EINTR", "EIO", "ENXIO", "E2BIG", "ENOEXEC", "EBADF", "ECHILD", "EAGAIN", "ENOMEM", "EACCES", "EFAULT", "ENOTBLK", "EBUSY", "EEXIST", "EXDEV", "ENODEV", "ENOTDIR", "EISDIR", "EINVAL",
        "ENFILE", "EMFILE", "ENOTTY", "ETXTBSY", "EFBIG", "ENOSPC", "ESPIPE", "EROFS", "EMLINK", "EPIPE", "EDOM", "ERANGE", "EDEADLK", "ENAMETOOLONG", "ENOLCK", "ENOSYS", "ENOTEMPTY", "ELOOP", "E41", "ENOMSG", "EIDRM",
        "ECHRNG", "EL2NSYNC", "EL3HLT", "EL3RST", "ELNRNG", "EUNATCH", "ENOCSI", "EL2HLT", "EBADE", "EBADR", "EXFULL", "ENOANO", "EBADRQC", "EBADSLT", "E58", "EBFONT", "ENOSTR", "ENODATA", "ETIME", "ENOSR", "ENONET",
        "ENOPKG", "EREMOTE", "ENOLINK", "EADV", "ESRMNT", "ECOMM", "EPROTO", "EMULTIHOP", "EDOTDOT", "EBADMSG", "EOVERFLOW", "ENOTUNIQ", "EBADFD", "EREMCHG", "ELIBACC", "ELIBBAD", "ELIBSCN", "ELIBMAX", "ELIBEXEC", "EILSEQ",
        "ERESTART", "ESTRPIPE", "EUSERS", "ENOTSOCK", "EDESTADDRREQ", "EMSGSIZE", "EPROTOTYPE", "ENOPROTOOPT", "EPROTONOSUPPORT", "ESOCKTNOSUPPORT", "EOPNOTSUPP", "EPFNOSUPPORT", "EAFNOSUPPORT", "EADDRINUSE",
        "EADDRNOTAVAIL", "ENETDOWN", "ENETUNREACH", "ENETRESET", "ECONNABORTED", "ECONNRESET", "ENOBUFS", "EISCONN", "ENOTCONN", "ESHUTDOWN", "ETOOMANYREFS", "ETIMEDOUT", "ECONNREFUSED", "EHOSTDOWN", "EHOSTUNREACH",
        "EALREADY", "EINPROGRESS", "ESTALE", "EUCLEAN", "ENOTNAM", "ENAVAIL", "EISNAM", "EREMOTEIO", "EDQUOT", "ENOMEDIUM", "EMEDIUMTYPE", "ECANCELED", "ENOKEY", "EKEYEXPIRED", "EKEYREVOKED", "EKEYREJECTED",
        "EOWNERDEAD", "ENOTRECOVERABLE", "ERFKILL", "EHWPOISON",
    ];
    match e {
        512 => "ERESTARTSYS".into(),
        513 => "ERESTARTNOINTR".into(),
        514 => "ERESTARTNOHAND".into(),
        516 => "ERESTART_RESTARTBLOCK".into(),
        524 => "ENOTSUPP".into(),
        _ => NAMES.get(e as usize).map_or_else(|| format!("E{e}"), |s| s.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nr(name: &str) -> u32 {
        calls().iter().flatten().find(|c| c.name == name).unwrap_or_else(|| panic!("{name}")).nr
    }

    fn pad(b: &mut Vec<u8>) {
        while b.len() % 8 != 0 {
            b.push(0);
        }
    }

    fn head(b: &mut Vec<u8>, kind: u16, ts: u64, pid: u32, tid: u32) {
        b.extend_from_slice(&kind.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&ts.to_le_bytes());
        b.extend_from_slice(&pid.to_le_bytes());
        b.extend_from_slice(&tid.to_le_bytes());
    }

    fn done(mut b: Vec<u8>) -> Vec<u8> {
        pad(&mut b);
        let n = b.len() as u16;
        b[2..4].copy_from_slice(&n.to_le_bytes());
        b
    }

    fn blob(b: &mut Vec<u8>, arg: u8, what: u8, data: &[u8]) {
        b.extend_from_slice(&[arg, what]);
        b.extend_from_slice(&(data.len() as u16).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(data);
        pad(b);
    }

    /// What changes a descriptor table without a line of its own, or makes two descriptors at once:
    /// a number used again names no old file (RC2 review, C9).
    #[test]
    fn a_descriptor_used_again_is_not_its_old_file() {
        let start = [enter(1, 10, 10, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/x")]), exit(2, 10, 10, "execve", 0, &[])];
        let fds = |a: i32, b: i32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        let read = |ts: u64, tid: u32, fd: u64| [enter(ts, 10, tid, "read", [fd, 1, 9, 0, 0, 0], &[]), exit(ts + 1, 10, tid, "read", 9, &[])];
        let run = |more: Vec<Vec<u8>>| {
            let r: Vec<Vec<u8>> = start.iter().cloned().chain(more).collect();
            text(&r)
        };
        // 5 is /w/held; what reads of it, or of its number, show after each call
        let shows = |t: &str| t.lines().filter(|l| l.contains("read(")).map(|l| l[l.find('(').unwrap() + 1..l.find(',').unwrap()].to_string()).collect::<Vec<_>>();
        let (t, s) = run([vec![enter(3, 10, 10, "close_range", [3, 9, 0, 0, 0, 0], &[]), exit(4, 10, 10, "close_range", 0, &[]), enter(5, 10, 10, "pipe2", [1, 0, 0, 0, 0, 0], &[]), exit(6, 10, 10, "pipe2", 0, &[(0, BYTES, &fds(5, 6))])], read(7, 10, 5).to_vec()].concat());
        assert_eq!(shows(&t), ["5<pipe:[?]>"], "{t}");
        assert!(!t.contains("close_range") && t.contains("pipe2("), "{t}");
        assert_eq!((s.calls, s.descriptors_unresolved, s.entries_without_exit, s.exits_without_entry), (3, 0, 0, 0));
        // over an open number too (dup2's kernel would close it; a table the trace did not follow)
        let (t, _) = run([vec![enter(3, 10, 10, "socketpair", [1, 1, 0, 1, 0, 0], &[]), exit(4, 10, 10, "socketpair", 0, &[(3, BYTES, &fds(5, 7))])], read(5, 10, 5).to_vec()].concat());
        assert_eq!(shows(&t), ["5<socket:[?]>"], "{t}");
        // refused: nothing closed; marked: closed by the exec
        let (t, _) = run([vec![enter(3, 10, 10, "close_range", [9, 3, 0, 0, 0, 0], &[]), exit(4, 10, 10, "close_range", -22, &[])], read(5, 10, 5).to_vec()].concat());
        assert_eq!(shows(&t), ["5</w/held>"], "{t}");
        for (name, args) in [("close_range", [3, u32::MAX as u64, 4, 0, 0, 0]), ("ioctl", [5, 0x5451, 0, 0, 0, 0])] {
            let (t, s) = run([vec![enter(3, 10, 10, name, args, &[]), exit(4, 10, 10, name, 0, &[])], read(5, 10, 5).to_vec(), vec![enter(7, 10, 10, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/y")]), exit(8, 10, 10, "execve", 0, &[])], read(9, 10, 5).to_vec()].concat());
            assert_eq!(shows(&t), ["5</w/held>", "5"], "{name}: {t}");
            assert_eq!(s.descriptors_unresolved, 1);
        }
        // a thread whose table is its own from its unshare, or from its close_range: what it closes
        // the other keeps
        let thread = [enter(3, 10, 10, "clone", [(libc::CLONE_VM | libc::CLONE_FILES | libc::CLONE_FS | libc::CLONE_THREAD | libc::CLONE_SIGHAND) as u64, 1, 0, 0, 0, 0], &[]), other(FORK, 4, 10, 10, 11, 1, 0), exit(5, 10, 10, "clone", 11, &[])];
        for own in [vec![enter(6, 10, 11, "unshare", [libc::CLONE_FILES as u64, 0, 0, 0, 0, 0], &[]), exit(7, 10, 11, "unshare", 0, &[]), enter(8, 10, 11, "close", [5, 0, 0, 0, 0, 0], &[]), exit(9, 10, 11, "close", 0, &[])], vec![enter(8, 10, 11, "close_range", [5, 5, 2, 0, 0, 0], &[]), exit(9, 10, 11, "close_range", 0, &[])]] {
            let (t, _) = run([thread.to_vec(), own, read(10, 10, 5).to_vec(), read(12, 11, 5).to_vec()].concat());
            assert_eq!(shows(&t), ["5</w/held>", "5"], "{t}");
        }
    }

    /// Every byte printed before every kind of next one reads back, in a string and in a
    /// descriptor's path, and as strace 6.8 prints it (RC2 review, C8).
    #[test]
    fn an_escaped_byte_before_a_digit_reads_back() {
        for (name, printed) in [("a<0", "a\\0740"), ("a<8", "a\\748"), ("a<x", "a\\74x"), ("a\u{1}7", "a\\0017"), ("a\u{1}_7", "a\\1_7"), ("a<", "a\\74")] {
            assert_eq!(annotation(name), printed);
        }
        // not a separator, nor a dot, which the path's normal form takes away
        for c in (1..=0x7fu8).filter(|c| !b"/.".contains(c)) {
            for next in ["", "0", "7", "8", "x"] {
                let name = format!("/d/{}{next}", c as char);
                let t = [
                    enter(1, 10, 10, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/x")]),
                    exit(2, 10, 10, "execve", 0, &[]),
                    enter(3, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, name.as_bytes())]),
                    exit(4, 10, 10, "openat", 7, &[]),
                ];
                let (t, _) = text(&t);
                let l = t.lines().find(|l| l.contains("openat(")).unwrap();
                let quoted = &l[l.find(", \"").unwrap() + 2..l.rfind(", O_RDONLY").unwrap()];
                assert_eq!(crate::strace::c_string(quoted).as_deref(), Some(name.as_str()), "{l}");
                let ret = &l[l.rfind("= 7").unwrap() + 2..l.rfind(" <").unwrap()];
                assert_eq!(crate::strace::fd_arg(ret).1.as_deref(), Some(name.as_str()), "{l}");
            }
        }
    }

    /// An `io_submit` of many requests: their records before the call's own join in its line, one
    /// lost between cuts it, and what the kernel took of an array beyond what was copied is
    /// counted (RC2 review, C6).
    #[test]
    fn an_io_submit_s_chunks_join_and_a_cut_one_is_counted() {
        let cb = |i: u64| -> Vec<u8> {
            let mut b = vec![0u8; IOCB_SIZE];
            b[0..8].copy_from_slice(&i.to_le_bytes());
            b[20..24].copy_from_slice(&5u32.to_le_bytes());
            b[32..40].copy_from_slice(&512u64.to_le_bytes());
            b[40..48].copy_from_slice(&(i * 512).to_le_bytes());
            b
        };
        let cbs = |r: std::ops::Range<u64>| -> Vec<u8> { r.flat_map(cb).collect() };
        let part = |ts: u64, kind: u16, at: u32, nr: u64, data: &[u8]| {
            let mut b = enter(ts, 10, 10, "io_submit", [0xc, nr, 0x100, 0, 0, 0], &[(2, BYTES, data)]);
            b[0..2].copy_from_slice(&kind.to_le_bytes());
            b[28..32].copy_from_slice(&at.to_le_bytes());
            b
        };
        let run = |calls: &[Vec<u8>], ret: i64| {
            let mut r = vec![enter(1, 10, 10, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/x")]), exit(2, 10, 10, "execve", 0, &[])];
            r.extend_from_slice(calls);
            r.push(exit(100, 10, 10, "io_submit", ret, &[]));
            let (t, s) = text(&r);
            (t.lines().find(|l| l.contains("io_submit(")).unwrap().to_string(), s)
        };
        let whole = [part(10, IOCBS, 0, 5, &cbs(0..2)), part(11, IOCBS, 2, 5, &cbs(2..4)), part(12, ENTER, 4, 5, &cbs(4..5))];
        let (l, s) = run(&whole, 5);
        assert!((0..5).all(|i| l.contains(&format!("aio_data={i:#x}, ")) && l.contains(&format!("aio_offset={}}}", i * 512))) && l.ends_with("}]) = 5 <0.000000>") && !l.contains("..."), "{l}");
        assert_eq!((s.calls, s.array_elements_not_copied), (2, 0));
        // the last tail call refused: the entry has none of the rest
        let (l, s) = run(&[whole[0].clone(), whole[1].clone(), part(12, ENTER, 4, 9, &[])], 9);
        assert!(l.contains("aio_data=0x3") && l.contains("}, ...]) = 9"), "{l}");
        assert_eq!(s.array_elements_not_copied, 5);
        // the middle one lost: only the requests whose place is known
        let (l, s) = run(&[whole[0].clone(), whole[2].clone()], 5);
        assert!(l.contains("aio_data=0x1") && !l.contains("aio_data=0x4") && l.contains(", ...]) = 5"), "{l}");
        assert_eq!(s.array_elements_not_copied, 3);
        // the first lost
        let (l, s) = run(&whole[1..], 5);
        assert!(l.contains("[...]) = 5"), "{l}");
        assert_eq!(s.array_elements_not_copied, 5);
        // the kernel took fewer than it was given: what it did not take is not lost
        let (_, s) = run(&[part(12, ENTER, 0, 9, &cbs(0..2))], 2);
        assert_eq!(s.array_elements_not_copied, 0);
        // a readv's segments and an io_getevents' results
        let (_, s) = text(&[
            enter(1, 10, 10, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/x")]),
            exit(2, 10, 10, "execve", 0, &[]),
            enter(3, 10, 10, "readv", [5, 0x100, 3, 0, 0, 0], &[(1, BYTES_FAULT, b"")]),
            exit(4, 10, 10, "readv", 30, &[]),
            enter(5, 10, 10, "io_getevents", [0xc, 1, 8, 0x100, 0, 0], &[]),
            exit(6, 10, 10, "io_getevents", 2, &[(3, BYTES, &[0u8; IO_EVENT_SIZE])]),
        ]);
        assert_eq!(s.array_elements_not_copied, 4);
    }

    /// An entry: `blobs` are (argument, kind, bytes).
    fn enter(ts: u64, pid: u32, tid: u32, name: &str, args: [u64; 6], blobs: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, ENTER, ts, pid, tid);
        b.extend_from_slice(&nr(name).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for a in args {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for (a, w, d) in blobs {
            blob(&mut b, *a, *w, d);
        }
        done(b)
    }

    fn exit(ts: u64, pid: u32, tid: u32, name: &str, ret: i64, blobs: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, EXIT, ts, pid, tid);
        b.extend_from_slice(&nr(name).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&ret.to_le_bytes());
        for (a, w, d) in blobs {
            blob(&mut b, *a, *w, d);
        }
        done(b)
    }

    fn other(kind: u16, ts: u64, pid: u32, tid: u32, a: u32, p: u32, ret: i64) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, kind, ts, pid, tid);
        b.extend_from_slice(&a.to_le_bytes());
        b.extend_from_slice(&p.to_le_bytes());
        b.extend_from_slice(&ret.to_le_bytes());
        done(b)
    }

    fn gap(cpu: u32, lost: u64, first: u64, last: u64) -> Vec<u8> {
        trailing_gaps(&[Loss::default(), Loss::default(), Loss { pending: lost, first, last, total: lost, ..Default::default() }])
            .into_iter()
            .collect::<Vec<u8>>()
            .chunks(48)
            .map(|c| {
                let mut c = c.to_vec();
                c[4..8].copy_from_slice(&cpu.to_le_bytes());
                c
            })
            .next()
            .unwrap()
    }

    /// The text of `records` (any order: the converter sorts them), the process 10 started in
    /// `/w` with descriptor 1 a pipe and 5 a file.
    fn text(records: &[Vec<u8>]) -> (String, Stats) {
        text_of(records, json!({}))
    }

    /// `text` with the header's `uring` (`ebpf::Probes::uring_header`).
    fn text_of(records: &[Vec<u8>], uring: Value) -> (String, Stats) {
        text_with(records, json!({"uring": uring}))
    }

    /// `text` with the header's entries `extra` adds (`uring`, `faults`; one without `traced` left out).
    fn text_with(records: &[Vec<u8>], extra: Value) -> (String, Stats) {
        let uring = extra["uring"].clone();
        // one directory per call: tests run in parallel, and records alike in size are not the same records
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("aeiou-ebpf-text-{}-{}", std::process::id(), CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("syscalls.bin");
        let mut f = MAGIC.to_vec();
        let mut hdr = json!({"arch": crate::ebpf::ARCH, "realtime_minus_monotonic": 1000.0, "seed": 10, "cwd": "/w", "inherited": [{"fd": 1, "target": "pipe:[7]"}, {"fd": 5, "target": "/w/held"}, {"fd": 6}]});
        if uring.get("traced").is_some() {
            hdr["uring"] = uring;
        }
        if extra["faults"].get("traced").is_some() {
            hdr["faults"] = extra["faults"].clone();
        }
        for k in ["aio", "posix_aio"] {
            if extra[k].get("traced").is_some() {
                hdr[k] = extra[k].clone();
            }
        }
        f.extend_from_slice(serde_json::to_string(&hdr).unwrap().as_bytes());
        f.push(b'\n');
        for r in records {
            f.extend_from_slice(r);
        }
        std::fs::write(&bin, f).unwrap();
        let out = d.join("trace.txt");
        let st = convert(&bin, &out, extra["first_touch_why"].as_str()).unwrap();
        let t = std::fs::read_to_string(&out).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        (t, st)
    }

    const S: u64 = 1_000_000_000;
    const FDCWD: u64 = -100i64 as u64;

    fn exec(ts: u64) -> Vec<Vec<u8>> {
        vec![enter(ts, 10, 10, "execve", [0x10, 0x20, 0x30, 0, 0, 0], &[(0, STR, b"/bin/app")]), exit(ts + 1000, 10, 10, "execve", 0, &[])]
    }

    /// The layout of `uring_header`, as a kernel like this box's gives it.
    fn layout() -> Value {
        json!({"traced": true, "layout": {
            "rw": {"pos": 8, "addr": 48, "len": 56, "flags": 60},
            "open": {"dfd": 8, "file_slot": 12, "flags": 24, "mode": 32, "resolve": 40},
            "close": {"fd": 8, "file_slot": 12},
            "accept": {"file_slot": 32},
            "msg": {"cmd": 44, "slot": 52},
            "update": {"nr": 16, "offset": 20},
            "sync": {"len": 8, "off": 16, "flags": 24},
            "statx": {"dfd": 8, "mask": 12, "flags": 16},
        }})
    }

    /// The request's first bytes: `(offset, value, bytes)` set in zeros.
    fn cmd(fields: &[(usize, i64, usize)]) -> [u8; CMD_SIZE] {
        let mut c = [0u8; CMD_SIZE];
        for &(o, v, n) in fields {
            c[o..o + n].copy_from_slice(&v.to_le_bytes()[..n]);
        }
        c
    }

    #[allow(clippy::too_many_arguments)]
    fn sqe(ts: u64, pid: u32, tid: u32, ring: u64, req: u64, user_data: u64, flags: u64, fd: i32, opcode: u8, cmd: [u8; CMD_SIZE], path: Option<&str>) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, URING_SQE, ts, pid, tid);
        for v in [ring, req, user_data, flags] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&fd.to_le_bytes());
        b.extend_from_slice(&[opcode, 0, 0, 0]);
        b.extend_from_slice(&cmd);
        if let Some(p) = path {
            blob(&mut b, 0, STR, p.as_bytes());
        }
        done(b)
    }

    fn uring_call(ts: u64, nr: u32, ret: i64, args: [u64; 6], blobs: &[(u8, u8, &[u8])]) -> Vec<u8> {
        uring_call_of(10, ts, nr, ret, args, blobs)
    }

    fn uring_call_of(pid: u32, ts: u64, nr: u32, ret: i64, args: [u64; 6], blobs: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, URING_CALL, ts, pid, pid);
        b.extend_from_slice(&nr.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&ret.to_le_bytes());
        for a in args {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for (a, w, d) in blobs {
            blob(&mut b, *a, *w, d);
        }
        done(b)
    }

    fn cqe(ts: u64, ring: u64, req: u64, user_data: u64, res: i32, cflags: u32) -> Vec<u8> {
        let mut b = Vec::new();
        // posted from an interrupt: no thread of the command's
        head(&mut b, URING_CQE, ts, 0, 0);
        for v in [ring, req, user_data] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&res.to_le_bytes());
        b.extend_from_slice(&cflags.to_le_bytes());
        done(b)
    }

    /// A fault record: `flags` the `FAULT_FLAG_`s, `ret` the `VM_FAULT_`s (`faults_header`'s values).
    #[allow(clippy::too_many_arguments)]
    fn fault(ts: u64, end: u64, tid: u32, address: u64, vm_start: u64, pgoff: u64, flags: u32, ret: u32) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, FAULT, ts, 10, tid);
        for v in [address, vm_start, pgoff, 77] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in [8u32, flags, ret, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&end.to_le_bytes());
        done(b)
    }

    /// The header's `faults`, with this box's kernel's values.
    fn faults_header() -> Value {
        json!({"traced": true, "gap_ns": 1_000_000, "first_touch": true, "layout": {"page": 4096, "flag_write": 1, "flag_user": 64, "major": 4, "retry": 1024, "error": 0x73}})
    }

    #[test]
    fn faults_print_as_runs_of_one_thread_one_file_one_stride() {
        const M: u64 = 0x7f00_0000_0000;
        const USER: u32 = 64;
        let us = |n: u64| S + n * 1000;
        let mut r = exec(S);
        r.extend([
            enter(us(10), 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"data")]),
            exit(us(11), 10, 10, "openat", 7, &[]),
            // 32 pages of the file from its third (offset 8192), its descriptor closed after
            enter(us(12), 10, 10, "mmap", [0, 32 * 4096, 1, 1, 7, 8192], &[]),
            exit(us(13), 10, 10, "mmap", M as i64, &[]),
            enter(us(14), 10, 10, "close", [7, 0, 0, 0, 0, 0], &[]),
            exit(us(15), 10, 10, "close", 0, &[]),
            // three pages in order, each 2 µs, 10 µs apart: one run at the kernel's offsets
            fault(us(100), us(102), 10, M + 5, M, 2, USER, 0),
            fault(us(110), us(112), 10, M + 4096, M, 2, USER, 0),
            fault(us(120), us(122), 10, M + 8192, M, 2, USER, 4),
            // the next page after a pause past the gap: another run
            fault(us(2200), us(2201), 10, M + 12288, M, 2, USER, 0),
            // a retried fault (the lock dropped to wait for the disk) and its retry: one major fault
            fault(us(2210), us(2300), 10, M + 16384, M, 2, USER, 1024 | 4),
            fault(us(2301), us(2302), 10, M + 16384, M, 2, USER, 0),
            // a store: a run of its own
            fault(us(2310), us(2311), 10, M + 20480, M, 2, USER | 1, 0),
            // another thread of the process shares the mappings
            enter(us(3000), 10, 10, "clone", [0x3d0f00, 0x1000, 0, 0, 0, 0], &[]),
            other(FORK, us(3001), 10, 10, 11, 1, 0),
            exit(us(3002), 10, 10, "clone", 11, &[]),
            fault(us(3010), us(3011), 11, M + 40960, M, 2, USER, 0),
            fault(us(3012), us(3013), 10, M + 45056, M, 2, USER, 0),
            fault(us(3014), us(3015), 11, M + 36864, M, 2, USER, 0),
            // a fault inside a call (a read into the mapping's memory), no FAULT_FLAG_USER
            enter(us(4000), 10, 10, "read", [5, M + 49152, 4096, 0, 0, 0], &[]),
            fault(us(4001), us(4002), 10, M + 49152, M, 2, 0, 0),
            exit(us(4003), 10, 10, "read", 4096, &[]),
            // a fault outside any mapping of a file, and one that failed
            fault(us(5000), us(5001), 10, 0x5000, 0x5000, 0, USER, 0),
            fault(us(5002), us(5003), 10, M + 53248, M, 2, USER, 2),
            // the middle unmapped: a fault there is on no file, one after it still is
            enter(us(6000), 10, 10, "munmap", [M + 65536, 4096, 0, 0, 0, 0], &[]),
            exit(us(6001), 10, 10, "munmap", 0, &[]),
            fault(us(6010), us(6011), 10, M + 65536, M, 2, USER, 0),
            fault(us(6020), us(6021), 10, M + 69632, M + 69632, 2 + 17, USER, 0),
        ]);
        let (t, st) = text_with(&r, json!({"faults": faults_header()}));
        let lines: Vec<&str> = t.lines().filter(|l| l.contains("aeiou_") || l.contains("read(") || l.contains("resumed")).collect();
        assert!(t.lines().next().unwrap().ends_with("--- aeiou: trace format 1, records aeiou_fault ---"), "{t}");
        let want = [
            r#"10 1001.000100 aeiou_fault(path="/w/data", off=8192, stride=4096, count=3, major=1, write=0, in_call=0, page=4096, span_ns=22000, gap_max_ns=8000, addr=0x7f0000000005) = 0 <0.000006>"#,
            r#"10 1001.002200 aeiou_fault(path="/w/data", off=20480, stride=4096, count=2, major=1, write=0, in_call=0, page=4096, span_ns=102000, gap_max_ns=9000, addr=0x7f0000003000) = 0 <0.000093>"#,
            r#"10 1001.002310 aeiou_fault(path="/w/data", off=28672, stride=0, count=1, major=0, write=1, in_call=0, page=4096, span_ns=1000, gap_max_ns=0, addr=0x7f0000005000) = 0 <0.000001>"#,
            r#"11 1001.003010 aeiou_fault(path="/w/data", off=49152, stride=-4096, count=2, major=0, write=0, in_call=0, page=4096, span_ns=5000, gap_max_ns=3000, addr=0x7f000000a000) = 0 <0.000002>"#,
            r#"10 1001.003012 aeiou_fault(path="/w/data", off=53248, stride=0, count=1, major=0, write=0, in_call=0, page=4096, span_ns=1000, gap_max_ns=0, addr=0x7f000000b000) = 0 <0.000001>"#,
        ];
        for (i, w) in want.iter().enumerate() {
            assert!(lines.contains(w), "line {i} missing: {w}\n{t}");
        }
        // the call's fault after its entry, its return resumed
        let call: Vec<&&str> = lines.iter().filter(|l| l.contains("read(") || l.contains("in_call=1") || l.contains("read resumed")).collect();
        assert_eq!(call.len(), 3, "{t}");
        assert!(call[0].ends_with("<unfinished ...>") && call[1].contains("off=57344, stride=0, count=1") && call[1].contains("in_call=1") && call[2].contains("<... read resumed>"), "{t}");
        // what was after the unmapped page is still the file's (its offset the kernel's)
        assert!(t.contains(r#"aeiou_fault(path="/w/data", off=77824, stride=0, count=1"#), "{t}");
        // a thread gone quiet has its run written where it ended, not at the trace's end
        assert!(t.find("11 1001.003010 aeiou_fault").unwrap() < t.find("munmap(").unwrap(), "{t}");
        assert_eq!((st.faults, st.faults_major, st.faults_retried, st.faults_failed, st.faults_unresolved), (13, 2, 1, 1, 2), "{st:?}");
        assert_eq!(st.fault_records, 7, "{t}");
        // runs ordered within each thread
        let tens: Vec<&str> = lines.iter().filter(|l| l.starts_with("10 ") && l.contains("aeiou_fault")).copied().collect();
        assert!(tens.windows(2).all(|w| w[0][3..18] <= w[1][3..18]), "{t}");
    }

    #[test]
    fn faults_are_not_printed_without_the_header_s_layout_and_a_loss_ends_every_run() {
        const M: u64 = 0x7f00_0000_0000;
        let mut r = exec(S);
        r.extend([
            enter(S + 10, 10, 10, "mmap", [0, 8 * 4096, 1, 1, 5, 0], &[]),
            exit(S + 11, 10, 10, "mmap", M as i64, &[]),
            fault(S + 100, S + 101, 10, M, M, 0, 64, 0),
            gap(2, 3, S + 150, S + 160),
            fault(S + 200, S + 201, 10, M + 4096, M, 0, 64, 0),
        ]);
        let (t, st) = text(&r);
        assert!(!t.contains("aeiou_fault") && st.faults == 0, "{t}");
        let (t, st) = text_with(&r, json!({"faults": faults_header()}));
        assert_eq!(st.fault_records, 2, "{t}");
        let at = |s: &str| t.find(s).unwrap();
        assert!(at("off=0, stride=0, count=1") < at("event(s) lost") && at("event(s) lost") < at("off=4096, stride=0, count=1"), "{t}");
        // an anonymous mapping over the file's takes its place
        let mut r = exec(S);
        r.extend([
            enter(S + 10, 10, 10, "mmap", [0, 8 * 4096, 1, 1, 5, 0], &[]),
            exit(S + 11, 10, 10, "mmap", M as i64, &[]),
            enter(S + 12, 10, 10, "mmap", [M, 4096, 3, 0x32, -1i64 as u64, 0], &[]),
            exit(S + 13, 10, 10, "mmap", M as i64, &[]),
            // moved with mremap: the file follows it
            enter(S + 14, 10, 10, "mremap", [M + 4096, 4096, 8192, 3, M + (1 << 20), 0], &[]),
            exit(S + 15, 10, 10, "mremap", (M + (1 << 20)) as i64, &[]),
            fault(S + 100, S + 101, 10, M, M, 0, 64, 0),
            fault(S + 200, S + 201, 10, M + (1 << 20) + 4096, M + (1 << 20), 1, 64, 0),
        ]);
        let (t, st) = text_with(&r, json!({"faults": faults_header()}));
        assert_eq!(st.faults_unresolved, 1, "{t}");
        assert!(t.contains(r#"aeiou_fault(path="/w/held", off=8192, stride=0, count=1"#), "{t}");
    }

    /// The line saying a first touch may not fault: the header's (the check waived), or the
    /// reason the capture found at its end in place of it (the host's fault-around changed).
    #[test]
    fn a_first_touch_that_may_not_fault_is_said_with_its_reason() {
        const M: u64 = 0x7f00_0000_0000;
        let mut r = exec(S);
        r.extend([
            enter(S + 10, 10, 10, "mmap", [0, 8 * 4096, 1, 1, 5, 0], &[]),
            exit(S + 11, 10, 10, "mmap", M as i64, &[]),
            fault(S + 100, S + 101, 10, M, M, 0, 64, 0),
        ]);
        let line = |t: &str| t.lines().find(|l| l.contains("--- aeiou: faults: ")).map(str::to_string);
        let (t, _) = text_with(&r, json!({"faults": faults_header()}));
        assert_eq!(line(&t), None, "{t}");
        let mut waived = faults_header();
        waived["first_touch"] = json!(false);
        let (t, _) = text_with(&r, json!({"faults": waived}));
        assert!(line(&t).unwrap().ends_with(&format!(" --- aeiou: faults: a first touch of a page may not fault ({FAULT_AROUND_WAIVED}) ---")), "{t}");
        let (t, _) = text_with(&r, json!({"faults": faults_header(), "first_touch_why": FAULT_AROUND_CHANGED}));
        let l = line(&t).unwrap();
        assert!(l.ends_with(&format!(" --- aeiou: faults: a first touch of a page may not fault ({FAULT_AROUND_CHANGED}) ---")) && l.contains("changed during the capture"), "{t}");
        // after the header's line, before the first call
        assert!(t.lines().nth(1) == Some(l.as_str()), "{t}");
    }

    /// A descriptor opened again by its name under `/proc/self/fd` or `/dev/fd` is of the
    /// descriptor's file, as `-yy` prints it (RC5: it was `/proc/10/fd/7`, under no root, and
    /// `/dev/fd` the converter's own).
    #[test]
    fn a_file_opened_through_proc_self_fd_has_its_own_name() {
        const FDCWD: u64 = AT_FDCWD as u64;
        let mut r = exec(S);
        let names: [(&[u8], i64); 9] = [
            (b"/w/d/a", 7), (b"/proc/self/fd/7", 8), (b"/dev/fd/7", 8), (b"/proc/thread-self/fd/7", 8), (b"/proc/10/fd/7", 8), (b"/w/d", 9),
            (b"/proc/self/fd/9/b", 8), (b"/proc/self/cwd/c", 8), (b"/proc/self/fd/99", 8),
        ];
        for (i, (n, fd)) in names.into_iter().enumerate() {
            let t = S + 1000 * (i as u64 + 1);
            r.push(enter(t, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, n)]));
            r.push(exit(t + 1, 10, 10, "openat", fd, &[]));
        }
        let (t, _) = text(&r);
        let got: Vec<&str> = t.lines().filter_map(|l| l.split_once(", O_RDONLY) = ")).map(|(_, r)| r.split(" <").next().unwrap()).collect();
        assert_eq!(got, ["7</w/d/a>", "8</w/d/a>", "8</w/d/a>", "8</w/d/a>", "8</w/d/a>", "9</w/d>", "8</w/d/b>", "8</w/c>", "8</proc/10/fd/99>"], "{t}");
    }

    /// `RESOLVE_IN_ROOT` takes the directory for `/` (RC5: `/a` was the host's, under no root).
    #[test]
    fn an_openat2_in_a_root_of_its_own_is_of_a_file_there() {
        let how = |resolve: u64| [0u64.to_le_bytes(), 0u64.to_le_bytes(), resolve.to_le_bytes()].concat();
        let mut r = exec(S);
        r.push(enter(S + 10, 10, 10, "openat", [AT_FDCWD as u64, 1, 0, 0, 0, 0], &[(1, STR, b"/w/d")]));
        r.push(exit(S + 11, 10, 10, "openat", 7, &[]));
        for (i, (n, resolve)) in [(&b"/a"[..], 0x10u64), (b"../../b/c", 0x10), (b"/", 0x10), (b"/a", 0)].into_iter().enumerate() {
            let t = S + 1000 * (i as u64 + 1);
            r.push(enter(t, 10, 10, "openat2", [7, 1, 1, 24, 0, 0], &[(1, STR, n), (2, BYTES, &how(resolve))]));
            r.push(exit(t + 1, 10, 10, "openat2", 8, &[]));
        }
        let (t, _) = text(&r);
        let got: Vec<&str> = t.lines().filter(|l| l.contains("openat2(")).map(|l| l.rsplit_once(") = ").unwrap().1.split(" <").next().unwrap()).collect();
        assert_eq!(got, ["8</w/d/a>", "8</w/d/b/c>", "8</w/d>", "8</a>"], "{t}");
    }

    /// `renameat2`'s flags by their names, which the readers go by (RC5: an exchange, `0x2`, was
    /// read as a rename, and a plain rename's `NULL` as a flag, which no export writes); and
    /// `F_SETFL`'s, which are an open's.
    #[test]
    fn a_renameat2_and_an_f_setfl_print_their_flags_by_name() {
        const FDCWD: u64 = AT_FDCWD as u64;
        let mut r = exec(S);
        for (i, f) in [0u64, 1, 2, 4].into_iter().enumerate() {
            let t = S + 1000 * (i as u64 + 1);
            r.push(enter(t, 10, 10, "renameat2", [FDCWD, 1, FDCWD, 1, f, 0], &[(1, STR, b"/w/d/a"), (3, STR, b"/w/d/b")]));
            r.push(exit(t + 1, 10, 10, "renameat2", 0, &[]));
        }
        r.push(enter(S + 9000, 10, 10, "fcntl", [0, 4, libc::O_APPEND as u64, 0, 0, 0], &[]));
        r.push(exit(S + 9001, 10, 10, "fcntl", 0, &[]));
        let (t, _) = text(&r);
        for want in [r#""/w/d/b", 0) = 0"#, "RENAME_NOREPLACE) = 0", "RENAME_EXCHANGE) = 0", "RENAME_WHITEOUT) = 0", "F_SETFL, O_RDONLY|O_APPEND) = 0"] {
            assert!(t.contains(want), "missing {want}\n{t}");
        }
    }

    /// While an open into a slot is in flight (behind a read of an empty pipe), only its own chain
    /// finds its file there, and once anything else changed the slot nobody knows what it holds
    /// until it is named afresh. Each case is a program whose bytes went to the wrong file.
    #[test]
    fn a_slot_with_an_open_in_flight_is_its_chain_s_alone() {
        const R: u64 = 0xaa00;
        let reg = |t: u64, op: u64, blobs: &[(u8, u8, &[u8])]| uring_call(S + t, NR_IO_URING_REGISTER, 0, [20, op, 0xb000, 1, 0, 0], blobs);
        let a = 7i32.to_le_bytes();
        let files = |t: u64| reg(t, 2, &[(2, BYTES, &a)]);
        let open = |t: u64, req: u64, link: u64, p: &str| sqe(S + t, 10, 10, R, req, req, link, -1, 18, cmd(&[(8, -100, 4), (12, 1, 4)]), Some(p));
        let close = |t: u64, req: u64, link: u64| sqe(S + t, 10, 10, R, req, req, link, -1, 19, cmd(&[(12, 1, 4)]), None);
        let done = |t: u64, req: u64, res: i32| cqe(S + t, R, req, req, res, 0);
        let read = |t: u64, req: u64| vec![read_of(t, req, req, 1, 0, 0), done(t + 1, req, 10)];
        // the names of the reads of slot 0, and whether the capture is complete
        let of = |recs: &[Vec<Vec<u8>>]| {
            let (why, _, t) = of_rings(&[vec![files(10)], recs.concat()].concat(), 2);
            let names: Vec<String> = t.lines().filter(|l| l.contains("op=IORING_OP_READ") && l.contains("fixed=0")).map(|l| l.split_once("fixed=0").unwrap().1.split(',').next().unwrap().to_string()).collect();
            (names.join(" "), why.is_empty())
        };
        let is = |names: &str, complete: bool| (names.to_string(), complete);
        // a read of a pipe holds the open back; then its byte comes
        let later = vec![sqe(S + 11, 10, 10, R, 1, 1, 4, 9, 22, cmd(&[(8, -1, 8), (56, 1, 4)]), None), open(12, 2, 0, "/w/d/b")];
        let now = vec![done(30, 1, 1), done(31, 2, 0)];
        // the slot read meanwhile, and after
        assert_eq!(of(&[later.clone(), read(20, 3), now.clone(), read(32, 4)]), is(" </w/d/b>", false));
        // updated, or unregistered and registered, meanwhile: of no known file until opened afresh
        let update = vec![reg(20, 6, &[(2, BYTES, &[0; 16]), (3, BYTES, &a)])];
        let again = vec![reg(20, 3, &[]), files(21)];
        for mid in [update.clone(), again] {
            assert_eq!(of(&[later.clone(), mid, now.clone(), read(32, 4), vec![open(34, 5, 0, "/w/d/c"), done(35, 5, 0)], read(36, 6)]), is(" </w/d/c>", false));
        }
        // another open meanwhile
        assert_eq!(of(&[later.clone(), vec![open(20, 5, 0, "/w/d/c"), done(21, 5, 0)], now.clone(), read(32, 4)]), is("", false));
        // closed, then an open that fails: not the file before the close
        assert_eq!(of(&[vec![close(11, 1, 4), open(12, 2, 0, "/w/d/no"), done(13, 1, 0), done(14, 2, -2)], read(20, 3)]), is("", false));
        // but the close cancelled with it leaves the file
        assert_eq!(of(&[vec![open(11, 1, 4, "/w/d/no"), close(12, 2, 0), done(13, 1, -2), done(14, 2, -libc::ECANCELED)], read(20, 3)]), is("</w/d/a>", true));
        // a hard link goes on after the open that failed: its read is of the file before
        assert!(!of(&[vec![open(11, 1, 8, "/w/d/no"), read_of(12, 2, 2, 1, 0, 0), done(13, 1, -2), done(14, 2, 10)]]).1);
        // a read held back in its chain, the slot changed before it is issued
        let held = vec![later[0].clone(), read_of(12, 2, 2, 1, 0, 0)];
        assert!(!of(&[held.clone(), update, vec![done(30, 1, 1), done(31, 2, 10)]]).1);
        assert!(of(&[held, vec![done(30, 1, 1), done(31, 2, 10)]]).1);
        // or given to a worker (IOSQE_ASYNC)
        let late = |flags: u64| of(&[vec![read_of(11, 1, 1, 1 | flags, 0, 0), reg(20, 6, &[(2, BYTES, &[0; 16]), (3, BYTES, &a)]), done(30, 1, 10)]]).1;
        assert!(late(0) && !late(1 << 4));
        // open, read, and close, one chain after another, with what skips its completion
        for (o, c) in [(0u64, 0u64), (1 << 6, 0), (0, 1 << 6), (1 << 6, 1 << 6)] {
            let chain = |t: u64, req: u64, p: &str| {
                let mut v = vec![open(t, req, 4 | o, p), read_of(t + 1, req + 1, req + 1, 5, 0, 0), close(t + 2, req + 2, c)];
                v.extend([(o, req, 0), (0, req + 1, 10), (c, req + 2, 0)].into_iter().filter(|d| d.0 == 0).map(|d| done(t + 3, d.1, d.2)));
                v
            };
            // the requests' addresses new, and then used again
            assert_eq!(of(&[chain(11, 1, "/w/d/b"), chain(21, 4, "/w/d/c"), chain(31, 1, "/w/d/b"), chain(41, 4, "/w/d/c")]), is("</w/d/b> </w/d/c> </w/d/b> </w/d/c>", true), "{o} {c}");
        }
    }

    /// A close and an open of one submission: the open is given the closed descriptor, and its
    /// completion may be recorded first (RC5: the close's then took the new file's name away). The
    /// same for a call of another thread, and for a slot of the ring's own files.
    #[test]
    fn a_descriptor_reopened_before_its_closes_completion_keeps_its_new_name() {
        const R: u64 = 0xffff_aa00;
        let us = |n: u64| S + n * 1000;
        let open_at = |slot: i64| cmd(&[(8, -100, 4), (12, slot, 4)]);
        let read = || cmd(&[(8, 0, 8), (56, 10, 4)]);
        let mut r = exec(S);
        r.extend([
            enter(us(10), 10, 10, "io_uring_setup", [64, 0x7ffe, 0, 0, 0, 0], &[]),
            exit(us(11), 10, 10, "io_uring_setup", 4, &[]),
            uring_call(us(11), NR_IO_URING_SETUP, 4, [64, 0x7ffe, 0, 0, 0, 0], &[(0, BYTES, &R.to_le_bytes())]),
            sqe(us(20), 10, 10, R, 0xf1, 0, 0, -100, 18, open_at(0), Some("/w/d/a")),
            cqe(us(21), R, 0xf1, 0, 7, 0),
            sqe(us(22), 10, 10, R, 0xf1, 0, 0, -100, 18, open_at(2), Some("/w/d/s")),
            cqe(us(23), R, 0xf1, 0, 0, 0),
            // descriptor 7 and slot 1, closed and opened again
            sqe(us(30), 10, 10, R, 0xf2, 0, 0, 0, 19, cmd(&[(8, 7, 4)]), None),
            sqe(us(31), 10, 10, R, 0xf3, 0, 0, -100, 18, open_at(0), Some("/w/d/b")),
            cqe(us(32), R, 0xf3, 0, 7, 0),
            cqe(us(33), R, 0xf2, 0, 0, 0),
            sqe(us(34), 10, 10, R, 0xf4, 0, 0, 0, 19, cmd(&[(12, 2, 4)]), None),
            sqe(us(35), 10, 10, R, 0xf5, 0, 0, -100, 18, open_at(2), Some("/w/d/t")),
            cqe(us(36), R, 0xf5, 0, 0, 0),
            cqe(us(37), R, 0xf4, 0, 0, 0),
            sqe(us(38), 10, 10, R, 0xf6, 0, 0, 7, 22, read(), None),
            sqe(us(39), 10, 10, R, 0xf7, 0, 1, 1, 22, read(), None),
            // and by a call, before the close's completion
            sqe(us(40), 10, 10, R, 0xf8, 0, 0, 0, 19, cmd(&[(8, 7, 4)]), None),
            enter(us(41), 10, 10, "openat", [-100i64 as u64, 0, 0, 0, 0, 0], &[(1, STR, b"/w/d/c")]),
            exit(us(42), 10, 10, "openat", 7, &[]),
            cqe(us(43), R, 0xf8, 0, 0, 0),
            sqe(us(44), 10, 10, R, 0xf9, 0, 0, 7, 22, read(), None),
            // a close alone still ends the name
            sqe(us(50), 10, 10, R, 0xfa, 0, 0, 0, 19, cmd(&[(8, 7, 4)]), None),
            cqe(us(51), R, 0xfa, 0, 0, 0),
            sqe(us(52), 10, 10, R, 0xfb, 0, 0, 7, 22, read(), None),
        ]);
        let (t, _) = text_of(&r, layout());
        let reads: Vec<&str> = t.lines().filter_map(|l| l.split_once("op=IORING_OP_READ, ")).map(|(_, r)| r.split(", off").next().unwrap()).collect();
        assert_eq!(reads, ["fd=7</w/d/b>", "fixed=1</w/d/t>", "fd=7</w/d/c>", "fd=7"], "{t}");
    }

    #[test]
    fn io_uring_requests_print_as_aeiou_records_and_read_as_their_calls() {
        const R: u64 = 0xffff_aa00;
        let us = |n: u64| S + n * 1000;
        let rw = |pos: i64, len: i64| cmd(&[(8, pos, 8), (56, len, 4)]);
        let mut r = exec(S);
        r.extend([
            enter(us(10), 10, 10, "io_uring_setup", [64, 0x7ffe, 0, 0, 0, 0], &[]),
            exit(us(11), 10, 10, "io_uring_setup", 4, &[]),
            uring_call(us(11), NR_IO_URING_SETUP, 4, [64, 0x7ffe, 0, 0, 0, 0], &[(0, BYTES, &R.to_le_bytes())]),
            // an open and a read in one enter
            enter(us(20), 10, 10, "io_uring_enter", [4, 2, 0, 0, 0, 8], &[]),
            sqe(us(21), 10, 10, R, 0xf1, 1, 0, -100, 18, cmd(&[(8, -100, 4), (24, 0o102, 8), (32, 0o644, 8)]), Some("d/a")),
            cqe(us(22), R, 0xf1, 1, 7, 0),
            sqe(us(23), 10, 10, R, 0xf2, 7, 0, 7, 22, rw(4096, 131072), None),
            exit(us(24), 10, 10, "io_uring_enter", 2, &[]),
            // descriptor 7 registered as file 0, written by the SQPOLL thread (no fork of it seen)
            enter(us(30), 10, 10, "io_uring_register", [4, 2, 0xb000, 1, 0, 0], &[]),
            exit(us(31), 10, 10, "io_uring_register", 0, &[]),
            uring_call(us(31), NR_IO_URING_REGISTER, 0, [4, 2, 0xb000, 1, 0, 0], &[(2, BYTES, &7i32.to_le_bytes())]),
            sqe(us(32), 10, 99, R, 0xf3, 0, 1, 0, 23, rw(0, 100), None),
            cqe(us(33), R, 0xf2, 7, 131072, 0),
            cqe(us(34), R, 0xf3, 0, -5, 0),
            // a completion of a request the trace never saw submitted
            cqe(us(35), R, 0xf9, 0, 1, 0),
            // a direct open into slot 1 (file_slot 2), then a read of it
            sqe(us(40), 10, 10, R, 0xf4, 0, 0, -100, 18, cmd(&[(8, -100, 4), (12, 2, 4)]), Some("/w/d/b")),
            cqe(us(41), R, 0xf4, 0, 0, 0),
            sqe(us(42), 10, 10, R, 0xf5, 0, 1, 1, 22, rw(0, 10), None),
            cqe(us(43), R, 0xf5, 0, 10, 0),
            // multishot: one request, two completions
            sqe(us(50), 10, 10, R, 0xf6, 0, 0, 7, 49, rw(-1, 0), None),
            cqe(us(51), R, 0xf6, 0, 10, 3),
            cqe(us(52), R, 0xf6, 0, 0, 0),
            // a vectored read, an fdatasync, and a ring the trace saw no setup of
            sqe(us(60), 10, 10, R, 0xf7, 0, 0, 7, 1, rw(0, 2), None),
            cqe(us(61), R, 0xf7, 0, 50, 0),
            sqe(us(62), 10, 10, R, 0xf8, 0, 0, 7, 3, cmd(&[(24, 1, 4)]), None),
            cqe(us(63), R, 0xf8, 0, 0, 0),
            sqe(us(70), 10, 10, 0xcc00, 0xfa, 0, 0, 7, 22, rw(0, 1), None),
            // a statx of a descriptor and one of a path; an unlinkat, whose path no record holds;
            // the request's descriptor of an operation that takes no file is the kernel's leftover
            sqe(us(80), 10, 10, R, 0xfb, 0, 0, 0, 21, cmd(&[(8, 7, 4), (12, 0x7ff, 4), (16, 0x1000, 4)]), Some("")),
            cqe(us(81), R, 0xfb, 0, 0, 0),
            sqe(us(82), 10, 10, R, 0xfc, 0, 0, 0, 21, cmd(&[(8, -100, 4), (12, 0x200, 4)]), Some("d/a")),
            cqe(us(83), R, 0xfc, 0, 0, 0),
            sqe(us(84), 10, 10, R, 0xfd, 0, 0, 0, 36, cmd(&[]), None),
            cqe(us(85), R, 0xfd, 0, 0, 0),
        ]);
        let (t, st) = text_of(&r, layout());
        let lines: Vec<&str> = t.lines().collect();
        assert!(lines[0].starts_with("0 1001.000000 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---"), "{t}");
        for want in [
            "10 1001.000020 io_uring_enter(4<anon_inode:[?]>, 2, 0, NULL, NULL, 8 <unfinished ...>",
            r#"10 1001.000021 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_OPENAT, dirfd=AT_FDCWD</w>, path="d/a", flags=O_RDWR|O_CREAT, mode=0644, user_data=0x1) = 0"#,
            "10 1001.000022 aeiou_uring_cqe(ring=4, id=1, user_data=0x1, flags=0) = 7</w/d/a>",
            "10 1001.000023 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_READ, fd=7</w/d/a>, off=4096, len=131072, user_data=0x7) = 0",
            "10 1001.000024 <... io_uring_enter resumed>) = 2 <0.000004>",
            "99 1001.000032 aeiou_uring_sqe(ring=4, id=2, op=IORING_OP_WRITE, fd=7</w/d/a>, fixed=0</w/d/a>, off=0, len=100, user_data=0x0) = 0",
            "10 1001.000033 aeiou_uring_cqe(ring=4, id=1, user_data=0x7, flags=0) = 131072",
            "99 1001.000034 aeiou_uring_cqe(ring=4, id=2, user_data=0x0, flags=0) = -1 EIO (Input/output error)",
            r#"10 1001.000040 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_OPENAT, dirfd=AT_FDCWD</w>, path="/w/d/b", flags=O_RDONLY, file_slot=2, user_data=0x0) = 0"#,
            "10 1001.000041 aeiou_uring_cqe(ring=4, id=1, user_data=0x0, flags=0) = 0",
            "10 1001.000042 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_READ, fixed=1</w/d/b>, off=0, len=10, user_data=0x0) = 0",
            "10 1001.000050 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_READ_MULTISHOT, fd=7</w/d/a>, off=-1, len=0, user_data=0x0) = 0",
            "10 1001.000051 aeiou_uring_cqe(ring=4, id=1, user_data=0x0, flags=IORING_CQE_F_BUFFER|IORING_CQE_F_MORE) = 10",
            "10 1001.000052 aeiou_uring_cqe(ring=4, id=1, user_data=0x0, flags=0) = 0",
            "10 1001.000060 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_READV, fd=7</w/d/a>, off=0, iovcnt=2, user_data=0x0) = 0",
            "10 1001.000062 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_FSYNC, fd=7</w/d/a>, fsync_flags=IORING_FSYNC_DATASYNC, user_data=0x0) = 0",
            "10 1001.000070 aeiou_uring_sqe(ring=?, id=1, op=IORING_OP_READ, fd=7</w/d/a>, off=0, len=1, user_data=0x0) = 0",
            r#"10 1001.000080 aeiou_uring_sqe(ring=4, id=2, op=IORING_OP_STATX, dirfd=7</w/d/a>, path="", flags=AT_EMPTY_PATH, mask=0x7ff, user_data=0x0) = 0"#,
            r#"10 1001.000082 aeiou_uring_sqe(ring=4, id=2, op=IORING_OP_STATX, dirfd=AT_FDCWD</w>, path="d/a", flags=0, mask=0x200, user_data=0x0) = 0"#,
            "10 1001.000084 aeiou_uring_sqe(ring=4, id=2, op=IORING_OP_UNLINKAT, user_data=0x0) = 0",
        ] {
            assert!(lines.contains(&want), "missing {want}\n{t}");
        }
        assert!(!t.contains("1001.000035"), "{t}");
        assert_eq!((st.uring_requests, st.uring_completions_unmatched, st.uring_in_flight_at_end), (12, 1, 1), "{st:?}");

        // what the readers make of it
        let o = crate::strace::Opts { roots: vec!["/w/d".into()], ..Default::default() };
        let mut tr = crate::strace::Tracer::new(&o, true, None);
        for l in t.lines() {
            tr.line(&format!("{l}\n"));
        }
        tr.finish().unwrap();
        let doc = crate::strace::metrics_document(&tr, &o);
        assert_eq!(doc["total"]["bytes_read"], 131072 + 10 + 10 + 50 + 1, "{}", doc["total"]);
        assert_eq!(doc["total"]["bytes_written"], 0, "{}", doc["total"]);
        assert_eq!(doc["total"]["counts"]["open"], 1, "{}", doc["total"]);
        assert_eq!(doc["total"]["counts"]["fdatasync"], 1, "{}", doc["total"]);
        assert_eq!((&doc["total"]["counts"]["fstat"], &doc["total"]["counts"]["stat"]), (&json!(1), &json!(1)), "{}", doc["total"]);
        assert_eq!(doc["notes"]["not_counted:aeiou_uring_sqe:IORING_OP_UNLINKAT"], 1, "{}", doc["notes"]);
    }

    /// RC3 (2026-12-29): two workers whose rings have one descriptor number each read the files
    /// they registered themselves, whichever way the call's two records come; so does a ring made
    /// at the number of one closed, and a `dup` of a ring is that ring.
    #[test]
    fn a_ring_is_found_in_its_own_process() {
        let us = |n: u64| S + n * 1000;
        let mut r = exec(S);
        r.extend([
            enter(us(10), 10, 10, "clone", [libc::SIGCHLD as u64, 0, 0, 0, 0, 0], &[]),
            other(FORK, us(11), 10, 10, 11, 0, 0),
            exit(us(12), 10, 10, "clone", 11, &[]),
            enter(us(13), 10, 10, "clone", [libc::SIGCHLD as u64, 0, 0, 0, 0, 0], &[]),
            other(FORK, us(14), 10, 10, 12, 0, 0),
            exit(us(15), 10, 10, "clone", 12, &[]),
        ]);
        let mut at = 20;
        let mut t = || {
            at += 1;
            us(at)
        };
        let ring = |r: &mut Vec<Vec<u8>>, t: &mut dyn FnMut() -> u64, pid: u32, key: u64, first: bool| {
            r.push(enter(t(), pid, pid, "io_uring_setup", [64, 0x7ffe, 0, 0, 0, 0], &[]));
            let call = uring_call_of(pid, t(), NR_IO_URING_SETUP, 4, [64, 0x7ffe, 0, 0, 0, 0], &[(0, BYTES, &key.to_le_bytes())]);
            let ret = exit(t(), pid, pid, "io_uring_setup", 4, &[]);
            r.extend(if first { [call, ret] } else { [ret, call] });
        };
        let register = |r: &mut Vec<Vec<u8>>, t: &mut dyn FnMut() -> u64, pid: u32, fd: u64| {
            r.push(uring_call_of(pid, t(), NR_IO_URING_REGISTER, 0, [fd, 2, 0xb000, 1, 0, 0], &[(2, BYTES, &7i32.to_le_bytes())]));
        };
        for (pid, key, name) in [(11, 0x100u64, "a"), (12, 0x200, "b")] {
            r.push(enter(t(), pid, pid, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, name.as_bytes())]));
            r.push(exit(t(), pid, pid, "openat", 7, &[]));
            ring(&mut r, &mut t, pid, key, pid == 11);
        }
        register(&mut r, &mut t, 11, 4);
        register(&mut r, &mut t, 12, 4);
        for (pid, key) in [(11, 0x100u64), (12, 0x200)] {
            r.push(sqe(t(), pid, pid, key, 0xf00 + pid as u64, 0, 1, 0, 22, cmd(&[(56, 4096, 4)]), None));
            r.push(cqe(t(), key, 0xf00 + pid as u64, 0, 4096, 0));
        }
        // worker 11 closes its ring and makes another at its number, registered through a dup
        r.push(enter(t(), 11, 11, "close", [4, 0, 0, 0, 0, 0], &[]));
        r.push(exit(t(), 11, 11, "close", 0, &[]));
        r.push(enter(t(), 11, 11, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"c")]));
        r.push(exit(t(), 11, 11, "openat", 7, &[]));
        ring(&mut r, &mut t, 11, 0x300, false);
        r.push(enter(t(), 11, 11, "dup", [4, 0, 0, 0, 0, 0], &[]));
        r.push(exit(t(), 11, 11, "dup", 9, &[]));
        register(&mut r, &mut t, 11, 9);
        r.push(sqe(t(), 11, 11, 0x300, 0xfff, 0, 1, 0, 22, cmd(&[(56, 4096, 4)]), None));
        r.push(cqe(t(), 0x300, 0xfff, 0, 4096, 0));
        // the map of rings has an order of its own each time
        for _ in 0..8 {
            let (text, _) = text_of(&r, layout());
            let reads: Vec<&str> = text.lines().filter_map(|l| l.split_once("op=IORING_OP_READ, ")?.1.split_once(", off=")).map(|(f, _)| f).collect();
            assert_eq!(reads, ["fd=7</w/a>, fixed=0</w/a>", "fd=7</w/b>, fixed=0</w/b>", "fd=7</w/c>, fixed=0</w/c>"], "{text}");
        }
    }

    /// RC3 (2026-12-29): a thread's end takes its descriptors with it, but a process's first
    /// thread that ends before the others leaves them theirs, and an open in flight its place.
    #[test]
    fn an_ended_threads_descriptors_go_with_it() {
        let us = |n: u64| S + n * 1000;
        let hdr = json!({"arch": crate::ebpf::ARCH, "seed": 10, "cwd": "/w", "inherited": [], "uring": layout()});
        let mut t = Text::new(&hdr, Vec::new());
        let feed = |t: &mut Text<Vec<u8>>, r: &[Vec<u8>]| r.iter().for_each(|b| t.record(decode(b).unwrap()).unwrap());
        feed(&mut t, &exec(S));
        for i in 0..100u32 {
            let at = us(100 + 10 * i as u64);
            feed(&mut t, &[
                enter(at, 10, 10, "clone", [libc::SIGCHLD as u64, 0, 0, 0, 0, 0], &[]),
                other(FORK, at + 1, 10, 10, 100 + i, 0, 0),
                exit(at + 2, 10, 10, "clone", 100 + i as i64, &[]),
                other(GONE, at + 3, 100 + i, 100 + i, 0, 0, 0),
            ]);
        }
        assert_eq!(t.tasks.keys().copied().collect::<Vec<_>>(), [10]);
        feed(&mut t, &[
            enter(us(2000), 10, 10, "clone", [0x3d0f00, 0x1000, 0, 0, 0, 0], &[]),
            other(FORK, us(2001), 10, 10, 11, 1, 0),
            exit(us(2002), 10, 10, "clone", 11, &[]),
            other(GONE, us(2003), 10, 10, 0, 0, 0),
        ]);
        assert!(t.tasks.contains_key(&10) && t.tasks.contains_key(&11));
        feed(&mut t, &[other(GONE, us(2004), 10, 11, 0, 0, 0)]);
        assert!(t.tasks.is_empty(), "{:?}", t.tasks.keys());
    }

    /// 2026-12-30 (RC4): a descriptor, a directory descriptor, a working directory, and a mapping
    /// go by their files' new names after a rename of them or of a directory above, as strace's
    /// `-yy` prints them: under the old ones a checkpoint published by a rename lost its opens. A
    /// file renamed over, or whose name was removed, moves with no later rename of that name.
    #[test]
    fn a_rename_moves_what_is_open_below_it() {
        let mut r = exec(S);
        let mut ts = 2 * S;
        let mut call = |name: &str, args: [u64; 6], paths: &[(u8, &str)], ret: i64| {
            ts += 10;
            let blobs: Vec<(u8, u8, &[u8])> = paths.iter().map(|(a, p)| (*a, STR, p.as_bytes())).collect();
            r.push(enter(ts, 10, 10, name, args, &blobs));
            r.push(exit(ts + 5, 10, 10, name, ret, &[]));
        };
        let creat = (libc::O_CREAT | libc::O_WRONLY) as u64;
        call("openat", [FDCWD, 1, creat, 0o644, 0, 0], &[(1, "ck.tmp/part")], 3);
        call("chdir", [1, 0, 0, 0, 0, 0], &[(0, "/w/ck.tmp")], 0);
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "part"), (1, "part.0")], 0);
        call("renameat", [FDCWD, 1, FDCWD, 2, 0, 0], &[(1, "/w/ck.tmp"), (3, "/w/ck")], 0);
        call("write", [3, 0, 7, 0, 0, 0], &[], 7);
        call("openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, "/w/ck")], 4);
        call("dup", [4, 0, 0, 0, 0, 0], &[], 5);
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/ck"), (1, "/w/ck-1")], 0);
        call("openat", [5, 1, 0, 0, 0, 0], &[(1, "part.0")], 6);
        call("access", [1, 0, 0, 0, 0, 0], &[(0, "part.0")], 0);
        // a failed one moves nothing, nor one of a name that only begins the same
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/ck-1"), (1, "/w/no")], -2);
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/ck"), (1, "/w/no")], 0);
        call("fsync", [6, 0, 0, 0, 0, 0], &[], 0);
        // renamed over, then the name renamed: the old file is not at it
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/new"), (1, "/w/ck-1/part.0")], 0);
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/ck-1/part.0"), (1, "/w/moved")], 0);
        call("fdatasync", [6, 0, 0, 0, 0, 0], &[], 0);
        // exchanged
        call("openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, "/w/x/f")], 7);
        call("openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, "/w/y/f")], 8);
        call("renameat2", [FDCWD, 1, FDCWD, 2, 2, 0], &[(1, "/w/x"), (3, "/w/y")], 0);
        call("close", [7, 0, 0, 0, 0, 0], &[], 0);
        call("close", [8, 0, 0, 0, 0, 0], &[], 0);
        // removed, made again, and that one renamed
        call("openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, "/w/z")], 7);
        call("unlinkat", [FDCWD, 1, 0, 0, 0, 0], &[(1, "/w/z")], 0);
        call("openat", [FDCWD, 1, creat, 0o644, 0, 0], &[(1, "/w/z")], 8);
        call("rename", [1, 2, 0, 0, 0, 0], &[(0, "/w/z"), (1, "/w/z.1")], 0);
        call("close", [7, 0, 0, 0, 0, 0], &[], 0);
        call("close", [8, 0, 0, 0, 0, 0], &[], 0);
        let (t, _) = text(&r);
        for want in [
            "write(3</w/ck/part.0>", "openat(5</w/ck-1>, \"part.0\", O_RDONLY) = 6</w/ck-1/part.0>", "access(\"part.0\"", "fsync(6</w/ck-1/part.0>)", "fdatasync(6</w/ck-1/part.0>)", "close(7</w/y/f>)", "close(8</w/x/f>)", "close(7</w/z>)", "close(8</w/z.1>)",
        ] {
            assert!(t.contains(want), "{want}\n{t}");
        }
        // as the reader has it: one file under two opens, none synthesized
        let mut out = Vec::new();
        crate::export::strace(&|| Ok(Box::new(t.as_bytes())), "/w", &[], None, &mut out).unwrap();
        let lines: Vec<Value> = std::str::from_utf8(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert!(lines[0]["notes"].get("opens_synthesized").is_none(), "{}\n{t}", lines[0]);
        assert_eq!(lines.iter().find(|l| l["op"] == "access").unwrap()["path"], "ck-1/part.0", "{t}");
    }

    /// RC3 (2026-12-29): an open through a symbolic link is of the file it leads to, as strace
    /// names it (a model hub's snapshots, links to blobs), so `--root` on the files' own directory
    /// finds it; a link changed since the open, and an open that follows none, keep the name.
    #[test]
    fn an_open_through_a_link_is_of_its_target() {
        let d = std::env::temp_dir().join(format!("aeiou-ebpf-links-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(d.join("store")).unwrap();
        std::fs::create_dir_all(d.join("cache")).unwrap();
        let d = d.canonicalize().unwrap();
        std::fs::write(d.join("store/blob"), "x").unwrap();
        for (to, at) in [("../store/blob", "cache/model"), ("model", "cache/twice"), ("store", "dir"), ("/proc/self/exe", "cache/self")] {
            let _ = std::fs::remove_file(d.join(at));
            std::os::unix::fs::symlink(to, d.join(at)).unwrap();
        }
        let p = |n: &str| d.join(n).to_str().unwrap().to_string();
        // the header's clock: a record's time is 1000 s of the epoch on, or an hour from now
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let read = |ts: u64, name: &str, flags: i32| {
            let mut r = exec(1);
            r.push(enter(ts, 10, 10, "openat", [FDCWD, 1, flags as u64, 0, 0, 0], &[(1, STR, p(name).as_bytes())]));
            r.push(exit(ts + 10, 10, 10, "openat", 7, &[]));
            r.push(enter(ts + 20, 10, 10, "read", [7, 0x7f00, 4, 0, 0, 0], &[]));
            r.push(exit(ts + 30, 10, 10, "read", 1, &[]));
            let (t, st) = text(&r);
            let l = t.lines().last().unwrap();
            (l[l.find("read(7<").unwrap() + 7..l.find('>').unwrap()].to_string(), st.links_changed_since_opened, t)
        };
        let after = (now + 3600 - 1000) * S;
        let (at, n, t) = read(after, "cache/model", 0);
        assert_eq!((at, n), (p("store/blob"), 0), "{t}");
        // the store as the root finds the read
        let o = crate::strace::Opts { roots: vec![p("store")], ..Default::default() };
        let mut tr = crate::strace::Tracer::new(&o, true, None);
        t.lines().for_each(|l| tr.line(l));
        assert_eq!(crate::strace::metrics_document(&tr, &o)["total"]["bytes_read"], 1, "{t}");
        assert_eq!(read(after, "cache/twice", 0).0, p("store/blob"));
        assert_eq!(read(after, "dir/blob", 0).0, p("store/blob"));
        assert_eq!(read(after, "store/blob", 0).0, p("store/blob"));
        assert_eq!(read(after, "cache/model", libc::O_NOFOLLOW).0, p("cache/model"));
        assert_eq!(read(after, "cache/self", 0).0, p("cache/self"));
        // opened long before the link there now was made
        let (at, n, _) = read(S, "cache/model", 0);
        assert_eq!((at, n), (p("cache/model"), 1));
        // and through a linked directory
        let (at, n, _) = read(S, "dir/blob", 0);
        assert_eq!((at, n), (p("dir/blob"), 1));
        // the kernel's own links, whose change time is of when one looked
        if let Ok(to) = Path::new("/sys/class/net/lo/mtu").canonicalize() {
            let mut r = exec(1);
            r.push(enter(S, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"/sys/class/net/lo/mtu")]));
            r.push(exit(S + 10, 10, 10, "openat", 7, &[]));
            let (t, st) = text(&r);
            assert!(t.contains(&format!("7<{}>", to.display())) && st.links_changed_since_opened == 0, "{t}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// RC13: a link the trace moves (`latest -> step-N`) led where it led when each open was made,
    /// not where it leads at the conversion: by the trace's own `symlink`s and renames; before
    /// the first of them, which shows no target, the open has the link's name, counted, whatever
    /// the link's change time says (a file server's clock may be behind).
    #[test]
    fn an_open_through_a_link_the_trace_moves_is_of_where_it_led_then() {
        let d = std::env::temp_dir().join(format!("aeiou-ebpf-moved-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let d = d.canonicalize().unwrap();
        for s in 1..=5 {
            std::fs::create_dir_all(d.join(format!("step{s}"))).unwrap();
            std::fs::write(d.join(format!("step{s}/m")), "x").unwrap();
        }
        // as the command left it
        std::os::unix::fs::symlink("step3", d.join("latest")).unwrap();
        let p = |n: &str| d.join(n).to_str().unwrap().to_string();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        // long before the link there now was made, and after it by its server's clock
        for start in [2 * S, (now + 3600 - 1000) * S] {
            let mut r = exec(1);
            let mut ts = start;
            let mut call = |name: &str, args: [u64; 6], paths: &[(u8, &str)], ret: i64| {
                ts += 10;
                let blobs: Vec<(u8, u8, &[u8])> = paths.iter().map(|(a, p)| (*a, STR, p.as_bytes())).collect();
                r.push(enter(ts, 10, 10, name, args, &blobs));
                r.push(exit(ts + 5, 10, 10, name, ret, &[]));
            };
            let at = [FDCWD, 1, 0, 0, 0, 0];
            call("openat", at, &[(1, &p("latest/m"))], 20);
            call("symlink", [1, 2, 0, 0, 0, 0], &[(0, "step2"), (1, &p("latest.tmp"))], 0);
            call("rename", [1, 2, 0, 0, 0, 0], &[(0, &p("latest.tmp")), (1, &p("latest"))], 0);
            call("openat", at, &[(1, &p("latest/m"))], 21);
            call("chdir", [1, 0, 0, 0, 0, 0], &[(0, &p("latest"))], 0);
            // one that fails moves nothing
            call("symlinkat", [1, FDCWD, 2, 0, 0, 0], &[(0, "step5"), (2, &p("latest"))], -17);
            call("openat", at, &[(1, &p("latest/../latest/m"))], 22);
            call("symlinkat", [1, FDCWD, 2, 0, 0, 0], &[(0, "step3"), (2, &p("CuX"))], 0);
            call("renameat", [FDCWD, 1, FDCWD, 2, 0, 0], &[(1, &p("CuX")), (3, &p("latest"))], 0);
            call("openat", at, &[(1, &p("latest/m"))], 23);
            call("openat", at, &[(1, "m")], 24);
            // removed and made again; a directory of links renamed; two names exchanged
            call("unlink", [1, 0, 0, 0, 0, 0], &[(0, &p("latest"))], 0);
            call("symlink", [1, 2, 0, 0, 0, 0], &[(0, &p("step4")), (1, &p("latest"))], 0);
            call("openat", at, &[(1, &p("latest/m"))], 25);
            call("symlink", [1, 2, 0, 0, 0, 0], &[(0, "../step1"), (1, &p("t.tmp/cur"))], 0);
            call("rename", [1, 2, 0, 0, 0, 0], &[(0, &p("t.tmp")), (1, &p("t"))], 0);
            call("openat", at, &[(1, &p("t/cur/m"))], 26);
            call("renameat2", [FDCWD, 1, FDCWD, 2, 2, 0], &[(1, &p("t/cur")), (3, &p("latest"))], 0);
            call("openat", at, &[(1, &p("t/cur/m"))], 27);
            // the link as the command left it
            call("symlink", [1, 2, 0, 0, 0, 0], &[(0, "step3"), (1, &p("n"))], 0);
            call("rename", [1, 2, 0, 0, 0, 0], &[(0, &p("n")), (1, &p("latest"))], 0);
            call("openat", at, &[(1, &p("latest/m"))], 28);
            let (t, st) = text(&r);
            for (fd, want) in [(20, "latest/m"), (21, "step2/m"), (22, "step2/m"), (23, "step3/m"), (24, "step2/m"), (25, "step4/m"), (26, "step1/m"), (27, "step4/m"), (28, "step3/m")] {
                assert!(t.contains(&format!(" = {fd}<{}>", p(want))), "{fd} {want}\n{t}");
            }
            assert_eq!(st.links_changed_since_opened, 1, "{t}");
        }
        // made by the trace, and moved by another program after: the disk's link, from its change
        // on; between the two, not known. One moved after the capture's end changes no name
        let (made, mid, late) = ((now - 1100) * S, (now - 1050) * S, (now - 1000 + 3600) * S);
        for (to, opens, names, n) in [("step1", vec![mid, late], vec!["latest/m", "step3/m"], 1), ("step1", vec![mid], vec!["step1/m"], 0), ("step3", vec![mid, late], vec!["step3/m", "step3/m"], 0)] {
            let mut r = exec(1);
            r.push(enter(made, 10, 10, "symlink", [1, 2, 0, 0, 0, 0], &[(0, STR, to.as_bytes()), (1, STR, p("latest").as_bytes())]));
            r.push(exit(made + 1, 10, 10, "symlink", 0, &[]));
            for (i, t) in opens.iter().enumerate() {
                r.push(enter(*t, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, p("latest/m").as_bytes())]));
                r.push(exit(t + 1, 10, 10, "openat", 30 + i as i64, &[]));
            }
            let (t, st) = text(&r);
            for (i, want) in names.iter().enumerate() {
                assert!(t.contains(&format!(" = {}<{}>", 30 + i, p(want))), "{to} {i} {want}\n{t}");
            }
            assert_eq!(st.links_changed_since_opened, n, "{t}");
        }
        // the kernel's stamp up to a tick before the trace's own change that it came after
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::symlink_metadata(d.join("latest")).unwrap();
        let stamp = (m.ctime() as u64 - 1000) * S + m.ctime_nsec() as u64;
        let mut r = exec(1);
        r.push(enter(stamp + 1_000_000, 10, 10, "symlink", [1, 2, 0, 0, 0, 0], &[(0, STR, b"step1"), (1, STR, p("latest").as_bytes())]));
        r.push(exit(stamp + 1_000_100, 10, 10, "symlink", 0, &[]));
        for (fd, t) in [(40, stamp + 5_000_000), (41, stamp + 11_000_000)] {
            r.push(enter(t, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, p("latest/m").as_bytes())]));
            r.push(exit(t + 1, 10, 10, "openat", fd, &[]));
        }
        let (t, st) = text(&r);
        assert!(t.contains(&format!("40<{}>", p("latest/m"))) && t.contains(&format!("41<{}>", p("step3/m"))) && st.links_changed_since_opened == 1, "{t}");
        // moved by one thread while another opens through it: which it was of is not known
        for (from, to) in [(S + 40, S + 50), (S + 48, S + 70), (S + 30, S + 70)] {
            let link = |ts, t: &str| [enter(ts, 10, 10, "symlink", [1, 2, 0, 0, 0, 0], &[(0, STR, t.as_bytes()), (1, STR, p(t).replace("step", "l").as_bytes())]), exit(ts + 1, 10, 10, "symlink", 0, &[])];
            let mut r = exec(1);
            r.push(other(FORK, 2, 10, 10, 11, 10, 0));
            r.extend(link(S, "step1"));
            r.extend(link(S + 2, "step2"));
            r.push(enter(from, 10, 10, "rename", [1, 2, 0, 0, 0, 0], &[(0, STR, p("l2").as_bytes()), (1, STR, p("l1").as_bytes())]));
            r.push(exit(to, 10, 10, "rename", 0, &[]));
            r.push(enter(S + 45, 10, 11, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, p("l1/m").as_bytes())]));
            r.push(exit(S + 55, 10, 11, "openat", 9, &[]));
            r.push(enter(S + 80, 10, 11, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, p("l1/m").as_bytes())]));
            r.push(exit(S + 85, 10, 11, "openat", 8, &[]));
            let (t, st) = text(&r);
            assert!(t.contains(&format!("9<{}>", p("l1/m"))) && t.contains(&format!("8<{}>", p("step2/m"))), "{t}");
            assert_eq!(st.links_changed_since_opened, 1, "{t}");
        }
    }

    #[test]
    fn calls_print_as_strace_prints_them() {
        let mut r = vec![
            // before the exec: the capture's own, left out
            exit(S / 2, 10, 10, "read", 1, &[]),
            enter(S / 2 + 1, 10, 10, "close", [9, 0, 0, 0, 0, 0], &[]),
            exit(S / 2 + 2, 10, 10, "close", 0, &[]),
        ];
        r.extend(exec(S));
        r.extend([
            enter(2 * S, 10, 10, "openat", [FDCWD, 0x1, 0o2000000 | 0o100 | 1, 0o644, 0, 0], &[(1, STR, b"sub/../f \"q\"\n\x01")]),
            exit(2 * S + 5000, 10, 10, "openat", 3, &[]),
            enter(3 * S, 10, 10, "openat", [FDCWD, 0x1, 0, 0o777, 0, 0], &[(1, STR, b"/nope")]),
            exit(3 * S + 10, 10, 10, "openat", -2, &[]),
            enter(4 * S, 10, 10, "pread64", [3, 0x7f00, 4096, 8192, 0, 0], &[]),
            exit(4 * S + 10, 10, 10, "pread64", 4096, &[]),
            enter(5 * S, 10, 10, "lseek", [5, 100, 1, 0, 0, 0], &[]),
            exit(5 * S + 10, 10, 10, "lseek", 100, &[]),
            enter(6 * S, 10, 10, "write", [1, 0x7f00, 3, 0, 0, 0], &[]),
            exit(6 * S + 10, 10, 10, "write", 3, &[]),
            enter(7 * S, 10, 10, "mmap", [0, 8192, 1, 2, 3, 0], &[]),
            exit(7 * S + 10, 10, 10, "mmap", 0x7f12_3400_0000, &[]),
            enter(8 * S, 10, 10, "close", [3, 0, 0, 0, 0, 0], &[]),
            exit(8 * S + 10, 10, 10, "close", 0, &[]),
            enter(9 * S, 10, 10, "read", [3, 0x7f00, 1, 0, 0, 0], &[]),
            exit(9 * S + 10, 10, 10, "read", -9, &[]),
            enter(10 * S, 10, 10, "unlinkat", [FDCWD, 1, 0x200, 0, 0, 0], &[(1, STR, b"d")]),
            exit(10 * S + 10, 10, 10, "unlinkat", 0, &[]),
            enter(11 * S, 10, 10, "newfstatat", [FDCWD, 1, 0x7fff, 0x1000, 0, 0], &[(1, STR_FAULT, b"")]),
            exit(11 * S + 10, 10, 10, "newfstatat", 0, &[(1, STR, b"")]),
            enter(12 * S, 10, 10, "wait4", [4, 0, 0, 0, 0, 0], &[]),
            exit(12 * S + 10, 10, 10, "wait4", -512, &[]),
            enter(13 * S, 10, 10, "exit_group", [3, 0, 0, 0, 0, 0], &[]),
            other(GONE, 13 * S + 10, 10, 10, 0, 0, 3 << 8),
        ]);
        let (t, st) = text(&r);
        let lines: Vec<&str> = t.lines().collect();
        assert!(lines[0].starts_with("10 1001.000000 execve(\"/bin/app\", 0x20, 0x30) = 0 <0.000001>"), "{t}");
        assert_eq!(lines[1], r#"10 1002.000000 openat(AT_FDCWD</w>, "sub/../f \"q\"\n\1", O_WRONLY|O_CREAT|O_CLOEXEC, 0644) = 3</w/f "q"\n\1> <0.000005>"#);
        assert_eq!(lines[2], "10 1003.000000 openat(AT_FDCWD</w>, \"/nope\", O_RDONLY) = -1 ENOENT (No such file or directory) <0.000000>");
        assert!(lines[3].contains(r#"pread64(3</w/f "q""#) && lines[3].contains(">, 0x7f00, 4096, 8192) = 4096"), "{}", lines[3]);
        assert!(lines[4].contains("lseek(5</w/held>, 100, SEEK_CUR) = 100"), "{}", lines[4]);
        assert!(lines[5].contains("write(1<pipe:[7]>, 0x7f00, 3) = 3"), "{}", lines[5]);
        assert!(lines[6].contains(r#"mmap(NULL, 8192, PROT_READ, MAP_PRIVATE, 3</w/f "q""#) && lines[6].ends_with(", 0) = 0x7f1234000000 <0.000000>"), "{}", lines[6]);
        assert!(lines[7].contains("close(3</w/f"), "{}", lines[7]);
        assert!(lines[8].contains("read(3, 0x7f00, 1) = -1 EBADF (Bad file descriptor)"), "{}", lines[8]);
        assert!(lines[9].contains(r#"unlinkat(AT_FDCWD</w>, "d", AT_REMOVEDIR) = 0"#), "{}", lines[9]);
        assert!(lines[10].contains(r#"newfstatat(AT_FDCWD</w>, "", 0x7fff, AT_EMPTY_PATH) = 0"#), "{}", lines[10]);
        assert!(lines[11].contains("wait4(4, NULL, NULL, NULL) = ? ERESTARTSYS"), "{}", lines[11]);
        assert_eq!(lines[12], "10 1013.000000 exit_group(3) = ?");
        assert!(lines[13].ends_with("+++ exited with 3 +++"), "{}", lines[13]);
        assert_eq!(st.paths_not_copied, 0, "retried at the exit");
        assert_eq!(st.descriptors_unresolved, 1, "the read of a closed descriptor");
        assert_eq!(st.exits_without_entry, 0);
    }

    /// A path read at the call's return is in the text wherever the entry's line was cut before
    /// it: by another thread, by the fault of the kernel's own reading of the path, and in a call
    /// longer than the records held at once.
    #[test]
    fn a_path_read_at_the_return_is_printed_where_the_line_was_cut() {
        let call = |back: u64| {
            [
                enter(3 * S, 10, 10, "newfstatat", [FDCWD, 0x7f00, 0x7fff, 0, 0, 0], &[(1, STR_FAULT, b"")]),
                exit(back, 10, 10, "newfstatat", 0, &[(1, STR, b"/w/late")]),
            ]
        };
        let one = |between: Vec<Vec<u8>>, back: u64, header: Value| {
            // a file mapped, for the fault to be in
            let mapped = [
                enter(2 * S + 1, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"data")]),
                exit(2 * S + 2, 10, 10, "openat", 7, &[]),
                enter(2 * S + 3, 10, 10, "mmap", [0, 4096, 1, 1, 7, 0], &[]),
                exit(2 * S + 4, 10, 10, "mmap", 0x7000, &[]),
            ];
            let r: Vec<Vec<u8>> = exec(S).into_iter().chain([other(FORK, 2 * S, 10, 10, 11, 1, 0)]).chain(mapped).chain(call(back)).chain(between).collect();
            let (t, st) = text_with(&r, header);
            assert!(t.lines().any(|l| l.contains(r#"newfstatat(AT_FDCWD</w>, "/w/late", 0x7fff, 0 <unfinished ...>"#)), "{}", t.lines().take(6).collect::<Vec<_>>().join("\n"));
            assert_eq!(st.paths_not_copied, 0);
        };
        let reads = |n: u64| (0..n).flat_map(|i| [enter(3 * S + 2 * i + 1, 10, 11, "read", [5, 0x7f00, 1, 0, 0, 0], &[]), exit(3 * S + 2 * i + 2, 10, 11, "read", 1, &[])]).collect::<Vec<_>>();
        one(reads(1), 4 * S, json!({}));
        one(vec![fault(3 * S + 1, 3 * S + 2, 10, 0x7f00, 0x7000, 0, 0, 0)], 4 * S, json!({"faults": faults_header()}));
        // the return past the window: written after as many records as it holds
        let long = reads(WINDOW as u64);
        let r: Vec<Vec<u8>> = exec(S).into_iter().chain([other(FORK, 2 * S, 10, 10, 11, 1, 0), call(4 * S)[0].clone()]).chain(long).chain([call(4 * S)[1].clone()]).collect();
        let (t, st) = text(&r);
        assert!(t.contains(r#"newfstatat(AT_FDCWD</w>, "/w/late", 0x7fff, 0 <unfinished ...>"#) && st.paths_not_copied == 0);
        // a thread that ended in the call: nothing read its path
        let r: Vec<Vec<u8>> = exec(S).into_iter().chain([call(4 * S)[0].clone(), other(GONE, 5 * S, 10, 10, 0, 0, 9)]).collect();
        assert_eq!(text(&r).1.paths_not_copied, 1);
    }

    /// A path the probe could read neither at the call nor at its return is a loss, unless the
    /// kernel could not read it either (`EFAULT`) (RC2 review, C6's sibling).
    #[test]
    fn a_path_not_copied_is_a_loss_unless_the_call_failed_for_it() {
        let of = |ret: i64, again: &[(u8, u8, &[u8])]| {
            let r = vec![
                enter(1, 10, 10, "execve", [0; 6], &[(0, STR, b"/bin/app")]),
                exit(2, 10, 10, "execve", 0, &[]),
                enter(3, 10, 10, "openat", [(-100i64) as u64, 0x7f00, 0, 0, 0, 0], &[(1, STR_FAULT, b"")]),
                exit(4, 10, 10, "openat", ret, again),
            ];
            let (_, st) = text_of(&r, layout());
            crate::ebpf::incomplete_because(&json!({}), &st.json())
        };
        assert!(of(3, &[(1, STR, b"/w/d")]).is_empty());
        assert!(of(-(libc::EFAULT as i64), &[]).is_empty(), "the application's own bad address");
        // no path where the pointer is null (`touch`'s utimensat, a mount without a source)
        let (_, st) = text(&[exec(1), vec![enter(3000, 10, 10, "utimensat", [5, 0, 0, 0, 0, 0], &[(1, STR_FAULT, b"")]), exit(3001, 10, 10, "utimensat", 0, &[])]].concat());
        assert_eq!(st.paths_not_copied, 0);
        let lost = of(3, &[]);
        assert!(lost.len() == 1 && lost[0].starts_with("1 path(s) not copied"), "{lost:?}");
    }

    /// What a capture of io_uring requests says it lost (`incomplete_because`), its
    /// `calls_unnamed`, and its trace: `/w/d/a` open as 7, and `rings` rings, 20 and 21.
    fn of_rings(recs: &[Vec<u8>], rings: usize) -> (String, u64, String) {
        let mut r = exec(1);
        r.extend([enter(S + 5, 10, 10, "openat", [AT_FDCWD as u64, 1, 0, 0, 0, 0], &[(1, STR, b"/w/d/a")]), exit(S + 6, 10, 10, "openat", 7, &[])]);
        for (i, ring) in [0xaa00u64, 0xbb00].into_iter().take(rings).enumerate() {
            r.push(uring_call(S + 7 + i as u64, NR_IO_URING_SETUP, 20 + i as i64, [8, 0xa000, 0, 0, 0, 0], &[(0, BYTES, &ring.to_le_bytes())]));
        }
        r.extend_from_slice(recs);
        let (t, st) = text_of(&r, layout());
        (crate::ebpf::incomplete_because(&json!({}), &st.json()).join("; "), st.calls_unnamed, t)
    }

    /// A read of 10 bytes on the ring 20, its request at `req`.
    fn read_of(t: u64, req: u64, ud: u64, flags: u64, fd: i32, off: i64) -> Vec<u8> {
        sqe(S + t, 10, 10, 0xaa00, req, ud, flags, fd, 22, cmd(&[(8, off, 8), (56, 10, 4)]), None)
    }

    /// A read whose request's address came again with no completion is lost (RC7), but not one that
    /// asked for none; a completion past a full ring is of the request with its `user_data`.
    #[test]
    fn an_io_uring_completion_lost_or_past_a_full_ring() {
        let done = |t: u64, req: u64, ud: u64, res: i32| cqe(S + t, 0xaa00, req, ud, res, 0);
        assert_eq!(of_rings(&[read_of(10, 1, 1, 0, 7, 0), done(11, 1, 1, 10), read_of(12, 1, 2, 0, 7, 0)], 1).0, "");
        assert!(of_rings(&[read_of(10, 1, 1, 0, 7, 0), read_of(12, 1, 2, 0, 7, 0)], 1).0.starts_with("1 io_uring request(s) whose completion"));
        assert!(!of_rings(&[read_of(10, 1, 1, 1 << 6, 7, 0), read_of(12, 1, 2, 0, 7, 0)], 1).0.contains("not recorded"));
        let (why, _, t) = of_rings(&[read_of(10, 1, 1, 0, 7, 0), read_of(11, 2, 2, 0, 7, 0), done(12, OVERFLOWED, 2, 9), done(13, 1, 1, 8)], 1);
        assert!(why.is_empty() && t.contains("id=2, user_data=0x2, flags=0) = 9") && t.contains("id=1, user_data=0x1, flags=0) = 8"), "{why} {t}");
        assert!(of_rings(&[read_of(10, 1, 5, 0, 7, 0), read_of(11, 2, 5, 0, 7, 0), done(12, OVERFLOWED, 5, 9)], 1).0.contains("not told from another's"));
    }

    /// Files registered with a ring named by its index (RC7): the one ring's, or one of two's,
    /// where a slot left empty or a socket (here the other ring) is no file to miss.
    #[test]
    fn files_registered_by_the_ring_s_index() {
        let ring = || uring_call(S + 9, NR_IO_URING_REGISTER, 1, [20, 20, 0xb000, 1, 0, 0], &[]);
        let reg = |fd: i32| uring_call(S + 10, NR_IO_URING_REGISTER, 0, [0, 2 | 0x8000_0000, 0xb000, 1, 0, 0], &[(2, BYTES, &fd.to_le_bytes())]);
        let (why, _, t) = of_rings(&[ring(), reg(7), read_of(11, 1, 1, 1, 0, 0)], 1);
        assert!(why.is_empty() && t.contains("fd=7</w/d/a>, fixed=0</w/d/a>"), "{why} {t}");
        // the reads of a registration not known were of nothing received
        let (why, n, _) = of_rings(&[ring(), reg(7), read_of(11, 1, 1, 1, 0, 0), read_of(12, 2, 2, 1, 0, 4096), cqe(S + 13, 0xaa00, 1, 1, 10, 0), cqe(S + 14, 0xaa00, 2, 2, 10, 0)], 2);
        assert!(n == 0 && why.contains("2 io_uring request(s) on registered files") && !why.contains("socket"), "{n} {why}");
        assert!(of_rings(&[ring(), reg(7)], 2).0.starts_with("1 registration(s)"));
        assert_eq!((of_rings(&[ring(), reg(-1)], 2).0, of_rings(&[ring(), reg(20)], 2).0), (String::new(), String::new()));
    }

    /// Reads and writes of files that asked for no completion and posted none (RC7): what they moved
    /// is not known, so the capture is not complete and nothing is counted of them. Not so one that
    /// moves no data, one of a pipe, one whose completion came, or the rest of a chain cut.
    #[test]
    fn a_read_that_skips_its_completion_is_said_not_counted() {
        const LINK: u64 = 1 << 2;
        const HARD: u64 = 1 << 3;
        const SKIP: u64 = 1 << 6;
        const SAID: &str = "io_uring read(s) or write(s) of files that asked for no completion";
        let op = |t: u64, req: u64, flags: u64, fd: i32, op: u8, len: i64| sqe(S + t, 10, 10, 0xaa00, req, 1, flags, fd, op, cmd(&[(8, 0, 8), (56, len, 4)]), None);
        let done = |t: u64, req: u64, res: i32| cqe(S + t, 0xaa00, req, 1, res, 0);
        // two reads, one's address used again, and a vectored write, whose length is not copied
        let (why, _, t) = of_rings(&[op(10, 1, SKIP, 7, 22, 10), op(11, 1, SKIP, 7, 22, 30), op(12, 2, SKIP, 7, 2, 4), op(13, 3, 0, 7, 22, 5), done(14, 3, 5)], 1);
        assert!(why.starts_with(&format!("3 {SAID}")) && why.contains("40 bytes") && why.contains("1 vectored"), "{why}");
        let o = crate::strace::Opts { roots: vec!["/w/d".into()], ..Default::default() };
        assert_eq!(crate::strace::metrics(t.as_bytes(), &o).unwrap().0["total"]["bytes_read"], 5, "no estimate is counted: {t}");
        // no data moved, a pipe or a socket, no bytes asked for, and one that failed or was short
        for r in [vec![op(10, 1, SKIP, 7, 0, 0)], vec![op(10, 1, SKIP, 7, 3, 0)], vec![op(10, 1, SKIP, 7, 19, 0)], vec![op(10, 1, SKIP, 20, 22, 10)], vec![op(10, 1, SKIP, 7, 22, 0)], vec![op(10, 1, SKIP, 7, 22, 10), done(11, 1, 4)]] {
            assert_eq!(of_rings(&r, 1).0, "");
        }
        // a chain whose first succeeded in silence and whose second failed: the first alone
        let chain = |hard: u64, res: i32| of_rings(&[op(10, 1, SKIP | LINK, 7, 22, 10), op(11, 2, SKIP | LINK | hard, 7, 22, 20), op(12, 3, SKIP, 7, 22, 40), done(13, 2, res)], 1).0;
        assert!(chain(0, 0).starts_with(&format!("1 {SAID}")) && chain(0, 0).contains("10 bytes"), "{}", chain(0, 0));
        // a hard link goes on after a failure, but not where the chain was refused whole
        assert!(chain(HARD, 0).starts_with("2 ") && chain(HARD, -libc::ECANCELED).starts_with("1 "));
    }

    /// Which ring a registered index means (RC7): the one the calling thread can have registered, not
    /// the only one ever made. A ring closed before that, another process's, or one made after it is
    /// none of its; one closed after (`io_uring_close_ring_fd`) still is.
    #[test]
    fn a_ring_s_index_is_of_the_rings_its_thread_has() {
        const INDEX: u64 = 0x8000_0000;
        let call = |t: u64, pid: u32, fd: u64, op: u64| uring_call_of(pid, S + t, NR_IO_URING_REGISTER, 0, [fd, op, 0xb000, 1, 0, 0], if op & 0xff == 2 { &[(2, BYTES, &[7, 0, 0, 0])] } else { &[] });
        let close = |t: u64, fd: u64| [enter(S + t, 10, 10, "close", [fd, 0, 0, 0, 0, 0], &[]), exit(S + t + 1, 10, 10, "close", 0, &[])];
        let read = |t: u64, pid: u32, ring: u64| sqe(S + t, pid, pid, ring, 1, 1, 1, 0, 22, cmd(&[(8, 4096, 8), (56, 10, 4)]), None);
        let known = |recs: Vec<Vec<u8>>, rings: usize| {
            let (why, _, t) = of_rings(&recs, rings);
            assert!(why.is_empty() && t.contains("fixed=0</w/d/a>"), "{why} {t}");
        };
        // the first closed, the second's
        known([close(10, 20).to_vec(), vec![call(12, 10, 21, 20), call(13, 10, 0, 2 | INDEX), read(14, 10, 0xbb00)]].concat(), 2);
        // a second process's own, the first's still open
        let child = vec![
            other(FORK, S + 10, 10, 10, 11, 0, 0),
            enter(S + 11, 11, 11, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/y")]),
            exit(S + 12, 11, 11, "execve", 0, &[]),
            uring_call_of(11, S + 13, NR_IO_URING_SETUP, 3, [8, 0xa000, 0, 0, 0, 0], &[(0, BYTES, &0xcc00u64.to_le_bytes())]),
            call(14, 11, 3, 20),
            call(15, 11, 0, 2 | INDEX),
            read(16, 11, 0xcc00),
        ];
        known(child, 1);
        // closed once its index was registered: the thread's one ring, or one of two
        known([vec![call(10, 10, 20, 20)], close(11, 20).to_vec(), vec![call(13, 10, 0, 2 | INDEX), read(14, 10, 0xaa00)]].concat(), 1);
        // a second made after it, and open
        let later = uring_call(S + 11, NR_IO_URING_SETUP, 30, [8, 0xa000, 0, 0, 0, 0], &[(0, BYTES, &0xdd00u64.to_le_bytes())]);
        known([vec![call(10, 10, 20, 20), later], close(12, 20).to_vec(), vec![call(14, 10, 0, 2 | INDEX), read(15, 10, 0xaa00)]].concat(), 1);
        // registered through the first's descriptor with both open, the first closed: either's
        let (why, n, _) = of_rings(&[vec![call(10, 10, 20, 20)], close(12, 20).to_vec(), vec![call(14, 10, 0, 2 | INDEX), read(15, 10, 0xbb00), cqe(S + 16, 0xbb00, 1, 1, 10, 0)]].concat(), 2);
        assert!(why.starts_with("1 registration(s)") && why.contains("1 io_uring request(s) on registered files") && !why.contains("socket"), "{why}");
        assert_eq!(n, 0);
    }

    /// A slot whose file the trace cannot name (RC7) is never said to be the one before: after an
    /// `IORING_OP_FILES_UPDATE`, or an update or an unregistration of a ring not known.
    #[test]
    fn a_slot_changed_out_of_sight_is_of_no_known_file() {
        const INDEX: u64 = 0x8000_0000;
        let call = |t: u64, op: u64, fd: u64, nr: u64, blobs: &[(u8, u8, &[u8])]| uring_call(S + t, NR_IO_URING_REGISTER, 1, [fd, op, 0xb000, nr, 0, 0], blobs);
        let two = [7i32.to_le_bytes(), 7i32.to_le_bytes()].concat();
        let files = call(10, 2, 20, 2, &[(2, BYTES, &two)]);
        // a read of slot 0 and one of slot 1, 10 bytes each: how many are of no known file
        let of = |mid: Vec<Vec<u8>>, rings: usize| {
            let r = [vec![files.clone()], mid, vec![read_of(20, 1, 1, 1, 0, 0), read_of(21, 2, 2, 1, 1, 0), cqe(S + 22, 0xaa00, 1, 1, 10, 0), cqe(S + 23, 0xaa00, 2, 2, 10, 0)]].concat();
            let (why, _, t) = of_rings(&r, rings);
            let n = t.lines().filter(|l| l.contains("op=IORING_OP_READ") && !l.contains("/w/d/a")).count();
            assert_eq!(why.contains(&format!("{n} io_uring request(s) on registered files")), n > 0, "{why} {t}");
            n
        };
        assert_eq!(of(vec![], 2), 0);
        // nr 1 at offset 1; slots the kernel picks, empty before
        let update = |off: i64| sqe(S + 11, 10, 10, 0xaa00, 9, 9, 0, -1, 20, cmd(&[(8, 0x7f00, 8), (16, 1, 4), (20, off, 4)]), None);
        assert_eq!((of(vec![update(1)], 1), of(vec![update(-1)], 1)), (1, 0));
        // by an index of either ring: a pipe into slot 0, slot 0 emptied, slot 1 alone, all dropped
        let by = |op: u64, off: u32, fds: &[i32]| {
            let list: Vec<u8> = fds.iter().flat_map(|d| d.to_le_bytes()).collect();
            let mut head = [0u8; 16];
            head[..4].copy_from_slice(&off.to_le_bytes());
            let blobs: &[(u8, u8, &[u8])] = if op == 3 { &[] } else { &[(2, BYTES, &head), (3, BYTES, &list)] };
            vec![call(11, 20, 20, 1, &[]), call(12, op | INDEX, 0, fds.len() as u64, blobs)]
        };
        assert_eq!((of(by(6, 0, &[21]), 2), of(by(6, 0, &[-1]), 2), of(by(6, 0, &[-2, 21]), 2)), (1, 1, 1));
        // files unregistered so: the others' names stay, until a ring not known registers a socket
        let gone = || by(3, 0, &[]);
        let sockets = || call(14, 2 | INDEX, 0, 2, &[(2, BYTES, &[20u8, 0, 0, 0, 20, 0, 0, 0])]);
        assert_eq!((of(gone(), 2), of([gone(), vec![sockets()]].concat(), 2)), (0, 2));
        // but not one whose files were registered again by its descriptor
        assert_eq!(of([gone(), vec![call(13, 2, 20, 2, &[(2, BYTES, &two)]), sockets()]].concat(), 2), 0);
        // IORING_RSRC_REGISTER_SPARSE: 16 empty slots, and no array to copy
        let sparse = |flags: u8| of_rings(&[call(12, 13, 20, 32, &[(2, BYTES, &[&[16u8, 0, 0, 0, flags][..], &[0; 27]].concat())])], 1).0;
        assert!(sparse(1).is_empty() && sparse(0).starts_with("16 element(s)"), "{}", sparse(1));
        // a file another ring passes into slot 1 (IORING_MSG_SEND_FD); a message; a slot the kernel picks
        let msg = |kind: i64, slot: i64| sqe(S + 11, 10, 10, 0xbb00, 9, 9, 0, 20, 40, cmd(&[(44, kind, 4), (52, slot, 4)]), None);
        assert_eq!((of(vec![msg(1, 2)], 2), of(vec![msg(0, 2)], 2), of(vec![msg(1, -1)], 2)), (1, 0, 0));
        // of the one ring it can be, known: a socket's name, and none of a file's
        assert!(of_rings(&[vec![files.clone()], by(6, 0, &[20]), vec![read_of(20, 1, 1, 1, 0, 0), cqe(S + 22, 0xaa00, 1, 1, 10, 0)]].concat(), 1).0.is_empty());
        // descriptors past those the probe copied
        assert_eq!(of(vec![call(12, 6, 20, 2, &[(2, BYTES, &[0; 16]), (3, BYTES, &7i32.to_le_bytes())])], 1), 1);
    }

    /// A file opened into a slot, and a socket accepted into one (RC7), is the slot's for a request
    /// linked after it, submitted before it completed; one refused, or cut with its chain,
    /// leaves the slot the file it had.
    #[test]
    fn a_file_opened_into_a_slot_is_its_linked_reads() {
        let files = uring_call(S + 10, NR_IO_URING_REGISTER, 0, [20, 2, 0xb000, 1, 0, 0], &[(2, BYTES, &7i32.to_le_bytes())]);
        let of = |first: Vec<u8>, res: i32| of_rings(&[files.clone(), first, read_of(12, 2, 2, 1, 0, 0), cqe(S + 13, 0xaa00, 1, 1, res, 0), cqe(S + 14, 0xaa00, 2, 2, if res < 0 { -libc::ECANCELED } else { 10 }, 0), read_of(15, 3, 3, 1, 0, 0), cqe(S + 16, 0xaa00, 3, 3, 10, 0)], 1);
        let open = || sqe(S + 11, 10, 10, 0xaa00, 1, 1, 4, -1, 18, cmd(&[(8, -100, 4), (12, 1, 4)]), Some("/w/d/b"));
        let (why, _, t) = of(open(), 0);
        assert!(why.is_empty() && t.matches("fixed=0</w/d/b>").count() == 2, "{why} {t}");
        let (why, _, t) = of(open(), -libc::ENOENT);
        assert!(why.is_empty() && t.lines().last().unwrap().contains("cqe") && t.lines().rev().nth(1).unwrap().contains("fixed=0</w/d/a>"), "{why} {t}");
        // two opens into the slot after a read that fails and skips its completion: neither done
        let open_of = |t: u64, req: u64, link: u64, p: &str| sqe(S + t, 10, 10, 0xaa00, req, 1, link, -1, 18, cmd(&[(8, -100, 4), (12, 1, 4)]), Some(p));
        let cut = |res: Option<i32>| {
            let fail = res.map_or(cqe(S + 14, 0xaa00, 5, 1, -5, 0), |r| cqe(S + 14, 0xaa00, 6, 1, r, 0));
            let after = [read_of(15, 3, 3, 1, 0, 0), cqe(S + 16, 0xaa00, 3, 3, 10, 0)];
            let chain = [files.clone(), read_of(11, 5, 1, 1 << 6 | 4, 7, 0), open_of(12, 6, 8, "/w/d/b"), open_of(13, 7, 0, "/w/d/c"), fail];
            let second = res.map(|_| cqe(S + 14, 0xaa00, 7, 1, 0, 0));
            of_rings(&[&chain[..], second.as_slice(), &after[..]].concat(), 1)
        };
        let (why, _, t) = cut(None);
        assert!(why.is_empty() && t.lines().rev().nth(1).unwrap().contains("fixed=0</w/d/a>"), "{why} {t}");
        // the first alone refused, and a hard link: the second's stands
        assert!(cut(Some(-2)).2.lines().rev().nth(1).unwrap().contains("fixed=0</w/d/c>"), "{}", cut(Some(-2)).2);
        let (why, n, t) = of(sqe(S + 11, 10, 10, 0xaa00, 1, 1, 4, 20, 13, cmd(&[(32, 1, 4)]), None), 0);
        assert!(why.is_empty() && n == 0 && t.matches("fixed=0<socket:[?]>").count() == 2, "{why} {t}");
        // one accepted to a descriptor is nobody else's
        let (why, n, t) = of_rings(&[sqe(S + 11, 10, 10, 0xaa00, 1, 1, 0, 20, 13, cmd(&[(32, 0, 4)]), None), cqe(S + 12, 0xaa00, 1, 1, 9, 0), read_of(13, 2, 2, 0, 9, 0), cqe(S + 14, 0xaa00, 2, 2, 10, 0)], 1);
        assert!(why.is_empty() && n == 0 && t.contains("fd=9<socket:[?]>"), "{why} {n} {t}");
    }

    /// The rest of a chain after a request that asked for no completion and failed has none either
    /// (`REQ_F_SKIP_LINK_CQES`): not lost (RC7). Any other's is.
    #[test]
    fn a_chain_cut_by_a_request_that_skips_its_completion_is_not_lost() {
        const LINK: u64 = 1 << 2;
        const SKIP: u64 = 1 << 6;
        let of = |first: u64, failed: bool, last: u64| {
            let mut r = vec![read_of(10, 1, 1, first, 7, 0), read_of(11, 2, 2, LINK, 7, 0), read_of(12, 3, 3, last, 7, 0), read_of(13, 4, 4, 0, 7, 0)];
            if failed {
                r.push(cqe(S + 14, 0xaa00, 1, 1, 0, 0));
            }
            // the addresses of the second, third, and fourth again
            r.extend((2..5).map(|k| read_of(20 + k, k, 9, 0, 7, 0)));
            of_rings(&r, 1).0
        };
        // the fourth is of no chain, or the chain's end
        assert!(of(SKIP | LINK, true, 0).starts_with("1 io_uring request(s) whose completion"));
        assert_eq!(of(SKIP | LINK, true, LINK), "");
        assert!(of(LINK, true, 0).starts_with("3 io_uring"));
        assert!(of(SKIP | LINK, false, 0).starts_with("3 io_uring"));
    }

    /// A request on a descriptor of no name (RC7): past offset 0 a file's, at 0 perhaps a pipe's.
    /// One on a registered file of no name is unknown at any offset, where it moved bytes.
    #[test]
    fn an_io_uring_read_of_a_descriptor_of_no_name() {
        assert!(of_rings(&[read_of(10, 1, 1, 0, 9, 4096)], 1).0.starts_with("1 call(s) that only a file takes"));
        let (why, n, _) = of_rings(&[read_of(10, 1, 1, 0, 9, 0)], 1);
        assert_eq!((why.as_str(), n), ("", 1));
        let fixed = |res: i32| of_rings(&[read_of(10, 1, 1, 1, 3, 0), cqe(S + 11, 0xaa00, 1, 1, res, 0)], 1);
        assert!(fixed(10).0.starts_with("1 io_uring request(s) on registered files") && fixed(10).1 == 0);
        assert_eq!(fixed(-libc::EBADF).0, "");
    }

    /// Calls that moved data on a descriptor of no name (RC7): those only a file takes make the
    /// capture incomplete, the others are counted; one refused, or of a file with a name, neither.
    #[test]
    fn a_call_on_a_descriptor_of_no_name_is_counted_by_what_takes_it() {
        let us = |n: u64| S + n * 1000;
        let of = |name: &str, args: [u64; 6], ret: i64| {
            let mut r = exec(1);
            r.extend([enter(us(5), 10, 10, "openat", [AT_FDCWD as u64, 1, 0, 0, 0, 0], &[(1, STR, b"/w/d/a")]), exit(us(6), 10, 10, "openat", 7, &[])]);
            // another process's descriptor, and a copy of it
            r.extend([enter(us(7), 10, 10, "pidfd_getfd", [7, 1, 0, 0, 0, 0], &[]), exit(us(8), 10, 10, "pidfd_getfd", 8, &[])]);
            r.extend([enter(us(9), 10, 10, "dup", [8, 0, 0, 0, 0, 0], &[]), exit(us(10), 10, 10, "dup", 9, &[])]);
            r.extend([enter(us(20), 10, 10, name, args, &[]), exit(us(21), 10, 10, name, ret, &[])]);
            let (_, st) = text(&r);
            (st.files_unnamed, st.calls_unnamed)
        };
        const OWN: u64 = u64::MAX;
        for fd in [8, 9, 30] {
            assert_eq!(of("pread64", [fd, 0, 10, 0, 0, 0], 10), (1, 0));
            assert_eq!(of("lseek", [fd, 0, 1, 0, 0, 0], 0), (1, 0));
            assert_eq!(of("read", [fd, 0, 10, 0, 0, 0], 10), (0, 1));
        }
        assert_eq!((of("preadv2", [8, 0, 1, 0, 0, 0], 10), of("preadv2", [8, 0, 1, OWN, OWN, 0], 10)), ((1, 0), (0, 1)));
        assert_eq!((of("sendfile", [1, 8, 0, 10, 0, 0], 10), of("sendfile", [8, 7, 0, 10, 0, 0], 10)), ((1, 0), (0, 0)));
        assert_eq!(of("mmap", [0, 4096, 1, 1, 8, 0], 0x7000_0000), (0, 0), "counted apart (maps_unnamed)");
        // refused (a pipe has no offset), at the end, anonymous, or named
        assert_eq!(of("lseek", [8, 0, 1, 0, 0, 0], -29), (0, 0));
        assert_eq!(of("read", [8, 0, 10, 0, 0, 0], 0), (0, 0));
        assert_eq!(of("mmap", [0, 4096, 3, 0x22, OWN, 0], 0x7000_0000), (0, 0));
        assert_eq!(of("pread64", [7, 0, 10, 0, 0, 0], 10), (0, 0));
    }

    /// A completion the probes missed is counted, and the capture is not complete: seen where the
    /// kernel's request is another's (the records in the order of a run that lost one: a burst of
    /// completions with one short, then its address issued again), and at the end where every
    /// process has ended (RC2 review).
    #[test]
    fn a_libaio_completion_not_recorded_is_a_loss() {
        let of = |reissued: bool, answered: bool, ended: bool| {
            let two = iocbs(&[(0, 1, 4096, 0), (0, 4, 4096, 4096)]);
            let mut r = exec(S);
            r.extend([
                enter(3 * S, 10, 10, "io_submit", [0xc, 2, 0xd, 0, 0, 0], &[(2, BYTES, &two)]),
                aio_issue(3 * S + 1, 10, 0x1000),
                aio_issue(3 * S + 2, 10, 0x4000),
                exit(3 * S + 3, 10, 10, "io_submit", 2, &[]),
                aio_done(4 * S, 0x1000, 0xc, 1, 4096),
            ]);
            if answered {
                r.push(aio_done(4 * S + 1, 0x4000, 0xc, 4, 4096));
            }
            if reissued {
                r.extend([
                    enter(5 * S, 10, 10, "io_submit", [0xc, 1, 0xd, 0, 0, 0], &[(2, BYTES, &two[..IOCB_SIZE])]),
                    aio_issue(5 * S + 1, 10, 0x4000),
                    exit(5 * S + 2, 10, 10, "io_submit", 1, &[]),
                    aio_done(6 * S, 0x4000, 0xc, 1, 4096),
                ]);
            }
            if ended {
                r.push(other(GONE, 7 * S, 10, 10, 0, 0, 0));
            }
            let (_, st) = text_with(&r, json!({"aio": {"traced": true, "layout": {"complete": "aio_complete", "fsync": true}}}));
            (st.aio_completions_lost, st.aio_in_flight_at_end, crate::ebpf::incomplete_because(&json!({}), &st.json()))
        };
        assert_eq!(of(true, true, true), (0, 0, vec![]));
        let (lost, left, why) = of(true, false, false);
        assert_eq!((lost, left), (1, 0));
        assert!(why.len() == 1 && why[0].starts_with("1 libaio request(s) whose completion was not recorded"), "{why:?}");
        assert_eq!((of(false, false, true).0, of(false, false, true).1), (1, 1), "a process waits for its requests as it ends");
        assert_eq!(of(false, false, false), (0, 1, vec![]), "still in flight");
    }

    #[test]
    fn threads_interleave_and_forks_take_their_tables() {
        let mut r = exec(S);
        r.extend([
            enter(2 * S, 10, 10, "openat", [FDCWD, 1, 0o2000000, 0, 0, 0], &[(1, STR, b"a")]),
            exit(2 * S + 1, 10, 10, "openat", 3, &[]),
            enter(2 * S + 2, 10, 10, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"b")]),
            exit(2 * S + 3, 10, 10, "openat", 4, &[]),
            // a thread: clone with CLONE_FILES|CLONE_FS, its first call before the parent returns
            enter(3 * S, 10, 10, "clone", [0x3d0f00, 0x1000, 0, 0, 0, 0], &[]),
            other(FORK, 3 * S + 1, 10, 10, 11, 1, 0),
            enter(3 * S + 2, 10, 11, "read", [3, 0, 10, 0, 0, 0], &[]),
            exit(3 * S + 3, 10, 11, "clone", 0, &[]),
            exit(3 * S + 4, 10, 10, "clone", 11, &[]),
            exit(3 * S + 5, 10, 11, "read", 10, &[]),
            // the thread changes the shared directory
            enter(4 * S, 10, 11, "chdir", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/x")]),
            exit(4 * S + 1, 10, 11, "chdir", 0, &[]),
            // a process: fork copies the table and the directory
            enter(5 * S, 10, 10, "fork", [0; 6], &[]),
            other(FORK, 5 * S + 1, 10, 10, 12, 0, 0),
            exit(5 * S + 2, 10, 10, "fork", 12, &[]),
            enter(5 * S + 3, 10, 10, "close", [4, 0, 0, 0, 0, 0], &[]),
            exit(5 * S + 4, 10, 10, "close", 0, &[]),
            enter(6 * S, 12, 12, "fcntl", [4, 1030, 7, 0, 0, 0], &[]),
            exit(6 * S + 1, 12, 12, "fcntl", 7, &[]),
            enter(6 * S + 2, 12, 12, "fchdir", [4, 0, 0, 0, 0, 0], &[]),
            exit(6 * S + 3, 12, 12, "fchdir", 0, &[]),
            enter(6 * S + 4, 12, 12, "openat", [FDCWD, 1, 0, 0, 0, 0], &[(1, STR, b"/proc/self/stat")]),
            exit(6 * S + 5, 12, 12, "openat", 8, &[]),
            // the exec closes what closes on exec
            enter(7 * S, 12, 12, "execve", [1, 0, 0, 0, 0, 0], &[(0, STR, b"/bin/x")]),
            exit(7 * S + 1, 12, 12, "execve", 0, &[]),
            enter(7 * S + 2, 12, 12, "read", [7, 0, 1, 0, 0, 0], &[]),
            exit(7 * S + 3, 12, 12, "read", 1, &[]),
            enter(7 * S + 4, 12, 12, "read", [3, 0, 1, 0, 0, 0], &[]),
            exit(7 * S + 5, 12, 12, "read", 1, &[]),
            enter(7 * S + 6, 12, 12, "dup3", [4, 9, 0o2000000, 0, 0, 0], &[]),
            exit(7 * S + 7, 12, 12, "dup3", 9, &[]),
            other(GONE, 8 * S, 12, 12, 0, 0, 9 | 0x80),
            other(GONE, 8 * S + 1, 10, 11, 0, 0, 0),
        ]);
        let (t, st) = text(&r);
        assert!(t.contains("10 1003.000000 clone(child_stack=0x1000, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, parent_tid=NULL, child_tidptr=NULL, tls=NULL <unfinished ...>"), "{t}");
        assert!(t.contains("11 1003.000000 read(3</w/a>, NULL, 10 <unfinished ...>"), "{t}");
        assert!(t.contains("10 1003.000000 <... clone resumed>) = 11 <0.000000>"), "{t}");
        assert!(t.contains("11 1003.000000 <... read resumed>) = 10 <0.000000>"), "{t}");
        // the thread's chdir is the process's
        assert!(t.contains("fork() = 12"), "{t}");
        // the child's table is a copy: 4 is still open in it, closed in the parent
        assert!(t.contains("12 1006.000000 fcntl(4</w/b>, F_DUPFD_CLOEXEC, 0x7) = 7</w/b>"), "{t}");
        assert!(t.contains("openat(AT_FDCWD</w/b>, \"/proc/self/stat\", O_RDONLY) = 8</proc/12/stat>"), "{t}");
        // after the exec: 7 (cloexec) gone, 3 (opened O_CLOEXEC) gone
        assert!(t.contains("12 1007.000000 read(7, NULL, 1)"), "{t}");
        assert!(t.contains("12 1007.000000 read(3, NULL, 1)"), "{t}");
        assert!(t.contains("dup3(4</w/b>, 9, O_RDONLY|O_CLOEXEC) = 9</w/b>"), "{t}");
        assert!(t.contains("12 1008.000000 +++ killed by SIGKILL (core dumped) +++"), "{t}");
        assert!(t.contains("11 1008.000000 +++ exited with 0 +++"), "{t}");
        assert_eq!(st.descriptors_unresolved, 2, "{t}");
    }

    #[test]
    fn structures_losses_and_the_end() {
        let iov = [0x1000u64.to_le_bytes(), 10u64.to_le_bytes(), 0x2000u64.to_le_bytes(), 30u64.to_le_bytes()].concat();
        let mut iocb = vec![0u8; 64 * 3];
        // PWRITE of 4096 at 8192 on fd 5, rw flags DSYNC; FSYNC; PREADV (left out)
        iocb[0..8].copy_from_slice(&1u64.to_le_bytes());
        iocb[12..16].copy_from_slice(&2u32.to_le_bytes());
        iocb[16..18].copy_from_slice(&1u16.to_le_bytes());
        iocb[20..24].copy_from_slice(&5u32.to_le_bytes());
        iocb[24..32].copy_from_slice(&0xb0u64.to_le_bytes());
        iocb[32..40].copy_from_slice(&4096u64.to_le_bytes());
        iocb[40..48].copy_from_slice(&8192u64.to_le_bytes());
        iocb[64..72].copy_from_slice(&2u64.to_le_bytes());
        iocb[80..82].copy_from_slice(&2u16.to_le_bytes());
        iocb[84..88].copy_from_slice(&5u32.to_le_bytes());
        iocb[144..146].copy_from_slice(&7u16.to_le_bytes());
        let ev = [1u64.to_le_bytes(), 0xb0u64.to_le_bytes(), 4096u64.to_le_bytes(), 0u64.to_le_bytes()].concat();
        let mut ca = vec![0u8; 88];
        ca[0..8].copy_from_slice(&(0x100u64 | 0x400).to_le_bytes());
        ca[32..40].copy_from_slice(&17u64.to_le_bytes());
        let how = [(0o2000000u64 | 0o100).to_le_bytes(), 0o600u64.to_le_bytes(), 0u64.to_le_bytes()].concat();
        let mut r = exec(S);
        r.extend([
            enter(2 * S, 10, 10, "writev", [5, 0x9, 3, 0, 0, 0], &[(1, BYTES, &iov)]),
            exit(2 * S + 1, 10, 10, "writev", 40, &[]),
            enter(3 * S, 10, 10, "io_submit", [0xc, 3, 0xd, 0, 0, 0], &[(2, BYTES, &iocb)]),
            exit(3 * S + 1, 10, 10, "io_submit", 3, &[]),
            enter(4 * S, 10, 10, "io_getevents", [0xc, 1, 8, 0xe, 0, 0], &[]),
            enter(4 * S + 1, 10, 13, "fsync", [5, 0, 0, 0, 0, 0], &[]),
            exit(4 * S + 2, 10, 10, "io_getevents", 2, &[(3, BYTES, &ev)]),
            enter(5 * S, 10, 10, "clone3", [0xf, 88, 0, 0, 0, 0], &[(0, BYTES, &ca)]),
            exit(5 * S + 1, 10, 10, "clone3", 14, &[]),
            enter(6 * S, 10, 10, "openat2", [FDCWD, 1, 0x10, 24, 0, 0], &[(1, STR_CUT, b"long"), (2, BYTES, &how)]),
            exit(6 * S + 1, 10, 10, "openat2", 6, &[]),
            gap(2, 77, 6 * S + 5, 7 * S),
            enter(8 * S, 10, 10, "fadvise64", [6, 0, 0, 4, 0, 0], &[]),
            exit(8 * S + 1, 10, 10, "fadvise64", 0, &[]),
            enter(8 * S + 2, 10, 10, "ioctl", [6, 0x541b, 0x9, 0, 0, 0], &[]),
            exit(8 * S + 3, 10, 10, "ioctl", 0, &[]),
            enter(8 * S + 4, 10, 10, "fallocate", [6, 0x11, 0, 4096, 0, 0], &[]),
            exit(8 * S + 5, 10, 10, "fallocate", 0, &[]),
            enter(8 * S + 6, 10, 10, "pwritev2", [6, 0x9, 40, 0, 0, 0x10], &[(1, BYTES, &iov)]),
            exit(8 * S + 7, 10, 10, "pwritev2", 40, &[]),
            exit(8 * S + 8, 10, 13, "fsync", 0, &[]),
            exit(8 * S + 9, 10, 10, "read", 1, &[]),
            enter(9 * S, 10, 10, "read", [5, 0, 1, 0, 0, 0], &[]),
            enter(9 * S + 1, 10, 15, "write", [5, 0, 1, 0, 0, 0], &[]),
        ]);
        let (t, st) = text(&r);
        assert!(t.contains("writev(5</w/held>, [{iov_base=0x1000, iov_len=10}, {iov_base=0x2000, iov_len=30}, ...], 3) = 40"), "{t}");
        assert!(t.contains("io_submit(0xc, 3, [{aio_data=0x1, aio_rw_flags=RWF_DSYNC, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=5</w/held>, aio_buf=0xb0, aio_nbytes=4096, aio_offset=8192}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_FSYNC, aio_fildes=5</w/held>}]) = 3"), "{t}");
        assert!(t.contains("10 1004.000000 io_getevents(0xc, 1, 8,  <unfinished ...>"), "{t}");
        assert!(t.contains("13 1004.000000 fsync(5 <unfinished ...>"), "{t}");
        assert!(t.contains("10 1004.000000 <... io_getevents resumed>[{data=0x1, obj=0xb0, res=4096, res2=0}, ...], NULL) = 2"), "{t}");
        assert!(t.contains("clone3({flags=CLONE_VM|CLONE_FILES, child_tid=NULL, parent_tid=NULL, exit_signal=SIGCHLD, stack=NULL, stack_size=0x0, tls=NULL}, 88) = 14"), "{t}");
        assert!(t.contains(r#"openat2(AT_FDCWD</w>, "long"..., {flags=O_RDONLY|O_CREAT|O_CLOEXEC, mode=0600, resolve=0}, 24) = 6"#), "{t}");
        assert!(t.contains("--- aeiou: 77 event(s) lost on cpu 2 from 1006.000000 to 1007.000000: the ring buffer was full ---"), "{t}");
        assert!(t.contains("fadvise64(6</w/long>, 0, 0, POSIX_FADV_DONTNEED) = 0"), "{t}");
        assert!(t.contains("ioctl(6</w/long>, FIONREAD, 0x9) = 0"), "{t}");
        assert!(t.contains("fallocate(6</w/long>, FALLOC_FL_KEEP_SIZE|FALLOC_FL_ZERO_RANGE, 0, 4096) = 0"), "{t}");
        assert!(t.contains("pwritev2(6</w/long>, [{iov_base=0x1000, iov_len=10}, {iov_base=0x2000, iov_len=30}, ...], 40, 0, RWF_APPEND) = 40"), "{t}");
        assert!(t.contains("13 1008.000000 <... fsync resumed>) = 0 <4.000000>"), "{t}");
        // left at the end: printed with no return
        assert!(t.contains("10 1009.000000 <... read resumed>) = ?"), "{t}");
        assert_eq!(st.windows, vec![(2, 77, 6 * S + 5, 7 * S)]);
        assert_eq!(st.vectored_aio_left_out, 1);
        assert_eq!(st.exits_without_entry, 1, "the read whose entry was lost");
        assert_eq!(st.entries_without_exit, 2);
        assert!(st.json()["records"].as_u64().unwrap() > 20);
    }

    #[test]
    fn the_records_file_is_checked() {
        let d = std::env::temp_dir().join(format!("aeiou-ebpf-text-bad-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("syscalls.bin");
        std::fs::write(&bin, b"NOTMAGIC{}\n").unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("not the eBPF source's records"));
        assert!(header(&bin).is_err());
        std::fs::write(&bin, b"AEIO").unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("shorter than its header"));
        std::fs::write(&bin, [MAGIC.as_slice(), b"{\"arch\": \"sparc\"}\n"].concat()).unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("recorded on \"sparc\""));
        assert_eq!(header(&bin).unwrap()["arch"], "sparc");
        let hdr = format!("{{\"arch\": \"{}\"}}\n", crate::ebpf::ARCH);
        let mut short = [MAGIC.as_slice(), hdr.as_bytes()].concat();
        short.extend_from_slice(&[1, 0, 8, 0]);
        short.extend_from_slice(&[0; 20]);
        std::fs::write(&bin, &short).unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("a record of 8 bytes"));
        let mut cut = [MAGIC.as_slice(), hdr.as_bytes()].concat();
        cut.extend_from_slice(&enter(1, 10, 10, "read", [0; 6], &[])[..40]);
        std::fs::write(&bin, &cut).unwrap();
        // a record cut short, in its head or after it: what is before it converted, the rest counted
        // (RC2 review, C15; a capture killed or on a full disk was refused whole)
        assert_eq!(convert(&bin, &d.join("t"), None).unwrap().bytes_not_read, 40);
        let whole = enter(1, 10, 10, "read", [0; 6], &[]);
        for n in [3, 24, whole.len() - 1] {
            std::fs::write(&bin, [MAGIC.as_slice(), hdr.as_bytes(), &whole, &whole[..n]].concat()).unwrap();
            let s = convert(&bin, &d.join("t"), None).unwrap();
            assert_eq!((s.records, s.bytes_not_read), (1, n as u64));
        }
        // the records the reader could not write, in the trace at their time, on no CPU
        let lost = crate::ebpf::NotWritten { records: 5, first: 2_000_000_000, last: 3_000_000_000, why: Some("full".into()) };
        std::fs::write(&bin, [MAGIC.as_slice(), hdr.as_bytes(), &whole, &not_written_gap(&lost)].concat()).unwrap();
        let s = convert(&bin, &d.join("t"), None).unwrap();
        assert!(s.windows.is_empty() && not_written_gap(&Default::default()).is_empty());
        assert!(std::fs::read_to_string(d.join("t")).unwrap().contains("--- aeiou: 5 event(s) lost from "));
        let mut odd = [MAGIC.as_slice(), hdr.as_bytes()].concat();
        odd.extend_from_slice(&other(99, 1, 10, 10, 0, 0, 0));
        std::fs::write(&bin, &odd).unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("a record of kind 99"));
        // a record shorter than its kind's fixed part
        let mut small = [MAGIC.as_slice(), hdr.as_bytes()].concat();
        small.extend_from_slice(&other(FAULT, 1, 10, 10, 0, 0, 0));
        std::fs::write(&bin, &small).unwrap();
        assert!(convert(&bin, &d.join("t"), None).unwrap_err().to_string().contains("a record of kind 9 of 40 bytes, shorter than its 80"));
        assert!(convert(&d.join("missing"), &d.join("t"), None).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_names() {
        assert_eq!(open_flags(0o2000000 | 0o200000 | 0o4000 | 2), if cfg!(target_arch = "x86_64") { "O_RDWR|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY" } else { "O_RDWR|O_NONBLOCK|O_CLOEXEC|O_DIRECT" });
        assert_eq!(open_flags(0o4010000 | 1), "O_WRONLY|O_SYNC");
        assert_eq!(open_flags(0o4000000), "O_RDONLY|__O_SYNC");
        assert_eq!(open_flags(3 | 0o100000000), "0x3|0x1000000");
        assert_eq!(annotation("/a b<c>\\\n\u{1}é"), "/a b\\74c\\76\\\\\\n\\1\\303\\251");
        assert_eq!(crate::strace::fd_path(&annotation("/a b<c>\\\n\u{1}é")), "/a b<c>\\\n\u{1}é");
        assert_eq!(clone_names(0x11), "SIGCHLD");
        assert_eq!(clone_names(0), "0");
        assert_eq!(map_flags(0x22), "MAP_PRIVATE|MAP_ANONYMOUS");
        assert_eq!(map_flags(0x20), "MAP_ANONYMOUS");
        assert_eq!(map_flags(3), "MAP_SHARED_VALIDATE");
        assert_eq!(map_flags(1 | 0x8000_0000), "MAP_SHARED|0x80000000");
        assert_eq!(prot(0), "PROT_NONE");
        assert_eq!(prot(7), "PROT_READ|PROT_WRITE|PROT_EXEC");
        assert_eq!(mode(0), "000");
        assert_eq!(access_mode(0), "F_OK");
        assert_eq!(access_mode(6), "R_OK|W_OK");
        assert_eq!(access_mode(1), "X_OK");
        assert_eq!(whence(2), "SEEK_END");
        assert_eq!(whence(9), "9");
        assert_eq!(fcntl_cmd(0), "F_DUPFD");
        assert_eq!(fcntl_cmd(99), "0x63");
        assert_eq!(advice(9), "9");
        assert_eq!(ioctl(0x1234), "0x1234");
        assert_eq!(ioctl(0x8008_1272), "BLKGETSIZE64");
        assert_eq!(bits(0x300, &AT_FLAGS), "AT_SYMLINK_NOFOLLOW|AT_EACCESS");
        assert_eq!(errno_name(2), "ENOENT");
        assert_eq!(errno_name(524), "ENOTSUPP");
        assert_eq!(errno_name(400), "E400");
        assert_eq!(signal(9), "SIGKILL");
        assert_eq!(signal(34), "SIGRT_2");
        assert_eq!(proc_self("/proc/thread-self/fd", 3, 4), "/proc/3/task/4/fd");
        assert_eq!(proc_self("/proc/self", 3, 4), "/proc/3");
        assert_eq!(proc_self("/proc/selfish", 3, 4), "/proc/selfish");
        assert_eq!(string(0, 0, &[]), "NULL");
        assert_eq!(string(0, 0x10, &[(0, STR_FAULT, vec![])]), "0x10");
        assert_eq!(iovs(&[], 0x5, 1), "0x5");
        assert_eq!(events(&[], 0x5, -14), "0x5");
        assert_eq!(trailing_gaps(&[Loss::default()]).len(), 0);
    }
    /// A libaio request's issue by thread `tid` (`aio_prep_rw`'s probe).
    fn aio_issue(ts: u64, tid: u32, req: u64) -> Vec<u8> {
        aio_rec(AIO_ISSUE, ts, tid, req, 0xc, 0, 0)
    }

    /// A libaio completion (`aio_complete`'s probe), posted by no traced thread.
    fn aio_done(ts: u64, req: u64, ctx: u64, data: u64, res: i64) -> Vec<u8> {
        aio_rec(AIO_DONE, ts, 0, req, ctx, data, res)
    }

    fn aio_rec(kind: u16, ts: u64, tid: u32, req: u64, ctx: u64, data: u64, res: i64) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, kind, ts, if tid == 0 { 0 } else { 10 }, tid);
        for v in [req, ctx, data, res as u64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        done(b)
    }

    /// `io_submit`'s requests as the probe copies them: `(opcode, aio_data, length, offset)` on
    /// descriptor 5.
    fn iocbs(reqs: &[(u16, u64, u64, u64)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(op, data, n, off) in reqs {
            let mut e = vec![0u8; IOCB_SIZE];
            e[0..8].copy_from_slice(&data.to_le_bytes());
            e[16..18].copy_from_slice(&op.to_le_bytes());
            e[20..24].copy_from_slice(&5u32.to_le_bytes());
            e[32..40].copy_from_slice(&n.to_le_bytes());
            e[40..48].copy_from_slice(&off.to_le_bytes());
            out.extend(e);
        }
        out
    }

    /// libaio's completions (DESIGN_REVIEW.md §3.98 "Phase 4 step 3"): each request an
    /// `io_submit` took numbered after its line by the kernel's request its issue named, its
    /// place in the line's array the order the kernel prepared it, a vectored one waited for in
    /// silence; a completion posted inside the call held until its line and written
    /// `in_submit=1`; one posted later at its own time under the submitting thread; an error as
    /// strace prints one; the kernel's request reused once completed; a completion of no request
    /// in flight, or of one the call did not take, counted unmatched; one never posted counted
    /// in flight at the end. Under `aio_complete_rw` an fsync waits for nothing; an exit lost
    /// drops what its call held.
    #[test]
    fn libaio_completions_are_paired_with_their_requests() {
        let aio = json!({"aio": {"traced": true, "layout": {"complete": "aio_complete", "fsync": true}}});
        let first = iocbs(&[(0, 1, 4096, 0), (7, 9, 2, 0), (1, 2, 100, 8192)]);
        let second = iocbs(&[(0, 3, 10, 0), (0, 3, 10, 10)]);
        let mut r = exec(S);
        r.extend([
            enter(3 * S, 10, 10, "io_submit", [0xc, 3, 0xd, 0, 0, 0], &[(2, BYTES, &first)]),
            aio_issue(3 * S + 1, 10, 0x1000),
            aio_issue(3 * S + 2, 10, 0x2000),
            aio_issue(3 * S + 3, 10, 0x3000),
            // a buffered read completes inside the call
            aio_done(3 * S + 5, 0x1000, 0xc, 1, 4096),
            exit(3 * S + 10, 10, 10, "io_submit", 3, &[]),
            aio_done(4 * S, 0x2000, 0xc, 9, 2),
            aio_done(4 * S + 1, 0x3000, 0xc, 2, -5),
            aio_done(4 * S + 2, 0x9999, 0xc, 0, 1),
            // the same aio_data twice; the kernel's request 0x1000 free again
            enter(5 * S, 10, 10, "io_submit", [0xc, 2, 0xd, 0, 0, 0], &[(2, BYTES, &second)]),
            aio_issue(5 * S + 1, 10, 0x1000),
            aio_issue(5 * S + 2, 10, 0x4000),
            exit(5 * S + 3, 10, 10, "io_submit", 1, &[]),
            // the request the call prepared and did not take
            aio_done(5 * S + 4, 0x4000, 0xc, 3, 10),
            // an issue outside an io_submit's line (none pending): nothing waits for it
            aio_issue(6 * S, 10, 0x5000),
            aio_done(6 * S + 1, 0x5000, 0xc, 0, 0),
        ]);
        let (t, st) = text_with(&r, aio.clone());
        assert!(t.contains("--- aeiou: trace format 1, records aeiou_aio_issue aeiou_aio_complete ---"), "{t}");
        let lines: Vec<&str> = t.lines().filter(|l| (l.contains("io_submit(") || l.contains("aeiou_aio_")) && !l.contains("--- aeiou")).collect();
        assert_eq!(
            lines,
            [
                "10 1003.000000 io_submit(0xc, 3, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=5</w/held>, aio_buf=NULL, aio_nbytes=4096, aio_offset=0}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=5</w/held>, aio_buf=NULL, aio_nbytes=100, aio_offset=8192}]) = 3 <0.000000>",
                "10 1003.000000 aeiou_aio_issue(ctx=0xc, id=1, member=0) = 0",
                "10 1003.000000 aeiou_aio_issue(ctx=0xc, id=3, member=1) = 0",
                "10 1003.000000 aeiou_aio_complete(ctx=0xc, id=1, data=0x1, in_submit=1) = 4096",
                "10 1004.000000 aeiou_aio_complete(ctx=0xc, id=3, data=0x2, in_submit=0) = -1 EIO (Input/output error)",
                "10 1005.000000 io_submit(0xc, 2, [{aio_data=0x3, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=5</w/held>, aio_buf=NULL, aio_nbytes=10, aio_offset=0}, {aio_data=0x3, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=5</w/held>, aio_buf=NULL, aio_nbytes=10, aio_offset=10}]) = 1 <0.000000>",
                "10 1005.000000 aeiou_aio_issue(ctx=0xc, id=1, member=0) = 0",
            ],
            "{t}"
        );
        assert_eq!((st.aio_requests, st.aio_completed_in_submit, st.aio_completions_unmatched, st.aio_in_flight_at_end, st.vectored_aio_left_out), (3, 1, 3, 1, 1), "{st:?}");
        assert_eq!(st.json()["aio_completed_in_submit"], 1);

        // aio_complete_rw: an fsync's completion is not traced, so nothing waits for it; a
        // completion inside a call whose exit was lost is unmatched, as is one held at the end
        let sync = iocbs(&[(2, 5, 0, 0), (1, 6, 10, 0)]);
        let r = [
            exec(S),
            vec![
                enter(3 * S, 10, 10, "io_submit", [0xe, 2, 0xd, 0, 0, 0], &[(2, BYTES, &sync)]),
                aio_issue(3 * S + 1, 10, 0x5000),
                aio_issue(3 * S + 2, 10, 0x6000),
                exit(3 * S + 3, 10, 10, "io_submit", 2, &[]),
                aio_done(3 * S + 4, 0x6000, 0xe, 6, 10),
                enter(4 * S, 10, 10, "io_submit", [0xe, 1, 0xd, 0, 0, 0], &[(2, BYTES, &sync[IOCB_SIZE..])]),
                aio_issue(4 * S + 1, 10, 0x7000),
                aio_done(4 * S + 2, 0x7000, 0xe, 6, 10),
                enter(5 * S, 10, 10, "close", [5, 0, 0, 0, 0, 0], &[]),
                exit(5 * S + 1, 10, 10, "close", 0, &[]),
                enter(6 * S, 10, 12, "io_submit", [0xe, 1, 0xd, 0, 0, 0], &[(2, BYTES, &sync[IOCB_SIZE..])]),
                aio_issue(6 * S + 1, 12, 0x8000),
                aio_done(6 * S + 2, 0x8000, 0xe, 6, 10),
            ],
        ]
        .concat();
        let (t, st) = text_with(&r, json!({"aio": {"traced": true, "layout": {"complete": "aio_complete_rw", "fsync": false}}}));
        assert!(t.contains("10 1003.000000 aeiou_aio_issue(ctx=0xe, id=1, member=1) = 0") && !t.contains("member=0"), "{t}");
        assert!(t.contains("10 1003.000000 aeiou_aio_complete(ctx=0xe, id=1, data=0x6, in_submit=0) = 10"), "{t}");
        assert_eq!((st.aio_requests, st.aio_completions_unmatched, st.aio_in_flight_at_end), (1, 2, 0), "{st:?}");

        // buffered requests complete and are freed inside their call, and the call's next takes
        // the kernel's request again: each completion is its own issue's
        let two = iocbs(&[(0, 1, 100, 0), (0, 2, 200, 100)]);
        let r = [
            exec(S),
            vec![
                enter(3 * S, 10, 10, "io_submit", [0xc, 2, 0xd, 0, 0, 0], &[(2, BYTES, &two)]),
                aio_issue(3 * S + 1, 10, 0x1000),
                aio_done(3 * S + 2, 0x1000, 0xc, 1, 100),
                aio_issue(3 * S + 3, 10, 0x1000),
                aio_done(3 * S + 4, 0x1000, 0xc, 2, 150),
                exit(3 * S + 5, 10, 10, "io_submit", 2, &[]),
            ],
        ]
        .concat();
        let (t, st) = text_with(&r, aio.clone());
        let lines: Vec<&str> = t.lines().filter(|l| l.contains(" aeiou_aio_") && !l.contains("--- aeiou")).collect();
        assert_eq!(
            lines,
            [
                "10 1003.000000 aeiou_aio_issue(ctx=0xc, id=1, member=0) = 0",
                "10 1003.000000 aeiou_aio_issue(ctx=0xc, id=2, member=1) = 0",
                "10 1003.000000 aeiou_aio_complete(ctx=0xc, id=1, data=0x1, in_submit=1) = 100",
                "10 1003.000000 aeiou_aio_complete(ctx=0xc, id=2, data=0x2, in_submit=1) = 150",
            ],
            "{t}"
        );
        assert_eq!((st.aio_requests, st.aio_completed_in_submit, st.aio_completions_unmatched, st.aio_in_flight_at_end), (2, 2, 0, 0), "{st:?}");

        // without the header's aio, the probes' records are nothing
        let r = [exec(S), vec![enter(3 * S, 10, 10, "io_submit", [0xc, 1, 0xd, 0, 0, 0], &[(2, BYTES, &first[..IOCB_SIZE])]), aio_issue(3 * S + 1, 10, 0x1000), exit(3 * S + 2, 10, 10, "io_submit", 1, &[]), aio_done(3 * S + 3, 0x1000, 0xc, 1, 4096)]].concat();
        let (t, st) = text(&r);
        assert!(t.contains("io_submit(0xc, 1, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD") && !t.contains("aeiou_aio") && !t.contains("trace format"), "{t}");
        assert_eq!((st.aio_requests, st.aio_completions_unmatched), (0, 0));
    }

    /// A POSIX AIO function's entry by thread `tid` of process 10 (its uprobe).
    fn paio_enter(ts: u64, tid: u32, func: u32, args: [u64; 6], blobs: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, PAIO_ENTER, ts, 10, tid);
        b.extend_from_slice(&func.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for a in args {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for (a, w, d) in blobs {
            blob(&mut b, *a, *w, d);
        }
        done(b)
    }

    /// Its return (its uretprobe).
    fn paio_exit(ts: u64, tid: u32, func: u32, ret: i64) -> Vec<u8> {
        let mut b = Vec::new();
        head(&mut b, PAIO_EXIT, ts, 10, tid);
        b.extend_from_slice(&func.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&ret.to_le_bytes());
        done(b)
    }

    /// A `struct aiocb` as the probe copies it: `(descriptor, lio opcode, buffer, length, offset,
    /// sigev_notify)`.
    fn aiocb(fd: u32, op: u32, buf: u64, n: u64, off: u64, notify: u32) -> Vec<u8> {
        let mut e = vec![0u8; AIOCB_SIZE];
        e[0..4].copy_from_slice(&fd.to_le_bytes());
        e[4..8].copy_from_slice(&op.to_le_bytes());
        e[16..24].copy_from_slice(&buf.to_le_bytes());
        e[24..32].copy_from_slice(&n.to_le_bytes());
        e[44..48].copy_from_slice(&notify.to_le_bytes());
        e[128..136].copy_from_slice(&off.to_le_bytes());
        e
    }

    fn pointers(p: &[u64]) -> Vec<u8> {
        p.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// A call of thread `tid` whole: its entry and its return a moment later.
    fn call(ts: u64, tid: u32, name: &str, args: [u64; 6], ret: i64) -> Vec<Vec<u8>> {
        vec![enter(ts, 10, tid, name, args, &[]), exit(ts + 5, 10, tid, name, ret, &[])]
    }

    fn paio_header() -> Value {
        json!({"posix_aio": {"traced": true, "layout": {"libraries": ["/lib/libc.so.6"]}}})
    }

    /// POSIX AIO (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"): each request written at its
    /// function's entry, numbered; the helper thread's call that serves it (its descriptor,
    /// buffer, length, and offset; an fsync's descriptor and kind) preceded by an
    /// `aeiou_aio_serve` naming it, a call interrupted and retried served again, the same call
    /// with no request in flight left alone; a `lio_listio`'s members in one line, a null or
    /// `LIO_NOP` one left out; `aio_suspend`, `aio_return`, and `aio_cancel` written at their
    /// return, stamped with their entry; a request refused, canceled, or never collected (its
    /// `aiocb` issued again), and one in flight at the end, counted; a mapping of a C library
    /// other than the one probed named.
    #[test]
    fn posix_aio_requests_are_numbered_and_served_by_the_helper_s_calls() {
        let rd = aiocb(5, 0, 0xb000, 4096, 0, 1);
        let wr = aiocb(5, 1, 0xb100, 100, 8192, 2);
        let fs = aiocb(5, 0, 0, 0, 0, 1);
        let lio = [aiocb(5, 0, 0xb200, 10, 0, 1), aiocb(5, 2, 0, 0, 0, 1)].concat();
        let mut r = exec(S);
        r.push(other(FORK, 2 * S, 10, 10, 11, 1, 0));
        r.extend([
            paio_enter(3 * S, 10, PAIO_READ, [0xa000, 0, 0, 0, 0, 0], &[(0, BYTES, &rd)]),
            paio_exit(3 * S + 10, 10, PAIO_READ, 0),
            paio_enter(3 * S + 15, 10, PAIO_SUSPEND, [0xc000, 1, 0, 0, 0, 0], &[(0, BYTES, &pointers(&[0xa000]))]),
            paio_exit(3 * S + 40, 10, PAIO_SUSPEND, 0),
            paio_enter(3 * S + 50, 10, PAIO_RETURN, [0xa000, 0, 0, 0, 0, 0], &[]),
            paio_exit(3 * S + 51, 10, PAIO_RETURN, 4096),
            paio_enter(4 * S, 10, PAIO_WRITE, [0xa100, 0, 0, 0, 0, 0], &[(0, BYTES, &wr)]),
            paio_exit(4 * S + 1, 10, PAIO_WRITE, 0),
            paio_enter(5 * S, 10, PAIO_FSYNC, [libc::O_DSYNC as u64, 0xa180, 0, 0, 0, 0], &[(1, BYTES, &fs)]),
            paio_exit(5 * S + 1, 10, PAIO_FSYNC, 0),
            paio_enter(6 * S, 10, PAIO_LIO_LISTIO, [1, 0xd000, 3, 0, 0, 0], &[(1, BYTES, &pointers(&[0xa200, 0, 0xa300])), (AIOCB_LIST, BYTES, &[&lio[..AIOCB_SIZE], &[0u8; AIOCB_SIZE][..], &lio[AIOCB_SIZE..]].concat())]),
            paio_exit(6 * S + 1, 10, PAIO_LIO_LISTIO, 0),
            // refused at once (glibc could not queue it)
            paio_enter(7 * S, 10, PAIO_READ, [0xa400, 0, 0, 0, 0, 0], &[(0, BYTES, &aiocb(5, 0, 0xb400, 1, 0, 1))]),
            paio_exit(7 * S + 1, 10, PAIO_READ, -1),
            // queued and canceled before a helper took it
            paio_enter(8 * S, 10, PAIO_READ, [0xa500, 0, 0, 0, 0, 0], &[(0, BYTES, &aiocb(5, 0, 0xb500, 1, 0, 1))]),
            paio_exit(8 * S + 1, 10, PAIO_READ, 0),
            paio_enter(8 * S + 2, 10, PAIO_CANCEL, [5, 0, 0, 0, 0, 0], &[]),
            paio_exit(8 * S + 3, 10, PAIO_CANCEL, 0),
            // the lio member's aiocb issued again, its result never collected
            paio_enter(9 * S, 10, PAIO_READ, [0xa200, 0, 0, 0, 0, 0], &[(0, BYTES, &aiocb(5, 0, 0xb200, 10, 10, 1))]),
            paio_exit(9 * S + 1, 10, PAIO_READ, 0),
        ]);
        // the helper's calls, each after its request's issue
        r.extend(call(3 * S + 20, 11, "pread64", [5, 0xb000, 4096, 0, 0, 0], 4096));
        r.extend(call(4 * S + 10, 11, "pwrite64", [5, 0xb100, 100, 8192, 0, 0], -4));
        r.extend(call(4 * S + 20, 11, "pwrite64", [5, 0xb100, 100, 8192, 0, 0], 100));
        r.extend(call(5 * S + 10, 11, "fdatasync", [5, 0, 0, 0, 0, 0], 0));
        r.extend(call(6 * S + 10, 11, "pread64", [5, 0xb200, 10, 0, 0, 0], 10));
        // the issuer's own read of the same buffer, no request of it in flight
        r.extend(call(6 * S + 30, 10, "pread64", [5, 0xb200, 10, 0, 0, 0], 10));
        // a C library other than the one probed
        r.extend([
            enter(10 * S, 10, 10, "openat", [FDCWD, 0x10, 0, 0, 0, 0], &[(1, STR, b"/opt/c/libc.so.6")]),
            exit(10 * S + 1, 10, 10, "openat", 7, &[]),
            enter(10 * S + 2, 10, 10, "mmap", [0, 4096, 1, 2, 7, 0], &[]),
            exit(10 * S + 3, 10, 10, "mmap", 0x7000_0000, &[]),
        ]);
        let (t, st) = text_with(&r, paio_header());
        assert!(t.contains("--- aeiou: trace format 1, records aeiou_aio_read aeiou_aio_write aeiou_aio_fsync aeiou_lio_listio aeiou_aio_serve aeiou_aio_suspend aeiou_aio_return aeiou_aio_cancel aeiou_aio_refused ---"), "{t}");
        let lines: Vec<&str> = t.lines().filter(|l| (l.contains(" aeiou_") || l.contains(" pread64(") || l.contains(" pwrite64(") || l.contains(" fdatasync(")) && !l.contains("--- aeiou")).collect();
        assert_eq!(
            lines,
            [
                "10 1003.000000 aeiou_aio_read(id=1, aiocb=0xa000, fd=5</w/held>, off=0, len=4096, notify=SIGEV_NONE) = 0",
                "11 1003.000000 aeiou_aio_serve(id=1) = 0",
                "11 1003.000000 pread64(5</w/held>, 0xb000, 4096, 0) = 4096 <0.000000>",
                "10 1003.000000 aeiou_aio_suspend(ids=[1], timeout=NULL) = 0 <0.000000>",
                "10 1003.000000 aeiou_aio_return(id=1) = 4096",
                "10 1004.000000 aeiou_aio_write(id=1, aiocb=0xa100, fd=5</w/held>, off=8192, len=100, notify=SIGEV_THREAD) = 0",
                "11 1004.000000 aeiou_aio_serve(id=1) = 0",
                "11 1004.000000 pwrite64(5</w/held>, 0xb100, 100, 8192) = -1 EINTR (Interrupted system call) <0.000000>",
                "11 1004.000000 aeiou_aio_serve(id=1) = 0",
                "11 1004.000000 pwrite64(5</w/held>, 0xb100, 100, 8192) = 100 <0.000000>",
                "10 1005.000000 aeiou_aio_fsync(id=2, aiocb=0xa180, fd=5</w/held>, op=O_DSYNC, notify=SIGEV_NONE) = 0",
                "11 1005.000000 aeiou_aio_serve(id=2) = 0",
                "11 1005.000000 fdatasync(5</w/held>) = 0 <0.000000>",
                "10 1006.000000 aeiou_lio_listio(mode=LIO_NOWAIT, list=[{id=3, aiocb=0xa200, op=LIO_READ, fd=5</w/held>, off=0, len=10, notify=SIGEV_NONE}], nent=3) = 0",
                "11 1006.000000 aeiou_aio_serve(id=3) = 0",
                "11 1006.000000 pread64(5</w/held>, 0xb200, 10, 0) = 10 <0.000000>",
                "10 1006.000000 pread64(5</w/held>, 0xb200, 10, 0) = 10 <0.000000>",
                "10 1007.000000 aeiou_aio_read(id=4, aiocb=0xa400, fd=5</w/held>, off=0, len=1, notify=SIGEV_NONE) = 0",
                "10 1007.000000 aeiou_aio_refused(id=4) = -1",
                "10 1008.000000 aeiou_aio_read(id=4, aiocb=0xa500, fd=5</w/held>, off=0, len=1, notify=SIGEV_NONE) = 0",
                "10 1008.000000 aeiou_aio_cancel(fd=5</w/held>, aiocb=NULL, canceled=[4]) = 0 (AIO_CANCELED) <0.000000>",
                "10 1009.000000 aeiou_aio_read(id=3, aiocb=0xa200, fd=5</w/held>, off=10, len=10, notify=SIGEV_NONE) = 0",
            ],
            "{t}"
        );
        assert_eq!(
            (st.posix_aio_requests, st.posix_aio_served, st.posix_aio_refused, st.posix_aio_canceled, st.posix_aio_never_collected, st.posix_aio_in_flight_at_end, st.posix_aio_ambiguous),
            (7, 4, 1, 1, 3, 1, 0),
            "{st:?}"
        );
        assert_eq!(st.posix_aio_libraries_not_traced, ["/opt/c/libc.so.6"]);
        assert_eq!(st.json()["posix_aio_libraries_not_traced"], json!(["/opt/c/libc.so.6"]));

        // two requests the same call would serve: the earlier issued, counted ambiguous; an
        // exit or entry of a function the converter has no entry of is nothing
        let same = aiocb(5, 0, 0xb000, 10, 0, 1);
        let mut r = exec(S);
        r.extend([
            paio_enter(3 * S, 10, PAIO_READ, [0xa000, 0, 0, 0, 0, 0], &[(0, BYTES, &same)]),
            paio_exit(3 * S + 1, 10, PAIO_READ, 0),
            paio_enter(3 * S + 2, 10, PAIO_READ, [0xa100, 0, 0, 0, 0, 0], &[(0, BYTES, &same)]),
            paio_exit(3 * S + 3, 10, PAIO_READ, 0),
            paio_exit(3 * S + 4, 10, PAIO_RETURN, 1),
            paio_enter(4 * S, 10, PAIO_RETURN, [0xdead, 0, 0, 0, 0, 0], &[]),
            paio_exit(4 * S + 1, 10, PAIO_RETURN, 0),
        ]);
        r.extend(call(3 * S + 10, 10, "pread64", [5, 0xb000, 10, 0, 0, 0], 10));
        let (t, st) = text_with(&r, paio_header());
        assert!(t.contains("10 1003.000000 aeiou_aio_serve(id=1) = 0") && !t.contains("aeiou_aio_return("), "{t}");
        assert_eq!((st.posix_aio_requests, st.posix_aio_served, st.posix_aio_ambiguous, st.posix_aio_in_flight_at_end), (2, 1, 1, 1), "{st:?}");

        // without the header's posix_aio, the probes' records are nothing
        let (t, st) = text(&r);
        assert!(!t.contains("aeiou_aio") && !t.contains("trace format"), "{t}");
        assert_eq!(st.posix_aio_requests, 0);
    }
}

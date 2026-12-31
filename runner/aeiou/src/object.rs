//! The object engine (`DESIGN_REVIEW.md` §3.65): the ops of a dataset or namespace declared
//! `protocol: s3`, issued to an S3 store through Apache `object_store`, the library chosen
//! over `s3dlio` by measurement (the same entry). It is built with the cargo feature
//! `object`, a default feature; a build without it (`--no-default-features`) has no tokio and
//! refuses an object endpoint.
//!
//! **Where.** `--endpoint NAME=s3://BUCKET[/PREFIX]` places a name's root at a prefix of a
//! bucket, as a directory endpoint places it in a directory (`endpoint.rs`): the abstract's
//! path `ROOT/a/b` is the key `PREFIX/a/b`. The store is the one the standard environment
//! names (`AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`,
//! `AWS_ALLOW_HTTP`, read by `AmazonS3Builder::from_env`), with path-style requests unless
//! `AWS_VIRTUAL_HOSTED_STYLE_REQUEST` says otherwise.
//!
//! **The mapping** (§3.65's table): `open` for reading sends nothing (the handle is the key);
//! a read at an offset is one ranged `GET` streamed into the actor's buffer, a range past the
//! end of the object a read of 0 bytes, a range over the end a short read; `stat` and `fstat`
//! are a `HEAD`, and for a path that is no object a `LIST` of the prefix below it, which
//! succeeds (size 0) when there is one, as `stat` of a directory does; `readdir` is a `LIST`
//! with the delimiter `/`, its objects and common prefixes the entries; `lseek`, `fadvise`,
//! `fsync`, and `fdatasync` are local and send nothing, and `ioctl` is local with a regular
//! file's answers (`TCGETS` is `ENOTTY`). An `open` for writing begins an upload (`Upload`):
//! the writes, each at the end of what the handle has written (V18), fill a part of
//! `--object-part-mib` MiB from the payload, a full part is sent as a part of a multipart
//! upload before the write returns, and `close` sends the object, one `PUT` when it fits in
//! a part and the last part and the completion otherwise, so an object exists from its
//! `close`; `fstat` of a handle being written is its written size, sent nothing. `unlink` is
//! a `DELETE` (a handle open for writing on the path then makes no object at its close, as
//! POSIX leaves no file), `rename` a copy (one `CopyObject`: at most 5 GiB on S3) and a
//! `DELETE` (not atomic), `mkdir` and `rmdir` send nothing
//! (a prefix is no object), and `truncate`, `ftruncate`, `fallocate`, and `O_APPEND` are refused by V18
//! before a run (`validate.rs`), and here with `EOPNOTSUPP` should one come.
//!
//! **Threads.** One multi-thread tokio runtime per process, built on the first object call
//! with `--object-threads` workers (`set_threads`), parked until the process exits. An op is
//! begun on the actor's thread (`make`: a write's payload, before the op's clock; `start`: what
//! is local, the actor's tables) and what it sends is a future that owns what it needs; its answer is settled on
//! the actor's thread again (`settle`). Under `--s3 blocking` the actor's thread runs the
//! future with `Handle::block_on` (`issue`), so the request is built and signed there and the
//! workers drive the connections; under `--s3 async` an event loop (`uring.rs`: one of
//! `io_uring` or `libaio` beside POSIX names, one with no ring for S3 names alone) `spawn`s
//! it instead, so the workers do all of it, and goes on with its other actors until the
//! answer wakes it. The sockets are tokio's (`epoll`) whatever the POSIX API. Either way an actor has one op in flight. An op on an
//! upload another op has on the runtime (two actors writing one object at once) is `EBUSY`.

use std::io;
use std::sync::Arc;

/// The library the engine is built on, as the run prints it (pinned in `Cargo.toml`).
pub const LIBRARY_VERSION: &str = "0.14.2";

/// Default worker threads of the engine's runtime (`--object-threads`).
pub const DEFAULT_THREADS: usize = 2;

/// The part size of a multipart upload: an object larger than this is sent in parts of it
/// (8 MiB, as `s3dlio`; `object_store`'s own writer uses 10 MiB). `aeiou datagen` uses it;
/// a run uses `--object-part-mib`.
pub const DEFAULT_PART: u64 = 8 << 20;

/// The bounds S3 sets on a part: at least 5 MiB (but the last), at most 5 GiB.
pub const MIN_PART: u64 = 5 << 20;
pub const MAX_PART: u64 = 5 << 30;

static PART: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(DEFAULT_PART);

/// The part size of the run's uploads (`--object-part-mib`), set before the first open.
pub fn set_part_size(n: u64) {
    PART.store(n, std::sync::atomic::Ordering::Relaxed);
}

pub fn part_size() -> u64 {
    PART.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bounds S3 sets on a multipart upload: at most 10,000 parts, and an object of at most
/// 5 TiB.
pub const MAX_PARTS: u64 = 10_000;
pub const MAX_OBJECT: u64 = 5 << 40;

/// The part size of an upload of `size` bytes known up front: `part`, or, when that would
/// take more than `MAX_PARTS` parts, `size / MAX_PARTS` rounded up to a whole MiB; `None`
/// for an object over `MAX_OBJECT`, which no part size uploads.
pub fn part_for(size: u64, part: u64) -> Option<u64> {
    if size > MAX_OBJECT {
        return None;
    }
    Some(part.max(size.div_ceil(MAX_PARTS).next_multiple_of(1 << 20)))
}

/// An error of the engine as the run sees it: an errno for the statement's `expect` list
/// and the structural check, with the store's message.
#[derive(Debug)]
pub struct ObjectError {
    pub errno: i32,
    pub message: String,
}

impl std::fmt::Display for ObjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ObjectError {}

pub fn error(errno: i32, message: impl Into<String>) -> io::Error {
    io::Error::new(io::Error::from_raw_os_error(errno).kind(), ObjectError { errno, message: message.into() })
}

/// The errno of an error: the OS's, or the object engine's.
pub fn errno_of(e: &io::Error) -> Option<i32> {
    e.raw_os_error().or_else(|| e.get_ref().and_then(|i| i.downcast_ref::<ObjectError>()).map(|o| o.errno))
}

/// What a request is given when the work it is for has been stopped (Ctrl-C, another host's
/// failure): a request has no deadline (`runner/REFERENCE.md` §16, *Timeouts and retries*), so a
/// store that never answers would otherwise hold the process. The aborts of the uploads a run
/// leaves have as long.
pub const STOP_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

thread_local! {
    static STOPS: std::cell::RefCell<Vec<Arc<std::sync::atomic::AtomicBool>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// From here on, once `stop` is set, this thread's requests (`block`: a listing, a manifest, a
/// datagen's object; not a run's ops, which end with the run) have `STOP_WAIT` to be answered.
pub fn stop_with(stop: Arc<std::sync::atomic::AtomicBool>) {
    STOPS.with(|s| s.borrow_mut().push(stop));
}

/// A new flag, not set, that stops this thread's requests (`stop_with`).
pub fn stop_flag() -> Arc<std::sync::atomic::AtomicBool> {
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    stop_with(stop.clone());
    stop
}

/// The request `block` stopped waiting for.
#[derive(Debug)]
pub struct Unanswered;

impl std::fmt::Display for Unanswered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the object store did not answer a request within {} s of the stop", STOP_WAIT.as_secs())
    }
}

impl std::error::Error for Unanswered {}

/// `e` is a request given up on because its work was stopped, which is no failure of its own.
pub fn unanswered(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<io::Error>().and_then(|e| e.get_ref()).is_some_and(|i| i.is::<Unanswered>()))
}

/// A file of the abstract that lives in an object store, as an actor holds it open: the
/// store, the key's part below the endpoint's prefix, and, when it was opened for writing,
/// its upload (`None` inside while an op of the handle has it on the runtime), and whether
/// its path was unlinked, or renamed over, while it was open for writing (its close then
/// makes no object).
pub struct Handle {
    pub store: Arc<Store>,
    pub rest: String,
    pub upload: Option<std::sync::Mutex<Option<Upload>>>,
    pub unlinked: std::sync::atomic::AtomicBool,
    /// A directory's handle listed to its end and not rewound: the next `readdir` finds nothing.
    pub listed: std::sync::atomic::AtomicBool,
}

impl Handle {
    /// An upload begun and not yet sent: the object exists only once its `close` completes
    /// it, so a handle dropped in this state would discard what was written (V18).
    pub fn unfinished(&self) -> bool {
        self.upload.as_ref().is_some_and(|c| c.lock().unwrap().is_some())
    }
}

pub use imp::{block, aborts, block_until, quiesce, set_threads, spawn, threads, Parts, Reader, Spawned, Store, Upload};

/// The requests of the process's engine that the store or the connection failed in a way
/// `object_store` sends again (`runner/REFERENCE.md` §16, *Timeouts and retries*), by cause:
/// the status (`500`, `503`, `429`, `408`, …), the transport error (`connect`, `request`,
/// `timeout`, `interrupted`, or `body`, an answer that broke off after its head), or the error
/// in the text of a 200 (`200 SlowDown`, `200 InternalError`). In a run that succeeds each was sent again; in one that fails
/// the last may be the error. A retry is inside its op's latency, so the report shows them
/// (a throttling store's `503 SlowDown` is never hidden in a slow op).
static RETRIES: std::sync::Mutex<std::collections::BTreeMap<String, u64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg_attr(not(feature = "object"), allow(dead_code))]
fn count_retry(cause: String) {
    *RETRIES.lock().unwrap().entry(cause).or_insert(0) += 1;
}

/// The failed requests so far, by cause (empty without any).
pub fn retries() -> std::collections::BTreeMap<String, u64> {
    RETRIES.lock().unwrap().clone()
}

/// The server this host's stores are on, as the report shows it, and its region, once an endpoint
/// has opened one (every store is built from the one environment).
static SERVER: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();

pub fn server() -> Option<&'static (String, String)> {
    SERVER.get()
}

/// A future of the engine: what an op sends and receives, run by the runtime.
pub type Fut<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

/// Where a read's bytes go: the actor's buffer, lent while the actor's thread waits (a
/// thread-per-actor API), or a buffer the op owns while it is in flight (an event loop),
/// handed back with the answer; `.1` is the length read into it.
pub enum Sink<'a> {
    Lent(&'a mut [u8]),
    Owned(Vec<u8>, usize),
}

impl Sink<'_> {
    fn bytes(&mut self) -> &mut [u8] {
        match self {
            Sink::Lent(b) => b,
            Sink::Owned(v, n) => &mut v[..*n],
        }
    }

    fn owned(self) -> Option<Vec<u8>> {
        match self {
            Sink::Lent(_) => None,
            Sink::Owned(v, _) => Some(v),
        }
    }
}

/// What an op sent brings back to the actor's thread, which settles it (`settle`).
pub enum Answer {
    Done(io::Result<i64>),
    Read(io::Result<i64>, Option<Vec<u8>>),
    Removed(io::Result<()>),
    Renamed(io::Result<()>),
    /// A write that sent parts: the upload goes back to its handle.
    Wrote(Arc<crate::backend::OpenFile>, Upload, io::Result<i64>),
}

/// An op begun on the actor's thread: done there (nothing to send), or a future to run.
pub enum Step<'a> {
    Done(io::Result<i64>),
    Send(Fut<'a, Answer>),
}

/// Is `uri` an object endpoint (rather than a directory)?
pub fn is_uri(uri: &str) -> bool {
    uri.contains("://")
}

/// Whether `place`, an option's value, holds credentials where a URL has them: an `@` in its first
/// part, or a `:` there and an `@` after it, the secret then holding a `/`. A `:` alone is some
/// stores' own (Ceph's `tenant:bucket`), and a prefix may hold both.
fn holds_credentials(place: &str) -> bool {
    let rest = place.split_once("://").map_or("", |(_, rest)| rest);
    let first = rest.split('/').next().unwrap_or("");
    first.contains('@') || first.contains(':') && rest.contains('@')
}

const NO_CREDENTIALS: &str = "what stands before an `@` reads as credentials, which are read from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY alone (the value given is not repeated here)";

/// Refuses an object endpoint that is not `s3://BUCKET[/PREFIX]`, before anything repeats it: the
/// refusal says its scheme alone, since what else it holds may be a secret (RC7 review).
pub fn check_uri(uri: &str) -> anyhow::Result<()> {
    let (scheme, rest) = uri.split_once("://").unwrap_or(("", uri));
    if scheme != "s3" {
        let given = if !scheme.is_empty() && scheme.chars().all(|c| c.is_ascii_alphanumeric()) { format!(", not `{scheme}://`") } else { String::new() };
        anyhow::bail!("the object engine knows `s3://BUCKET[/PREFIX]` only{given}");
    }
    if rest.is_empty() || rest.starts_with('/') {
        anyhow::bail!("s3://BUCKET[/PREFIX]: no bucket");
    }
    if holds_credentials(uri) {
        anyhow::bail!("{NO_CREDENTIALS}");
    }
    Ok(())
}

/// Refuses a directory option (`--root`, `--results`) given a URL with credentials, unrepeated.
pub fn check_dir(flag: &str, dir: &std::path::Path) -> anyhow::Result<()> {
    if holds_credentials(&dir.to_string_lossy()) {
        crate::usage!("{flag}: a directory, not a URL; {NO_CREDENTIALS}");
    }
    Ok(())
}

/// The flags of an open that begins an upload: `WRONLY`, the only write mode an object has
/// (`RDWR` and `APPEND` are refused); `CREAT` or `TRUNC` without it is refused by V18, and
/// would otherwise replace the object with what a read-only handle never writes.
fn writes(flags: u64) -> bool {
    use crate::ast::OpenFlag;
    flags & (1 << (OpenFlag::WRONLY as u8)) != 0
}

/// An op on an upload another op has on the runtime: two actors writing one object at once
/// (a sub-actor and the actor it was forked from), which an upload written in order (V18)
/// cannot carry.
fn busy(op: &crate::vm::Op) -> io::Error {
    error(libc::EBUSY, format!("{} {}: another op of this upload is in flight; an object is written by one actor at a time (V18)", op.kind.name(), op.path))
}

/// Issue `op`, whose path lives at `rest` of `store`, on the actor's thread, waiting for
/// what it sends (a thread-per-actor API); `Ok(n)` is what the op returned, as from
/// `run::issue_blocking`.
pub(crate) fn issue(store: &Arc<Store>, rest: String, sh: &crate::run::Shared, a: &mut crate::run::ActorState, rbuf: &mut crate::run::Ring, made: Option<io::Result<Made>>, op: &crate::vm::Op) -> io::Result<i64> {
    let sink = if op.kind == crate::vm::OpKind::Read { Some(Sink::Lent(rbuf.slice_for(op.issue_len() as usize, crate::run::ring_need(&sh.opts, op).0)?)) } else { None };
    match start(store, rest, sh, a, op, sink, made) {
        Step::Done(r) => r,
        // a run that failed or was stopped does not wait for the store, as an event loop does not
        Step::Send(f) => match block_until(f, &sh.aborted)? {
            Some(answer) => settle(a, op, answer).0,
            None => Err(io::Error::other(format!("run aborted while the store had not answered the {} of {}", op.kind.name(), op.path))),
        },
    }
}

/// A write whose bytes are made: its handle, the upload taken from it, and the parts the bytes
/// filled, to send.
pub(crate) struct Made {
    file: Arc<crate::backend::OpenFile>,
    up: Upload,
    parts: Parts,
}

/// Make the bytes of `op`, a write, in the part buffers of its upload, for `start`: before the
/// op's clock, and counted, as a POSIX write's are (`run::fill`; 2026-12-29, RC3 review: they
/// were made inside the write's latency). A write that fills parts fills them all here, before
/// the first is sent. An error is the op's, and leaves the upload as it was.
pub(crate) fn make(a: &mut crate::run::ActorState, op: &crate::vm::Op) -> io::Result<Made> {
    let file = a.fd(op.path)?;
    let Some(cell) = file.as_object().and_then(|h| h.upload.as_ref()) else {
        return Err(io::Error::from_raw_os_error(libc::EBADF));
    };
    let Some(mut up) = cell.lock().unwrap().take() else { return Err(busy(op)) };
    let seed = crate::payload::object_seed(op.seed, op.path);
    let written = up.written();
    let mut ns = 0;
    let filler = &mut a.filler;
    let parts = up.fill(op.offset as u64, op.len as u64, &mut |at, b| {
        let t = std::time::Instant::now();
        filler.fill_range(|blk| crate::payload::block_seed(seed, 0, blk), at, b);
        ns += t.elapsed().as_nanos() as u64;
    });
    match parts {
        Ok(parts) => {
            a.st.filled(ns, op.len as u64);
            Ok(Made { file, up, parts })
        }
        Err(e) => {
            *cell.lock().unwrap() = Some(up);
            Err(if e.raw_os_error() == Some(libc::ESPIPE) {
                error(libc::ESPIPE, format!("write {} at {}: the object has {written} bytes written; an upload is written in order from 0 (V18)", op.path, op.offset))
            } else {
                e
            })
        }
    }
}

/// Begin `op`, whose path lives at `rest` of `store`, the object engine's way (see the module
/// comment): what is local is done here, on the actor's thread, and what goes to the store
/// is the future returned, which holds no reference to the actor (`sink`, a read's buffer,
/// aside). The future's answer is `settle`d on the actor's thread. A write comes `made`.
pub(crate) fn start<'a>(store: &Arc<Store>, rest: String, sh: &crate::run::Shared, a: &mut crate::run::ActorState, op: &crate::vm::Op, sink: Option<Sink<'a>>, made: Option<io::Result<Made>>) -> Step<'a> {
    use crate::ast::OpenFlag;
    use crate::vm::OpKind;
    let refused = |what: &str| Step::Done(Err(error(libc::EOPNOTSUPP, format!("{} {}: {what} has no object form (V18, DESIGN_REVIEW.md §3.65)", op.kind.name(), op.path))));
    macro_rules! fd {
        () => {
            match a.fd(op.path) {
                Ok(f) => f,
                Err(e) => return Step::Done(Err(e)),
            }
        };
    }
    match op.kind {
        OpKind::Open => {
            let flags = op.aux & 0xffff_ffff;
            let bit = |f: OpenFlag| flags & (1 << (f as u8)) != 0;
            if bit(OpenFlag::APPEND) || bit(OpenFlag::RDWR) || bit(OpenFlag::EXCL) {
                return refused("O_APPEND, O_RDWR, or O_EXCL");
            }
            // a second open of a path whose upload is unsent would drop that upload, and the
            // bytes written with it, without a word
            if a.fds.own.get(op.path).and_then(|f| f.as_object().map(|h| h.unfinished())).unwrap_or(false) {
                return Step::Done(Err(error(libc::EBUSY, format!("open {}: the handle already open on it has an upload its close never sent; an object is made by its close (V18)", op.path))));
            }
            let upload = match writes(flags).then(|| store.upload(&rest)).transpose() {
                Ok(u) => u.map(|u| std::sync::Mutex::new(Some(u))),
                Err(e) => return Step::Done(Err(e)),
            };
            let file = crate::backend::OpenFile::object(Handle { store: store.clone(), rest, upload, unlinked: Default::default(), listed: Default::default() });
            a.opened(sh, op.path, op.aux, file);
            Step::Done(Ok(0))
        }
        OpKind::Close => {
            // the owner's close sends the object; a sub-actor closing what it inherited does not
            let own = a.fds.own.get(op.path).cloned();
            let up = own.as_deref().and_then(|f| f.as_object().and_then(|h| h.upload.as_ref()).map(|c| c.lock().unwrap().take()));
            let unlinked = own.as_deref().and_then(|f| f.as_object()).is_some_and(|h| h.unlinked.load(std::sync::atomic::Ordering::Relaxed));
            if let Err(e) = a.close(op.path) {
                return Step::Done(Err(e));
            }
            match up {
                None => Step::Done(Ok(0)),
                Some(None) => Step::Done(Err(busy(op))),
                // its path was unlinked while it was open: POSIX leaves no file, so the upload
                // is abandoned (its parts, if any went out, aborted) and makes no object
                Some(Some(up)) if unlinked => Step::Send(Box::pin(async move { Answer::Done(up.discard().await.map(|_| 0)) })),
                Some(Some(up)) => Step::Send(Box::pin(async move { Answer::Done(up.finish().await.map(|_| 0)) })),
            }
        }
        OpKind::Read => {
            let f = fd!();
            if f.as_object().is_some_and(|h| h.upload.is_some()) {
                return Step::Done(Err(io::Error::from_raw_os_error(libc::EBADF)));
            }
            let mut sink = sink.expect("a read is begun with its buffer");
            let read = match store.read(&rest, op.offset as u64) {
                Ok(r) => r,
                Err(e) => return Step::Done(Err(e)),
            };
            Step::Send(Box::pin(async move {
                let r = read.into(sink.bytes()).await.map(|n| n as i64);
                Answer::Read(r, sink.owned())
            }))
        }
        OpKind::Write => {
            let Made { file, mut up, parts } = match made.expect("a write is begun with its bytes made") {
                Ok(m) => m,
                Err(e) => return Step::Done(Err(e)),
            };
            let len = op.len;
            if parts.is_empty() {
                return Step::Done(settle(a, op, Answer::Wrote(file, up, Ok(len))).0);
            }
            Step::Send(Box::pin(async move {
                let r = up.send(parts).await.map(|_| len);
                Answer::Wrote(file, up, r)
            }))
        }
        OpKind::Lseek => {
            // a listed directory's only seek is to its start (`rewinddir`)
            let f = fd!();
            if let Some(h) = f.as_object() {
                h.listed.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            Step::Done(Ok(0))
        }
        OpKind::Fadvise | OpKind::Fsync | OpKind::Fdatasync => Step::Done(a.fd(op.path).map(|_| 0)),
        OpKind::Ioctl => {
            fd!();
            Step::Done(match crate::ast::IoctlRequest::from_code(op.aux) {
                crate::ast::IoctlRequest::TCGETS => Err(io::Error::from_raw_os_error(libc::ENOTTY)),
                _ => Ok(0),
            })
        }
        OpKind::Fstat => {
            let f = fd!();
            match f.as_object().and_then(|h| h.upload.as_ref()) {
                Some(c) => Step::Done(c.lock().unwrap().as_ref().map(|u| u.written() as i64).ok_or_else(|| busy(op))),
                None => {
                    let f = store.stat(&rest);
                    Step::Send(Box::pin(async move { Answer::Done(f.await) }))
                }
            }
        }
        OpKind::Stat => {
            let f = store.stat(&rest);
            Step::Send(Box::pin(async move { Answer::Done(f.await) }))
        }
        // contract 0.42: a HEAD, as `stat` (decided 2026-12-15); ENOENT for a missing object
        OpKind::Access => {
            let f = store.stat(&rest);
            Step::Send(Box::pin(async move { Answer::Done(f.await.map(|_| 0)) }))
        }
        OpKind::Readdir => {
            let h = fd!();
            if h.as_object().is_some_and(|h| h.listed.swap(true, std::sync::atomic::Ordering::Relaxed)) {
                return Step::Done(Ok(0));
            }
            let f = store.list_dir(&rest);
            Step::Send(Box::pin(async move { Answer::Done(f.await.map(|n| n as i64)) }))
        }
        OpKind::Unlink => {
            // a handle open for writing on the path (this actor's, or one it inherited) goes on
            // unnamed, as a POSIX file does: its close makes no object, which would otherwise
            // put back what this removes and leave an object the manifest leaves out
            if let Some(h) = a.fds.get(op.path).as_deref().and_then(|f| f.as_object()).filter(|h| h.upload.is_some()) {
                h.unlinked.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let f = store.delete(&rest);
            Step::Send(Box::pin(async move { Answer::Removed(f.await) }))
        }
        OpKind::Rename => {
            let to = op.path2.unwrap_or("");
            let Some((to_store, to_rest)) = sh.opts.endpoints.object(to) else {
                return Step::Done(Err(error(libc::EXDEV, format!("rename {} to {to}: the target is not in the object store", op.path))));
            };
            if !store.same_bucket(&to_store) {
                return Step::Done(Err(error(libc::EXDEV, format!("rename {} to {to}: the target is in another bucket ({})", op.path, to_store.uri()))));
            }
            // a handle open for writing on the source (and not unlinked) has made no object yet:
            // the copy would find none, or an older one, and its close would put the object back
            // at the old name, where POSIX renames the open file
            if a.fds.get(op.path).as_deref().and_then(|f| f.as_object()).is_some_and(|h| h.upload.is_some() && !h.unlinked.load(std::sync::atomic::Ordering::Relaxed)) {
                return Step::Done(Err(error(libc::EBUSY, format!("rename {} to {to}: the handle open on {} has an upload its close never sent; an object is made by its close, so it is renamed after it (V18)", op.path, op.path))));
            }
            let f = store.rename(&rest, &to_store, &to_rest);
            Step::Send(Box::pin(async move { Answer::Renamed(f.await) }))
        }
        OpKind::Mkdir | OpKind::Rmdir => Step::Done(Ok(0)),
        OpKind::Ftruncate => refused("ftruncate"),
        OpKind::Truncate => refused("truncate"),
        OpKind::Fallocate => refused("fallocate"),
    }
}

/// The answer of `op`'s future, on the actor's thread: what the op returned, and the read's
/// buffer when it owned one.
pub(crate) fn settle(a: &mut crate::run::ActorState, op: &crate::vm::Op, answer: Answer) -> (io::Result<i64>, Option<Vec<u8>>) {
    match answer {
        Answer::Done(r) => (r, None),
        Answer::Read(r, buf) => (r, buf),
        Answer::Removed(r) => (r.map(|_| 0), None),
        Answer::Renamed(r) => {
            if r.is_ok() {
                // a handle open for writing on the target goes on unnamed, as at an unlink: its
                // close would otherwise put its object over the one renamed there
                let to = op.path2.unwrap_or("");
                if let Some(h) = a.fds.get(to).as_deref().and_then(|f| f.as_object()).filter(|h| h.upload.is_some()) {
                    h.unlinked.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            (r.map(|_| 0), None)
        }
        Answer::Wrote(file, up, r) => {
            if let Some(cell) = file.as_object().and_then(|h| h.upload.as_ref()) {
                *cell.lock().unwrap() = Some(up);
            }
            (r, None)
        }
    }
}

#[cfg(feature = "object")]
mod imp {
    use std::io;
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    use futures::StreamExt;
    use object_store::aws::{AmazonS3, AmazonS3Builder, AmazonS3ConfigKey};
    use object_store::path::Path;
    use object_store::{GetOptions, GetRange, MultipartUpload, ObjectStore, ObjectStoreExt, PutMode, PutPayload, UpdateVersion};

    use super::{error, Fut};

    static THREADS: AtomicUsize = AtomicUsize::new(super::DEFAULT_THREADS);
    static RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();

    /// The workers of the runtime the first object call builds (later calls change nothing).
    pub fn set_threads(n: usize) {
        THREADS.store(n.max(1), Ordering::Relaxed);
    }

    pub fn threads() -> usize {
        THREADS.load(Ordering::Relaxed)
    }

    fn runtime() -> io::Result<&'static tokio::runtime::Runtime> {
        RUNTIME.get_or_init(build).as_ref().map_err(|e| error(libc::EAGAIN, e.clone()))
    }

    /// The runtime: its workers, and a thread kept for what blocks (a server's name looked up).
    /// Refused a thread, tokio panics when it is the first, and says nothing when it is another,
    /// whose work, a worker or the lookup, then waits for one without end (RC4). So the kernel is
    /// asked for as many first, and the runtime's own are counted as they start.
    fn build() -> Result<tokio::runtime::Runtime, String> {
        use std::time::{Duration, Instant};
        let refused = |e| format!("{:#}", crate::run::refused_thread("the object engine", e));
        let need = threads() + 1;
        let (hold, wait) = std::sync::mpsc::channel::<()>();
        let wait = std::sync::Arc::new(std::sync::Mutex::new(wait));
        let mut asked = Vec::new();
        let r = (0..need).try_for_each(|_| {
            let wait = wait.clone();
            asked.push(std::thread::Builder::new().spawn(move || {
                drop(wait.lock().map(|w| w.recv()));
                // SAFETY: no arguments, no side effects
                unsafe { libc::gettid() }
            })?);
            Ok(())
        });
        drop(hold);
        let t0 = Instant::now();
        for tid in asked.into_iter().filter_map(|h| h.join().ok()) {
            // joined, a thread counts against the limit until the kernel has released it
            while std::path::Path::new(&format!("/proc/self/task/{tid}")).exists() && t0.elapsed() < Duration::from_secs(1) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        r.map_err(refused)?;
        let started = std::sync::Arc::new(AtomicUsize::new(0));
        let count = started.clone();
        let built = std::panic::catch_unwind(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(threads())
                .thread_name("aeiou-object")
                .thread_keep_alive(Duration::from_secs(365 * 86400))
                .on_thread_start(move || {
                    count.fetch_add(1, Ordering::Relaxed);
                })
                .enable_all()
                .build()
        });
        // the slots just had may be another process's by now: refused its first, tokio panics
        let rt = built.map_err(|p| match format!("{:#}", crate::run::panicked(p)) {
            e if e.contains("can't spawn") => refused(io::Error::from_raw_os_error(libc::EAGAIN)),
            e => format!("the object engine: {e}"),
        })?.map_err(refused)?;
        let t0 = Instant::now();
        loop {
            // asks for a thread where none is idle: one refused for a moment is had after all
            rt.spawn_blocking(|| ());
            for _ in 0..20 {
                if started.load(Ordering::Relaxed) >= need {
                    return Ok(rt);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            if t0.elapsed() > Duration::from_secs(10) {
                rt.shutdown_background();
                return Err(refused(io::Error::from_raw_os_error(libc::EAGAIN)));
            }
        }
    }

    /// How often a waiting thread looks at what may stop it.
    const LOOK: std::time::Duration = std::time::Duration::from_millis(50);

    /// Run `f` on the runtime, the calling thread waiting for it (never one of the
    /// runtime's own threads, where `block_on` panics), or, once `stop` is so, dropping it where
    /// it is (`None`) and waiting for the abort of an upload it held.
    fn wait<F: std::future::Future>(rt: &tokio::runtime::Runtime, f: F, stop: impl Fn() -> bool) -> Option<F::Output> {
        let r = rt.handle().block_on(async {
            let stopped = async {
                while !stop() {
                    tokio::time::sleep(LOOK).await;
                }
            };
            match futures::future::select(std::pin::pin!(f), std::pin::pin!(stopped)).await {
                futures::future::Either::Left((r, _)) => Some(r),
                futures::future::Either::Right(_) => None,
            }
        });
        if r.is_none() {
            aborts();
        }
        r
    }

    /// `f`, an op's request: its answer, or `None` when `stop` was set first; an error when the
    /// engine has no threads.
    pub fn block_until<F: std::future::Future>(f: F, stop: &std::sync::atomic::AtomicBool) -> io::Result<Option<F::Output>> {
        Ok(wait(runtime()?, f, || stop.load(Ordering::Relaxed)))
    }

    /// `f`, any other request of this thread's: its answer, or `Unanswered` when what it is for
    /// was stopped (`stop_with`) and `STOP_WAIT` has passed since, or since it was begun.
    pub fn block<T, E: From<io::Error>>(f: impl std::future::Future<Output = Result<T, E>>) -> Result<T, E> {
        let stops = super::STOPS.with(|s| s.borrow().clone());
        let rt = runtime()?;
        if stops.is_empty() {
            return rt.handle().block_on(f);
        }
        let since = std::cell::OnceCell::new();
        let stop = || stops.iter().any(|s| s.load(Ordering::Relaxed)) && since.get_or_init(std::time::Instant::now).elapsed() >= super::STOP_WAIT;
        wait(rt, f, stop).unwrap_or_else(|| Err(io::Error::other(super::Unanswered).into()))
    }

    /// Tasks on the runtime that hold an upload: an op `spawn`ed by an event loop, and the
    /// abort of an upload dropped on a worker. A run that failed waits for them (`quiesce`)
    /// before the process exits, which would otherwise end them and leave the upload's parts
    /// on the store.
    static PENDING: AtomicUsize = AtomicUsize::new(0);

    struct Pending;

    impl Pending {
        fn new() -> Pending {
            PENDING.fetch_add(1, Ordering::SeqCst);
            Pending
        }
    }

    impl Drop for Pending {
        fn drop(&mut self) {
            PENDING.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// An op `spawn`ed on the runtime, which its loop can stop (`cancel`) when the run fails.
    pub struct Spawned(tokio::task::AbortHandle);

    impl Spawned {
        /// Drop the op where it is (an upload it holds is aborted, a task `quiesce` waits for).
        pub fn cancel(&self) {
            self.0.abort();
        }
    }

    /// Run `f` on the runtime without waiting; `done` gets its answer on a worker.
    pub fn spawn(f: super::Fut<'static, super::Answer>, done: Box<dyn FnOnce(super::Answer) + Send>) -> io::Result<Spawned> {
        // the op's future is dropped before its count: an upload it held counts its abort first
        struct Task {
            f: super::Fut<'static, super::Answer>,
            _pending: Pending,
        }
        let rt = runtime()?;
        let mut t = Task { f, _pending: Pending::new() };
        Ok(Spawned(
            rt.spawn(async move {
                let answer = (&mut t.f).await;
                done(answer);
                drop(t);
            })
            .abort_handle(),
        ))
    }

    /// Wait until no task on the runtime holds an upload, for at most `limit`; `false` when
    /// some still do (their uploads may be left on the store).
    pub fn quiesce(limit: std::time::Duration) -> bool {
        let t0 = std::time::Instant::now();
        while PENDING.load(Ordering::SeqCst) > 0 {
            if t0.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        true
    }

    /// Wait `STOP_WAIT` at most for the aborts of the uploads a failed or stopped run held, and
    /// say so, once, when some are not done; nothing waits for them after that.
    pub fn aborts() {
        static LEFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LEFT.load(Ordering::Relaxed) && !quiesce(super::STOP_WAIT) && !LEFT.swap(true, Ordering::Relaxed) {
            crate::eprintln_or_drop!("warning: the object engine's uploads were not all aborted within {} s; the store may keep parts of them (an incomplete multipart upload)", super::STOP_WAIT.as_secs());
        }
    }

    /// The part buffers of this thread's uploads (an actor's thread, or an event loop's):
    /// buffers of the run's part size, filled by the writes and handed to the store, each
    /// coming back here when the store lets go of it. A write's bytes are made before the op's
    /// clock (`make`), and a buffer the pool lacks is allocated and faulted there, one when the
    /// write needs one (`limits.rs` estimates them), as a POSIX write's comes from the
    /// pre-faulted ring (`run::Ring`): an op is charged only its API.
    type Pool = std::sync::Arc<std::sync::Mutex<Vec<Vec<u8>>>>;

    thread_local! {
        static POOL: Pool = Pool::default();
    }

    /// A part's buffer, its first `len` bytes made: filled by the writes, then handed to the
    /// store; back to `home`, the pool of the thread that took it, when dropped, on whichever
    /// thread that is (under `--s3 async` a worker's: 2026-12-29, RC3 review).
    struct Part {
        v: Vec<u8>,
        len: usize,
        home: Pool,
    }

    impl AsRef<[u8]> for Part {
        fn as_ref(&self) -> &[u8] {
            &self.v[..self.len]
        }
    }

    impl Drop for Part {
        fn drop(&mut self) {
            let v = std::mem::take(&mut self.v);
            if v.len() == super::part_size() as usize {
                self.home.lock().unwrap().push(v);
            }
        }
    }

    fn new_part(n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        crate::run::prefault(v.as_mut_ptr(), n);
        v
    }

    /// A part buffer from this thread's pool, or a new one when it has none.
    fn take_part(n: usize) -> Part {
        let home = POOL.with(|p| p.clone());
        let v = home.lock().unwrap().pop();
        Part { v: v.filter(|v| v.len() == n).unwrap_or_else(|| new_part(n)), len: 0, home }
    }

    /// The parts a write filled, to `send` before it returns.
    pub struct Parts(Vec<PutPayload>);

    impl Parts {
        pub fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    /// An object being written through one handle: the part being filled (`None` before its
    /// first byte), what has been written, and the multipart upload once a part has gone out. Dropped unfinished (a run that failed), it aborts the upload, so the store
    /// keeps no parts.
    pub struct Upload {
        s3: AmazonS3,
        key: Path,
        show: String,
        part: usize,
        buf: Option<Part>,
        written: u64,
        multi: Option<Box<dyn MultipartUpload>>,
        /// Parts sent (or being sent): S3 takes at most `MAX_PARTS`.
        parts: u64,
        /// When the multipart upload was begun.
        begun: std::time::Instant,
    }

    impl Upload {
        /// The object's size so far: every byte written through the handle.
        pub fn written(&self) -> u64 {
            self.written
        }

        /// The part being filled, as a payload (its buffer goes back to the pool it came from
        /// when the store lets go of it).
        fn payload(&mut self) -> PutPayload {
            self.buf.take().map_or_else(PutPayload::default, |p| PutPayload::from(bytes::Bytes::from_owner(p)))
        }

        /// `len` bytes at `offset`, which must be the end of what is written (else
        /// `ESPIPE`), made by `fill(offset, bytes)` into the part being filled; returns the
        /// parts that filled, for `send` before the write returns.
        pub fn fill(&mut self, offset: u64, len: u64, fill: &mut dyn FnMut(u64, &mut [u8])) -> io::Result<Parts> {
            if offset != self.written {
                return Err(io::Error::from_raw_os_error(libc::ESPIPE));
            }
            if offset.saturating_add(len) > super::MAX_OBJECT {
                return Err(error(libc::EFBIG, format!("{}: {} bytes are over S3's largest object, {} (5 TiB)", self.show, offset.saturating_add(len), super::MAX_OBJECT)));
            }
            let mut full = Vec::new();
            let mut at = 0u64;
            while at < len {
                let buf = self.buf.get_or_insert_with(|| take_part(self.part));
                let take = ((len - at) as usize).min(self.part - buf.len);
                fill(offset + at, &mut buf.v[buf.len..buf.len + take]);
                buf.len += take;
                at += take as u64;
                self.written += take as u64;
                if buf.len == self.part {
                    full.push(self.payload());
                }
            }
            Ok(Parts(full))
        }

        /// Send `parts` in order, the first one starting the multipart upload.
        pub async fn send(&mut self, parts: Parts) -> io::Result<()> {
            for data in parts.0 {
                if self.parts == super::MAX_PARTS {
                    let max = super::MAX_PARTS * self.part as u64;
                    return Err(error(libc::EFBIG, format!("{}: over {max} bytes, S3's limit of {} parts per upload in parts of {} MiB; a larger --object-part-mib uploads it", self.show, super::MAX_PARTS, self.part >> 20)));
                }
                if self.multi.is_none() {
                    self.begun = std::time::Instant::now();
                    self.multi = Some(begin(&self.s3, &self.key, &self.show).await?);
                }
                let up = self.multi.as_mut().expect("started");
                self.parts += 1;
                up.put_part(data).await.map_err(|e| io_err(&self.show, e))?;
            }
            Ok(())
        }

        /// The `close`: one `PUT` of what is written when no part has gone out, else the
        /// last part and the completion. The upload stays the handle's until it completes, so
        /// a close stopped on the way (a run that failed) aborts it.
        pub async fn finish(mut self) -> io::Result<()> {
            if self.multi.is_none() {
                let data = self.payload();
                return self.s3.put(&self.key, data).await.map(|_| ()).map_err(|e| io_err(&self.show, e));
            }
            if self.buf.is_some() {
                let last = self.payload();
                self.send(Parts(vec![last])).await?;
            }
            match self.multi.as_mut().expect("started").complete().await {
                Ok(_) => {
                    self.multi = None;
                    Ok(())
                }
                Err(e) if done_before(&e, &self.s3, &self.key, self.written, self.parts, self.begun).await => {
                    self.multi = None;
                    Ok(())
                }
                Err(e) => {
                    let mut up = self.multi.take().expect("started");
                    let _ = up.abort().await;
                    Err(io_err(&self.show, e))
                }
            }
        }

        /// The `close` of a handle whose path was unlinked: no object; the multipart upload,
        /// when a part went out, aborted.
        pub async fn discard(mut self) -> io::Result<()> {
            match self.multi.take() {
                Some(mut up) => up.abort().await.map_err(|e| io_err(&self.show, e)),
                None => Ok(()),
            }
        }
    }

    impl Drop for Upload {
        fn drop(&mut self) {
            if let Some(up) = self.multi.take() {
                abort_dropped(up);
            }
        }
    }

    /// Abort `up`, an upload no one will finish: on one of the runtime's own threads (an
    /// answer no loop took, an op its loop cancelled) the abort goes on the runtime, counted for
    /// `quiesce`; elsewhere it is waited for too (`aborts`).
    fn abort_dropped(mut up: Box<dyn MultipartUpload>) {
        let pending = Pending::new();
        // an upload's runtime is there
        let Ok(rt) = runtime() else { return };
        drop(rt.spawn(async move {
            let _ = up.abort().await;
            drop(pending);
        }));
        if tokio::runtime::Handle::try_current().is_err() {
            aborts();
        }
    }

    /// An upload begun on a task of its own (`begin`), counted for `quiesce` until it is taken
    /// or, dropped untaken (the op that wanted it gone), aborted.
    struct Begun {
        up: Option<Box<dyn MultipartUpload>>,
        _pending: Pending,
    }

    impl Drop for Begun {
        fn drop(&mut self) {
            // the abort is counted before this one's count goes
            if let Some(up) = self.up.take() {
                abort_dropped(up);
            }
        }
    }

    /// Begin the multipart upload of `key` (`CreateMultipartUpload`). The store makes the
    /// upload when the request reaches it, whether or not its answer is taken: an op cancelled
    /// while the request is out (a run that failed) would leave an upload whose id it never
    /// learned, so the request runs on a task of its own, which `quiesce` waits for and which
    /// aborts the upload when the op is gone by the time the answer comes.
    async fn begin(s3: &AmazonS3, key: &Path, show: &str) -> io::Result<Box<dyn MultipartUpload>> {
        let (s3, key, pending) = (s3.clone(), key.clone(), Pending::new());
        let task = runtime()?.spawn(async move {
            let up = s3.put_multipart(&key).await?;
            object_store::Result::Ok(Begun { up: Some(up), _pending: pending })
        });
        match task.await {
            Ok(Ok(mut b)) => Ok(b.up.take().expect("an upload begun")),
            Ok(Err(e)) => Err(io_err(show, e)),
            Err(e) => Err(error(libc::EIO, format!("{show}: the request that begins its upload was stopped ({e})"))),
        }
    }

    /// A ranged `GET` about to be sent: `into` streams the bytes the object has at
    /// `[offset, offset + buf.len())` into `buf` (fewer at its end, none past it).
    pub struct Reader {
        s3: AmazonS3,
        key: Path,
        show: String,
        offset: u64,
    }

    impl Reader {
        pub async fn into(self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let range: Range<u64> = self.offset..self.offset + buf.len() as u64;
            let opts = GetOptions { range: Some(GetRange::Bounded(range)), ..Default::default() };
            let r = match self.s3.get_opts(&self.key, opts).await {
                Ok(r) => r,
                Err(e) if not_satisfiable(&e) => return Ok(0),
                Err(e) => return Err(io_err(&self.show, e)),
            };
            let mut stream = r.into_stream();
            let mut n = 0usize;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|e| io_err(&self.show, e))?;
                let take = chunk.len().min(buf.len() - n);
                buf[n..n + take].copy_from_slice(&chunk[..take]);
                n += take;
            }
            Ok(n)
        }
    }

    /// One endpoint's store: a bucket and the prefix the name's root is placed at. Every
    /// endpoint has a store of its own, so two in one bucket are told apart by their prefixes,
    /// never by the store: `place` is the bucket, the server's URL (every store is built from
    /// the one environment) and the bucket's name.
    pub struct Store {
        uri: String,
        /// Its single `delete` is a `DELETE` of the key.
        s3: AmazonS3,
        /// The same store with the environment's own choice of `DeleteObjects`, for `delete_all`.
        bulk: AmazonS3Builder,
        prefix: String,
        place: (String, String),
        /// The server's URL (`bare_url`; none for the region's own of AWS) and the region.
        server: (Option<String>, String),
    }

    fn io_err(what: &str, e: object_store::Error) -> io::Error {
        let errno = match &e {
            object_store::Error::NotFound { .. } => libc::ENOENT,
            object_store::Error::AlreadyExists { .. } => libc::EEXIST,
            object_store::Error::PermissionDenied { .. } | object_store::Error::Unauthenticated { .. } => libc::EACCES,
            object_store::Error::NotSupported { .. } | object_store::Error::NotImplemented { .. } => libc::EOPNOTSUPP,
            _ => libc::EIO,
        };
        error(errno, format!("{what}: {}", said(&e)))
    }

    /// The library's error as a message or a report says it. It names the request by its URL, the
    /// environment's with all it holds: here without the user and the password of each URL
    /// (`bare_url`, in a text; `hide`'s first, whose ends a text does not tell) and what signs one.
    fn said(e: &dyn std::fmt::Display) -> String {
        let mut e = e.to_string();
        for (held, shown) in HIDDEN.lock().unwrap_or_else(|p| p.into_inner()).iter() {
            e = e.replace(held, shown);
        }
        let mut urls = e.split("://");
        let mut out = urls.next().unwrap_or("").to_string();
        for u in urls {
            let host = u.find(|c: char| "/?#".contains(c) || c.is_whitespace()).unwrap_or(u.len());
            out += "://";
            out += &u[u[..host].rfind('@').map_or(0, |at| at + 1)..];
        }
        crate::capture::scrub_url(&out)
    }

    /// A ranged `GET` whose start is at or past the end of the object: the server's 416, as
    /// `Ranged` reports it. Found by its type in the error's chain, never by the message, which
    /// carries the key and the elapsed time and can hold "416" for any error.
    fn not_satisfiable(e: &object_store::Error) -> bool {
        let mut at: Option<&(dyn std::error::Error + 'static)> = Some(e);
        while let Some(x) = at {
            if x.is::<RangeNotSatisfiable>() {
                return true;
            }
            at = x.source();
        }
        false
    }

    /// A `PUT` with a condition, answered 501: the store has none of them. No use sending it again.
    #[derive(Debug)]
    struct NoConditions;

    impl std::fmt::Display for NoConditions {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("the store takes no conditional PUT (501)")
        }
    }

    impl std::error::Error for NoConditions {}

    /// Whether a conditional `PUT` failed for the store's, or its settings', having none.
    fn no_conditions(e: &object_store::Error) -> bool {
        let mut at: Option<&(dyn std::error::Error + 'static)> = Some(e);
        while let Some(x) = at {
            if x.is::<NoConditions>() {
                return true;
            }
            at = x.source();
        }
        matches!(e, object_store::Error::NotImplemented { .. })
    }

    /// The server's answer 416 to a ranged request, as the error `Ranged` returns for it.
    #[derive(Debug)]
    struct RangeNotSatisfiable;

    impl std::fmt::Display for RangeNotSatisfiable {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("416 Range Not Satisfiable")
        }
    }

    impl std::error::Error for RangeNotSatisfiable {}

    /// The uploads whose completion failed in a way `object_store` sends again, by id.
    static UNSURE: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

    fn unsure(id: &Option<String>) {
        if let Some(id) = id {
            UNSURE.lock().unwrap().insert(id.clone());
        }
    }

    /// The answer 404 to a completion sent again: the store has no such upload, because the first
    /// one did it and its answer was lost, or because the upload is gone.
    #[derive(Debug)]
    struct NoSuchUpload {
        /// The server's clock at the answer (its `Date`), in seconds of 1970.
        now: Option<i64>,
        body: String,
    }

    impl std::fmt::Display for NoSuchUpload {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "404 Not Found to a completion sent again: {}", self.body)
        }
    }

    impl std::error::Error for NoSuchUpload {}

    /// The seconds of 1970 of an HTTP `Date` (`Sun, 06 Nov 1994 08:49:37 GMT`).
    fn http_date(s: &str) -> Option<i64> {
        let mut w = s.split(' ').skip(1);
        let day = w.next()?.parse().ok()?;
        let m = w.next()?;
        let month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].iter().position(|x| *x == m)? as i64 + 1;
        let year = w.next()?.parse().ok()?;
        let mut t = w.next()?.split(':').map(|x| x.parse::<i64>().ok());
        Some(crate::objectlog::days_from_civil(year, month, day) * 86400 + t.next()?? * 3600 + t.next()?? * 60 + t.next()??)
    }

    /// The completion that failed with `e` had been done: `e` is a 404 to its second sending, and
    /// the object at `key` is the one this upload makes, by its size, by the parts its ETag counts
    /// where it is of S3's form, and by its date, not before the upload was begun (AWS dates an
    /// object by its upload's beginning) by the server's own clock. Else the object is another's,
    /// or an older one, and the upload is lost.
    async fn done_before(e: &object_store::Error, s3: &AmazonS3, key: &Path, size: u64, parts: u64, begun: std::time::Instant) -> bool {
        let mut at: Option<&(dyn std::error::Error + 'static)> = Some(e);
        let lost = loop {
            match at {
                Some(x) => match x.downcast_ref::<NoSuchUpload>() {
                    Some(l) => break l,
                    None => at = x.source(),
                },
                None => return false,
            }
        };
        let Ok(m) = s3.head(key).await else { return false };
        let local = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
        // both dates are in whole seconds
        let from = lost.now.unwrap_or_else(local) - begun.elapsed().as_secs() as i64 - 2;
        let counted = m.e_tag.as_deref().and_then(|t| t.trim_matches('"').rsplit_once('-')).and_then(|(_, n)| n.parse::<u64>().ok());
        m.size == size && counted.is_none_or(|n| n == parts) && m.last_modified.timestamp() >= from
    }

    /// object_store's own HTTP client, with a 416 answered as an error of a type of ours: the
    /// crate keeps the status of its errors in a type it does not export, so this is the one
    /// structural way to tell a 416 from a 404 or a 5xx. The body is read first, as the crate
    /// does for an error status, so the connection goes back to the pool. Not retried (`Unknown`).
    #[derive(Debug)]
    struct Ranged;

    #[derive(Debug)]
    struct RangedService(object_store::client::HttpClient);

    impl object_store::client::HttpConnector for Ranged {
        fn connect(&self, options: &object_store::ClientOptions) -> object_store::Result<object_store::client::HttpClient> {
            let inner = object_store::client::ReqwestConnector::default().connect(options)?;
            Ok(object_store::client::HttpClient::new(RangedService(inner)))
        }
    }

    /// The body of a successful answer, watched for what `object_store` sends a request again
    /// for once its head has come: an error on the way (`body`: a `GET` is resumed from there),
    /// and, for the requests whose 200 may hold one (`seen`), an error in the text.
    struct Watched {
        body: object_store::client::HttpResponseBody,
        seen: Option<Vec<u8>>,
    }

    impl http_body::Body for Watched {
        type Data = bytes::Bytes;
        type Error = object_store::client::HttpError;

        fn poll_frame(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
            let r = std::pin::Pin::new(&mut self.body).poll_frame(cx);
            match &r {
                std::task::Poll::Ready(Some(Err(_))) => super::count_retry("body".to_string()),
                std::task::Poll::Ready(Some(Ok(f))) => {
                    if let (Some(seen), Some(d)) = (&mut self.seen, f.data_ref()) {
                        seen.extend_from_slice(d);
                        // the two words `object_store` looks for
                        if let Some(w) = ["InternalError", "SlowDown"].into_iter().find(|w| seen.windows(w.len()).any(|x| x == w.as_bytes())) {
                            super::count_retry(format!("200 {w}"));
                            self.seen = None;
                        }
                    }
                }
                _ => {}
            }
            r
        }

        fn is_end_stream(&self) -> bool {
            self.body.is_end_stream()
        }

        fn size_hint(&self) -> http_body::SizeHint {
            self.body.size_hint()
        }
    }

    impl object_store::client::HttpService for RangedService {
        fn call<'a, 'b>(&'a self, req: object_store::client::HttpRequest) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<object_store::client::HttpResponse, object_store::client::HttpError>> + Send + 'b>>
        where
            'a: 'b,
            Self: 'b,
        {
            Box::pin(async move {
                use object_store::client::HttpErrorKind as K;
                // `object_store` sends a delete again when the store answers 5xx and not when the
                // connection breaks, though it is idempotent as its `PUT`s are: `Request` is the
                // kind it always sends again
                let delete = req.method().as_str() == "DELETE" || (req.method().as_str() == "POST" && req.uri().query() == Some("delete"));
                // the requests whose 200 may hold an error, by which it sends them again
                let copies = req.headers().contains_key("x-amz-copy-source");
                let id = req.uri().query().and_then(|q| q.strip_prefix("uploadId=")).filter(|_| req.method().as_str() == "POST").map(str::to_string);
                let completes = id.is_some() || req.method().as_str() == "POST" && req.uri().query() == Some("delete");
                let conditional = req.method().as_str() == "PUT" && ["if-none-match", "if-match"].iter().any(|h| req.headers().contains_key(*h));
                let r = match self.0.execute(req).await {
                    Ok(r) => r,
                    Err(e) => {
                        // the kinds `object_store` sends again (a timeout or an interruption
                        // when the request is idempotent)
                        let cause = match e.kind() {
                            K::Connect => Some("connect"),
                            K::Request => Some("request"),
                            K::Timeout => Some("timeout"),
                            K::Interrupted => Some("interrupted"),
                            _ => None,
                        };
                        if let Some(c) = cause {
                            unsure(&id);
                            super::count_retry(c.to_string());
                        }
                        if delete && matches!(e.kind(), K::Timeout | K::Interrupted) {
                            return Err(object_store::client::HttpError::new(K::Request, e));
                        }
                        return Err(e);
                    }
                };
                let status = r.status();
                if conditional && status.as_u16() == 501 {
                    return Err(object_store::client::HttpError::new(object_store::client::HttpErrorKind::Unknown, NoConditions));
                }
                if status.is_server_error() || status.as_u16() == 429 || status.as_u16() == 408 {
                    unsure(&id);
                    super::count_retry(status.as_u16().to_string());
                }
                if status.is_success() {
                    let (head, mut body) = r.into_parts();
                    if id.is_some() {
                        // S3 answers a completion 200 and goes on with it: `object_store` fails an
                        // answer that breaks off there, where one that never came is sent again
                        body = match body.bytes().await {
                            Ok(b) => {
                                if ["InternalError", "SlowDown"].iter().any(|w| b.windows(w.len()).any(|x| x == w.as_bytes())) {
                                    unsure(&id);
                                }
                                b.into()
                            }
                            Err(e) => {
                                unsure(&id);
                                super::count_retry("body".to_string());
                                return Err(object_store::client::HttpError::new(K::Request, e));
                            }
                        };
                    }
                    let seen = (copies || completes).then(Vec::new);
                    return Ok(object_store::client::HttpResponse::from_parts(head, object_store::client::HttpResponseBody::new(Watched { body, seen })));
                }
                if status.as_u16() == 404 && id.as_ref().is_some_and(|id| UNSURE.lock().unwrap().remove(id)) {
                    let now = r.headers().get("date").and_then(|d| d.to_str().ok()).and_then(http_date);
                    let body = r.into_body().bytes().await.map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
                    return Err(object_store::client::HttpError::new(object_store::client::HttpErrorKind::Unknown, NoSuchUpload { now, body }));
                }
                if status.as_u16() != 416 {
                    return Ok(r);
                }
                let _ = r.into_body().bytes().await;
                Err(object_store::client::HttpError::new(object_store::client::HttpErrorKind::Unknown, RangeNotSatisfiable))
            })
        }
    }

    /// The engine's HTTP client: `object_store`'s defaults but the request timeout, which is
    /// none (`runner/REFERENCE.md` §16, *Timeouts and retries*). The crate's 30 s from the first
    /// byte sent to the last received cut off a part of `--object-part-mib` that the store
    /// takes longer to take, sent it again, and failed the op; a POSIX op has no deadline
    /// either, and how long the store takes is what the run measures. The connect timeout
    /// (5 s) stays: a server that does not accept a connection is down. The client keys of the
    /// environment (`AWS_TIMEOUT`, `AWS_CONNECT_TIMEOUT`, `AWS_ALLOW_HTTP`, …) apply as before.
    fn client_options() -> object_store::ClientOptions {
        let mut o = object_store::ClientOptions::new().with_timeout_disabled();
        for (k, v) in std::env::vars() {
            if let Some(key) = k.to_ascii_lowercase().strip_prefix("aws_").and_then(|k| k.parse::<object_store::ClientConfigKey>().ok()) {
                if key == object_store::ClientConfigKey::ProxyUrl {
                    // empty is not set (`from_env`)
                    if v.is_empty() {
                        continue;
                    }
                    hide(&v);
                }
                o = o.with_config(key, v);
            }
        }
        o
    }

    /// A boolean of the environment, as `object_store` reads one.
    fn yes(v: &str) -> bool {
        matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes" | "y")
    }

    /// Once a process, on stderr: the environment names no credentials, so the engine's first
    /// request asks the instance metadata service, which is right on EC2 and elsewhere is 17 s of
    /// silence and an error that names no variable (2026-12-29, RC3 review). The sources of
    /// `AmazonS3Builder::build`, in its order.
    fn say_no_credentials(b: &AmazonS3Builder) {
        use AmazonS3ConfigKey as K;
        static SAID: std::sync::Once = std::sync::Once::new();
        let has = |k: K| b.get_config_value(&k).is_some();
        let named = has(K::AccessKeyId)
            || has(K::SecretAccessKey)
            || (has(K::WebIdentityTokenFile) && has(K::RoleArn))
            || has(K::ContainerCredentialsRelativeUri)
            || (has(K::ContainerCredentialsFullUri) && has(K::ContainerAuthorizationTokenFile));
        let unsigned = b.get_config_value(&K::SkipSignature).is_some_and(|v| yes(&v));
        if !named && !unsigned {
            SAID.call_once(|| {
                crate::eprintln_or_drop!("note: no S3 credentials in the environment (AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY): asking the instance metadata service, which answers on EC2 alone; elsewhere the first request fails after some 20 s");
            });
        }
    }

    /// What the URLs of the environment hold up to their last `@`, and what `said` puts there.
    static HIDDEN: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

    /// Has `said` leave out all that stands before the host in `url`, wherever its password ends.
    fn hide(url: &str) {
        let Some(at) = url.rfind('@') else { return };
        let (held, scheme) = (&url[..=at], url.split_once("://").map(|(s, _)| s));
        // without a scheme, a user alone is a word any text may hold
        if scheme.is_some() || held.contains(':') {
            let shown = scheme.filter(|s| s.chars().all(|c| c.is_ascii_alphanumeric())).map_or(String::new(), |s| format!("{s}://"));
            let mut hidden = HIDDEN.lock().unwrap_or_else(|p| p.into_inner());
            if !hidden.iter().any(|(h, _)| h == held) {
                hidden.push((held.to_string(), shown));
                hidden.sort_by_key(|(h, _)| std::cmp::Reverse(h.len()));
            }
        }
    }

    /// The variables whose value is a URL; the library's own name of each is in the environment.
    fn is_url(key: &AmazonS3ConfigKey) -> bool {
        use AmazonS3ConfigKey as K;
        matches!(key, K::S3Endpoint | K::Endpoint | K::StsEndpoint | K::MetadataEndpoint | K::ContainerCredentialsFullUri | K::Client(object_store::ClientConfigKey::ProxyUrl))
    }

    /// `AmazonS3Builder::from_env`, a URL's variable that is empty taken as not set, and the names
    /// of the variables the URLs came from (`AWS_ENDPOINT` and `AWS_ENDPOINT_URL` are one key).
    fn from_env() -> (AmazonS3Builder, Vec<(AmazonS3ConfigKey, String)>) {
        let (mut b, mut urls) = (AmazonS3Builder::new(), Vec::new());
        for (var, value) in std::env::vars_os() {
            let (Some(var), Some(value)) = (var.to_str(), value.to_str()) else { continue };
            let Some(key) = var.starts_with("AWS_").then(|| var.to_ascii_lowercase().parse::<AmazonS3ConfigKey>().ok()).flatten() else { continue };
            if is_url(&key) {
                if value.is_empty() {
                    continue;
                }
                hide(value);
                urls.retain(|(k, _)| *k != key);
                urls.push((key.clone(), var.to_string()));
            }
            b = b.with_config(key, value);
        }
        (b, urls)
    }

    /// Whether the engine will use the URL `key` of the environment: `AmazonS3Builder::build`'s
    /// choice of the endpoint, and of where credentials come from.
    fn used(b: &AmazonS3Builder, key: &AmazonS3ConfigKey) -> bool {
        use AmazonS3ConfigKey as K;
        let has = |k: K| b.get_config_value(&k).is_some();
        let fixed = has(K::AccessKeyId) || has(K::SecretAccessKey) || b.get_config_value(&K::SkipSignature).is_some_and(|v| yes(&v));
        let web = has(K::WebIdentityTokenFile) && has(K::RoleArn);
        let relative = has(K::ContainerCredentialsRelativeUri);
        let full = has(K::ContainerCredentialsFullUri) && has(K::ContainerAuthorizationTokenFile);
        match key {
            K::Endpoint => !has(K::S3Endpoint),
            K::StsEndpoint => !fixed && web,
            K::ContainerCredentialsFullUri => !fixed && !web && !relative && full,
            K::MetadataEndpoint => !fixed && !web && !relative && !full,
            _ => true,
        }
    }

    /// Whether the library's own request takes `url`; it panics at its first on one it does not.
    fn is_uri_of_http(url: &str) -> bool {
        let mut request = object_store::client::HttpRequest::new(object_store::client::HttpRequestBody::empty());
        url.parse().map(|u| *request.uri_mut() = u).is_ok()
    }

    /// Why a URL of the environment is refused, its value unsaid: where its password ends cannot
    /// be told, so a part of it would be taken for the host or the path, or the library fails on
    /// it. A `proxy`'s may be of any scheme or none, and is parsed by the library with an error,
    /// not a panic, more leniently than a request's.
    fn unusable(url: &str, proxy: bool) -> Option<String> {
        let (scheme, rest) = match url.split_once("://") {
            Some(u) => u,
            None if proxy => ("http", url),
            None => return Some("it does not begin with `http://` or `https://`".into()),
        };
        let (host, path) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
        if path.contains('@') && host.contains(':') && !host.starts_with('[') {
            return Some("an `@` stands after a `/`, `?` or `#`, so where its password ends cannot be told: write a `/` in a password as %2F, a `?` as %3F, a `#` as %23, and an `@` in a path as %40".into());
        }
        if proxy {
            return None;
        }
        if !["http", "https"].iter().any(|s| scheme.eq_ignore_ascii_case(s)) {
            return Some("it does not begin with `http://` or `https://`".into());
        }
        let (user, host) = host.rsplit_once('@').unwrap_or(("", host));
        let mut refused: Vec<char> = Vec::new();
        let in_user = |c: char| is_uri_of_http(&format!("http://u:{c}@h/"));
        let in_path = |c: char| is_uri_of_http(&format!("http://h/{c}"));
        for c in user.chars().filter(|c| !in_user(*c)).chain(path.chars().filter(|c| !in_path(*c))) {
            if !refused.contains(&c) {
                refused.push(c);
            }
        }
        if !refused.is_empty() {
            let each = refused.iter().map(|c| format!("`{}` as {}", c.escape_debug(), c.to_string().bytes().map(|b| format!("%{b:02X}")).collect::<String>()));
            return Some(format!("it holds what a URL must write escaped: {}", each.collect::<Vec<_>>().join(", ")));
        }
        let (name, port) = match host.strip_prefix('[').and_then(|h| h.split_once(']')) {
            Some((ip, "")) => (ip, ""),
            Some((ip, port)) => (ip, port.strip_prefix(':').unwrap_or("?")),
            None => host.split_once(':').unwrap_or((host, "")),
        };
        let named = match host.starts_with('[') {
            true => name.parse::<std::net::Ipv6Addr>().is_ok(),
            false => !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || "-._".contains(c)),
        };
        if !named || !(port.is_empty() || port.bytes().all(|c| c.is_ascii_digit()) && port.parse::<u16>().is_ok()) {
            return Some("its host is not a name or an address in ASCII, or its port no number to 65535".into());
        }
        (!is_uri_of_http(url)).then(|| "it does not parse".into())
    }

    /// A server's URL as a message or a report shows it: no user, password, or query, where a
    /// URL may carry a secret.
    fn bare_url(url: &str) -> String {
        let (scheme, rest) = url.split_once("://").unwrap_or(("https", url));
        // past the last `@`, whatever characters a password has before it
        let rest = rest.rsplit_once('@').map_or(rest, |(_, r)| r);
        format!("{scheme}://{}", rest.split(['?', '#']).next().unwrap_or("").trim_end_matches('/'))
    }

    /// `object_store`'s retry policy, pinned here: a request the store answers 5xx, 429, or
    /// 408, or the connection fails, is sent again up to 10 times within 180 s of the first,
    /// after a backoff from 100 ms doubling to 15 s, as an S3 SDK does (the application's
    /// API, so part of the op), each retry counted (`retries`) and reported.
    fn retry_config() -> object_store::RetryConfig {
        object_store::RetryConfig { backoff: object_store::BackoffConfig::default(), max_retries: 10, retry_timeout: std::time::Duration::from_secs(180) }
    }

    /// The listed object `o` is the marker of the directory `key` itself: a key that ends in `/`,
    /// what a console's "Create folder" puts, whose `Path` is its name without the `/`. It is the
    /// directory and nothing in it (2026-12-29, RC3 review); no other object below `key` can have
    /// `key`'s own name.
    fn marks(key: &Path, o: &Path) -> bool {
        o == key
    }

    /// Some object below `key` other than one whose last component starts
    /// with `except`; `marker` counts `key`'s own marker, which makes it a directory that exists.
    async fn any_below(s3: &AmazonS3, key: &Path, except: Option<&str>, marker: bool) -> io::Result<bool> {
        let prefix = if key.as_ref().is_empty() { None } else { Some(key) };
        let mut list = s3.list(prefix);
        while let Some(o) = list.next().await {
            let o = o.map_err(|e| io_err(key.as_ref(), e))?;
            if !marker && marks(key, &o.location) {
                continue;
            }
            match except {
                Some(x) if o.location.filename().is_some_and(|f| f.starts_with(x)) => continue,
                _ => return Ok(true),
            }
        }
        Ok(false)
    }

    impl Store {
        /// `s3://BUCKET[/PREFIX]`, the store from the environment.
        pub fn open(uri: &str) -> anyhow::Result<Store> {
            super::check_uri(uri)?;
            let rest = uri.strip_prefix("s3://").unwrap_or(uri);
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            // no key has an empty component (`key`), so the names `full` compares have none either
            let prefix = prefix.split('/').filter(|c| !c.is_empty()).collect::<Vec<_>>().join("/");
            let (b, urls) = from_env();
            let mut b = b.with_bucket_name(bucket).with_http_connector(Ranged).with_client_options(client_options()).with_retry(retry_config());
            if std::env::var_os("AWS_VIRTUAL_HOSTED_STYLE_REQUEST").is_none() {
                b = b.with_virtual_hosted_style_request(false);
            }
            for (key, var) in &urls {
                let proxy = matches!(key, AmazonS3ConfigKey::Client(_));
                if let Some(why) = b.get_config_value(key).filter(|_| used(&b, key)).and_then(|u| unusable(&u, proxy)) {
                    anyhow::bail!("{var} is not a URL the engine can use, http://[USER:PASSWORD@]HOST[:PORT][/PATH]: {why} (its value, which may hold a password, is not repeated here)");
                }
            }
            let url = b.get_config_value(&AmazonS3ConfigKey::S3Endpoint).or_else(|| b.get_config_value(&AmazonS3ConfigKey::Endpoint));
            if let Some(url) = &url {
                // the HTTP client refuses it at its first request, as a "builder error"
                let allowed = client_options().get_config_value(&object_store::ClientConfigKey::AllowHttp).is_some_and(|v| yes(&v));
                if url.to_ascii_lowercase().starts_with("http://") && !allowed {
                    let key = if b.get_config_value(&AmazonS3ConfigKey::S3Endpoint).is_some() { AmazonS3ConfigKey::S3Endpoint } else { AmazonS3ConfigKey::Endpoint };
                    let var = urls.iter().find(|(k, _)| *k == key).map_or("AWS_ENDPOINT_URL", |(_, v)| v);
                    anyhow::bail!("{var} is plain HTTP ({}), which the engine uses only with AWS_ALLOW_HTTP=true", bare_url(url));
                }
            }
            say_no_credentials(&b);
            let place = (b.get_config_value(&AmazonS3ConfigKey::Endpoint).unwrap_or_default(), bucket.to_string());
            // `object_store` deletes one object by a bulk `DeleteObjects` (`POST /BUCKET?delete`)
            // unless told not to; an application's delete of an object is a `DELETE` (RC3 review)
            let bulk = b.clone();
            let region = b.get_config_value(&AmazonS3ConfigKey::Region).unwrap_or_else(|| "us-east-1".to_string());
            let s3 = b.with_disable_bulk_delete(true).build().map_err(|e| anyhow::anyhow!("{uri}: {}", said(&e)))?;
            let store = Store { uri: uri.trim_end_matches('/').to_string(), s3, bulk, prefix, place, server: (url.as_deref().map(bare_url), region) };
            let (server, region) = store.server();
            let _ = super::SERVER.set((server, region.to_string()));
            Ok(store)
        }

        pub fn uri(&self) -> &str {
            &self.uri
        }

        /// The server the environment names, as a report shows it (AWS's own when it names none),
        /// and the region.
        pub fn server(&self) -> (String, &str) {
            (self.server.0.clone().unwrap_or_else(|| format!("https://s3.{}.amazonaws.com", self.server.1)), &self.server.1)
        }

        /// `other` is the same bucket on the same server: its keys and this store's are one
        /// key space, whatever their endpoints' prefixes.
        pub fn same_bucket(&self, other: &Store) -> bool {
            self.place == other.place
        }

        /// The name of `rest` in the bucket, its endpoint's prefix included (unencoded, as the
        /// abstract and the endpoint spell it).
        pub fn full(&self, rest: &str) -> String {
            let rest = rest.split('/').filter(|c| !c.is_empty()).collect::<Vec<_>>().join("/");
            match (self.prefix.is_empty(), rest.is_empty()) {
                (true, _) => rest,
                (false, true) => self.prefix.clone(),
                (false, false) => format!("{}/{rest}", self.prefix),
            }
        }

        /// The key of `rest` (a path below the endpoint's root, `""` for the root itself):
        /// the name as the application writes it, byte for byte (`Path::parse`; `Path::from`
        /// percent-encodes `~ [ ] # %` and more, so the bucket held other names than the POSIX
        /// tree, and a listed key keyed again named another object). Empty components go, as
        /// POSIX resolves `a//b`; a component no key holds as POSIX does (`.`, `..`, a control
        /// character) is `EINVAL`.
        fn key(&self, rest: &str) -> io::Result<Path> {
            let parts: Vec<&str> = self.prefix.split('/').chain(rest.split('/')).filter(|c| !c.is_empty()).collect();
            if let Some(c) = parts.iter().find(|c| **c == "." || **c == ".." || c.chars().any(|x| x.is_ascii_control())) {
                return Err(error(libc::EINVAL, format!("{}: no object key holds the component {c:?} (`.`, `..`, or a control character)", self.show(rest))));
            }
            Path::parse(parts.join("/")).map_err(|e| error(libc::EINVAL, format!("{}: {e}", self.show(rest))))
        }

        /// Where `rest` is, for messages.
        pub fn show(&self, rest: &str) -> String {
            if rest.is_empty() { self.uri.clone() } else { format!("{}/{}", self.uri, rest.trim_matches('/')) }
        }

        /// The ranged `GET` of a read at `offset` of `rest`, owning what it needs.
        pub fn read(&self, rest: &str, offset: u64) -> io::Result<Reader> {
            Ok(Reader { s3: self.s3.clone(), key: self.key(rest)?, show: self.show(rest), offset })
        }

        /// `HEAD`: the object's size; for no object, size 0 when a `LIST` finds a key below
        /// it (a directory), `ENOENT` otherwise.
        pub fn stat(&self, rest: &str) -> Fut<'static, io::Result<i64>> {
            let (s3, key, show) = (self.s3.clone(), self.key(rest), self.show(rest));
            Box::pin(async move {
                let key = key?;
                match s3.head(&key).await {
                    Ok(m) => Ok(m.size as i64),
                    Err(object_store::Error::NotFound { .. }) => {
                        if any_below(&s3, &key, None, true).await? { Ok(0) } else { Err(error(libc::ENOENT, format!("{show}: no such object"))) }
                    }
                    Err(e) => Err(io_err(&show, e)),
                }
            })
        }

        /// `LIST` with the delimiter `/` below `rest`: its objects and common prefixes,
        /// not counting names that begin with `.aeiou` (`schema/README.md` §6).
        pub fn list_dir(&self, rest: &str) -> Fut<'static, io::Result<usize>> {
            let (s3, key, show) = (self.s3.clone(), self.key(rest), self.show(rest));
            Box::pin(async move {
                let key = key?;
                let prefix = if key.as_ref().is_empty() { None } else { Some(&key) };
                let l = s3.list_with_delimiter(prefix).await.map_err(|e| io_err(&show, e))?;
                let hidden = |p: &Path| p.filename().is_some_and(|f| f.starts_with(".aeiou"));
                Ok(l.objects.iter().filter(|o| !hidden(&o.location) && !marks(&key, &o.location)).count() + l.common_prefixes.iter().filter(|p| !hidden(p)).count())
            })
        }

        /// Is there any key below `rest`?
        pub fn non_empty(&self, rest: &str) -> io::Result<bool> {
            let key = self.key(rest)?;
            block(any_below(&self.s3, &key, None, false))
        }

        /// `non_empty`, but for objects named `except…` (a manifest another rank wrote).
        pub fn non_empty_except(&self, rest: &str, except: &str) -> io::Result<bool> {
            let key = self.key(rest)?;
            block(any_below(&self.s3, &key, Some(except), false))
        }

        /// The whole object, or `None` when there is none.
        pub fn get(&self, rest: &str) -> io::Result<Option<Vec<u8>>> {
            let key = self.key(rest)?;
            block(async {
                match self.s3.get(&key).await {
                    Ok(r) => r.bytes().await.map(|b| Some(b.to_vec())).map_err(|e| io_err(&self.show(rest), e)),
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Err(e) => Err(io_err(&self.show(rest), e)),
                }
            })
        }

        /// An upload of the object at `rest`, in parts of `--object-part-mib`; nothing is
        /// sent until a part fills or the handle closes.
        pub fn upload(&self, rest: &str) -> io::Result<Upload> {
            Ok(Upload { s3: self.s3.clone(), key: self.key(rest)?, show: self.show(rest), part: super::part_size() as usize, buf: None, written: 0, multi: None, parts: 0, begun: std::time::Instant::now() })
        }

        /// `DELETE` (a missing key is no error, as S3 has it).
        pub fn delete(&self, rest: &str) -> Fut<'static, io::Result<()>> {
            let (s3, key, show) = (self.s3.clone(), self.key(rest), self.show(rest));
            Box::pin(async move { s3.delete(&key?).await.map_err(|e| io_err(&show, e)) })
        }

        /// A copy on the server and a `DELETE` of the source; `to` is below the prefix of
        /// `into`, a store of the same bucket (`same_bucket`): this one or another endpoint's.
        /// The copy is one `CopyObject`, which S3 refuses for a source over 5 GiB; `object_store`
        /// has no multipart copy (`UploadPartCopy`), so a copy that fails is followed by a
        /// `HEAD` of the source, and one over 5 GiB is `EFBIG`, naming the limit (a store
        /// that copies more, as MinIO does, renames it).
        pub fn rename(&self, from: &str, into: &Store, to: &str) -> Fut<'static, io::Result<()>> {
            let (s3, f, t, show) = (self.s3.clone(), self.key(from), into.key(to), self.show(from));
            Box::pin(async move {
                let (f, t) = (f?, t?);
                if let Err(e) = s3.copy(&f, &t).await {
                    let size = s3.head(&f).await.map(|m| m.size).unwrap_or(0);
                    return Err(too_big_to_copy(&show, size, &e).unwrap_or_else(|| io_err(&show, e)));
                }
                s3.delete(&f).await.map_err(|e| io_err(&show, e))
            })
        }

        /// Every key below `rest` (a recursive `LIST`), as paths below the endpoint's prefix:
        /// the names as stored, which `key` gives back unchanged (`delete_all`, a resume's
        /// comparison with the names it makes).
        pub fn keys_below(&self, rest: &str) -> io::Result<Vec<String>> {
            let key = self.key(rest)?;
            let strip = if self.prefix.is_empty() { String::new() } else { format!("{}/", self.prefix) };
            block(async {
                let prefix = if key.as_ref().is_empty() { None } else { Some(&key) };
                let mut out = Vec::new();
                let mut l = self.s3.list(prefix);
                while let Some(m) = l.next().await {
                    let m = m.map_err(|e| io_err(&self.show(rest), e))?;
                    if marks(&key, &m.location) {
                        continue;
                    }
                    let k = m.location.as_ref();
                    out.push(k.strip_prefix(strip.as_str()).unwrap_or(k).to_string());
                }
                out.sort();
                Ok(out)
            })
        }

        /// Remove every key of `rests` (paths below the endpoint's prefix) in batches
        /// (`DeleteObjects`): the housekeeping of a run's start and of a datagen, no op of a run.
        pub fn delete_all(&self, rests: &[String]) -> io::Result<()> {
            let keys = rests.iter().map(|r| self.key(r)).collect::<io::Result<Vec<Path>>>()?;
            let keys: Vec<object_store::Result<Path>> = keys.into_iter().map(Ok).collect();
            let s3 = self.bulk.clone().build().map_err(|e| io_err(&self.uri, e))?;
            block(async {
                let mut s = s3.delete_stream(futures::stream::iter(keys).boxed());
                while let Some(r) = s.next().await {
                    r.map_err(|e| io_err(&self.uri, e))?;
                }
                Ok(())
            })
        }

        /// The whole object and its entity tag, or `None` when there is none.
        pub fn get_tagged(&self, rest: &str) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
            let key = self.key(rest)?;
            block(async {
                match self.s3.get(&key).await {
                    Ok(r) => {
                        let tag = r.meta.e_tag.clone();
                        r.bytes().await.map(|b| Some((b.to_vec(), tag))).map_err(|e| io_err(&self.show(rest), e))
                    }
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Err(e) => Err(io_err(&self.show(rest), e)),
                }
            })
        }

        /// One `PUT` of an object where there is none (`If-None-Match: *`): whether this made it.
        pub fn put_new(&self, rest: &str, data: Vec<u8>) -> io::Result<bool> {
            self.put_when(rest, data, PutMode::Create)
        }

        /// One `PUT` over the object of the entity tag `tag` (`If-Match`): whether it was there still.
        pub fn put_over(&self, rest: &str, data: Vec<u8>, tag: Option<String>) -> io::Result<bool> {
            self.put_when(rest, data, PutMode::Update(UpdateVersion { e_tag: tag, version: None }))
        }

        /// (On a store that has no conditional `PUT` a plain one: the caller has looked just before.)
        fn put_when(&self, rest: &str, data: Vec<u8>, mode: PutMode) -> io::Result<bool> {
            let (key, data) = (self.key(rest)?, PutPayload::from(data));
            block(async {
                match self.s3.put_opts(&key, data.clone(), mode.into()).await {
                    Ok(_) => Ok(true),
                    Err(e) if no_conditions(&e) => self.s3.put(&key, data).await.map(|_| true).map_err(|e| io_err(&self.show(rest), e)),
                    Err(object_store::Error::AlreadyExists { .. } | object_store::Error::Precondition { .. }) => Ok(false),
                    Err(e) => Err(io_err(&self.show(rest), e)),
                }
            })
        }

        /// One `PUT` of the whole object.
        pub fn put(&self, rest: &str, data: Vec<u8>) -> io::Result<()> {
            let key = self.key(rest)?;
            block(async { self.s3.put(&key, PutPayload::from(data)).await.map(|_| ()).map_err(|e| io_err(&self.show(rest), e)) })
        }

        /// An object of `size` bytes whose content `fill(offset, part)` writes, part by part:
        /// one `PUT` when it fits in one part, a multipart upload otherwise, in parts of `part`
        /// bytes or of the size that keeps them within S3's 10,000 (`part_for`), each part sent
        /// before the next is made. An object over 5 TiB is refused before anything is sent.
        /// A `fill` that fails (the writer drifted from the layout, the datagen is stopping)
        /// sends no more: the upload is aborted, never completed with what it has, so no
        /// object is made and its error is the one returned.
        pub fn put_parts(&self, rest: &str, size: u64, part: u64, fill: &mut dyn FnMut(u64, &mut [u8]) -> anyhow::Result<()>) -> anyhow::Result<()> {
            let show = self.show(rest);
            let Some(part) = super::part_for(size, part) else {
                return Err(error(libc::EFBIG, format!("{show}: {size} bytes are over S3's largest object, {} (5 TiB)", super::MAX_OBJECT)).into());
            };
            let mut make = |at: u64, len: u64| -> anyhow::Result<Vec<u8>> {
                let mut v = vec![0u8; len as usize];
                fill(at, &mut v)?;
                Ok(v)
            };
            if size <= part {
                return Ok(self.put(rest, make(0, size)?)?);
            }
            let key = self.key(rest)?;
            // held as a run's upload is, so one dropped on the way (`block`) is aborted
            let mut up = Upload { s3: self.s3.clone(), key, show, part: part as usize, buf: None, written: 0, multi: None, parts: 0, begun: std::time::Instant::now() };
            block(async {
                up.multi = Some(begin(&up.s3, &up.key, &up.show).await?);
                let r = send_parts(up.multi.as_mut().expect("begun").as_mut(), size, part, &up.show, &mut make, Some((&up.s3, &up.key, up.begun))).await;
                up.multi = None;
                r
            })
        }
    }

    /// A rename's copy that failed, of a source of `size` bytes: past S3's limit on one
    /// `CopyObject` (5 GiB), the error that says so.
    fn too_big_to_copy(show: &str, size: u64, e: &dyn std::fmt::Display) -> Option<io::Error> {
        (size > super::MAX_PART).then(|| {
            error(
                libc::EFBIG,
                format!("{show}: {size} bytes: S3 copies at most 5 GiB in one CopyObject, and object_store {} has no multipart copy (UploadPartCopy), so a rename of an object over 5 GiB has no object form here ({})", super::LIBRARY_VERSION, said(e)),
            )
        })
    }

    /// The parts of an object of `size` bytes, `part` bytes each, made by `make(at, len)`,
    /// sent in order through `up` and completed; on any error (the store's, or `make`'s) the
    /// upload is aborted, so the store keeps no parts of it and no object is made, and the
    /// error is the one that stopped it. `to`: where it goes and when it was begun, for a
    /// completion whose answer was lost (`done_before`).
    async fn send_parts(up: &mut dyn MultipartUpload, size: u64, part: u64, show: &str, make: &mut dyn FnMut(u64, u64) -> anyhow::Result<Vec<u8>>, to: Option<(&AmazonS3, &Path, std::time::Instant)>) -> anyhow::Result<()> {
        let r = async {
            let mut at = 0u64;
            while at < size {
                let len = (size - at).min(part);
                up.put_part(PutPayload::from(make(at, len)?)).await.map_err(|e| io_err(show, e))?;
                at += len;
            }
            match (up.complete().await, to) {
                (Ok(_), _) => Ok(()),
                (Err(e), Some((s3, key, begun))) if done_before(&e, s3, key, size, size.div_ceil(part), begun).await => Ok(()),
                (Err(e), _) => Err(anyhow::Error::from(io_err(show, e))),
            }
        }
        .await;
        if r.is_err() {
            let _ = up.abort().await;
        }
        r
    }

    #[cfg(test)]
    mod tests {
        use std::sync::{Arc, Mutex};

        use object_store::{MultipartUpload, PutPayload, PutResult, UploadPart};

        use super::*;

        /// A multipart upload that sends nothing: it logs its calls, and fails the part
        /// numbered `fail_part` (from 1) or the completion when told to.
        #[derive(Debug, Default)]
        struct Fake {
            log: Arc<Mutex<Vec<String>>>,
            parts: u64,
            fail_part: Option<u64>,
            fail_complete: bool,
        }

        fn failed(what: &str) -> object_store::Error {
            object_store::Error::Generic { store: "fake", source: what.into() }
        }

        impl MultipartUpload for Fake {
            fn put_part(&mut self, data: PutPayload) -> UploadPart {
                self.parts += 1;
                self.log.lock().unwrap().push(format!("part {} {}", self.parts, data.content_length()));
                let fail = self.fail_part == Some(self.parts);
                Box::pin(async move { if fail { Err(failed("part refused")) } else { Ok(()) } })
            }

            fn complete<'a, 'b>(&'a mut self) -> std::pin::Pin<Box<dyn std::future::Future<Output = object_store::Result<PutResult>> + Send + 'b>>
            where
                'a: 'b,
                Self: 'b,
            {
                self.log.lock().unwrap().push("complete".into());
                let fail = self.fail_complete;
                Box::pin(async move { if fail { Err(failed("completion refused")) } else { Ok(PutResult { e_tag: None, version: None, extensions: Default::default() }) } })
            }

            fn abort<'a, 'b>(&'a mut self) -> std::pin::Pin<Box<dyn std::future::Future<Output = object_store::Result<()>> + Send + 'b>>
            where
                'a: 'b,
                Self: 'b,
            {
                self.log.lock().unwrap().push("abort".into());
                Box::pin(async { Ok(()) })
            }
        }

        fn send(fake: &mut Fake, size: u64, part: u64) -> anyhow::Result<()> {
            block(send_parts(fake, size, part, "s3://b/k", &mut |_, len| Ok(vec![0; len as usize]), None))
        }

        /// A part that cannot be made (a container writer that drifted from its layout, a
        /// datagen stopping) sends nothing more and is never completed: the upload is
        /// aborted, so no object is left with zeros where the part was (RC1 review).
        /// A write takes the part buffers its bytes need and no more (RC3 review: a second one was
        /// made for every writing thread, 8 MiB resident beside an object of 4 KiB), and a part the
        /// store has let go of is filled again (RC1 review).
        #[test]
        fn a_write_takes_the_part_buffers_it_needs_and_they_are_filled_again() {
            let n = super::super::part_size() as usize;
            let s3 = AmazonS3Builder::new().with_bucket_name("b").with_region("us-east-1").with_endpoint("http://127.0.0.1:9").with_allow_http(true).build().unwrap();
            let mut up = Upload { s3, key: Path::from("k"), show: "s3://b/k".into(), part: n, buf: None, written: 0, multi: None, parts: 0, begun: std::time::Instant::now() };
            let pooled = || POOL.with(|p| p.lock().unwrap().iter().map(|v| v.as_ptr() as usize).collect::<Vec<_>>());
            up.fill(0, 4096, &mut |_, b| b.fill(7)).unwrap();
            let first = up.buf.as_ref().unwrap().v.as_ptr() as usize;
            assert!(pooled().is_empty(), "one buffer for 4 KiB, and none beside it");
            // to the end of the part, and one byte of a second
            let parts = up.fill(4096, n as u64 - 4095, &mut |_, b| b.fill(7)).unwrap();
            assert_eq!((parts.0.len(), pooled().len()), (1, 0));
            assert_eq!(parts.0[0].as_ref()[0].as_ptr() as usize, first);
            let made = [first, up.buf.as_ref().unwrap().v.as_ptr() as usize];
            // the store done with the part, it is back, and the next one filled
            drop(parts);
            assert_eq!(pooled(), [first]);
            let parts = up.fill(n as u64 + 1, n as u64, &mut |_, b| b.fill(7)).unwrap();
            assert!(pooled().is_empty() && made.contains(&(up.buf.as_ref().unwrap().v.as_ptr() as usize)));
            drop(parts);
            // the last part, handed to the store on another thread (a worker under `--s3 async`,
            // which runs the close) and let go of there, is back in the pool it was taken from
            let up = std::thread::spawn(move || {
                drop(up.payload());
                assert_eq!(POOL.with(|p| p.lock().unwrap().len()), 0, "nothing takes a part from a worker's pool");
            });
            up.join().unwrap();
            assert_eq!(pooled().len(), 2);
            assert!(pooled().iter().all(|p| made.contains(p)));
        }

        #[test]
        fn a_rename_of_an_object_over_5_gib_names_the_copy_limit() {
            assert!(too_big_to_copy("s3://b/k", 5 << 30, &"refused").is_none());
            let e = too_big_to_copy("s3://b/k", (5 << 30) + 1, &"InvalidRequest").unwrap();
            assert_eq!(super::super::errno_of(&e), Some(libc::EFBIG));
            assert!(e.to_string().contains("s3://b/k: 5368709121 bytes: S3 copies at most 5 GiB in one CopyObject"), "{e}");
            assert!(e.to_string().contains("(InvalidRequest)"), "{e}");
        }

        #[test]
        fn a_part_that_cannot_be_made_aborts_the_upload() {
            let mut bad = Fake::default();
            let e = block(send_parts(&mut bad, 25, 10, "s3://b/k", &mut |at, len| if at == 10 { anyhow::bail!("the writer made 13 bytes, the layout predicts 25") } else { Ok(vec![0; len as usize]) }, None)).unwrap_err();
            assert!(e.to_string().contains("the layout predicts 25"), "{e}");
            assert_eq!(*bad.log.lock().unwrap(), ["part 1 10", "abort"]);
        }

        #[test]
        fn a_multipart_upload_that_fails_is_aborted_with_the_error_that_stopped_it() {
            let mut ok = Fake::default();
            send(&mut ok, 25, 10).unwrap();
            assert_eq!(*ok.log.lock().unwrap(), ["part 1 10", "part 2 10", "part 3 5", "complete"]);

            // the completion refused (the parts were once left on the store)
            let mut bad = Fake { fail_complete: true, ..Fake::default() };
            let e = send(&mut bad, 25, 10).unwrap_err();
            assert!(e.to_string().contains("completion refused"), "{e}");
            assert_eq!(*bad.log.lock().unwrap(), ["part 1 10", "part 2 10", "part 3 5", "complete", "abort"]);

            // a part refused: no more parts, no completion
            let mut bad = Fake { fail_part: Some(2), ..Fake::default() };
            let e = send(&mut bad, 25, 10).unwrap_err();
            assert!(e.to_string().contains("part refused"), "{e}");
            assert_eq!(*bad.log.lock().unwrap(), ["part 1 10", "part 2 10", "abort"]);
        }

        #[test]
        fn a_run_upload_refuses_part_10001_and_the_5_tib_object_before_sending() {
            let s3 = AmazonS3Builder::new().with_bucket_name("b").with_region("us-east-1").with_endpoint("http://127.0.0.1:9").with_allow_http(true).build().unwrap();
            let log = Arc::new(Mutex::new(Vec::new()));
            let part = 5usize << 20;
            let fake = Fake { log: log.clone(), parts: super::super::MAX_PARTS - 1, ..Fake::default() };
            let mut up = Upload { s3, key: Path::from("k"), show: "s3://b/k".into(), part, buf: None, written: 0, multi: Some(Box::new(fake)), parts: super::super::MAX_PARTS - 1, begun: std::time::Instant::now() };
            // part 10,000 goes out
            block(up.send(Parts(vec![PutPayload::from(vec![0; 1])]))).unwrap();
            assert_eq!(*log.lock().unwrap(), ["part 10000 1"]);
            // part 10,001 is refused here, never sent
            let e = block(up.send(Parts(vec![PutPayload::from(vec![0; 1])]))).unwrap_err();
            assert_eq!(super::super::errno_of(&e), Some(libc::EFBIG));
            assert!(e.to_string().contains("10000 parts per upload in parts of 5 MiB"), "{e}");
            assert_eq!(log.lock().unwrap().len(), 1);
            // a write past 5 TiB is refused before its bytes are made
            up.written = super::super::MAX_OBJECT - 1;
            let Err(e) = up.fill(super::super::MAX_OBJECT - 1, 2, &mut |_, _| panic!("no bytes made")) else { panic!("a write past 5 TiB was taken") };
            assert_eq!(super::super::errno_of(&e), Some(libc::EFBIG));
            // dropped unfinished, the upload is aborted
            drop(up);
            assert_eq!(*log.lock().unwrap(), ["part 10000 1", "abort"]);
        }

        #[test]
        fn a_store_error_is_the_errno_the_run_expects_and_a_416_is_found_by_its_type() {
            let g = |e| Box::<dyn std::error::Error + Send + Sync>::from(e);
            let cases = [
                (object_store::Error::NotFound { path: "k".into(), source: g("gone") }, libc::ENOENT),
                (object_store::Error::AlreadyExists { path: "k".into(), source: g("there") }, libc::EEXIST),
                (object_store::Error::PermissionDenied { path: "k".into(), source: g("no") }, libc::EACCES),
                (object_store::Error::Unauthenticated { path: "k".into(), source: g("who") }, libc::EACCES),
                (object_store::Error::NotSupported { source: g("no") }, libc::EOPNOTSUPP),
                (object_store::Error::NotImplemented { operation: "put".into(), implementer: "S3".into() }, libc::EOPNOTSUPP),
                (object_store::Error::Generic { store: "S3", source: g("down") }, libc::EIO),
            ];
            for (e, want) in cases {
                let got = io_err("s3://b/k", e);
                assert_eq!(super::super::errno_of(&got), Some(want), "{got}");
                assert!(got.to_string().starts_with("s3://b/k: "), "{got}");
            }
            let e = object_store::Error::Generic { store: "S3", source: Box::new(RangeNotSatisfiable) };
            assert!(not_satisfiable(&e) && e.to_string().contains("416 Range Not Satisfiable"), "{e}");
            assert!(!not_satisfiable(&object_store::Error::Generic { store: "S3", source: g("416 in a message") }));
        }

        #[test]
        fn a_store_is_an_s3_uri_with_a_bucket_and_refuses_an_object_over_5_tib_before_sending() {
            assert!(Store::open("gs://b").err().unwrap().to_string().contains("`s3://BUCKET[/PREFIX]` only"));
            assert!(Store::open("s3:///p").err().unwrap().to_string().contains("no bucket"));
            let store = Store::open("s3://b/p").unwrap();
            let e = store.put_parts("k", super::super::MAX_OBJECT + 1, 5 << 20, &mut |_, _| panic!("no bytes made")).unwrap_err();
            assert_eq!(e.downcast_ref::<io::Error>().and_then(super::super::errno_of), Some(libc::EFBIG), "{e}");
            assert!(e.to_string().contains("over S3's largest object"), "{e}");
        }

        #[test]
        fn a_servers_url_is_shown_without_what_it_may_hold_of_a_secret() {
            for (url, want) in [
                ("http://127.0.0.1:9000", "http://127.0.0.1:9000"),
                ("https://me:pa/ss@s3.example.com/", "https://s3.example.com"),
                ("https://me:pass@s3.example.com:9000/tenant/?token=x#y", "https://s3.example.com:9000/tenant"),
                ("https://me:p@s?s@s3.example.com", "https://s3.example.com"),
            ] {
                assert_eq!(bare_url(url), want);
            }
        }

        #[test]
        fn a_url_of_the_environment_is_refused_where_it_has_two_readings_or_the_library_fails() {
            for u in [
                "http://127.0.0.1:9000", "HTTPS://s3.example.com/", "http://minio_1:9000/a/b%40c?x=y", "http://[::1]:9000", "http://[::1]:9000/a@b", "http://[fe80::1]", "http://u:p@h",
                "http://u:p'@%2F:q@h:1/", "http://u:;,=&$!*()+~@h", "http://token@h", "http://h:", "http://h/a@b",
            ] {
                assert_eq!((unusable(u, false), unusable(u, true)), (None, None), "{u}");
            }
            for (u, want) in [
                ("h:9000", "does not begin with"), ("ftp://h", "does not begin with"), ("http://", "its host"), ("http://:9000", "its host"), ("http://é.com", "its host"), ("http://h x", "its host"),
                ("http://h:99999", "its port"), ("http://h:+9", "its port"), ("http://[::1", "its host"), ("http://[::1]9", "its port"), ("http://[h]", "its host"),
                ("http://u:12/S3CR@h", "cannot be told"), ("http://u:12?S3CR@h", "cannot be told"), ("http://u:12#S3CR@h", "cannot be told"), ("http://u:S3/CR@h", "cannot be told"), ("http://u:a://b@h", "cannot be told"),
                ("http://u:p@S3/CR@h", "cannot be told"), ("http://u:S3 CR@h", "` ` as %20"), ("http://u:^S3é^CR@h", "`^` as %5E, `é` as %C3%A9"), ("http://h/a b", "` ` as %20"),
            ] {
                let why = unusable(u, false).unwrap_or_else(|| panic!("{u} was taken"));
                assert!(why.contains(want) && !why.contains("S3") && !why.contains("CR"), "{u}: {why}");
            }
            for u in ["proxy:3128", "socks5://u:p@h:1", "http://u:^|{}\"<>`é@h"] {
                assert_eq!(unusable(u, true), None, "{u}");
            }
            assert!(unusable("u:12/S3CR@h", true).is_some());
        }

        #[test]
        fn a_place_with_credentials_is_refused_and_a_name_with_a_colon_is_not() {
            for u in ["s3://bench", "s3://bench/a@b/c:d@e", "s3://tenant:bucket/x", "s3://tenant$bucket/x", "s3://My_Bucket.x-1//a//"] {
                super::super::check_uri(u).unwrap();
                super::super::check_dir("--root", std::path::Path::new(u)).unwrap();
            }
            for u in ["s3://K:S@b", "s3://S@b/x", "s3://K:S/T@b/x", "s3://K:S/T/U@b/x"] {
                assert!(super::super::check_uri(u).is_err() && super::super::check_dir("--root", std::path::Path::new(u)).is_err(), "{u}");
            }
            for d in ["/a:b", "u:p@h", "h:/export@x", "a?x=1&key=2", "https://h/a@b"] {
                super::super::check_dir("--root", std::path::Path::new(d)).unwrap();
            }
        }

        #[test]
        fn what_a_url_of_the_environment_holds_is_left_out_of_an_error() {
            hide("http://hide:12/S3CR@h:1/x");
            hide("hide:34#S3CR@proxy:3128");
            assert_eq!(said(&"GET http://hide:12/S3CR@h:1/x/k and hide:34#S3CR@proxy:3128 failed"), "GET http://h:1/x/k and proxy:3128 failed");
        }

        #[test]
        fn an_error_is_said_without_what_its_urls_hold_of_a_secret() {
            for (e, want) in [
                ("GET http://me:p@h:1/b/k?list-type=2&prefix=a%2F in 2s", "GET http://h:1/b/k?list-type=2&prefix=a%2F in 2s"),
                ("GET https://me:p'\"@s%40s@h/b/k@x in 2s", "GET https://h/b/k@x in 2s"),
                ("PUT http://token@h: a@b", "PUT http://h: a@b"),
                ("http://u:p@h http://v:é@i?token=t j://", "http://h http://i?token=<redacted> j://"),
                ("no URL: a@b", "no URL: a@b"),
            ] {
                assert_eq!(said(&e), want);
            }
        }

        #[test]
        fn a_request_has_no_deadline_but_its_connect_and_its_retries_are_pinned() {
            use object_store::ClientConfigKey as C;
            let o = super::client_options();
            // no total deadline: a large part takes what the store takes (the crate's 30 s cut it off)
            if std::env::var_os("AWS_TIMEOUT").is_none() {
                assert_eq!(o.get_config_value(&C::Timeout), None);
            }
            assert!(o.get_config_value(&C::ConnectTimeout).is_some());
            let r = super::retry_config();
            assert_eq!((r.max_retries, r.retry_timeout), (10, std::time::Duration::from_secs(180)));
        }
    }
}

#[cfg(not(feature = "object"))]
mod imp {
    use std::io;

    use super::Fut;

    pub fn set_threads(_: usize) {}

    pub fn threads() -> usize {
        0
    }

    const NONE: &str = "no object engine in this build, so no op of one";

    pub fn block<T, E: From<io::Error>>(_: impl std::future::Future<Output = Result<T, E>>) -> Result<T, E> {
        unreachable!("{NONE}")
    }

    pub fn block_until<F: std::future::Future>(_: F, _: &std::sync::atomic::AtomicBool) -> io::Result<Option<F::Output>> {
        unreachable!("{NONE}")
    }

    pub fn aborts() {}

    pub fn spawn(_: Fut<'static, super::Answer>, _: Box<dyn FnOnce(super::Answer) + Send>) -> io::Result<Spawned> {
        unreachable!("{NONE}")
    }

    pub struct Spawned;

    impl Spawned {
        pub fn cancel(&self) {}
    }

    pub fn quiesce(_: std::time::Duration) -> bool {
        true
    }

    pub enum Parts {}

    impl Parts {
        pub fn is_empty(&self) -> bool {
            match *self {}
        }
    }

    /// No store: this build has no object engine, and `open` says so.
    pub enum Store {}

    pub enum Upload {}

    pub struct Reader;

    impl Reader {
        pub async fn into(self, _: &mut [u8]) -> io::Result<usize> {
            unreachable!("{NONE}")
        }
    }

    impl Upload {
        pub fn written(&self) -> u64 {
            match *self {}
        }
        pub fn fill(&mut self, _: u64, _: u64, _: &mut dyn FnMut(u64, &mut [u8])) -> io::Result<Parts> {
            match *self {}
        }
        pub async fn send(&mut self, _: Parts) -> io::Result<()> {
            match *self {}
        }
        pub async fn finish(self) -> io::Result<()> {
            match self {}
        }
        pub async fn discard(self) -> io::Result<()> {
            match self {}
        }
    }

    impl Store {
        pub fn open(uri: &str) -> anyhow::Result<Store> {
            anyhow::bail!("{uri}: this aeiou was built without the object engine (cargo feature `object`, DESIGN_REVIEW.md §3.65)")
        }
        pub fn uri(&self) -> &str {
            match *self {}
        }
        pub fn server(&self) -> (String, &str) {
            match *self {}
        }
        pub fn show(&self, _: &str) -> String {
            match *self {}
        }
        pub fn read(&self, _: &str, _: u64) -> io::Result<Reader> {
            match *self {}
        }
        pub fn stat(&self, _: &str) -> Fut<'static, io::Result<i64>> {
            match *self {}
        }
        pub fn list_dir(&self, _: &str) -> Fut<'static, io::Result<usize>> {
            match *self {}
        }
        pub fn non_empty(&self, _: &str) -> io::Result<bool> {
            match *self {}
        }
        pub fn non_empty_except(&self, _: &str, _: &str) -> io::Result<bool> {
            match *self {}
        }
        pub fn get(&self, _: &str) -> io::Result<Option<Vec<u8>>> {
            match *self {}
        }
        pub fn put(&self, _: &str, _: Vec<u8>) -> io::Result<()> {
            match *self {}
        }
        pub fn get_tagged(&self, _: &str) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
            match *self {}
        }
        pub fn put_new(&self, _: &str, _: Vec<u8>) -> io::Result<bool> {
            match *self {}
        }
        pub fn put_over(&self, _: &str, _: Vec<u8>, _: Option<String>) -> io::Result<bool> {
            match *self {}
        }
        pub fn upload(&self, _: &str) -> io::Result<Upload> {
            match *self {}
        }
        pub fn delete(&self, _: &str) -> Fut<'static, io::Result<()>> {
            match *self {}
        }
        pub fn rename(&self, _: &str, _: &Store, _: &str) -> Fut<'static, io::Result<()>> {
            match *self {}
        }
        pub fn same_bucket(&self, _: &Store) -> bool {
            match *self {}
        }
        pub fn full(&self, _: &str) -> String {
            match *self {}
        }
        pub fn keys_below(&self, _: &str) -> io::Result<Vec<String>> {
            match *self {}
        }
        pub fn delete_all(&self, _: &[String]) -> io::Result<()> {
            match *self {}
        }
        pub fn put_parts(&self, _: &str, _: u64, _: u64, _: &mut dyn FnMut(u64, &mut [u8]) -> anyhow::Result<()>) -> anyhow::Result<()> {
            match *self {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_part_size_keeps_an_upload_within_10000_parts() {
        const MIB: u64 = 1 << 20;
        // small objects keep the part asked for
        assert_eq!(part_for(0, DEFAULT_PART), Some(DEFAULT_PART));
        assert_eq!(part_for(MAX_PARTS * DEFAULT_PART, DEFAULT_PART), Some(DEFAULT_PART));
        // one byte more takes a part a MiB larger
        assert_eq!(part_for(MAX_PARTS * DEFAULT_PART + 1, DEFAULT_PART), Some(DEFAULT_PART + MIB));
        // 100 GiB in parts of 11 MiB (10.24 MiB rounded up)
        let p = part_for(100 << 30, DEFAULT_PART).unwrap();
        assert_eq!(p, 11 * MIB);
        assert!((100u64 << 30).div_ceil(p) <= MAX_PARTS);
        // a larger part asked for is kept
        assert_eq!(part_for(100 << 30, 64 * MIB), Some(64 * MIB));
        // 5 TiB is the largest object, in parts S3 takes
        let p = part_for(MAX_OBJECT, DEFAULT_PART).unwrap();
        assert!(MAX_OBJECT.div_ceil(p) <= MAX_PARTS && p <= MAX_PART && p % MIB == 0);
        assert_eq!(part_for(MAX_OBJECT + 1, DEFAULT_PART), None);
    }
}

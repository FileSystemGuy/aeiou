//! The records the capture's BPF programs write and `aeiou-trace` reads (one definition for
//! both: the probe crate includes it as a module, and so does `aeiou/src/ebpf.rs`), the maps'
//! values, and the specification of each traced call the reader fills in. Little-endian, every
//! record a multiple of 8 bytes. DESIGN_REVIEW.md §3.96 "Phase 3".

/// A record's kind.
pub const ENTER: u16 = 1;
pub const EXIT: u16 = 2;
/// Records lost on one CPU before this one, which the probe could not write.
pub const GAP: u16 = 3;
/// A traced thread's end (`sched_process_exit`): `Exit` with `nr` 0 and `ret` the task's
/// `exit_code` (a wait status: the exit status shifted, or the signal).
pub const GONE: u16 = 4;
/// A traced thread's new task (`sched_process_fork`, in the parent's thread): `Exit` with
/// `nr` the child's thread id in the command's PID namespace, `pad` 1 for a thread of the
/// parent's process (0 for a process).
pub const FORK: u16 = 5;
/// An `io_uring` request as the kernel takes it (the tracepoint `io_uring_submit_req`): `Sqe`,
/// then, for an open, the path it names (a blob of argument 0, from the kernel's copy).
pub const URING_SQE: u16 = 6;
/// An `io_uring` completion (the tracepoint `io_uring_complete`): `Cqe`.
pub const URING_CQE: u16 = 7;
/// The return of a traced `io_uring_setup` or `io_uring_register` (`sys_exit`, a program of its
/// own beside the calls' `EXIT`): `UringCall`, then for `io_uring_setup` the ring the returned
/// descriptor is (8 bytes, a blob of argument 0, `Sqe.ring`'s value) and for
/// `io_uring_register` the files it registers (`MAX_FILES`).
pub const URING_CALL: u16 = 8;
/// A page fault of a traced process on a file's mapping (`handle_mm_fault`, an `fentry` and an
/// `fexit`, DESIGN_REVIEW.md §3.98 "Phase 4 step 2"): `Fault`, `head.ts` the fault's start.
pub const FAULT: u16 = 9;
/// A libaio request's completion as the kernel posts it (`aio_complete`, or `aio_complete_rw`
/// where the kernel's BTF has no `aio_complete`; an `fentry`, DESIGN_REVIEW.md §3.98 "Phase 4
/// step 3"), of a request `AIO_ISSUE` recorded: `AioRec`, `pid` and `tid` whoever's thread or
/// interrupt posted it.
pub const AIO_DONE: u16 = 10;
/// A libaio request of a traced thread as `io_submit` prepares it (`aio_prep_rw`, every read
/// and write; `aio_fsync`): `AioRec`, `res` 0. A call's requests are prepared in its array's
/// order, so the converter knows each one's place.
pub const AIO_ISSUE: u16 = 11;
/// A POSIX AIO function of the C library called by a traced thread (a uprobe, DESIGN_REVIEW.md
/// §3.98 "Phase 4 step 4"): `Enter`, `nr` the function (`PAIO_READ` ...), `args` its first six
/// arguments, then the structures they name (`AIOCB_SIZE` bytes of each `struct aiocb`, a list's
/// pointers, `aio_suspend`'s timeout).
pub const PAIO_ENTER: u16 = 12;
/// Its return (a uretprobe): `Exit`, `nr` the function, `ret` what it returned.
pub const PAIO_EXIT: u16 = 13;

/// Requests of an `io_submit` of more than `IOCB_CHUNK`, before the call's own `ENTER`: `Enter`,
/// `pad` the place in the array of the first, and their `struct iocb`s (argument 2's blob).
/// They follow one another on one thread; the `ENTER` ends them, with the last in its own blob
/// and `pad` its first's place (2026-12-29).
pub const IOCBS: u16 = 14;

/// The POSIX AIO functions traced, by the number their records carry: glibc's names, each
/// with its `*64` alias at the same address.
pub const PAIO_READ: u32 = 0;
pub const PAIO_WRITE: u32 = 1;
pub const PAIO_FSYNC: u32 = 2;
pub const PAIO_LIO_LISTIO: u32 = 3;
pub const PAIO_RETURN: u32 = 4;
pub const PAIO_SUSPEND: u32 = 5;
pub const PAIO_CANCEL: u32 = 6;
pub const PAIO_FUNCTIONS: [&str; 7] = ["aio_read", "aio_write", "aio_fsync", "lio_listio", "aio_return", "aio_suspend", "aio_cancel"];
/// The bytes of a `struct aiocb` copied: glibc's 64-bit layout to its `aio_offset`, the same on
/// x86_64 and aarch64 (`aio_fildes` 0, `aio_lio_opcode` 4, `aio_reqprio` 8, `aio_buf` 16,
/// `aio_nbytes` 24, `aio_sigevent` 32 with `sigev_notify` at 44, `aio_offset` 128).
pub const AIOCB_SIZE: usize = 136;
/// A blob's argument number for the `struct aiocb`s a `lio_listio`'s list points to, one after
/// another, zeros for a null pointer (the list's pointers are argument 1's blob).
pub const AIOCB_LIST: u8 = 6;
pub const TIMESPEC_SIZE: usize = 16;

/// The start of every record: its kind and whole length, the CPU, the monotonic clock, and the
/// process and thread as the traced command's own PID namespace numbers them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Head {
    pub kind: u16,
    pub len: u16,
    pub cpu: u32,
    pub ts: u64,
    pub pid: u32,
    pub tid: u32,
}

/// A call's entry: its number and six raw arguments, then its blobs (`pad` 0 but in an
/// `io_submit`'s, `IOCBS`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Enter {
    pub head: Head,
    pub nr: u32,
    pub pad: u32,
    pub args: [u64; 6],
}

/// A call's return, then its blobs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Exit {
    pub head: Head,
    pub nr: u32,
    pub pad: u32,
    pub ret: i64,
}

/// An `io_uring` request (DESIGN_REVIEW.md §3.98): its ring (`io_ring_ctx`'s address) and its
/// own (`io_kiocb`'s, never printed: the converter numbers requests), the application's
/// `user_data`, the request's flags (`REQ_F_FIXED_FILE` bit 0: `fd` is a registered file's
/// index), its opcode, and the first `CMD_SIZE` bytes of the request, the operation's own
/// structure (`io_rw`, `io_open`, `io_close`, `io_sync`), decoded by the converter at the
/// offsets the header gives from the kernel's BTF.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Sqe {
    pub head: Head,
    pub ring: u64,
    pub req: u64,
    pub user_data: u64,
    pub flags: u64,
    pub fd: i32,
    pub opcode: u8,
    pub pad: [u8; 3],
    pub cmd: [u8; CMD_SIZE],
}

/// The bytes of a request copied: the size of `io_kiocb`'s first member, `io_cmd_data`.
pub const CMD_SIZE: usize = 64;

/// An `io_uring` completion: its ring and request (0 for one no request posted, `OVERFLOWED` for
/// one the full completion ring had no room for, whose tracepoint does not say), the
/// `user_data`, the result, and the `IORING_CQE_F_` flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Cqe {
    pub head: Head,
    pub ring: u64,
    pub req: u64,
    pub user_data: u64,
    pub res: i32,
    pub cflags: u32,
}

pub const OVERFLOWED: u64 = u64::MAX;

/// A traced `io_uring_setup` or `io_uring_register` at its return: its number, its result, and
/// its arguments.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UringCall {
    pub head: Head,
    pub nr: u32,
    pub pad: u32,
    pub ret: i64,
    pub args: [u64; 6],
}

/// A page fault on a file's mapping, as `handle_mm_fault` took it and returned: the user
/// address, the mapping's start and `vm_pgoff` (its first page's index in the file) read at
/// entry (the mapping may be gone by the return), the file's inode and device, the fault's
/// `FAULT_FLAG_` bits, the `VM_FAULT_` bits it returned, and its end on the monotonic clock.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Fault {
    pub head: Head,
    pub address: u64,
    pub vm_start: u64,
    pub pgoff: u64,
    pub ino: u64,
    pub dev: u32,
    pub flags: u32,
    pub ret: u32,
    pub pad: u32,
    pub end: u64,
}

/// What a fault's entry keeps for its return (`FAULTS`, by thread): the record's fields read at
/// entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FaultStart {
    pub ts: u64,
    pub address: u64,
    pub vm_start: u64,
    pub pgoff: u64,
    pub ino: u64,
    pub dev: u32,
    pub flags: u32,
}

/// A libaio request's issue or completion: the kernel's request (`aio_kiocb`'s address, never
/// printed: it pairs the two, where the application's `struct iocb`'s address does not, since
/// the kernel copies the structure and the application may reuse it at once), the context
/// (`kioctx.user_id`, the `aio_context_t` the application holds), its `aio_data`, and, at its
/// completion, its result.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AioRec {
    pub head: Head,
    pub req: u64,
    pub ctx: u64,
    pub data: u64,
    pub res: i64,
}

/// `VM_EXEC` (include/linux/mm.h, a `#define` the BTF does not carry, the same since 2.6): a
/// mapping of code, whose faults are the program's own text, not its data.
pub const VM_EXEC: u64 = 0x4;

/// Their numbers, the same on x86_64 and aarch64 (the calls added since 4.x share one table).
pub const NR_IO_URING_SETUP: u32 = 425;
pub const NR_IO_URING_REGISTER: u32 = 427;

/// The `io_uring` opcodes whose structure names a path the probe copies (`io_open.filename`,
/// `io_statx.filename`).
pub const IORING_OP_OPENAT: u8 = 18;
pub const IORING_OP_OPENAT2: u8 = 28;
pub const IORING_OP_STATX: u8 = 21;

/// `lost` records the CPU could not write, the first at `first` and the last at `last`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Gap {
    pub head: Head,
    pub lost: u64,
    pub first: u64,
    pub last: u64,
}

/// Memory a call's argument names, copied after the record's fixed part: `arg` is the
/// argument's index, `what` one of the kinds below, `len` the bytes that follow (padded to 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Blob {
    pub arg: u8,
    pub what: u8,
    pub len: u16,
    pub pad: u32,
}

/// A NUL-terminated string, the NUL not kept.
pub const STR: u8 = 1;
/// A string longer than `PATH_MAX`, cut there.
pub const STR_CUT: u8 = 2;
/// A string the probe could not read (its page not resident); retried at the call's exit.
pub const STR_FAULT: u8 = 3;
/// Bytes of a structure or an array (`what` for `IOV`, `IOCB`, `IO_EVENTS`, `CLONE_ARGS`, `HOW`).
pub const BYTES: u8 = 4;
/// Bytes the probe could not read.
pub const BYTES_FAULT: u8 = 5;

/// The longest string copied, `PATH_MAX`.
pub const PATH_MAX: usize = 4096;
/// The most entries of a `lio_listio`'s or an `aio_suspend`'s list copied.
pub const MAX_ELEMS: usize = 32;
/// The requests in one record of an `io_submit` (more: `IOCBS`); the kernel runs at most 33 programs one after another, so `33 * IOCB_CHUNK` are copied of one call.
pub const IOCB_CHUNK: usize = 240;
pub const MAX_IOCBS: usize = 33 * IOCB_CHUNK;
/// The most `struct iovec`s copied: the kernel takes no more (`UIO_MAXIOV`).
pub const MAX_IOVS: usize = 1024;
/// The most `struct io_event`s copied of one `io_getevents`.
pub const MAX_EVENTS: usize = 1000;
/// Where a blob may begin in the scratch buffer a record is built in, per CPU, of twice this:
/// the most a map's value for one CPU can be (32 KiB), and the largest record.
pub const SCRATCH: usize = 16384;

/// What the probe copies of a call, by its number (`SPECS`): bits 0 to 5, argument `i` is a
/// string; bits 8 to 15, a structure copied at entry; bits 16 to 23, one copied at exit; bit
/// 31, the call is traced.
pub const TRACED: u32 = 1 << 31;
pub const fn entry_special(s: u32) -> u32 {
    (s >> 8) & 0xff
}
pub const fn exit_special(s: u32) -> u32 {
    (s >> 16) & 0xff
}
/// `iovcnt` `struct iovec`s at argument 1, the count argument 2 (`readv`, `writev`, the
/// `p*v*` calls).
pub const IOV: u32 = 1;
/// `nr` (argument 1) pointers to `struct iocb` at argument 2 (`io_submit`), each structure
/// copied after the pointers.
pub const IOCB: u32 = 2;
/// `struct clone_args` at argument 0, its size argument 1 (`clone3`).
pub const CLONE_ARGS: u32 = 3;
/// `struct open_how` at argument 2, its size argument 3 (`openat2`).
pub const HOW: u32 = 4;
/// At exit: the return value's count of `struct io_event`s at argument 3 (`io_getevents`,
/// `io_pgetevents`).
pub const IO_EVENTS: u32 = 5;
/// At exit: the two descriptors a call made, at argument 0 (`pipe`, `pipe2`) or argument 3
/// (`socketpair`).
pub const FDS_0: u32 = 6;
pub const FDS_3: u32 = 7;
/// The most descriptors a `URING_CALL` of `io_uring_register` copies (`IORING_REGISTER_FILES`,
/// `_FILES2`, `_FILES_UPDATE`, `_FILES_UPDATE2`): the structure argument 2 points to, when the
/// opcode has one, then the descriptors, as blobs of arguments 2 and 3.
pub const MAX_FILES: usize = 1024;

pub const IOVEC_SIZE: usize = 16;
pub const IOCB_SIZE: usize = 64;
pub const IO_EVENT_SIZE: usize = 32;
pub const CLONE_ARGS_SIZE: usize = 88;
pub const OPEN_HOW_SIZE: usize = 24;

/// The highest call number the maps hold, plus one.
pub const NR_MAX: u32 = 512;

/// The reader's settings (`CONFIG`, index 0): the command's PID namespace, the process the
/// capture starts (in that namespace's numbering; the probe adds it to `TREE` at its first
/// call, finds the namespace's level from it, and clears `seed`), and the kernel structures' offsets the probes read, from
/// the kernel's BTF: `task_struct`'s `tgid`, `exit_code`, `thread_pid`, and `signal`, `pid`'s
/// `level` and `numbers`, the size of a `upid` (whose `nr` is first), and `signal_struct`'s
/// `live`, its process's threads not yet exited.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Config {
    pub ns_dev: u64,
    pub ns_ino: u64,
    pub seed: u32,
    pub ns_level: u32,
    pub tgid_off: u32,
    pub exit_code_off: u32,
    pub thread_pid_off: u32,
    pub level_off: u32,
    pub numbers_off: u32,
    pub upid_size: u32,
    pub signal_off: u32,
    pub live_off: u32,
    /// The word of the current task that says its call is a 32-bit one's, and its bit
    /// (`thread_info`'s `status`, `TS_COMPAT`, on x86_64; `flags`, `TIF_32BIT`, on aarch64); no
    /// bit where the kernel's BTF has no such word.
    pub compat_off: u32,
    pub compat_bit: u32,
    /// `task_struct`'s `group_leader`, whose id in the command's namespace is the process's: for a
    /// task in a PID namespace below it, which the kernel's helper gives no id (`head`).
    pub group_leader_off: u32,
    /// `io_uring`'s probes: whether they are loaded (0, the kernel has no such tracepoints, or
    /// its structures are not those the probes read), the forms of its tracepoints (the
    /// argument that is the request; whether `io_uring_complete` passes a `struct
    /// io_uring_cqe *`, 1, or its fields one by one, 0), which decide the programs the loader
    /// attaches, and the offsets the probes read.
    pub uring: u32,
    pub sqe_req_arg: u32,
    pub cqe_struct: u32,
    /// Whether the kernel has `io_uring_cqe_overflow` in the form its program reads.
    pub cqe_overflow: u32,
    pub req_opcode_off: u32,
    pub req_flags_off: u32,
    pub req_user_data_off: u32,
    pub req_fd_off: u32,
    pub req_ctx_off: u32,
    pub open_filename_off: u32,
    pub filename_name_off: u32,
    pub task_files_off: u32,
    pub files_fdt_off: u32,
    pub fdt_fd_off: u32,
    pub file_private_off: u32,
    pub statx_filename_off: u32,
    /// The faults' probes: whether they run (0, the kernel's structures are not those they
    /// read, or `--source ebpf` was asked not to trace faults), and `vm_area_struct`'s, `file`'s,
    /// `inode`'s, and `super_block`'s offsets they read.
    pub faults: u32,
    pub vma_start_off: u32,
    pub vma_pgoff_off: u32,
    pub vma_file_off: u32,
    pub vma_flags_off: u32,
    pub file_inode_off: u32,
    pub inode_ino_off: u32,
    pub inode_sb_off: u32,
    pub sb_dev_off: u32,
    /// libaio's completions (DESIGN_REVIEW.md §3.98 "Phase 4 step 3"): whether they are traced
    /// (0, the kernel's structures are not those the probes read), and `aio_kiocb`'s `ki_ctx`
    /// and `ki_res` and `kioctx`'s `user_id` offsets.
    pub aio: u32,
    pub ki_ctx_off: u32,
    pub ki_res_off: u32,
    pub ctx_user_id_off: u32,
}

/// One CPU's losses (`LOSSES`): records pending since the last one written, and in all; and
/// the children of traced processes the full `TREE` could not hold, so not traced
/// (DESIGN_REVIEW.md §3.98).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Loss {
    pub pending: u64,
    pub first: u64,
    pub last: u64,
    pub total: u64,
    pub untraced: u64,
    /// Rings of traced processes `RINGS` could not hold: their completions are not traced.
    pub rings: u64,
    /// Records of traced threads whose ids in the command's PID namespace could not be read (0 in
    /// their heads): whose calls they are is not known.
    pub unidentified: u64,
    /// libaio requests `AIO_REQS` could not hold: their completions are not traced.
    pub aio: u64,
    /// Calls of 32-bit programs, not traced: their numbers are not the 64-bit table's.
    pub compat: u64,
}

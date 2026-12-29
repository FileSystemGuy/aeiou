//! The signal dispositions and the mask this process was started with, which a command it
//! starts must have (`capture.rs`): Rust's runtime ignores `SIGPIPE` before `main`,
//! `std::process::Command` puts it to its default and empties the mask, and what is ignored or
//! blocked survives `exec`. Read before the runtime changes anything, by a constructor.
use std::sync::atomic::{AtomicU64, Ordering};

/// The signals ignored at the start, by bit `signo - 1` (as `/proc/PID/status`'s `SigIgn`).
static IGNORED: AtomicU64 = AtomicU64::new(0);
static BLOCKED: AtomicU64 = AtomicU64::new(0);

const MAX: libc::c_int = 64;

extern "C" fn read_at_start() {
    let bit = |n: libc::c_int| 1u64 << (n - 1);
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigprocmask(libc::SIG_SETMASK, std::ptr::null(), &mut set);
        for n in 1..=MAX {
            let mut sa: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(n, std::ptr::null(), &mut sa) == 0 && sa.sa_sigaction == libc::SIG_IGN {
                IGNORED.fetch_or(bit(n), Ordering::Relaxed);
            }
            if libc::sigismember(&set, n) == 1 {
                BLOCKED.fetch_or(bit(n), Ordering::Relaxed);
            }
        }
    }
}

#[used]
#[link_section = ".init_array"]
static AT_START: extern "C" fn() = read_at_start;

/// What a command inherits of the signals.
#[derive(Debug, Clone, Copy)]
pub struct Start {
    ignored: u64,
    blocked: u64,
}

/// As this process was started.
pub fn at_start() -> Start {
    // named here, so whoever links this function links the constructor too
    std::hint::black_box(&AT_START);
    Start { ignored: IGNORED.load(Ordering::Relaxed), blocked: BLOCKED.load(Ordering::Relaxed) }
}

impl Start {
    pub fn ignored(&self, signo: libc::c_int) -> bool {
        self.ignored & (1 << (signo - 1)) != 0
    }

    /// The dispositions and the mask put back, in a child before its `exec`: each signal the
    /// tool or its runtime may have changed ignored if it was, else its default (a handler does
    /// not survive `exec`, but must not take a signal sent before it either). Async-signal-safe.
    pub fn restore(&self) {
        unsafe {
            for n in 1..=MAX {
                let mut sa: libc::sigaction = std::mem::zeroed();
                if libc::sigaction(n, std::ptr::null(), &mut sa) != 0 {
                    continue;
                }
                let want = if self.ignored(n) { libc::SIG_IGN } else { libc::SIG_DFL };
                if sa.sa_sigaction != want {
                    libc::signal(n, want);
                }
            }
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            for n in 1..=MAX {
                if self.blocked & (1 << (n - 1)) != 0 {
                    libc::sigaddset(&mut set, n);
                }
            }
            libc::sigprocmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
        }
    }
}

/// Every signal blocked until dropped (this thread's), so a child forked meanwhile takes none
/// before `Start::restore`.
pub struct Blocked(libc::sigset_t);

impl Blocked {
    pub fn all() -> Blocked {
        unsafe {
            let (mut all, mut old): (libc::sigset_t, libc::sigset_t) = (std::mem::zeroed(), std::mem::zeroed());
            libc::sigfillset(&mut all);
            libc::pthread_sigmask(libc::SIG_SETMASK, &all, &mut old);
            Blocked(old)
        }
    }
}

impl Drop for Blocked {
    fn drop(&mut self) {
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, std::ptr::null_mut()) };
    }
}

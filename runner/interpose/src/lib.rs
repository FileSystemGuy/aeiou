//! The interposition machinery of aeiou's `LD_PRELOAD` libraries (`DESIGN_REVIEW.md` §3.96,
//! brief items 54 and 55): one crate, a library per use, so the capture's library, which only
//! observes, holds no code that changes what the application sees.
//!
//! - `next`: the real definition of a libc function this library also defines.
//! - `elf`: the loaded objects' own symbol tables, read without the dynamic linker's load lock:
//!   a definition in a library loaded `RTLD_LOCAL` (CPython loads `_ssl` and its `libssl` so,
//!   and `dlsym(RTLD_NEXT)` returns NULL for them), and, of several, the one a call was for.
//! - `Guard`: a thread's way into a hook once; a call the hook itself makes (a `write` inside
//!   `SSL_write`, an `open` of the hook's own) passes straight through.
//! - `log`: an appending log in a file every process of the application maps, written with no
//!   system call (a `write` would be in the application's trace), read after the run.
//! - `pool`: buffers of the library's own, where the application's stack may be small.
//! - `capture`: the capture library's records in that log, the one definition its writer and
//!   `aeiou-trace capture`, its reader, share.
//! - `secret`: what a capture never keeps of a URL, shared by the same two.
use std::cell::Cell;
use std::ffi::{c_void, CStr};

pub mod capture;
pub mod elf;
pub mod log;
pub mod pool;
pub mod secret;

/// The next definition of `name` in the lookup order after this library's, null when there is
/// none but `own` (its address here). It waits for the dynamic linker's load lock, which a
/// `dlopen` holds while it runs constructors: ask at the library's start, not in the middle of
/// an application's call. One loaded `RTLD_LOCAL` it does not see (`elf`).
pub fn next(name: &CStr, own: *const c_void) -> *mut c_void {
    let s = unsafe { libc::dlsym(libc::RTLD_NEXT, name.as_ptr()) };
    if s as *const c_void == own {
        return std::ptr::null_mut();
    }
    s
}

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

/// Held while a thread is inside a hook; dropped on the way out. A `siglongjmp` out of the hook
/// drops nothing, so that thread's hooks only pass their calls on from then on: where the stack
/// stood at the way in would not tell it from a hook within a hook (another hook's frame is
/// another size, and a signal's or a coroutine's stack is elsewhere), and a hook taken for the
/// outer one would record what an SSL call writes under itself.
pub struct Guard(());

impl Guard {
    /// The way in, unless this thread is in a hook already.
    pub fn enter() -> Option<Guard> {
        BUSY.with(|b| (!b.replace(true)).then_some(Guard(())))
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        BUSY.with(|b| b.set(false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_enters_once_and_again_after_leaving() {
        let g = Guard::enter().expect("first");
        assert!(Guard::enter().is_none());
        // another thread is not this one
        std::thread::spawn(|| assert!(Guard::enter().is_some())).join().unwrap();
        drop(g);
        assert!(Guard::enter().is_some());
    }

    #[test]
    fn the_next_definition_is_libc_s_and_a_missing_name_is_null() {
        let own = the_next_definition_is_libc_s_and_a_missing_name_is_null as *const c_void;
        let w = next(c"getppid", own);
        assert!(!w.is_null());
        let f: extern "C" fn() -> libc::pid_t = unsafe { std::mem::transmute(w) };
        assert_eq!(f(), unsafe { libc::getppid() });
        assert!(next(c"aeiou_no_such_symbol", own).is_null());
        // asked past libc's own definition: none
        assert!(next(c"getppid", w).is_null());
    }
}

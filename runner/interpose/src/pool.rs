//! Buffers for a hook to gather bytes in: few, and the library's own, since the application's
//! stack may be a signal handler's of 8 KiB or a coroutine's, and a hook called in a signal
//! handler may not allocate. Taken and given back with one atomic operation, never waited for.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The size of each.
pub const SIZE: usize = 8192;
const COUNT: usize = 64;

struct Bytes(UnsafeCell<[u8; SIZE]>);
unsafe impl Sync for Bytes {}

static BYTES: [Bytes; COUNT] = [const { Bytes(UnsafeCell::new([0; SIZE])) }; COUNT];
static TAKEN: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];

/// One of the buffers, given back when dropped.
pub struct Buffer(usize);

impl Buffer {
    /// One that is free, or `None`: every one is in use now.
    pub fn take() -> Option<Buffer> {
        (0..COUNT).find(|&i| !TAKEN[i].load(Ordering::Relaxed) && !TAKEN[i].swap(true, Ordering::Acquire)).map(Buffer)
    }

    /// Its number, the buffer held on past this call until `kept` has it back.
    pub fn keep(self) -> usize {
        std::mem::ManuallyDrop::new(self).0
    }

    /// The buffer `keep` gave the number of, once.
    pub fn kept(number: usize) -> Buffer {
        Buffer(number)
    }
}

impl std::ops::Deref for Buffer {
    type Target = [u8; SIZE];
    fn deref(&self) -> &[u8; SIZE] {
        unsafe { &*BYTES[self.0].0.get() }
    }
}

impl std::ops::DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [u8; SIZE] {
        unsafe { &mut *BYTES[self.0].0.get() }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        TAKEN[self.0].store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_buffer_is_one_holder_s_until_it_is_dropped() {
        let mut all: Vec<Buffer> = std::iter::from_fn(Buffer::take).collect();
        assert_eq!(all.len(), COUNT);
        for (i, b) in all.iter_mut().enumerate() {
            b.fill(i as u8);
        }
        assert!(all.iter().enumerate().all(|(i, b)| b.iter().all(|&x| x == i as u8)));
        let n = all.pop().unwrap().keep();
        assert!(Buffer::take().is_none(), "kept is not given back");
        assert_eq!(Buffer::kept(n)[0], n as u8);
        assert!(Buffer::take().is_some());
    }
}

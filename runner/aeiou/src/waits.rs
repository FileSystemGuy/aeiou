//! Who waits for what in a `trace` node (`run.rs` `TraceTables`, `uring.rs` `TraceInst`): a lane
//! parks under the one event it needs, and the op that brings the event about takes out those
//! parked under it and wakes them, nobody else.
//!
//! No wake is lost: a waiter looks at its condition and parks, and an op changes the state and
//! takes the waiters out, each under one lock (or on one loop's thread). A waiter parked before
//! the change is taken out by it; one that comes after sees the state changed and never parks.
//! The counts of a path rise by one, so a waiter for a count its path has not reached is passed
//! by none: some op brings that very count.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::trace::Dep;

/// What a lane waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum On {
    /// Open `.0` of the file: made or failed, for its uses; its last use over, for its close.
    Open(usize),
    /// The ops completed on changed path `.0` to be `.1`.
    Done(usize, usize),
    /// The changing ops completed on it to be `.1`.
    Changed(usize, usize),
}

/// The lanes parked, by what each waits for.
pub(crate) struct Waits<W>(HashMap<On, Vec<W>>);

impl<W> Default for Waits<W> {
    fn default() -> Self {
        Waits(HashMap::new())
    }
}

impl<W> Waits<W> {
    pub(crate) fn park(&mut self, on: On, who: W) {
        self.0.entry(on).or_default().push(who);
    }

    /// Those parked under `on`, in the order they came, no longer parked: the caller wakes them.
    pub(crate) fn take(&mut self, on: On) -> Vec<W> {
        if self.0.is_empty() {
            return Vec::new();
        }
        let w = self.0.remove(&on).unwrap_or_default();
        woke(w.len());
        w
    }
}

/// Per path the trace changes, how many of its ops and how many of its changing ops have
/// completed. A changing op at index `k` among the path's ops waits for all before it; a reading
/// op for the `mk` changing ops before it.
pub(crate) struct Counts(Vec<(usize, usize)>);

impl Counts {
    pub(crate) fn new(paths: usize) -> Self {
        Counts(vec![(0, 0); paths])
    }

    /// What an op with dependency `d` still waits for, `None` when it may go.
    pub(crate) fn unmet(&self, d: &Dep) -> Option<On> {
        let (done, changed) = self.0[d.path];
        if d.mutating {
            (done < d.k).then_some(On::Done(d.path, d.k))
        } else {
            (changed < d.mk).then_some(On::Changed(d.path, d.mk))
        }
    }

    /// An op with dependency `d` has completed: the events that is.
    pub(crate) fn complete(&mut self, d: &Dep) -> impl Iterator<Item = On> {
        let c = &mut self.0[d.path];
        c.0 += 1;
        if d.mutating {
            c.1 += 1;
        }
        let changed = d.mutating.then_some(On::Changed(d.path, c.1));
        std::iter::once(On::Done(d.path, c.0)).chain(changed)
    }
}

/// How many lanes this process has woken on a trace's tables, for the tests that hold it to the
/// lanes that waited.
#[doc(hidden)]
pub static WAKES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn woke(n: usize) {
    if n > 0 {
        WAKES.fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(path: usize, k: usize, mk: usize, mutating: bool) -> Dep {
        Dep { path, k, mk, mutating }
    }

    /// Create, two reads, a rename away: each op's event frees those it lets go and no other.
    #[test]
    fn an_event_takes_out_those_it_lets_go() {
        let ops = [dep(0, 0, 0, true), dep(0, 1, 1, false), dep(0, 2, 1, false), dep(0, 3, 1, true)];
        let (mut c, mut w) = (Counts::new(1), Waits::default());
        assert_eq!(c.unmet(&ops[0]), None);
        for i in 1..4 {
            w.park(c.unmet(&ops[i]).unwrap(), i);
        }
        let mut done = |i: usize| c.complete(&ops[i]).flat_map(|on| w.take(on)).collect::<Vec<_>>();
        assert_eq!(done(0), [1, 2]);
        assert!(done(2).is_empty());
        assert_eq!(done(1), [3]);
        assert!(done(3).is_empty());
        assert_eq!(c.unmet(&ops[3]), None);
    }
}

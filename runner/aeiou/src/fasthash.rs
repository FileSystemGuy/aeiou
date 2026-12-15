//! A fast, unkeyed hash for the runner's own maps (A4, brief item 88): rustc's Fx mixing, one
//! rotate, xor, and multiply a word. The standard library's SipHash defends a map against keys
//! chosen to collide; a run's keys are names from its own abstract, so the defence buys nothing
//! and cost about 4 % of a metadata-bound run's CPU. Nothing the runner hashes into a
//! fingerprint, a seed, or a file goes through it.

use std::hash::{BuildHasherDefault, Hasher};

const K: u64 = 0xf135_7aea_2e62_a9c5;

#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(26) ^ w).wrapping_mul(K);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.add(u64::from_le_bytes(w.try_into().unwrap()));
        }
        let tail = words.remainder();
        if !tail.is_empty() {
            let mut b = [0u8; 8];
            b[..tail.len()].copy_from_slice(tail);
            self.add(u64::from_le_bytes(b) ^ ((tail.len() as u64) << 59));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // the high bits are the best mixed; hashbrown takes its control byte from the top
        self.0.rotate_left(20)
    }
}

pub type FastBuild = BuildHasherDefault<Fx>;
/// A `HashMap` under `Fx`: made by `default()` or `with_capacity_and_hasher(n, Default::default())`.
pub type HashMap<K, V> = std::collections::HashMap<K, V, FastBuild>;
pub type HashSet<K> = std::collections::HashSet<K, FastBuild>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    #[test]
    fn every_byte_and_the_length_move_the_hash_and_a_map_keeps_every_key() {
        let h = |s: &[u8]| FastBuild::default().hash_one(s);
        // a byte changed anywhere in a word or the tail, and a tail of zeros, give other hashes
        let base = b"mdtest_tree.0.0/file.mdtest.12.345".to_vec();
        for i in 0..base.len() {
            let mut b = base.clone();
            b[i] ^= 1;
            assert_ne!(h(&b), h(&base), "byte {i}");
        }
        assert_ne!(h(b"ab"), h(b"ab\0"));
        assert_ne!(h(b"abcdefgh"), h(b"abcdefgh\0"));
        // the names a run makes, a million, all kept and found
        let mut m: HashMap<String, usize> = HashMap::default();
        for i in 0..1_000_000usize {
            m.insert(format!("dir.{}/file.{}", i % 97, i), i);
        }
        assert_eq!(m.len(), 1_000_000);
        assert!((0..1_000_000usize).step_by(9973).all(|i| m[&format!("dir.{}/file.{}", i % 97, i)] == i));
        let s: HashSet<i64> = (0..1000).collect();
        assert!(s.contains(&999) && !s.contains(&1000));
    }
}

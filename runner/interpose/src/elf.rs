//! The objects loaded in this process read in place, with no call of the dynamic linker's that
//! waits for its load lock (`dlopen`, `dlsym`, `dlclose`): inside an application a library may
//! not ask for that lock in the middle of a call. Another thread holds it through a `dlopen`,
//! its constructors included, and may be waiting for this one; and `dl_iterate_phdr`'s own
//! lock is taken after it, so a `dlopen` from its callback deadlocks with one elsewhere.
//!
//! Nothing here allocates or panics.
use std::ffi::{c_char, c_int, c_void, CStr};

const DT_NULL: i64 = 0;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_GNU_HASH: i64 = 0x6fff_fef5;

/// A loaded object: where it is, and its dynamic section.
#[derive(Clone, Copy)]
pub struct Object {
    base: usize,
    dynamic: *const [u64; 2],
}

impl Object {
    unsafe fn of(info: &libc::dl_phdr_info) -> Option<Object> {
        let base = info.dlpi_addr as usize;
        let d = (0..info.dlpi_phnum as usize).map(|i| &*info.dlpi_phdr.add(i)).find(|p| p.p_type == libc::PT_DYNAMIC)?;
        Some(Object { base, dynamic: (base + d.p_vaddr as usize) as *const [u64; 2] })
    }

    /// The values of the dynamic entries `tags`, 0 for one it lacks. glibc relocates an entry
    /// that is an address in place in a section it can write; one it could not is an offset.
    unsafe fn entries<const N: usize>(&self, tags: [i64; N]) -> [usize; N] {
        let mut out = [0; N];
        let mut d = self.dynamic;
        while (*d)[0] as i64 != DT_NULL {
            if let Some(i) = tags.iter().position(|t| *t == (*d)[0] as i64) {
                out[i] = (*d)[1] as usize;
            }
            d = d.add(1);
        }
        out
    }

    fn at(&self, v: usize) -> usize {
        if v != 0 && v < self.base {
            v + self.base
        } else {
            v
        }
    }

    /// The function `name` this object defines, whatever its version, found by the object's own
    /// hash table.
    ///
    /// # Safety
    /// The object is loaded, and stays so through the call.
    pub unsafe fn defines(&self, name: &CStr) -> Option<*mut c_void> {
        let e = self.entries([DT_STRTAB, DT_SYMTAB, DT_GNU_HASH, DT_HASH]).map(|v| self.at(v));
        let (strings, symbols) = (e[0], e[1] as *const libc::Elf64_Sym);
        if strings == 0 || symbols.is_null() {
            return None;
        }
        let hit = |i: u32| {
            let s = &*symbols.add(i as usize);
            // a definition, of a function (2) or of assembly that does not say (0)
            let ok = s.st_shndx != 0 && s.st_value != 0 && [0, 2].contains(&(s.st_info & 15)) && libc::strcmp((strings + s.st_name as usize) as *const c_char, name.as_ptr()) == 0;
            ok.then(|| (self.base + s.st_value as usize) as *mut c_void)
        };
        if e[2] != 0 {
            let t = e[2] as *const u32;
            let (buckets, first, words, shift) = (*t, *t.add(1), *t.add(2), *t.add(3));
            if buckets == 0 || words == 0 {
                return None;
            }
            let h = name.to_bytes().iter().fold(5381u32, |h, &c| h.wrapping_mul(33).wrapping_add(c as u32));
            let bloom = t.add(4) as *const u64;
            let word = *bloom.add((h / 64 % words) as usize);
            if word >> (h % 64) & word >> (h.wrapping_shr(shift) % 64) & 1 == 0 {
                return None;
            }
            let bucket = bloom.add(words as usize) as *const u32;
            let chain = bucket.add(buckets as usize);
            let mut i = *bucket.add((h % buckets) as usize);
            while i >= first {
                let c = *chain.add((i - first) as usize);
                if c | 1 == h | 1 {
                    if let Some(p) = hit(i) {
                        return Some(p);
                    }
                }
                if c & 1 == 1 {
                    return None;
                }
                i += 1;
            }
        } else if e[3] != 0 {
            let t = e[3] as *const u32;
            let (buckets, bucket) = (*t, t.add(2));
            if buckets == 0 {
                return None;
            }
            let h = name.to_bytes().iter().fold(0u32, |h, &c| {
                let h = (h << 4).wrapping_add(c as u32);
                (h ^ (h >> 24 & 0xf0)) & 0x0fff_ffff
            });
            let mut i = *bucket.add((h % buckets) as usize);
            while i != 0 {
                if let Some(p) = hit(i) {
                    return Some(p);
                }
                i = *bucket.add(buckets as usize + i as usize);
            }
        }
        None
    }
}

/// Every loaded object in the order it was loaded, until `f` says true; none is unloaded
/// meanwhile, and `f` may call this again.
pub fn each<F: FnMut(&Object) -> bool>(mut f: F) {
    unsafe extern "C" fn one<F: FnMut(&Object) -> bool>(info: *mut libc::dl_phdr_info, _: usize, f: *mut c_void) -> c_int {
        Object::of(&*info).is_some_and(|o| (*(f as *mut F))(&o)) as c_int
    }
    unsafe { libc::dl_iterate_phdr(Some(one::<F>), &mut f as *mut F as *mut c_void) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loaded_object_s_functions_are_found_where_dlsym_finds_them() {
        for name in [c"getppid", c"qsort", c"fopen", c"pthread_atfork_none", c"aeiou_no_such_symbol"] {
            let want = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
            let mut got = std::ptr::null_mut();
            each(|o| {
                got = unsafe { o.defines(name) }.unwrap_or(std::ptr::null_mut());
                !got.is_null()
            });
            assert_eq!(got, want, "{name:?}");
        }
    }
}

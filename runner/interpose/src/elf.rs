//! The objects loaded in this process read in place, with no call of the dynamic linker's that
//! waits for its load lock (`dlopen`, `dlsym`, `dlclose`): inside an application a library may
//! not ask for that lock in the middle of a call. Another thread holds it through a `dlopen`,
//! its constructors included, and may be waiting for this one; and `dl_iterate_phdr`'s own
//! lock is taken after it, so a `dlopen` from its callback deadlocks with one elsewhere.
//!
//! Nothing here allocates or panics.
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicPtr, Ordering};

const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_SONAME: i64 = 14;
const DT_GNU_HASH: i64 = 0x6fff_fef5;

/// A loaded object: where it is, the path it was loaded from, its dynamic section, and its
/// program headers (none in one `_dl_find_object` found).
#[derive(Clone, Copy)]
pub struct Object {
    base: usize,
    name: *const c_char,
    dynamic: *const [u64; 2],
    headers: (*const libc::Elf64_Phdr, usize),
}

/// The last component of a path, or of nothing.
unsafe fn file<'a>(p: *const c_char) -> &'a [u8] {
    if p.is_null() {
        return &[];
    }
    CStr::from_ptr(p).to_bytes().rsplit(|&c| c == b'/').next().unwrap_or(&[])
}

impl Object {
    unsafe fn of(info: &libc::dl_phdr_info) -> Option<Object> {
        let base = info.dlpi_addr as usize;
        let d = (0..info.dlpi_phnum as usize).map(|i| &*info.dlpi_phdr.add(i)).find(|p| p.p_type == libc::PT_DYNAMIC)?;
        Some(Object { base, name: info.dlpi_name, dynamic: (base + d.p_vaddr as usize) as *const [u64; 2], headers: (info.dlpi_phdr, info.dlpi_phnum as usize) })
    }

    unsafe fn contains(&self, addr: usize) -> bool {
        (0..self.headers.1).map(|i| &*self.headers.0.add(i)).any(|p| p.p_type == libc::PT_LOAD && addr.wrapping_sub(self.base + p.p_vaddr as usize) < p.p_memsz as usize)
    }

    /// Whether this object names `o` among the libraries it needs.
    unsafe fn needs(&self, o: &Object) -> bool {
        let [strings, soname] = o.entries([DT_STRTAB, DT_SONAME]);
        let soname: &[u8] = if soname != 0 { file((o.at(strings) + soname) as *const c_char) } else { &[] };
        let [strings] = self.entries([DT_STRTAB]);
        let mut d = self.dynamic;
        while (*d)[0] as i64 != DT_NULL {
            if (*d)[0] as i64 == DT_NEEDED {
                let n = file((self.at(strings) + (*d)[1] as usize) as *const c_char);
                if n == soname || n == file(o.name) {
                    return true;
                }
            }
            d = d.add(1);
        }
        false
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

/// glibc's `_dl_find_object` (2.35 and later): the object an address is in, found with no lock.
static FIND: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Look for `_dl_find_object`; once, at the library's start (`dlsym` waits for the load lock).
pub fn prepare() {
    FIND.store(unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"_dl_find_object".as_ptr()) }, Ordering::Relaxed);
}

/// What `f` makes of the object one of `words` points into, the first of them it makes
/// something of. Takes no lock where glibc has `_dl_find_object`, and keeps nothing there, so
/// an object unloaded and another loaded in its place are never confused.
pub fn pointed_into<T>(words: &[usize], f: impl Fn(&Object) -> Option<T>) -> Option<T> {
    let find = FIND.load(Ordering::Relaxed);
    if find.is_null() {
        return walked(words, f);
    }
    let find: unsafe extern "C" fn(*const c_void, *mut usize) -> c_int = unsafe { std::mem::transmute(find) };
    words.iter().filter(|w| **w >= 1 << 16).find_map(|w| {
        // struct dl_find_object: flags, start, end, the link map, and more, 96 bytes; a link
        // map's public part: the base, the name, the dynamic section
        let mut o = [0usize; 32];
        unsafe {
            if find(*w as *const c_void, o.as_mut_ptr()) != 0 || o[3] == 0 {
                return None;
            }
            let map = &*(o[3] as *const [usize; 3]);
            f(&Object { base: map[0], name: map[1] as *const c_char, dynamic: map[2] as *const [u64; 2], headers: (std::ptr::null(), 0) })
        }
    })
}

/// `pointed_into` on an older glibc: the walk, whose lock a `fork` in another thread can leave
/// held in the child, so each thread keeps its last answer. An object loaded where that one
/// was, a pointer into it equal to the old one's, would be taken for it.
fn walked<T>(words: &[usize], f: impl Fn(&Object) -> Option<T>) -> Option<T> {
    thread_local! {
        static LAST: Cell<Option<(usize, Object)>> = const { Cell::new(None) };
    }
    if let Some((w, o)) = LAST.with(Cell::get) {
        if words.contains(&w) {
            return f(&o);
        }
    }
    let mut got = None;
    each(|o| {
        if let Some(w) = words.iter().find(|w| unsafe { o.contains(**w) }) {
            got = f(o);
            if got.is_some() {
                LAST.with(|l| l.set(Some((*w, *o))));
            }
        }
        got.is_some()
    });
    got
}

/// The `name` that code at `caller` reaches where several loaded objects define it: its own
/// object's, else a library's it needs, else the only one; else the first, and `false`: a
/// guess. The object `own` is in is passed over; a `caller` in it is a tail call of the function
/// it called itself, at `called`, which stands for it.
pub fn for_caller(name: &CStr, caller: usize, called: usize, own: usize) -> Option<(*mut c_void, Object, bool)> {
    let (mut sure, mut first, mut count) = (None, None, 0);
    // the outer walk holds the lock, so no object found by one inner walk is gone in the next
    each(|_| {
        let at = |addr: usize| {
            let mut found = None;
            each(|o| {
                if unsafe { o.contains(addr) } {
                    found = Some(*o);
                }
                found.is_some()
            });
            found
        };
        let from = match at(caller) {
            Some(o) if unsafe { o.contains(own) } => at(called),
            o => o,
        };
        each(|o| unsafe {
            if o.contains(own) {
                return false;
            }
            let Some(p) = o.defines(name) else { return false };
            count += 1;
            first = first.or(Some((p, *o)));
            if from.is_some_and(|c| c.dynamic == o.dynamic || c.needs(o)) {
                sure = Some((p, *o));
            }
            sure.is_some()
        });
        true
    });
    sure.map(|(p, o)| (p, o, true)).or(first.map(|(p, o)| (p, o, count == 1)))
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

    #[test]
    fn an_address_s_object_is_found_with_and_without_glibc_s_lookup() {
        let libc_s = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"getppid".as_ptr()) };
        let own = an_address_s_object_is_found_with_and_without_glibc_s_lookup as *const () as usize;
        let find = |words: &[usize]| pointed_into(words, |o| unsafe { o.defines(c"getppid") });
        // the walk (asked twice, the second from what it kept), then `_dl_find_object`
        for _ in 0..2 {
            for _ in 0..2 {
                assert_eq!(find(&[0, 771, own, libc_s as usize + 1]), Some(libc_s));
            }
            assert_eq!(find(&[0, 771, own, &libc_s as *const _ as usize]), None);
            prepare();
        }
    }

    #[test]
    fn a_caller_reaches_what_its_object_needs() {
        let libc_s = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"getppid".as_ptr()) };
        let own = a_caller_reaches_what_its_object_needs as *const () as usize;
        // this binary needs libc; an address in no object has the only definition there is
        for (caller, called, own) in [(own, 0, 0), (0, 0, 0), (libc_s as usize, 0, 0), (0, 0, own), (own, libc_s as usize, own)] {
            let (p, o, sure) = for_caller(c"getppid", caller, called, own).unwrap();
            assert_eq!((p, sure), (libc_s, true));
            assert_eq!(unsafe { o.defines(c"getppid") }, Some(libc_s));
        }
        assert!(for_caller(c"getppid", own, 0, libc_s as usize).is_none());
        assert!(for_caller(c"aeiou_no_such_symbol", own, 0, 0).is_none());
    }
}

//! The eBPF source of `aeiou-trace capture` (DESIGN_REVIEW.md §3.96 "Phase 3"): the capture's
//! BPF object (`runner/capture-ebpf/`, built by `build.rs` and embedded here) loaded and
//! attached, the reader that copies its ring buffer to `syscalls.bin` while the command runs,
//! and what the converter (`ebpf_text.rs`) needs of both: the calls traced on this
//! architecture and what each argument is.
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[path = "../../capture-ebpf/src/record.rs"]
#[allow(dead_code)]
pub mod record;
use record::*;

unsafe impl aya::Pod for Config {}
unsafe impl aya::Pod for Loss {}

/// The BPF object, for this build's architecture.
pub static OBJECT: &[u8] = aya::include_bytes_aligned!(concat!(env!("OUT_DIR"), "/aeiou-capture.bpf.o"));

/// The records' file in a capture directory, kept so a converter's bug is fixed by converting
/// again (`aeiou-trace capture --convert`), never by asking the owner for another capture.
pub const FILE: &str = "syscalls.bin";
/// `syscalls.bin`'s first 8 bytes; a JSON header line follows, then the records.
pub const MAGIC: &[u8; 8] = b"AEIOUSC1";
/// The ring buffer's default size (`--buffer`), about two seconds of the spike's peak of 2.9
/// million events a second; to be revisited with captures in the wild (the user, 2026-11-03).
pub const DEFAULT_BUFFER: u64 = 256 << 20;

#[cfg(target_arch = "x86_64")]
pub const ARCH: &str = "x86_64";
#[cfg(target_arch = "aarch64")]
pub const ARCH: &str = "aarch64";
#[cfg(target_arch = "x86_64")]
static TABLE: &str = include_str!("syscalls/x86_64.tsv");
#[cfg(target_arch = "aarch64")]
static TABLE: &str = include_str!("syscalls/aarch64.tsv");

/// A traced call: its number here, its name, and what each argument strace prints is, one
/// letter each (`syscalls/*.tsv`): `d` a descriptor, `D` a directory's (`AT_FDCWD`), `n` one
/// the call makes (`dup2`'s second), `p` a
/// path and `s` another string (both copied by the probe), `i` signed and `u` unsigned
/// decimal, `x` hexadecimal, `o` open flags, `m` a mode, `w` lseek's whence, `c` clone's flags,
/// `C` clone3's arguments, `F` fcntl's command, `a` `AT_` flags, `U` unlinkat's, `f`
/// fallocate's mode, `r` `RWF_` flags, `v` an iovec array (its count the next argument), `A`
/// fadvise's advice, `I` an ioctl's request, `P` mmap's protection, `M` its flags, `b`
/// io_submit's iocbs, `e` io_getevents' events, `H` openat2's `open_how`; `_` a raw argument
/// strace does not print; `K` an `access` mode.
#[derive(Debug, Clone, Copy)]
pub struct Call {
    pub nr: u32,
    pub name: &'static str,
    pub kinds: &'static str,
    /// Traced for the descriptor tables alone (`TABLE_ONLY`): its line is not printed.
    pub quiet: bool,
}

/// The calls that change a descriptor table and that strace's line (`capture.rs` `TRACE_SET`)
/// does not trace, the same number on both architectures or each its own: followed, so a
/// descriptor used again is not its old file, and not printed, so the trace holds the calls
/// strace's would (2026-12-29).
#[cfg(target_arch = "x86_64")]
const TABLE_ONLY: [(u32, &str); 2] = [(436, "close_range"), (272, "unshare")];
#[cfg(target_arch = "aarch64")]
const TABLE_ONLY: [(u32, &str); 2] = [(436, "close_range"), (97, "unshare")];

/// The calls of this architecture's table, by number.
pub fn calls() -> &'static [Option<Call>] {
    static CALLS: std::sync::OnceLock<Vec<Option<Call>>> = std::sync::OnceLock::new();
    CALLS.get_or_init(|| {
        let mut v = vec![None; NR_MAX as usize];
        for line in TABLE.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let mut f = line.split('\t');
            let (Some(nr), Some(name), Some(kinds)) = (f.next(), f.next(), f.next()) else { panic!("syscalls/{ARCH}.tsv: {line}") };
            let nr: u32 = nr.parse().expect("a call's number");
            v[nr as usize] = Some(Call { nr, name, kinds: if kinds == "-" { "" } else { kinds }, quiet: false });
        }
        for (nr, name) in TABLE_ONLY {
            v[nr as usize].get_or_insert(Call { nr, name, kinds: "", quiet: true });
        }
        v
    })
}

/// What the probe copies of a call (`record::SPECS`'s value).
pub fn spec(c: &Call) -> u32 {
    let mut s = TRACED;
    let mut raw = 0;
    for k in c.kinds.chars() {
        if k == 'p' || k == 's' {
            s |= 1 << raw;
        }
        raw += 1;
    }
    let special = match c.name {
        "readv" | "writev" | "preadv" | "pwritev" | "preadv2" | "pwritev2" => IOV << 8,
        "io_submit" => IOCB << 8,
        "clone3" => CLONE_ARGS << 8,
        "openat2" => HOW << 8,
        "io_getevents" | "io_pgetevents" => IO_EVENTS << 16,
        "pipe" | "pipe2" => FDS_0 << 16,
        "socketpair" => FDS_3 << 16,
        _ => 0,
    };
    s | special
}

// ---------------------------------------------------------------- BTF

/// The structs of a BTF blob (the kernel's own, `/sys/kernel/btf/vmlinux`): enough to find a
/// member's offset and a struct's size, which is all the probes need of the kernel's layout.
pub struct Btf {
    /// Each type by id (0 is void): its name, kind, whether its members carry bit-field sizes,
    /// its members (name, type, offset in bits), and its size (or the type it refers to).
    types: Vec<(String, u32, bool, Vec<(String, u32, u32)>, u32)>,
}

impl Btf {
    pub fn parse(btf: &[u8]) -> Option<Btf> {
        let u32_at = |o: usize| -> Option<u32> { btf.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) };
        if btf.get(0..2)? != [0x9f, 0xeb] {
            return None;
        }
        let hdr_len = u32_at(4)? as usize;
        let (type_off, type_len, str_off, str_len) = (u32_at(8)? as usize, u32_at(12)? as usize, u32_at(16)? as usize, u32_at(20)? as usize);
        let types = btf.get(hdr_len + type_off..hdr_len + type_off + type_len)?;
        let strs = btf.get(hdr_len + str_off..hdr_len + str_off + str_len)?;
        let s_at = |o: u32| -> String {
            let b = strs.get(o as usize..).unwrap_or(&[]);
            String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned()
        };
        let rd = |o: usize| -> Option<u32> { types.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) };
        let mut all = vec![(String::new(), 0, false, Vec::new(), 0)];
        let mut at = 0;
        while at + 12 <= types.len() {
            let (name_off, info, size_or_type) = (rd(at)?, rd(at + 4)?, rd(at + 8)?);
            let kind = (info >> 24) & 0x1f;
            let vlen = (info & 0xffff) as usize;
            at += 12;
            let mut members = Vec::new();
            at += match kind {
                1 | 14 | 17 => 4,
                3 => 12,
                4 | 5 => {
                    for m in 0..vlen {
                        let o = at + 12 * m;
                        members.push((s_at(rd(o)?), rd(o + 4)?, rd(o + 8)?));
                    }
                    12 * vlen
                }
                13 => {
                    // a function's prototype: its parameters, as members of no offset
                    for m in 0..vlen {
                        let o = at + 8 * m;
                        members.push((s_at(rd(o)?), rd(o + 4)?, 0));
                    }
                    8 * vlen
                }
                6 => {
                    // an enum's values, as members of that offset
                    for m in 0..vlen {
                        let o = at + 8 * m;
                        members.push((s_at(rd(o)?), 0, rd(o + 4)?));
                    }
                    8 * vlen
                }
                15 | 19 => 12 * vlen,
                _ => 0,
            };
            all.push((s_at(name_off), kind, info >> 31 == 1, members, size_or_type));
        }
        Some(Btf { types: all })
    }

    fn strukt(&self, name: &str) -> Option<usize> {
        self.types.iter().position(|(n, k, _, _, _)| *k == 4 && n == name)
    }

    /// A struct's size in bytes.
    pub fn size(&self, name: &str) -> Option<u32> {
        self.strukt(name).map(|i| self.types[i].4)
    }

    /// The byte offset of `member` in the struct `name`, looked for through anonymous structs
    /// and unions; `None` when there is no such struct or member, or it is a bit field.
    pub fn offset(&self, name: &str, member: &str) -> Option<u32> {
        let (bits, bitfield) = self.find(self.strukt(name)?, member, 0)?;
        (!bitfield && bits % 8 == 0).then_some(bits / 8)
    }

    /// What a tracepoint passes its raw program (`btf_trace_NAME`'s prototype, its first
    /// parameter `void *__data` left out): for each argument the struct it points to, or an
    /// empty name for any other type; `None` when the kernel has no such tracepoint.
    pub fn tracepoint_args(&self, name: &str) -> Option<Vec<String>> {
        let want = format!("btf_trace_{name}");
        let td = self.types.iter().position(|(n, k, _, _, _)| *k == 8 && *n == want)?;
        let skip = |mut t: usize| {
            while let Some((_, 8..=11 | 18, _, _, next)) = self.types.get(t) {
                t = *next as usize;
            }
            t
        };
        let ptr = skip(self.types[td].4 as usize);
        let (_, 2, _, _, proto) = self.types.get(ptr)? else { return None };
        let proto = skip(*proto as usize);
        let (_, 13, _, params, _) = self.types.get(proto)? else { return None };
        Some(
            params
                .iter()
                .skip(1)
                .map(|(_, t, _)| match self.types.get(skip(*t as usize)) {
                    Some((_, 2, _, _, to)) => match self.types.get(skip(*to as usize)) {
                        Some((n, 4, _, _, _)) => n.clone(),
                        _ => String::new(),
                    },
                    _ => String::new(),
                })
                .collect(),
        )
    }

    /// The value of an enum's constant (`VM_FAULT_MAJOR`), whichever enum declares it.
    pub fn enum_value(&self, name: &str) -> Option<u32> {
        self.types.iter().filter(|t| t.1 == 6).find_map(|t| t.3.iter().find(|m| m.0 == name).map(|m| m.2))
    }

    /// A kernel function's parameters' names (its `FUNC`'s prototype); `None` when the BTF has no
    /// such function, which an `fentry` cannot attach to.
    pub fn function_params(&self, name: &str) -> Option<Vec<String>> {
        let f = self.types.iter().position(|(n, k, _, _, _)| *k == 12 && n == name)?;
        let (_, 13, _, params, _) = self.types.get(self.types[f].4 as usize)? else { return None };
        Some(params.iter().map(|p| p.0.clone()).collect())
    }

    fn find(&self, id: usize, member: &str, depth: u32) -> Option<(u32, bool)> {
        let (_, _, kflag, members, _) = self.types.get(id)?;
        for (mname, mtype, off) in members {
            let (bits, size) = if *kflag { (off & 0xff_ffff, off >> 24) } else { (*off, 0) };
            if mname == member {
                return Some((bits, size != 0));
            }
            if mname.is_empty() && depth < 8 {
                // through typedefs and qualifiers to the anonymous struct or union
                let mut t = *mtype as usize;
                while let Some((_, 8..=11 | 18, _, _, next)) = self.types.get(t) {
                    t = *next as usize;
                }
                if matches!(self.types.get(t).map(|x| x.1), Some(4 | 5)) {
                    if let Some((b, bf)) = self.find(t, member, depth + 1) {
                        return Some((bits + b, bf));
                    }
                }
            }
        }
        None
    }
}

// ---------------------------------------------------------------- privilege

#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}
const CAP_V3: u32 = 0x2008_0522;
const CAP_SYS_ADMIN: u32 = 21;
const CAP_PERFMON: u32 = 38;
const CAP_BPF: u32 = 39;

fn effective() -> u64 {
    let mut h = CapHeader { version: CAP_V3, pid: 0 };
    let mut d = [CapData::default(); 2];
    if unsafe { libc::syscall(libc::SYS_capget, &mut h as *mut CapHeader, d.as_mut_ptr()) } != 0 {
        return 0;
    }
    d[0].effective as u64 | (d[1].effective as u64) << 32
}

/// How this process may load and attach the probes: as root, or under file capabilities
/// (`CAP_BPF` and `CAP_PERFMON`, or `CAP_SYS_ADMIN`); `None` when it cannot.
pub fn privilege() -> Option<&'static str> {
    if unsafe { libc::geteuid() } == 0 {
        return Some("root");
    }
    let e = effective();
    let has = |c: u32| e & (1 << c) != 0;
    if has(CAP_BPF) && has(CAP_PERFMON) {
        Some("cap_bpf,cap_perfmon")
    } else if has(CAP_SYS_ADMIN) {
        Some("cap_sys_admin")
    } else {
        None
    }
}

/// Every capability this process holds, given up for good (the ambient ones too): after the
/// probes are attached and before the command is started or the buffer read.
pub fn drop_privilege() -> Result<()> {
    unsafe { libc::prctl(libc::PR_CAP_AMBIENT, libc::PR_CAP_AMBIENT_CLEAR_ALL as libc::c_ulong, 0, 0, 0) };
    let h = CapHeader { version: CAP_V3, pid: 0 };
    let d = [CapData::default(); 2];
    if unsafe { libc::syscall(libc::SYS_capset, &h as *const CapHeader, d.as_ptr()) } != 0 {
        bail!("capset: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

// ---------------------------------------------------------------- the probes

/// This process's PID namespace, as `bpf_get_ns_current_pid_tgid` names it.
fn pid_ns() -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata("/proc/self/ns/pid").context("/proc/self/ns/pid")?;
    Ok((m.dev(), m.ino()))
}

/// The kernel structures' offsets the probes read, from the kernel's BTF, in a `Config` with
/// no namespace and no seed; and what `io_uring`'s probes need (`uring_layout`), the faults'
/// (`fault_layout`), and libaio's (`aio_layout`), or why they cannot run here.
pub fn kernel_layout() -> Result<(Config, Layouts)> {
    let p = "/sys/kernel/btf/vmlinux";
    let raw = std::fs::read(p).with_context(|| format!("{p}: the kernel's BTF (CONFIG_DEBUG_INFO_BTF), which the eBPF source needs"))?;
    let btf = Btf::parse(&raw).ok_or_else(|| anyhow!("{p}: not BTF"))?;
    let mut cfg = base_layout(&btf, p)?;
    let uring = uring_layout(&btf, &mut cfg);
    let faults = fault_layout(&btf, &mut cfg);
    let aio = aio_layout(&btf, &mut cfg);
    Ok((cfg, Layouts { uring, faults, aio, paio: paio_layout() }))
}

/// What the kernel's BTF allows of the probes beyond the calls': `io_uring`'s requests, the
/// faults on mappings, and libaio's completions; and what the C library allows of POSIX AIO's;
/// each the converter's layout or why its probes cannot run here.
#[derive(Debug, Clone)]
pub struct Layouts {
    pub uring: std::result::Result<Value, String>,
    pub faults: std::result::Result<Value, String>,
    pub aio: std::result::Result<Value, String>,
    pub paio: std::result::Result<Value, String>,
}

/// What POSIX AIO's uprobes attach to (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"): the C library
/// this program runs on, the system's, which a dynamically linked command loads too (one that
/// carries its own, a container's, musl's, or none, the converter names from its mappings), and
/// `librt.so.1` beside it, where glibc before 2.34 kept AIO.
pub fn paio_layout() -> std::result::Result<Value, String> {
    let maps = crate::counters::proc_text("/proc/self/maps").map_err(|e| format!("/proc/self/maps: {e}"))?;
    let Some(libc) = maps.lines().filter_map(|l| l.split_whitespace().nth(5)).find(|p| p.rsplit('/').next().is_some_and(|n| n.starts_with("libc.so"))) else {
        return paio_layout_of(&[]);
    };
    let libc = std::fs::canonicalize(libc).map_err(|e| format!("{libc}: {e}"))?;
    let mut libs = vec![libc.clone()];
    let rt = libc.with_file_name("librt.so.1");
    if rt.exists() {
        libs.push(std::fs::canonicalize(&rt).unwrap_or(rt));
    }
    paio_layout_of(&libs)
}

/// The layout of `paio_layout` from these libraries: each function of `PAIO_FUNCTIONS` (and its
/// `*64` alias) at every address the first library that defines it has for it, as file offsets
/// (a function of an older symbol version is another address: `lio_listio`'s before glibc 2.4);
/// the libraries that define any.
pub fn paio_layout_of(libs: &[std::path::PathBuf]) -> std::result::Result<Value, String> {
    if libs.is_empty() {
        return Err("this program maps no C library (libc.so.6) to find POSIX AIO's functions in".into());
    }
    let mut found: Vec<Option<(String, Vec<u64>)>> = vec![None; PAIO_FUNCTIONS.len()];
    for lib in libs {
        let bytes = std::fs::read(lib).map_err(|e| format!("{}: {e}", lib.display()))?;
        let names: Vec<String> = PAIO_FUNCTIONS.iter().flat_map(|f| [f.to_string(), format!("{f}64")]).collect();
        let fs = elf_functions(&bytes, &names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|e| format!("{}: {e}", lib.display()))?;
        for (i, f) in PAIO_FUNCTIONS.iter().enumerate() {
            if found[i].is_some() {
                continue;
            }
            let mut offs: Vec<u64> = fs.get(*f).into_iter().chain(fs.get(&format!("{f}64"))).flatten().copied().collect();
            offs.sort_unstable();
            offs.dedup();
            if !offs.is_empty() {
                found[i] = Some((lib.display().to_string(), offs));
            }
        }
    }
    let mut probes = Vec::new();
    let mut libraries: Vec<String> = Vec::new();
    for (f, hit) in PAIO_FUNCTIONS.iter().zip(found) {
        let (lib, offs) = hit.ok_or_else(|| format!("{} defines no {f}", libs.iter().map(|l| l.display().to_string()).collect::<Vec<_>>().join(" or ")))?;
        if !libraries.contains(&lib) {
            libraries.push(lib.clone());
        }
        probes.push(json!({"function": f, "library": lib, "offsets": offs}));
    }
    Ok(json!({"libraries": libraries, "probes": probes}))
}

/// The functions an ELF shared object exports (`.dynsym`) of these names, each at its addresses
/// as offsets in the file (where a uprobe attaches), one per symbol version that is a function
/// of its own.
pub fn elf_functions(b: &[u8], names: &[&str]) -> std::result::Result<std::collections::HashMap<String, Vec<u64>>, String> {
    if b.len() < 64 || &b[..4] != b"\x7fELF" || b[4] != 2 || b[5] != 1 {
        return Err("not an ELF 64-bit little-endian object".into());
    }
    let short = || "cut short".to_string();
    let u16_ = |o: usize| b.get(o..o + 2).map(|x| u16::from_le_bytes([x[0], x[1]])).ok_or_else(short);
    let u32_ = |o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).ok_or_else(short);
    let u64_ = |o: usize| b.get(o..o + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap())).ok_or_else(short);
    let (shoff, shentsize, shnum) = (u64_(0x28)? as usize, u16_(0x3a)? as usize, u16_(0x3c)? as usize);
    // (type, addr, offset, size, link) of each section
    let mut sec = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let h = shoff + i * shentsize;
        sec.push((u32_(h + 4)?, u64_(h + 16)?, u64_(h + 24)?, u64_(h + 32)?, u32_(h + 40)? as usize));
    }
    let mut out: std::collections::HashMap<String, Vec<u64>> = std::collections::HashMap::new();
    for &(ty, _, off, size, link) in &sec {
        if ty != 11 {
            continue; // SHT_DYNSYM
        }
        let (_, _, stroff, strsize, _) = *sec.get(link).ok_or_else(short)?;
        let strtab = b.get(stroff as usize..(stroff + strsize) as usize).ok_or_else(short)?;
        for k in 0..(size / 24) as usize {
            let e = off as usize + k * 24;
            let (name, info, shndx, value) = (u32_(e)? as usize, *b.get(e + 4).ok_or_else(short)?, u16_(e + 6)? as usize, u64_(e + 8)?);
            // a function (or an indirect one) defined here
            if !(info & 0xf == 2 || info & 0xf == 10) || shndx == 0 || shndx >= sec.len() {
                continue;
            }
            let n = strtab.get(name..).and_then(|s| s.split(|c| *c == 0).next()).ok_or_else(short)?;
            let Some(n) = names.iter().find(|x| x.as_bytes() == n) else { continue };
            let (_, addr, soff, _, _) = sec[shndx];
            let at = value.wrapping_sub(addr).wrapping_add(soff);
            let v = out.entry(n.to_string()).or_default();
            if !v.contains(&at) {
                v.push(at);
            }
        }
    }
    Ok(out)
}

/// What libaio's probes read (DESIGN_REVIEW.md §3.98 "Phase 4 step 3"), from the kernel's BTF,
/// set in `cfg` (`aio` 1): the functions the probes attach to, a request's issue at
/// `aio_prep_rw(req, iocb)` (every read and write) and `aio_fsync(req, ...)` where the BTF has it,
/// its completion at `aio_complete(iocb)` (every request's, as it is posted) or, where the BTF has
/// no such function (inlined), `aio_complete_rw(kiocb, res)` (a read's or a write's alone); each
/// takes the request as its first member, which is checked; and `aio_kiocb`'s context and result
/// and the context's `user_id`. The header's `aio.layout` names the functions, which decide what
/// the converter waits for. `Err` says why libaio's completions cannot be traced on this kernel,
/// and the capture goes on without them.
pub fn aio_layout(btf: &Btf, cfg: &mut Config) -> std::result::Result<Value, String> {
    let params = |f: &str| btf.function_params(f);
    match params("aio_prep_rw") {
        // 6.18 passes a third, rw_type (box); the request is first in every form
        Some(p) if p.len() >= 2 && p[0] == "req" => {}
        None => return Err("the kernel's BTF has no function aio_prep_rw (CONFIG_AIO, or inlined), where a request's issue is traced".into()),
        p => return Err(format!("aio_prep_rw's parameters are not those the probes read ({p:?})")),
    }
    let complete = match (params("aio_complete"), params("aio_complete_rw")) {
        (Some(p), _) if p.len() == 1 => "aio_complete",
        (_, Some(p)) if p.len() >= 2 && p[0] == "kiocb" && p[1] == "res" => "aio_complete_rw",
        (None, None) => return Err("the kernel's BTF has neither aio_complete nor aio_complete_rw (both inlined)".into()),
        (a, b) => return Err(format!("aio_complete's and aio_complete_rw's parameters are not those the probes read ({a:?}, {b:?})")),
    };
    let fsync = params("aio_fsync").is_some_and(|p| p.first().is_some_and(|n| n == "req"));
    let off = |s: &str, m: &str| btf.offset(s, m).ok_or_else(|| format!("the kernel's BTF has no {s}.{m}"));
    // the probes take a kiocb or a fsync_iocb for the aio_kiocb it begins
    for m in ["rw", "fsync"] {
        if off("aio_kiocb", m)? != 0 {
            return Err(format!("struct aio_kiocb does not begin with its {m}"));
        }
    }
    *cfg = Config { aio: 1, ki_ctx_off: off("aio_kiocb", "ki_ctx")?, ki_res_off: off("aio_kiocb", "ki_res")?, ctx_user_id_off: off("kioctx", "user_id")?, ..*cfg };
    Ok(json!({"complete": complete, "fsync": fsync}))
}

/// libaio's programs (`aio_layout`), each with its function: the issue's, of the function of its
/// name, and the completion's two, the second for a completion that interrupts the first.
fn aio_programs(l: &Value) -> Vec<(String, String)> {
    let mut v = vec![("aio_prep_rw".to_string(), "aio_prep_rw".to_string())];
    if l["fsync"] == true {
        v.push(("aio_fsync".into(), "aio_fsync".into()));
    }
    let complete = l["complete"].as_str().unwrap_or("aio_complete");
    v.push((complete.into(), complete.into()));
    v.push((format!("{complete}_nested"), complete.into()));
    v
}

/// What the faults' probes read (DESIGN_REVIEW.md §3.98 "Phase 4 step 2"), from the kernel's
/// BTF, set in `cfg` (`faults` 1): `handle_mm_fault`'s parameters as the probes take them, the
/// mapping's, file's, and inode's fields; and, for the converter, the `FAULT_FLAG_` and
/// `VM_FAULT_` values that decode a record and the page size, the header's `faults.layout`.
/// `Err` says why faults cannot be traced on this kernel, and the capture goes on without them.
pub fn fault_layout(btf: &Btf, cfg: &mut Config) -> std::result::Result<Value, String> {
    let params = btf.function_params("handle_mm_fault").ok_or("the kernel's BTF has no function handle_mm_fault")?;
    if params != ["vma", "address", "flags", "regs"] {
        return Err(format!("handle_mm_fault's parameters are not those the probes read ({params:?})"));
    }
    let off = |s: &str, m: &str| btf.offset(s, m).ok_or_else(|| format!("the kernel's BTF has no {s}.{m}"));
    let val = |n: &str| btf.enum_value(n).ok_or_else(|| format!("the kernel's BTF has no {n}"));
    let layout = json!({
        "page": page_size(),
        "flag_write": val("FAULT_FLAG_WRITE")?,
        "flag_user": val("FAULT_FLAG_USER")?,
        "major": val("VM_FAULT_MAJOR")?,
        "retry": val("VM_FAULT_RETRY")?,
        "error": val("VM_FAULT_OOM")? | val("VM_FAULT_SIGBUS")? | val("VM_FAULT_SIGSEGV")? | val("VM_FAULT_HWPOISON")? | val("VM_FAULT_HWPOISON_LARGE")?,
    });
    *cfg = Config {
        faults: 1,
        vma_start_off: off("vm_area_struct", "vm_start")?,
        vma_pgoff_off: off("vm_area_struct", "vm_pgoff")?,
        vma_file_off: off("vm_area_struct", "vm_file")?,
        vma_flags_off: off("vm_area_struct", "vm_flags")?,
        file_inode_off: off("file", "f_inode")?,
        inode_ino_off: off("inode", "i_ino")?,
        inode_sb_off: off("inode", "i_sb")?,
        sb_dev_off: off("super_block", "s_dev")?,
        ..*cfg
    };
    Ok(layout)
}

/// This host's page size, which a fault's offset is counted in.
pub fn page_size() -> u64 {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

fn base_layout(btf: &Btf, p: &str) -> Result<Config> {
    let off = |s: &str, m: &str| btf.offset(s, m).ok_or_else(|| anyhow!("{p}: no {s}.{m}"));
    // x86's `TS_COMPAT` (arch/x86/include/asm/thread_info.h), arm64's `TIF_32BIT`
    let (word, bit) = if cfg!(target_arch = "x86_64") { ("status", 0x2) } else { ("flags", 1 << 22) };
    let compat = btf.offset("task_struct", "thread_info").zip(btf.offset("thread_info", word)).map(|(a, b)| a + b);
    Ok(Config {
        compat_off: compat.unwrap_or(0),
        compat_bit: if compat.is_some() { bit } else { 0 },
        tgid_off: off("task_struct", "tgid")?,
        exit_code_off: off("task_struct", "exit_code")?,
        thread_pid_off: off("task_struct", "thread_pid")?,
        level_off: off("pid", "level")?,
        numbers_off: off("pid", "numbers")?,
        upid_size: btf.size("upid").ok_or_else(|| anyhow!("{p}: no struct upid"))?,
        signal_off: off("task_struct", "signal")?,
        live_off: off("signal_struct", "live")?,
        group_leader_off: off("task_struct", "group_leader")?,
        ..Config::default()
    })
}

/// What `io_uring`'s probes read (DESIGN_REVIEW.md §3.98), from the kernel's BTF, set in `cfg`
/// (`uring` 1): the tracepoints' prototypes, the request's fields, and the descriptor table's
/// way to a ring; and, for the converter, the offsets in the request's first `CMD_SIZE` bytes
/// of each operation's fields, the header's `uring.layout`. `Err` says why the probes cannot
/// run on this kernel, and the capture goes on without them.
pub fn uring_layout(btf: &Btf, cfg: &mut Config) -> std::result::Result<Value, String> {
    let sqe = btf.tracepoint_args("io_uring_submit_req").ok_or("the kernel has no io_uring tracepoints (CONFIG_IO_URING)")?;
    let cqe = btf.tracepoint_args("io_uring_complete").ok_or("the kernel has no tracepoint io_uring_complete")?;
    let req_arg = sqe.iter().position(|t| t == "io_kiocb").ok_or("io_uring_submit_req passes no struct io_kiocb")?;
    if req_arg > 1 || cqe.len() < 3 {
        return Err(format!("io_uring's tracepoints are not of a form the probes read (io_uring_submit_req {sqe:?}, io_uring_complete {cqe:?})"));
    }
    let cqe_struct = cqe[2] == "io_uring_cqe";
    if !cqe_struct && cqe.len() < 5 {
        return Err(format!("io_uring_complete is not of a form the probes read ({cqe:?})"));
    }
    let off = |s: &str, m: &str| btf.offset(s, m).ok_or_else(|| format!("the kernel's BTF has no {s}.{m}"));
    let size = |s: &str| btf.size(s).ok_or_else(|| format!("the kernel's BTF has no struct {s}"));
    // the operation's own structure is the request's first member
    if off("io_kiocb", "file")? != 0 {
        return Err("struct io_kiocb does not begin with the operation's structure".into());
    }
    for s in ["io_rw", "io_open", "io_close", "io_sync", "io_statx"] {
        if size(s)? as usize > CMD_SIZE {
            return Err(format!("struct {s} is larger than the {CMD_SIZE} bytes the probe copies"));
        }
    }
    let cqe_off = off("io_kiocb", "cqe")?;
    cfg.uring = 1;
    cfg.sqe_req_arg = req_arg as u32;
    cfg.cqe_struct = cqe_struct as u32;
    // a kernel without it (before 5.19) passes every completion to io_uring_complete
    cfg.cqe_overflow = btf.tracepoint_args("io_uring_cqe_overflow").is_some_and(|a| a.len() >= 4) as u32;
    cfg.req_opcode_off = off("io_kiocb", "opcode")?;
    cfg.req_flags_off = off("io_kiocb", "flags")?;
    cfg.req_user_data_off = cqe_off + off("io_cqe", "user_data")?;
    cfg.req_fd_off = cqe_off + off("io_cqe", "fd")?;
    cfg.req_ctx_off = off("io_kiocb", "ctx")?;
    cfg.open_filename_off = off("io_open", "filename")?;
    cfg.filename_name_off = off("filename", "name")?;
    cfg.statx_filename_off = off("io_statx", "filename")?;
    cfg.task_files_off = off("task_struct", "files")?;
    cfg.files_fdt_off = off("files_struct", "fdt")?;
    cfg.fdt_fd_off = off("fdtable", "fd")?;
    cfg.file_private_off = off("file", "private_data")?;
    let how = off("io_open", "how")?;
    // what a kernel may lack: the slots a request fills are then not known
    let slot = |s: &str, m: &str| btf.offset(s, m).filter(|o| *o as usize + 4 <= CMD_SIZE);
    Ok(json!({
        "rw": {"pos": off("io_rw", "kiocb")? + off("kiocb", "ki_pos")?, "addr": off("io_rw", "addr")?, "len": off("io_rw", "len")?, "flags": off("io_rw", "flags")?},
        "open": {"dfd": off("io_open", "dfd")?, "file_slot": off("io_open", "file_slot")?, "flags": how + off("open_how", "flags")?, "mode": how + off("open_how", "mode")?, "resolve": how + off("open_how", "resolve")?},
        "accept": {"file_slot": slot("io_accept", "file_slot")},
        "socket": {"file_slot": slot("io_socket", "file_slot")},
        "update": {"offset": slot("io_rsrc_update", "offset"), "nr": slot("io_rsrc_update", "nr_args")},
        "msg": {"cmd": slot("io_msg", "cmd"), "slot": slot("io_msg", "dst_fd")},
        "close": {"fd": off("io_close", "fd")?, "file_slot": off("io_close", "file_slot")?},
        "sync": {"len": off("io_sync", "len")?, "off": off("io_sync", "off")?, "flags": off("io_sync", "flags")?},
        "statx": {"dfd": off("io_statx", "dfd")?, "mask": off("io_statx", "mask")?, "flags": off("io_statx", "flags")?},
    }))
}

/// The probes loaded (and the verifier's verdict on them) with a ring buffer of `buffer` bytes,
/// the traced calls marked, and `task_struct`'s offsets set; nothing attached. The faults'
/// probes are loaded when the kernel's BTF has what they read, and a kernel that cannot attach
/// a program to a function (no BPF trampolines: `CONFIG_FUNCTION_TRACER`, arm64 before 6.0)
/// leaves them out, said why.
pub fn load(buffer: u64) -> Result<(aya::Ebpf, Layouts)> {
    let (mut config, mut layouts) = kernel_layout()?;
    (config.ns_dev, config.ns_ino) = pid_ns()?;
    // found by the probe when it adds the command (record::Config)
    config.ns_level = u32::MAX;
    let size = u32::try_from(buffer).map_err(|_| anyhow!("--buffer {buffer}: at most 2 GiB"))?;
    let mut bpf = aya::EbpfLoader::new().map_max_entries("EVENTS", size).load(OBJECT).context("loading the capture's BPF object")?;
    {
        let mut specs: aya::maps::Array<_, u32> = aya::maps::Array::try_from(bpf.map_mut("SPECS").expect("SPECS"))?;
        for c in calls().iter().flatten() {
            specs.set(c.nr, spec(c), 0)?;
        }
    }
    for name in PROGRAMS.iter().chain(URING_PROGRAMS.iter()) {
        let p: &mut aya::programs::RawTracePoint = bpf.program_mut(name).expect("a program of the object").try_into()?;
        p.load().with_context(|| format!("the verifier, on the program {name}"))?;
    }
    {
        let p: &mut aya::programs::RawTracePoint = bpf.program_mut(IOCB_CHUNK_PROGRAM).expect("a program of the object").try_into()?;
        p.load().with_context(|| format!("the verifier, on the program {IOCB_CHUNK_PROGRAM}"))?;
        let fd = p.fd()?.try_clone()?;
        aya::maps::ProgramArray::try_from(bpf.map_mut("CHUNKS").expect("CHUNKS"))?.set(0, &fd, 0)?;
    }
    if layouts.faults.is_ok() {
        if let Err(why) = load_faults(&mut bpf) {
            layouts.faults = Err(why);
            config.faults = 0;
        }
    }
    if let Ok(l) = &layouts.aio {
        if let Err(why) = load_aio(&mut bpf, &aio_programs(l)) {
            layouts.aio = Err(why);
            config.aio = 0;
        }
    }
    if layouts.paio.is_ok() && effective() & (1 << CAP_SYS_ADMIN) == 0 {
        layouts.paio = Err(PAIO_NEEDS_ROOT.into());
    }
    if layouts.paio.is_ok() {
        if let Err(why) = load_paio(&mut bpf) {
            layouts.paio = Err(why);
        }
    }
    {
        let mut cfg: aya::maps::Array<_, Config> = aya::maps::Array::try_from(bpf.map_mut("CONFIG").expect("CONFIG"))?;
        cfg.set(0, config, 0)?;
    }
    Ok((bpf, layouts))
}

/// The faults' two programs, on `handle_mm_fault`, loaded against the kernel's BTF.
fn load_faults(bpf: &mut aya::Ebpf) -> std::result::Result<(), String> {
    let btf = aya::Btf::from_sys_fs().map_err(|e| format!("the kernel's BTF: {e}"))?;
    let p: &mut aya::programs::FEntry = bpf.program_mut(FAULT_PROGRAMS[0]).expect("a program of the object").try_into().map_err(|e| format!("{e}"))?;
    p.load("handle_mm_fault", &btf).map_err(|e| format!("the kernel would not load a program on handle_mm_fault's entry: {e}"))?;
    let p: &mut aya::programs::FExit = bpf.program_mut(FAULT_PROGRAMS[1]).expect("a program of the object").try_into().map_err(|e| format!("{e}"))?;
    p.load("handle_mm_fault", &btf).map_err(|e| format!("the kernel would not load a program on handle_mm_fault's return: {e}"))?;
    Ok(())
}

/// libaio's programs, each an `fentry` of its function.
fn load_aio(bpf: &mut aya::Ebpf, programs: &[(String, String)]) -> std::result::Result<(), String> {
    let btf = aya::Btf::from_sys_fs().map_err(|e| format!("the kernel's BTF: {e}"))?;
    for (name, f) in programs {
        let p: &mut aya::programs::FEntry = bpf.program_mut(name).expect("a program of the object").try_into().map_err(|e| format!("{e}"))?;
        p.load(f, &btf).map_err(|e| format!("the kernel would not load a program on {f}'s entry: {e}"))?;
    }
    Ok(())
}

/// Why POSIX AIO is not traced under file capabilities (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"):
/// the kernel attaches a uprobe through `perf_event_open` only for `CAP_SYS_ADMIN`.
pub const PAIO_NEEDS_ROOT: &str = "a uprobe needs CAP_SYS_ADMIN (the kernel's perf_uprobe_event_init), which cap_bpf,cap_perfmon is not: capture as root to trace POSIX AIO (brief item 68)";

/// POSIX AIO's programs, a uprobe and a uretprobe of each function (`paio_program`).
fn load_paio(bpf: &mut aya::Ebpf) -> std::result::Result<(), String> {
    for f in PAIO_FUNCTIONS {
        for ret in [false, true] {
            let name = paio_program(f, ret);
            let p: &mut aya::programs::UProbe = bpf.program_mut(&name).expect("a program of the object").try_into().map_err(|e| format!("{e}"))?;
            p.load().map_err(|e| format!("the kernel would not load the program {name}: {e}"))?;
        }
    }
    Ok(())
}

/// The program of a POSIX AIO function's entry, or of its return.
fn paio_program(function: &str, ret: bool) -> String {
    format!("paio_{function}{}", if ret { "_ret" } else { "" })
}

/// The faults' programs (`fault_layout`): an `fentry` and an `fexit` of `handle_mm_fault`.
const FAULT_PROGRAMS: [&str; 2] = ["fault_entry", "fault_exit"];

/// The program `sys_enter` goes on to for an `io_submit`, through the map
/// `CHUNKS`: loaded, never attached.
const IOCB_CHUNK_PROGRAM: &str = "iocb_chunk";

const PROGRAMS: [&str; 4] = ["sys_enter", "sys_exit", "sched_process_fork", "sched_process_exit"];
/// `io_uring`'s programs, loaded always; attached when the kernel has what they read
/// (`uring_layout`), one of each tracepoint's forms (`uring_programs`).
const URING_PROGRAMS: [&str; 6] = ["io_uring_submit_req", "io_uring_submit_req_after_ring", "io_uring_complete", "io_uring_complete_fields", "io_uring_cqe_overflow", "uring_calls"];

/// The programs of `io_uring` this kernel's tracepoints take (`Config.sqe_req_arg`, `cqe_struct`):
/// a raw program that reads past a tracepoint's last argument is refused at attach.
fn uring_programs(c: &Config) -> Vec<&'static str> {
    let mut v = vec![
        if c.sqe_req_arg == 0 { "io_uring_submit_req" } else { "io_uring_submit_req_after_ring" },
        if c.cqe_struct == 1 { "io_uring_complete" } else { "io_uring_complete_fields" },
        "uring_calls",
    ];
    if c.cqe_overflow == 1 {
        v.push("io_uring_cqe_overflow");
    }
    v
}

/// What a capture and `metrics` say of `Stats`' `calls_unnamed`.
pub fn unnamed_calls(n: u64) -> String {
    format!("note: {n} read(s) or write(s) on descriptors one process passed to another are not counted. Python's multiprocessing passes its pipes so, and nothing is missing then; if the application itself passes open files between processes, theirs are missing: capture with --source strace to see which.")
}

/// What a capture, `metrics`, and `digest` say of `Stats`' `links_changed_since_opened`.
pub fn links_changed(n: u64) -> String {
    format!("note: {n} open(s) or chdir(s) through a symbolic link that was changed afterwards, or meanwhile: where it led then is not recorded, so the file goes by the link's name (latest/model.pt), and one also opened by its own name counts as two files. --source strace names every file.")
}

/// The tracepoint a program attaches to.
fn tracepoint_of(program: &str) -> &str {
    match program {
        "uring_calls" => "sys_exit",
        "io_uring_submit_req_after_ring" => "io_uring_submit_req",
        "io_uring_complete_fields" => "io_uring_complete",
        p => p,
    }
}

/// The source's check: a privilege to load with, the kernel's BTF, and the object loaded and
/// passed by the verifier (then unloaded): `Err` says why the source cannot run here.
pub fn usable() -> std::result::Result<String, String> {
    let how = privilege().ok_or_else(|| {
        "eBPF needs root or the file capabilities cap_bpf,cap_perfmon on a node-local copy of aeiou-trace (setcap cap_bpf,cap_perfmon+ep; cap_sys_admin before Linux 5.8); --source strace runs as any user".to_string()
    })?;
    let (_, l) = load(1 << 16).map_err(|e| format!("{e:#}"))?;
    Ok(usable_text(how, &l))
}

/// The `source` check's verdict on a load as `how`: what is traced, then what is not and why.
fn usable_text(how: &str, l: &Layouts) -> String {
    let mut what = format!("loaded and verified as {how}, kernel BTF");
    let mut not = vec![];
    for (name, r) in [("io_uring's requests", &l.uring), ("faults on mappings", &l.faults), ("libaio's completions", &l.aio), ("POSIX AIO", &l.paio)] {
        match r {
            Ok(v) if v["libraries"].is_array() => what += &format!(", {name} ({})", v["libraries"].as_array().unwrap().iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")),
            Ok(_) => what += &format!(", {name}"),
            Err(why) => not.push(format!("{name} not traced: {why}")),
        }
    }
    if not.is_empty() { what } else { format!("{what}; {}", not.join("; ")) }
}

/// The probes attached to a command not yet started: `seed` is its pid as this process sees it.
pub struct Probes {
    bpf: aya::Ebpf,
    links: usize,
    /// `io_uring`'s layout for the converter (`uring_layout`) and the faults' (`fault_layout`),
    /// or why their probes are not attached.
    pub layouts: Layouts,
    // the faults' links, kept: an fentry's link is the program's attachment
    _faults: Vec<aya::programs::fentry::FEntryLinkId>,
    _faults_exit: Vec<aya::programs::fexit::FExitLinkId>,
    _aio: Vec<aya::programs::fentry::FEntryLinkId>,
    _paio: Vec<aya::programs::uprobe::UProbeLinkId>,
}

impl Probes {
    pub fn attach((mut bpf, mut layouts): (aya::Ebpf, Layouts)) -> Result<Probes> {
        let mut links = 0;
        let cfg: aya::maps::Array<_, Config> = aya::maps::Array::try_from(bpf.map("CONFIG").expect("CONFIG"))?;
        let c = cfg.get(&0, 0)?;
        let names: &[&str] = if layouts.uring.is_ok() { &[&PROGRAMS[..], &uring_programs(&c)[..]].concat() } else { &PROGRAMS };
        for name in names {
            let p: &mut aya::programs::RawTracePoint = bpf.program_mut(name).expect("a program").try_into()?;
            p.attach(tracepoint_of(name)).with_context(|| format!("attaching {name}"))?;
            links += 1;
        }
        let (mut fe, mut fx) = (vec![], vec![]);
        if layouts.faults.is_ok() {
            let r = (|| -> std::result::Result<(), String> {
                let p: &mut aya::programs::FEntry = bpf.program_mut(FAULT_PROGRAMS[0]).expect("a program").try_into().map_err(|e| format!("{e}"))?;
                fe.push(p.attach().map_err(|e| format!("attaching to handle_mm_fault's entry: {e}"))?);
                let p: &mut aya::programs::FExit = bpf.program_mut(FAULT_PROGRAMS[1]).expect("a program").try_into().map_err(|e| format!("{e}"))?;
                fx.push(p.attach().map_err(|e| format!("attaching to handle_mm_fault's return: {e}"))?);
                Ok(())
            })();
            match r {
                Ok(()) => links += 2,
                Err(why) => {
                    // the entry's program alone records nothing: the capture goes on without faults
                    let mut cfg: aya::maps::Array<_, Config> = aya::maps::Array::try_from(bpf.map_mut("CONFIG").expect("CONFIG"))?;
                    cfg.set(0, Config { faults: 0, ..c }, 0)?;
                    layouts.faults = Err(why);
                }
            }
        }
        let mut fa = vec![];
        if let Ok(l) = &layouts.aio {
            let functions = aio_programs(l);
            let r = (|| -> std::result::Result<(), String> {
                for (name, f) in &functions {
                    let p: &mut aya::programs::FEntry = bpf.program_mut(name).expect("a program").try_into().map_err(|e| format!("{e}"))?;
                    fa.push(p.attach().map_err(|e| format!("attaching to {f}'s entry: {e}"))?);
                }
                Ok(())
            })();
            match r {
                Ok(()) => links += functions.len(),
                Err(why) => {
                    // the programs attached record nothing the converter reads without the
                    // header's layout
                    let mut cfg: aya::maps::Array<_, Config> = aya::maps::Array::try_from(bpf.map_mut("CONFIG").expect("CONFIG"))?;
                    let c = cfg.get(&0, 0)?;
                    cfg.set(0, Config { aio: 0, ..c }, 0)?;
                    layouts.aio = Err(why);
                }
            }
        }
        let mut fu = vec![];
        if let Ok(l) = &layouts.paio {
            let l = l.clone();
            let r = (|| -> std::result::Result<(), String> {
                for p in l["probes"].as_array().into_iter().flatten() {
                    let (f, lib) = (p["function"].as_str().unwrap_or(""), p["library"].as_str().unwrap_or(""));
                    for o in p["offsets"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
                        for ret in [false, true] {
                            let prog: &mut aya::programs::UProbe = bpf.program_mut(&paio_program(f, ret)).expect("a program").try_into().map_err(|e| format!("{e}"))?;
                            let at = aya::programs::uprobe::UProbeAttachLocation::AbsoluteOffset(o);
                            fu.push(prog.attach(at, lib, aya::programs::uprobe::UProbeScope::AllProcesses).map_err(|e| format!("attaching to {f} in {lib}: {:#}", anyhow!(e)))?);
                        }
                    }
                }
                Ok(())
            })();
            match r {
                Ok(()) => links += fu.len(),
                // the probes attached record what the converter, without the header's layout, skips
                Err(why) => layouts.paio = Err(why),
            }
        }
        Ok(Probes { bpf, links, layouts, _faults: fe, _faults_exit: fx, _aio: fa, _paio: fu })
    }

    /// The header's `uring`: whether `io_uring`'s requests are traced, and the converter's layout.
    pub fn uring_header(&self) -> Value {
        traced_header(&self.layouts.uring)
    }

    /// The header's `faults`: whether faults on mappings are traced, and the converter's layout.
    pub fn faults_header(&self) -> Value {
        traced_header(&self.layouts.faults)
    }

    /// The header's `aio`: whether libaio's completions are traced, and the converter's layout.
    pub fn aio_header(&self) -> Value {
        traced_header(&self.layouts.aio)
    }

    /// The header's `posix_aio`: whether POSIX AIO is traced, and the libraries its probes are on.
    pub fn paio_header(&self) -> Value {
        traced_header(&self.layouts.paio)
    }

    /// The process to trace, by its pid here: the probe adds it at its next call.
    pub fn seed(&mut self, pid: u32) -> Result<()> {
        let mut cfg: aya::maps::Array<_, Config> = aya::maps::Array::try_from(self.bpf.map_mut("CONFIG").expect("CONFIG"))?;
        let mut c = cfg.get(&0, 0)?;
        c.seed = pid;
        cfg.set(0, c, 0)?;
        Ok(())
    }

    /// The reader, on a thread of its own, copying every record to `path` until `stop` is set
    /// and the buffer is empty.
    pub fn read_into(&mut self, path: &Path, header: &Value, stop: Arc<AtomicBool>) -> Result<std::thread::JoinHandle<Reading>> {
        let rb = aya::maps::RingBuf::try_from(self.bpf.take_map("EVENTS").expect("EVENTS"))?;
        let mut f = std::fs::File::create(path).with_context(|| path.display().to_string())?;
        let mut head = MAGIC.to_vec();
        head.extend_from_slice(serde_json::to_string(header)?.as_bytes());
        head.push(b'\n');
        f.write_all(&head).with_context(|| path.display().to_string())?;
        let f = Records { f, at: head.len() as u64, buf: Vec::with_capacity(RECORDS_BUFFER), lost: NotWritten::default() };
        Ok(std::thread::Builder::new().name("aeiou-capture-reader".into()).spawn(move || read_loop(rb, f, stop))?)
    }

    /// Each CPU's losses, read after the reader has stopped: in all, and those after the last
    /// record it wrote (no `GAP` follows them).
    pub fn losses(&self) -> Result<Vec<Loss>> {
        let m: aya::maps::PerCpuArray<_, Loss> = aya::maps::PerCpuArray::try_from(self.bpf.map("LOSSES").expect("LOSSES"))?;
        Ok(m.get(&0, 0)?.iter().copied().collect())
    }

    /// The times the kernel did not run each program because it was running on that CPU already
    /// (`bpf_prog_info.recursion_misses`, Linux 5.12), an interrupt's call inside a thread's: it
    /// says nothing to the program, so no `Loss` counts them. Those with none left out. Any
    /// process's calls count, this capture's or not.
    pub fn skipped(&self) -> BTreeMap<String, u64> {
        self.bpf.programs().filter_map(|(name, p)| Some((name.to_string(), recursion_misses(p.fd().ok()?.as_fd())?))).filter(|(_, n)| *n > 0).collect()
    }

    /// The processes still in the tree, read after the command has ended: any left behind it
    /// (a daemon it started), since an exited one leaves.
    pub fn traced_at_end(&self) -> Result<usize> {
        let m: aya::maps::HashMap<_, u32, u8> = aya::maps::HashMap::try_from(self.bpf.map("TREE").expect("TREE"))?;
        Ok(m.keys().filter(|k| k.is_ok()).count())
    }

    pub fn attached(&self) -> usize {
        self.links
    }
}

/// `recursion_misses` of a program (`BPF_OBJ_GET_INFO_BY_FD`; aya's `ProgramInfo` keeps the field
/// to itself), or `None` on a kernel whose `struct bpf_prog_info` ends before it.
fn recursion_misses(fd: std::os::fd::BorrowedFd<'_>) -> Option<u64> {
    const BPF_OBJ_GET_INFO_BY_FD: libc::c_int = 15;
    // where the kernel's ABI has it in `struct bpf_prog_info` (`linux/bpf.h`)
    const AT: usize = 208;
    #[repr(C)]
    struct Attr {
        fd: u32,
        len: u32,
        info: u64,
    }
    let mut info = [0u64; 32];
    let mut a = Attr { fd: fd.as_raw_fd() as u32, len: AT as u32 + 8, info: info.as_mut_ptr() as u64 };
    let r = unsafe { libc::syscall(libc::SYS_bpf, BPF_OBJ_GET_INFO_BY_FD, &mut a as *mut Attr, std::mem::size_of::<Attr>()) };
    (r == 0 && a.len as usize >= AT + 8).then(|| info[AT / 8])
}

/// What the reader did: records and bytes, and its busiest second.
#[derive(Debug, Default, Clone)]
pub struct Reading {
    pub records: u64,
    pub bytes: u64,
    pub peak_records_per_s: u64,
    pub peak_bytes_per_s: u64,
    pub seconds: f64,
    pub lost: NotWritten,
}

/// The records the reader read and could not write to `syscalls.bin` (a full disk): how many, the
/// first's and the last's time, and why.
#[derive(Debug, Default, Clone)]
pub struct NotWritten {
    pub records: u64,
    pub first: u64,
    pub last: u64,
    pub why: Option<String>,
}

impl NotWritten {
    fn add(&mut self, rec: &[u8]) {
        let ts = rec.get(8..16).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
        self.first = if self.records == 0 { ts } else { self.first.min(ts) };
        self.last = self.last.max(ts);
        self.records += 1;
    }
}

const RECORDS_BUFFER: usize = 8 << 20;

/// What is given back at the end of a `syscalls.bin` that could not be written on, so the losses'
/// `GAP` records after the last whole one have room.
const GAPS_ROOM: usize = 4096;

/// `syscalls.bin` as the reader writes it: whole records only, whatever a write does. After one
/// that fails, the rest are read, counted, and dropped: a reader that stopped would fill the
/// ring buffer and say nothing until the command's end.
struct Records {
    f: std::fs::File,
    /// The file's length, whole records.
    at: u64,
    buf: Vec<u8>,
    lost: NotWritten,
}

impl Records {
    fn put(&mut self, rec: &[u8]) {
        if self.lost.why.is_some() {
            return self.lost.add(rec);
        }
        self.buf.extend_from_slice(rec);
        if self.buf.len() >= RECORDS_BUFFER {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let mut done = 0;
        while done < self.buf.len() {
            match self.f.write(&self.buf[done..]) {
                Ok(n) if n > 0 => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                r => {
                    let e = r.err().unwrap_or_else(|| std::io::ErrorKind::WriteZero.into());
                    self.failed(done, e);
                    break;
                }
            }
        }
        if self.lost.why.is_none() {
            self.at += self.buf.len() as u64;
        }
        self.buf.clear();
    }

    /// `done` bytes of the buffer written, and no more: the file cut after its last whole record
    /// with room for the losses', the rest counted.
    fn failed(&mut self, done: usize, e: std::io::Error) {
        use std::io::{Seek, SeekFrom};
        let len = |at: usize| u16::from_le_bytes([self.buf[at + 2], self.buf[at + 3]]) as usize;
        let mut keep = 0;
        while keep < self.buf.len() && keep + len(keep) <= done.saturating_sub(GAPS_ROOM) {
            keep += len(keep);
        }
        let mut at = keep;
        while at < self.buf.len() {
            let n = len(at);
            self.lost.add(&self.buf[at..at + n]);
            at += n;
        }
        self.at += keep as u64;
        let _ = self.f.set_len(self.at).and_then(|_| self.f.seek(SeekFrom::Start(self.at)));
        crate::capture::say(&format!("WARNING: {FILE} cannot be written: {e}: the command runs on, and its calls from here are not in the trace"));
        self.lost.why = Some(e.to_string());
    }
}

fn read_loop(mut rb: aya::maps::RingBuf<aya::maps::MapData>, mut f: Records, stop: Arc<AtomicBool>) -> Reading {
    use std::os::fd::AsRawFd;
    let fd = rb.as_raw_fd();
    let start = Instant::now();
    let mut r = Reading::default();
    let (mut window, mut w_records, mut w_bytes) = (Instant::now(), 0u64, 0u64);
    loop {
        let stopping = stop.load(Ordering::SeqCst);
        let mut got = false;
        while let Some(item) = rb.next() {
            f.put(&item);
            r.records += 1;
            r.bytes += item.len() as u64;
            w_records += 1;
            w_bytes += item.len() as u64;
            got = true;
        }
        if window.elapsed() >= Duration::from_secs(1) {
            let s = window.elapsed().as_secs_f64();
            r.peak_records_per_s = r.peak_records_per_s.max((w_records as f64 / s) as u64);
            r.peak_bytes_per_s = r.peak_bytes_per_s.max((w_bytes as f64 / s) as u64);
            (window, w_records, w_bytes) = (Instant::now(), 0, 0);
            // a capture killed outright has all but its last second
            f.flush();
        }
        if stopping && !got {
            break;
        }
        if !got {
            let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            unsafe { libc::poll(&mut p, 1, 50) };
        }
    }
    let s = window.elapsed().as_secs_f64();
    if s > 0.0 && r.peak_records_per_s == 0 {
        r.peak_records_per_s = (w_records as f64 / s.max(1e-3)) as u64;
        r.peak_bytes_per_s = (w_bytes as f64 / s.max(1e-3)) as u64;
    }
    f.flush();
    r.lost = f.lost;
    r.seconds = start.elapsed().as_secs_f64();
    r
}

/// The `losses` of `capture.json` and the buffer to suggest: `lost` per CPU with its first and
/// last time on the monotonic clock, and a `--buffer` that would have held the reader's busiest
/// second's bytes for the longest stretch of losses (at least twice this one), a power of two;
/// and the processes of the command the full tree could not hold (`untraced_processes`).
pub fn losses_record(losses: &[Loss], skipped: &BTreeMap<String, u64>, reading: &Reading, buffer: u64, windows: &[(u32, u64, u64, u64)]) -> Value {
    let total: u64 = losses.iter().map(|l| l.total).sum();
    let longest = windows.iter().map(|w| w.3.saturating_sub(w.2)).max().unwrap_or(0) as f64 / 1e9;
    let need = (reading.peak_bytes_per_s as f64 * longest.max(1.0)) as u64;
    let suggested = need.max(buffer * 2).next_power_of_two().min(1 << 31);
    let per_cpu: Vec<Value> = losses.iter().enumerate().filter(|(_, l)| l.total > 0).map(|(c, l)| json!({"cpu": c, "events": l.total})).collect();
    json!({
        "events": total,
        "per_cpu": per_cpu,
        "windows": windows.iter().map(|(cpu, n, a, b)| json!({"cpu": cpu, "events": n, "first_ns": a, "last_ns": b})).collect::<Vec<_>>(),
        "buffer": buffer,
        "suggested_buffer": (total > 0).then_some(suggested),
        "untraced_processes": losses.iter().map(|l| l.untraced).sum::<u64>(),
        "untraced_rings": losses.iter().map(|l| l.rings).sum::<u64>(),
        "not_written": reading.lost.records,
        "not_written_why": reading.lost.why,
        "skipped": skipped,
        "calls_32_bit": losses.iter().map(|l| l.compat).sum::<u64>(),
        "untraced_aio": losses.iter().map(|l| l.aio).sum::<u64>(),
        "unidentified": losses.iter().map(|l| l.unidentified).sum::<u64>(),
    })
}

/// Why a capture's `losses` and its `conversion` leave its trace incomplete (`capture.json`'s
/// `incomplete_because`), empty where it is whole: an event lost, a process or a ring untraced,
/// a call's array cut, a request left out.
pub fn incomplete_because(losses: &Value, conversion: &Value) -> Vec<String> {
    let n = |v: &Value, k: &str| v[k].as_u64().unwrap_or(0);
    let mut why = vec![];
    let mut say = |n: u64, what: String| {
        if n > 0 {
            why.push(what);
        }
    };
    let e = n(losses, "events");
    say(e, format!("{e} event(s) lost, the ring buffer full"));
    let w = n(losses, "not_written");
    say(w, format!("{w} record(s) not written to {FILE}: {}", losses["not_written_why"].as_str().unwrap_or("?")));
    let u = n(losses, "untraced_processes");
    say(u, format!("{u} process(es) of the command not traced: the probes' table of {TREE_PROCESSES} live processes was full"));
    let r = n(losses, "untraced_rings");
    say(r, format!("{r} io_uring ring(s) of the command whose completions were not traced: the probes' table of {URING_RINGS} rings was full"));
    let t = n(losses, "untraced_aio");
    say(t, format!("{t} libaio request(s) whose completions were not traced: the probes' table of requests in flight refused them"));
    let t = n(losses, "calls_32_bit");
    say(t, format!("a 32-bit program ran under the command: its calls ({t} or more) were not traced, their numbers not being the 64-bit table's"));
    // libaio's completions have a second program for what the first is not run for, and the
    // converter counts one lost to both
    for (name, k) in losses["skipped"].as_object().into_iter().flatten().filter(|(p, _)| !p.starts_with("aio_complete")) {
        let k = k.as_u64().unwrap_or(0);
        say(k, format!("the probe {name} was not run {k} time(s), being interrupted on that CPU: calls of the command may be missing"));
    }
    let i = n(losses, "unidentified");
    say(i, format!("{i} record(s) of threads whose ids in the command's PID namespace could not be read, written as thread 0's"));
    let b = n(conversion, "bytes_not_read");
    say(b, format!("{b} byte(s) at the end of {FILE} not read: a record cut short, by a full disk or a killed capture"));
    if let Some(e) = conversion["error"].as_str() {
        say(1, format!("trace.txt could not be written: {e} (aeiou-trace capture --convert writes it from {FILE})"));
    }
    let p = n(conversion, "paths_not_copied");
    say(p, format!("{p} path(s) not copied: unreadable to the probe at the call and at its return, printed as an address"));
    let a = n(conversion, "array_elements_not_copied");
    say(a, format!("{a} element(s) of the calls' arrays not copied: past {MAX_IOCBS} requests of an io_submit, {MAX_EVENTS} events of an io_getevents, {MAX_FILES} files registered with io_uring, {MAX_ELEMS} entries of a lio_listio or aio_suspend, or unreadable at the call"));
    let c = n(conversion, "aio_completions_lost");
    say(c, format!("{c} libaio request(s) whose completion was not recorded: their results and end times are not known"));
    let c = n(conversion, "uring_completions_lost");
    say(c, format!("{c} io_uring request(s) whose completion was not recorded, or not told from another's: their results are not known"));
    let s = n(conversion, "uring_skipped");
    let v = n(conversion, "uring_skipped_vectored");
    let and = if v > 0 { format!(", beside {v} vectored one(s), whose lengths are not copied") } else { String::new() };
    say(s, format!("{s} io_uring read(s) or write(s) of files that asked for no completion where they succeed (IOSQE_CQE_SKIP_SUCCESS) and posted none: they asked for {} bytes{and}; what they moved is not known, and is in no number", n(conversion, "uring_skipped_bytes")));
    let r = n(conversion, "uring_registrations_unknown");
    say(r, format!("{r} registration(s) of files with an io_uring ring the call named by its registered index, the thread having several rings, or none the trace knows: the requests on those files name none"));
    let f = n(conversion, "uring_files_unknown");
    say(f, format!("{f} io_uring request(s) on registered files the trace cannot name (put in their slots by IORING_OP_FILES_UPDATE or IORING_OP_MSG_RING, whose descriptors are not recorded, or by a registration of a ring not known, or changed while a request to open or close them was in flight): which files is not known, and what was read or written through them is in no number"));
    let f = n(conversion, "files_unnamed");
    say(f, format!("{f} call(s) that only a file takes (lseek, pread, ...) on descriptors the trace saw no open of (received over a socket): which files is not known, and what was read or written through them is in no number"));
    let v = n(conversion, "vectored_aio_left_out");
    say(v, format!("{v} vectored libaio request(s) (IOCB_CMD_PREADV, IOCB_CMD_PWRITEV) left out: their iovec arrays are not copied"));
    why
}

/// The loud box at the end of an eBPF capture whose trace is not whole: why
/// (`incomplete_because`), where the events were lost, and what to do.
pub fn loss_box(rec: &Value, because: &[String]) -> String {
    let n = rec["events"].as_u64().unwrap_or(0);
    let cpus: Vec<String> = rec["per_cpu"].as_array().map(|a| a.iter().map(|c| format!("cpu {} ({})", c["cpu"], c["events"])).collect()).unwrap_or_default();
    let mut detail = vec![];
    let mut advice = vec![];
    if n > 0 {
        detail.extend([
            format!("events lost on {}", cpus.join(", ")),
            format!("in {} window(s), marked in trace.txt; a call whose open fell in one has no path", rec["windows"].as_array().map_or(0, |a| a.len())),
        ]);
        advice.extend([
            format!("a larger buffer: --buffer {}", human(rec["suggested_buffer"].as_u64().unwrap_or(0))),
            "-o on faster local storage, if the reader's write rate was the limit (capture.json reader)".to_string(),
        ]);
    }
    if rec["not_written"].as_u64().unwrap_or(0) > 0 {
        advice.push(format!("-o on a disk with room for {FILE} and trace.txt"));
    }
    advice.push("--source strace, which loses nothing and slows the application".to_string());
    incomplete_box(because, &detail, &advice)
}

/// A box of a trace's reasons for not being whole, more on them, and what to do, numbered.
pub fn incomplete_box(because: &[String], detail: &[String], advice: &[String]) -> String {
    let mut lines: Vec<String> = because.iter().enumerate().map(|(i, b)| if i == 0 { format!("THE TRACE IS INCOMPLETE: {b}") } else { format!("and {b}") }).collect();
    lines.extend(detail.iter().cloned());
    lines.push("capture.json says complete: false. To capture it whole:".to_string());
    lines.extend(advice.iter().enumerate().map(|(i, a)| format!("  {}. {a}", i + 1)));
    let w = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let bar = "*".repeat(w + 4);
    let mut s = format!("{bar}\n");
    for l in &lines {
        s += &format!("* {l:<w$} *\n");
    }
    s + &bar
}

fn traced_header(r: &std::result::Result<Value, String>) -> Value {
    match r {
        Ok(layout) => json!({"traced": true, "layout": layout}),
        Err(why) => json!({"traced": false, "why": why}),
    }
}

/// The most rings the probes' `RINGS` holds (`capture-ebpf/src/main.rs`).
pub const URING_RINGS: u32 = 4096;

/// The most processes the probes' `TREE` holds at once (`capture-ebpf/src/main.rs`).
pub const TREE_PROCESSES: u32 = 65536;

/// Bytes in the `--buffer` notation: `512MiB`, `1GiB`.
pub fn human(b: u64) -> String {
    if b >= 1 << 30 && b % (1 << 30) == 0 {
        format!("{}GiB", b >> 30)
    } else if b >= 1 << 20 && b % (1 << 20) == 0 {
        format!("{}MiB", b >> 20)
    } else if b >= 1 << 10 && b % (1 << 10) == 0 {
        format!("{}KiB", b >> 10)
    } else {
        b.to_string()
    }
}

/// `--buffer`'s value: a size the ring buffer can be, a power of two from 64 KiB (four of the
/// largest record) to 2 GiB.
pub fn parse_buffer(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim();
    let (num, unit) = t.split_at(t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len()));
    let mult: u64 = match unit {
        "" | "B" => 1,
        "KiB" | "K" => 1 << 10,
        "MiB" | "M" => 1 << 20,
        "GiB" | "G" => 1 << 30,
        _ => return Err(format!("--buffer {s}: a size in bytes, KiB, MiB, or GiB")),
    };
    let b = num.parse::<u64>().ok().and_then(|n| n.checked_mul(mult)).ok_or_else(|| format!("--buffer {s}: a size in bytes, KiB, MiB, or GiB"))?;
    if !b.is_power_of_two() || !(64 << 10..=1 << 31).contains(&b) {
        return Err(format!("--buffer {s}: a power of two from 64KiB to 2GiB (the kernel's ring buffer)"));
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_parses_and_marks_strings() {
        let c = calls();
        let by = |n: &str| c.iter().flatten().find(|x| x.name == n).copied().unwrap();
        let openat = by("openat");
        assert_eq!(openat.kinds, "Dpom");
        assert_eq!(spec(&openat), TRACED | 0b10);
        assert_eq!(spec(&by("renameat2")), TRACED | 0b1010);
        assert_eq!(entry_special(spec(&by("pwritev2"))), IOV);
        assert_eq!(exit_special(spec(&by("io_getevents"))), IO_EVENTS);
        assert_eq!(spec(&by("sync")), TRACED);
        assert_eq!((exit_special(spec(&by("pipe2"))), exit_special(spec(&by("socketpair")))), (FDS_0, FDS_3));
        // followed for the descriptor tables, not among strace's
        assert_eq!(c.iter().flatten().filter(|x| x.quiet).map(|x| x.name).collect::<std::collections::BTreeSet<_>>(), ["close_range", "unshare"].into());
        // every argument count is the table's
        assert!(c.iter().flatten().all(|x| x.kinds.chars().all(|k| "dDnpsiuxomKwcCFaUfrvAIPMbeH_".contains(k))));
    }

    #[test]
    fn btf_offsets_through_anonymous_members() {
        // a hand-made BTF: int, struct s { int a; struct { int b; }; int c:3; }
        let mut types = Vec::new();
        let strs = b"\0int\0s\0a\0b\0c\0".to_vec();
        let push = |t: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|x| t.extend_from_slice(&x.to_le_bytes()));
        push(&mut types, &[1, 1 << 24, 4, 32]); // 1: int
        push(&mut types, &[0, (4 << 24) | 1, 4, 9, 1, 0]); // 2: anon { b at 0 }
        push(&mut types, &[0, 8 << 24, 2]); // 3: a typedef of it
        push(&mut types, &[5, (4 << 24) | (1 << 31) | 3, 12, 7, 1, 0, 0, 3, 32, 11, 1, (3 << 24) | 64]); // 4: s
        let mut b = vec![0x9f, 0xeb, 1, 0];
        push(&mut b, &[24, 0, types.len() as u32, types.len() as u32, strs.len() as u32]);
        b.extend_from_slice(&types);
        b.extend_from_slice(&strs);
        let btf = Btf::parse(&b).unwrap();
        assert_eq!(btf.offset("s", "a"), Some(0));
        assert_eq!(btf.offset("s", "b"), Some(4));
        assert_eq!(btf.offset("s", "c"), None, "a bit field");
        assert_eq!(btf.offset("s", "z"), None);
        assert_eq!(btf.offset("t", "a"), None);
        assert_eq!(btf.size("s"), Some(12));
        assert_eq!(btf.size("t"), None);
        assert!(Btf::parse(b"nope").is_none());
        assert!(Btf::parse(&b[..30]).is_none());
    }

    #[test]
    fn the_kernel_btf_has_the_layout() {
        let (c, l) = kernel_layout().unwrap();
        assert!(l.uring.is_ok() && l.faults.is_ok() && l.aio.is_ok(), "{l:?}");
        assert!(c.tgid_off > 0 && c.exit_code_off > 0 && c.tgid_off != c.exit_code_off && c.thread_pid_off > 0);
        assert!(c.numbers_off > c.level_off && c.upid_size >= 12);
        // where a process's living threads are counted, so the tree can let it go
        assert!(c.signal_off > 0 && c.signal_off != c.tgid_off);
        assert!(c.group_leader_off > c.tgid_off);
    }

    #[test]
    fn buffer_sizes() {
        assert_eq!(parse_buffer("256MiB"), Ok(256 << 20));
        assert_eq!(parse_buffer("2GiB"), Ok(1 << 31));
        assert!(parse_buffer("3MiB").unwrap_err().contains("power of two"));
        assert!(parse_buffer("4GiB").is_err());
        assert!(parse_buffer("32KiB").is_err());
        assert_eq!(parse_buffer("64KiB"), Ok(65536));
        assert_eq!(parse_buffer("1G"), Ok(1 << 30));
        assert!(parse_buffer("ten").unwrap_err().contains("KiB, MiB, or GiB"));
        assert!(parse_buffer("1TiB").is_err());
        assert_eq!(human(1 << 30), "1GiB");
        assert_eq!(human(512 << 20), "512MiB");
        assert_eq!(human(8192), "8KiB");
        assert_eq!(human(100), "100");
    }

    #[test]
    fn the_loss_record_suggests_a_buffer_and_the_box_says_what_to_do() {
        let l = [Loss { total: 0, ..Default::default() }, Loss { total: 7, pending: 0, first: 1, last: 2, ..Default::default() }];
        let r = Reading { peak_bytes_per_s: 600 << 20, ..Default::default() };
        let rec = losses_record(&l, &BTreeMap::new(), &r, 256 << 20, &[(1, 7, 1_000_000_000, 3_500_000_000)]);
        assert_eq!(rec["events"], 7);
        assert_eq!(rec["per_cpu"][0]["cpu"], 1);
        // 600 MiB/s for 2.5 s is 1.5 GiB: 2 GiB
        assert_eq!(rec["suggested_buffer"], 1u64 << 31);
        let none_converted = json!({});
        let because = |l: &Value| incomplete_because(l, &none_converted);
        let b = loss_box(&rec, &because(&rec));
        assert!(b.contains("THE TRACE IS INCOMPLETE: 7 event(s) lost") && b.contains("--buffer 2GiB") && b.contains("--source strace"), "{b}");
        assert!(b.lines().all(|l| l.chars().count() == b.lines().next().unwrap().chars().count()));
        let none = losses_record(&[Loss::default()], &BTreeMap::new(), &r, 256 << 20, &[]);
        assert_eq!(none["events"], 0);
        assert_eq!(none["untraced_processes"], 0);
        assert!(none["suggested_buffer"].is_null());
        assert!(because(&none).is_empty());
        assert_eq!(because(&rec).len(), 1);

        // a child the full tree could not hold: incomplete, and the box says so, with no event lost
        let full = losses_record(&[Loss { untraced: 2, ..Default::default() }, Loss { untraced: 1, ..Default::default() }], &BTreeMap::new(), &r, 256 << 20, &[]);
        assert_eq!(full["events"], 0);
        assert_eq!(full["untraced_processes"], 3);
        assert_eq!(because(&full).len(), 1);
        let b = loss_box(&full, &because(&full));
        assert!(b.contains("THE TRACE IS INCOMPLETE") && b.contains("3 process(es) of the command not traced"), "{b}");
        assert!(!b.contains("--buffer"), "a larger buffer does not help: {b}");
        assert!(b.lines().all(|l| l.chars().count() == b.lines().next().unwrap().chars().count()));

        // a ring the full table of rings could not hold: its completions are not traced
        let rings = losses_record(&[Loss { rings: 1, ..Default::default() }], &BTreeMap::new(), &r, 256 << 20, &[]);
        assert_eq!(rings["untraced_rings"], 1);
        assert_eq!(because(&rings).len(), 1);
        let refused = losses_record(&[Loss { aio: 3, ..Default::default() }], &BTreeMap::new(), &r, 256 << 20, &[]);
        assert!(incomplete_because(&refused, &json!({}))[0].starts_with("3 libaio request(s) whose completions were not traced"));
        // a program the kernel did not run: another process's completion under a program with a
        // second beside it is no loss
        let skipped = BTreeMap::from([("aio_complete".to_string(), 4), ("aio_prep_rw".to_string(), 2)]);
        let l2 = losses_record(&[Loss::default()], &skipped, &r, 256 << 20, &[]);
        assert_eq!((&l2["skipped"]["aio_complete"], incomplete_because(&l2, &json!({}))), (&json!(4), vec!["the probe aio_prep_rw was not run 2 time(s), being interrupted on that CPU: calls of the command may be missing".to_string()]));
        let nameless = losses_record(&[Loss { unidentified: 4, ..Default::default() }], &BTreeMap::new(), &r, 256 << 20, &[]);
        assert!(because(&nameless)[0].starts_with("4 record(s) of threads whose ids"));
        let b = loss_box(&rings, &because(&rings));
        assert!(b.contains("1 io_uring ring(s) of the command whose completions were not traced"), "{b}");
        assert!(b.lines().all(|l| l.chars().count() == b.lines().next().unwrap().chars().count()));

        // what the conversion found cut or left out makes the trace incomplete with no event lost
        let why = incomplete_because(&none, &json!({"array_elements_not_copied": 5, "vectored_aio_left_out": 2}));
        assert_eq!(why.len(), 2);
        let b = loss_box(&none, &why);
        assert!(b.contains("THE TRACE IS INCOMPLETE: 5 element(s) of the calls' arrays not copied") && b.contains("and 2 vectored libaio request(s)") && !b.contains("--buffer"), "{b}");
    }

    /// `syscalls.bin` past a write that fails holds whole records, with room after them for the
    /// losses', and every other record is counted (RC2 review, C15). A file open for reading alone
    /// stands for the full disk.
    #[test]
    fn records_that_cannot_be_written_are_counted_and_the_file_ends_whole() {
        let t = std::env::temp_dir().join(format!("aeiou-records-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&t);
        let rec = |ts: u64, n: usize| {
            let mut b = vec![0u8; n];
            b[2..4].copy_from_slice(&(n as u16).to_le_bytes());
            b[8..16].copy_from_slice(&ts.to_le_bytes());
            b
        };
        std::fs::write(&t, b"head").unwrap();
        let mut w = Records { f: std::fs::OpenOptions::new().append(true).open(&t).unwrap(), at: 4, buf: vec![], lost: NotWritten::default() };
        w.put(&rec(1, 64));
        w.flush();
        assert_eq!((w.at, std::fs::metadata(&t).unwrap().len(), w.lost.records), (68, 68, 0));
        // 9,000 bytes of 100 records of 96 taken, then none
        for k in 0..100 {
            w.put(&rec(10 + k, 96));
        }
        w.f.write_all(&w.buf[..9000].to_vec()).unwrap();
        w.failed(9000, std::io::ErrorKind::StorageFull.into());
        let kept = (9000 - GAPS_ROOM) / 96;
        assert_eq!((w.at, std::fs::metadata(&t).unwrap().len()), (68 + 96 * kept as u64, 68 + 96 * kept as u64));
        assert_eq!((w.lost.records, w.lost.first, w.lost.last), (100 - kept as u64, 10 + kept as u64, 109));
        w.buf.clear();
        w.put(&rec(200, 96));
        assert_eq!((w.lost.records, w.lost.last, w.buf.len()), (101 - kept as u64, 200, 0));
        w.f = std::fs::File::open(&t).unwrap();
        w.lost = NotWritten::default();
        w.put(&rec(300, 96));
        w.flush();
        assert_eq!((w.lost.records, w.lost.why.is_some()), (1, true));
        std::fs::remove_file(&t).unwrap();
        let l = losses_record(&[Loss::default()], &BTreeMap::new(), &Reading { lost: w.lost, ..Default::default() }, 256 << 20, &[]);
        let why = incomplete_because(&l, &json!({"bytes_not_read": 7, "error": "no room"}));
        assert!(why[0].starts_with("1 record(s) not written to syscalls.bin: ") && why[1].starts_with("7 byte(s)") && why[2].contains("no room"), "{why:?}");
        assert!(loss_box(&l, &why).contains("1. -o on a disk with room"));
    }

    #[test]
    fn the_source_check_says_what_is_traced_and_why_not() {
        let all = Layouts { uring: Ok(json!({})), faults: Ok(json!({})), aio: Ok(json!({})), paio: Ok(json!({"libraries": ["/lib/libc.so.6"]})) };
        assert_eq!(usable_text("root", &all), "loaded and verified as root, kernel BTF, io_uring's requests, faults on mappings, libaio's completions, POSIX AIO (/lib/libc.so.6)");
        let some = Layouts { faults: Err("no trampolines".into()), aio: Err("aio_prep_rw inlined".into()), paio: Err("no C library".into()), ..all };
        assert_eq!(
            usable_text("cap_bpf", &some),
            "loaded and verified as cap_bpf, kernel BTF, io_uring's requests; faults on mappings not traced: no trampolines; libaio's completions not traced: aio_prep_rw inlined; POSIX AIO not traced: no C library"
        );
    }

    /// POSIX AIO's probes (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"): this program's C library
    /// (glibc 2.34 and on: AIO in libc.so.6) defines every function, each at a file offset with
    /// its `*64` alias at the same one, and `lio_listio` at two (its version before glibc 2.4,
    /// kept for old programs, a function of its own); a file that is no ELF, cut short, or
    /// without the functions is refused, said why.
    #[test]
    fn the_c_library_s_posix_aio_functions_are_found() {
        let l = paio_layout().unwrap();
        let lib = l["libraries"][0].as_str().unwrap().to_string();
        assert!(lib.starts_with('/') && lib.rsplit('/').next().unwrap().starts_with("libc.so"), "{l}");
        assert_eq!(std::fs::canonicalize(&lib).unwrap().to_str().unwrap(), lib);
        let probes = l["probes"].as_array().unwrap();
        let names: Vec<&str> = probes.iter().map(|p| p["function"].as_str().unwrap()).collect();
        assert_eq!(names, PAIO_FUNCTIONS, "{l}");
        let bytes = std::fs::read(&lib).unwrap();
        for p in probes {
            let offs = p["offsets"].as_array().unwrap();
            assert!(!offs.is_empty() && p["library"] == lib.as_str(), "{p}");
            for o in offs {
                // a function's first bytes: endbr64 on x86_64 (CET), a bti or a stp on aarch64
                let o = o.as_u64().unwrap() as usize;
                assert!(o > 0 && o + 4 < bytes.len(), "{p}");
            }
        }
        let lio = &probes[PAIO_LIO_LISTIO as usize];
        assert_eq!(lio["offsets"].as_array().unwrap().len(), 2, "{lio}");
        // the aliases add no address
        let f = elf_functions(&bytes, &["aio_read", "aio_read64"]).unwrap();
        assert_eq!(f["aio_read"], f["aio_read64"]);

        // refusals
        assert!(elf_functions(b"not an elf at all, no", &["aio_read"]).unwrap_err().contains("not an ELF"));
        assert!(elf_functions(&bytes[..200], &["aio_read"]).unwrap_err().contains("cut short"));
        let me = std::fs::read("/proc/self/exe").unwrap();
        assert!(elf_functions(&me, &["aio_read"]).unwrap().get("aio_read").is_none());
        let t = std::env::temp_dir().join(format!("aeiou-paio-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&t);
        std::fs::write(&t, &me).unwrap();
        let e = paio_layout_of(&[t.clone()]).unwrap_err();
        assert!(e.contains("defines no aio_read") && e.contains(t.to_str().unwrap()), "{e}");
        // where libc.so.6 lacks them (glibc before 2.34), librt.so.1 beside it: each function
        // from the first that defines it, and only those libraries listed
        let two = paio_layout_of(&[t.clone(), std::path::PathBuf::from(&lib)]).unwrap();
        assert_eq!(two["libraries"], json!([lib]), "{two}");
        let _ = std::fs::remove_file(&t);
        assert!(paio_layout_of(&[]).unwrap_err().contains("no C library"));
        assert!(paio_layout_of(&["/nonexistent/libc.so.6".into()]).unwrap_err().contains("/nonexistent/libc.so.6"));
    }

    #[test]
    fn the_kernel_btf_has_libaio_s_layout_and_another_kernel_is_said_why() {
        let raw = std::fs::read("/sys/kernel/btf/vmlinux").unwrap();
        let btf = Btf::parse(&raw).unwrap();
        // this box's kernel (6.18): aio_complete, aio_prep_rw, and aio_fsync functions of their own
        assert_eq!(btf.function_params("aio_complete").unwrap(), ["iocb"]);
        assert_eq!(btf.function_params("aio_prep_rw").unwrap(), ["req", "iocb", "rw_type"]);
        let mut c = Config::default();
        let l = aio_layout(&btf, &mut c).unwrap();
        assert_eq!(l, json!({"complete": "aio_complete", "fsync": true}));
        let pairs = |v: &[(&str, &str)]| v.iter().map(|(p, f)| (p.to_string(), f.to_string())).collect::<Vec<_>>();
        assert_eq!(aio_programs(&l), pairs(&[("aio_prep_rw", "aio_prep_rw"), ("aio_fsync", "aio_fsync"), ("aio_complete", "aio_complete"), ("aio_complete_nested", "aio_complete")]));
        assert_eq!(c.aio, 1);
        assert!(c.ki_ctx_off > 0 && c.ki_res_off > 0 && c.ki_ctx_off != c.ki_res_off && c.ctx_user_id_off > 0, "{c:?}");
        let changed = |f: &dyn Fn(&mut Btf)| {
            let mut b = Btf::parse(&raw).unwrap();
            f(&mut b);
            let mut c = Config::default();
            let r = aio_layout(&b, &mut c);
            (r, c.aio)
        };
        let func = |b: &mut Btf, from: &str, to: &str| b.types.iter_mut().find(|t| t.1 == 12 && t.0 == from).unwrap().0 = to.into();
        // aio_complete and aio_fsync inlined: the reads' and writes' completions alone
        let (r, on) = changed(&|b| {
            func(b, "aio_complete", "x");
            func(b, "aio_fsync", "z");
        });
        let l = r.unwrap();
        assert_eq!((&l, on), (&json!({"complete": "aio_complete_rw", "fsync": false}), 1));
        assert_eq!(aio_programs(&l), pairs(&[("aio_prep_rw", "aio_prep_rw"), ("aio_complete_rw", "aio_complete_rw"), ("aio_complete_rw_nested", "aio_complete_rw")]));
        let (r, on) = changed(&|b| {
            func(b, "aio_complete", "x");
            func(b, "aio_complete_rw", "y");
        });
        assert!(r.unwrap_err().contains("neither aio_complete nor aio_complete_rw") && on == 0);
        let (r, on) = changed(&|b| func(b, "aio_prep_rw", "x"));
        assert!(r.unwrap_err().contains("no function aio_prep_rw") && on == 0);
        let (r, _) = changed(&|b| {
            let proto = b.types.iter().find(|t| t.1 == 12 && t.0 == "aio_prep_rw").unwrap().4 as usize;
            b.types[proto].3[0].0 = "kiocb".into();
        });
        assert!(r.unwrap_err().contains("aio_prep_rw's parameters are not those"));
        let (r, _) = changed(&|b| {
            func(b, "aio_complete", "x");
            let proto = b.types.iter().find(|t| t.1 == 12 && t.0 == "aio_complete_rw").unwrap().4 as usize;
            b.types[proto].3[0].0 = "req".into();
        });
        assert!(r.unwrap_err().contains("not those the probes read"));
        // the request's own structure not first
        let (r, _) = changed(&|b| {
            let t = b.types.iter_mut().find(|t| t.1 == 4 && t.0 == "aio_kiocb").unwrap();
            t.3.iter_mut().find(|m| m.0.is_empty()).unwrap().2 = 64;
        });
        assert!(r.unwrap_err().contains("does not begin with its rw"));
        let (r, on) = changed(&|b| b.types.iter_mut().find(|t| t.1 == 4 && t.0 == "kioctx").unwrap().3.iter_mut().find(|m| m.0 == "user_id").unwrap().0 = "x".into());
        assert!(r.unwrap_err().contains("no kioctx.user_id") && on == 0);
    }

    #[test]
    fn a_kernel_whose_io_uring_differs_is_said_why_and_not_traced() {
        let raw = std::fs::read("/sys/kernel/btf/vmlinux").unwrap();
        // the kernel's BTF with one thing changed, as another kernel would have it
        let changed = |f: &dyn Fn(&mut Btf)| {
            let mut b = Btf::parse(&raw).unwrap();
            f(&mut b);
            uring_layout(&b, &mut Config::default()).unwrap_err()
        };
        let rename = |b: &mut Btf, kind: u32, from: &str, to: &str| {
            let t = b.types.iter_mut().find(|t| t.1 == kind && t.0 == from).unwrap();
            t.0 = to.into();
        };
        let member = |b: &mut Btf, s: &str, from: &str, to: &str| {
            let t = b.types.iter_mut().find(|t| t.1 == 4 && t.0 == s).unwrap();
            t.3.iter_mut().find(|m| m.0 == from).unwrap().0 = to.into();
        };
        assert!(changed(&|b| rename(b, 8, "btf_trace_io_uring_submit_req", "x")).contains("no io_uring tracepoints"));
        assert!(changed(&|b| rename(b, 8, "btf_trace_io_uring_complete", "x")).contains("no tracepoint io_uring_complete"));
        // the request passed as no struct io_kiocb
        assert!(changed(&|b| rename(b, 4, "io_kiocb", "x")).contains("passes no struct io_kiocb"));
        assert!(changed(&|b| member(b, "io_kiocb", "opcode", "x")).contains("no io_kiocb.opcode"));
        assert!(changed(&|b| rename(b, 4, "io_statx", "x")).contains("no struct io_statx"));
        // a tracepoint's prototype changed: its parameters, after `void *__data`
        let proto = |b: &Btf, tp: &str| {
            let skip = |mut t: usize| {
                while let Some((_, 8..=11 | 18, _, _, next)) = b.types.get(t) {
                    t = *next as usize;
                }
                t
            };
            let td = b.types.iter().position(|t| t.1 == 8 && t.0 == format!("btf_trace_{tp}")).unwrap();
            skip(b.types[skip(b.types[td].4 as usize)].4 as usize)
        };
        // the request third, or io_uring_complete passing two arguments
        assert!(changed(&|b| {
            let p = proto(b, "io_uring_submit_req");
            let extra = b.types[p].3[0].clone();
            b.types[p].3.insert(1, extra.clone());
            b.types[p].3.insert(1, extra);
        })
        .contains("not of a form the probes read"));
        assert!(changed(&|b| {
            let p = proto(b, "io_uring_complete");
            b.types[p].3.truncate(3);
        })
        .contains("not of a form the probes read"));
        // its third argument no cqe, and no fields after it
        assert!(changed(&|b| {
            let p = proto(b, "io_uring_complete");
            let ring = b.types[p].3[1].clone();
            b.types[p].3[3] = ring;
        })
        .contains("io_uring_complete is not of a form the probes read"));
        assert!(changed(&|b| {
            let t = b.types.iter_mut().find(|t| t.1 == 4 && t.0 == "io_rw").unwrap();
            t.4 = 100;
        })
        .contains("larger than the 64 bytes"));
        // the operation's structure not first in the request
        assert!(changed(&|b| {
            let t = b.types.iter_mut().find(|t| t.1 == 4 && t.0 == "io_kiocb").unwrap();
            let m = t.3.iter_mut().find(|m| m.0.is_empty()).unwrap();
            m.2 = 64;
        })
        .contains("does not begin with the operation's structure"));
    }

    #[test]
    fn the_kernel_btf_has_the_faults_layout_and_another_kernel_is_said_why() {
        let raw = std::fs::read("/sys/kernel/btf/vmlinux").unwrap();
        let btf = Btf::parse(&raw).unwrap();
        assert_eq!(btf.function_params("handle_mm_fault").unwrap(), ["vma", "address", "flags", "regs"]);
        assert!(btf.function_params("no_such_function").is_none());
        assert_eq!(btf.enum_value("VM_FAULT_MAJOR"), Some(4));
        assert_eq!(btf.enum_value("FAULT_FLAG_USER"), Some(64));
        assert!(btf.enum_value("NO_SUCH_CONSTANT").is_none());
        let mut c = Config::default();
        let l = fault_layout(&btf, &mut c).unwrap();
        assert_eq!(c.faults, 1);
        assert_eq!((l["page"].as_u64(), l["flag_write"].as_u64(), l["retry"].as_u64()), (Some(page_size()), Some(1), Some(0x400)));
        // OOM, SIGBUS, HWPOISON, HWPOISON_LARGE, SIGSEGV
        assert_eq!(l["error"], 0x73);
        assert!(c.vma_file_off > c.vma_start_off && c.vma_pgoff_off > 0 && c.vma_flags_off > 0 && c.file_inode_off > 0 && c.inode_sb_off > 0, "{c:?}");
        // the other kernel's: no function, other parameters, a field gone, a constant gone
        let changed = |f: &dyn Fn(&mut Btf)| {
            let mut b = Btf::parse(&raw).unwrap();
            f(&mut b);
            let mut c = Config::default();
            let e = fault_layout(&b, &mut c).unwrap_err();
            assert_eq!(c.faults, 0);
            e
        };
        let func = |b: &mut Btf, to: &str| b.types.iter_mut().find(|t| t.1 == 12 && t.0 == "handle_mm_fault").unwrap().0 = to.into();
        assert!(changed(&|b| func(b, "x")).contains("no function handle_mm_fault"));
        assert!(changed(&|b| {
            let proto = b.types.iter().find(|t| t.1 == 12 && t.0 == "handle_mm_fault").unwrap().4 as usize;
            b.types[proto].3[0].0 = "area".into();
        })
        .contains("not those the probes read"));
        assert!(changed(&|b| b.types.iter_mut().find(|t| t.1 == 4 && t.0 == "vm_area_struct").unwrap().3.iter_mut().find(|m| m.0 == "vm_pgoff").unwrap().0 = "x".into()).contains("no vm_area_struct.vm_pgoff"));
        assert!(changed(&|b| b.types.iter_mut().filter(|t| t.1 == 6).flat_map(|t| t.3.iter_mut()).find(|m| m.0 == "VM_FAULT_RETRY").unwrap().0 = "x".into()).contains("no VM_FAULT_RETRY"));
        let none = Btf { types: vec![(String::new(), 0, false, Vec::new(), 0)] };
        assert!(fault_layout(&none, &mut Config::default()).unwrap_err().contains("no function handle_mm_fault"));
    }

    #[test]
    fn the_kernel_btf_has_io_uring_s_layout() {
        let p = "/sys/kernel/btf/vmlinux";
        let btf = Btf::parse(&std::fs::read(p).unwrap()).unwrap();
        // this box's kernel (6.18): the request alone, and the posted cqe
        assert_eq!(btf.tracepoint_args("io_uring_submit_req").unwrap(), vec!["io_kiocb"]);
        assert_eq!(btf.tracepoint_args("io_uring_complete").unwrap(), vec!["io_ring_ctx", "", "io_uring_cqe"]);
        assert!(btf.tracepoint_args("no_such_tracepoint").is_none());
        let mut c = Config::default();
        let l = uring_layout(&btf, &mut c).unwrap();
        assert_eq!((c.uring, c.sqe_req_arg, c.cqe_struct), (1, 0, 1));
        assert_eq!(uring_programs(&c), ["io_uring_submit_req", "io_uring_complete", "uring_calls", "io_uring_cqe_overflow"]);
        let old = Config { sqe_req_arg: 1, cqe_struct: 0, cqe_overflow: 0, ..c };
        assert_eq!(uring_programs(&old), ["io_uring_submit_req_after_ring", "io_uring_complete_fields", "uring_calls"]);
        assert!(uring_programs(&old).iter().all(|p| URING_PROGRAMS.contains(p)));
        assert_eq!(tracepoint_of("io_uring_complete_fields"), "io_uring_complete");
        assert!(c.req_opcode_off >= CMD_SIZE as u32 && c.req_fd_off > c.req_user_data_off && c.req_ctx_off > 0, "{c:?}");
        assert!(c.task_files_off > 0 && c.fdt_fd_off > 0 && c.file_private_off > 0);
        assert_eq!(l["rw"]["pos"], 8);
        assert_eq!((&l["statx"]["dfd"], c.statx_filename_off), (&json!(8), 24));
        assert!(l["rw"]["len"].as_u64().unwrap() < CMD_SIZE as u64 && l["open"]["flags"].as_u64().unwrap() < CMD_SIZE as u64);
        // the probes' only kernel types: a kernel without io_uring is said so, the capture goes on
        let b = Btf { types: vec![(String::new(), 0, false, Vec::new(), 0)] };
        assert!(uring_layout(&b, &mut Config::default()).unwrap_err().contains("no io_uring tracepoints"));
    }
}

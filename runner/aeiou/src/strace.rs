//! `aeiou-trace`: an `strace` of a real application read as its calls (`DESIGN_REVIEW.md` §3.42,
//! §3.89; `builder/REFERENCE.md` §7). The calls on paths under the roots are the workload: the
//! metrics count them (`metrics::TraceMetrics`, the definitions of `runner/REFERENCE.md` §10)
//! and the exporter writes them as the runner's trace file (`export.rs`). Ported from the
//! Python implementation (`builder/aeiou/trace.py` until 2026-10-29), whose behavior the golden
//! corpus under `tests/strace/` keeps.
//!
//! What differs from the dry-run side, because a trace is not an abstract:
//! - **Which calls count.** Only calls on paths under a root (the `-yy` annotation of the
//!   descriptor, or the path argument), less those an `--exclude` glob matches.
//! - **Order.** Calls are taken in the order they returned (the trace's line order).
//! - **Instance.** The whole trace is one instance unless `--instance-root PID` names process
//!   trees; reuse is taken per instance.
//! - **Sequential context.** A thread (a tid of the trace).
//! - **Offsets** of `read` and `write` come from the descriptor's tracked position (`open`,
//!   `lseek`, and the bytes each call moved); `pread`/`pwrite` carry their own.
//! - **Fan-out and depth** only where the trace shows them: the requests of one `io_submit`
//!   are a fan-out, consecutive `io_submit`s of a thread with no other counted call between
//!   and at most `--chain-gap-us` of think time a chain.
//!
//! Descriptor tables follow `clone` when the trace has it (`-e trace=…,%process`); otherwise a
//! thread that uses a descriptor it never opened joins the table of the one that did (the
//! `-yy` path decides which). Not visible to `strace`, so not counted: `io_uring` submissions
//! (an eBPF capture's `aeiou_uring_sqe` and `aeiou_uring_cqe` records are, as the calls they
//! do; DESIGN_REVIEW.md §3.98) and page faults on a mapping. The trace is read once, in a stream; the state is per
//! descriptor, per thread, and per path under the roots, never per call.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::BufRead;
use std::rc::{Rc, Weak};

use anyhow::{anyhow, Result};
use serde_json::{json, Value};

use crate::export::{under, Exporter};
use crate::metrics::{Opts as MetricsOpts, TraceMetrics};

pub const R: usize = 0;
pub const W: usize = 1;
pub const KINDS: [&str; 2] = ["read", "write"];
pub const METRICS_FORMAT: u64 = 2;
/// The version of the capture's trace format this reader knows (DESIGN_REVIEW.md §3.98): strace's
/// text with the `aeiou_` records, given by the header line an eBPF capture begins with.
pub const TRACE_FORMAT: u64 = 1;
const UNFINISHED: &str = "<unfinished ...>";
/// The note of the events an eBPF capture lost (its `--- aeiou: N event(s) lost` lines): the
/// numbers come from an incomplete trace.
pub const EVENTS_LOST: &str = "events_lost";
/// The note of a document made of a capture that says itself incomplete: why, as its record or
/// its `requests.jsonl` says.
pub const CAPTURE_INCOMPLETE: &str = "capture_incomplete";
/// The note of a trace whose faults may miss first touches: its capture's fault-around check
/// was waived, so the kernel mapped pages ahead of a fault and their touches did not fault.
pub const FIRST_TOUCH_UNSEEN: &str = "faults_first_touch_unseen";

/// The notes of what the capture's line keeps out of a trace and this one prints (brief item 62,
/// `DESIGN_REVIEW.md` §3.97): `execve`'s arguments and environment (`-v` without
/// `-e verbose=!execve,execveat`), and a call's bytes (without `-s 0`), either of which can hold
/// the owner's secrets. Counted by call; nothing read uses them.
pub const ARGUMENTS_PRINTED: &str = "execve_arguments_printed";
pub const DATA_PRINTED: &str = "buffer_contents_printed";
/// The calls whose bytes strace prints as a string.
const DATA_CALLS: [&str; 16] = ["read", "write", "pread64", "pwrite64", "readv", "writev", "preadv", "pwritev", "preadv2", "pwritev2", "sendto", "recvfrom", "sendmsg", "recvmsg", "sendmmsg", "recvmmsg"];
/// Why a trace that prints them is not to be sent (`trace_may_hold_secrets`).
pub const SECRETS: &str = "this trace prints execve's arguments and environment, or the bytes calls read and wrote, where a password, a token, or a key can be: keep it to yourself and send its digest, or trace again with aeiou-trace capture or the man page's line (-e verbose=!execve,execveat -s 0)";
const UNDER_CACHE: usize = 1 << 20;

/// The note of the names under a root that hold a secret of a URL's (a download named after a
/// presigned one, `x.tar?Signature=...`, which opens the object until it expires), each written with
/// `REDACTED-N` in its place, `N` the name's, so no two become one (RC13).
pub const NAMES_REDACTED: &str = "names_redacted";

/// Whether `name` can be a URL's with a query, the `?` of it as it is, escaped, or wget's `@`.
fn has_query(name: &str) -> bool {
    name.bytes().any(|c| b"?%@".contains(&c))
}

/// Whether `name` has a secret's place written as `redacted` does.
pub fn is_redacted(name: &str) -> bool {
    name.match_indices("REDACTED-").any(|(i, _)| ["=", "%3D", "%3d", "%253D", "%253d"].iter().any(|e| name[..i].ends_with(e)))
}

/// `name`, one part of a path, with the value of each parameter that signs a URL as a NUL, which no name
/// holds; `None` where there is none, or where it was written so already.
fn secret_in(name: &str) -> Option<String> {
    if !has_query(name) || is_redacted(name) {
        return None;
    }
    let mut out = Vec::with_capacity(name.len());
    aeiou_interpose::secret::file_name(name.as_bytes(), b"\0", &mut |p| out.extend_from_slice(p));
    out.contains(&0).then(|| String::from_utf8_lossy(&out).into_owned())
}

/// `rel`, a path, without the secrets its names hold; `seen`, those names and their numbers.
fn redacted(rel: &str, seen: &mut HashMap<String, usize>) -> String {
    if !has_query(rel) {
        return rel.to_string();
    }
    let part = |p: &str| match secret_in(p) {
        Some(s) => {
            let n = seen.len() + 1;
            s.replace('\0', &format!("REDACTED-{}", seen.entry(p.to_string()).or_insert(n)))
        }
        None => p.to_string(),
    };
    rel.split('/').map(part).collect::<Vec<_>>().join("/")
}

/// Whether the trace at `path` names a file with such a secret, under a root or not.
pub fn names_a_secret(path: &std::path::Path) -> Result<bool> {
    let mut found = false;
    let r = for_each_line(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?), |line| {
        found = has_query(line) && line.split(['"', '<', '>']).any(|t| has_query(t) && unescape(t).split('/').any(|p| secret_in(p).is_some()));
        if found { Err(anyhow!("found")) } else { Ok(()) }
    });
    if found { Ok(true) } else { r.map(|()| false) }
}

/// What the metrics and the exporter are told about a trace.
#[derive(Debug, Clone, Default)]
pub struct Opts {
    pub roots: Vec<String>,
    pub exclude: Vec<String>,
    pub cwd: Option<String>,
    pub instance_roots: Vec<i64>,
    pub chain_gap_us: Option<f64>,
    pub block: Option<u64>,
    /// The links each node's capture tells of (`links`), by its rank, 0 of one capture.
    pub links: Vec<(i64, Vec<Link>)>,
}

/// The note of the roots no path of the trace is under: one mistyped beside a right one left its part
/// of the workload out with no word (RC5 review).
pub const ROOTS_UNMET: &str = "roots_with_no_path";

/// The notes of the opens a symbolic link leads out of the roots, by their name, or into one: strace
/// prints a descriptor's path as the kernel has it and a call's as the application wrote it, so of
/// a root reached by a link half the calls are under neither spelling given (RC6). The third is of
/// those a link inside a root leads elsewhere in it, one file under two names; the last, of the
/// second and third, those that may write, whose files' removals may go by the other name.
pub const LINKED_OUT: &str = "opens_linked_out_of_root";
pub const LINKED_IN: &str = "opens_linked_into_root";
pub const LINKED_WITHIN: &str = "opens_linked_within_root";
pub const LINKED_WRITES: &str = "opens_linked_to_write";
/// Those of a working directory entered by a link's name (`Tracer::stands_at`, RC13): the changes
/// of directory that led out of a root, and the names calls gave that go by such a link's name.
pub const LINKED_CWD: &str = "directories_linked_out_of_root";
pub const LINKED_NAMES: &str = "names_through_a_link";
/// Of those, the renamed and the removed that are under a root by the directory's own name alone: what was
/// there before the trace may be what such a call took, so no name is surely the trace's (`export.rs`).
pub const LINKED_TAKES: &str = "renames_and_removals_through_a_link";
/// And those under a root by the link's name too, which an export has by that: the names they may
/// have taken are in doubt (`Exporter::doubt_names`).
pub const LINKED_KEPT: &str = "renames_and_removals_by_a_link_s_name";
/// The first of the names, in the key itself.
const LINKED_FIRST: &str = "first_name_through_a_link:";

/// What the tools print of those notes, or nothing.
pub fn linked(prog: &str, notes: &Value) -> String {
    let n = |k: &str| notes.get(k).and_then(Value::as_u64).unwrap_or(0);
    let (out, into, within, cwd, names, takes) = (n(LINKED_OUT), n(LINKED_IN), n(LINKED_WITHIN), n(LINKED_CWD), n(LINKED_NAMES), n(LINKED_TAKES));
    if out + into + within + cwd + names == 0 {
        return String::new();
    }
    let first = notes.as_object().into_iter().flatten().find_map(|(k, _)| k.strip_prefix(LINKED_FIRST)).unwrap_or_default().escape_debug().to_string();
    let given = format!("that calls gave (mkdir, rename, unlink; `{first}` the first) go, or may go, by a link's name, not the directory's own, and those calls are left out, or counted under the link's name{}", if takes > 0 { format!("; {takes} of those left out renamed or removed something, which may have been yours, so --clean-namespaces removes nothing a replay of this trace left") } else { String::new() });
    let what: Vec<String> = [(out, "by a name under --root led outside it, and the calls on their descriptors are left out"), (into, "by a name outside --root led under it, and the calls by such names (stat, mkdir, rename, unlink) are left out"), (within, "by a name under --root led to another under it, and the calls by such names (stat, rename, unlink) are counted under them, not under the file's")]
        .map(|(n, w)| (n, "open(s)", w))
        .into_iter()
        .chain([
            (cwd, "change(s) of directory", "by a name that leads to --root led outside it, and the calls by relative names after are left out"),
            (names, "name(s)", given.as_str()),
        ])
        .filter(|(n, ..)| *n > 0)
        .map(|(n, of, w)| format!("{n} {of} {w}"))
        .collect();
    let enter = if cwd + names > 0 { "; or have the script enter the directory by its own name (cd \"$(readlink -f DIR)\")" } else { "" };
    format!("{prog}: WARNING: through a symbolic link, {}; if the application reaches --root itself through a link, capture it with --root by the name the application uses, and read the capture's directory, whose capture.json says where it leads{enter}\n", what.join("; "))
}

/// A symbolic link a capture's record tells of: `from`, a directory's name through it, and `to`,
/// the kernel's, which has no link in it.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    from: String,
    to: String,
}

fn is_under(path: &str, base: &str) -> bool {
    path.strip_prefix(base).is_some_and(|r| r.is_empty() || base.ends_with('/') || r.starts_with('/'))
}

/// The links the capture whose record is `rec` tells of: each root's name as it was given, and
/// the working directory's as its shell had it. The record alone says so: a link looked up now, or
/// here, may lead elsewhere.
pub fn links(rec: &Value) -> Vec<Link> {
    let mut out: Vec<Link> = vec![];
    let mut add = |from: String, to: &str| {
        if from != to && from.starts_with('/') && to.starts_with('/') && !out.iter().any(|l| l.from == from) {
            out.push(Link { from, to: to.to_string() });
        }
    };
    let dirs: Vec<&str> = [&rec["command"]["cwd"], &rec["command"]["pwd"]].into_iter().filter_map(Value::as_str).collect();
    for r in rec["roots"].as_array().into_iter().flatten() {
        let (Some(path), Some(real)) = (r["path"].as_str(), r["resolved"].as_str()) else { continue };
        add(normpath(path), real);
        for d in &dirs {
            add(normpath(&join(d, path)), real);
        }
    }
    if let [cwd, pwd] = dirs[..] {
        add(normpath(pwd), cwd);
    }
    // the longest name first: a root below a directory reached by another link
    out.sort_by_key(|l| std::cmp::Reverse(l.from.len()));
    out
}

/// `path`, whole and normalized, as the kernel names it: every link it goes through undone. A
/// name after one may go through another, as many as the kernel follows.
fn real(path: &str, links: &[Link]) -> String {
    let mut p = path.to_string();
    for _ in 0..40 {
        let Some(l) = links.iter().find(|l| is_under(&p, &l.from)) else { break };
        p = normpath(&format!("{}/{}", l.to, &p[l.from.len()..]));
    }
    p
}

/// The lines read, and those of them that parsed as a finished call strace printed: what the
/// tool says when nothing was counted (the wrong root, or not an strace).
#[derive(Debug, Clone, Copy, Default)]
pub struct Seen {
    pub lines: u64,
    pub calls: u64,
}

// ---------------------------------------------------------------- text

/// Whether `strace` cut the array `arg` short (`[..., ...]`): it prints only the first 32
/// elements of an array unless `-v` is given.
pub fn truncated(arg: &str) -> bool {
    arg.trim_end().ends_with("...]")
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Whether a `clone`/`clone3` (whose argument text is `args`) shares with its child what `flag`
/// names, the descriptor table (`CLONE_FILES`) or the working directory (`CLONE_FS`): the flag
/// in its `flags=` (`fork` and `vfork` copy both).
pub fn shares(name: &str, args: &str, flag: &str) -> bool {
    if name != "clone" && name != "clone3" {
        return false;
    }
    let b = args.as_bytes();
    let mut from = 0;
    while let Some(i) = args[from..].find("flags=").map(|i| i + from) {
        from = i + 1;
        if i > 0 && is_word(b[i - 1]) {
            continue;
        }
        let seg_start = i + 6;
        let seg_end = args[seg_start..].find([',', '}']).map_or(args.len(), |j| seg_start + j);
        let seg = &args[seg_start..seg_end];
        let mut k = 0;
        while let Some(j) = seg[k..].find(flag).map(|j| j + k) {
            let (s, e) = (seg_start + j, seg_start + j + flag.len());
            let before = s == 0 || !is_word(b[s - 1]);
            let after = e >= b.len() || !is_word(b[e]);
            if before && after {
                return true;
            }
            k = j + 1;
        }
    }
    false
}

/// The top-level arguments of a call: commas inside strings, brackets, and the `<path>`
/// annotation of a descriptor do not split.
pub fn split_args(s: &str) -> Vec<String> {
    let b = s.as_bytes();
    let mut path = false;
    let (mut out, mut depth, mut angle, mut quote, mut start, mut i) = (Vec::new(), 0i64, 0i64, false, 0usize, 0usize);
    let n = b.len();
    while i < n {
        let c = b[i];
        if quote {
            if c == b'\\' {
                i += 1;
            } else if c == b'"' {
                quote = false;
            }
        } else if angle > 0 {
            if c == b'<' {
                angle += 1;
            } else if c == b'>' && (path || b[i - 1] != b'-') {
                angle -= 1;
            }
        } else if c == b'"' {
            quote = true;
        } else if c == b'<' && i > start && (b[i - 1].is_ascii_digit() || b[i - 1] == b'D') {
            // a connected socket's has an arrow (`TCP:[a->b]`), which no path has: `<` and `>` of
            // a name are printed as octal, and a name may end in `-` (RC5)
            (angle, path) = (1, b.get(i + 1) == Some(&b'/'));
        } else if matches!(c, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(c, b')' | b']' | b'}') {
            depth -= 1;
        } else if c == b',' && depth == 0 {
            out.push(s[start..i].trim().to_string());
            start = i + 1;
        }
        i += 1;
    }
    let tail = s.get(start..).unwrap_or("").trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// `3</path>` → `(Some(3), Some("/path"))`, `3</path>(deleted)` the same; `AT_FDCWD</cwd>` →
/// `(None, Some("/cwd"))`; a
/// descriptor without an annotation → `(fd, None)`; anything else `(None, None)`.
pub fn fd_arg(tok: &str) -> (Option<i64>, Option<String>) {
    let (num, rest) = if let Some(r) = tok.strip_prefix("AT_FDCWD") {
        (None, r)
    } else {
        let digits = tok.strip_prefix('-').unwrap_or(tok);
        let end = digits.bytes().position(|c| !c.is_ascii_digit()).unwrap_or(digits.len());
        if end == 0 {
            return (None, None);
        }
        let len = tok.len() - digits.len() + end;
        match tok[..len].parse::<i64>() {
            Ok(v) => (Some(v), &tok[len..]),
            Err(_) => return (None, None),
        }
    };
    if rest.is_empty() {
        return (num, None);
    }
    // strace 6.8 prints an unlinked file's `(deleted)` after the brackets, older ones inside
    let rest = rest.strip_suffix("(deleted)").unwrap_or(rest);
    match rest.strip_prefix('<').and_then(|r| r.strip_suffix('>')) {
        Some(raw) => (num, Some(fd_path(raw))),
        None => (None, None),
    }
}

/// The path of a descriptor's `<...>` annotation, unescaped as a quoted string is: strace
/// prints it as one without the quotes, with `<` and `>` as octal so no raw angle bracket is
/// part of the path, and a `<char 1:3>` it appends to a device's is dropped.
pub fn fd_path(raw: &str) -> String {
    let mut raw = raw;
    if raw.ends_with('>') {
        if let Some(i) = raw.rfind('<') {
            raw = &raw[..i];
        }
    }
    let raw = raw.strip_suffix(" (deleted)").unwrap_or(raw);
    no_more_at_a_nul(unescape(raw))
}

/// A path as the kernel takes it: a NUL ends it (one is in no strace, but in a text it may be; RC5).
fn no_more_at_a_nul(mut p: String) -> String {
    p.truncate(p.find('\0').unwrap_or(p.len()));
    p
}

/// A quoted string argument, unescaped; `None` if `tok` is not one.
pub fn c_string(tok: &str) -> Option<String> {
    if !tok.starts_with('"') {
        return None;
    }
    let end = tok.rfind('"')?;
    if end == 0 {
        return None;
    }
    Some(unescape(&tok[1..end]))
}

/// A name's bytes as text: read as UTF-8, and a byte that is no part of any as `\xff`, so names
/// that differ only there stay apart (2026-12-30; Linux names are bytes, a trace file's text).
pub(crate) fn name_text(b: &[u8]) -> String {
    b.utf8_chunks().fold(String::with_capacity(b.len()), |mut s, c| {
        s += c.valid();
        c.invalid().iter().for_each(|b| s += &format!("\\x{b:02x}"));
        s
    })
}

/// Whether `name_text` had a byte to write so.
fn not_utf8(name: &str) -> bool {
    name.match_indices("\\x").any(|(i, _)| name.as_bytes().get(i + 2..i + 4).is_some_and(|h| h[0] >= b'8' && h.iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))))
}

/// strace's escapes (`\303\251`, `\n`, `\\`, `\"`, `\x41`) undone, the bytes read as UTF-8
/// (`name_text`); what cannot be undone is left as it was.
pub fn unescape(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let chars: Vec<char> = raw.chars().collect();
    let mut out: Vec<u8> = Vec::with_capacity(raw.len());
    let mut i = 0;
    let hex = |s: &[char]| -> Option<u32> {
        let t: String = s.iter().collect();
        if s.iter().all(|c| c.is_ascii_hexdigit()) { u32::from_str_radix(&t, 16).ok() } else { None }
    };
    while i < chars.len() {
        let c = chars[i];
        if c != '\\' {
            if (c as u32) > 0xFF {
                return raw.to_string();
            }
            out.push(c as u32 as u8);
            i += 1;
            continue;
        }
        let Some(&e) = chars.get(i + 1) else { return raw.to_string() };
        i += 2;
        let byte = |v: u32, out: &mut Vec<u8>| -> bool {
            if v > 0xFF {
                return false;
            }
            out.push(v as u8);
            true
        };
        match e {
            '\n' => {}
            '\\' => out.push(b'\\'),
            '\'' => out.push(b'\''),
            '"' => out.push(b'"'),
            'a' => out.push(7),
            'b' => out.push(8),
            'f' => out.push(12),
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            't' => out.push(b'\t'),
            'v' => out.push(11),
            '0'..='7' => {
                let mut v = e.to_digit(8).unwrap();
                let mut k = 0;
                while k < 2 && i < chars.len() && chars[i].is_digit(8) {
                    v = v * 8 + chars[i].to_digit(8).unwrap();
                    i += 1;
                    k += 1;
                }
                if !byte(v, &mut out) {
                    return raw.to_string();
                }
            }
            'x' | 'u' | 'U' => {
                let w = match e {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                if i + w > chars.len() {
                    return raw.to_string();
                }
                let Some(v) = hex(&chars[i..i + w]) else { return raw.to_string() };
                i += w;
                if !byte(v, &mut out) {
                    return raw.to_string();
                }
            }
            'N' => return raw.to_string(),
            other => {
                out.push(b'\\');
                if (other as u32) > 0xFF {
                    return raw.to_string();
                }
                out.push(other as u32 as u8);
            }
        }
    }
    name_text(&out)
}

/// `os.path.normpath` as Linux resolves names: a leading `//` is `/`.
pub fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".into();
    }
    let mut initial = if path.starts_with('/') { 1 } else { 0 };
    if path.starts_with("//") && !path.starts_with("///") {
        initial = 2;
    }
    let mut new: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".." || (initial == 0 && new.is_empty()) || new.last() == Some(&"..") {
            new.push(comp);
        } else if !new.is_empty() {
            new.pop();
        }
    }
    let mut p = new.join("/");
    if initial > 0 {
        p = format!("{}{}", "/".repeat(initial), p);
    }
    if p.is_empty() {
        p = ".".into();
    }
    if p.starts_with("//") {
        p.remove(0);
    }
    p
}

/// `os.path.join(base, path)` for one relative `path`.
pub fn join(base: &str, path: &str) -> String {
    if path.starts_with('/') || base.is_empty() {
        path.to_string()
    } else if base.ends_with('/') {
        format!("{base}{path}")
    } else {
        format!("{base}/{path}")
    }
}

/// `os.path.abspath`: `path` against the working directory, normalized.
pub fn abspath(path: &str) -> String {
    if path.starts_with('/') {
        return normpath(path);
    }
    let cwd = std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| "/".into());
    normpath(&join(&cwd, path))
}

/// `fnmatch.fnmatchcase`: `*` (crossing `/`), `?`, `[seq]`, `[!seq]`, over the whole name.
pub fn glob(name: &str, pat: &str) -> bool {
    fn class(p: &[char], at: usize, c: char) -> Option<(bool, usize)> {
        // returns (matched, index after the class), or None when `[` opens no class
        let mut i = at + 1;
        let neg = p.get(i) == Some(&'!');
        if neg {
            i += 1;
        }
        let start = i;
        let mut hit = false;
        while i < p.len() && (p[i] != ']' || i == start) {
            if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
                if p[i] <= c && c <= p[i + 2] {
                    hit = true;
                }
                i += 3;
            } else {
                if p[i] == c {
                    hit = true;
                }
                i += 1;
            }
        }
        if i >= p.len() {
            return None;
        }
        Some((hit != neg, i + 1))
    }
    fn go(n: &[char], p: &[char]) -> bool {
        let (mut ni, mut pi) = (0, 0);
        let mut star: Option<(usize, usize)> = None;
        while ni < n.len() {
            if pi < p.len() {
                match p[pi] {
                    '*' => {
                        star = Some((pi, ni));
                        pi += 1;
                        continue;
                    }
                    '?' => {
                        ni += 1;
                        pi += 1;
                        continue;
                    }
                    '[' => match class(p, pi, n[ni]) {
                        Some((true, next)) => {
                            ni += 1;
                            pi = next;
                            continue;
                        }
                        Some((false, _)) => {}
                        None => {
                            if n[ni] == '[' {
                                ni += 1;
                                pi += 1;
                                continue;
                            }
                        }
                    },
                    c if c == n[ni] => {
                        ni += 1;
                        pi += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            match star {
                Some((sp, sn)) => {
                    pi = sp + 1;
                    ni = sn + 1;
                    star = Some((sp, sn + 1));
                }
                None => return false,
            }
        }
        while pi < p.len() && p[pi] == '*' {
            pi += 1;
        }
        pi == p.len()
    }
    let n: Vec<char> = name.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    go(&n, &p)
}

fn seconds(ts: &str) -> f64 {
    if ts.contains(':') {
        let mut it = ts.split(':');
        let h: i64 = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
        let m: i64 = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
        let s: f64 = it.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
        return (h * 3600 + m * 60) as f64 + s;
    }
    ts.parse().unwrap_or(0.0)
}

/// Past the `<comm>` of a process's number at `b[k]`, as `strace -Y` prints it: to the first `>`
/// that `then` follows; `k` where there is none.
fn past_comm(b: &[u8], k: usize, then: impl Fn(u8) -> bool) -> usize {
    if b.get(k) != Some(&b'<') {
        return k;
    }
    (k + 1..b.len()).find(|&i| b[i] == b'>' && b.get(i + 1).is_some_and(|c| then(*c))).map_or(k, |i| i + 1)
}

/// A line's `[pid N] ` or `N `, its timestamp, and the rest (`_PREFIX` of the Python).
pub(crate) fn prefix(line: &str) -> (i64, Option<&str>, &str) {
    let s = line.trim_start();
    let b = s.as_bytes();
    let ws = |i: usize| -> usize { b[i..].iter().position(|c| !c.is_ascii_whitespace()).map_or(b.len(), |k| i + k) };
    let digits = |i: usize| -> usize { b[i..].iter().position(|c| !c.is_ascii_digit()).map_or(b.len(), |k| i + k) };
    let mut tid = 0;
    let mut at = 0;
    if let Some(r) = s.strip_prefix("[pid") {
        let i = s.len() - r.len();
        let j = ws(i);
        let n = digits(j);
        let k = past_comm(b, n, |c| c == b']');
        if j > i && n > j && b.get(k) == Some(&b']') {
            let l = ws(k + 1);
            if l > k + 1 {
                tid = s[j..n].parse().unwrap_or(0);
                at = l;
            }
        }
    } else {
        let n = digits(0);
        let k = past_comm(b, n, |c| c.is_ascii_whitespace());
        if n > 0 && k < b.len() && b[k].is_ascii_whitespace() {
            tid = s[..n].parse().unwrap_or(0);
            at = ws(k);
        }
    }
    // the timestamp: `\d+\.\d+` or `\d\d:\d\d:\d\d(\.\d+)?`, then whitespace
    let k = digits(at);
    let mut end = None;
    if k > at && b.get(k) == Some(&b'.') {
        let f = digits(k + 1);
        if f > k + 1 {
            end = Some(f);
        }
    }
    if end.is_none() && b.len() >= at + 8 && k == at + 2 && b[at + 2] == b':' {
        let ok = b[at + 3].is_ascii_digit() && b[at + 4].is_ascii_digit() && b[at + 5] == b':' && b[at + 6].is_ascii_digit() && b[at + 7].is_ascii_digit();
        if ok {
            let mut e = at + 8;
            if b.get(e) == Some(&b'.') {
                let f = digits(e + 1);
                if f > e + 1 {
                    e = f;
                }
            }
            end = Some(e);
        }
    }
    if let Some(e) = end {
        if e < b.len() && b[e].is_ascii_whitespace() {
            return (tid, Some(&s[at..e]), &s[ws(e)..]);
        }
    }
    (tid, None, &s[at..])
}

/// `<... NAME resumed> rest`.
fn resumed(body: &str) -> Option<(&str, &str)> {
    let r = body.strip_prefix("<... ")?;
    let k = r.bytes().position(|c| !is_word(c))?;
    if k == 0 {
        return None;
    }
    let rest = r[k..].strip_prefix(" resumed>")?;
    Some((&r[..k], rest.trim_start()))
}

/// Where a finished call's arguments end (its `)`) and its return value begins: the `)` after
/// its `(` followed by spaces and `= `. strace pads a short call's ` = ` out to column 40 (`-a`),
/// so `rmdir("d")  = 0` has two spaces. Of several, the one outside every string and descriptor's
/// `<...>` (a file may be named `a) = 3`), else the last.
fn ret_split(body: &str) -> Option<(usize, usize)> {
    let b = body.as_bytes();
    let from = body.find('(')? + 1;
    let mut ends = body[from..].match_indices("= ").filter_map(|(e, _)| {
        let e = from + e;
        let mut j = e;
        while j > from && b[j - 1] == b' ' {
            j -= 1;
        }
        (j < e && j > from && b[j - 1] == b')').then_some((j - 1, e + 2))
    });
    let first = ends.next()?;
    let Some(second) = ends.next() else { return Some(first) };
    let all: Vec<(usize, usize)> = [first, second].into_iter().chain(ends).collect();
    let (mut depth, mut angle, mut quote, mut i, mut path) = (0i64, 0i64, false, from, false);
    while i < b.len() {
        // as `split_args`
        match b[i] {
            b'\\' if quote => i += 1,
            b'"' if angle == 0 => quote = !quote,
            _ if quote => {}
            b'<' if angle > 0 => angle += 1,
            b'<' if b[i - 1].is_ascii_digit() || b[i - 1] == b'D' => (angle, path) = (1, b.get(i + 1) == Some(&b'/')),
            b'>' if angle > 0 && (path || b[i - 1] != b'-') => angle -= 1,
            _ if angle > 0 => {}
            b'(' | b'[' | b'{' => depth += 1,
            b')' if depth == 0 => return all.iter().find(|e| e.0 == i).or(all.last()).copied(),
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    all.last().copied()
}

/// The return value at the start of `s`: `-?\d+`, `0x[0-9a-f]+`, or `?`; with its length.
fn ret_token(s: &str) -> Option<(&str, usize)> {
    let b = s.as_bytes();
    if b.first() == Some(&b'?') {
        return Some(("?", 1));
    }
    if s.starts_with("0x") {
        let k = b[2..].iter().position(|c| !(c.is_ascii_digit() || (b'a'..=b'f').contains(c))).map_or(b.len(), |k| k + 2);
        if k > 2 {
            // `-?\d+` comes first in the alternation and matches the `0`
            return Some((&s[..1], 1));
        }
    }
    let neg = usize::from(b.first() == Some(&b'-'));
    let k = b[neg..].iter().position(|c| !c.is_ascii_digit()).map_or(b.len(), |k| k + neg);
    if k > neg {
        return Some((&s[..k], k));
    }
    None
}

pub(crate) fn int0(s: &str) -> Option<i64> {
    let (neg, t) = match s.strip_prefix('-') {
        Some(t) => (true, t),
        None => (false, s),
    };
    let v = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()?
    } else if let Some(o) = t.strip_prefix("0o") {
        i64::from_str_radix(o, 8).ok()?
    } else {
        if t.len() > 1 && t.starts_with('0') && !t.bytes().all(|c| c == b'0') {
            return None;
        }
        t.parse().ok()?
    };
    Some(if neg { -v } else { v })
}

/// The note for a line that prints what the capture's line keeps out (`ARGUMENTS_PRINTED`,
/// `DATA_PRINTED`): `args` from the call's `(`, or a resumed line's rest. A quoted argument
/// begins after `, ` or `iov_base=`, or a resumed line's rest; `-s 0` prints each as `""...`.
/// A `-yy` path escapes its quotes, and a socket address's `sun_path="` follows no `, `; an
/// IPv6 address strace decodes (a datagram's sender, a netlink listing's) is
/// `inet_pton(AF_INET6, "::1")` under `-s 0` too, and is not the call's bytes.
fn printed(name: &str, args: &str) -> Option<&'static str> {
    if name == "execve" || name == "execveat" {
        return args.contains("\", [").then_some(ARGUMENTS_PRINTED);
    }
    if !DATA_CALLS.contains(&name) {
        return None;
    }
    let quoted = |m: &str| {
        args.match_indices(m)
            .any(|(j, _)| args.as_bytes().get(j + m.len()) != Some(&b'"') && !args[..j].ends_with("inet_pton(AF_INET6"))
    };
    (quoted(", \"") || quoted("iov_base=\"") || (args.starts_with('"') && !args.starts_with("\"\""))).then_some(DATA_PRINTED)
}

fn digits_only(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

/// `iov_len=N` of every iovec.
fn iov_lens(s: &str) -> i64 {
    let mut total = 0;
    let mut from = 0;
    while let Some(i) = s[from..].find("iov_len=").map(|i| i + from) {
        let d = &s[i + 8..];
        let k = d.bytes().position(|c| !c.is_ascii_digit()).unwrap_or(d.len());
        if k > 0 {
            total += d[..k].parse::<i64>().unwrap_or(0);
        }
        from = i + 8;
    }
    total
}

/// One AIO request of an `io_submit`'s array.
#[derive(Debug, Clone)]
struct Iocb {
    data: String,
    op: String,
    fd: i64,
    path: Option<String>,
    nbytes: i64,
    offset: i64,
    /// `RWF_APPEND` among its `aio_rw_flags`.
    append: bool,
}

impl Iocb {
    /// `Some(true)` for a read, `Some(false)` for a write, `None` for any other request.
    fn reads(&self) -> Option<bool> {
        match self.op.as_str() {
            "PREAD" | "PREADV" => Some(true),
            "PWRITE" | "PWRITEV" => Some(false),
            _ => None,
        }
    }
}

fn word_at(s: &str, i: usize) -> &str {
    let k = s.as_bytes()[i..].iter().position(|c| !is_word(*c)).map_or(s.len(), |k| i + k);
    &s[i..k]
}

fn num_at(s: &str, i: usize, neg: bool) -> Option<(i64, usize)> {
    let b = s.as_bytes();
    let n = usize::from(neg && b.get(i) == Some(&b'-'));
    let k = b[i + n..].iter().position(|c| !c.is_ascii_digit()).map_or(b.len(), |k| i + n + k);
    if k == i + n {
        return None;
    }
    Some((s[i..k].parse().ok()?, k))
}

/// The requests of an `io_submit` array, each `{...}` read by its fields as strace prints
/// them: `aio_data`, `aio_rw_flags` if set, `aio_lio_opcode`, `aio_fildes` with its path, and
/// then by opcode nothing (the syncs, NOOP), `aio_buf` (POLL), `aio_buf`, `aio_nbytes`,
/// `aio_offset` (PREAD, PWRITE), or an iovec `aio_buf` and `aio_offset` (PREADV, PWRITEV);
/// a request strace did not print whole is left out.
fn iocbs(s: &str) -> Vec<Iocb> {
    let s = s.trim();
    let Some(inner) = s.strip_prefix('[') else { return Vec::new() };
    let inner = inner.strip_suffix(']').unwrap_or(inner);
    split_args(inner).iter().filter_map(|e| iocb(e)).collect()
}

fn iocb(e: &str) -> Option<Iocb> {
    let body = e.strip_prefix('{')?.strip_suffix('}')?;
    let (mut data, mut op, mut fd, mut path, mut nbytes, mut offset, mut iov, mut append) = (None, None, None, None, 0, 0, None, false);
    for f in split_args(body) {
        let (k, v) = f.split_once('=')?;
        match k {
            "aio_data" => data = Some(v.to_string()),
            "aio_lio_opcode" => op = Some(v.strip_prefix("IOCB_CMD_").unwrap_or(v).to_string()),
            "aio_fildes" => (fd, path) = fd_arg(v),
            "aio_rw_flags" => append = rwf_append(Some(v)),
            "aio_nbytes" => nbytes = v.parse().ok()?,
            "aio_offset" => offset = v.parse().ok()?,
            "aio_buf" if v.starts_with('[') => iov = Some(iov_lens(v)),
            _ => {}
        }
    }
    let (data, op, fd) = (data.filter(|d| !d.is_empty())?, op.filter(|o| !o.is_empty())?, fd?);
    Some(Iocb { data, op, fd, path, nbytes: iov.unwrap_or(nbytes), offset, append })
}

/// `{data=X, obj=Y, res=N` of every event an `io_getevents` returned.
fn events(s: &str) -> Vec<(String, i64)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(i) = s[from..].find("{data=").map(|i| i + from) {
        from = i + 1;
        let data = word_at(s, i + 6);
        if data.is_empty() {
            continue;
        }
        let at = i + 6 + data.len();
        let Some(r) = s[at..].strip_prefix(", obj=") else { continue };
        let o = s.len() - r.len();
        let obj = word_at(s, o);
        if obj.is_empty() {
            continue;
        }
        let Some(r2) = s[o + obj.len()..].strip_prefix(", res=") else { continue };
        let p = s.len() - r2.len();
        let Some((res, end)) = num_at(s, p, true) else { continue };
        out.push((data.to_string(), res));
        from = end;
    }
    out
}

// ---------------------------------------------------------------- the tracer

/// A name a file was reached by, as the kernel's directory entry is: every open made by it holds
/// it, so a rename (the file's own, or of a directory above it) moves them all, and strace's
/// `-yy` prints the new path from then on; an unlink, or a rename over it, leaves it to them.
#[derive(Debug)]
pub struct Name {
    path: Rc<str>,
    /// Its path before its last rename: what a call begun before the rename prints.
    was: Option<Rc<str>>,
    /// No longer in its directory: only the opens that hold it reach the file by it.
    gone: bool,
    /// The size of its file: one for every name a hard link gave the file.
    size: Size,
}

type NameRef = Rc<RefCell<Name>>;

/// A file's size where the trace made it known (created, truncated since), kept as its writes
/// extend it: an append's base.
type Size = Rc<Shown>;

#[derive(Debug, Default)]
struct Shown {
    size: Cell<Option<i64>>,
    /// The end of what the writes the trace has a line for wrote, and past it the ranges only a
    /// copy with none did (`copied`), by its call's name: a replay's file has nothing there.
    wrote: Cell<i64>,
    left: RefCell<Vec<(i64, i64, &'static str)>>,
}

impl Shown {
    fn get(&self) -> Option<i64> {
        self.size.get()
    }

    fn set(&self, size: Option<i64>) {
        if let Some(n) = size {
            self.wrote.set(self.wrote.get().min(n));
            self.cut(n, i64::MAX);
        }
        self.size.set(size);
    }

    fn cut(&self, from: i64, to: i64) {
        if !self.left.borrow().is_empty() {
            let left = self.left.take().into_iter().flat_map(|(a, b, c)| [(a, b.min(from), c), (a.max(to), b, c)]);
            self.left.replace(left.filter(|r| r.0 < r.1).collect());
        }
    }

    fn copied(&self, from: i64, to: i64, call: &'static str) {
        let from = from.max(self.wrote.get());
        if from >= to {
            return;
        }
        self.cut(from, to);
        let mut left = self.left.borrow_mut();
        match left.last_mut() {
            Some(r) if (r.1, r.2) == (from, call) => r.1 = to,
            _ => left.push((from, to, call)),
        }
    }
}

/// An asynchronous append of `len` bytes issued: where it goes, the end of a file whose size is
/// known, which the next one issued finds after it. `None` when the size is not known.
fn append_at(size: &Option<Size>, len: i64) -> Option<i64> {
    let s = size.as_ref()?;
    let end = s.get()?;
    s.set(Some(end + len.max(0)));
    Some(end)
}

/// Whether a request's flags say it appends, as `O_APPEND` does for every write of an open.
fn rwf_append(flags: Option<&str>) -> bool {
    flags.is_some_and(|f| f.split('|').any(|x| x.trim() == "RWF_APPEND"))
}

/// A write of `n` bytes at `off` done: the file of a known size reaches at least its end.
fn grown(size: &Option<Size>, off: i64, n: i64) {
    if let (Some(s), true) = (size, n > 0 && off >= 0) {
        s.wrote.set(s.wrote.get().max(off + n));
        s.cut(off, off + n);
        s.size.set(s.get().map(|e| e.max(off + n)));
    }
}

/// `path`, below `from`, as it is with `from` renamed `to`; `None` when it is not below it.
pub(crate) fn moved(path: &str, from: &str, to: &str) -> Option<String> {
    path.strip_prefix(from).filter(|r| r.is_empty() || r.starts_with('/')).map(|r| format!("{to}{r}"))
}

/// An open file description: descriptors made by `dup` and inherited over `fork` share it.
#[derive(Debug)]
pub struct File {
    /// `None` when the trace shows no path of it (no `-yy`, a directory not known).
    name: Option<NameRef>,
    pub pos: i64,
    pub append: bool,
    /// A directory stream being read: its `getdents` calls are one `readdir` op together.
    pub listed: bool,
    /// The exporter's open id, when this description was opened under the root.
    pub oid: Option<usize>,
    /// A descriptor the trace shows no open of: held from before it began.
    pub held: bool,
    /// An open under the root the export left out (`O_PATH`, `O_TMPFILE`, the root itself).
    pub unexported: bool,
    /// The file the open holds, for the metrics (`metrics::Metrics::file`): its calls reach it
    /// whatever happens to its name after.
    pub file: Option<u64>,
    /// Opened by a name outside the roots: a rename can still bring it under one.
    outside: bool,
    /// It was, so the export's synthesized open stands for an open at another position.
    came_in: bool,
    /// An append moved its position to an end the trace does not tell (`pos` is then by its bytes alone).
    adrift: bool,
    /// The path it was opened by, under a root: what its runs go by whatever its name does, as
    /// a dry run's and an exported file's do.
    opened: Option<Rc<str>>,
}

/// The path the runs on `f` go by: the one it was opened by, else `p`.
fn run_path(f: &Option<FileRef>, p: &str) -> Rc<str> {
    f.as_ref().and_then(|f| f.borrow().opened.clone()).unwrap_or_else(|| p.into())
}

impl File {
    fn path(&self) -> Option<String> {
        self.name.as_ref().map(|n| n.borrow().path.to_string())
    }

    fn size(&self) -> Option<Size> {
        self.name.as_ref().map(|n| n.borrow().size.clone())
    }

    /// Whether a descriptor printed as `path` is this file's: by its name, by the one before its
    /// last rename (the call began before it), or, of a file unlinked while open on NFS, by the
    /// `.nfsXXXX` the client renames it to in its directory.
    fn is_at(&self, path: &str) -> bool {
        let Some(n) = &self.name else { return false };
        let n = n.borrow();
        let dir = |p: &str| p.rfind('/').map(|i| i + 1).unwrap_or(0);
        &*n.path == path || n.was.as_deref() == Some(path) || (n.gone && path[dir(path)..].starts_with(".nfs") && path[..dir(path)] == n.path[..dir(&n.path)])
    }
}

type FileRef = Rc<RefCell<File>>;
type Table = Rc<RefCell<HashMap<i64, FileRef>>>;

fn new_file(name: Option<NameRef>, pos: i64, append: bool) -> FileRef {
    Rc::new(RefCell::new(File { name, pos, append, listed: false, oid: None, held: false, unexported: false, file: None, outside: false, came_in: false, adrift: false, opened: None }))
}

const OPENS: [&str; 4] = ["open", "openat", "openat2", "creat"];
const READS: [&str; 5] = ["read", "pread64", "readv", "preadv", "preadv2"];
const WRITES: [&str; 5] = ["write", "pwrite64", "writev", "pwritev", "pwritev2"];
pub(crate) const CLONES: [&str; 4] = ["clone", "clone3", "fork", "vfork"];
const DUPS: [&str; 4] = ["dup", "dup2", "dup3", "fcntl"];

/// Whether a call, `head` its text, may change what a file holds or how long it is.
fn alters(name: &str, head: &str) -> bool {
    WRITES.contains(&name) || matches!(name, "ftruncate" | "fallocate" | "truncate" | "copy_file_range" | "sendfile" | "sendfile64" | "splice" | "io_submit") || name == "ioctl" && head.contains("CLONE")
}

/// Whether a call, `head` its text, is known only to look, on whatever path: it makes, moves, and removes no
/// name, and changes nothing any file holds, nor how its descriptor's writes go (`F_SETFL`: appends or not).
fn only_looks(name: &str, head: &str) -> bool {
    READS.contains(&name)
        || OPENS.contains(&name)
        || CLONES.contains(&name)
        || matches!(name, "lseek" | "close" | "dup" | "dup2" | "dup3" | "fsync" | "fdatasync" | "flock" | "munmap" | "mremap")
        || matches!(name, "fstat" | "stat" | "lstat" | "newfstatat" | "statx" | "access" | "faccessat" | "faccessat2" | "readlink" | "readlinkat" | "statfs" | "fstatfs" | "getxattr" | "lgetxattr" | "listxattr" | "llistxattr")
        || matches!(name, "execve" | "execveat" | "chdir" | "fchdir")
        || name == "fcntl" && !head.contains("F_SETFL")
        || name == "ioctl" && split_args(&head[name.len() + 1..]).get(1).is_some_and(|r| crate::export::asks(r.trim()))
        || name == "mmap" && head.contains("MAP_ANONYMOUS") && !head.contains('<')
        || name == "madvise" && ["MADV_DONTNEED", "HUGEPAGE", "MADV_WILLNEED", "MADV_NORMAL", "MADV_RANDOM", "MADV_SEQUENTIAL"].iter().any(|a| head.contains(a))
}

/// Descriptor calls that are one op of the abstract language each.
fn fd_op_of(name: &str) -> Option<&'static str> {
    Some(match name {
        "fstat" => "fstat",
        "fsync" => "fsync",
        "fdatasync" => "fdatasync",
        "ftruncate" => "ftruncate",
        "fallocate" => "fallocate",
        "getdents64" | "getdents" => "readdir",
        "fadvise64" => "fadvise",
        "ioctl" => "ioctl",
        _ => return None,
    })
}

/// Path calls: the op, and where the path is (dirfd index or none, path index).
fn path_op_of(name: &str) -> Option<(&'static str, Option<usize>, usize)> {
    Some(match name {
        "stat" | "lstat" => ("stat", None, 0),
        "newfstatat" | "statx" => ("stat", Some(0), 1),
        "access" => ("access", None, 0),
        "faccessat" | "faccessat2" => ("access", Some(0), 1),
        "unlink" => ("unlink", None, 0),
        "unlinkat" => ("unlink", Some(0), 1),
        "truncate" => ("truncate", None, 0),
        "mkdir" => ("mkdir", None, 0),
        "mkdirat" => ("mkdir", Some(0), 1),
        "rmdir" => ("rmdir", None, 0),
        "rename" => ("rename", None, 0),
        "renameat" | "renameat2" => ("rename", Some(0), 1),
        _ => return None,
    })
}

/// What a path is known by: a path of the file system normalized, anything else (`pipe:[1]`) as
/// strace prints it.
fn name_key(path: &str) -> String {
    if path.starts_with('/') {
        normpath(path)
    } else {
        path.to_string()
    }
}

/// Whether `stat`, a call's argument as strace prints it, is of a file that holds bytes.
fn has_bytes(stat: &str) -> bool {
    stat.split_once("st_size=").or_else(|| stat.split_once("stx_size=")).is_some_and(|(_, n)| n.starts_with(|c: char| c.is_ascii_digit() && c != '0'))
}

/// Whether a call on an `io_uring` is one by which its ring may do I/O no strace shows: an `io_uring_enter`
/// that submits, or an `io_uring_setup` of a ring the kernel polls (`SQPOLL`), or whose flags are not told.
/// What is submitted is not told, `epoll_ctl`s alone in libuv's default; one refused made no ring.
fn ring_works(body: &str) -> bool {
    let (name, args) = body.split_once('(').unwrap_or((body, ""));
    let submits = || split_args(args.trim_end_matches(UNFINISHED).trim_end()).get(1).is_none_or(|n| n != "0");
    let polled = || !args.contains("{flags=") || args.contains("SQPOLL");
    let made = || ret_split(body).and_then(|(_, r)| ret_token(&body[r..])).and_then(|t| int0(t.0)).is_some_and(|n| n >= 0);
    name == "io_uring_enter" && submits() || name == "io_uring_setup" && made() && polled()
}

/// The calls that name a mapping by its address alone.
const MAPPING_CALLS: [&str; 6] = ["msync", "madvise", "munmap", "mremap", "mlock", "mlock2"];

/// The places of the descriptors of a call outside `handled` that may name a file by them alone.
fn fds_of(name: &str) -> &'static [usize] {
    match name {
        "copy_file_range" | "splice" => &[0, 2],
        "sendfile" | "sendfile64" => &[0, 1],
        "fcntl" | "fchmod" | "fchown" | "flock" | "fsetxattr" | "fgetxattr" | "flistxattr" | "fremovexattr" | "fstatfs" | "ioctl" | "readahead" | "sync_file_range" | "syncfs" | "cachestat" | "utimensat" | "futimesat" => &[0],
        _ => &[],
    }
}

/// Whether a call outside `handled` may be on the root: its arguments show a string or a
/// descriptor's annotation, or it is an `io_uring_setup`, a `sync`, a call on a mapping, or one
/// of a descriptor; the test before any parsing.
fn may_name_a_path(name: &str, args: &str) -> bool {
    matches!(name, "io_uring_setup" | "sync") || MAPPING_CALLS.contains(&name) || !fds_of(name).is_empty() || args.contains('"') || args.contains('<')
}

/// `0x7f0000000000` at the start of `s` as a number; `None` for anything else.
fn address(s: &str) -> Option<u64> {
    let h = s.trim_start().strip_prefix("0x")?;
    let k = h.bytes().position(|c| !c.is_ascii_hexdigit()).unwrap_or(h.len());
    u64::from_str_radix(&h[..k], 16).ok()
}

/// `aio_fildes` of `aio_fildes=3</p>`: a struct field's name.
fn is_field(k: &str) -> bool {
    !k.is_empty() && k.bytes().all(|c| c == b'_' || c.is_ascii_lowercase() || c.is_ascii_digit())
}

fn handled(name: &str) -> bool {
    OPENS.contains(&name)
        || READS.contains(&name)
        || WRITES.contains(&name)
        || CLONES.contains(&name)
        || DUPS.contains(&name)
        || fd_op_of(name).is_some()
        || path_op_of(name).is_some()
        || matches!(name, "close" | "lseek" | "io_setup" | "io_submit" | "io_getevents" | "io_pgetevents" | "chdir" | "fchdir" | "unshare" | "mmap" | "aeiou_uring_sqe" | "aeiou_uring_cqe" | "aeiou_fault" | "aeiou_aio_issue" | "aeiou_aio_complete")
        || crate::ebpf_text::PAIO_RECORDS.contains(&name)
}

/// When a call started and returned, and by whom: `(tid, issued, done)`.
pub type When = (i64, Option<f64>, Option<f64>);

/// A request submitted and not yet reaped.
#[derive(Debug, Clone)]
struct Waiting {
    kind: usize,
    inst: i64,
    tid: i64,
    path: Rc<str>,
    file: Option<u64>,
    size: Option<Size>,
    off: i64,
    nbytes: i64,
    /// Placed at the file's end when it was issued (`append_at`).
    appended: bool,
    member: Option<(usize, usize)>,
}

impl Waiting {
    /// Its result: a write of `n` bytes done, one that appended fewer than it asked for giving
    /// back the rest of the end it was issued, unless another append took it from there.
    fn wrote(&self, n: i64) {
        if self.kind != W {
            return;
        }
        if let (true, Some(s)) = (self.appended, &self.size) {
            if s.get() == Some(self.off + self.nbytes.max(0)) {
                return s.set(Some(self.off + n.max(0)));
            }
        }
        grown(&self.size, self.off, n);
    }
}

/// Requests in flight by what names them, with how many each thread has, so a completion asks
/// only of its own request's thread whether that was the last (`Tracer::forget_done`), never of
/// every request there is.
struct Flights<K, V> {
    of: HashMap<K, V>,
    by: HashMap<i64, usize>,
    /// The threads whose last request went since `forget_done` looked.
    idle: Vec<i64>,
}

trait Issued {
    fn tid(&self) -> i64;
}

impl Issued for Uring {
    fn tid(&self) -> i64 {
        self.tid
    }
}

impl Issued for Paio {
    fn tid(&self) -> i64 {
        self.tid
    }
}

impl<K: std::hash::Hash + Eq, V: Issued> Flights<K, V> {
    fn new() -> Self {
        Flights { of: HashMap::new(), by: HashMap::new(), idle: Vec::new() }
    }

    fn insert(&mut self, k: K, v: V) -> Option<V> {
        *self.by.entry(v.tid()).or_insert(0) += 1;
        let old = self.of.insert(k, v);
        old.iter().for_each(|o| self.gone(o.tid()));
        old
    }

    fn remove<Q: std::hash::Hash + Eq + ?Sized>(&mut self, k: &Q) -> Option<V>
    where
        K: std::borrow::Borrow<Q>,
    {
        let v = self.of.remove(k)?;
        self.gone(v.tid());
        Some(v)
    }

    fn gone(&mut self, tid: i64) {
        let n = self.by.get_mut(&tid).expect("a request in flight is counted");
        *n -= 1;
        if *n == 0 {
            self.by.remove(&tid);
            self.idle.push(tid);
        }
    }

    fn has(&self, tid: i64) -> bool {
        self.by.contains_key(&tid)
    }
}

/// An `io_uring` request between its `aeiou_uring_sqe` and its last `aeiou_uring_cqe`: its
/// operation (`IORING_OP_` left off), the record's keyed arguments, and, for a read or a write,
/// what its completion counts.
struct Uring {
    op: String,
    tid: i64,
    issued: Option<f64>,
    args: HashMap<String, String>,
    data: Option<Waiting>,
    /// A request at the file's position (offset -1): the open file whose position it reads at
    /// issue and moves by its result, as a `read` or `write` does.
    cur: Option<FileRef>,
}

/// A POSIX AIO request between its issue and the helper's call that serves it (DESIGN_REVIEW.md
/// §3.98 "Phase 4 step 4"): the thread that issued it and when, a read or a write to count
/// (`None` off the roots), whether its file appends (the kernel ignores the offset glibc's
/// `pwrite64` passes), or the fsync it is, as the issuer's call (its name and descriptor).
struct Paio {
    tid: i64,
    issued: Option<f64>,
    data: Option<Waiting>,
    append: bool,
    sync: Option<(&'static str, String)>,
}

/// The `key=value` arguments of an `aeiou_` record (DESIGN_REVIEW.md §3.98).
fn keyed(a: &[String]) -> HashMap<String, String> {
    a.iter().filter_map(|x| x.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// Whether an `io_uring` operation moves file data: a read (`true`) or a write.
fn uring_reads(op: &str) -> Option<bool> {
    match op {
        "READ" | "READV" | "READ_FIXED" | "READ_MULTISHOT" => Some(true),
        "WRITE" | "WRITEV" | "WRITE_FIXED" => Some(false),
        _ => None,
    }
}

/// A working directory, `None` until the trace shows it, shared by the threads that share it
/// (`CLONE_FS`).
type Cwd = Rc<RefCell<Option<NameRef>>>;

/// A name a `chdir` gave, or an open's, without what follows the link in both: the directory's own once
/// the trace has shown another, and whether a `..` gave it, so that it is no link's (only the
/// relative names are then of `own`).
#[derive(Debug, Default)]
struct Entered {
    own: Option<String>,
    up: bool,
}

/// The names given in one directory by calls that made or took away: how many, how many took, and
/// the first's place among all and last part.
#[derive(Debug)]
struct Named {
    n: u64,
    takes: u64,
    first: (u64, String),
    /// The directory is under a root by this name; then, for an export, the names taken, and whether a
    /// rename moved each.
    kept: bool,
    taken: HashMap<String, bool>,
}

/// Reads `strace` lines and feeds the metrics, the exporter, or both.
pub struct Tracer {
    pub metrics: Option<TraceMetrics>,
    pub export: Option<Exporter>,
    pub roots: Vec<String>,
    /// Of each root, whether a path of the trace was under it.
    met: Vec<bool>,
    /// The nodes' links (`Opts::links`), whose they are of the line being read (one more than its
    /// place, 0 for none), and the roots as the kernel names them, by that.
    links: Vec<(i64, Vec<Link>)>,
    at: usize,
    real_roots: Vec<Vec<String>>,
    /// Of each root, the first open a link led out of it, its name and where to, and whether the
    /// kernel named anything in it, which no name through a link is.
    led_out: Vec<Option<(String, String)>>,
    own: Vec<bool>,
    /// Of each root, whether a link below it, and not its own name, led an open out of it.
    below: Vec<bool>,
    /// The names of directories that a link may lead from, by node (`Entered`); and the directories of
    /// the names that calls gave, by node and whether relative (`Named`): those by such a link are told.
    entered: HashMap<i64, HashMap<String, Entered>>,
    named_in: HashMap<(i64, bool), BTreeMap<String, Named>>,
    calls_named: u64,
    /// The directories the kernel named an opened file in, by node: no link is one, or above one.
    kernel_dirs: HashMap<i64, BTreeMap<String, ()>>,
    /// Those told: how many, how many took something away, and the first with its place.
    by_link: (u64, u64, Option<(u64, String)>),
    /// And what those that an export has may have taken, by the directories' own names.
    taken_by_link: (u64, Vec<(i64, String)>),
    exclude: Vec<String>,
    /// The names under a root that hold a secret, numbered (`redacted`): an export's second pass
    /// has its first's.
    pub secrets: HashMap<String, usize>,
    cwd: Option<String>,
    instance_roots: Vec<i64>,
    pub chain_gap: Option<f64>,
    tables: HashMap<i64, Table>,
    /// The tids of `tables` in the order they were first given one (the Python dict's order).
    order: Vec<i64>,
    parent: HashMap<i64, i64>,
    instance_of: HashMap<i64, Option<i64>>,
    cwds: HashMap<i64, Cwd>,
    /// The nodes a task of has been seen (a capture set's pids name theirs).
    nodes: HashSet<i64>,
    /// The tasks whose clone the trace has shown return, until they end.
    cloned: HashSet<i64>,
    /// Tasks that share their table with one that has ended and no clone was shown for (`forget`).
    heirs: HashSet<i64>,
    /// Tasks that ended before the trace showed the clone that made them return, each with the
    /// tasks whose clones were unfinished then: that return makes no task (`ended`).
    unborn: HashMap<i64, Vec<i64>>,
    /// Tasks that ended with requests in flight, kept until those are done (`forget`).
    ending: HashSet<i64>,
    /// How many tables of tasks no clone was shown for are kept (`forget`).
    kept: i64,
    /// The names in their directories, by path: those an open holds and those of a file whose
    /// size is known or that has another name, the others dropped when there are twice as many
    /// as at the last look (`name`).
    names: BTreeMap<Rc<str>, NameRef>,
    names_kept: usize,
    /// The symbolic links the trace made that are there now, each with where it leads: no op
    /// makes one, so a replay has none (`through`).
    made_links: BTreeMap<String, String>,
    /// Every name such a link has had.
    links_made: HashSet<String>,
    /// An open's path was not told, or a task was killed in a call that writes: how much the trace wrote
    /// to a file by now is not known (`held_bytes`).
    untold: bool,
    /// A ring whose requests the trace does not show may have done I/O (`ring`).
    rings: bool,
    /// The names no longer in a directory that an open still holds: a rename of a directory
    /// above moves them too.
    gone: Vec<Weak<RefCell<Name>>>,
    /// The threads whose unfinished rename another's call showed done (`rename_seen`).
    renamed: std::collections::HashSet<i64>,
    pending: HashMap<i64, (String, String, Option<f64>)>,
    closing: HashMap<i64, FileRef>,
    chain: HashMap<i64, (u64, Option<f64>)>,
    /// Requests by `(context, aio_data)`, with the order the key was made in (the Python
    /// dict's), which is the order the unreaped are counted in at the end.
    aio: HashMap<(String, String), (u64, Vec<Waiting>)>,
    aio_seq: u64,
    /// The trace's format (`--- aeiou: trace format N` at its start; 0, a plain strace, without).
    pub format: u64,
    /// The trace says a first touch may not fault (`Some`), and whether a fault under the roots
    /// has been counted since, which notes it.
    first_touch_unseen: Option<bool>,
    /// `io_uring` requests in flight, by `(ring, id)` (`aeiou_uring_sqe`), at most a ring's depth.
    uring: Flights<(String, String), Uring>,
    /// A thread's data requests submitted since its last other line: one fan-out.
    uring_batch: HashMap<i64, Vec<(String, String)>>,
    /// An `io_submit` was counted: its rounds' depth needs `--chain-gap-us` (`io_uring`'s are not chained).
    aio_submitted: bool,
    /// The trace's header lists libaio's completions (`aeiou_aio_issue`, `aeiou_aio_complete`,
    /// DESIGN_REVIEW.md §3.98 "Phase 4 step 3"): a request is counted at its completion, and
    /// `io_getevents` only collects. Then each thread's last `io_submit`'s requests by their place
    /// in its array, until its `aeiou_aio_issue`s number them; the requests in flight by
    /// `(context, id)`; and the completions and the results collected, in all.
    aio_records: bool,
    aio_members: HashMap<i64, (String, HashMap<usize, Waiting>)>,
    aio_ids: HashMap<(String, String), Waiting>,
    aio_completed: u64,
    aio_reaped: u64,
    aio_unused: BTreeMap<String, u64>,
    /// POSIX AIO's requests by number (`aeiou_aio_read`, ...) until served; the request each
    /// helper thread's next call serves (`aeiou_aio_serve`); those served whose result no
    /// `aio_return` has collected.
    paio: Flights<String, Paio>,
    serving: HashMap<i64, String>,
    paio_uncollected: std::collections::HashSet<String>,
    clock: f64,
    /// Of a trace with clock times (`strace -t`, `-tt`): the midnights passed, in seconds, and the
    /// latest time so far (`on_its_day`).
    midnights: f64,
    latest: Option<f64>,
    pub notes: BTreeMap<String, u64>,
    pub tids: std::collections::HashSet<i64>,
    /// By `at`.
    under_cache: Vec<HashMap<String, Option<String>>>,
    /// The address ranges `mmap` returned for files under a root (start → length), so a call
    /// that names only an address can be told to be on one
    maps: BTreeMap<u64, u64>,
    /// The address a call returned (`mmap`, `mremap`), `None` for a number or an error
    ret_addr: Option<u64>,
    pub seen: Seen,
    error: Option<anyhow::Error>,
}

/// The node a task is of: a capture set's pids are numbered from their rank times
/// `capset::PIDS_A_RANK`; one trace's are all one node's. A kept table's (`Tracer::forget`) is
/// numbered so too, below 0.
fn node(tid: i64) -> i64 {
    tid.abs() / crate::capset::PIDS_A_RANK
}

impl Tracer {
    pub fn new(o: &Opts, metrics: bool, export: Option<Exporter>) -> Tracer {
        Tracer {
            metrics: metrics.then(|| TraceMetrics::new(MetricsOpts { block: o.block })),
            export,
            real_roots: std::iter::once(&vec![]).chain(o.links.iter().map(|(_, l)| l)).map(|l| o.roots.iter().map(|r| real(&normpath(r), l)).collect()).collect(),
            links: o.links.clone(),
            at: 0,
            roots: o.roots.iter().map(|r| normpath(r)).collect(),
            met: vec![false; o.roots.len()],
            led_out: vec![None; o.roots.len()],
            below: vec![false; o.roots.len()],
            own: vec![false; o.roots.len()],
            entered: HashMap::new(),
            named_in: HashMap::new(),
            calls_named: 0,
            kernel_dirs: HashMap::new(),
            by_link: (0, 0, None),
            taken_by_link: (0, vec![]),
            exclude: o.exclude.clone(),
            secrets: HashMap::new(),
            cwd: o.cwd.clone(),
            instance_roots: o.instance_roots.clone(),
            chain_gap: o.chain_gap_us.map(|us| us / 1e6),
            tables: HashMap::new(),
            order: Vec::new(),
            parent: HashMap::new(),
            instance_of: HashMap::new(),
            cwds: HashMap::new(),
            nodes: HashSet::new(),
            cloned: HashSet::new(),
            heirs: HashSet::new(),
            unborn: HashMap::new(),
            ending: HashSet::new(),
            kept: 0,
            names: BTreeMap::new(),
            names_kept: 0,
            made_links: BTreeMap::new(),
            links_made: HashSet::new(),
            untold: false,
            rings: false,
            gone: Vec::new(),
            renamed: Default::default(),
            pending: HashMap::new(),
            closing: HashMap::new(),
            chain: HashMap::new(),
            aio: HashMap::new(),
            aio_seq: 0,
            format: 0,
            first_touch_unseen: None,
            uring: Flights::new(),
            uring_batch: HashMap::new(),
            aio_submitted: false,
            aio_records: false,
            aio_members: HashMap::new(),
            aio_ids: HashMap::new(),
            aio_completed: 0,
            aio_reaped: 0,
            aio_unused: BTreeMap::new(),
            paio: Flights::new(),
            serving: HashMap::new(),
            paio_uncollected: Default::default(),
            clock: 0.0,
            midnights: 0.0,
            latest: None,
            notes: BTreeMap::new(),
            tids: Default::default(),
            under_cache: vec![HashMap::new(); o.links.len() + 1],
            maps: BTreeMap::new(),
            ret_addr: None,
            seen: Seen::default(),
            error: None,
        }
    }

    fn note(&mut self, k: &str, n: u64) {
        *self.notes.entry(k.to_string()).or_insert(0) += n;
    }

    /// The open id the export names `f` by. A descriptor whose open the trace does not show
    /// (opened before `strace` began: attached with `-p`, inherited, received over a socket)
    /// gets an open synthesized at this, its first use, so its calls are replayed and the
    /// header says the trace is incomplete (`Exporter::synthesize`); one with no path to open
    /// (no `-yy`) is left out and noted by name.
    fn oid_or_note(&mut self, f: Option<&Rc<RefCell<File>>>, op: &str, when: When) -> Result<Option<usize>> {
        if self.export.is_none() {
            return Ok(None);
        }
        if let Some(oid) = f.and_then(|f| f.borrow().oid) {
            return Ok(Some(oid));
        }
        let path = f.and_then(|f| f.borrow().path());
        let under = self.under(path.as_deref());
        let ex = self.export.as_mut().unwrap();
        match (f.filter(|f| f.borrow().held), under) {
            (Some(f), Some(p)) => {
                let oid = ex.synthesize(when, &p, op)?;
                if f.borrow().came_in {
                    ex.pin(oid);
                }
                f.borrow_mut().oid = Some(oid);
                Ok(Some(oid))
            }
            _ => {
                let why = if f.is_some_and(|f| f.borrow().unexported) { "its open not exported" } else { "descriptor without open" };
                ex.note("calls_not_exported", 1);
                ex.note(&format!("not_exported:{op}:{why}"), 1);
                Ok(None)
            }
        }
    }

    /// A call found bytes in `f`, printed as `path`, through its open: they were there before the
    /// trace where nothing in it may have put them there (`Exporter::held`): `end` of them or more.
    /// A call begun and not yet shown to return may have, unless it only looks or names other paths; so
    /// may one the trace cannot show, and one through a hard link's other name. Or it found none (0).
    /// `whole`, that is its size, told beside the doubt where no call in flight may change it.
    fn held_bytes(&mut self, f: Option<&FileRef>, path: Option<&str>, end: i64, whole: bool) {
        let (Some(oid), Some(p)) = (f.and_then(|f| f.borrow().oid), self.under(path)) else { return };
        let (all, one) = (self.shows_all(), self.one_node());
        if end == 0 && !all {
            return;
        }
        let plain = p.bytes().all(|b| b.is_ascii_alphanumeric() || b"/._-+=".contains(&b));
        let writing = |(name, head, _): &(String, String, Option<f64>)| {
            alters(name, head) && path.is_some_and(|p| head.contains(p))
        };
        let writing = self.pending.values().any(writing);
        let begun = |(name, head, _): &(String, String, Option<f64>)| {
            !only_looks(name, head) && !(plain && head.contains('<') && !path.is_some_and(|p| head.contains(p)))
        };
        let unseen = self.rings || [EVENTS_LOST, "aio_requests_truncated", "not_counted:link", "not_counted:linkat"].iter().any(|k| self.notes.contains_key(*k));
        let begun = self.pending.values().any(begun);
        if !unseen && self.uring.of.is_empty() && !begun {
            if let Some(ex) = &mut self.export {
                ex.held(oid, &p, end, all && !self.untold);
            }
        }
        if let (true, Some(ex)) = (end > 0, &mut self.export) {
            ex.bytes_in(oid, &p, writing);
            if whole && !begun && one {
                ex.sized(oid, &p, end);
            }
        }
    }

    /// A `stat` of the open descriptor of `f`, as strace prints it, shows bytes or none (`held_bytes`).
    fn stat_bytes(&mut self, f: Option<&FileRef>, path: Option<&str>, stat: &str) {
        let size = stat.split_once("st_size=").or_else(|| stat.split_once("stx_size=")).map(|(_, n)| n);
        let asked = !stat.contains("stx_size=") || ["STATX_ALL", "STATX_BASIC_STATS", "STATX_SIZE"].iter().any(|m| stat.contains(m));
        match size {
            Some(n) if n.starts_with('0') && asked => self.held_bytes(f, path, 0, true),
            Some(n) if !n.starts_with('0') => {
                let n = n.split([',', '}']).next().and_then(int0);
                self.held_bytes(f, path, n.unwrap_or(1), n.is_some() && asked)
            }
            _ => {}
        }
    }

    /// Whether every call that may have put a file at a path by now is one the trace shows, by the
    /// names it shows: not in a set of several nodes, whose directories may be their own, nor after lost
    /// events, a ring's requests it does not show, a mount, a path it could not resolve, or with a
    /// rename begun and not shown to return.
    fn shows_all(&self) -> bool {
        self.shows_but_renames() && !self.pending.values().any(|c| c.0.starts_with("rename"))
    }

    fn shows_but_renames(&self) -> bool {
        let unseen = [EVENTS_LOST, "relative_paths_skipped", "not_counted:mount", "not_counted:move_mount", "not_counted:umount2", "not_counted:pivot_root", "not_counted:chroot"];
        self.one_node() && !self.rings && self.uring.of.is_empty() && !unseen.iter().any(|k| self.notes.contains_key(*k))
    }

    /// Whether the trace shows whatever else may have made `to`, which a call that now returned made and
    /// others found before (`Exporter::met`): as `shows_all`, but for a rename in flight to another name,
    /// and by times told to less than a second.
    fn shows_else(&mut self, to: &str) -> bool {
        let to = name_key(&self.real(to));
        let other = |o: &(i64, (Option<String>, Option<String>, bool))| {
            let o = &o.1;
            o.2 || o.0.is_none() || o.1.as_deref().map(name_key).is_none_or(|o| is_under(&o, &to) || is_under(&to, &o))
        };
        let seconds = self.export.as_ref().is_some_and(|ex| ex.notes.contains_key(crate::export::WHOLE_SECONDS));
        !seconds && self.shows_but_renames() && !self.renames_begun(false).iter().chain(&self.renames_begun(true)).any(other)
    }

    fn one_node(&self) -> bool {
        self.links.len() < 2 && self.nodes.len() < 2
    }

    /// A call that named a path by `dir` and `arg` was told `ENOENT`: nothing was at `path`, where
    /// that is the whole of what it named. `""` is no name of the working directory, and `a/../b`
    /// may be refused for `a`.
    fn nothing_at(&mut self, dir: Option<&str>, arg: &str, path: &str, done: Option<f64>) {
        let whole = !truncated(arg) && c_string(arg).is_some_and(|n| !n.is_empty() && !n.contains(".."));
        if whole && dir.is_none_or(|d| d.starts_with("AT_FDCWD")) && self.made_links.is_empty() {
            self.export.iter_mut().for_each(|ex| ex.nothing_at(path, done));
        }
    }

    // ---- paths

    /// The path as counted (normalized), or `None` when it is outside the roots or excluded.
    pub fn under(&mut self, path: Option<&str>) -> Option<String> {
        let path = path?;
        if let Some(hit) = self.under_cache[self.at].get(path) {
            return hit.clone();
        }
        let p = self.real(path);
        let mut out = None;
        let secrets = self.secrets.len();
        let roots = &self.real_roots[self.at];
        if let Some(r) = roots.iter().position(|r| is_under(&p, r)) {
            let rel = p[roots[r].len()..].trim_start_matches('/');
            if !self.exclude.iter().any(|g| glob(rel, g)) {
                let rel = redacted(rel, &mut self.secrets);
                // by the name the root was given
                out = Some(if rel.is_empty() { self.roots[r].clone() } else { format!("{}/{rel}", self.roots[r].trim_end_matches('/')) });
            }
            for (met, other) in self.met.iter_mut().zip(roots) {
                *met |= *other == roots[r];
            }
        }
        if self.secrets.len() > secrets {
            self.note(NAMES_REDACTED, (self.secrets.len() - secrets) as u64);
        }
        if self.under_cache[self.at].len() < UNDER_CACHE {
            self.under_cache[self.at].insert(path.to_string(), out.clone());
            if out.as_deref().is_some_and(not_utf8) {
                // such names, each once: under these the run makes and looks for its own
                self.note("names_not_utf8", 1);
            }
        }
        out
    }

    /// `path` as the kernel names it, by what the node's capture tells of links.
    fn real(&self, path: &str) -> String {
        let p = normpath(path);
        match self.at {
            0 => p,
            k => real(&p, &self.links[k - 1].1),
        }
    }

    fn root_of(&self, path: &str) -> Option<usize> {
        let p = self.real(path);
        self.real_roots[self.at].iter().position(|r| is_under(&p, r))
    }

    /// `from` is the directory or file `own` by a link: which of its directories is the link is not told where
    /// both names end alike, so each may be (not those the kernel names a directory by, `by_link`), up to a
    /// root. `dir`: it is a directory, and may be the link itself whatever its name.
    fn leads(&mut self, node: i64, from: &str, own: &str, dir: bool) {
        let (mut from, mut own, mut may) = (from, own, dir);
        loop {
            let up = from.rsplit_once('/').zip(own.rsplit_once('/')).filter(|((a, x), (b, y))| x == y && a != b && !a.is_empty() && !b.is_empty());
            if may || up.is_none() {
                self.entered.entry(node).or_default().insert(from.to_string(), Entered { own: Some(own.to_string()), up: false });
            }
            let Some(((a, _), (b, _))) = up.filter(|_| !self.real_roots[self.at].iter().any(|r| r == own)) else { return };
            (from, own, may) = (a, b, true);
        }
    }

    /// An open by the name `named` whose descriptor the kernel names `p`: noted where a link
    /// between them crosses a root's edge, or leads elsewhere in it.
    fn led(&mut self, node: i64, named: Option<String>, p: &str, writes: bool) {
        let to = self.root_of(p);
        if let Some(r) = to {
            self.own[r] = true;
        }
        let Some(named) = named else { return };
        let note = match (self.root_of(&named), to) {
            (Some(r), None) => {
                // the root's own link leaves what is below it as it is; one below it seldom does
                let real = self.real(&named);
                let rest = real.strip_prefix(self.real_roots[self.at][r].as_str()).unwrap_or(&real).trim_start_matches('/');
                self.below[r] |= !(rest.is_empty() || p.ends_with(&format!("/{rest}")));
                self.led_out[r].get_or_insert_with(|| (named, p.to_string()));
                return self.note(LINKED_OUT, 1);
            }
            (None, Some(_)) => LINKED_IN,
            (Some(a), Some(b)) if a == b && self.real(&named) != self.real(p) => LINKED_WITHIN,
            _ => return,
        };
        self.leads(node, &self.real(&named), &self.real(p), false);
        self.note(note, 1);
        if writes {
            self.note(LINKED_WRITES, 1);
        }
    }

    /// The kernel names the working directory of `tid` `q`, in a call begun now: where that is not
    /// the name it was entered by, a link led there, and `q` is what relative names are of (RC13:
    /// a script's `cd` by a link, and each rename and unlink after was under the link's name, each
    /// open under the directory's). By a `getcwd`'s answer (not `shown`) only where that brings it
    /// to a root: a trace without `-y` has the application's names alone.
    fn stands_at(&mut self, tid: i64, q: &str, shown: bool) {
        let Some(c) = self.cwds.get(&tid).cloned() else { return };
        let Some(p) = c.borrow().as_ref().map(|n| n.borrow().path.to_string()) else { return };
        let q = if q.starts_with('/') { self.real(q) } else { return };
        if p.is_empty() || p == q {
            return;
        }
        // another task's `chdir` in flight may be what changed it: it is told when that returns
        let shares = |t: &i64| self.cwds.get(t).is_none_or(|o| Rc::ptr_eq(o, &c));
        if self.pending.iter().any(|(t, call)| *t != tid && node(*t) == node(tid) && matches!(call.0.as_str(), "chdir" | "fchdir") && shares(t)) {
            return;
        }
        // an eBPF capture's text may have a link the trace made, and has since changed, by its own name
        let made = |q: &str| self.links_made.iter().any(|l| is_under(q, l));
        if self.format > 0 && made(&q) || self.rename_seen(&p, &q) {
            return;
        }
        let roots = self.real_roots[self.at].clone();
        let near = |d: &str| roots.iter().any(|r| is_under(r, d) || is_under(d, r));
        if !shown && (near(&p) || !near(&q)) {
            return;
        }
        if shown {
            self.led(node(tid), None, &q, false);
        }
        let to = self.name(&q);
        *c.borrow_mut() = Some(to);
        // no link leads below itself: a `..` or a `chroot` did
        let Some(l) = self.entered.get_mut(&node(tid)).and_then(|m| m.get_mut(&p)).filter(|l| l.up || !is_under(&q, &p)) else { return };
        if l.up {
            l.own = Some(q);
            return;
        }
        self.leads(node(tid), &p, &q, true);
        for (r, root) in roots.iter().enumerate().filter(|_| shown) {
            let (name, at, rest) = if let Some(rest) = root.strip_prefix(p.as_str()).filter(|_| is_under(root, &p)) {
                (root.clone(), format!("{q}{rest}"), "")
            } else if is_under(&p, root) {
                (p.clone(), q.clone(), p[root.len()..].trim_start_matches('/'))
            } else {
                continue;
            };
            if self.root_of(&at).is_none() {
                self.below[r] |= !(rest.is_empty() || at.ends_with(&format!("/{rest}")));
                self.led_out[r].get_or_insert((name, at));
                return self.note(LINKED_CWD, 1);
            }
        }
    }

    /// A call that was done made or took away (`takes`, and moved elsewhere) what it named `path`, by a `relative` name or a whole one.
    fn by_name(&mut self, tid: i64, path: &str, relative: bool, takes: bool, moves: bool) {
        self.calls_named += 1;
        let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
        let key = (node(tid), relative);
        if !self.named_in.get(&key).is_some_and(|d| d.contains_key(dir)) {
            let e = Named { n: 0, takes: 0, first: (self.calls_named, name.to_string()), kept: self.root_of(dir).is_some(), taken: HashMap::new() };
            self.named_in.entry(key).or_default().insert(dir.to_string(), e);
        }
        let e = self.named_in.get_mut(&key).unwrap().get_mut(dir).unwrap();
        (e.n, e.takes) = (e.n + 1, e.takes + u64::from(takes));
        if takes && e.kept && self.export.is_some() {
            *e.taken.entry(name.to_string()).or_default() |= moves;
        }
    }

    /// The path a call names by `arg`, which the trace resolved to `path`: where it is relative to a working
    /// directory in whose name's place the trace has since made a link, that name (what the directory
    /// was, a link before, a later call may show: `stands_at`).
    fn named_by(&self, tid: i64, dir: Option<&str>, arg: &str, path: &str) -> String {
        let given = c_string(arg).filter(|g| !g.starts_with('/') && dir.is_none_or(|d| d.trim() == "AT_FDCWD"));
        let cwd = given.as_ref().and_then(|_| self.cwd_of(tid)).filter(|c| self.through(c.clone(), true) != *c);
        name_key(&cwd.zip(given).map_or(path.to_string(), |(c, g)| join(&c, &g)))
    }

    /// The names of `named_in` by the link at `p`, told where they are under a root by either name, each once.
    fn by_link(&mut self, node: i64, p: &str, l: &Entered) {
        let Some(own) = &l.own else { return };
        let below = |d: &BTreeMap<String, ()>| d.contains_key(p) || d.range(format!("{p}/")..format!("{p}0")).next().is_some();
        if !l.up && !self.links_made.contains(p) && self.kernel_dirs.get(&node).is_some_and(below) {
            return;
        }
        let was = std::mem::replace(&mut self.at, self.links.iter().position(|(n, _)| *n == node).map_or(0, |k| k + 1));
        let p = p.trim_end_matches('/');
        for relative in [true, false].into_iter().filter(|r| *r || !l.up) {
            let Some(dirs) = self.named_in.get_mut(&(node, relative)) else { continue };
            let below: Vec<String> = under(dirs, p);
            let below: Vec<(String, Named)> = below.into_iter().map(|d| { let e = dirs.remove(&d).unwrap(); (d, e) }).collect();
            for (dir, e) in below {
                let at = |d: &str| {
                    let f = normpath(&format!("{d}/{}", e.first.1));
                    self.root_of(&f).is_some_and(|r| !self.exclude.iter().any(|g| glob(f[self.real_roots[self.at][r].len()..].trim_start_matches('/'), g)))
                };
                let real = format!("{own}{}", &dir[p.len()..]);
                let (inside, beside) = (at(&real), at(&dir));
                let kept = inside && beside && e.kept;
                if kept {
                    self.taken_by_link.0 += e.takes;
                    self.taken_by_link.1.extend(e.taken.keys().map(|n| (node, normpath(&format!("{real}/{n}")))));
                }
                if inside || beside {
                    let t = &mut self.by_link;
                    (t.0, t.1) = (t.0 + e.n, t.1 + if inside && !kept { e.takes } else { 0 });
                    if t.2.as_ref().is_none_or(|f| e.first.0 < f.0) {
                        t.2 = Some((e.first.0, format!("{dir}/{}", e.first.1)));
                    }
                }
            }
        }
        self.at = was;
    }

    /// What is at `path` was renamed, removed, or replaced: a link known there leads nowhere from now on.
    fn link_gone(&mut self, tid: i64, path: &str) {
        let known = self.entered.get_mut(&node(tid)).filter(|m| m.get(path).is_some_and(|l| l.own.is_some() && !l.up));
        if let Some(l) = known.and_then(|m| m.remove(path)) {
            self.by_link(node(tid), path, &l);
        }
    }

    /// Where a directory out of every root, in which a call took something, is now by the disk, for an
    /// export: a link of the program's that no call shows may lead there. It may have led elsewhere then, and the
    /// disk may be another's, so it says what is in doubt, never what is the trace's.
    fn links_on_disk(&mut self) {
        let mut found = vec![];
        for ((node, _), dirs) in &self.named_in {
            self.at = self.links.iter().position(|(n, _)| n == node).map_or(0, |k| k + 1);
            for dir in dirs.iter().filter(|(d, e)| e.takes > 0 && !e.kept && d.starts_with('/')).map(|d| d.0) {
                let up = std::path::Path::new(dir).ancestors().find_map(|a| Some((a.to_str()?, a.canonicalize().ok()?)));
                let Some((from, Ok(own))) = up.map(|(a, c)| (a, c.into_os_string().into_string())) else { continue };
                if from != own && self.root_of(&format!("{own}{}", &dir[from.len()..])).is_some() {
                    found.push((*node, from.to_string(), own));
                }
            }
        }
        self.at = 0;
        for (node, from, own) in found {
            self.entered.entry(node).or_default().entry(from).or_default().own.get_or_insert(own);
        }
    }

    /// At the end of the trace: what the links known then led to, the longest name first.
    fn names_through_links(&mut self) {
        if self.export.is_some() {
            self.links_on_disk();
        }
        for (node, links) in std::mem::take(&mut self.entered) {
            let mut links: Vec<_> = links.into_iter().collect();
            links.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
            links.iter().for_each(|(p, l)| self.by_link(node, p, l));
        }
        let (names, takes, first) = std::mem::take(&mut self.by_link);
        let (kept, taken) = std::mem::take(&mut self.taken_by_link);
        // one that a rename may have moved on, or a directory it was in, is at a name not known here
        let moved_on = |(node, name): &(i64, String)| std::path::Path::new(name).ancestors().filter_map(|a| a.to_str()?.rsplit_once('/')).any(|(d, n)| [true, false].iter().any(|r| self.named_in.get(&(*node, *r)).and_then(|m| m.get(d)).and_then(|e| e.taken.get(n)).is_some_and(|m| *m)));
        let all = taken.iter().any(moved_on);
        let mut names_at = vec![];
        for (node, name) in &taken {
            self.at = self.links.iter().position(|(n, _)| n == node).map_or(0, |k| k + 1);
            names_at.extend(self.under(Some(name)));
        }
        self.at = 0;
        if let Some(ex) = self.export.as_mut() {
            ex.doubt_names(&names_at, all);
        }
        for (k, n) in [(LINKED_NAMES, names), (LINKED_WRITES, takes + kept), (LINKED_TAKES, takes), (LINKED_KEPT, kept)] {
            if n > 0 {
                self.note(k, n);
            }
        }
        if let Some((_, first)) = first {
            self.note(&format!("{LINKED_FIRST}{first}"), 1);
        }
    }

    /// A call no op covers, noted by name when it names a path under a root (the man page's
    /// "dropped and counted by name"); an `io_uring_setup` always, since the I/O of its ring
    /// is not in an strace, unless the trace holds the ring's requests (an eBPF capture's,
    /// its header's format 1 and on).
    fn not_counted(&mut self, tid: i64, name: &str, a: &[String]) {
        let hit = match name {
            "io_uring_setup" => self.format == 0,
            "sync" => true,
            // a name of no file
            "memfd_create" => false,
            _ if MAPPING_CALLS.contains(&name) => self.on_a_root_mapping(name, a),
            _ => self.names_a_root_path(tid, a) || self.names_a_root_fd(tid, name, a),
        };
        if hit && self.instance(tid).is_some() {
            self.note(&format!("not_counted:{name}"), 1);
        }
    }

    /// A copy the kernel made of `n` bytes (`copy_file_range`, `sendfile`, `splice`): not counted,
    /// and the position of each descriptor given no offset moved by it, so the calls after it are
    /// where they were, each exported with its offset, the runner not making the copy (2026-12-30).
    fn copied(&mut self, tid: i64, name: &str, a: &[String], n: i64) {
        // each end's descriptor and, where it takes one, its offset's place; the output's last
        let ends = match name {
            "copy_file_range" | "splice" => [(0, Some(1)), (2, Some(3))],
            "sendfile" | "sendfile64" => [(1, Some(2)), (0, None)],
            _ => return,
        };
        // a file copied into itself is read on into what the call wrote: of it the first byte alone was there
        let [from, to] = ends.map(|(d, _)| a.get(d).map(|x| fd_arg(x)).unwrap_or((None, None))).map(|(fd, path)| {
            let f = self.file(tid, fd, path.as_deref());
            path.or_else(|| f.and_then(|f| f.borrow().path()))
        });
        let held = if from.is_some() && from == to { 1 } else { n };
        for (k, (d, o)) in ends.into_iter().enumerate() {
            let (fd, path) = a.get(d).map(|x| fd_arg(x)).unwrap_or((None, None));
            let Some(f) = self.file(tid, fd, path.as_deref()) else { continue };
            // `[5] => [15]`, or an address
            let given = o.and_then(|i| a.get(i)).map(String::as_str).filter(|x| *x != "NULL");
            let at = match given {
                None => Some(f.borrow().pos),
                Some(x) => x.strip_prefix('[').and_then(|x| x.split(']').next()).and_then(int0),
            };
            if k == 0 {
                self.held_bytes(Some(&f), path.as_deref(), held, false);
            } else {
                if let (Some(oid), Some(ex)) = (f.borrow().oid, self.export.as_mut()) {
                    ex.changed(oid, path.as_deref());
                }
                match (at, f.borrow().size()) {
                    (Some(at), Some(s)) if at >= 0 => {
                        // of a file not made here, what was there is not known
                        if s.get().is_some() && self.under(f.borrow().path().as_deref()).is_some() {
                            s.copied(at, at + n, ["copy_file_range", "splice"].into_iter().find(|c| *c == name).unwrap_or("sendfile"));
                        }
                        s.size.set(s.get().map(|e| e.max(at + n)));
                    }
                    _ => f.borrow().size().iter().for_each(|s| s.set(None)),
                }
            }
            if given.is_none() {
                let mut f = f.borrow_mut();
                f.pos += n;
                match (f.oid, self.export.as_mut()) {
                    (Some(oid), Some(ex)) => ex.pin(oid),
                    // a synthesized open yet to come
                    _ => f.came_in = true,
                }
            }
        }
    }

    /// Whether a call naming an address range (`a[0]`, `a[1]`) is on a mapping of a file under
    /// a root, the ranges kept as the kernel does: `munmap` takes its range out of them, and a
    /// successful `mremap` moves the mapping it names to the address it returned. Address
    /// spaces are not told apart: a range is the last mapping of a root file there.
    fn on_a_root_mapping(&mut self, name: &str, a: &[String]) -> bool {
        let (Some(addr), Some(len)) = (a.first().and_then(|t| address(t)), a.get(1).and_then(|t| int0(t)).filter(|&l| l > 0)) else { return false };
        let end = addr.saturating_add(len as u64);
        // the ranges of one address space never overlap, so the scan down from `end` stops at
        // the first that ends at or before `addr`
        let over: Vec<(u64, u64)> = self.maps.range(..end).rev().take_while(|(&s, &l)| s.saturating_add(l) > addr).map(|(&s, &l)| (s, l)).collect();
        if over.is_empty() {
            return false;
        }
        match name {
            "munmap" => {
                for (s, l) in &over {
                    self.maps.remove(s);
                    if *s < addr {
                        self.maps.insert(*s, addr - s);
                    }
                    if s.saturating_add(*l) > end {
                        self.maps.insert(end, s.saturating_add(*l) - end);
                    }
                }
            }
            "mremap" => {
                if let (Some(new), Some(n)) = (self.ret_addr, a.get(2).and_then(|t| int0(t)).filter(|&n| n > 0)) {
                    for (s, _) in &over {
                        self.maps.remove(s);
                    }
                    self.maps.insert(new, n as u64);
                }
            }
            _ => {}
        }
        true
    }

    /// Whether a descriptor of the call that prints no path (a trace without `-y`) is of a file
    /// under a root, by the open the trace shows (RC5: such a call was not noted).
    fn names_a_root_fd(&mut self, tid: i64, name: &str, a: &[String]) -> bool {
        fds_of(name).iter().any(|&i| {
            let Some((Some(fd), None)) = a.get(i).map(|t| fd_arg(t)) else { return false };
            let p = self.table(tid).borrow().get(&fd).and_then(|f| f.borrow().path());
            self.under(p.as_deref()).is_some()
        })
    }

    /// Whether arguments name a path under a root: a descriptor's `<path>`, inside a struct or
    /// an array too; a string first, after a directory descriptor, or absolute after another
    /// path, as a path argument stands (never a buffer's bytes elsewhere).
    fn names_a_root_path(&mut self, tid: i64, a: &[String]) -> bool {
        let mut after_path = false;
        for (i, t) in a.iter().enumerate() {
            let t = t.split_once('=').filter(|(k, _)| is_field(k)).map_or(t.as_str(), |(_, v)| v);
            let was = std::mem::take(&mut after_path);
            if t.starts_with('{') || t.starts_with('[') {
                let inner = &t[1..t.len().saturating_sub(1).max(1)];
                if self.names_a_root_path(tid, &split_args(inner)) {
                    return true;
                }
                continue;
            }
            if let (_, Some(p)) = fd_arg(t) {
                if self.under(Some(&p)).is_some() {
                    return true;
                }
                after_path = p.starts_with('/');
                continue;
            }
            let Some(p) = c_string(t).filter(|p| !p.is_empty() && !truncated(t)) else { continue };
            let dir = i.checked_sub(1).and_then(|j| fd_arg(&a[j]).1).filter(|d| d.starts_with('/'));
            let full = if p.starts_with('/') && (i == 0 || dir.is_some() || was) {
                p
            } else if let Some(d) = dir {
                join(&d, &p)
            } else if i == 0 {
                match self.cwd_of(tid) {
                    Some(c) => join(&c, &p),
                    None => continue,
                }
            } else if a[i - 1] == "AT_FDCWD" || matches!(fd_arg(&a[i - 1]), (Some(fd), None) if self.table(tid).borrow().contains_key(&fd)) {
                // the directory by its open, or the working one: a trace without `-y`
                match self.resolved(tid, Some(&a[i - 1]), Some(p)) {
                    Some(f) => f,
                    None => continue,
                }
            } else {
                continue;
            };
            if self.under(Some(&full)).is_some() {
                return true;
            }
            after_path = true;
        }
        false
    }

    // ---- names

    /// The name in its directory at `path`, made if the trace has not shown it.
    fn name(&mut self, path: &str) -> NameRef {
        let k = name_key(path);
        if let Some(n) = self.names.get(k.as_str()) {
            return n.clone();
        }
        if self.names.len() >= 1024.max(2 * self.names_kept) {
            self.names.retain(|_, n| Rc::strong_count(n) > 1 || n.borrow().size.get().is_some() || !n.borrow().size.left.borrow().is_empty() || Rc::strong_count(&n.borrow().size) > 1);
            self.names_kept = self.names.len();
        }
        let k: Rc<str> = k.into();
        let n = Rc::new(RefCell::new(Name { path: k.clone(), was: None, gone: false, size: Rc::default() }));
        self.names.insert(k, n.clone());
        n
    }

    /// `path` is out of its directory (an `unlink`, a `rmdir`): a file made there after is another.
    fn unname(&mut self, path: &str) {
        if let Some(n) = self.names.remove(name_key(path).as_str()) {
            self.bury(n);
        }
    }

    fn bury(&mut self, n: NameRef) {
        if Rc::strong_count(&n) > 1 {
            n.borrow_mut().gone = true;
            self.gone.push(Rc::downgrade(&n));
        }
    }

    /// The names at `path` and below it, taken out of their directories.
    fn take_names(&mut self, path: &str) -> Vec<NameRef> {
        let (lo, hi) = (format!("{path}/"), format!("{path}0"));
        let below: Vec<Rc<str>> = self.names.range::<str, _>((std::ops::Bound::Included(lo.as_str()), std::ops::Bound::Excluded(hi.as_str()))).map(|(k, _)| k.clone()).collect();
        self.names.remove(path).into_iter().chain(below.iter().filter_map(|k| self.names.remove(k)).collect::<Vec<_>>()).collect()
    }

    /// A hard link made: another name of `from`'s file.
    fn link_name(&mut self, from: &str, to: &str) {
        let size = self.name(from).borrow().size.clone();
        self.unname(to);
        self.name(to).borrow_mut().size = size;
    }

    /// Whether the two paths are two names of one file: a rename of one to the other does nothing.
    fn one_file(&self, a: &str, b: &str) -> bool {
        match (self.names.get(a), self.names.get(b)) {
            (Some(a), Some(b)) => Rc::ptr_eq(&a.borrow().size, &b.borrow().size),
            _ => false,
        }
    }

    /// A rename done: what `from` named, and all below it, is at `to`; what `to` named is gone,
    /// or, under `exchange`, at `from`.
    fn rename_names(&mut self, from: Option<String>, to: Option<String>, exchange: bool) {
        // a path the trace does not resolve says nothing of the names
        let (from, to) = match (from, to) {
            (Some(f), Some(t)) => (name_key(&f), name_key(&t)),
            (_, Some(t)) => return self.unname(&t),
            _ => return,
        };
        if from == to || self.one_file(&from, &to) {
            return;
        }
        let there = self.take_names(&to);
        let here = self.take_names(&from);
        self.gone.retain(|n| {
            let Some(n) = n.upgrade() else { return false };
            let mut n = n.borrow_mut();
            let at = moved(&n.path, &from, &to).filter(|_| *n.path != *from).or_else(|| moved(&n.path, &to, &from).filter(|_| exchange && *n.path != *to));
            if let Some(p) = at {
                n.was = Some(std::mem::replace(&mut n.path, p.into()));
            }
            true
        });
        let mut put = |names: Vec<NameRef>, from: &str, to: &str| {
            for n in names {
                let p: Rc<str> = moved(&n.borrow().path, from, to).unwrap().into();
                let was = std::mem::replace(&mut n.borrow_mut().path, p.clone());
                n.borrow_mut().was = Some(was);
                self.names.insert(p, n);
            }
        };
        put(here, &from, &to);
        if exchange {
            put(there, &to, &from);
        } else {
            there.into_iter().for_each(|n| self.bury(n));
        }
    }

    /// A rename's two paths, whatever the roots, and whether it exchanges them.
    fn rename_paths(&mut self, tid: i64, name: &str, a: &[String]) -> (Option<String>, Option<String>, bool) {
        let at = |d: Option<usize>, p: usize| (d.and_then(|d| a.get(d)).cloned(), a.get(p).and_then(|x| c_string(x)));
        let ((d, p), (e, q)) = if name == "rename" { (at(None, 0), at(None, 1)) } else { (at(Some(0), 1), at(Some(2), 3)) };
        let from = self.resolved(tid, d.as_deref(), p);
        let to = self.resolved(tid, e.as_deref(), q);
        (from, to, name == "renameat2" && a.get(4).is_some_and(|f| f.contains("RENAME_EXCHANGE")))
    }

    /// The renames begun and not yet shown to return, `done` here already (`renamed`) or not, by task:
    /// every pass and every export of a trace takes the same one.
    fn renames_begun(&mut self, done: bool) -> Vec<(i64, (Option<String>, Option<String>, bool))> {
        let begun = |(t, p): &(&i64, &(String, String, Option<f64>))| matches!(p.0.as_str(), "rename" | "renameat" | "renameat2") && self.renamed.contains(t) == done;
        let mut begun: Vec<(i64, String, String)> = self.pending.iter().filter(begun).map(|(t, p)| (*t, p.0.clone(), p.1.clone())).collect();
        begun.sort_unstable();
        begun.into_iter().map(|(t, name, head)| (t, self.rename_paths(t, &name, &split_args(&head[name.len() + 1..])))).collect()
    }

    /// A descriptor of the file at `old` printed as `new`: whether a rename some thread has begun
    /// and the trace not yet shown return explains it, which is then done here.
    fn rename_seen(&mut self, old: &str, new: &str) -> bool {
        for (t, (from, to, exchange)) in self.renames_begun(false) {
            let (Some(f), Some(o)) = (from.as_deref().map(name_key), to.as_deref().map(name_key)) else { continue };
            if moved(old, &f, &o).as_deref() == Some(new) || (exchange && moved(old, &o, &f).as_deref() == Some(new)) {
                self.rename_names(from, to, exchange);
                self.renamed.insert(t);
                return true;
            }
        }
        false
    }

    /// The working directory of `tid`, when the trace or `--cwd` gives it.
    fn cwd_of(&self, tid: i64) -> Option<String> {
        self.cwds.get(&tid).and_then(|c| c.borrow().as_ref().map(|n| n.borrow().path.to_string())).or_else(|| self.cwd.as_deref().map(|c| self.real(c))).filter(|c| !c.is_empty())
    }

    /// `path` with every symbolic link the trace made undone as the kernel does, its last name's
    /// too where `last`.
    fn through(&self, path: String, last: bool) -> String {
        if self.made_links.is_empty() || !path.starts_with('/') {
            return path;
        }
        let parts = |p: &str| p.split('/').rev().map(str::to_string).collect::<Vec<_>>();
        let (mut at, mut left, mut followed) = (String::new(), parts(&path), 0);
        while let Some(c) = left.pop() {
            match c.as_str() {
                "" | "." => {}
                ".." => at.truncate(at.rfind('/').unwrap_or(0)),
                _ => {
                    let next = format!("{at}/{c}");
                    match self.made_links.get(&next).filter(|_| (last || !left.is_empty()) && followed < 40) {
                        Some(to) => {
                            followed += 1;
                            if to.starts_with('/') {
                                at.clear();
                            }
                            left.extend(parts(to));
                        }
                        None => at = next,
                    }
                }
            }
        }
        if at.is_empty() { "/".into() } else { at }
    }

    /// What a rename from `from` to `to` that was done, or a removal of `from`, does to the links
    /// the trace made: each there and below it goes with it, and one at the new name is gone.
    fn links_moved(&mut self, from: &str, to: Option<&str>, exchange: bool) {
        let mut take = |p: &str| under(&self.made_links, p).into_iter().map(|k| { let v = self.made_links.remove(&k).unwrap(); (k, v) }).collect::<Vec<_>>();
        let (here, there) = (take(from), to.map(&mut take).unwrap_or_default());
        let Some(to) = to else { return };
        self.links_made.extend(here.iter().filter_map(|(k, _)| moved(k, from, to)));
        self.made_links.extend(here.into_iter().filter_map(|(k, v)| Some((moved(&k, from, to)?, v))));
        if exchange {
            self.made_links.extend(there.into_iter().filter_map(|(k, v)| Some((moved(&k, to, from)?, v))));
        }
    }

    fn resolve(&mut self, tid: i64, dirfd_tok: Option<&str>, path: Option<String>) -> Option<String> {
        let known = path.is_some();
        let p = self.resolved(tid, dirfd_tok, path);
        if known && p.is_none() {
            self.note("relative_paths_skipped", 1);
        }
        p
    }

    /// `resolve`, with nothing noted, through the links the trace made in all but its last name. A link is undone in the whole name, never in a part: the
    /// name may be relative to a directory above the link's end (RC6).
    fn resolved(&mut self, tid: i64, dirfd_tok: Option<&str>, path: Option<String>) -> Option<String> {
        let path = no_more_at_a_nul(path?);
        if path.starts_with('/') {
            return Some(self.through(if self.at == 0 { path } else { self.real(&path) }, false));
        }
        if !self.tables.contains_key(&tid) {
            // its parent's directory, though its first call names no descriptor
            self.by_clone(tid);
        }
        let mut base = None;
        if let Some(tok) = dirfd_tok {
            let (fd, b) = fd_arg(tok);
            base = b;
            if base.is_none() {
                if let Some(fd) = fd {
                    base = self.table(tid).borrow().get(&fd).and_then(|f| f.borrow().path());
                }
            }
        }
        let p = join(&base.or_else(|| self.cwd_of(tid))?, &path);
        Some(self.through(if self.at == 0 { p } else { self.real(&p) }, false))
    }

    /// A call refused (`ENOENT`) for the empty name, one of its `names` (each after its directory):
    /// it named nothing, never the working directory, so it is not counted and not exported, and
    /// noted where that directory, or its other name, is under a root. With `AT_EMPTY_PATH` the
    /// empty name is the descriptor.
    fn on_no_name(&mut self, tid: i64, op: &str, a: &[String], names: &[(Option<usize>, usize)], err: Option<&str>) -> bool {
        let name = |i: usize| a.get(i).filter(|x| !truncated(x)).and_then(|x| c_string(x));
        if err != Some("ENOENT") || !names.iter().any(|n| name(n.1).as_deref() == Some("")) || a.iter().any(|x| x.contains("AT_EMPTY_PATH")) {
            return false;
        }
        let under = names.iter().any(|&(d, i)| {
            let p = self.resolved(tid, d.and_then(|d| a.get(d)).map(String::as_str), name(i));
            self.under(p.as_deref()).is_some()
        });
        if under && self.instance(tid).is_some() {
            match self.export.as_mut() {
                Some(ex) => {
                    ex.note("calls_not_exported", 1);
                    ex.note(&format!("not_exported:{op}:the empty name"), 1);
                }
                None => self.note(&format!("not_counted:{op}:the empty name"), 1),
            }
        }
        true
    }

    // ---- processes

    fn set_table(&mut self, tid: i64, t: Table) {
        if self.tables.insert(tid, t).is_none() {
            self.order.push(tid);
            self.nodes.insert(node(tid));
        }
    }

    /// `tid` has ended (`+++ exited`, `+++ killed`): what is kept of it goes, or, with requests
    /// of its own in flight (an `io_uring` or a POSIX AIO request ends after the thread that
    /// issued it), goes when the last is done.
    fn ended(&mut self, tid: i64) {
        for l in self.unborn.values_mut() {
            l.retain(|p| *p != tid);
        }
        if !self.cloned.remove(&tid) {
            // the clone that made it may return after this, and makes nothing then
            let by: Vec<i64> = self.pending.iter().filter(|(p, c)| CLONES.contains(&c.0.as_str()) && **p != tid && node(**p) == node(tid)).map(|(p, _)| *p).collect();
            if !by.is_empty() {
                self.unborn.insert(tid, by);
            }
        }
        self.unborn.retain(|_, l| !l.is_empty());
        self.untold |= self.pending.remove(&tid).is_some_and(|c| alters(&c.0, &c.1));
        self.closing.remove(&tid);
        self.renamed.remove(&tid);
        self.serving.remove(&tid);
        if self.in_flight(tid) {
            self.ending.insert(tid);
        } else {
            self.forget(tid);
        }
    }

    fn in_flight(&self, tid: i64) -> bool {
        self.uring.has(tid) || self.paio.has(tid)
    }

    /// Those ended whose last request is done.
    fn forget_done(&mut self) {
        while let Some(t) = self.uring.idle.pop().or_else(|| self.paio.idle.pop()) {
            if self.ending.contains(&t) && !self.in_flight(t) {
                self.forget(t);
            }
        }
    }

    /// The table, the directory, and the lane of a task that has ended, so another of its
    /// number begins with its own parent's. Its place in the tree is kept where instances are
    /// told by it (`--instance-root`), and the table of a task no clone was shown for where
    /// another thread sharing it, its clone not shown either, may look for it (`file`).
    fn forget(&mut self, tid: i64) {
        self.ending.remove(&tid);
        self.cwds.remove(&tid);
        let heir = self.heirs.remove(&tid);
        if let Some(t) = self.tables.remove(&tid) {
            self.order.retain(|x| *x != tid);
            if heir || !self.parent.contains_key(&tid) {
                self.heirs.extend(self.order.iter().find(|x| Rc::ptr_eq(&self.tables[x], &t)));
            }
            if !self.parent.contains_key(&tid) && Rc::strong_count(&t) == 1 && !t.borrow().is_empty() {
                self.kept += 1;
                let k = -(node(tid) * crate::capset::PIDS_A_RANK + self.kept);
                self.tables.insert(k, t);
                self.order.push(k);
            }
        }
        if self.instance_roots.is_empty() {
            self.parent.remove(&tid);
        }
        if let Some(ex) = self.export.as_mut() {
            ex.lane_ended(tid);
        }
    }

    fn table(&mut self, tid: i64) -> Table {
        if let Some(t) = self.tables.get(&tid) {
            return t.clone();
        }
        self.adopt(tid)
    }

    /// A tid seen before its `clone` returned: the child of the one unfinished `clone` of its
    /// own node, if there is exactly one.
    fn by_clone(&mut self, tid: i64) -> Option<Table> {
        let waiting: Vec<(i64, String, String)> = self
            .pending
            .iter()
            .filter(|(p, pend)| CLONES.contains(&pend.0.as_str()) && **p != tid && node(**p) == node(tid))
            .map(|(p, pend)| (*p, pend.0.clone(), pend.1.clone()))
            .collect();
        if waiting.len() == 1 {
            let (p, name, body) = &waiting[0];
            return Some(self.child(*p, tid, name, body));
        }
        None
    }

    /// A tid with no table: `by_clone`'s, or one with no `clone` in the trace.
    fn adopt(&mut self, tid: i64) -> Table {
        if let Some(t) = self.by_clone(tid) {
            return t;
        }
        // the first process of a node (a capture set's node's root; one trace's first) needs no clone
        if self.nodes.contains(&node(tid)) {
            self.note("threads_without_clone", 1);
        }
        let t: Table = Rc::new(RefCell::new(HashMap::new()));
        self.set_table(tid, t.clone());
        t
    }

    /// `child`, made by `parent`'s call `name` with the arguments `args`.
    fn child(&mut self, parent: i64, child: i64, name: &str, args: &str) -> Table {
        let ptable = self.table(parent);
        let old = self.tables.get(&child).cloned();
        if let Some(o) = &old {
            if self.parent.get(&child) == Some(&parent) {
                return o.clone();
            }
        }
        let t = if shares(name, args, "CLONE_FILES") { ptable } else { Rc::new(RefCell::new(ptable.borrow().clone())) };
        if let Some(o) = old {
            let entries: Vec<(i64, FileRef)> = o.borrow().iter().map(|(k, v)| (*k, v.clone())).collect();
            t.borrow_mut().extend(entries);
        }
        self.set_table(child, t.clone());
        if let Some(ex) = &mut self.export {
            ex.cloned(child, parent, shares(name, args, "CLONE_THREAD"));
        }
        if !self.instance_roots.is_empty() && self.parent.contains_key(&child) {
            // another task had this number: its children's instances are told by it, not by this one
            let its: Vec<i64> = self.parent.iter().filter(|(_, p)| **p == child).map(|(t, _)| *t).collect();
            its.into_iter().for_each(|t| {
                self.instance(t);
            });
        }
        self.parent.insert(child, parent);
        self.instance_of.remove(&child);
        let cwd = self.cwds.entry(parent).or_default().clone();
        // a directory the child changed to before the trace showed whose child it is
        let own = self.cwds.get(&child).and_then(|c| c.borrow().clone());
        if shares(name, args, "CLONE_FS") {
            if own.is_some() {
                *cwd.borrow_mut() = own;
            }
            self.cwds.insert(child, cwd);
        } else {
            let at = own.or_else(|| cwd.borrow().clone());
            self.cwds.insert(child, Rc::new(RefCell::new(at)));
        }
        t
    }

    /// The instance `tid` belongs to: 0 when the trace is one instance, else the
    /// `--instance-root` at or above it, or `None` when there is none.
    fn instance(&mut self, tid: i64) -> Option<i64> {
        if self.instance_roots.is_empty() {
            return Some(0);
        }
        if let Some(i) = self.instance_of.get(&tid) {
            return *i;
        }
        let mut t = Some(tid);
        let mut seen = std::collections::HashSet::new();
        while let Some(x) = t {
            if self.instance_roots.contains(&x) || !seen.insert(x) {
                break;
            }
            if let Some(i) = self.instance_of.get(&x) {
                t = *i;
                break;
            }
            t = self.parent.get(&x).copied();
        }
        let out = t.filter(|x| self.instance_roots.contains(x));
        self.instance_of.insert(tid, out);
        out
    }

    /// A file opened outside the roots that a rename brought under one: its open is not in what
    /// is counted and exported, so it is held as a descriptor from before the trace is.
    fn settle(&mut self, f: &FileRef) {
        if !f.borrow().outside {
            return;
        }
        let path = f.borrow().path();
        let Some(p) = self.under(path.as_deref()) else { return };
        let mut f = f.borrow_mut();
        (f.outside, f.held, f.came_in) = (false, true, true);
        f.opened = Some(p.as_str().into());
        f.file = self.metrics.as_mut().map(|m| m.m.file(&p));
    }

    /// A descriptor at `path` the trace shows no open of: held from before it began, its position
    /// taken as 0.
    fn hold(&mut self, path: &str) -> FileRef {
        let f = new_file(Some(self.name(path)), 0, false);
        f.borrow_mut().held = true;
        self.led(0, None, path, false);
        if let Some(p) = self.under(Some(path)) {
            f.borrow_mut().opened = Some(p.as_str().into());
            f.borrow_mut().file = self.metrics.as_mut().map(|m| m.m.file(&p));
            self.note("descriptors_without_open", 1);
        }
        f
    }

    /// Whether `tid`, its table empty, whose first descriptor is `fd` of `g`, a file of the table
    /// `of`, is a thread that shares it, its clone not shown. Not where the trace shows whose child
    /// it is, or may once a clone that can be its own returns (the caller has `g`): its table is then
    /// what that clone made it. A file held from before the trace may be two processes', so then
    /// no unfinished clone may be, and one that shares `of` must have no clone shown either.
    fn shares_unshown(&self, tid: i64, fd: i64, g: &FileRef, of: &Table) -> bool {
        let held = g.borrow().held;
        let has = |p: &i64| self.tables.get(p).is_some_and(|t| t.borrow().get(&fd).is_some_and(|f| Rc::ptr_eq(f, g)));
        let unshown = |t: &i64| Rc::ptr_eq(&self.tables[t], of) && (!self.cloned.contains(t) || self.heirs.contains(t));
        !self.cloned.contains(&tid)
            && !self.pending.iter().any(|(p, c)| CLONES.contains(&c.0.as_str()) && *p != tid && node(*p) == node(tid) && (held || has(p)))
            && (!held || self.order.iter().any(unshown))
    }

    /// The open file behind `fd` as `tid` sees it. The `-yy` path wins over a stale table.
    fn file(&mut self, tid: i64, fd: Option<i64>, path: Option<&str>) -> Option<FileRef> {
        let fd = fd?;
        let table = self.table(tid);
        let f = table.borrow().get(&fd).cloned();
        if let Some(f) = &f {
            let known = path.is_none_or(|p| f.borrow().is_at(p)) || {
                let old = f.borrow().path();
                old.zip(path).is_some_and(|(old, new)| self.rename_seen(&old, new))
            };
            if known {
                self.settle(f);
                return Some(f.clone());
            }
        }
        let path = path?;
        // not this thread's open: a thread sharing another's table, traced without `clone`; the
        // whole table is one where that is so (`shares_unshown`), and only the file else, for two
        // processes may hold one descriptor (RC7: Python's `fstat` of its standard input)
        for t in self.order.clone() {
            if node(t) != node(tid) {
                continue;
            }
            let other = self.tables[&t].clone();
            let g = other.borrow().get(&fd).cloned();
            if let Some(g) = g {
                if g.borrow().name.as_ref().is_some_and(|n| *n.borrow().path == *path) && !Rc::ptr_eq(&other, &table) {
                    if table.borrow().is_empty() && self.shares_unshown(tid, fd, &g, &other) {
                        for t2 in self.order.clone() {
                            if Rc::ptr_eq(&self.tables[&t2], &table) {
                                self.tables.insert(t2, other.clone());
                            }
                        }
                    } else {
                        table.borrow_mut().insert(fd, g.clone());
                    }
                    return Some(g);
                }
            }
        }
        let f = self.hold(path);
        table.borrow_mut().insert(fd, f.clone());
        Some(f)
    }

    // ---- the stream

    pub fn feed(&mut self, input: impl BufRead) -> Result<()> {
        for_each_line(input, |line| self.feed_line(line))
    }

    /// One line of the trace, counted as read; the error a call raised, if any.
    pub fn feed_line(&mut self, line: &str) -> Result<()> {
        self.seen.lines += 1;
        self.line(line);
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn m(&mut self) -> Option<&mut TraceMetrics> {
        self.metrics.as_mut()
    }

    /// A clock time, seconds since its midnight, on the trace's own days: one more than twelve
    /// hours before the latest is the next day's, and one that a line a little out of order (up
    /// to an hour) puts back before the last midnight is the day before's. A step back in
    /// between is the clock's, left as it is; a quiet time near a day or longer cannot be told.
    fn on_its_day(&mut self, clock: f64) -> f64 {
        const DAY: f64 = 86_400.0;
        let v = clock + self.midnights;
        let Some(latest) = self.latest else {
            self.latest = Some(v);
            return v;
        };
        if v < latest - DAY / 2.0 {
            self.midnights += DAY;
            self.latest = Some(v + DAY);
            v + DAY
        } else if v - DAY > latest - 3600.0 {
            v - DAY
        } else {
            self.latest = Some(latest.max(v));
            v
        }
    }

    pub fn line(&mut self, line: &str) {
        let line = line.strip_suffix('\n').unwrap_or(line);
        // a trace that went through a tool that ends lines `\r\n`; strace prints no bare `\r`
        let line = line.strip_suffix('\r').unwrap_or(line);
        let (tid, ts_text, body) = prefix(line);
        if !self.links.is_empty() {
            self.at = self.links.iter().position(|(n, _)| *n == node(tid)).map_or(0, |k| k + 1);
        }
        let mut ts = None;
        if let Some(t) = ts_text {
            let mut v = seconds(t);
            if let Some(ex) = self.export.as_mut().filter(|_| !t.contains('.')) {
                ex.note(crate::export::WHOLE_SECONDS, 1);
            }
            if t.contains(':') {
                v = self.on_its_day(v);
            } else if v < 1e6 {
                // `-r`: relative to the previous line
                self.clock += v;
                v = self.clock;
            }
            ts = Some(v);
        }
        if let Some(ex) = &mut self.export {
            ex.now = ts;
        }
        if !self.uring_batch.is_empty() && !body.starts_with("aeiou_uring_sqe(") {
            self.flush_uring(tid);
        }
        if body.starts_with("+++") {
            if let Some(m) = self.m() {
                m.end_context(tid);
            }
            self.end_chain(tid);
            if body.starts_with("+++ exited") || body.starts_with("+++ killed") {
                self.ended(tid);
            } else if let Some(n) = body.strip_prefix("+++ superseded by execve in pid ").and_then(|r| r.split(' ').next()).and_then(|n| n.parse::<i64>().ok()) {
                // the thread that called it goes on as this one, its process's first
                self.ended(node(tid) * crate::capset::PIDS_A_RANK + n);
            }
            return;
        }
        if self.ending.contains(&tid) && !body.starts_with("aeiou_") && !body.starts_with("---") {
            // its number is another's already
            self.forget(tid);
        }
        if let Some(r) = body.strip_prefix("--- aeiou: trace format ") {
            // the eBPF source's header: the format's version and the record kinds it may hold
            let v: u64 = r.split([',', ' ']).next().and_then(|n| n.parse().ok()).unwrap_or(0);
            self.format = v;
            self.aio_records = r.split_once(", records ").is_some_and(|(_, k)| k.split(' ').any(|k| k == "aeiou_aio_complete"));
            if v > TRACE_FORMAT {
                self.note("trace_format_newer", v);
            }
            return;
        }
        if body.starts_with("--- aeiou: faults: ") {
            // the eBPF source's mark that its fault-around check was waived (ebpf_text.rs), noted
            // with the first fault counted: a trace with none under the roots is a call trace
            self.first_touch_unseen = Some(false);
            return;
        }
        if let Some(r) = body.strip_prefix("--- aeiou: ") {
            // the eBPF source's mark where its ring buffer lost records (capture.rs)
            if let Some(n) = r.split(' ').next().and_then(|n| n.parse().ok()).filter(|_| r.contains(" event(s) lost")) {
                self.note(EVENTS_LOST, n);
            }
            return;
        }
        if body.starts_with("---") || body.is_empty() {
            return;
        }
        let call = match resumed(body) {
            Some((name, rest)) => Some((name, rest)),
            None => body.find('(').map(|i| (&body[..i], &body[i..])),
        };
        if let Some(k) = call.and_then(|(name, args)| printed(name, args)) {
            self.note(k, 1);
        }
        let mut issued = ts;
        let owned: String;
        let mut body = body;
        let is_resumed = match resumed(body) {
            Some((name, rest)) => {
                let Some(pend) = self.pending.remove(&tid) else { return };
                if pend.0 != name {
                    return;
                }
                owned = format!("{}{}", pend.1, rest);
                body = &owned;
                issued = pend.2;
                true
            }
            None => false,
        };
        if let Some(a) = body.split_once('(').filter(|(name, _)| !is_resumed && !name.starts_with("aeiou_")).map(|b| b.1) {
            if let Some(d) = a.strip_prefix("AT_FDCWD<").filter(|d| d.starts_with('/')).and_then(|d| d.split('>').next()) {
                self.stands_at(tid, &fd_path(d), true);
            } else if body.starts_with("getcwd(\"/") {
                if let Some(d) = split_args(a).first().filter(|d| !truncated(d)).and_then(|d| c_string(d)) {
                    self.stands_at(tid, &d, false);
                }
            }
        }
        if body.starts_with("io_uring_") && self.format == 0 {
            self.rings |= ring_works(body);
        }
        if !is_resumed && body.ends_with(UNFINISHED) {
            let name = body.split('(').next().unwrap_or("");
            let head = &body[..body.len() - UNFINISHED.len()];
            if handled(name) || may_name_a_path(name, head) {
                self.pending.insert(tid, (name.to_string(), head.to_string(), ts));
            }
            if name == "close" {
                // the kernel frees the descriptor as the close begins: another thread's open
                // can take it before this resumes
                let a = split_args(head.get(6..).unwrap_or("").trim_end());
                let (fd, path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
                let table = self.table(tid);
                let f = fd.and_then(|fd| table.borrow().get(&fd).cloned());
                if let Some(f) = f {
                    if path.as_deref().is_none_or(|p| f.borrow().is_at(p)) {
                        table.borrow_mut().remove(&fd.unwrap());
                        self.closing.insert(tid, f);
                    }
                }
            }
            return;
        }
        let Some(i) = body.find('(') else { return };
        if i == 0 {
            return;
        }
        let name = &body[..i];
        if !handled(name) {
            if let ("link" | "linkat", Some((k, r))) = (name, ret_split(body)) {
                if ret_token(&body[r..]).is_some_and(|t| t.0 == "0") {
                    let (d, p) = if name == "link" { (None, 0) } else { (Some(0), 1) };
                    let a = split_args(&body[i + 1..k]);
                    let at = |d: Option<usize>, p: usize| (d.and_then(|d| a.get(d)).cloned(), a.get(p).and_then(|x| c_string(x)).filter(|x| !x.is_empty()));
                    let ((d, p), (e, q)) = (at(d, p), at(d.map(|d| d + 2), 2 * p + 1));
                    if let (Some(from), Some(to)) = (self.resolved(tid, d.as_deref(), p), self.resolved(tid, e.as_deref(), q)) {
                        self.link_name(&from, &to);
                    }
                }
            }
            if let Some((k, r)) = ret_split(body).filter(|&(k, _)| may_name_a_path(name, &body[i..k])) {
                let args = split_args(&body[i + 1..k]);
                if let ("symlink" | "symlinkat", Some(to), Some("0")) = (name, args.first().and_then(|x| c_string(x)), ret_token(&body[r..]).map(|t| t.0)) {
                    let (d, p) = if name == "symlink" { (None, 1) } else { (args.get(1).map(String::as_str), 2) };
                    if let Some(at) = self.resolved(tid, d, args.get(p).and_then(|x| c_string(x))) {
                        self.made_links.insert(name_key(&at), to);
                        self.links_made.insert(name_key(&at));
                    }
                }
                // the path one of these named was there, which the export's `creates` is told
                let named = match name {
                    "link" | "chmod" | "chown" | "lchown" | "utime" | "utimes" => Some((None, 0)),
                    "linkat" | "fchmodat" | "fchmodat2" | "fchownat" | "utimensat" | "futimesat" => Some((args.first().map(String::as_str), 1)),
                    _ => None,
                };
                if let Some((d, p)) = named.filter(|_| self.export.is_some() && ret_token(&body[r..]).is_some_and(|t| t.0 == "0")) {
                    let p = self.resolved(tid, d, args.get(p).and_then(|x| c_string(x)).filter(|x| !x.is_empty()));
                    let p = p.filter(|p| !self.made_links.contains_key(p));
                    if let (Some(p), Some(ex)) = (self.under(p.as_deref()), self.export.as_mut()) {
                        ex.shown_at(&p);
                    }
                }
                self.untold |= alters(name, body) && ret_token(&body[r..]).is_some_and(|t| t.0 == "?");
                self.ret_addr = address(&body[r..]);
                self.not_counted(tid, name, &args);
                if let Some(n) = ret_token(&body[r..]).and_then(|t| int0(t.0)).filter(|n| *n > 0) {
                    self.copied(tid, name, &args, n);
                }
            }
            return;
        }
        let Some((k, r)) = ret_split(body) else { return };
        let ret_s = &body[r..];
        let Some((tok, tl)) = ret_token(ret_s) else { return };
        if tok == "?" {
            self.untold |= alters(name, body);
            // killed in it: how much it wrote is not told
            if WRITES.contains(&name) {
                if let Some(x) = split_args(&body[i + 1..k]).first() {
                    self.altered(tid, fd_arg(x));
                }
            }
            return;
        }
        let Some(ret) = int0(tok) else { return };
        let rest = &ret_s[tl..];
        let err = if ret < 0 {
            let r = rest.trim_start();
            let b = r.as_bytes();
            if b.first() == Some(&b'E') {
                let e = b[1..].iter().position(|c| !(c.is_ascii_uppercase() || c.is_ascii_digit())).map_or(b.len(), |p| p + 1);
                (e > 1).then(|| r[..e].to_string())
            } else {
                None
            }
        } else {
            None
        };
        let mut ret_path = None;
        if rest.starts_with('<') {
            let t = match rest.find(" <") {
                Some(j) => format!("{tok}{}", &rest[..j]),
                None => format!("{tok}{rest}"),
            };
            ret_path = fd_arg(&t).1;
        }
        let dur = ret_s.strip_suffix('>').and_then(|s| {
            let j = s.rfind('<')?;
            let d = &s[j + 1..];
            let (a, b) = d.split_once('.')?;
            (digits_only(a) && digits_only(b)).then(|| d.parse::<f64>().ok()).flatten()
        });
        let done = if is_resumed {
            ts
        } else {
            match (issued, dur) {
                (Some(t), Some(d)) => Some(t + d),
                _ => issued,
            }
        };
        self.tids.insert(tid);
        self.seen.calls += 1;
        let args = split_args(&body[i + 1..k]);
        self.ret_addr = address(ret_s);
        let name = name.to_string();
        if let Err(e) = self.call(tid, &name, &args, ret, ret_path, issued, done, err) {
            self.error = Some(e);
        }
    }

    // ---- faults on mappings (DESIGN_REVIEW.md §3.98 "Phase 4 step 2")

    /// An `aeiou_fault`: a run of a thread's faults on a file, counted apart from the calls, and
    /// not replayed (the export keeps a mapping as one read of its range, `mmap_as_read`).
    fn fault(&mut self, tid: i64, inst: Option<i64>, a: &[String], issued: Option<f64>) {
        let k = keyed(a);
        let Some(path) = k.get("path").and_then(|p| c_string(p)) else { return };
        let Some(p) = self.under(Some(&path)) else { return };
        if inst.is_none() {
            return;
        }
        let n = |key: &str| k.get(key).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        let count = n("count").max(0) as u64;
        if self.first_touch_unseen == Some(false) {
            self.first_touch_unseen = Some(true);
            self.note(FIRST_TOUCH_UNSEEN, 1);
        }
        if let Some(ex) = self.export.as_mut() {
            ex.note("faults_not_replayed", count);
        }
        if let Some(m) = self.metrics.as_mut() {
            m.faults.get_or_insert_with(Default::default).run(tid, &p, n("stride"), count, n("major").max(0) as u64, n("write") == 1, n("in_call") == 1, n("page").max(1) as u64, issued.unwrap_or(0.0), n("span_ns").max(0) as u64);
        }
    }

    // ---- io_uring (DESIGN_REVIEW.md §3.98)

    /// An `aeiou_uring_sqe`: the request held until its completion, a read or a write also in
    /// the thread's batch, the fan-out its `io_uring_enter` submits.
    fn uring_sqe(&mut self, tid: i64, inst: Option<i64>, a: &[String], issued: Option<f64>) {
        let args = keyed(a);
        let (Some(ring), Some(id), Some(op)) = (args.get("ring"), args.get("id"), args.get("op")) else { return };
        let key = (ring.clone(), id.clone());
        let op = op.strip_prefix("IORING_OP_").unwrap_or(op).to_string();
        let mut data = None;
        let mut cur = None;
        if let (Some(read), Some(inst)) = (uring_reads(&op), inst) {
            let (fd, path) = self.uring_file(&args);
            let f = self.file(tid, fd, path.as_deref());
            let fp = path.or_else(|| f.as_ref().and_then(|f| f.borrow().path()));
            if let Some(p) = self.under(fp.as_deref()) {
                let size = f.as_ref().and_then(|f| f.borrow().size());
                let int = |k: &str| args.get(k).and_then(|v| int0(v));
                let held = f.as_ref().and_then(|f| f.borrow().file);
                // a vectored request's length is its result's (the probe copies no iovec)
                let nbytes = int("len").unwrap_or(-1);
                let mut off = int("off").unwrap_or(-1);
                if off == -1 {
                    if let Some(f) = &f {
                        off = f.borrow().pos;
                        cur = Some(f.clone());
                    }
                }
                // an append goes to the end whatever its offset, and at the position moves that there
                let append = !read && (rwf_append(args.get("rw_flags").map(String::as_str)) || f.as_ref().is_some_and(|f| f.borrow().append));
                let end = if append { append_at(&size, nbytes) } else { None };
                off = end.unwrap_or(off);
                data = Some(Waiting { kind: if read { R } else { W }, inst, tid, path: run_path(&f, &p), file: held, size, off, nbytes, appended: end.is_some(), member: None });
                self.uring_batch.entry(tid).or_default().push(key.clone());
            }
        }
        if self.uring.insert(key, Uring { op, tid, issued, args, data, cur }).is_some() {
            self.note("uring_submissions_without_completion", 1);
        }
    }

    /// The descriptor and path a request names: `fd=` the descriptor (`-yy`'s form), `fixed=`
    /// a registered file's index with the path the converter resolved it to.
    fn uring_file(&self, args: &HashMap<String, String>) -> (Option<i64>, Option<String>) {
        let (fd, mut path) = args.get("fd").map(|v| fd_arg(v)).unwrap_or((None, None));
        if path.is_none() {
            path = args.get("fixed").and_then(|v| fd_arg(v).1);
        }
        (fd, path.filter(|p| !p.is_empty()))
    }

    /// The reads and writes `tid` submitted since its last other line, as one fan-out (and,
    /// exported, one `submit`, as an `io_submit`'s are).
    fn flush_uring(&mut self, tid: i64) {
        let Some(keys) = self.uring_batch.remove(&tid) else { return };
        if let Some(m) = self.metrics.as_mut() {
            *m.m.fan_out.entry(keys.len() as u64).or_insert(0) += 1;
        }
        if self.export.is_none() {
            return;
        }
        let mut mem = Vec::new();
        let mut at = Vec::new();
        let mut when: When = (tid, None, None);
        for k in &keys {
            let Some(u) = self.uring.of.get(k) else { continue };
            let Some(w) = &u.data else { continue };
            if u.cur.is_some() {
                // written at its completion, as the sequential call it is
                continue;
            }
            let kind = if w.kind == R { "read" } else { "write" };
            // what a submit cannot say: a length the record does not hold, results past the first
            let left_out = if w.nbytes < 0 {
                Some(format!("not_exported:{kind}v:length not traced"))
            } else if u.op == "READ_MULTISHOT" {
                Some(format!("not_exported:{kind}:multishot"))
            } else {
                None
            };
            if let Some(n) = left_out {
                let ex = self.export.as_mut().unwrap();
                ex.note("calls_not_exported", 1);
                ex.note(&n, 1);
                continue;
            }
            when.1 = when.1.or(u.issued);
            when.2 = u.issued;
            let (fd, path) = self.uring_file(&u.args);
            let (off, nbytes, appended) = (w.off, w.nbytes, w.appended);
            let f = self.file(tid, fd, path.as_deref()).or_else(|| path.map(|p| new_file(Some(self.name(&p)), 0, false)));
            if let Ok(Some(oid)) = self.oid_or_note(f.as_ref(), kind, when) {
                mem.push((kind, oid, off, nbytes));
                at.push(k.clone());
                if appended {
                    self.export.as_mut().unwrap().note("append_positions_resolved", 1);
                }
            }
        }
        if mem.is_empty() {
            return;
        }
        let members = self.export.as_mut().unwrap().submit(when, &mem);
        for (k, m) in at.into_iter().zip(members) {
            if let Some(w) = self.uring.of.get_mut(&k).and_then(|u| u.data.as_mut()) {
                w.member = Some(m);
            }
        }
    }

    /// An `aeiou_uring_cqe`: its request's read or write counted with the bytes it moved, an
    /// open, a close, or a sync counted as the call it does, and anything else on a root by its
    /// operation's name. A completion with `IORING_CQE_F_MORE` leaves its request in flight.
    #[allow(clippy::too_many_arguments)]
    fn uring_cqe(&mut self, _tid: i64, a: &[String], ret: i64, ret_path: Option<String>, done: Option<f64>, err: Option<&str>) -> Result<()> {
        let args = keyed(a);
        let (Some(ring), Some(id)) = (args.get("ring"), args.get("id")) else { return Ok(()) };
        let key = (ring.clone(), id.clone());
        let more = args.get("flags").is_some_and(|f| f.contains("IORING_CQE_F_MORE"));
        let Some(mut u) = self.uring.remove(&key) else {
            self.note("uring_completions_without_submission", 1);
            return Ok(());
        };
        if let Some(w) = &u.data {
            let n = if ret >= 0 { ret } else { 0 };
            // a request of no length the probe saw (vectored, or a buffer the kernel picks) is its result's
            let len = if w.nbytes < 0 || (w.nbytes == 0 && n > 0) { n } else { w.nbytes };
            self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, w.off, len, n)?;
            w.wrote(n);
            if let (Some(m), Some(ex)) = (w.member, self.export.as_mut()) {
                ex.member_ret(m, if ret >= 0 { json!(ret) } else { json!(err.unwrap_or("EIO")) });
            }
            if let Some(f) = u.cur.clone() {
                if n > 0 {
                    f.borrow_mut().pos = w.off + n;
                }
                let (kind, off, issued) = (if w.kind == R { "read" } else { "write" }, w.off, u.issued);
                if let Some(oid) = self.oid_or_note(Some(&f), kind, (u.tid, issued, done))? {
                    if w.appended {
                        self.export.as_mut().unwrap().appended(oid);
                    }
                    let ex = self.export.as_mut().unwrap();
                    ex.data((u.tid, issued, done), kind, oid, off, len, false, ret, err);
                    if w.kind == W {
                        ex.changed(oid, None);
                    }
                }
            }
            if more {
                let pos = u.cur.as_ref().map(|f| f.borrow().pos);
                let d = u.data.as_mut().unwrap();
                d.member = None;
                // the next result of a request at the position is where this one left it
                if let Some(p) = pos {
                    d.off = p;
                }
                self.uring.insert(key, u);
            }
            return Ok(());
        }
        let file = |k: &str| u.args.get(k).cloned();
        let call: Option<(&str, Vec<String>)> = match u.op.as_str() {
            "OPENAT" | "OPENAT2" if u.args.contains_key("file_slot") => {
                // installed in the ring's table, not the process's: no descriptor to follow
                let p = self.uring_open_path(&u);
                if self.under(p.as_deref()).is_some() {
                    self.note("uring_direct_opens_not_counted", 1);
                }
                None
            }
            "OPENAT" => Some(("openat", vec![file("dirfd").unwrap_or("AT_FDCWD".into()), file("path").unwrap_or_default(), file("flags").unwrap_or("O_RDONLY".into()), file("mode").unwrap_or("0".into())])),
            "OPENAT2" => Some((
                "openat2",
                vec![
                    file("dirfd").unwrap_or("AT_FDCWD".into()),
                    file("path").unwrap_or_default(),
                    format!("{{flags={}, mode={}, resolve={}}}", file("flags").unwrap_or("O_RDONLY".into()), file("mode").unwrap_or("0".into()), file("resolve").unwrap_or("0".into())),
                    "24".into(),
                ],
            )),
            "CLOSE" if !u.args.contains_key("file_slot") => file("fd").map(|f| ("close", vec![f])),
            "FSYNC" => {
                let data = u.args.get("fsync_flags").is_some_and(|f| f.contains("IORING_FSYNC_DATASYNC"));
                file("fd").map(|f| (if data { "fdatasync" } else { "fsync" }, vec![f]))
            }
            // as strace prints statx: on a descriptor (AT_EMPTY_PATH) an fstat, on a path a stat
            "STATX" => Some(("statx", vec![file("dirfd").unwrap_or("AT_FDCWD".into()), file("path").unwrap_or_default(), file("flags").unwrap_or("0".into()), file("mask").unwrap_or("0".into()), "0x1".into()])),
            _ => {
                let (fd, path) = self.uring_file(&u.args);
                if ret >= 0 && matches!(u.op.as_str(), "FALLOCATE" | "FTRUNCATE" | "SPLICE") {
                    self.altered(u.tid, (fd, path.clone()));
                }
                // an operation on paths the record does not hold: whether they are under a root is not known
                let pathless = matches!(u.op.as_str(), "RENAMEAT" | "UNLINKAT" | "MKDIRAT" | "SYMLINKAT" | "LINKAT" | "SETXATTR" | "GETXATTR");
                if (pathless || self.under(path.as_deref()).is_some()) && self.instance(u.tid).is_some() {
                    self.note(&format!("not_counted:aeiou_uring_sqe:IORING_OP_{}", u.op), 1);
                }
                None
            }
        };
        if more {
            self.uring.insert(key, Uring { op: u.op.clone(), tid: u.tid, issued: u.issued, args: u.args.clone(), data: None, cur: None });
        }
        match call {
            Some((name, a)) => self.call(u.tid, name, &a, ret, ret_path, u.issued, done, err.map(str::to_string)),
            None => Ok(()),
        }
    }

    /// A call no line covers may have changed the file of a descriptor.
    fn altered(&mut self, tid: i64, (fd, path): (Option<i64>, Option<String>)) {
        let oid = self.file(tid, fd, path.as_deref()).and_then(|f| f.borrow().oid);
        if let (Some(oid), Some(ex)) = (oid, self.export.as_mut()) {
            ex.changed(oid, path.as_deref());
        }
    }

    /// An `aeiou_aio_complete`: its request's read or write counted with the bytes it moved.
    fn aio_complete(&mut self, a: &[String], ret: i64, err: Option<&str>) -> Result<()> {
        let args = keyed(a);
        self.aio_completed += 1;
        let (Some(ctx), Some(id)) = (args.get("ctx"), args.get("id")) else { return Ok(()) };
        let Some(w) = self.aio_ids.remove(&(ctx.clone(), id.clone())) else { return Ok(()) };
        if args.get("in_submit").is_some_and(|v| v == "1") {
            self.note("aio_completed_in_submit", 1);
        }
        let n = ret.max(0);
        self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, w.off, w.nbytes, n)?;
        w.wrote(n);
        if let (Some(m), Some(ex)) = (w.member, self.export.as_mut()) {
            ex.member_ret(m, if ret >= 0 { json!(ret) } else { json!(err.unwrap_or("EIO")) });
        }
        Ok(())
    }

    /// A POSIX AIO issue: each request held until the helper's call that serves it, a read or a
    /// write under a root one member of the fan-out the call is (and, exported, of one `submit`
    /// in the issuer's lane).
    fn paio_issue(&mut self, tid: i64, inst: Option<i64>, name: &str, a: &[String], issued: Option<f64>) -> Result<()> {
        let k = keyed(a);
        let reqs: Vec<HashMap<String, String>> = if name == "aeiou_lio_listio" {
            let list = k.get("list").map(|l| l.trim_start_matches('[').trim_end_matches(']').to_string()).unwrap_or_default();
            split_args(&list).iter().map(|m| keyed(&split_args(m.trim_start_matches('{').trim_end_matches('}')))).collect()
        } else {
            let mut r = k.clone();
            match name {
                "aeiou_aio_read" => r.insert("op".into(), "LIO_READ".into()),
                "aeiou_aio_write" => r.insert("op".into(), "LIO_WRITE".into()),
                _ => None,
            };
            vec![r]
        };
        let mut mem = Vec::new();
        let mut at = Vec::new();
        let mut fan = 0u64;
        for r in reqs {
            let Some(id) = r.get("id").cloned() else { continue };
            if self.paio_uncollected.remove(&id) {
                // its number free again: the request before was done, and no aio_return collected it
                self.note("posix_aio_never_collected", 1);
            }
            let fd_tok = r.get("fd").cloned().unwrap_or_default();
            let (fd, path) = fd_arg(&fd_tok);
            let f = self.file(tid, fd, path.as_deref());
            let fp = path.or_else(|| f.as_ref().and_then(|f| f.borrow().path()));
            let p = self.under(fp.as_deref());
            let mut req = Paio { tid, issued, data: None, append: false, sync: None };
            let read = match r.get("op").map(String::as_str) {
                Some("LIO_READ") => Some(true),
                Some("LIO_WRITE") => Some(false),
                Some("O_DSYNC") => {
                    req.sync = Some(("fdatasync", fd_tok.clone()));
                    None
                }
                _ => {
                    req.sync = Some(("fsync", fd_tok.clone()));
                    None
                }
            };
            if let (Some(read), Some(p), Some(inst)) = (read, p, inst) {
                let int = |key: &str| r.get(key).and_then(|v| int0(v)).unwrap_or(-1);
                let held = f.as_ref().and_then(|f| f.borrow().file);
                req.append = !read && f.as_ref().is_some_and(|f| f.borrow().append);
                let size = f.as_ref().and_then(|f| f.borrow().size());
                let w = Waiting { kind: if read { R } else { W }, inst, tid, path: run_path(&f, &p), file: held, size, off: int("off"), nbytes: int("len"), appended: false, member: None };
                if let Some(Ok(Some(oid))) = self.export.is_some().then(|| self.oid_or_note(f.as_ref(), if read { "read" } else { "write" }, (tid, issued, issued))) {
                    mem.push((if read { "read" } else { "write" }, oid, w.off, w.nbytes));
                    at.push(id.clone());
                }
                req.data = Some(w);
                fan += 1;
            }
            if self.paio.insert(id, req).is_some() {
                self.note("posix_aio_never_served", 1);
            }
        }
        if fan > 0 {
            if let Some(m) = self.metrics.as_mut() {
                *m.m.fan_out.entry(fan).or_insert(0) += 1;
            }
        }
        if !mem.is_empty() {
            let members = self.export.as_mut().unwrap().submit((tid, issued, issued), &mem);
            for (id, m) in at.into_iter().zip(members) {
                if let Some(w) = self.paio.of.get_mut(&id).and_then(|p| p.data.as_mut()) {
                    w.member = Some(m);
                }
            }
        }
        Ok(())
    }

    /// A POSIX AIO request never done: its member of the export's `submit` left out, said why.
    fn paio_not_done(&mut self, p: Paio, why: &str) {
        if let (Some(m), Some(ex)) = (p.data.and_then(|w| w.member), self.export.as_mut()) {
            ex.member_dropped(m);
            ex.note("calls_not_exported", 1);
            ex.note(&format!("not_exported:posix_aio:{why}"), 1);
        }
    }

    /// The helper's call that serves a POSIX AIO request returned: a read or a write counted in
    /// the issuer's thread with the bytes it moved (an append at the file's end), an fsync as the
    /// issuer's call; one interrupted or refused its offset waits for the call glibc makes next.
    fn paio_served(&mut self, id: &str, ret: i64, done: Option<f64>, err: Option<&str>) -> Result<()> {
        if matches!(err, Some("EINTR" | "ESPIPE")) {
            return Ok(());
        }
        let Some(p) = self.paio.remove(id) else { return Ok(()) };
        self.paio_uncollected.insert(id.to_string());
        if let Some(w) = p.data {
            let n = ret.max(0);
            let end = w.size.as_ref().filter(|_| p.append).and_then(|s| s.get());
            let off = end.unwrap_or(w.off);
            self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, off, w.nbytes, n)?;
            if w.kind == W {
                grown(&w.size, off, n);
            }
            if let (Some(m), Some(ex)) = (w.member, self.export.as_mut()) {
                ex.member_ret(m, if ret >= 0 { json!(ret) } else { json!(err.unwrap_or("EIO")) });
                if end.is_some() {
                    ex.member_at(m, off);
                }
            }
        }
        if let Some((name, fd)) = p.sync {
            self.call(p.tid, name, &[fd], ret, None, p.issued, done, err.map(str::to_string))?;
        }
        Ok(())
    }

    /// Requests whose results the trace does not show, taken as complete.
    fn assume_complete(&mut self, ws: Vec<Waiting>) -> Result<()> {
        for w in ws {
            self.note("aio_results_assumed_complete", 1);
            self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, w.off, w.nbytes, w.nbytes)?;
        }
        Ok(())
    }

    /// The path an `io_uring` open names, resolved as the converter printed its directory.
    fn uring_open_path(&self, u: &Uring) -> Option<String> {
        let p = c_string(u.args.get("path")?)?;
        if p.starts_with('/') {
            return Some(p);
        }
        let (_, dir) = fd_arg(u.args.get("dirfd")?);
        Some(format!("{}/{p}", dir?))
    }

    fn count(&mut self, tid: i64, kind: &str) {
        if let Some(m) = self.m() {
            m.op(kind);
        }
        self.end_chain(tid);
    }

    fn end_chain(&mut self, tid: i64) {
        if let Some((n, _)) = self.chain.remove(&tid) {
            if self.chain_gap.is_some() {
                if let Some(m) = self.metrics.as_mut() {
                    *m.m.depth.entry(n).or_insert(0) += 1;
                }
            }
        }
    }

    /// A read of `n` bytes at `off` of the file at `p`: whether a copy with no line put any there.
    fn read_back(&mut self, size: Option<&Size>, p: &str, off: i64, n: i64) {
        let call = size.and_then(|s| s.left.borrow().iter().find(|r| r.0 < off.saturating_add(n) && off < r.1).map(|r| r.2));
        if let (Some(call), Some(ex)) = (call, self.export.as_mut()) {
            ex.unfilled(p, call);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn data(&mut self, size: Option<&Size>, kind: usize, inst: i64, tid: i64, p: &str, file: Option<u64>, off: i64, len: i64, n: i64) -> Result<()> {
        if kind == R {
            self.read_back(size, p, off, n);
        }
        match self.metrics.as_mut() {
            Some(m) => m.data(kind, inst, tid, p, file, off, len, n),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn call(&mut self, tid: i64, name: &str, a: &[String], ret: i64, ret_path: Option<String>, issued: Option<f64>, done: Option<f64>, err: Option<String>) -> Result<()> {
        let when: When = (tid, issued, done);
        let err = err.as_deref();
        if let Some(ex) = &mut self.export {
            ex.issued = issued;
        }
        if a.first().is_some_and(|t| t.starts_with("AT_FDCWD<")) && self.cwds.get(&tid).is_none_or(|c| c.borrow().as_ref().is_none_or(|n| n.borrow().path.is_empty())) {
            // the working directory by its name, not known until now (RC5: only a `chdir` told
            // it); one known is kept, a call begun before a `chdir` and ended after naming the old
            if let Some(d) = fd_arg(&a[0]).1.filter(|d| d.starts_with('/')) {
                if !self.tables.contains_key(&tid) {
                    self.by_clone(tid);
                }
                self.led(node(tid), None, &d, false);
                let d = self.name(&d);
                *self.cwds.entry(tid).or_default().borrow_mut() = Some(d);
            }
        }
        if CLONES.contains(&name) {
            let unborn = ret > 0 && self.unborn.get(&ret).is_some_and(|by| by.contains(&tid));
            for by in self.unborn.values_mut() {
                by.retain(|p| *p != tid);
            }
            self.unborn.retain(|_, by| !by.is_empty());
            if unborn {
                if !self.instance_roots.is_empty() {
                    self.parent.insert(ret, tid);
                    self.instance_of.remove(&ret);
                }
            } else if ret > 0 {
                if self.ending.contains(&ret) {
                    self.forget(ret);
                }
                self.child(tid, ret, name, &a.join(", "));
                self.cloned.insert(ret);
            }
            return Ok(());
        }
        if name == "chdir" || name == "fchdir" {
            if ret == 0 && !a.is_empty() {
                let p = if name == "chdir" {
                    c_string(&a[0])
                } else {
                    let (fd, path) = fd_arg(&a[0]);
                    path.or_else(|| fd.and_then(|fd| self.table(tid).borrow().get(&fd).and_then(|f| f.borrow().path())))
                };
                if name == "fchdir" && p.is_none() {
                    // a directory the trace does not name (no `-y`, its open not shown): the empty
                    // name, no directory known (`cwd_of`), so what follows is skipped and noted
                    let r = self.name("");
                    *self.cwds.entry(tid).or_default().borrow_mut() = Some(r);
                } else if let Some(p) = p.filter(|p| !p.is_empty()) {
                    if !self.tables.contains_key(&tid) {
                        self.by_clone(tid);
                    }
                    let r = self.resolve(tid, None, Some(p.clone())).unwrap_or(p);
                    // where it is, whatever a link it was named by leads to after
                    let r = self.through(r, true);
                    let r = self.name(&r);
                    if let Some(given) = c_string(&a[0]) {
                        let up = given.split('/').any(|c| c == "..");
                        self.entered.entry(node(tid)).or_default().entry(r.borrow().path.to_string()).or_insert(Entered { own: None, up }).up &= up;
                    }
                    *self.cwds.entry(tid).or_default().borrow_mut() = Some(r);
                }
            }
            return Ok(());
        }
        if name == "unshare" {
            // its own from here, copies of what it shared; a new mount or user namespace takes
            // the directory too
            let has = |f: &str| a.first().is_some_and(|x| x.split('|').any(|w| w.trim() == f));
            if ret == 0 && has("CLONE_FILES") {
                let own = self.table(tid).borrow().clone();
                self.set_table(tid, Rc::new(RefCell::new(own)));
            }
            if ret == 0 && (has("CLONE_FS") || has("CLONE_NEWNS") || has("CLONE_NEWUSER")) {
                let own = self.cwds.entry(tid).or_default().borrow().clone();
                self.cwds.insert(tid, Rc::new(RefCell::new(own)));
            }
            return Ok(());
        }
        if name == "aeiou_uring_cqe" {
            let r = self.uring_cqe(tid, a, ret, ret_path, done, err);
            self.forget_done();
            return r;
        }
        if name == "aeiou_aio_issue" {
            let args = keyed(a);
            let (Some(ctx), Some(id), Some(m)) = (args.get("ctx"), args.get("id"), args.get("member").and_then(|m| m.parse::<usize>().ok())) else { return Ok(()) };
            // a request the line's thread did not count (not under a root, not a read or a write) is not waited for
            if let Some(w) = self.aio_members.get_mut(&tid).filter(|(c, _)| c == ctx).and_then(|(_, ws)| ws.remove(&m)) {
                if let Some(old) = self.aio_ids.insert((ctx.clone(), id.clone()), w) {
                    self.assume_complete(vec![old])?;
                }
            }
            return Ok(());
        }
        if name == "aeiou_aio_complete" {
            return self.aio_complete(a, ret, err);
        }
        if let Some(id) = self.serving.remove(&tid) {
            if matches!(name, "pread64" | "pwrite64" | "read" | "write" | "fsync" | "fdatasync") {
                let r = self.paio_served(&id, ret, done, err);
                self.forget_done();
                return r;
            }
        }
        match name {
            "aeiou_aio_serve" => {
                if let Some(id) = keyed(a).remove("id") {
                    self.serving.insert(tid, id);
                }
                return Ok(());
            }
            "aeiou_aio_return" => {
                if let Some(id) = keyed(a).get("id") {
                    self.paio_uncollected.remove(id);
                }
                return Ok(());
            }
            "aeiou_aio_refused" | "aeiou_aio_cancel" => {
                let k = keyed(a);
                let ids: Vec<String> = match (k.get("id"), k.get("canceled")) {
                    (Some(id), _) => vec![id.clone()],
                    (_, Some(l)) => split_args(l.trim_start_matches('[').trim_end_matches(']')),
                    _ => vec![],
                };
                for id in ids {
                    if let Some(p) = self.paio.remove(&id) {
                        let why = if name == "aeiou_aio_refused" { "refused" } else { "canceled" };
                        self.note(&format!("posix_aio_{why}"), 1);
                        self.paio_not_done(p, why);
                    }
                }
                self.forget_done();
                return Ok(());
            }
            "aeiou_aio_suspend" => return Ok(()),
            _ => {}
        }
        let inst = self.instance(tid);
        if inst.is_none() {
            // the descriptor tables are still kept: a child inside an instance may inherit them
            self.note("calls_outside_instances", 1);
            self.untold |= alters(name, a.get(1).map_or("", String::as_str));
        }
        if name == "aeiou_uring_sqe" {
            self.uring_sqe(tid, inst, a, issued);
            return Ok(());
        }
        if name == "aeiou_fault" {
            self.fault(tid, inst, a, issued);
            return Ok(());
        }
        if matches!(name, "aeiou_aio_read" | "aeiou_aio_write" | "aeiou_aio_fsync" | "aeiou_lio_listio") {
            return self.paio_issue(tid, inst, name, a, issued);
        }
        if OPENS.contains(&name) {
            let pi = if name == "openat" || name == "openat2" { 1 } else { 0 };
            if a.len() <= pi {
                return Ok(());
            }
            if self.on_no_name(tid, "open", a, &[((pi == 1).then_some(0), pi)], err) {
                return Ok(());
            }
            let dir = if pi == 1 { Some(a[0].as_str()) } else { None };
            let mut link = false;
            let told = ret_path.as_ref().is_some_and(|p| !p.is_empty());
            let path = match ret_path.filter(|p| ret >= 0 && !p.is_empty()) {
                Some(p) => {
                    // an unnamed file's descriptor has a name of its own (`O_TMPFILE`)
                    let named = c_string(&a[pi]).filter(|n| *n != p && !truncated(&a[pi]) && !a.iter().any(|x| x.contains("O_TMPFILE")));
                    let named = self.resolved(tid, dir, named);
                    let writes = name == "creat" || a.iter().any(|x| x.contains("O_WRONLY") || x.contains("O_RDWR"));
                    if let (0, Some((dir, _))) = (self.format, p.rsplit_once('/')) {
                        // (an eBPF capture's may have a link's name that has changed since)
                        let dirs = self.kernel_dirs.entry(node(tid)).or_default();
                        if !dirs.contains_key(dir) {
                            dirs.insert(dir.to_string(), ());
                        }
                    }
                    self.led(node(tid), named, &p, writes);
                    // by a link the trace made and has since removed, which an eBPF capture does not see
                    // through: its writes are to another path's file
                    self.untold |= self.through(p.clone(), !a.iter().any(|x| x.contains("O_NOFOLLOW") || x.contains("O_EXCL"))) != p;
                    Some(p)
                }
                None => {
                    let follows = !a.iter().any(|x| x.contains("O_NOFOLLOW") || x.contains("O_EXCL"));
                    let p = self.resolve(tid, dir, c_string(&a[pi])).map(|p| self.through(p, follows));
                    if let (Some(p), true) = (&p, inst.is_some() && ret >= 0) {
                        // (a trace without `-y`)
                        self.by_name(tid, p, !a[pi].starts_with("\"/"), false, false);
                    }
                    link = ret < 0 && p.as_deref().is_some_and(|p| self.made_links.contains_key(name_key(p).as_str()));
                    p
                }
            };
            // `openat2` holds them in its `{flags=…, mode=…, resolve=…}`, `creat` has a mode only
            let (flags, mode, resolve) = match name {
                "openat2" => {
                    let how: Vec<String> = a.get(2).and_then(|h| h.strip_prefix('{')).and_then(|h| h.strip_suffix('}')).map(split_args).unwrap_or_default();
                    let field = |k: &str| how.iter().find_map(|f| f.strip_prefix(k).and_then(|v| v.strip_prefix('=')).map(str::to_string));
                    (field("flags").unwrap_or_default(), field("mode"), field("resolve").filter(|r| int0(r) != Some(0)))
                }
                "creat" => ("O_WRONLY|O_CREAT|O_TRUNC".to_string(), a.get(1).cloned(), None),
                _ => (a.get(pi + 1).cloned().unwrap_or_default(), a.get(pi + 2).cloned(), None),
            };
            let p = self.under(path.as_deref());
            let mut f = None;
            if ret >= 0 {
                self.untold |= !told;
                if let Some(at) = path.as_deref().filter(|_| flags.contains("O_CREAT") && flags.contains("O_EXCL")) {
                    // there was no file there, whatever the trace showed there before
                    self.unname(at);
                }
                let file = new_file(path.as_deref().map(|p| self.name(p)), 0, flags.contains("O_APPEND"));
                file.borrow_mut().outside = p.is_none();
                if let Some(size) = file.borrow().size() {
                    // known from here on under a root; elsewhere kept where it is known already
                    let empty = flags.contains("O_TRUNC") || (flags.contains("O_CREAT") && flags.contains("O_EXCL"));
                    if empty && (p.is_some() || size.get().is_some()) {
                        size.set(Some(0));
                    }
                    if p.is_some() && flags.contains("O_APPEND") && size.get().is_none() {
                        self.note("append_to_unknown_size", 1);
                    }
                }
                file.borrow_mut().opened = p.as_deref().map(Into::into);
                if let (Some(p), Some(m)) = (&p, self.metrics.as_mut()) {
                    // what a path holds (FS_API_SWEEP.md S-18): the open holds the file its name is
                    let held = m.m.file(p);
                    file.borrow_mut().file = Some(held);
                    if flags.contains("O_TRUNC") {
                        m.m.ended(held, 0, None);
                    }
                }
                self.table(tid).borrow_mut().insert(ret, file.clone());
                f = Some(file);
            }
            if let (Some(_), Some(p)) = (inst, &p) {
                self.count(tid, "open");
                if let (true, Some(ex)) = (link, self.export.as_mut()) {
                    // refused for the link itself, which no line makes
                    ex.note("calls_not_exported", 1);
                    ex.note("not_exported:open:a symbolic link the trace made", 1);
                } else if self.export.is_some() {
                    if err == Some("ENOENT") {
                        self.nothing_at(dir, &a[pi], p, done);
                    }
                    let (all, one) = (told && self.shows_all(), self.one_node());
                    let alone = self.export.as_ref().unwrap().overlaps(p, when.1, false) && self.shows_else(p);
                    let finds = ret >= 0 && flags.contains("O_CREAT") && self.export.as_ref().unwrap().finds();
                    let no_other = finds && told && self.shows_else(p);
                    let ex = self.export.as_mut().unwrap();
                    (ex.shows_all, ex.alone, ex.one_node, ex.no_other, ex.bytes) = (all, alone, one, no_other, false);
                    if let Some(r) = &resolve {
                        // how the path was resolved, never what the open does to the file
                        ex.note(&format!("not_exported:openat2:resolve {r}"), 1);
                    }
                    let oid = ex.open(when, p, &flags, mode.as_deref(), err)?;
                    if let Some(f) = &f {
                        let mut fb = f.borrow_mut();
                        fb.oid = oid;
                        fb.unexported = oid.is_none();
                    }
                }
            }
            return Ok(());
        }
        if name == "close" {
            let (fd, mut path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
            let table = self.table(tid);
            let mut f = self.closing.remove(&tid);
            if f.is_none() {
                f = fd.and_then(|fd| table.borrow().get(&fd).cloned());
                if let (None, Some(fd), Some(p)) = (&f, fd, path.as_deref()) {
                    // a descriptor the trace never showed: held from before it began, its own
                    // and never another task's of the same path (a fork copies the table)
                    let held = self.hold(p);
                    table.borrow_mut().insert(fd, held.clone());
                    f = Some(held);
                }
                if let Some(ff) = &f {
                    let known = path.as_deref().is_none_or(|p| ff.borrow().is_at(p)) || {
                        let old = ff.borrow().path();
                        old.zip(path.as_deref()).is_some_and(|(old, new)| self.rename_seen(&old, new))
                    };
                    if ret == 0 && known {
                        table.borrow_mut().remove(&fd.unwrap());
                    }
                }
            }
            if let Some(f) = &f {
                self.settle(f);
            }
            if path.is_none() {
                path = f.as_ref().and_then(|f| f.borrow().path());
            }
            let p = self.under(path.as_deref());
            if let (Some(_), Some(p)) = (inst, &p) {
                self.count(tid, "close");
                let by = run_path(&f, p);
                if let Some(m) = self.m() {
                    m.close(tid, &by);
                }
                if let Some(oid) = self.oid_or_note(f.as_ref(), "close", when)? {
                    self.export.as_mut().unwrap().op(when, "close", oid, err, Value::Null, vec![]);
                }
            }
            return Ok(());
        }
        if DUPS.contains(&name) {
            if name == "fcntl" && !(a.len() > 1 && a[1].starts_with("F_DUPFD")) {
                // by its command, `F_SETFL` with the flags it set; none for those that change
                // nothing on the file
                let cmd = a.get(1).map(String::as_str).unwrap_or("");
                if let (true, 0, Some(flags)) = (cmd == "F_SETFL" && self.export.is_some(), ret, a.get(2)) {
                    let (fd, path) = fd_arg(&a[0]);
                    let oid = self.file(tid, fd, path.as_deref()).and_then(|f| f.borrow().oid);
                    if let (Some(oid), Some(ex)) = (oid, self.export.as_mut()) {
                        ex.appends(oid, path.as_deref(), flags.split('|').any(|f| f.trim() == "O_APPEND"));
                        ex.direct(oid, flags.split('|').any(|f| f.trim() == "O_DIRECT"));
                    }
                }
                if !matches!(cmd, "F_GETFD" | "F_SETFD" | "F_GETFL" | "F_GETOWN" | "F_SETOWN" | "F_GETOWN_EX" | "F_SETOWN_EX" | "F_GETSIG" | "F_SETSIG") && inst.is_some() && (self.names_a_root_path(tid, &a[..1]) || self.names_a_root_fd(tid, name, a)) {
                    let what = if cmd == "F_SETFL" { format!("F_SETFL {}", a.get(2).map(String::as_str).unwrap_or("")) } else { cmd.to_string() };
                    self.note(&format!("not_counted:fcntl:{what}"), 1);
                }
                return Ok(());
            }
            let (fd, path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
            let f = self.file(tid, fd, path.as_deref());
            if let (true, Some(f)) = (ret >= 0, f) {
                self.table(tid).borrow_mut().insert(ret, f);
            }
            return Ok(());
        }
        if name == "lseek" {
            let (fd, path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
            let f = self.file(tid, fd, path.as_deref());
            if let Some(f) = &f {
                if ret >= 0 {
                    let mut fb = f.borrow_mut();
                    fb.pos = ret;
                    fb.adrift = false;
                    fb.listed = false; // rewinddir
                }
            }
            let fp = path.clone().or_else(|| f.as_ref().and_then(|f| f.borrow().path()));
            let past_end = a.get(1).and_then(|x| int0(x));
            if let Some(o) = past_end.filter(|&o| a.get(2).is_some_and(|w| w == "SEEK_END") && (ret > o.max(0) || (ret, o) == (0, 0))) {
                self.held_bytes(f.as_ref(), fp.as_deref(), ret - o, true);
            }
            if inst.is_some() && self.under(fp.as_deref()).is_some() {
                self.count(tid, "lseek");
                if let Some(oid) = self.oid_or_note(f.as_ref(), "lseek", when)? {
                    let ex = self.export.as_mut().unwrap();
                    match (a.len() > 2).then(|| int0(&a[1])).flatten() {
                        Some(_) if matches!(a[2].as_str(), "SEEK_DATA" | "SEEK_HOLE") => {
                            // no whence of the trace file's yet (FS_API_SWEEP.md S-28, S-40): left
                            // out, and the open's later calls carry the offsets it moved them to
                            ex.note("calls_not_exported", 1);
                            ex.note(&format!("not_exported:lseek:{}", a[2]), 1);
                            ex.pin(oid);
                        }
                        Some(off) => {
                            let whence = a[2].replace("SEEK_", "");
                            ex.op(when, "lseek", oid, err, json!(ret), vec![("offset", json!(off)), ("whence", json!(whence))]);
                        }
                        None => {
                            ex.note("calls_not_exported", 1);
                            ex.note("not_exported:lseek:unparsed", 1);
                        }
                    }
                }
            }
            return Ok(());
        }
        if READS.contains(&name) || WRITES.contains(&name) {
            let kind = if READS.contains(&name) { R } else { W };
            let (fd, path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
            let f = self.file(tid, fd, path.as_deref());
            let path = path.or_else(|| f.as_ref().and_then(|f| f.borrow().path()));
            let vector = name.ends_with('v') || name.ends_with("v2");
            let mut length;
            let off_tok = if name.starts_with('p') && a.len() > 3 { Some(a[3].as_str()) } else { None };
            if vector {
                length = a.get(1).map(|x| iov_lens(x)).unwrap_or(0);
                if a.len() > 1 && truncated(&a[1]) {
                    // the iovecs past the 32nd are not in the trace: a successful call's
                    // return value is a floor on the length the whole list asked for
                    length = length.max(ret);
                    if inst.is_some() && self.under(path.as_deref()).is_some() {
                        self.note("iov_arrays_truncated", 1);
                    }
                }
            } else {
                length = match a.get(2) {
                    Some(t) if digits_only(t.strip_prefix('-').unwrap_or(t)) => int0(t).unwrap_or(0),
                    _ => 0,
                };
            }
            let mut positioned = off_tok.is_some_and(|t| digits_only(t.strip_prefix('-').unwrap_or(t)) && t.parse::<i64>().is_ok_and(|v| v >= 0));
            let p = self.under(path.as_deref());
            // `pwritev2`'s `RWF_APPEND` appends as `O_APPEND` does, for this call only
            let append_flag = name == "pwritev2" && rwf_append(a.get(4).map(String::as_str));
            let append = kind == W && (append_flag || f.as_ref().is_some_and(|f| f.borrow().append));
            let size = f.as_ref().and_then(|f| f.borrow().size());
            let base = size.as_ref().filter(|_| append).and_then(|s| s.get());
            if let (true, None, Some(_), Some(_)) = (append_flag, base, &p, inst) {
                self.note("append_to_unknown_size", 1);
            }
            let offset;
            if let Some(b) = base {
                // an append: at the end of the file, a given offset ignored, and the position
                // moved to the end only by a call that gives none (a `pwrite` never moves it)
                offset = b;
                if ret > 0 && !positioned {
                    f.as_ref().unwrap().borrow_mut().pos = b + ret;
                }
                positioned = true;
            } else if positioned {
                offset = off_tok.unwrap().parse().unwrap();
            } else {
                offset = f.as_ref().map_or(-1, |f| f.borrow().pos);
                if let (Some(f), true) = (&f, ret > 0) {
                    let mut f = f.borrow_mut();
                    f.pos += ret;
                    f.adrift |= append;
                }
            }
            if kind == W {
                grown(&size, offset, ret);
            }
            if let (Some(inst), Some(p)) = (inst, &p) {
                self.end_chain(tid);
                if offset < 0 {
                    self.note("data_ops_without_offset", 1);
                }
                let held = f.as_ref().and_then(|f| f.borrow().file);
                self.data(size.as_ref(), kind, inst, tid, &run_path(&f, p), held, offset, length, ret.max(0))?;
                let oid = self.oid_or_note(f.as_ref(), KINDS[kind], when)?;
                self.untold |= kind == W && oid.is_none();
                if let (Some(oid), true) = (oid, offset >= 0) {
                    let ex = self.export.as_mut().unwrap();
                    if base.is_some() {
                        ex.appended(oid);
                    }
                    ex.data(when, KINDS[kind], oid, offset, length, positioned, ret, err);
                }
                let adrift = f.as_ref().is_some_and(|f| f.borrow().adrift);
                if let (W, Some(oid), Some(ex)) = (kind, oid, &mut self.export) {
                    // (a flag of `pwritev2` may take an append off, `RWF_NOAPPEND`, or be one not named)
                    if !append_flag && name == "pwritev2" && a.get(4).is_some_and(|x| x != "0") {
                        ex.changed(oid, path.as_deref());
                    }
                    ex.wrote(oid, path.as_deref(), append, positioned, if positioned || !adrift { offset } else { -1 }, ret);
                }
                if kind == R && ret > 0 {
                    // (one shorter than asked for ended where the file does)
                    // to where it ended, if the trace tells where it began: no other lane has moved
                    // the position, nor may one have by a call in flight
                    let moves = |(name, head, _): &(String, String, Option<f64>)| (READS.contains(&name.as_str()) || WRITES.contains(&name.as_str()) || name == "lseek") && path.as_deref().is_none_or(|p| head.contains(p));
                    let told = positioned || !adrift && oid.is_some_and(|o| self.export.as_ref().is_some_and(|ex| !ex.moved_by_others(o))) && !self.pending.values().any(moves);
                    self.held_bytes(f.as_ref(), path.as_deref(), ret + if told { offset.max(0) } else { 0 }, told && offset >= 0 && ret < length && name != "preadv2");
                }
            }
            return Ok(());
        }
        if name == "mmap" {
            // the range of a file under a root is kept for the calls that name only an address
            if let (Some(at), Some(len), Some(tok)) = (self.ret_addr, a.get(1).and_then(|t| int0(t)).filter(|&l| l > 0), a.get(4)) {
                let (fd, path) = fd_arg(tok);
                let path = path.or_else(|| fd.and_then(|fd| self.table(tid).borrow().get(&fd).and_then(|f| f.borrow().path())));
                if self.under(path.as_deref()).is_some() {
                    self.maps.insert(at, len as u64);
                }
            }
            // exported only (the metrics do not count a mapping): the mapped range as one read,
            // since the faults inside it are not in the trace
            if self.export.is_none() || a.len() < 6 || ret < 0 {
                return Ok(());
            }
            let (fd, path) = fd_arg(&a[4]);
            let f = self.file(tid, fd, path.as_deref());
            let Some(f) = f else { return Ok(()) };
            let fp = path.clone().or_else(|| f.borrow().path());
            if inst.is_none() || self.under(fp.as_deref()).is_none() {
                return Ok(());
            }
            let Some(oid) = self.oid_or_note(Some(&f), "mmap", when)? else { return Ok(()) };
            let (Some(length), Some(off)) = (int0(&a[1]), int0(&a[5])) else { return Ok(()) };
            let shown = f.borrow().size();
            // the file's own end where the trace knows it: a mapping may pass it
            let n = shown.as_ref().and_then(|s| s.get()).map_or(length, |s| (s - off).clamp(0, length));
            if let Some(p) = self.under(fp.as_deref()) {
                self.read_back(shown.as_ref(), &p, off, n);
            }
            let ex = self.export.as_mut().unwrap();
            ex.note("mmap_as_read", 1);
            ex.mapping(when, oid, off, length, n);
            return Ok(());
        }
        if name == "io_setup" {
            // `io_setup(nr, [ctx]) = 0`: a context no `io_submit` names by the end is noted; the
            // eBPF source prints where the context was put, which says nothing of it
            if let (0, Some(_), Some(ctx)) = (ret, inst, a.get(1).and_then(|c| c.strip_prefix('[')?.strip_suffix(']'))) {
                *self.aio_unused.entry(ctx.to_string()).or_insert(0) += 1;
            }
            return Ok(());
        }
        if name == "io_submit" {
            if let Some(c) = a.first() {
                self.aio_unused.remove(c);
            }
            let cbs = iocbs(a.get(2).map(String::as_str).unwrap_or(""));
            if inst.is_some() && a.len() > 2 && truncated(&a[2]) && ret > cbs.len() as i64 {
                // the requests past the 32nd are not in the trace
                self.note("aio_requests_truncated", (ret - cbs.len() as i64) as u64);
            }
            // the kernel takes the first `ret` requests of the array and none past them
            let taken = ret.max(0) as usize;
            let mut got: Vec<(usize, String, usize, Rc<str>, Option<u64>, Option<Size>, i64, i64, bool)> = Vec::new();
            for (k, cb) in cbs.iter().take(taken).enumerate() {
                let path = cb.path.clone().filter(|p| !p.is_empty());
                let f = self.file(tid, Some(cb.fd), path.as_deref());
                let fp = path.clone().or_else(|| f.as_ref().and_then(|f| f.borrow().path()));
                let Some(p) = self.under(fp.as_deref()) else { continue };
                let Some(read) = cb.reads() else {
                    self.note("aio_requests_not_counted", 1);
                    continue;
                };
                let held = f.as_ref().and_then(|f| f.borrow().file);
                let size = f.as_ref().and_then(|f| f.borrow().size());
                // the call places its appends itself, one after another, at the end each finds
                let append = !read && (cb.append || f.as_ref().is_some_and(|f| f.borrow().append));
                let end = if append && inst.is_some() { append_at(&size, cb.nbytes) } else { None };
                got.push((k, cb.data.clone(), if read { R } else { W }, run_path(&f, &p), held, size, end.unwrap_or(cb.offset), cb.nbytes, end.is_some()));
            }
            let Some(inst) = inst else { return Ok(()) };
            if got.is_empty() || ret <= 0 {
                return Ok(());
            }
            let mut c = self.chain.get(&tid).copied();
            if let (Some(cc), Some(gap), Some(iss)) = (c, self.chain_gap, issued) {
                if let Some(last) = cc.1 {
                    if iss - last > gap {
                        self.end_chain(tid);
                        c = None;
                    }
                }
            }
            let mut cc = c.unwrap_or((0, None));
            cc.0 += 1;
            cc.1 = done;
            self.chain.insert(tid, cc);
            if let Some(m) = self.metrics.as_mut() {
                *m.m.fan_out.entry(got.len() as u64).or_insert(0) += 1;
            }
            self.aio_submitted = true;
            let ctx = a[0].clone();
            let mut members: Option<Vec<(usize, usize)>> = None;
            if self.export.is_some() {
                let mut mem = Vec::new();
                for (k, cb) in cbs.iter().take(taken).enumerate() {
                    let path = cb.path.clone().filter(|p| !p.is_empty());
                    let f = self.file(tid, Some(cb.fd), path.as_deref());
                    if let Some(f) = f {
                        let fp = path.clone().or_else(|| f.borrow().path());
                        if let (Some(read), Some(_)) = (cb.reads(), self.under(fp.as_deref())) {
                            let kind = if read { "read" } else { "write" };
                            if let Some(oid) = self.oid_or_note(Some(&f), kind, when)? {
                                let placed = got.iter().find(|g| g.0 == k);
                                mem.push((kind, oid, placed.map_or(cb.offset, |g| g.6), cb.nbytes));
                                if placed.is_some_and(|g| g.8) {
                                    self.export.as_mut().unwrap().note("append_positions_resolved", 1);
                                }
                            }
                        }
                    }
                }
                if !mem.is_empty() {
                    members = Some(self.export.as_mut().unwrap().submit(when, &mem));
                }
            }
            if self.aio_records {
                // counted at its completion (`aeiou_aio_complete`), once its `aeiou_aio_issue`
                // numbers it; a request of the thread's call before that none numbered was lost
                let mut take = HashMap::new();
                for (j, (k, _, kind, p, file, size, off, nbytes, appended)) in got.into_iter().enumerate() {
                    let member = members.as_ref().and_then(|m| m.get(j).copied());
                    take.insert(k, Waiting { kind, inst, tid, path: p, file, size, off, nbytes, appended, member });
                }
                if let Some((_, old)) = self.aio_members.insert(tid, (ctx, take)) {
                    let mut old: Vec<(usize, Waiting)> = old.into_iter().collect();
                    old.sort_by_key(|w| w.0);
                    self.assume_complete(old.into_iter().map(|(_, w)| w).collect())?;
                }
                return Ok(());
            }
            for (j, (_, data, kind, p, file, size, off, nbytes, appended)) in got.into_iter().enumerate() {
                // counted when its result is reaped (`io_getevents`), with the bytes it moved
                let member = members.as_ref().and_then(|m| m.get(j).copied());
                let seq = &mut self.aio_seq;
                self.aio
                    .entry((ctx.clone(), data))
                    .or_insert_with(|| {
                        *seq += 1;
                        (*seq, Vec::new())
                    })
                    .1
                    .push(Waiting { kind, inst, tid, path: p, file, size, off, nbytes, appended, member });
            }
            return Ok(());
        }
        if name == "io_getevents" || name == "io_pgetevents" {
            if let Some(c) = self.chain.get_mut(&tid) {
                c.1 = done;
            }
            let ctx = a.first().cloned();
            if self.aio_records {
                // the requests' results are their completions': collecting them counts nothing
                self.aio_reaped += ret.max(0) as u64;
                return Ok(());
            }
            let evs = events(a.get(3).map(String::as_str).unwrap_or(""));
            if a.len() > 3 && truncated(&a[3]) && ret > evs.len() as i64 && self.aio.keys().any(|k| Some(&k.0) == ctx.as_ref()) {
                // results the trace cut off: their requests stay waiting, taken as complete at the end
                self.note("aio_events_truncated", (ret - evs.len() as i64) as u64);
            }
            for (data, res) in evs {
                let key = (ctx.clone().unwrap_or_default(), data);
                let Some((_, waiting)) = self.aio.get_mut(&key) else { continue };
                if waiting.is_empty() {
                    continue;
                }
                let w = waiting.remove(0);
                if waiting.is_empty() {
                    self.aio.remove(&key);
                }
                self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, w.off, w.nbytes, res.max(0))?;
                w.wrote(res);
                if let (Some(m), Some(ex)) = (w.member, self.export.as_mut()) {
                    ex.member_ret(m, if res >= 0 { json!(res) } else { json!(errno_name(-res)) });
                }
            }
            return Ok(());
        }
        if let Some(op) = fd_op_of(name) {
            let (fd, mut path) = a.first().map(|x| fd_arg(x)).unwrap_or((None, None));
            let f = self.file(tid, fd, path.as_deref());
            if path.is_none() {
                path = f.as_ref().and_then(|f| f.borrow().path());
            }
            if let (0, "fstat", Some(stat)) = (ret, op, a.get(1)) {
                self.stat_bytes(f.as_ref(), path.as_deref(), stat);
            }
            let p = self.under(path.as_deref());
            if let (0, Some(p), Some(m), "ftruncate" | "fallocate") = (ret, &p, self.metrics.as_mut(), name) {
                // what the file holds (FS_API_SWEEP.md S-18), the open's file
                let held = f.as_ref().and_then(|f| f.borrow().file).unwrap_or_else(|| m.m.file(p));
                let int = |i: usize| a.get(i).and_then(|x| int0(x));
                // a length the trace does not show ends nothing
                if name == "ftruncate" {
                    if let Some(n) = int(1) {
                        m.m.ended(held, n.max(0) as u64, None);
                    }
                } else if let (Some(mode), Some(o), Some(l)) = (a.get(1).and_then(|x| crate::export::falloc_bits(x)), int(2), int(3)) {
                    m.m.fallocated(held, o, l, mode);
                }
            }
            if let (0, Some(size)) = (ret, f.as_ref().and_then(|f| f.borrow().size())) {
                if name == "ftruncate" {
                    // known from here on, as after a `truncate` by its path
                    if p.is_some() || size.get().is_some() {
                        size.set(a.get(1).and_then(|x| int0(x)));
                    }
                } else if name == "ioctl" && p.is_some() && size.get().is_some() && a.get(1).is_some_and(|r| r.ends_with("FICLONE")) {
                    // its size is the source's, which is not told
                    size.set(None);
                    size.copied(0, i64::MAX, "FICLONE");
                } else if let Some(now) = size.get() {
                    let v = match name {
                        // the size a mode leaves: a hole punched, a range kept, leaves it; a range
                        // collapsed or inserted moves it by the length
                        "fallocate" if a.get(1).is_some_and(|m| m.contains("COLLAPSE_RANGE") || m.contains("INSERT_RANGE")) => Some(None),
                        "fallocate" if a.get(1).is_some_and(|m| m == "0" || (m == "FALLOC_FL_ZERO_RANGE")) => {
                            Some(match (a.get(2).and_then(|x| int0(x)), a.get(3).and_then(|x| int0(x))) {
                                (Some(o), Some(l)) => Some(now.max(o + l)),
                                _ => None,
                            })
                        }
                        _ => None,
                    };
                    if let Some(v) = v {
                        size.set(v);
                    }
                }
            }
            if op == "readdir" {
                if let Some(f) = &f {
                    // the abstract's `readdir` is one listing of a directory: the calls that
                    // continue it, and the empty one that ends it, are the same op
                    if f.borrow().listed {
                        return Ok(());
                    }
                    f.borrow_mut().listed = true;
                }
            }
            if let (Some(_), Some(_)) = (inst, &p) {
                self.count(tid, op);
                if let Some(oid) = self.oid_or_note(f.as_ref(), op, when)? {
                    self.export.as_mut().unwrap().fd_op(when, op, name, oid, a, ret, err);
                }
            }
            return Ok(());
        }
        if let Some((mut kind, di, pi)) = path_op_of(name) {
            if a.len() <= pi {
                return Ok(());
            }
            if name == "unlinkat" && a.last().is_some_and(|x| x.contains("AT_REMOVEDIR")) {
                kind = "rmdir";
            }
            // a rename's other name, with its directory
            let to = (kind == "rename").then(|| di.map_or((None, pi + 1), |_| (Some(pi + 1), pi + 2)));
            if self.on_no_name(tid, kind, a, &[Some((di, pi)), to].into_iter().flatten().collect::<Vec<_>>(), err) {
                return Ok(());
            }
            let arg = c_string(&a[pi]);
            // Linux 6.11 takes no path at all there too
            let none = a[pi] == "NULL" && a.iter().any(|x| x.contains("AT_EMPTY_PATH"));
            if (name == "statx" || name == "newfstatat") && (none || arg.as_deref() == Some("")) {
                // AT_EMPTY_PATH: the descriptor itself
                let (fd, mut path) = fd_arg(&a[0]);
                if path.is_none() {
                    path = self.file(tid, fd, None).and_then(|f| f.borrow().path());
                }
                let f = self.file(tid, fd, path.as_deref());
                if let (0, Some(stat)) = (ret, a.iter().find(|x| x.starts_with('{'))) {
                    self.stat_bytes(f.as_ref(), path.as_deref(), stat);
                }
                if inst.is_some() && self.under(path.as_deref()).is_some() {
                    self.count(tid, "fstat");
                    if let Some(oid) = self.oid_or_note(f.as_ref(), "fstat", when)? {
                        self.export.as_mut().unwrap().op(when, "fstat", oid, err, Value::Null, vec![]);
                    }
                }
                return Ok(());
            }
            let dir = di.map(|d| a[d].clone());
            let path = self.resolve(tid, dir.as_deref(), arg).map(|p| self.through(p, kind == "truncate"));
            if ret == 0 && !matches!(kind, "stat" | "access") {
                let to = if kind == "rename" { self.rename_paths(tid, name, a).1 } else { None };
                let takes = matches!(kind, "rename" | "unlink" | "rmdir");
                let second = a.get(pi + if di.is_some() { 2 } else { 1 });
                let second_dir = a.get(pi + 1).filter(|_| di.is_some()).map(String::as_str);
                for (k, (p, arg, d)) in path.iter().map(|p| (p, Some(&a[pi]), dir.as_deref())).chain(to.iter().map(|p| (p, second, second_dir))).enumerate() {
                    let p = self.named_by(tid, d, arg.map_or("", String::as_str), p);
                    if takes {
                        self.link_gone(tid, &p);
                    }
                    if inst.is_some() {
                        self.by_name(tid, &p, !arg.is_some_and(|a| a.starts_with("\"/")), takes, kind == "rename" && k == 0);
                    }
                }
            }
            let p = self.under(path.as_deref());
            let mut link = path.as_deref().is_some_and(|p| self.made_links.contains_key(name_key(p).as_str()));
            if let (0, "rename" | "unlink", false) = (ret, kind, self.made_links.is_empty()) {
                let (from, to, exchange) = if kind == "rename" { self.rename_paths(tid, name, a) } else { (path.clone(), None, false) };
                if let (true, Some(at)) = (link, to.as_deref().filter(|t| !self.made_links.contains_key(name_key(t).as_str()))) {
                    // over what is no link of the trace's; exchanged with it, that is at the link's name now
                    link = !exchange;
                    if let (false, Some(at), Some(ex)) = (exchange, self.under(Some(at)), self.export.as_mut()) {
                        ex.linked_over(&at);
                    }
                }
                self.links_moved(&name_key(from.as_deref().unwrap_or_default()), to.as_deref().map(name_key).as_deref(), exchange);
            }
            // renameat2's flags (exchange, whiteout): no rename of the trace file's yet
            // (FS_API_SWEEP.md S-27, S-40). One with RENAME_NOREPLACE alone, `mv`'s, is what a plain one
            // is, but where it was refused for what is there, which a plain one would replace, or by
            // a filesystem without the flag
            let flags = (name == "renameat2").then(|| a.get(4).map(|f| f.trim()).filter(|f| *f != "0")).flatten();
            let flags = flags.filter(|f| *f != "RENAME_NOREPLACE" || matches!(err, Some("EEXIST" | "EINVAL")));
            if let (0, "truncate", Some(at)) = (ret, kind, &path) {
                // the size known from here on, as an open that truncates makes it
                if p.is_some() || self.names.contains_key(name_key(at).as_str()) {
                    let n = self.name(at);
                    let size = n.borrow().size.clone();
                    if p.is_some() || size.get().is_some() {
                        size.set(a.get(pi + 1).and_then(|x| int0(x)));
                    }
                }
            }
            if kind == "rename" {
                let done = self.renamed.remove(&tid);
                if done != (ret == 0) {
                    // another task's of the same paths, in flight with it, was the one that did it, or that
                    // `rename_seen` took for it
                    let paths = self.rename_paths(tid, name, a);
                    let other = self.renames_begun(!done).into_iter().find(|o| o.1 == paths).map(|o| o.0);
                    match other {
                        Some(t) if done => _ = self.renamed.insert(t),
                        Some(t) => _ = self.renamed.remove(&t),
                        None if done => {}
                        None => self.rename_names(paths.0, paths.1, paths.2),
                    }
                }
            } else if let (0, "unlink" | "rmdir", Some(p)) = (ret, kind, &path) {
                self.unname(p);
            }
            if ret == 0 && self.metrics.is_some() {
                // what a path holds (FS_API_SWEEP.md S-18), a rename's either name may be outside the root
                if kind == "rename" {
                    let to = self.rename_target(tid, a, di, pi);
                    let exchange = name == "renameat2" && a.get(4).is_some_and(|f| f.contains("RENAME_EXCHANGE"));
                    self.metrics.as_mut().unwrap().m.renamed(p.as_deref(), to.as_deref(), exchange);
                } else if let Some(p) = &p {
                    let m = &mut self.metrics.as_mut().unwrap().m;
                    match kind {
                        "unlink" => m.unlinked(p),
                        "truncate" => {
                            if let Some(n) = a.get(pi + 1).and_then(|x| int0(x)) {
                                m.ended_name(p, n.max(0) as u64, None);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if p.is_none() && kind == "rename" && inst.is_some() && self.export.is_some() {
                // from outside the root into it: the name appears with nothing the runner can make
                // it from (FS_API_SWEEP.md S-25)
                if self.rename_target(tid, a, di, pi).is_some() {
                    let ex = self.export.as_mut().unwrap();
                    ex.note("calls_not_exported", 1);
                    ex.note("not_exported:rename:source outside the root", 1);
                }
            }
            if let (Some(_), Some(p)) = (inst, &p) {
                self.count(tid, kind);
                let refused = if flags.is_some() && err == Some("EEXIST") { self.rename_target(tid, a, di, pi) } else { None };
                let other = if flags.is_some() && ret == 0 { self.rename_target(tid, a, di, pi) } else { None };
                // no rename in flight may have brought something to either name exchanged
                let alone = other.as_ref().is_some_and(|o| self.shows_else(p) && self.shows_else(o));
                if let (true, Some(ex)) = (link, self.export.as_mut()) {
                    // no line makes the link, so none is on it
                    ex.note("calls_not_exported", 1);
                    ex.note(&format!("not_exported:{kind}:a symbolic link the trace made"), 1);
                } else if let (Some(f), Some(ex)) = (flags, self.export.as_mut()) {
                    ex.note("calls_not_exported", 1);
                    // told from one that was done, which a file of v0.10.3 left out
                    ex.note(&format!("not_exported:renameat2:{f}{}", if err.is_some() { crate::trace::REFUSED } else { "" }), 1);
                    if let Some(to) = refused {
                        (ex.shown_at(p), ex.shown_at(&to));
                    }
                    if ret == 0 {
                        ex.alone = alone;
                        ex.exchanged(when, p, other.as_deref());
                    }
                } else if self.export.is_some() {
                    let to = if kind == "rename" { self.rename_target(tid, a, di, pi) } else { None };
                    if err == Some("ENOENT") && matches!(kind, "stat" | "access" | "unlink") {
                        self.nothing_at(di.map(|d| a[d].as_str()), &a[pi], p, done);
                    }
                    let asked = self.export.as_ref().unwrap();
                    let alone = [Some(p), to.as_ref()].into_iter().flatten().any(|p| asked.overlaps(p, when.1, kind == "rename" || kind == "unlink"));
                    let alone = alone && [Some(p), to.as_ref()].into_iter().flatten().all(|p| self.shows_else(p));
                    let begun = if kind == "rename" { self.pending.values().filter(|c| c.0.starts_with("rename")).filter_map(|c| c.2).fold(f64::INFINITY, f64::min) } else { f64::INFINITY };
                    let made = if kind == "mkdir" { Some(p.as_str()) } else { to.as_deref() };
                    let no_other = ret == 0 && self.export.as_ref().unwrap().finds() && made.is_some_and(|m| self.shows_else(m));
                    let ex = self.export.as_mut().unwrap();
                    (ex.alone, ex.begun, ex.no_other, ex.bytes) = (alone, begun, no_other, kind == "stat" && a.iter().any(|x| has_bytes(x)));
                    ex.path_op(when, kind, name, p, a, pi, to.as_deref(), err)?;
                }
            }
            return Ok(());
        }
        Ok(())
    }

    /// A rename's destination, under the root.
    fn rename_target(&mut self, tid: i64, a: &[String], di: Option<usize>, pi: usize) -> Option<String> {
        let j = if di.is_none() { pi + 1 } else { pi + 2 };
        if a.len() <= j {
            return None;
        }
        let d = if di.is_some() { Some(a[j - 1].clone()) } else { None };
        let r = self.resolve(tid, d.as_deref(), c_string(&a[j]));
        self.under(r.as_deref())
    }

    /// The end of the trace. A root whose every open led out of it, to the same name below another
    /// directory, no descriptor under it, is a link's name: the calls on its files are under
    /// another name the record does not tell of, and half of them are no trace of it (RC6). A
    /// directory of links to files elsewhere (a Hugging Face snapshot) is read with a warning.
    pub fn finish(&mut self) -> Result<()> {
        for (r, led) in self.led_out.iter().enumerate() {
            if let Some((name, to)) = led.as_ref().filter(|_| !self.own[r] && !self.below[r]) {
                let n = self.notes.get(LINKED_OUT).map_or("the working directory".to_string(), |n| format!("{n} open(s)"));
                return Err(anyhow!(
                    "a symbolic link leads every open by a name under --root {} out of it ({n} led out, as {name} to {to}), so the calls on its files are under another name: read the capture's directory, if its capture.json tells of this root, or give --root the directory the files are in",
                    self.roots[r]
                ));
            }
        }
        self.names_through_links();
        let mut tids: Vec<i64> = self.chain.keys().copied().collect();
        tids.sort_unstable();
        for t in tids {
            self.end_chain(t);
        }
        let mut tids: Vec<i64> = self.uring_batch.keys().copied().collect();
        tids.sort_unstable();
        for t in tids {
            self.flush_uring(t);
        }
        // `io_uring` requests whose completion the trace does not show (the capture ended first,
        // or its record was lost): taken as complete, as AIO's are, but one that asked for no
        // completion, whose capture says so and is not whole
        let mut left: Vec<((String, String), Uring)> = self.uring.of.drain().collect();
        left.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, u) in left {
            if u.args.contains_key("sqe_flags") {
                self.note("uring_submissions_without_completion", 1);
            } else if let Some(w) = u.data {
                self.note("uring_results_assumed_complete", 1);
                self.data(w.size.as_ref(), w.kind, w.inst, w.tid, &w.path, w.file, w.off, w.nbytes, w.nbytes)?;
            }
        }
        // requests whose results the trace does not show (reaped from the ring in user space,
        // or `io_getevents` not traced): taken as complete
        let mut keys: Vec<(u64, (String, String))> = self.aio.iter().map(|(k, v)| (v.0, k.clone())).collect();
        keys.sort();
        for (_, k) in keys {
            let ws = self.aio.remove(&k).unwrap().1;
            self.assume_complete(ws)?;
        }
        // the same of a trace with completions: their records lost, or the capture ended first
        let mut left: Vec<((String, String), Waiting)> = self.aio_ids.drain().collect();
        left.sort_by(|a, b| a.0.cmp(&b.0));
        let mut members: Vec<(i64, (String, HashMap<usize, Waiting>))> = self.aio_members.drain().collect();
        members.sort_by_key(|m| m.0);
        for (_, (_, ws)) in members {
            let mut ws: Vec<(usize, Waiting)> = ws.into_iter().collect();
            ws.sort_by_key(|w| w.0);
            left.extend(ws.into_iter().map(|(_, w)| (Default::default(), w)));
        }
        self.assume_complete(left.into_iter().map(|(_, w)| w).collect())?;
        // POSIX AIO's requests no helper's call served (the capture ended first, or the record
        // was lost) are not counted: the call that would have moved the bytes is not in the trace
        if !self.paio.of.is_empty() {
            let mut left: Vec<(String, Paio)> = self.paio.of.drain().collect();
            left.sort_by(|a, b| a.0.cmp(&b.0));
            self.note("posix_aio_never_served", left.len() as u64);
            for (_, p) in left {
                self.paio_not_done(p, "never served");
            }
        }
        if !self.paio_uncollected.is_empty() {
            let n = self.paio_uncollected.drain().count() as u64;
            self.note("posix_aio_never_collected", n);
        }
        if self.aio_completed > self.aio_reaped {
            // a result read from the context's ring in user space, with no call
            self.note("aio_completed_never_reaped", self.aio_completed - self.aio_reaped);
        }
        // contexts made and never submitted to: unused, or `io_submit` left out of the trace's
        // `-e trace=` (strace classes no AIO call in `%desc`), and every request lost with it
        let unused: u64 = self.aio_unused.values().sum();
        if unused > 0 {
            self.note("aio_contexts_without_io_submit", unused);
        }
        self.aio_unused.clear();
        if let Some(m) = self.metrics.as_mut() {
            m.finish()?;
        }
        Ok(())
    }
}

/// strace's name for an errno a result carries.
pub fn errno_name(code: i64) -> String {
    match code {
        2 => "ENOENT",
        5 => "EIO",
        9 => "EBADF",
        13 => "EACCES",
        17 => "EEXIST",
        20 => "ENOTDIR",
        21 => "EISDIR",
        22 => "EINVAL",
        28 => "ENOSPC",
        39 => "ENOTEMPTY",
        _ => return format!("E{code}"),
    }
    .to_string()
}

/// Every line of `input` as UTF-8, an undecodable byte replaced (strace escapes what it prints
/// of buffers; a path in a foreign encoding is still a path to count).
pub fn for_each_line(mut input: impl BufRead, mut f: impl FnMut(&str) -> Result<()>) -> Result<()> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if input.read_until(b'\n', &mut buf)? == 0 {
            return Ok(());
        }
        let line = String::from_utf8_lossy(&buf);
        f(&line)?;
    }
}

/// The `aeiou_metrics: 2` document of an strace, and the lines it read.
pub fn metrics(input: impl BufRead, o: &Opts) -> Result<(Value, Seen)> {
    let mut t = Tracer::new(o, true, None);
    t.feed(input)?;
    t.finish()?;
    Ok((metrics_document(&t, o), t.seen))
}

/// The `aeiou_metrics: 2` document of a finished tracer made with its metrics on.
pub fn metrics_document(t: &Tracer, o: &Opts) -> Value {
    let m = t.metrics.as_ref().unwrap();
    let mut notes: serde_json::Map<String, Value> = t.notes.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    if t.chain_gap.is_none() && t.aio_submitted {
        notes.insert("depth_not_computed".into(), json!("give --chain-gap-us: the think time that ends a chain of io_submit rounds"));
    }
    if notes.contains_key(EVENTS_LOST) {
        notes.insert("trace_incomplete".into(), json!("the eBPF capture lost events when its ring buffer was full: a call whose open fell in a gap has no path, and every number here is short; capture again with a larger --buffer, or --source strace"));
    }
    if notes.contains_key(ARGUMENTS_PRINTED) || notes.contains_key(DATA_PRINTED) {
        notes.insert("trace_may_hold_secrets".into(), json!(SECRETS));
    }
    if ["aio_requests_truncated", "aio_events_truncated", "iov_arrays_truncated"].iter().any(|k| notes.contains_key(*k)) {
        // a trace with a format is the eBPF source's, whose probes copy a bounded array
        notes.insert("arrays_truncated".into(), json!(if t.format > 0 { "the eBPF capture did not copy an array whole (its capture.json says so: conversion.array_elements_not_copied): capture again with --source strace" } else { "trace again with strace -v: without it strace prints only the first 32 elements of an array" }));
    }
    if m.faults.is_some() {
        notes.insert(
            "faults_kernel_observed".into(),
            json!("faults counts the kernel's faults on mappings of files under the roots, apart from the calls: a page faults at its first touch only, a fault maps the whole folio its page is in (up to 2 MiB, as the file happened to be cached), and where the capture's fault-around check was waived, or the host's fault-around changed during the capture (faults_first_touch_unseen), the cached pages beside it too; where touches began, at the granularity the kernel mapped: evidence of a mapped site's touches, weaker than a call"),
        );
    }
    let unmet: Vec<&str> = t.roots.iter().zip(&t.met).filter(|(_, met)| !**met).map(|(r, _)| r.as_str()).collect();
    // (with every root unmet nothing is counted, which the tool refuses)
    if !unmet.is_empty() && unmet.len() < t.roots.len() {
        notes.insert(ROOTS_UNMET.into(), json!(unmet.join(", ")));
    }
    let instances = m.instances.len().max(usize::from(o.instance_roots.is_empty()));
    let mut doc = json!({
        "aeiou_metrics": METRICS_FORMAT,
        "source": "strace",
        "roots": t.roots,
        "block": m.m.opts_block,
        "order": "completion",
        "instances": instances,
        "contexts": t.tids.len(),
        "chain_gap_us": t.chain_gap.map(|g| g * 1e6),
        "notes": notes,
        "total": m.total(t.chain_gap.is_some()),
    });
    if let Some(f) = &m.faults {
        doc["faults"] = serde_json::to_value(f.out()).unwrap();
    }
    doc
}

/// Why a trace gave no call to count: the roots matched none of its calls, or it is no strace.
/// `narrowed`: the other options that leave calls out, where given.
pub fn nothing_counted(roots: &[String], narrowed: &[&str], seen: Seen) -> String {
    let given = if narrowed.is_empty() { String::new() } else { format!(", with {},", narrowed.join(" and ")) };
    let why = if seen.calls > 0 {
        "check --root{} against the paths the trace shows"
    } else {
        "not an strace (strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,... -o FILE)"
    };
    format!("no call under --root {} ({} line(s) read, {} parsed as strace calls): {}", roots.join(", "), seen.lines, seen.calls, why.replace("{}", &given))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The links a record tells of, undone in whole names alone, one after another (RC6).
    #[test]
    fn a_name_is_undone_of_the_links_its_capture_tells_of() {
        let rec = json!({"command": {"cwd": "/mnt/home/u", "pwd": "/home/u"},
                         "roots": [{"path": "d", "resolved": "/r/é"}, {"path": "/same", "resolved": "/same"}, {"path": "/gone"}, {"path": "/a/up", "resolved": "/a"}, {"path": "/top", "resolved": "/"}]});
        let l = links(&rec);
        for (name, want) in [
            // the root by its name from the working directory, by either name of that
            ("/home/u/d/x", "/r/é/x"),
            ("/mnt/home/u/d", "/r/é"),
            ("/home/u/other", "/mnt/home/u/other"),
            ("/home/u2/d", "/home/u2/d"),
            ("/home/u/dd", "/mnt/home/u/dd"),
            ("/same/x", "/same/x"),
            // a link to a directory above it, taken twice; one to the root of all
            ("/a/up/up/x", "/a/x"),
            ("/top/home/u/d/x", "/r/é/x"),
            ("/top", "/"),
        ] {
            assert_eq!(real(name, &l), want, "{name}");
        }
        assert_eq!((links(&json!({})), links(&json!({"roots": [{"path": "d", "resolved": "/r"}]}))), (vec![], vec![]));
        // a record that says two links lead to one another ends all the same
        real("/x/a", &links(&json!({"roots": [{"path": "/x", "resolved": "/y"}, {"path": "/y", "resolved": "/x"}]})));
    }

    /// RC13: a download named after its presigned URL put a signature that opened the object into the
    /// export and the digest. One name in, one name out, in every spelling of the trace's.
    #[test]
    fn a_name_that_holds_a_url_s_secret_is_written_without_it() {
        let text = (1..=3).map(|i| {
            let n = format!("x.tar?AWSAccessKeyId=AKIA{i}&Signature=SIG{i}%3D&Expires=17");
            format!("10 {i}.000000 openat(AT_FDCWD</data>, \"{n}\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</data/{n}> <0.000010>\n10 {i}.100000 write(3</data/{n}>, \"\"..., 100) = 100 <0.000010>\n10 {i}.200000 close(3</data/{n}>) = 0 <0.000010>\n10 {i}.300000 rename(\"{n}\", \"d{i}?a=b\") = 0 <0.000010>\n")
        }).collect::<String>();
        let open = || -> std::io::Result<Box<dyn BufRead>> { Ok(Box::new(std::io::Cursor::new(text.clone().into_bytes()))) };
        let mut out = Vec::new();
        let o = Opts { roots: vec!["/data".into()], ..Default::default() };
        let (s, doc) = crate::export::strace_with_metrics(&open, "/data", &[], None, &[], Some(&o), None, None, &mut out).unwrap();
        let out = String::from_utf8(out).unwrap();
        for secret in ["SIG", "AKIA"] {
            assert!(!out.contains(secret) && !doc.as_ref().unwrap().to_string().contains(secret), "{out}");
        }
        let name = |i: usize| format!("x.tar?AWSAccessKeyId=REDACTED-{i}&Signature=REDACTED-{i}&Expires=17");
        let lines: Vec<Value> = out.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
        let of = |op: &str| lines.iter().filter(|l| l["op"] == op).map(|l| l["path"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!((of("open"), of("rename")), ((1..=3).map(name).collect(), (1..=3).map(name).collect()));
        assert_eq!(s.header["notes"][NAMES_REDACTED], 3, "{}", s.header);
        assert_eq!(doc.unwrap()["notes"][NAMES_REDACTED], 3);
        assert_eq!(s.header["notes"].get("opens_synthesized"), None, "{}", s.header);
        // a name with a query that signs nothing is the file's own, and one written so stays
        for n in ["a?versionId=3&partNumber=2", "a#key=1", "k?Signature=REDACTED-2", "?", ""] {
            assert_eq!(redacted(n, &mut HashMap::new()), n);
        }
        let mut seen = HashMap::new();
        assert_eq!(redacted("p?sv=1&sig=aB3%2F5fGh7kLmN9pQ%3D/q?X-Amz-Signature=t&b=1", &mut seen), "p?sv=1&sig=REDACTED-1/q?X-Amz-Signature=REDACTED-2&b=1");
        assert_eq!(redacted("z/p?sv=1&sig=aB3%2F5fGh7kLmN9pQ%3D", &mut seen), "z/p?sv=1&sig=REDACTED-1");
    }

    /// What signs a URL, of AWS's two versions, CloudFront's, and Google's two, is taken out of a
    /// file's name, and so is the long value of a credential's parameter (the attacks on RC13's fix:
    /// a token of GitHub's, an Azure SAS's `sig`); a name's own words, numbers, and short values are
    /// not (`doc?key=17` was, and a replay of the export looked for a file that was not there).
    #[test]
    fn only_what_lets_its_holder_in_is_taken_out_of_a_name() {
        for (name, want) in [
            ("k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=A%2F1&X-Amz-Date=2&X-Amz-Expires=60&X-Amz-SignedHeaders=host&X-Amz-Signature=ab", "k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=R&X-Amz-Date=2&X-Amz-Expires=60&X-Amz-SignedHeaders=host&X-Amz-Signature=R"),
            ("k?x-amz-security-token=t%2F&versionId=3", "k?x-amz-security-token=R&versionId=3"),
            ("k?X%2DAmz%2DSignature=ab.1", "k?X%2DAmz%2DSignature=R"),
            ("k?AWSAccessKeyId=A&Signature=s%3D&x-amz-security-token=t&Expires=17", "k?AWSAccessKeyId=R&Signature=R&x-amz-security-token=R&Expires=17"),
            ("k?Expires=1&Signature=s&Key-Pair-Id=K", "k?Expires=1&Signature=R&Key-Pair-Id=R"),
            ("k?Policy=p&Signature=s&Key-Pair-Id=K", "k?Policy=p&Signature=R&Key-Pair-Id=R"),
            ("k?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=a%40b&X-Goog-Date=2&X-Goog-Expires=9&X-Goog-SignedHeaders=host&X-Goog-Signature=ab", "k?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=R&X-Goog-Date=2&X-Goog-Expires=9&X-Goog-SignedHeaders=host&X-Goog-Signature=R"),
            ("k?GoogleAccessId=a%40b&Expires=1&Signature=s", "k?GoogleAccessId=R&Expires=1&Signature=R"),
            ("k?sv=2024-11-04&se=2027-01-02T00%3A00%3A00Z&sr=b&sp=r&sig=qWeRtYuIoP1234567890asdfgh%3D", "k?sv=2024-11-04&se=2027-01-02T00%3A00%3A00Z&sr=b&sp=r&sig=R"),
            ("install.sh?token=GHSAT0AAAAAACX7Q2VJ5B9ZK3M", "install.sh?token=R"),
            ("1?token=9f86d081884c7d659a2feaa0c55ad015", "1?token=R"),
            ("1?type=Model&format=SafeTensor&token=9f86d081884c7d659a2feaa0c55ad015.1", "1?type=Model&format=SafeTensor&token=R"),
            ("f.zip?private_token=9f86d081884c7d659a2feaa0c55ad015", "f.zip?private_token=R"),
            ("f?access_token=GHSAT0AAAAAACX7Q2VJ5B9ZK3M&b=1", "f?access_token=R&b=1"),
            ("f?Authorization=4_002a1b_01b2c3_d4e5f6_acct_Zk9Qw", "f?Authorization=R"),
            ("f?x-oss-signature-version=OSS4-HMAC-SHA256&x-oss-credential=LTAI5tAbCd%2F20270101&x-oss-date=20270101T000000Z&x-oss-signature=9f86d081884c7d659a2feaa0c55ad015", "f?x-oss-signature-version=OSS4-HMAC-SHA256&x-oss-credential=R&x-oss-date=20270101T000000Z&x-oss-signature=R"),
            ("f?q-sign-algorithm=sha1&q-ak=AKIDa1B2c3D4e5F6g7H8&q-sign-time=1;2&q-signature=9f86d081884c7d659a2feaa0c55ad015", "f?q-sign-algorithm=sha1&q-ak=R&q-sign-time=1;2&q-signature=R"),
            ("f?X-Tos-Credential=AKLTa1B2c3D4e5F6g7&X-Tos-Security-Token=GHSAT0AAAAAACX7Q2VJ5B9ZK3M&X-Tos-Signature=9f86d081884c7d659a2feaa0c55ad015", "f?X-Tos-Credential=R&X-Tos-Security-Token=R&X-Tos-Signature=R"),
            ("f?OSSAccessKeyId=LTAI5t&Expires=17&Signature=a1B2c3D4e5F6g7H8%2BiJ%3D", "f?OSSAccessKeyId=LTAI5t&Expires=17&Signature=R"),
            ("f?api_key=sk-proj-a1B2c3D4e5F6&apiKey=550e8400-e29b-41d4-a716-446655440000", "f?api_key=R&apiKey=R"),
            ("f?key=AIzaSyA1b2C3d4E5f6G7h8", "f?key=R"),
            ("f?password=correcthorsebatterystaple&client%5Fsecret=9f86d081884c7d659a2feaa0c55ad015", "f?password=R&client%5Fsecret=R"),
            ("f?token=QwErTyUiOpAsDfGhJkLz", "f?token=R"),
            ("s?a=1;token=9f86d081884c7d659a2feaa0c55ad015;b=2", "s?a=1;token=R;b=2"),
            ("h?a=1#access_token=9f86d081884c7d659a2feaa0c55ad015", "h?a=1#access_token=R"),
            ("n?url=https%3A%2F%2Fh%2Fk%3FX-Amz-Date%3D1%26X-Amz-Signature%3D9f86d081884c7d659a2feaa0c55ad015&w=80", "n?url=R&w=80"),
            ("n?url=https%253A%252F%252Fh%252Fk%253Ftoken%253D9f86d081884c7d659a2feaa0c55ad015", "n?url=R"),
            ("f?jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.a1B2c3D4", "f?jwt=R"),
            ("f?id_token=9f86d081884c7d659a2feaa0c55ad015&refresh_token=9f86d081884c7d659a2feaa0c55ad015&session_token=9f86d081884c7d659a2feaa0c55ad015&sessionToken=9f86d081884c7d659a2feaa0c55ad015", "f?id_token=R&refresh_token=R&session_token=R&sessionToken=R"),
            ("i%3Ftoken%3DZq89f86d081884c7d659a2feaa0c55ad015", "i%3Ftoken%3DR"),
            ("i%3fa%3d1%26token%3dZq89f86d081884c7d659a2feaa0c55ad015%23top", "i%3fa%3d1%26token%3dR%23top"),
            ("i%253Ftoken%253D9f86d081884c7d659a2feaa0c55ad015%2526b%253D2", "i%253Ftoken%253DR%2526b%253D2"),
            ("https%3A%2F%2Fh%2Fk%3FX-Amz-Credential%3DA%252F1%26X-Amz-Date%3D2%26X-Amz-Signature%3D9f86d081884c7d659a2feaa0c55ad015", "https%3A%2F%2Fh%2Fk%3FX-Amz-Credential%3DR%26X-Amz-Date%3D2%26X-Amz-Signature%3DR"),
            ("i%3Ftoken%3D9f86d081884c7d659a2feaa0c55ad015?v=2", "i%3Ftoken%3DR?v=2"),
            ("k%3Ftoken=9f86d081884c7d659a2feaa0c55ad015&b=1", "k%3Ftoken=R&b=1"),
            ("k?a%3D1%26token%3D9f86d081884c7d659a2feaa0c55ad015", "k?a%3D1%26token%3DR"),
            ("k@X-Amz-Date=2&X-Amz-Signature=9f86d081884c7d659a2feaa0c55ad015", "k@X-Amz-Date=2&X-Amz-Signature=R"),
            ("a@2x.png@token=9f86d081884c7d659a2feaa0c55ad015", "a@2x.png@token=R"),
            ("k?a=1?X-Amz-Signature=ab", "k?a=1?X-Amz-Signature=R"),
        ] {
            assert_eq!(redacted(name, &mut HashMap::new()), want.replace("=R", "=REDACTED-1").replace("DR", "DREDACTED-1").replace("dR", "dREDACTED-1"));
        }
        for name in [
            "index.php?author=3", "doc?key=17", "img?monkey=1", "p?keyword=cat", "q?code=7", "a?b%20c=1", "tokenizer?authorized=1", "r?session=4", "what?", "part?versionId=3", "f?token=ab&b=1",
            "f?secret=1&password=2", "doc?sig=3", "paper?signature=none", "f?Expires=9", "f?AWSAccessKeyId=A", "f?X-Amz-Date=2&X-Amz-Expires=3", "f?x-amz-meta-key=1", "f?max-keys=1", "s3?next=Signature", "X-Amz-Signature=ab",
            "s?a=1;token=5", "h?a=1#token=5", "r?session=20240102T101112Z", "n?url=https%3A%2F%2Fh%2Ftokens%3Fpage%3D2&w=80", "q?filter=token=5",
            "i%3Ftoken%3D5", "a%3Db", "lr%3D0.001%26seed%3D9f86d081884c7d659a2feaa0c55ad015", "https%3A%2F%2Fh%2Fk%3Fpage%3D2", "img@2x.png", "user@example.org", "m@sha256=9f86d081884c7d659a2feaa0c55ad015", "k@token=5", "100%", "a%3", "i%3Ftoken%3DREDACTED-1", "k%253Fkey%253DREDACTED-2",
            "t?token=5", "w?sp=1&sig=2", "doc?key=1234567890123456789", "doc?key=2026-12-31T00:00:00", "s?key=train-images-0001-of-1024", "s?key=train.part0001.Images.tar", "p?key=international-business-machines", "p?monkey=capuchin",
            "f?versionId=3sL4kqtJlcpXroDTDmJ.rmSpXd3dIbrHY.MTRCxf3vjVBH40Nr8X8gdRQBpUMLUo", "f?etag=9f86d081884c7d659a2feaa0c55ad015",
        ] {
            assert_eq!(redacted(name, &mut HashMap::new()), name);
        }
    }

    #[test]
    fn args_split_at_top_level_commas_only() {
        assert_eq!(split_args(r#"3</a,b>, "x,y", [1, 2], {a=1, b=2}, 7"#), vec!["3</a,b>", r#""x,y""#, "[1, 2]", "{a=1, b=2}", "7"]);
        assert_eq!(split_args(""), Vec::<String>::new());
        assert_eq!(split_args(r#""a\"b", 2"#), vec![r#""a\"b""#, "2"]);
        assert_eq!(split_args("AT_FDCWD</d>, x"), vec!["AT_FDCWD</d>", "x"]);
        // strace pads a short call's return out to column 40
        assert_eq!(ret_split(r#"rmdir("sub")  = 0"#), Some((11, 16)));
        assert_eq!(ret_split(r#"close(3</a>) = 0 <0.1>"#), Some((11, 15)));
        assert_eq!(ret_split(r#"write(1, ") = x", 5) = 5"#), Some((19, 23)));
        assert_eq!(ret_split("exit_group(0) = ?"), Some((12, 16)));
        assert_eq!(ret_split("x = 1"), None);
        assert_eq!(ret_split("read(3, "), None);
        let mut t = Tracer::new(&Opts { roots: vec!["/d".into()], ..Opts::default() }, true, None);
        t.line("0 1.000000 --- aeiou: 77 event(s) lost on cpu 2 from 1.000000 to 2.000000: the ring buffer was full ---\n");
        t.line("0 1.000000 --- SIGCHLD {si_signo=SIGCHLD} ---\n");
        assert_eq!(t.notes.get(EVENTS_LOST), Some(&77));
        let doc = metrics_document(&t, &Opts::default());
        assert!(doc["notes"]["trace_incomplete"].as_str().unwrap().contains("--buffer"));
    }

    /// A capture set's stream (`capset.rs`, G23): a node's pids are numbered from its rank times
    /// `PIDS_A_RANK`, and a process first seen there is never the child of another node's clone
    /// still unfinished; a set's root, an instance root, is no thread without its clone.
    #[test]
    fn a_process_is_adopted_only_by_a_clone_of_its_own_node() {
        let roots = vec![100, crate::capset::PIDS_A_RANK + 100];
        let mut t = Tracer::new(&Opts { roots: vec!["/d".into()], instance_roots: roots.clone(), ..Opts::default() }, true, None);
        t.line("100 1.000000 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 3</d/a> <0.000010>\n");
        t.line("100 1.000001 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n");
        t.line("10000100 1.000002 openat(AT_FDCWD</d>, \"/d/b\", O_RDONLY) = 3</d/b> <0.000010>\n");
        t.line("100 1.000003 <... clone resumed>) = 101 <0.000020>\n");
        assert_eq!(t.parent.get(&roots[1]), None, "{:?}", t.parent);
        assert_eq!(t.notes.get("threads_without_clone"), None);
        // in one trace, a process with no clone of its own is the pending clone's child, as before
        let mut t = Tracer::new(&Opts { roots: vec!["/d".into()], ..Opts::default() }, true, None);
        t.line("100 1.000000 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 3</d/a> <0.000010>\n");
        t.line("100 1.000001 clone(child_stack=NULL, flags=SIGCHLD <unfinished ...>\n");
        t.line("101 1.000002 openat(AT_FDCWD</d>, \"/d/b\", O_RDONLY) = 3</d/b> <0.000010>\n");
        assert_eq!(t.parent.get(&101), Some(&100));
    }

    /// The files each lane's reads are of, by an export of `text` under `/data`: `(lane, open id)` a
    /// read, the lane that made each open, and the notes.
    fn reads_of(text: &str) -> (Vec<(i64, i64)>, HashMap<i64, i64>, Value) {
        let mut out = Vec::new();
        crate::export::strace(&|| Ok(Box::new(text.as_bytes())), "/data", &[], Some("/data"), &mut out).unwrap();
        let docs: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let n = |v: &Value, k: &str| v[k].as_i64().unwrap();
        let opened = docs[1..].iter().filter(|v| v["op"] == "open").map(|v| (n(v, "fd"), n(v, "lane"))).collect();
        (docs[1..].iter().filter(|v| v["op"] == "read").map(|v| (n(v, "lane"), n(v, "fd"))).collect(), opened, docs[0]["notes"].clone())
    }

    /// RC7 (2026-12-30): a task whose first descriptor was one another held too (Python's `fstat`
    /// of its standard input) was given the other's whole table, though the trace shows whose child
    /// each is, or they are two nodes': one's open then took the other's of the same number.
    #[test]
    fn two_processes_that_hold_the_same_descriptor_keep_a_table_each() {
        const NULL: &str = "fstat(0</dev/null>, {st_mode=S_IFCHR|0666, ...}) = 0 <0.000010>";
        let set = crate::capset::PIDS_A_RANK;
        let vfork = "vfork( <unfinished ...>";
        // each `who` in turn: its standard input, its open, then reads of all of them in turn
        let work = |who: &[i64]| {
            let mut s = String::new();
            for (k, p) in who.iter().enumerate() {
                s += &format!("{p} 2.{k:03}000 {NULL}\n");
            }
            for (k, p) in who.iter().enumerate() {
                s += &format!("{p} 3.{k:03}000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n");
            }
            for i in 0..3 {
                for (k, p) in who.iter().enumerate() {
                    s += &format!("{p} 4.{i}{k:02}000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n");
                }
            }
            s
        };
        let fork = |p: i64, c: i64| format!("{p} 1.000000 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f) = {c} <0.000010>\n");
        for (what, text, tasks) in [
            ("two children", fork(10, 11) + &fork(10, 12) + &work(&[11, 12]), 2),
            ("the first process after its child", fork(10, 11) + &work(&[11, 10]), 2),
            ("a child of each of two, neither clone returned", fork(10, 11) + &format!("10 1.100000 {vfork}\n11 1.100000 {vfork}\n") + &work(&[12, 13]) + "10 5.000000 <... vfork resumed>) = 12 <3.900000>\n11 5.000000 <... vfork resumed>) = 13 <3.900000>\n", 2),
            ("three nodes", work(&[10, set + 10, 2 * set + 10]), 3),
            // the first node's process has ended, what it left open is no other node's
            ("a node after another", work(&[10]) + "10 5.000000 +++ exited with 0 +++\n" + &work(&[set + 10]), 2),
        ] {
            let (reads, opened, notes) = reads_of(&text);
            assert_eq!((reads.len(), opened.len()), (3 * tasks, tasks), "{what}: {notes}");
            for (lane, fd) in &reads {
                assert_eq!(opened[fd], *lane, "{what}: lane {lane} reads the open {fd} of another: {reads:?}");
            }
            assert_eq!(notes.get("descriptors_without_open"), None, "{what}");
        }
        // what one node left open is not another's, though it reads a descriptor of the same
        let held = format!("10 1.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n10 1.100000 +++ exited with 0 +++\n{} 2.000000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n", set + 10);
        let (reads, opened, notes) = reads_of(&held);
        assert_eq!((reads, opened.len(), notes["opens_synthesized"].as_i64()), (vec![(1, 1)], 2, Some(1)));

        // threads still share: by their clone, or, no clone shown, by the descriptor they use
        let thread = |by: &str| format!("{by}10 2.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n11 2.100000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n11 2.200000 openat(AT_FDCWD</data>, \"g\", O_RDONLY) = 4</data/g> <0.000010>\n10 2.300000 read(4</data/g>, \"\"..., 4096) = 4096 <0.000010>\n");
        for by in [String::new(), format!("10 1.000000 clone({THREAD}) = 11 <0.000010>\n")] {
            let (reads, opened, _) = reads_of(&thread(&by));
            assert_eq!((reads, opened.len()), (vec![(1, 0), (0, 1)], 2), "{by}");
        }
        // a thread attached to, no clone shown, shares the table where the thread that made the
        // one it shares with has ended, and where a clone that cannot be its own is unfinished:
        // a descriptor closed and opened again under its number is the second open's
        let again = "12 3.000000 close(3</data/f>) = 0 <0.000010>\n12 3.100000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n11 3.200000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n";
        let open = "12 2.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n";
        let read = "11 2.200000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n";
        let made = |by: i64, t: i64, c: i64| format!("{by} {t}.000000 clone({THREAD}) = {c} <0.000010>\n");
        for (what, text) in [
            ("its creator ended", made(13, 1, 12) + "13 1.200000 +++ exited with 0 +++\n" + open + read + &again),
            ("the same, the first open before the trace", made(13, 1, 12) + "13 1.200000 +++ exited with 0 +++\n" + &read.replace("11 2.2", "12 2.1") + read + &again),
            ("its creator's creator too", made(14, 1, 13) + "14 1.100000 +++ exited with 0 +++\n" + &made(13, 1, 12) + "13 1.200000 +++ exited with 0 +++\n" + open + read + &again),
            ("of a process whose clone is shown", fork(13, 12) + open + read + &again),
            ("another's vfork unfinished", format!("{open}30 2.100000 {vfork}\n{read}30 2.300000 <... vfork resumed>) = 31 <0.200000>\n{again}")),
            ("two others'", format!("{open}30 2.100000 {vfork}\n40 2.150000 {vfork}\n{read}30 2.300000 <... vfork resumed>) = 31 <0.200000>\n40 2.400000 <... vfork resumed>) = 41 <0.200000>\n{again}")),
        ] {
            let (reads, opened, notes) = reads_of(&text);
            assert_eq!((reads.iter().map(|r| r.1).collect::<Vec<_>>(), opened.len()), (if what.contains("before") { vec![0, 0, 1] } else { vec![0, 1] }, 2), "{what}: {notes}");
        }
        // a vfork's child has a table of its own, with what its parent held
        let (reads, opened, _) = reads_of(&(String::from("10 1.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n10 1.100000 vfork( <unfinished ...>\n11 1.200000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n11 1.300000 close(3</data/f>) = 0 <0.000010>\n10 1.400000 <... vfork resumed>) = 11 <0.300000>\n10 1.500000 read(3</data/f>, \"\"..., 4096) = 4096 <0.000010>\n")));
        assert_eq!((reads, opened.len()), (vec![(1, 0), (0, 0)], 1));
    }

    /// The ops an export of `text` under `/data` writes, `[op, path, to]` each, and its lanes.
    fn exported(text: &str) -> (Vec<(String, String, String)>, i64) {
        let mut out = Vec::new();
        crate::export::strace(&|| Ok(Box::new(text.as_bytes())), "/data", &[], Some("/data"), &mut out).unwrap();
        let docs: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let s = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_string();
        (docs[1..].iter().map(|v| (s(v, "op"), s(v, "path"), s(v, "to"))).collect(), docs[0]["lanes"].as_i64().unwrap())
    }

    const THREAD: &str = "child_stack=0x7f, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, parent_tid=[0], tls=0x7f, child_tidptr=0x7f";

    /// RC3 (2026-12-29): threads share one working directory (`CLONE_FS`), so one's `chdir` is
    /// every one's, whether the trace had shown a directory before the clone or not; a process
    /// has its own, and a thread that unshares it too.
    #[test]
    fn a_chdir_is_seen_by_the_threads_that_share_the_directory() {
        let op = |o: &str, a: &str, b: &str| (o.to_string(), a.to_string(), b.to_string());
        let t = format!(
            "10 1.000000 clone({THREAD}) = 11 <0.000010>\n\
             10 1.000100 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f) = 20 <0.000010>\n\
             10 1.000200 chdir(\"/data/b\") = 0 <0.000010>\n\
             11 1.000300 rename(\"t\", \"u\") = 0 <0.000010>\n\
             20 1.000400 unlink(\"t\") = 0 <0.000010>\n\
             10 1.000500 clone({THREAD} <unfinished ...>\n\
             12 1.000600 chdir(\"../c\") = 0 <0.000010>\n\
             10 1.000700 <... clone resumed>) = 12 <0.000200>\n\
             11 1.000800 unlink(\"u\") = 0 <0.000010>\n\
             12 1.000900 unshare(CLONE_FS) = 0 <0.000010>\n\
             12 1.001000 chdir(\"/data/a\") = 0 <0.000010>\n\
             11 1.001100 unlink(\"v\") = 0 <0.000010>\n\
             12 1.001200 unlink(\"v\") = 0 <0.000010>\n"
        );
        assert_eq!(exported(&t).0, [op("rename", "b/t", "b/u"), op("unlink", "t", ""), op("unlink", "c/u", ""), op("unlink", "c/v", ""), op("unlink", "a/v", "")]);
    }

    /// RC3 (2026-12-29): a task's end takes what the reader keeps of it, so another of its number
    /// has its own parent's directory and descriptors and a lane of its own; one that ended
    /// before the trace showed its clone return is not made again by that return; its threads,
    /// which go on, keep what they shared; and what it had in flight is still counted.
    #[test]
    fn a_task_that_ended_leaves_nothing_to_the_next_of_its_number() {
        let op = |o: &str, a: &str, b: &str| (o.to_string(), a.to_string(), b.to_string());
        let fork = "clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f";
        let t = format!(
            "10 1.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>\n\
             10 1.000100 {fork}) = 50 <0.000010>\n\
             50 1.000200 chdir(\"/data/a\") = 0 <0.000010>\n\
             50 1.000300 unlink(\"t\") = 0 <0.000010>\n\
             50 1.000400 +++ exited with 0 +++\n\
             10 1.000500 {fork}) = 50 <0.000010>\n\
             50 1.000600 unlink(\"t\") = 0 <0.000010>\n\
             50 1.000700 chdir(\"/data/a\") = 0 <0.000010>\n\
             50 1.000800 +++ killed by SIGKILL +++\n\
             10 1.000900 {fork} <unfinished ...>\n\
             50 1.001000 chdir(\"/data/b\") = 0 <0.000010>\n\
             50 1.001100 unlink(\"t\") = 0 <0.000010>\n\
             50 1.001200 +++ exited with 0 +++\n\
             10 1.001300 <... clone resumed>) = 50 <0.000400>\n\
             10 1.001400 {fork} <unfinished ...>\n\
             50 1.001500 unlink(\"w\") = 0 <0.000010>\n\
             10 1.001600 <... clone resumed>) = 50 <0.000200>\n\
             50 1.001700 unlink(\"x\") = 0 <0.000010>\n"
        );
        let (ops, lanes) = exported(&t);
        assert_eq!(ops, [op("open", "f", ""), op("unlink", "a/t", ""), op("unlink", "t", ""), op("unlink", "b/t", ""), op("unlink", "w", ""), op("unlink", "x", "")]);
        assert_eq!(lanes, 5, "the first process, and each of the four children");

        // the first thread ends, the others keep the table and the directory they shared
        let t = format!(
            "10 1.000000 chdir(\"/data/b\") = 0 <0.000010>\n\
             10 1.000100 openat(AT_FDCWD</data/b>, \"f\", O_RDONLY) = 3</data/b/f> <0.000010>\n\
             10 1.000200 clone({THREAD}) = 11 <0.000010>\n\
             10 1.000300 +++ exited with 0 +++\n\
             11 1.000400 read(3</data/b/f>, \"\"..., 4096) = 4096 <0.000010>\n\
             11 1.000500 unlink(\"t\") = 0 <0.000010>\n"
        );
        assert_eq!(exported(&t), (vec![op("open", "b/f", ""), op("read", "", ""), op("unlink", "b/t", "")], 2));

        // a ring's fsync and close of a thread that ended with them in flight
        let o = Opts { roots: vec!["/data".into()], ..Opts::default() };
        let mut t = Tracer::new(&o, true, None);
        for l in [
            format!("10 1.000000 clone({THREAD}) = 11 <0.000010>"),
            "11 1.000100 openat(AT_FDCWD</data>, \"f\", O_WRONLY) = 3</data/f> <0.000010>".into(),
            "11 1.000200 aeiou_uring_sqe(ring=4, id=1, op=IORING_OP_FSYNC, fd=3</data/f>, fsync_flags=0, user_data=0x0) = 0".into(),
            "11 1.000300 +++ exited with 0 +++".into(),
            "11 1.000400 aeiou_uring_cqe(ring=4, id=1, user_data=0x0, flags=0) = 0".into(),
        ] {
            t.line(&l);
        }
        assert!(t.tables.contains_key(&10) && !t.tables.contains_key(&11) && t.ending.is_empty());
        t.finish().unwrap();
        let doc = metrics_document(&t, &o);
        assert_eq!(doc["total"]["counts"]["fsync"], 1, "{}", doc["total"]);
        assert_eq!(doc["notes"].get("threads_without_clone"), None, "{}", doc["notes"]);

        // many short processes: nothing is left of those that ended
        let mut t = Tracer::new(&o, true, None);
        t.line("10 1.000000 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>");
        for p in 100..1100 {
            t.line(&format!("10 1.000100 {fork}) = {p} <0.000010>"));
            t.line(&format!("{p} 1.000200 read(3</data/f>, \"\"..., 10) = 10 <0.000010>"));
            t.line(&format!("{p} 1.000300 +++ exited with 0 +++"));
        }
        assert_eq!([t.tables.len(), t.order.len(), t.cwds.len(), t.parent.len(), t.cloned.len(), t.unborn.len()], [1, 1, 1, 0, 0, 0]);
    }

    /// An instance is told by the tree above a task, of tasks that have ended too, and never by
    /// another task of an ended one's number.
    #[test]
    fn instances_are_told_through_tasks_that_ended() {
        let o = Opts { roots: vec!["/data".into()], instance_roots: vec![20], ..Opts::default() };
        let mut t = Tracer::new(&o, true, None);
        for l in [
            "10 1.000000 fork() = 20 <0.000010>",
            "20 1.000100 fork( <unfinished ...>",
            "30 1.000200 fork() = 40 <0.000010>",
            "30 1.000300 +++ exited with 0 +++",
            "20 1.000400 <... fork resumed>) = 30 <0.000300>",
            // another task has 30's number, and is not under the root 20
            "10 1.000500 fork() = 30 <0.000010>",
            "40 1.000600 openat(AT_FDCWD</data>, \"f\", O_RDONLY) = 3</data/f> <0.000010>",
        ] {
            t.line(l);
        }
        assert_eq!((t.instance(40), t.instance(30)), (Some(20), None));
    }

    #[test]
    fn the_header_and_a_record_of_a_kind_not_known_are_skipped() {
        // DESIGN_REVIEW.md §3.98: a reader falls through a name it does not know, counted by name
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let mut t = Tracer::new(&o, true, None);
        t.line("0 1.000000 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---\n");
        t.line("1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 3</d/a> <0.000010>\n");
        t.line("1 1.000002 aeiou_later_kind(fd=3</d/a>, off=0, len=4096, path=\"/d/a\") = 4096\n");
        t.line("1 1.000003 pread64(3</d/a>, \"\"..., 4096, 0) = 4096 <0.000010>\n");
        assert!(!t.notes.contains_key(EVENTS_LOST), "{:?}", t.notes);
        assert_eq!(t.notes.get("not_counted:aeiou_later_kind"), Some(&1), "{:?}", t.notes);
        assert_eq!(t.format, 1);
        let doc = metrics_document(&t, &o);
        assert!(doc["notes"].get("trace_incomplete").is_none(), "{}", doc["notes"]);
        assert_eq!(doc["total"]["bytes_read"], 4096, "{}", doc["total"]);
        // a newer format than this reader's is read as far as it can be, and said so
        let mut t = Tracer::new(&o, true, None);
        t.line(&format!("0 1.000000 --- aeiou: trace format {}, records aeiou_x ---\n", TRACE_FORMAT + 1));
        assert_eq!(t.notes.get("trace_format_newer"), Some(&(TRACE_FORMAT + 1)));
    }

    #[test]
    fn faults_are_counted_apart_from_the_calls_and_not_replayed() {
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let lines = [
            "0 1700000001.000000 --- aeiou: trace format 1, records aeiou_fault ---",
            "1 1700000001.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 3</d/a> <0.000010>",
            "1 1700000001.000020 mmap(NULL, 1048576, PROT_READ, MAP_SHARED, 3</d/a>, 0) = 0x7f0000000000 <0.000005>",
            r#"1 1700000001.000100 aeiou_fault(path="/d/a", off=0, stride=4096, count=64, major=64, write=0, in_call=0, page=4096, span_ns=900000, gap_max_ns=20000, addr=0x7f0000000000) = 0 <0.000800>"#,
            // the same thread on the same file 5 ms after the first run ended
            r#"1 1700000001.005900 aeiou_fault(path="/d/a", off=262144, stride=65536, count=4, major=0, write=1, in_call=0, page=4096, span_ns=10000, gap_max_ns=2000, addr=0x7f0000040000) = 0 <0.000004>"#,
            r#"2 1700000001.006000 aeiou_fault(path="/d/a", off=8192, stride=0, count=1, major=0, write=0, in_call=1, page=4096, span_ns=1000, gap_max_ns=0, addr=0x7f0000002000) = 0 <0.000001>"#,
            // a library's: not under the root
            r#"1 1700000001.007000 aeiou_fault(path="/usr/lib/libc.so.6", off=0, stride=0, count=1, major=0, write=0, in_call=0, page=4096, span_ns=1000, gap_max_ns=0, addr=0x7f1000000000) = 0 <0.000001>"#,
        ];
        let mut t = Tracer::new(&o, true, None);
        for l in lines {
            t.line(l);
        }
        t.finish().unwrap();
        let doc = metrics_document(&t, &o);
        let f = &doc["faults"];
        assert_eq!((f["faults"].as_u64(), f["major"].as_u64(), f["write"].as_u64(), f["in_call"].as_u64(), f["runs"].as_u64()), (Some(69), Some(64), Some(4), Some(1), Some(3)), "{f}");
        assert_eq!(f["bytes"], 69 * 4096);
        assert_eq!(f["stride"], json!({"4096": 63, "65536": 3}));
        // a run's span: 63 strides and a page; 3 strides of 64 KiB and a page; a page
        assert_eq!(f["run_bytes"]["max"], 64 * 4096);
        assert_eq!(f["run_faults"]["n"], 3);
        // the quiet time between thread 1's two runs on the file: 5.9 ms less the first's 0.9 ms
        assert_eq!((f["quiet_us"]["n"].as_u64(), f["quiet_us"]["max"].as_u64()), (Some(1), Some(4900)), "{f}");
        assert!(doc["notes"]["faults_kernel_observed"].as_str().unwrap().contains("weaker than a call"));
        assert!(doc["notes"].get(FIRST_TOUCH_UNSEEN).is_none());
        // the calls' numbers are the calls' alone: a mapping is not a read to the metrics
        assert!(doc["total"]["counts"].get("read").is_none(), "{}", doc["total"]["counts"]);

        // a capture whose fault-around check was waived says so
        let mut t = Tracer::new(&o, true, None);
        t.line("0 1700000001.000000 --- aeiou: trace format 1, records aeiou_fault ---");
        t.line("0 1700000001.000000 --- aeiou: faults: a first touch of a page may not fault (the capture's fault-around check was waived) ---");
        t.line(lines[3]);
        t.finish().unwrap();
        assert_eq!(metrics_document(&t, &o)["notes"][FIRST_TOUCH_UNSEEN], 1);
        // and says nothing of it where no fault under the roots was counted
        let mut t = Tracer::new(&o, true, None);
        t.line("0 1700000001.000000 --- aeiou: faults: a first touch of a page may not fault (the capture's fault-around check was waived) ---");
        t.line(lines[1]);
        t.line(lines[6]);
        t.finish().unwrap();
        assert!(metrics_document(&t, &o)["notes"].get(FIRST_TOUCH_UNSEEN).is_none());

        // without faults, no section
        let mut t = Tracer::new(&o, true, None);
        t.line(lines[1]);
        t.finish().unwrap();
        assert!(metrics_document(&t, &o).get("faults").is_none());

        // the export keeps the mapping as one read of its range and notes the faults it does not replay
        let mut t = Tracer::new(&o, false, Some(crate::export::Exporter::new("/d")));
        for l in &lines[..6] {
            t.line(l);
        }
        let ex = t.export.as_ref().unwrap();
        assert_eq!(ex.notes.get("faults_not_replayed"), Some(&json!(69)), "{:?}", ex.notes);
        assert_eq!(ex.notes.get("mmap_as_read"), Some(&json!(1)), "{:?}", ex.notes);
    }

    #[test]
    fn io_uring_requests_count_as_their_calls_and_one_enter_s_are_a_fan_out() {
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let mut t = Tracer::new(&o, true, None);
        for l in [
            "0 1.000000 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---",
            "1 1.000001 io_uring_setup(64, 0x7ffe) = 5 <0.000010>",
            // an open through the ring: the descriptor it returns names its path
            "1 1.000002 io_uring_enter(5, 1, 1, IORING_ENTER_GETEVENTS, NULL, 8 <unfinished ...>",
            r#"1 1.000003 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_OPENAT, dirfd=AT_FDCWD</d>, path="a", flags=O_RDWR|O_CREAT, mode=0644, user_data=0x1) = 0"#,
            "1 1.000004 aeiou_uring_cqe(ring=5, id=1, user_data=0x1, flags=0) = 7</d/a>",
            "1 1.000005 <... io_uring_enter resumed>) = 1 <0.000003>",
            // two reads and a write in one enter: a fan-out of 3
            "1 1.000010 io_uring_enter(5, 3, 0, 0, NULL, 8 <unfinished ...>",
            "1 1.000011 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_READ, fd=7</d/a>, off=0, len=4096, user_data=0x0) = 0",
            "1 1.000012 aeiou_uring_sqe(ring=5, id=2, op=IORING_OP_READ_FIXED, fd=7</d/a>, off=8192, len=4096, user_data=0x0) = 0",
            "1 1.000013 aeiou_uring_sqe(ring=5, id=3, op=IORING_OP_WRITE, fd=7</d/a>, fixed=0</d/a>, off=65536, len=100, user_data=0x0) = 0",
            "1 1.000014 <... io_uring_enter resumed>) = 3 <0.000004>",
            "1 1.000020 aeiou_uring_cqe(ring=5, id=2, user_data=0x0, flags=0) = 4096",
            "1 1.000021 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=0) = 1000",
            "1 1.000022 aeiou_uring_cqe(ring=5, id=3, user_data=0x0, flags=0) = 100",
            // a vectored read moves what its result says; an fdatasync; a direct open not counted
            "1 1.000030 aeiou_uring_sqe(ring=5, id=4, op=IORING_OP_READV, fd=7</d/a>, off=0, iovcnt=2, user_data=0x0) = 0",
            "1 1.000031 aeiou_uring_sqe(ring=5, id=5, op=IORING_OP_FSYNC, fd=7</d/a>, fsync_flags=IORING_FSYNC_DATASYNC, user_data=0x0) = 0",
            r#"1 1.000032 aeiou_uring_sqe(ring=5, id=6, op=IORING_OP_OPENAT, dirfd=AT_FDCWD</d>, path="b", flags=O_RDONLY, file_slot=1, user_data=0x0) = 0"#,
            "1 1.000033 aeiou_uring_sqe(ring=5, id=7, op=IORING_OP_FADVISE, fd=7</d/a>, user_data=0x0) = 0",
            "1 1.000040 aeiou_uring_cqe(ring=5, id=4, user_data=0x0, flags=0) = 50",
            "1 1.000041 aeiou_uring_cqe(ring=5, id=5, user_data=0x0, flags=0) = 0",
            "1 1.000042 aeiou_uring_cqe(ring=5, id=6, user_data=0x0, flags=0) = 0",
            "1 1.000043 aeiou_uring_cqe(ring=5, id=7, user_data=0x0, flags=0) = 0",
            // a failed read moves nothing; a completion of no submission the trace shows
            "1 1.000050 aeiou_uring_sqe(ring=5, id=8, op=IORING_OP_READ, fd=7</d/a>, off=0, len=10, user_data=0x0) = 0",
            "1 1.000051 aeiou_uring_cqe(ring=5, id=8, user_data=0x0, flags=0) = -1 EIO (Input/output error)",
            "1 1.000052 aeiou_uring_cqe(ring=5, id=9, user_data=0x0, flags=0) = 10",
            "1 1.000060 aeiou_uring_sqe(ring=5, id=10, op=IORING_OP_CLOSE, fd=7</d/a>, user_data=0x0) = 0",
            "1 1.000061 aeiou_uring_cqe(ring=5, id=10, user_data=0x0, flags=0) = 0",
            // a request whose result the trace does not show: taken as complete
            "1 1.000070 aeiou_uring_sqe(ring=5, id=11, op=IORING_OP_WRITE, fixed=0</d/a>, off=0, len=7, user_data=0x0) = 0",
        ] {
            t.line(&format!("{l}\n"));
        }
        t.finish().unwrap();
        let doc = metrics_document(&t, &o);
        let total = &doc["total"];
        assert_eq!(total["bytes_read"], 1000 + 4096 + 50, "{total}");
        assert_eq!(total["bytes_written"], 100 + 7, "{total}");
        assert_eq!(total["counts"]["open"], 1, "{total}");
        assert_eq!(total["counts"]["fdatasync"], 1, "{total}");
        assert_eq!(total["counts"]["close"], 1, "{total}");
        assert_eq!(total["fan_out"]["3"], 1, "{total}");
        let notes = &doc["notes"];
        assert_eq!(notes["uring_direct_opens_not_counted"], 1, "{notes}");
        assert_eq!(notes["not_counted:aeiou_uring_sqe:IORING_OP_FADVISE"], 1, "{notes}");
        assert_eq!(notes["uring_completions_without_submission"], 1, "{notes}");
        assert_eq!(notes["uring_results_assumed_complete"], 1, "{notes}");
        assert!(notes.get("not_counted:aeiou_uring_sqe").is_none() && notes.get("not_counted:aeiou_uring_cqe").is_none(), "{notes}");
        // the ring's requests are in this trace: its setup is no longer a sign they are missing
        assert!(notes.get("not_counted:io_uring_setup").is_none(), "{notes}");
    }

    /// Requests whose records were lost are counted in the order of their call's array when the next
    /// call shows them lost (RC4: in a hash map's, so one trace had two documents).
    #[test]
    fn lost_libaio_requests_are_counted_in_their_order() {
        let iocb = |off: u32| format!("{{aio_data=0x0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=4096, aio_offset={off}}}");
        let call = |t: u32, offs: &[u32]| format!("1 1.{t:06} io_submit(0xc, {n}, [{}]) = {n} <0.000004>\n", offs.iter().map(|o| iocb(*o)).collect::<Vec<_>>().join(", "), n = offs.len());
        let text = format!(
            "0 1.000000 --- aeiou: trace format 1, records aeiou_aio_issue aeiou_aio_complete ---\n1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 7</d/a> <0.000010>\n{}{}",
            call(3, &[0, 4096, 8192, 12288, 65536, 69632, 73728]),
            call(9, &[1 << 20])
        );
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let of = || metrics(text.as_bytes(), &o).unwrap().0;
        let first = of();
        assert_eq!(first["total"]["bytes_read"], 8 * 4096, "{}", first["total"]);
        for _ in 0..20 {
            assert_eq!(of(), first);
        }
    }

    /// libaio's completions in an eBPF capture (DESIGN_REVIEW.md §3.98 "Phase 4 step 3"): a
    /// request counted at its `aeiou_aio_complete` with the bytes it moved, paired by the number
    /// its `aeiou_aio_issue` gave it (not by `aio_data`, which the second call reuses and whose
    /// completions come out of order), `io_getevents` collecting only; a completion inside its
    /// call noted, the results never collected by a call noted, a request with no completion
    /// taken as complete; the export's members get their completions' results.
    #[test]
    fn libaio_requests_count_at_their_completions() {
        let lines = [
            "0 1.000000 --- aeiou: trace format 1, records aeiou_aio_issue aeiou_aio_complete ---",
            "1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDWR) = 7</d/a> <0.000010>",
            "1 1.000002 io_setup(8, [0xc]) = 0 <0.000001>",
            "1 1.000003 io_submit(0xc, 3, [{aio_data=0x0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=4096, aio_offset=0}, {aio_data=0x0, aio_lio_opcode=IOCB_CMD_FSYNC, aio_fildes=7</d/a>}, {aio_data=0x0, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=100, aio_offset=8192}]) = 3 <0.000004>",
            "1 1.000003 aeiou_aio_issue(ctx=0xc, id=1, member=0) = 0",
            "1 1.000003 aeiou_aio_issue(ctx=0xc, id=2, member=1) = 0",
            "1 1.000003 aeiou_aio_issue(ctx=0xc, id=3, member=2) = 0",
            "1 1.000004 aeiou_aio_complete(ctx=0xc, id=1, data=0x0, in_submit=1) = 1000",
            "1 1.000010 aeiou_aio_complete(ctx=0xc, id=3, data=0x0, in_submit=0) = 100",
            "1 1.000011 aeiou_aio_complete(ctx=0xc, id=2, data=0x0, in_submit=0) = 0",
            "1 1.000012 io_getevents(0xc, 1, 8, [{data=0x0, obj=0x10, res=100, res2=0}], NULL) = 1 <0.000001>",
            "1 1.000020 io_submit(0xc, 2, [{aio_data=0x0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=4096, aio_offset=0}, {aio_data=0x0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=4096, aio_offset=4096}]) = 2 <0.000004>",
            "1 1.000020 aeiou_aio_issue(ctx=0xc, id=1, member=0) = 0",
            "1 1.000020 aeiou_aio_issue(ctx=0xc, id=2, member=1) = 0",
            "1 1.000030 aeiou_aio_complete(ctx=0xc, id=2, data=0x0, in_submit=0) = 4096",
            "1 1.000031 aeiou_aio_complete(ctx=0xc, id=1, data=0x0, in_submit=0) = -1 EIO (Input/output error)",
            "1 1.000032 io_getevents(0xc, 2, 8, [{data=0x0, obj=0x20, res=4096, res2=0}, {data=0x0, obj=0x18, res=-5, res2=0}], NULL) = 2 <0.000001>",
            // a request whose completion the trace does not show
            "1 1.000040 io_submit(0xc, 1, [{aio_data=0x0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=7</d/a>, aio_buf=0x1, aio_nbytes=10, aio_offset=0}]) = 1 <0.000004>",
            "1 1.000040 aeiou_aio_issue(ctx=0xc, id=4, member=0) = 0",
            // a completion of no request the trace shows
            "1 1.000050 aeiou_aio_complete(ctx=0xc, id=9, data=0x0, in_submit=0) = 10",
        ]
        .join("\n");
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let (doc, _) = metrics(lines.as_bytes(), &o).unwrap();
        let total = &doc["total"];
        // the short read's 1000, the second call's 4096 at 4096 (not the failed one at 0), the unanswered 10
        assert_eq!((total["bytes_read"].as_u64(), total["bytes_written"].as_u64()), (Some(1000 + 4096 + 10), Some(100)), "{total}");
        assert_eq!(total["fan_out"], json!({"1": 1, "2": 2}), "{total}");
        let notes = &doc["notes"];
        assert_eq!(notes["aio_completed_in_submit"], 1, "{notes}");
        // six completions, three results collected by a call
        assert_eq!(notes["aio_completed_never_reaped"], 3, "{notes}");
        assert_eq!(notes["aio_results_assumed_complete"], 1, "{notes}");
        assert!(notes.get("aio_requests_not_counted").is_some_and(|n| n == 1), "{notes}");
        // the same calls without the records: counted when reaped, by aio_data, as strace's are,
        // which gives the write's result to the read and the read's to the write
        let plain: String = lines.lines().filter(|l| !l.contains("aeiou_")).collect::<Vec<_>>().join("\n");
        let (doc, _) = metrics(plain.as_bytes(), &o).unwrap();
        assert!(doc["notes"].get("aio_completed_in_submit").is_none(), "{}", doc["notes"]);
        assert_eq!((doc["total"]["bytes_read"].as_u64(), doc["total"]["bytes_written"].as_u64()), (Some(100 + 4096 + 10), Some(4096)), "{}", doc["total"]);

        // the export's submits carry their members' results
        let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(lines.as_bytes())) };
        let mut out = Vec::new();
        crate::export::strace(&opener, "/d", &[], None, &mut out).unwrap();
        let ev: Vec<Value> = out.split(|b| *b == b'\n').filter(|l| !l.is_empty()).skip(1).map(|l| serde_json::from_slice(l).unwrap()).collect();
        let subs: Vec<&Value> = ev.iter().filter(|e| e["op"] == "submit").collect();
        assert_eq!(subs.len(), 3, "{ev:?}");
        let rets = |e: &Value| e["ops"].as_array().unwrap().iter().map(|m| m["ret"].clone()).collect::<Vec<_>>();
        assert_eq!(rets(subs[0]), [json!(1000), json!(100)], "{ev:?}");
        assert_eq!(rets(subs[1]), [json!("EIO"), json!(4096)], "{ev:?}");
    }

    /// POSIX AIO in an eBPF capture (DESIGN_REVIEW.md §3.98 "Phase 4 step 4"): a request counted
    /// once, in the thread that issued it, when the helper's call its `aeiou_aio_serve` names
    /// returns, with the bytes it moved (an interrupted call waiting for its retry); an fsync as
    /// the issuer's; the helper's other calls its own; a request refused, canceled, or never
    /// served not counted, and noted, as are those whose results no `aio_return` collected; the
    /// issue's members a fan-out, and the export's submits carry their results.
    #[test]
    fn posix_aio_requests_count_in_their_issuer_when_served() {
        let lines = [
            "0 1.000000 --- aeiou: trace format 1, records aeiou_aio_read aeiou_aio_write aeiou_aio_fsync aeiou_lio_listio aeiou_aio_serve aeiou_aio_suspend aeiou_aio_return aeiou_aio_cancel aeiou_aio_refused ---",
            "1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDWR) = 7</d/a> <0.000010>",
            "1 1.000002 openat(AT_FDCWD</d>, \"/d/g\", O_WRONLY|O_CREAT|O_APPEND|O_TRUNC, 0644) = 8</d/g> <0.000010>",
            "1 1.000003 aeiou_aio_read(id=1, aiocb=0xa000, fd=7</d/a>, off=0, len=4096, notify=SIGEV_NONE) = 0",
            "1 1.000004 clone3({flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, child_tid=0x1, parent_tid=0x1, exit_signal=0, stack=0x1, stack_size=0x6000, tls=0x1} => {parent_tid=[2]}, 88) = 2 <0.000010>",
            "2 1.000005 aeiou_aio_serve(id=1) = 0",
            "2 1.000005 pread64(7</d/a>, 0x1, 4096, 0) = 1000 <0.000010>",
            "1 1.000006 aeiou_aio_suspend(ids=[1], timeout=NULL) = 0 <0.000010>",
            "1 1.000016 aeiou_aio_return(id=1) = 1000",
            "1 1.000020 aeiou_aio_write(id=1, aiocb=0xa100, fd=8</d/g>, off=999999, len=100, notify=SIGEV_THREAD) = 0",
            "2 1.000021 aeiou_aio_serve(id=1) = 0",
            "2 1.000021 pwrite64(8</d/g>, 0x1, 100, 999999) = -1 EINTR (Interrupted system call) <0.000001>",
            "2 1.000022 aeiou_aio_serve(id=1) = 0",
            "2 1.000022 pwrite64(8</d/g>, 0x1, 100, 999999) = 100 <0.000001>",
            "1 1.000030 aeiou_aio_fsync(id=2, aiocb=0xa180, fd=7</d/a>, op=O_DSYNC, notify=SIGEV_NONE) = 0",
            "2 1.000031 aeiou_aio_serve(id=2) = 0",
            "2 1.000031 fdatasync(7</d/a>) = 0 <0.000100>",
            "1 1.000040 aeiou_lio_listio(mode=LIO_WAIT, list=[{id=3, aiocb=0xa200, op=LIO_READ, fd=7</d/a>, off=0, len=10, notify=SIGEV_NONE}, {id=4, aiocb=0xa300, op=LIO_READ, fd=7</d/a>, off=4096, len=10, notify=SIGEV_NONE}], nent=2) = 0",
            "2 1.000041 aeiou_aio_serve(id=3) = 0",
            "2 1.000041 pread64(7</d/a>, 0x1, 10, 0) = 10 <0.000001>",
            "2 1.000042 aeiou_aio_serve(id=4) = 0",
            "2 1.000042 pread64(7</d/a>, 0x1, 10, 4096) = 10 <0.000001>",
            "1 1.000050 aeiou_aio_read(id=5, aiocb=0xa400, fd=7</d/a>, off=0, len=1, notify=SIGEV_NONE) = 0",
            "1 1.000050 aeiou_aio_refused(id=5) = -1",
            "1 1.000060 aeiou_aio_read(id=5, aiocb=0xa500, fd=7</d/a>, off=0, len=1, notify=SIGEV_NONE) = 0",
            "1 1.000060 aeiou_aio_cancel(fd=7</d/a>, aiocb=NULL, canceled=[5]) = 0 (AIO_CANCELED) <0.000001>",
            "1 1.000070 aeiou_aio_read(id=5, aiocb=0xa600, fd=7</d/a>, off=0, len=7, notify=SIGEV_NONE) = 0",
            // the helper thread's own call
            "2 1.000080 pread64(7</d/a>, 0x1, 3, 0) = 3 <0.000001>",
        ]
        .join("\n");
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let (doc, _) = metrics(lines.as_bytes(), &o).unwrap();
        let total = &doc["total"];
        assert_eq!((total["bytes_read"].as_u64(), total["bytes_written"].as_u64()), (Some(1000 + 10 + 10 + 3), Some(100)), "{total}");
        assert_eq!((total["counts"]["read"].as_u64(), total["counts"]["write"].as_u64(), total["counts"]["fdatasync"].as_u64()), (Some(4), Some(1), Some(1)), "{total}");
        assert_eq!(total["fan_out"], json!({"1": 5, "2": 1}), "{total}");
        let notes = &doc["notes"];
        assert_eq!((notes["posix_aio_refused"].as_u64(), notes["posix_aio_canceled"].as_u64(), notes["posix_aio_never_served"].as_u64(), notes["posix_aio_never_collected"].as_u64()), (Some(1), Some(1), Some(1), Some(4)), "{notes}");
        assert!(notes.get("not_counted:aeiou_aio_suspend").is_none() && notes.get("not_counted:aeiou_aio_serve").is_none(), "{notes}");
        // the same trace without the records: the helper's calls counted as its own, as strace's are
        let plain: String = lines.lines().filter(|l| !l.contains("aeiou_")).collect::<Vec<_>>().join("\n");
        let (doc, _) = metrics(plain.as_bytes(), &o).unwrap();
        assert!(doc["notes"].get("posix_aio_never_served").is_none(), "{}", doc["notes"]);
        assert_eq!(doc["total"]["counts"]["write"], 2, "{}", doc["total"]);

        // the export: each issue a submit in the issuer's lane, its members' results from the
        // helper's calls; the fsync the issuer's; the helper's own read in its lane
        let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(lines.as_bytes())) };
        let mut out = Vec::new();
        crate::export::strace(&opener, "/d", &[], None, &mut out).unwrap();
        let ev: Vec<Value> = out.split(|b| *b == b'\n').filter(|l| !l.is_empty()).skip(1).map(|l| serde_json::from_slice(l).unwrap()).collect();
        let lane = |op: &str| ev.iter().filter(|e| e["op"] == op).map(|e| e["lane"].as_u64().unwrap()).collect::<Vec<_>>();
        let subs: Vec<&Value> = ev.iter().filter(|e| e["op"] == "submit").collect();
        let rets = |e: &Value| e["ops"].as_array().unwrap().iter().map(|m| m["ret"].clone()).collect::<Vec<_>>();
        // the requests refused, canceled, and never served are not replayed: their submits gone
        assert_eq!(subs.iter().map(|s| rets(s)).collect::<Vec<_>>(), [vec![json!(1000)], vec![json!(100)], vec![json!(10), json!(10)]], "{ev:?}");
        let head: Value = serde_json::from_slice(out.split(|b| *b == b'\n').next().unwrap()).unwrap();
        let n = &head["notes"];
        assert_eq!((n["not_exported:posix_aio:refused"].as_u64(), n["not_exported:posix_aio:canceled"].as_u64(), n["not_exported:posix_aio:never served"].as_u64(), n["calls_not_exported"].as_u64()), (Some(1), Some(1), Some(1), Some(3)), "{head}");
        let issuer = subs[0]["lane"].as_u64().unwrap();
        assert!(subs.iter().all(|s| s["lane"] == issuer), "{ev:?}");
        assert_eq!(lane("fdatasync"), [issuer], "{ev:?}");
        assert_eq!(lane("read").len(), 1, "{ev:?}");
        assert_ne!(lane("read"), [issuer], "{ev:?}");
    }

    #[test]
    fn a_request_at_the_file_s_position_reads_there_and_moves_it() {
        // offset -1: the file's position, which the kernel reads at issue and moves by the result
        let lines = [
            "1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 7</d/a> <0.000010>",
            "1 1.000002 read(7</d/a>, \"\"..., 100, 0) = 100 <0.000010>",
            "1 1.000011 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_READ, fd=7</d/a>, off=-1, len=50, user_data=0x0) = 0",
            "1 1.000012 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=0) = 50",
            "1 1.000013 read(7</d/a>, \"\"..., 10) = 10 <0.000010>",
            // a vectored request's length and a multishot's results are not a submit's: left out of
            // the export, noted, and counted by the metrics
            "1 1.000021 aeiou_uring_sqe(ring=5, id=2, op=IORING_OP_READV, fd=7</d/a>, off=0, iovcnt=2, user_data=0x0) = 0",
            "1 1.000022 aeiou_uring_cqe(ring=5, id=2, user_data=0x0, flags=0) = 30",
            "1 1.000031 aeiou_uring_sqe(ring=5, id=3, op=IORING_OP_READ_MULTISHOT, fd=7</d/a>, off=0, len=0, user_data=0x0) = 0",
            "1 1.000032 aeiou_uring_cqe(ring=5, id=3, user_data=0x0, flags=IORING_CQE_F_MORE) = 5",
            "1 1.000033 aeiou_uring_cqe(ring=5, id=3, user_data=0x0, flags=0) = 0",
            // a multishot at the position: each result where the last left it
            "1 1.000041 aeiou_uring_sqe(ring=5, id=4, op=IORING_OP_READ_MULTISHOT, fd=7</d/a>, off=-1, len=0, user_data=0x0) = 0",
            "1 1.000042 aeiou_uring_cqe(ring=5, id=4, user_data=0x0, flags=IORING_CQE_F_MORE) = 7",
            "1 1.000043 aeiou_uring_cqe(ring=5, id=4, user_data=0x0, flags=0) = 3",
        ]
        .join("\n");
        let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(lines.as_bytes())) };
        let mut out = Vec::new();
        let sum = crate::export::strace(&opener, "/d", &[], None, &mut out).unwrap();
        let ev: Vec<Value> = out.split(|b| *b == b'\n').filter(|l| !l.is_empty()).skip(1).map(|l| serde_json::from_slice(l).unwrap()).collect();
        // written as the sequential read it is, so a replay moves its position as the kernel did
        let reads: Vec<&Value> = ev.iter().filter(|e| e["op"] == "read").collect();
        assert_eq!(reads.len(), 5, "{ev:?}");
        assert!(reads[1]["len"] == 50 && reads[1].get("offset").is_none(), "{ev:?}");
        assert_eq!(ev.iter().filter(|e| e["op"] == "submit").count(), 0, "{ev:?}");
        let notes = &sum.header["notes"];
        assert_eq!((&notes["not_exported:readv:length not traced"], &notes["not_exported:read:multishot"]), (&json!(1), &json!(1)), "{notes}");
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let (doc, _) = metrics(lines.as_bytes(), &o).unwrap();
        assert_eq!(doc["total"]["bytes_read"], 100 + 50 + 10 + 30 + 5 + 7 + 3, "{}", doc["total"]);
        // 0 to 100, 100 to 150, 150 to 160: one run, the ring's read where the position was; and
        // the multishot's 160 to 167 and 167 to 170 another, after the reads at 0 between
        assert_eq!(doc["total"]["run_length"]["read"]["multi_op_bytes"], 160 + 10, "{}", doc["total"]["run_length"]);
    }

    impl Issued for (i64, u8) {
        fn tid(&self) -> i64 {
            self.0
        }
    }

    /// The count of each thread's requests is that of the requests held, through one replaced,
    /// one put back, and one not there; a thread is idle only once its last has gone.
    #[test]
    fn requests_in_flight_are_counted_by_thread() {
        let mut f: Flights<String, (i64, u8)> = Flights::new();
        let same = |f: &Flights<String, (i64, u8)>, idle: &[i64]| {
            let mut n = HashMap::new();
            f.of.values().for_each(|v| *n.entry(v.0).or_insert(0usize) += 1);
            assert_eq!((&f.by, &f.idle[..]), (&n, idle));
        };
        assert!(f.insert("a".into(), (1, 0)).is_none() && f.insert("b".into(), (1, 0)).is_none() && f.insert("c".into(), (2, 0)).is_none());
        same(&f, &[]);
        assert_eq!(f.insert("b".into(), (2, 1)), Some((1, 0))); // a key used again by another thread
        assert_eq!(f.insert("c".into(), (2, 1)), Some((2, 0))); // and by its own
        assert_eq!(f.remove("z"), None);
        same(&f, &[]);
        assert_eq!(f.remove("a"), Some((1, 0)));
        same(&f, &[1]);
        assert!(!f.has(1) && f.has(2));
    }

    #[test]
    fn a_multishot_request_stays_in_flight_while_its_completions_say_more() {
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let mut t = Tracer::new(&o, true, None);
        for l in [
            "1 1.000001 openat(AT_FDCWD</d>, \"/d/a\", O_RDONLY) = 7</d/a> <0.000010>",
            "1 1.000011 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_READ_MULTISHOT, fd=7</d/a>, off=0, len=0, user_data=0x0) = 0",
            "1 1.000012 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=IORING_CQE_F_BUFFER|IORING_CQE_F_MORE) = 10",
            "1 1.000013 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=IORING_CQE_F_BUFFER|IORING_CQE_F_MORE) = 20",
            "1 1.000014 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=0) = 0",
        ] {
            t.line(&format!("{l}\n"));
        }
        t.finish().unwrap();
        let doc = metrics_document(&t, &o);
        assert_eq!(doc["total"]["bytes_read"], 30, "{}", doc["total"]);
        assert!(doc["notes"].get("uring_completions_without_submission").is_none(), "{}", doc["notes"]);
    }

    #[test]
    fn a_trace_printing_arguments_or_bytes_is_noted_and_the_capture_s_is_not() {
        let o = Opts { roots: vec!["/d".into()], ..Opts::default() };
        let clean = [
            r#"1 1.000000 execve("/bin/x", 0x7ffe, 0x7fff) = 0 <0.000100>"#,
            r#"1 1.000000 execveat(3</bin>, "x", 0x7ffe, 0x7fff, 0) = 0 <0.000100>"#,
            r#"1 1.000000 write(1</d/a, \"b\">, ""..., 5) = 5 <0.000010>"#,
            r#"1 1.000000 write(1</d/a>, "", 0) = 0 <0.000010>"#,
            r#"1 1.000000 writev(3</d/a>, [{iov_base=""..., iov_len=1}, {iov_base=""..., iov_len=2}], 2) = 3 <0.000010>"#,
            r#"1 1.000000 sendto(4<UNIX-STREAM:[9,"/run/s"]>, ""..., 3, 0, {sa_family=AF_UNIX, sun_path="/run/s"}, 9) = 3 <0.000010>"#,
            // an address strace decodes, under -s 0 too: a netlink listing's, a datagram's sender (LMCache's capture, 2026-11-05)
            r#"1 1.000000 recvmsg(21<NETLINK:[ROUTE:1]>, {msg_name={sa_family=AF_NETLINK, nl_pid=0, nl_groups=00000000}, msg_namelen=12, msg_iov=[{iov_base=[[{nlmsg_len=80, nlmsg_type=RTM_NEWADDR, nlmsg_flags=NLM_F_MULTI, nlmsg_seq=1, nlmsg_pid=1}, {ifa_family=AF_INET6, ifa_prefixlen=128, ifa_flags=IFA_F_PERMANENT, ifa_scope=RT_SCOPE_HOST, ifa_index=if_nametoindex("lo")}, [[{nla_len=20, nla_type=IFA_ADDRESS}, inet_pton(AF_INET6, "::1")], [{nla_len=5, nla_type=IFA_PROTO}, ""...]]]], iov_len=4096}], msg_iovlen=1, msg_controllen=0, msg_flags=0}, 0) = 80 <0.000010>"#,
            r#"1 1.000000 recvfrom(5<UDP:[2]>, ""..., 512, 0, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("10.0.0.1")}, [16]) = 40 <0.000010>"#,
            r#"1 1.000000 recvfrom(5<UDPv6:[3]>, ""..., 512, 0, {sa_family=AF_INET6, sin6_port=htons(53), sin6_flowinfo=htonl(0), inet_pton(AF_INET6, "fe80::1", &sin6_addr), sin6_scope_id=0}, [28]) = 40 <0.000010>"#,
            r#"1 1.000000 read(3</d/a>,  <unfinished ...>"#,
            r#"1 1.000100 <... read resumed>""..., 5) = 5 <0.000100>"#,
            r#"1 1.000000 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 3</d/a> <0.000010>"#,
        ];
        let mut t = Tracer::new(&o, true, None);
        for l in clean {
            t.line(&format!("{l}\n"));
        }
        assert!(!t.notes.contains_key(ARGUMENTS_PRINTED) && !t.notes.contains_key(DATA_PRINTED), "{:?}", t.notes);
        assert!(metrics_document(&t, &o)["notes"].get("trace_may_hold_secrets").is_none());
        let printing = [
            (r#"1 1.000000 execve("/bin/x", ["x", "--password=p"], ["TOKEN=t"]) = 0 <0.000100>"#, ARGUMENTS_PRINTED),
            (r#"1 1.000000 execveat(3</bin>, "x", ["x"], 0x7fff, 0) = 0 <0.000100>"#, ARGUMENTS_PRINTED),
            (r#"1 1.000000 write(1</d/a>, "key=v"..., 5) = 5 <0.000010>"#, DATA_PRINTED),
            (r#"1 1.000000 writev(3</d/a>, [{iov_base=""..., iov_len=1}, {iov_base="Authorization: x", iov_len=16}], 2) = 17 <0.000010>"#, DATA_PRINTED),
            (r#"1 1.000100 <... read resumed>"secret"..., 5) = 5 <0.000100>"#, DATA_PRINTED),
            (r#"1 1.000000 recvfrom(5<UDPv6:[3]>, "secret"..., 512, 0, {sa_family=AF_INET6, sin6_port=htons(53), sin6_flowinfo=htonl(0), inet_pton(AF_INET6, "fe80::1", &sin6_addr), sin6_scope_id=0}, [28]) = 40 <0.000010>"#, DATA_PRINTED),
        ];
        for (l, k) in printing {
            let mut t = Tracer::new(&o, true, None);
            if l.contains("resumed") {
                t.line("1 1.000000 read(3</d/a>,  <unfinished ...>\n");
            }
            t.line(&format!("{l}\n"));
            assert_eq!(t.notes.get(k), Some(&1), "{l}: {:?}", t.notes);
            let doc = metrics_document(&t, &o);
            assert!(doc["notes"]["trace_may_hold_secrets"].as_str().unwrap().contains("verbose=!execve,execveat -s 0"), "{l}");
        }
    }

    #[test]
    fn descriptors_and_their_paths() {
        assert_eq!(fd_arg("3</p>"), (Some(3), Some("/p".into())));
        assert_eq!(fd_arg("AT_FDCWD</d>"), (None, Some("/d".into())));
        assert_eq!(fd_arg("3"), (Some(3), None));
        assert_eq!(fd_arg("x"), (None, None));
        assert_eq!(fd_arg("3<p"), (None, None));
        assert_eq!(fd_arg("4</dev/null<char 1:3>>"), (Some(4), Some("/dev/null".into())));
        assert_eq!(fd_arg("5</gone (deleted)>"), (Some(5), Some("/gone".into())));
        // strace 6.8 prints `(deleted)` after the brackets (FS_API_SWEEP.md S-5)
        assert_eq!(fd_arg("5</gone>(deleted)"), (Some(5), Some("/gone".into())));
        assert_eq!(fd_arg("AT_FDCWD</gone>(deleted)"), (None, Some("/gone".into())));
        assert_eq!(fd_arg("5</gone>(other)"), (None, None));
        assert_eq!(fd_path(r"/a\74b\76"), "/a<b>");
    }

    /// The Python implementation's cases (`builder/tests/test_trace.py` until 2026-10-29): a
    /// descriptor's `-yy` path is unescaped as a quoted string is, and its commas do not split.
    #[test]
    fn escaped_descriptor_paths_as_the_python_had_them() {
        assert_eq!(fd_arg(r"3</r/caf\303\251>"), (Some(3), Some("/r/café".into())));
        assert_eq!(fd_arg(r"3</r/c\74d\76e>"), (Some(3), Some("/r/c<d>e".into())));
        assert_eq!(fd_arg(r"3</r/x\\y>"), (Some(3), Some(r"/r/x\y".into())));
        assert_eq!(fd_arg("AT_FDCWD</r/a b>"), (None, Some("/r/a b".into())));
        assert_eq!(fd_arg(r"4</r/caf\303\251 (deleted)>"), (Some(4), Some("/r/café".into())));
        assert_eq!(fd_arg(r"1</dev/n\74ll\76<char 1:3>>"), (Some(1), Some("/dev/n<ll>".into())));
        assert_eq!(fd_arg("0</dev/null<char 1:3>>"), (Some(0), Some("/dev/null".into())));
        assert_eq!(split_args(r#"3</r/c\74d,e\76>, "x"..., 4096"#), vec![r"3</r/c\74d,e\76>", r#""x"..."#, "4096"]);
        assert_eq!(split_args(r#"3</d/a, b>, "x, \"y\"", 10"#), vec!["3</d/a, b>", r#""x, \"y\"""#, "10"]);
        assert_eq!(split_args(r#"AT_FDCWD</cwd>, "p", O_RDONLY|O_CLOEXEC"#), vec!["AT_FDCWD</cwd>", r#""p""#, "O_RDONLY|O_CLOEXEC"]);
        assert_eq!(split_args(r#"5, [{iov_base="a,b", iov_len=3}, {iov_base="", iov_len=5}], 2"#), vec!["5", r#"[{iov_base="a,b", iov_len=3}, {iov_base="", iov_len=5}]"#, "2"]);
        assert_eq!(c_string(r#""caf\303\251""#), Some("café".into()));
    }

    /// `CLONE_FILES` read from the flags argument only, whole flag names only.
    #[test]
    fn shares_files_reads_the_flags_argument_only() {
        let legacy = "child_stack=0x7f5c3a1fdfb0, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, parent_tid=[101], tls=0x7f5c3a1fe700, child_tidptr=0x7f5c3a1fe9d0";
        let clone3 = "{flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID, child_tid=0x7f5c3a1fe9d0, parent_tid=0x7f5c3a1fe9d0, exit_signal=0, stack=0x7f5c399fd000, stack_size=0x7fff00, tls=0x7f5c3a1fe6c0} => {parent_tid=[101]}, 88";
        assert!(shares("clone", legacy, "CLONE_FILES"));
        assert!(shares("clone3", clone3, "CLONE_FILES"));
        assert!(!shares("clone", "child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f", "CLONE_FILES"));
        assert!(!shares("clone", "child_stack=NULL, flags=CLONE_FILESYSTEM_X", "CLONE_FILES"));
        assert!(!shares("fork", "flags=CLONE_FILES", "CLONE_FILES"));
    }

    #[test]
    fn escapes_undone_or_left() {
        assert_eq!(unescape(r"caf\303\251"), "café");
        assert_eq!(unescape(r"a\nb\t\\\x41"), "a\nb\t\\A");
        assert_eq!(unescape(r"\q"), r"\q");
        assert_eq!(unescape(r"end\"), r"end\");
        assert_eq!(unescape(r"\777"), r"\777");
        assert_eq!(unescape(r"\xZZ"), r"\xZZ");
        assert_eq!(unescape(r"\u00e9"), r"\xe9");
        assert_eq!(unescape(r"\N{x}"), r"\N{x}");
        assert_eq!(unescape("plain"), "plain");
        assert_eq!(unescape("\u{4e2d}\\n"), "\u{4e2d}\\n");
        assert_eq!(c_string(r#""a\"b""#), Some("a\"b".into()));
        assert_eq!(c_string("x"), None);
        assert_eq!(c_string("\""), None);
    }

    #[test]
    fn paths_normalize_as_linux_resolves_them() {
        assert_eq!(normpath("//d"), "/d");
        assert_eq!(normpath("///d/./e/../f"), "/d/f");
        assert_eq!(normpath(""), ".");
        assert_eq!(normpath("a/../.."), "..");
        assert_eq!(normpath("/.."), "/");
        assert_eq!(join("/a/", "b"), "/a/b");
        assert_eq!(join("", "b"), "b");
        assert_eq!(join("/a", "/b"), "/b");
        assert!(abspath("x").ends_with("/x"));
        assert_eq!(abspath("/a/b/.."), "/a");
    }

    #[test]
    fn globs_as_fnmatch() {
        assert!(glob("a/b.aeiou-x", "*.aeiou-*"));
        assert!(glob("abc", "a?c"));
        assert!(glob("a1", "a[0-9]"));
        assert!(!glob("ab", "a[!b]"));
        assert!(glob("a[", "a["));
        assert!(glob("", "*"));
        assert!(!glob("abc", "a*d"));
        assert!(glob("a]", "a[]]"));
    }

    #[test]
    fn line_prefixes() {
        assert_eq!(prefix("[pid  12] 1.5 open("), (12, Some("1.5"), "open("));
        assert_eq!(prefix("12 10:00:01.25 x"), (12, Some("10:00:01.25"), "x"));
        assert_eq!(prefix("10:00:01 x"), (0, Some("10:00:01"), "x"));
        assert_eq!(prefix("x"), (0, None, "x"));
        assert_eq!(prefix("7 x"), (7, None, "x"));
        assert_eq!(seconds("01:00:01.5"), 3601.5);
        assert_eq!(resumed("<... read resumed> , 3) = 3"), Some(("read", ", 3) = 3")));
        assert_eq!(resumed("<... resumed>"), None);
        assert_eq!(ret_token("0x7f = x"), Some(("0", 1)));
        assert_eq!(ret_token("?"), Some(("?", 1)));
        assert_eq!(ret_token("x"), None);
        assert_eq!(int0("012"), None);
        assert_eq!(int0("0x10"), Some(16));
        assert_eq!(int0("-0o7"), Some(-7));
    }

    #[test]
    fn aio_arrays() {
        let s = "[{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/a, b>, aio_buf=0x1, aio_nbytes=4096, aio_offset=0}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_FSYNC, aio_fildes=4}]";
        let cbs = iocbs(s);
        assert_eq!(cbs.len(), 2);
        assert_eq!((cbs[0].fd, cbs[0].path.as_deref(), cbs[0].nbytes, cbs[0].offset), (3, Some("/d/a, b"), 4096, 0));
        assert_eq!((cbs[1].op.as_str(), cbs[1].path.as_deref(), cbs[1].nbytes, cbs[1].offset), ("FSYNC", None, 0, 0));
        assert!(iocbs("aio_data=, x").is_empty());
        // every request kind as strace 6.8 prints it (FS_API_SWEEP.md S-6): the syncs, NOOP, and
        // POLL end at the descriptor, a vectored request has an iovec and no `aio_nbytes`, and
        // `aio_rw_flags` comes before the opcode; none runs into the next request
        let s = r#"[{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</r/f>, aio_buf=0x5bc64f97d040, aio_nbytes=4096, aio_offset=4096}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_FSYNC, aio_fildes=3</r/f>}, {aio_data=0x3, aio_lio_opcode=IOCB_CMD_PWRITEV, aio_fildes=3</r/f>, aio_buf=[{iov_base="xxxxxxxx"..., iov_len=4096}, {iov_base="xxxxxxxx"..., iov_len=4096}], aio_offset=0}, {aio_data=0x4, aio_rw_flags=RWF_DSYNC, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</r/f>, aio_buf="xxxxxxxx"..., aio_nbytes=4096, aio_offset=4096}, {aio_data=0x5, aio_lio_opcode=IOCB_CMD_FDSYNC, aio_fildes=3</r/f>(deleted)}, {aio_data=0x6, aio_lio_opcode=IOCB_CMD_PREADV, aio_fildes=3</r/f>, aio_buf=[{iov_base=0x5bc64f97d040, iov_len=4096}, {iov_base=0x5bc64f97e040, iov_len=512}], aio_offset=8192}, {aio_data=0x7, aio_lio_opcode=IOCB_CMD_NOOP, aio_fildes=3</r/f>}, {aio_data=0x9, aio_lio_opcode=IOCB_CMD_POLL, aio_fildes=3</r/f>, aio_buf=POLLIN}, {aio_data=0xa, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=4</r/c\74d\76>, aio_buf=0x1, aio_nbytes=10, aio_offset=20, aio_flags=IOCB_FLAG_RESFD, aio_resfd=9}, ...]"#;
        let got: Vec<(String, String, i64, Option<String>, i64, i64)> = iocbs(s).into_iter().map(|c| (c.data, c.op, c.fd, c.path, c.nbytes, c.offset)).collect();
        let f = || Some("/r/f".to_string());
        assert_eq!(
            got,
            vec![
                ("0x1".into(), "PREAD".into(), 3, f(), 4096, 4096),
                ("0x2".into(), "FSYNC".into(), 3, f(), 0, 0),
                ("0x3".into(), "PWRITEV".into(), 3, f(), 8192, 0),
                ("0x4".into(), "PWRITE".into(), 3, f(), 4096, 4096),
                ("0x5".into(), "FDSYNC".into(), 3, f(), 0, 0),
                ("0x6".into(), "PREADV".into(), 3, f(), 4608, 8192),
                ("0x7".into(), "NOOP".into(), 3, f(), 0, 0),
                ("0x9".into(), "POLL".into(), 3, f(), 0, 0),
                ("0xa".into(), "PREAD".into(), 4, Some("/r/c<d>".into()), 10, 20),
            ]
        );
        assert_eq!(events("[{data=0x1, obj=0x2, res=4096, res2=0}, {data=0x3, obj=0x4, res=-5}]"), vec![("0x1".to_string(), 4096), ("0x3".to_string(), -5)]);
        assert_eq!(iov_lens("[{iov_base=\"\", iov_len=3}, {iov_base=\"\", iov_len=4}]"), 7);
        assert!(shares("clone3", "{flags=CLONE_VM|CLONE_FILES, exit_signal=0}", "CLONE_FILES"));
        assert!(!shares("clone", "child_stack=NULL, flags=CLONE_VM, x=CLONE_FILES", "CLONE_FILES"));
        assert!(!shares("fork", "flags=CLONE_FILES", "CLONE_FILES"));
        assert!(!shares("clone", "xflags=CLONE_FILES", "CLONE_FILES"));
        assert!(!shares("clone", "flags=CLONE_FILESX", "CLONE_FILES"));
        assert_eq!(errno_name(2), "ENOENT");
        assert_eq!(errno_name(99), "E99");
    }
}

//! `aeiou-trace capture` (`DESIGN_REVIEW.md` §3.96, brief item 54, phase 1): start a command
//! under a trace and keep, beside the trace, the record of what was captured and how. The
//! source in phase 1 is strace (`strace -f --seccomp-bpf ...`, the man page's line with
//! `%network`); eBPF is phase 3; phase 2, the HTTP-head shim and the anchors, is `requests.rs`.
//!
//! The checks are the capture's first step, every time: each node checks itself (`node_checks`),
//! rank 0 compares the nodes (`cross_checks`), and any check failing on any node, not waived by
//! name with `--accept`, starts nothing anywhere. On several nodes the capture joins the
//! runner's coordinator (`coord.rs`): `Hello` carries the node's document (its facts and its
//! checks) as its options block, rank 0 measures every rank's clock against its own
//! (`Server::clocks`), judges, and either stops every rank with the table or shares the table
//! with `Start`. Then each node makes its directory and drops its cache, and the barrier
//! `capture-start` releases every command together: none starts before every node is ready. At
//! the end each rank sends its summary with `Done`, rank 0 measures the clocks again and writes
//! `capture-set.json`.
//!
//! The capture directory (`-o DIR`, new or empty; `%h` the host, `%p` the pid): `trace.txt`,
//! the strace text every reader reads, and `capture.json` (`aeiou_capture: 1`), the record.
//! Under `--requests shim` (phase 2, the default with an `--endpoint`) the command also runs
//! with the capture's library preloaded (`requests.rs`), and the directory holds its log,
//! `requests.bin`, and the requests made of it, `requests.jsonl`; with an `--endpoint` an
//! anchor is sent to each at the start and the end, with or without the library.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::coord::{Coordinator, Server, Tcp};
use crate::run::{hostname, unix_now};

/// Every check, by the name `--accept` waives it by. The first ten each node makes of
/// itself; the last four rank 0 makes across the nodes.
pub const CHECKS: [&str; 14] = ["source", "root", "clock", "output-local", "output-outside-roots", "space", "alone", "cold", "requests", "fault-around", "release", "same-source", "mounts", "clock-offset"];

/// The kernel's setting of how many bytes around a faulting page a read fault maps when they
/// are in the page cache (`mm/memory.c`, 65536 by default), in debugfs, root's alone.
pub const FAULT_AROUND: &str = "/sys/kernel/debug/fault_around_bytes";

/// The calls strace traces: the man page's set (`aeiou-trace(1)`), and `%network`, since an
/// owner cannot know whether descriptors pass over a socket (`SCM_RIGHTS`) or an object client
/// talks to the store.
pub const TRACE_SET: &str = "trace=%file,%desc,%process,%network,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy";

/// The free space below which `space` fails: a trace of a busy job grows by hundreds of
/// megabytes a minute.
pub const MIN_FREE: u64 = 1 << 30;

/// A clock further from rank 0's than this, beyond what the measurement can tell, fails
/// `clock-offset`: a synchronized cluster is within a millisecond.
pub const MAX_OFFSET_S: f64 = 0.010;

/// Rounds of the clock exchange per rank (`Server::clocks`).
pub const CLOCK_ROUNDS: usize = 8;

/// What a capture under strace cannot see, recorded in every record.
pub const NOT_SEEN_STRACE: [&str; 6] = [
    "loads and stores to mapped memory (mmap): the page faults they cause are not system calls",
    "io_uring operations: io_uring_enter is traced, the submission queue's entries are not",
    "when a libaio request completed: io_getevents shows when its result was collected, and a result read from the context's ring in user space, with no call, is not seen at all",
    "which thread issued a POSIX AIO request (aio_read, lio_listio), when, and when its result was collected: glibc's helper threads make its calls, traced as their own",
    "object-store requests: the sockets' calls are traced, the HTTP heads are not (the capture's library, --requests shim, or the store's own log)",
    "which reads the page cache served",
];

/// What a capture under eBPF cannot see of `io_uring` when its requests are traced (in place of
/// strace's line on it, `NOT_SEEN_STRACE[1]`).
pub const NOT_SEEN_URING: [&str; 3] = [
    "which thread asked for an io_uring request the kernel's SQPOLL thread submitted: its records carry that thread's id",
    "the contents of IORING_OP_URING_CMD requests (a driver's own commands, NVMe passthrough): their operation alone",
    "when an io_uring completion was reaped: an application reads them from the ring's shared memory with no call",
];

/// What a capture under eBPF cannot see of libaio when its completions are traced at
/// `aio_complete_rw` (in place of strace's line on it, `NOT_SEEN_STRACE[2]`): the kernel's BTF
/// has no `aio_complete` (DESIGN_REVIEW.md §3.98 "Phase 4 step 3").
pub const NOT_SEEN_AIO_RW: &str = "when a libaio fsync or poll request completed: this kernel's BTF has no aio_complete, so the completions of reads and writes alone are traced (at aio_complete_rw); the others are counted when io_getevents collects them";

/// What a capture under eBPF cannot see of mapped memory when its faults are traced (in place of
/// strace's line on it, `NOT_SEEN_STRACE[0]`); the last when a first touch may not fault.
pub const NOT_SEEN_FAULTS: [&str; 5] = [
    "loads and stores to a mapped page after its first: a page faults once, and stays mapped until it is unmapped or reclaimed",
    "the readahead a fault starts and the writeback a store leads to: the kernel's own reads and writes, not the application's",
    "faults on anonymous memory and on code: not file data",
    "first touches of the other pages of a large folio: a fault maps the whole folio its page is in (up to 2 MiB), as the file happened to be cached (by large writes, or readahead), so an aeiou_fault is where touches began, at the granularity the kernel mapped; the pages each fault mapped are not recorded (brief item 67)",
    "first touches of pages the kernel's fault-around mapped beside a faulting one: the fault-around check was waived",
];

/// `NOT_SEEN_FAULTS[4]` where the check passed at the capture's start and failed at its end.
pub const NOT_SEEN_FAULT_AROUND_CHANGED: &str = "first touches of pages the kernel's fault-around mapped beside a faulting one: the host's fault-around changed during the capture (another capture as root ending, or an administrator), and the fault-around check, taken at its start and at its end, failed at its end";

/// Why a first touch may not have faulted (the trace's line), from the `fault-around` check at
/// the capture's start (`None` where faults are not traced; `false` only where it was waived)
/// and at its end (taken where the start passed).
fn first_touch_why(start: Option<bool>, end: Option<bool>) -> Option<&'static str> {
    match (start, end) {
        (Some(false), _) => Some(crate::ebpf_text::FAULT_AROUND_WAIVED),
        (Some(true), Some(false)) => Some(crate::ebpf_text::FAULT_AROUND_CHANGED),
        _ => None,
    }
}

/// `NOT_SEEN_FAULTS` for a capture whose faults are traced, the last line as `first_touch_why` says.
fn faults_not_seen(why: Option<&str>) -> Vec<&'static str> {
    let mut v = NOT_SEEN_FAULTS[..4].to_vec();
    match why {
        Some(crate::ebpf_text::FAULT_AROUND_CHANGED) => v.push(NOT_SEEN_FAULT_AROUND_CHANGED),
        Some(_) => v.push(NOT_SEEN_FAULTS[4]),
        None => {}
    }
    v
}

/// What a capture under eBPF cannot see of POSIX AIO when its functions are traced (in place of
/// strace's line on it, `NOT_SEEN_STRACE[3]`; DESIGN_REVIEW.md §3.98 "Phase 4 step 4").
pub const NOT_SEEN_PAIO: [&str; 2] = [
    "POSIX AIO of a program linked statically or run on another C library than the one probed (musl's, a container's): its helper threads' calls are traced as their own (conversion.posix_aio_libraries_not_traced names those the command mapped)",
    "when an application noticed a POSIX AIO request was done by polling aio_error, which is not traced (a loop calls it); aio_return, aio_suspend, and the helper's call are",
];

/// What a capture under eBPF cannot see beyond what strace cannot, recorded in every record.
pub const NOT_SEEN_EBPF: [&str; 4] = [
    "the lengths of vectored AIO requests (IOCB_CMD_PREADV, IOCB_CMD_PWRITEV): their iovec arrays are not copied, the requests are left out of trace.txt and counted (conversion.vectored_aio_left_out)",
    "execve's arguments and environment: not copied (the path is), so no secret in them reaches the trace",
    "the files of the descriptors a recvmsg receives (SCM_RIGHTS), whose calls show no path (the calls that moved data on them: conversion.files_unnamed, calls_unnamed, and maps_unnamed), and which pipe or socket a descriptor is, whose calls show its kind alone",
    "the paths of descriptors as the kernel named them: they are resolved from the recorded opens, their symbolic links as the command's own calls made and moved them, and the others as they are when the capture is converted (an open through one of those changed since keeps the link's name, counted, conversion.links_changed_since_opened; one through a link removed since keeps it uncounted)",
];

/// The strace source's line, less `-E` and `-o`: `-v` prints arrays whole, but
/// `-e verbose=!execve,execveat` prints execve's argument list and environment as their
/// addresses (as the eBPF converter does) and `-s 0` no call's bytes, so neither a secret in
/// them nor anything a read or a write carries reaches the trace (brief item 62,
/// `DESIGN_REVIEW.md` §3.97); paths, `-y`'s, and arrays are printed whole. `-y` and not
/// `-yy` (since 2026-12-30): for a socket's address, which no reader uses, strace asks the kernel
/// for all of the host's sockets, at each new one, 19 ms a connection against 3, and 87 beside
/// 20,000 idle sockets; and `-yy` looks at each descriptor it prints, a GETATTR a READ on NFS.
pub fn strace_line() -> Vec<String> {
    ["strace", "-f", "--seccomp-bpf", "-ttt", "-T", "-y", "-v", "-e", "verbose=!execve,execveat", "-s", "0", "-e", TRACE_SET].iter().map(|s| s.to_string()).collect()
}

pub const REDACTED: &str = "<redacted>";

fn name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"_.-".contains(&b)
}

/// `name` an option's or a variable's name (`--NAME`, `NAME`, Hydra's `+NAME`, `++NAME`; letters,
/// digits, `_.-`), not a script's text.
fn plain_name(name: &str) -> bool {
    let bare = name.trim_start_matches(['-', '+']);
    name.len() - bare.len() <= 2 && !bare.is_empty() && bare.bytes().all(name_byte)
}

/// The short words that name a secret as a name's last one (`--pass`, `DB_PASS`), and are parts
/// of names that do not (`--bypass`, `--compass`).
const SECRET_LAST: [&str; 9] = ["pass", "pwd", "passphrase", "passcode", "cred", "creds", "sig", "hmac", "bearer"];

/// A `plain_name` holding a word of `aeiou_interpose::secret::WORDS`, or whose last word is one
/// of `SECRET_LAST`; `PWD` alone is the shell's directory.
fn secret_name(name: &str) -> bool {
    let last = name.rsplit(['_', '.', '-']).next().unwrap_or(name);
    plain_name(name) && (aeiou_interpose::secret::secret_word(name.as_bytes()) || (name != "PWD" && SECRET_LAST.iter().any(|w| last.eq_ignore_ascii_case(w))))
}

/// `u`, a URL or a text with URLs in it (a script's), with each one's password
/// (`scheme://user:password@host`) and what signs it (a presigned URL's `X-Amz-Signature`, a
/// SAS's `sig`) replaced. In a text, one with a space, a URL ends at a space or a quote.
pub fn scrub_url(u: &str) -> String {
    let text = u.contains(char::is_whitespace);
    let ends = |c: char| text && (c.is_whitespace() || "\"'`".contains(c));
    let mut out = Vec::with_capacity(u.len());
    for piece in u.split_inclusive(ends) {
        let url = piece.trim_end_matches(ends);
        aeiou_interpose::secret::url(url.as_bytes(), REDACTED.as_bytes(), &mut |p| out.extend_from_slice(p));
        out.extend_from_slice(&piece.as_bytes()[url.len()..]);
    }
    // pieces are cut at ASCII bytes, so this is the text's own UTF-8
    String::from_utf8(out).unwrap_or_else(|_| REDACTED.to_string())
}

/// The quote at `t[i..]`, escaped or not (`"`, `\"`): its length.
fn quote_at(t: &str, i: usize) -> Option<usize> {
    let n = t.as_bytes()[i..].iter().take_while(|b| **b == b'\\').count();
    matches!(t.as_bytes().get(i + n), Some(b'"' | b'\'' | b'`')).then_some(n + 1)
}

/// The end of the quoted text that begins at `t[i..]` after the quote `q`: the next `q`, for one
/// not escaped the next not escaped, or the text's end.
fn quote_ends(t: &str, i: usize, q: &str) -> usize {
    let escaped = |j: usize| q.len() == 1 && t[i..j].bytes().rev().take_while(|b| *b == b'\\').count() % 2 == 1;
    t[i..].match_indices(q).map(|(j, _)| i + j).find(|&j| !escaped(j)).unwrap_or(t.len())
}

/// Past the bracket that closes the one at `t[i..]`, the quoted text between them whole, or the
/// text's end.
fn bracket_ends(t: &str, i: usize) -> usize {
    let b = t.as_bytes();
    let (mut j, mut depth) = (i, 0);
    while j < b.len() {
        if let Some(n) = quote_at(t, j) {
            j = quote_ends(t, j + n, &t[j..j + n]) + n;
            continue;
        }
        match b[j] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'\\' => j += 1,
            _ => {}
        }
        j += 1;
        if depth == 0 {
            return j;
        }
    }
    b.len()
}

/// The value that begins at `t[i..]`, what of it to replace: a quoted one's text; else to the
/// blank or the quote that ends it, a quote inside it (`a"b c"`), an escaped blank, and what
/// brackets hold (`$(cat f)`, `["a", "b"]`) its own, less what closes a list or a command after it.
fn one_value(t: &str, i: usize) -> std::ops::Range<usize> {
    let b = t.as_bytes();
    let ends = |k: usize| b.get(k).is_none_or(|c| c.is_ascii_whitespace() || b",;:)]}|&".contains(c));
    let (mut start, mut j) = (i, i);
    if let Some(n) = quote_at(t, i) {
        start = i + n;
        let text = if t[start..].starts_with("$(") { bracket_ends(t, start + 1) } else { start };
        let end = quote_ends(t, text, &t[i..start]);
        j = end + n;
        if ends(j) || quote_at(t, j).is_some_and(|m| ends(j + m)) {
            return start..end;
        }
    }
    let mut whole = j;
    while j < b.len() && !b[j].is_ascii_whitespace() {
        match quote_at(t, j) {
            Some(n) if ends(j + n) => break,
            Some(n) => j = (quote_ends(t, j + n, &t[j..j + n]) + n).min(b.len()),
            None if b"([{".contains(&b[j]) => (j, whole) = (bracket_ends(t, j), bracket_ends(t, j)),
            None => j += if b[j] == b'\\' { 2 } else { 1 },
        }
    }
    // an escape before a character of several bytes, or at the text's end
    j = (j.min(b.len())..=b.len()).find(|&j| t.is_char_boundary(j)).unwrap_or(b.len());
    let whole = whole.min(j);
    start..whole + t[whole..j].trim_end_matches([';', ',', ')', ']', '}']).len()
}

/// `one_value`, and those a program adds to it (`"Bearer " + "X"`).
fn value_at(t: &str, i: usize) -> std::ops::Range<usize> {
    let b = t.as_bytes();
    let blank = |i: usize| (i..b.len()).find(|&j| !b[j].is_ascii_whitespace()).unwrap_or(b.len());
    let mut v = one_value(t, i);
    loop {
        let plus = blank(v.end + quote_at(t, v.end).unwrap_or(0));
        if b.get(plus) != Some(&b'+') || !(b.get(plus + 1).is_some_and(u8::is_ascii_whitespace) || quote_at(t, plus + 1).is_some()) {
            return v;
        }
        v.end = one_value(t, blank(plus + 1)).end;
    }
}

/// Where the value of the secret's name `t[at..end]` is in a text, or nothing where none follows:
/// `NAME=value`, `NAME: value`, `"NAME": "value"`, `["NAME"] = "value"`, and, for an option, a
/// `setenv`, or a quoted name before a quoted value in a list, the next word; `NAME 'value'`
/// (SQL's); and a list of variables' `"name": "NAME", "value": "value"`.
fn value_of(t: &str, at: usize, end: usize) -> Option<std::ops::Range<usize>> {
    let b = t.as_bytes();
    let blank = |mut i: usize| {
        while i < b.len() && (b[i].is_ascii_whitespace() || (b[i] == b'\\' && b.get(i + 1) == Some(&b'\n'))) {
            i += 1;
        }
        i
    };
    // the quote the name is in, `"NAME"` or `"NAME: value"`
    let before = t[..at].bytes().rev().skip(1).take_while(|c| *c == b'\\').count();
    let around = at.checked_sub(1 + before).and_then(|i| quote_at(t, i)).map(|n| &t[at - n..at]);
    let quoted = around.is_some_and(|q| t[end..].starts_with(q));
    let after = if quoted { end + around.unwrap().len() } else { end };
    let mut i = blank(after);
    if quoted && b.get(i) == Some(&b']') {
        i = blank(i + 1);
    }
    let line_end = |from: usize| t[from..].find('\n').map_or(t.len(), |n| from + n);
    // a list may go on past its line
    let past = |from: usize, to: usize| if b.get(from).is_some_and(|c| b"([{$".contains(c)) { to.max(value_at(t, from).end) } else { to };
    let next = if b.get(i) == Some(&b',') { blank(i + 1) } else { i };
    if next > end && t[next..].starts_with("value:") {
        // YAML's `value: X`, of a `name: NAME`
        let from = blank(next + 6);
        return Some(if quote_at(t, from).is_some() { value_at(t, from) } else { from..past(from, line_end(from)) });
    }
    if t[i..].starts_with("+=") {
        i += 1;
    }
    let sign = i;
    while i < b.len() && b":=>".contains(&b[i]) && i < sign + 2 {
        i += 1;
    }
    if i > sign {
        // `NAME= command` sets nothing
        let from = if sign > after || b[sign] == b':' || quoted { blank(i) } else { i };
        let name = t[at..end].to_ascii_lowercase();
        // `"key": "NAME", "value": "X"`: the name of a variable, whose turn comes
        if name == "key" && quoted {
            let v = value_at(t, from);
            let comma = blank((v.end + quote_at(t, v.end).unwrap_or(0)).min(b.len()));
            let word = blank((comma + 1).min(b.len()));
            if b.get(comma) == Some(&b',') && quote_at(t, word).is_some() && t[value_at(t, word)].eq_ignore_ascii_case("value") && secret_name(&t[v]) {
                return None;
            }
        }
        let scheme = t[from..].split(|c: char| !c.is_ascii_alphanumeric()).next().unwrap_or("").to_ascii_lowercase();
        let words = name.contains("auth") || name.contains("cookie") || ["bearer", "basic", "digest", "token", "apikey", "negotiate"].contains(&scheme.as_str());
        // a line of its own, `password: X Y`
        let line_of_its_own = || b[sign] == b':' && t[..at].bytes().rev().take_while(|c| *c != b'\n').all(|c| b" \t-".contains(&c));
        let whole_line = !quoted && around.is_none() && line_of_its_own();
        if (words || whole_line || b[sign] == b':' && around.is_some()) && !quoted && quote_at(t, from).is_none() {
            // a header's value is of several words, to the end of its quotes or its line
            let line = line_end(from);
            let to = match around {
                Some(q) => quote_ends(t, from, q),
                None if whole_line => line,
                None => (from..line).find(|&j| t.is_char_boundary(j) && quote_at(t, j).is_some()).unwrap_or(line),
            };
            return Some(from..past(from, to));
        }
        return Some(value_at(t, from));
    }
    if quoted && b.get(i) == Some(&b',') {
        let from = blank(i + 1);
        let n = quote_at(t, from)?;
        let mut v = value_at(t, from);
        // the name's own value where the next word is the name of it (`"value": "X"`), past the
        // members before it; the first's where there is none
        let (mut n, mut first) = (n, None);
        loop {
            let colon = blank((v.end + n).min(b.len()));
            if b.get(colon) != Some(&b':') {
                return Some(first.unwrap_or(v));
            }
            let of = value_at(t, blank(colon + 1));
            if t[v.clone()].eq_ignore_ascii_case("value") {
                return Some(of);
            }
            let end = (of.end + quote_at(t, of.end).unwrap_or(0)).min(b.len());
            first.get_or_insert(of);
            let comma = blank(end);
            let word = blank((comma + 1).min(b.len()));
            match quote_at(t, word).filter(|_| b.get(comma) == Some(&b',')) {
                Some(q) => (v, n) = (value_at(t, word), q),
                None => return first,
            }
        }
    }
    let option = b[at] == b'-' || t[..at].trim_end().ends_with("setenv");
    let given = option && b.get(i) != Some(&b'-') || !quoted && quote_at(t, i).is_some();
    (given && i > after).then(|| value_at(t, i))
}

/// `t`, a script's text, a connection string, a document in JSON, with the value of every option
/// and variable in it named as a secret replaced, and its URLs scrubbed (`scrub_url`). Where the
/// text can be read two ways, more is replaced (RC6; before, a text's names were left alone, and
/// a secret after one with them).
pub fn scrub_text(t: &str) -> String {
    let b = t.as_bytes();
    let (mut out, mut kept, mut i) = (String::with_capacity(t.len()), 0, 0);
    // whether the word so far is a URL with parameters or its address, and how far that is read
    let (mut url, mut read) = (false, 0);
    while i < b.len() {
        if !name_byte(b[i]) && b[i] != b'+' {
            i += 1;
            continue;
        }
        let end = (i..b.len()).find(|&j| !(name_byte(b[j]) || j < i + 2 && b[j] == b'+')).unwrap_or(b.len());
        for j in std::mem::replace(&mut read, i)..i {
            // a blank or a quote ends a word
            url = !(b[j].is_ascii_whitespace() || b"\"'`".contains(&b[j])) && (url || b[j] == b'?' || b[j..].starts_with(b"://"));
        }
        // a URL's parameters are `scrub_url`'s, and a path's parts are no names
        let prev = i.checked_sub(1).map(|j| b[j]);
        let own = if url { matches!(prev, Some(b',' | b';')) } else { prev != Some(b'/') };
        let value = (own && secret_name(&t[i..end])).then(|| value_of(t, i, end)).flatten();
        i = end;
        if let Some(v) = value.filter(|v| !v.is_empty()) {
            out += &t[kept..v.start];
            out += REDACTED;
            (kept, i) = (v.end, v.end);
        }
    }
    out += &t[kept..];
    scrub_url(&out)
}

/// One argument, or the value of one, as `scrub_argv` keeps it.
fn scrub_arg(a: &str) -> String {
    if let Some((name, value)) = a.split_once('=') {
        if secret_name(name) {
            return format!("{name}={REDACTED}");
        }
        if plain_name(name) {
            return format!("{name}={}", scrub_arg(value));
        }
    }
    // a header, with the space after its colon or without
    match a.split_once(':') {
        Some((name, value)) if !value.starts_with("//") && secret_name(name) => format!("{name}:{}{REDACTED}", if value.starts_with(' ') { " " } else { "" }),
        _ => scrub_text(a),
    }
}

/// The command line as a record keeps it (brief item 62): the value of a `NAME=value`, a
/// `--NAME=value`, a header's `NAME: value`, or the argument after a `--NAME` (unless itself an
/// option) whose name is a secret's (`secret_name`), and a URL's password and
/// signature (`scrub_url`), replaced by `<redacted>`; and the indices replaced. A `NAME=value`
/// whose own name says nothing has its value read the same way (`--header=Authorization: X`,
/// `--env=API_KEY=X`), and the text of a script or a document has every such name in it read so
/// (`scrub_text`). By name and pattern alone: a secret passed by position is not found
/// (`--argv none`).
pub fn scrub_argv(argv: &[String]) -> (Vec<String>, Vec<usize>) {
    let mut out = Vec::with_capacity(argv.len());
    let mut at = Vec::new();
    let mut value_next = false;
    for (i, a) in argv.iter().enumerate() {
        let s = if i == 0 {
            a.clone()
        } else if value_next && !a.starts_with('-') {
            REDACTED.to_string()
        } else {
            scrub_arg(a)
        };
        value_next = i > 0 && a.starts_with('-') && !a.contains('=') && secret_name(a);
        if s != *a {
            at.push(i);
        }
        out.push(s);
    }
    (out, at)
}

/// The environment a record keeps, a fixed list, never the whole environment.
pub const ENVIRONMENT: [&str; 7] = ["SLURM_JOB_ID", "SLURM_NODEID", "SLURM_PROCID", "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR"];

/// File systems a capture directory must not be on: the trace is written for every traced call,
/// and on shared storage it is load on the system under test.
pub fn network_fs(fs_type: &str) -> bool {
    const NET: [&str; 18] = ["nfs", "nfs4", "cifs", "smb3", "smbfs", "lustre", "gpfs", "beegfs", "ceph", "glusterfs", "9p", "virtiofs", "panfs", "wekafs", "orangefs", "afs", "ncpfs", "pvfs2"];
    NET.contains(&fs_type) || fs_type == "fuse" || fs_type.starts_with("fuse.")
}

// ---------------------------------------------------------------- mounts

/// One line of `/proc/self/mountinfo`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mount {
    pub mount_point: String,
    pub fs_type: String,
    pub source: String,
    /// The mount's own options (field 6), then the superblock's (after the separator).
    pub options: String,
    pub super_options: String,
}

/// `\040` and its kind, as the kernel escapes a space, tab, newline, and backslash.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The mounts of a mountinfo text, in its order (a later one is mounted over an earlier one at
/// the same point). Lines that are not mountinfo's are left out.
pub fn mountinfo(text: &str) -> Vec<Mount> {
    text.lines()
        .filter_map(|l| {
            let (left, right) = l.split_once(" - ")?;
            let f: Vec<&str> = left.split(' ').collect();
            let r: Vec<&str> = right.split(' ').collect();
            if f.len() < 6 || r.len() < 3 {
                return None;
            }
            Some(Mount { mount_point: unescape(f[4]), fs_type: r[0].to_string(), source: unescape(r[1]), options: f[5].to_string(), super_options: r[2].to_string() })
        })
        .collect()
}

/// `path` is `base` or below it, by whole components.
pub fn under(path: &Path, base: &Path) -> bool {
    path.starts_with(base)
}

/// The mount `path` (absolute, resolved) is on: the longest mount point it is under, the last
/// of those when several are mounted at one point.
pub fn mount_of<'a>(mounts: &'a [Mount], path: &Path) -> Option<&'a Mount> {
    let mut best: Option<&Mount> = None;
    for m in mounts {
        if under(path, Path::new(&m.mount_point)) && best.is_none_or(|b| Path::new(&m.mount_point).components().count() >= Path::new(&b.mount_point).components().count()) {
            best = Some(m);
        }
    }
    best
}

fn mounts_now() -> Vec<Mount> {
    mountinfo(&crate::counters::proc_text("/proc/self/mountinfo").unwrap_or_default())
}

/// The options two nodes' mounts of one root are compared by: a client's own address
/// (`clientaddr`, NFS) differs from node to node by design.
pub fn comparable_options(m: &Value) -> String {
    let all = format!("{},{}", m["options"].as_str().unwrap_or(""), m["super_options"].as_str().unwrap_or(""));
    let mut v: Vec<&str> = all.split(',').filter(|o| !o.is_empty() && !o.starts_with("clientaddr=")).collect();
    v.sort();
    v.dedup();
    v.join(",")
}

/// A root's record: the path as given, resolved, and its mount (NFS's server and export split
/// out of the source).
/// What changed in each root's mount since it was recorded: a root no longer there (an
/// application that removes its data directory at its end, as IO500 does) said once, with why.
fn root_changes(roots: &[Value], mounts: &[Mount]) -> Vec<Value> {
    let mut changes = Vec::new();
    for r in roots {
        let Some(path) = r["path"].as_str() else { continue };
        let (now, err) = root_record(path, mounts);
        if let Some(e) = err.filter(|_| now["fs_type"].is_null()) {
            changes.push(json!(format!("--root {path}: not there at the end ({e})")));
            continue;
        }
        for k in ["fs_type", "source", "options", "super_options"] {
            if now[k] != r[k] {
                changes.push(json!(format!("--root {path}: {k} was {} and is {}", r[k], now[k])));
            }
        }
    }
    changes
}

fn root_record(path: &str, mounts: &[Mount]) -> (Value, Option<String>) {
    let resolved = match std::fs::canonicalize(path) {
        Ok(p) if p.is_dir() => p,
        Ok(p) => return (json!({"path": path, "resolved": p}), Some(format!("{path}: not a directory"))),
        Err(e) => return (json!({"path": path}), Some(format!("{path}: {e}"))),
    };
    let Some(m) = mount_of(mounts, &resolved) else {
        return (json!({"path": path, "resolved": resolved}), Some(format!("{path}: no mount in /proc/self/mountinfo")));
    };
    let mut r = json!({
        "path": path,
        "resolved": resolved,
        "mount_point": m.mount_point,
        "fs_type": m.fs_type,
        "source": m.source,
        "options": m.options,
        "super_options": m.super_options,
    });
    if m.fs_type.starts_with("nfs") {
        if let Some((server, export)) = m.source.split_once(':') {
            r["server"] = json!(server);
            r["export"] = json!(export);
        }
    }
    (r, None)
}

/// `path` made absolute and resolved as far as it exists, the rest appended lexically: where a
/// directory not yet made will be.
pub fn resolve_new(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(path) };
    let mut rest = Vec::new();
    let mut p = abs.as_path();
    loop {
        if let Ok(r) = std::fs::canonicalize(p) {
            let mut out = r;
            for c in rest.iter().rev() {
                out.push(c);
            }
            return out;
        }
        match (p.file_name(), p.parent()) {
            (Some(n), Some(parent)) => {
                rest.push(n.to_os_string());
                p = parent;
            }
            _ => return abs,
        }
    }
}

/// `path` without `.` and `..`, lexically (for a path not yet made).
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------- the clock

/// What the kernel says of this host's clock (`adjtimex` with no modes, unprivileged): the
/// clock state, synchronized or not (`TIME_ERROR`, or `STA_UNSYNC` set), and its error bounds.
pub fn clock_state() -> Value {
    const TIME_ERROR: i32 = 5;
    const STA_UNSYNC: i32 = 0x0040;
    let mut t: libc::timex = unsafe { std::mem::zeroed() };
    let state = unsafe { libc::adjtimex(&mut t) };
    if state < 0 {
        return json!({"synchronized": null, "error": std::io::Error::last_os_error().to_string()});
    }
    json!({
        "synchronized": state != TIME_ERROR && t.status & STA_UNSYNC == 0,
        "state": state,
        "maxerror_us": t.maxerror,
        "esterror_us": t.esterror,
    })
}

/// One reading of the three clocks, seconds: the wall clock, the monotonic clock (the system's,
/// slewed by NTP and scaled by `adjtimex`'s tick), and the raw hardware counter.
#[derive(Debug, Clone, Copy)]
pub struct ClockSample {
    pub wall: f64,
    pub mono: f64,
    pub raw: f64,
}

impl ClockSample {
    pub fn now() -> ClockSample {
        let read = |id| {
            let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
            unsafe { libc::clock_gettime(id, &mut ts) };
            ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
        };
        ClockSample { mono: read(libc::CLOCK_MONOTONIC), wall: read(libc::CLOCK_REALTIME), raw: read(libc::CLOCK_MONOTONIC_RAW) }
    }
}

/// A step of the wall clock: at `at` (the wall clock after it), by `by` seconds.
#[derive(Debug, Clone, Copy)]
pub struct ClockStep {
    pub at: f64,
    pub by: f64,
}

/// How often the capture samples the clocks, and the least jump of the wall clock against the
/// monotonic one between two samples that is a step: slewing moves it 500 ppm at most, 0.1 ms
/// a sample.
pub const CLOCK_SAMPLE: std::time::Duration = std::time::Duration::from_millis(200);
const STEP_S: f64 = 0.02;

/// The wall clock's steps among `samples`.
pub fn clock_steps(samples: &[ClockSample]) -> Vec<ClockStep> {
    samples
        .windows(2)
        .filter_map(|w| {
            let by = (w[1].wall - w[1].mono) - (w[0].wall - w[0].mono);
            (by.abs() > STEP_S).then_some(ClockStep { at: w[1].wall, by })
        })
        .collect()
}

/// The system clock's rate against the hardware counter between two samples, ppm: NTP's
/// correction keeps it within 500 ppm; past that, `adjtimex`'s tick is set off nominal and every
/// duration the system measures is off by it.
pub fn clock_rate_ppm(a: &ClockSample, b: &ClockSample) -> Option<f64> {
    let raw = b.raw - a.raw;
    (raw > 0.0).then(|| ((b.mono - a.mono) / raw - 1.0) * 1e6)
}

/// What the clock's steps and rate do to a capture by `source`, one warning each.
pub fn clock_warnings(steps: &[ClockStep], rate_ppm: Option<f64>, source: &str) -> Vec<String> {
    let mut out = Vec::new();
    // the largest, the first of equals
    if let Some(big) = steps.iter().fold(None::<&ClockStep>, |m, s| if m.is_some_and(|m| m.by.abs() >= s.by.abs()) { m } else { Some(s) }) {
        let head = format!("the wall clock stepped {} time(s) during the capture (largest {:+.3} s)", steps.len(), big.by);
        out.push(if source == "ebpf" {
            format!("{head}: the eBPF source stamps with the monotonic clock, so the trace's times are not moved by it")
        } else {
            format!("{head}: strace stamps each call with the wall clock, so the times on either side of a step are off by it (the calls' order in the trace is still right); the eBPF source stamps with the monotonic clock (--source ebpf), or keep the host's clock from stepping")
        });
    }
    if let Some(r) = rate_ppm.filter(|r| r.abs() > 1000.0) {
        out.push(format!(
            "the system clock runs {:.2}% {} against the hardware counter (adjtimex's tick is off nominal: NTP alone keeps it within 0.05%): every duration in this trace is off by that much",
            r.abs() / 1e4,
            if r > 0.0 { "fast" } else { "slow" }
        ));
    }
    out
}

/// The wall clock minus the monotonic clock, seconds: what turns a monotonic time into a wall
/// time, and how far the wall clock was stepped between two readings.
pub fn realtime_minus_monotonic() -> f64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    unix_now() - (ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9)
}

// ---------------------------------------------------------------- the checks

/// One check's verdict, of one node (`node`: its rank and host, none on one host) or across
/// the nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: String,
    pub node: Option<String>,
    pub ok: bool,
    pub detail: String,
    pub waived: bool,
}

impl Check {
    pub fn new(name: &str, ok: bool, detail: impl Into<String>) -> Check {
        Check { name: name.into(), node: None, ok, detail: detail.into(), waived: false }
    }

    pub fn json(&self) -> Value {
        json!({"name": self.name, "node": self.node, "ok": self.ok, "waived": self.waived, "detail": self.detail})
    }

    pub fn of(v: &Value) -> Check {
        Check {
            name: v["name"].as_str().unwrap_or("").into(),
            node: v["node"].as_str().map(str::to_string),
            ok: v["ok"].as_bool().unwrap_or(false),
            detail: v["detail"].as_str().unwrap_or("").into(),
            waived: v["waived"].as_bool().unwrap_or(false),
        }
    }

    /// Failed and not waived: the capture cannot start.
    pub fn fails(&self) -> bool {
        !self.ok && !self.waived
    }
}

/// Mark the failed checks `accept` names as waived.
pub fn waive(checks: &mut [Check], accept: &[String]) {
    for c in checks.iter_mut() {
        if !c.ok && accept.contains(&c.name) {
            c.waived = true;
        }
    }
}

/// The table every capture prints: one row per check, the node, the verdict, and why.
pub fn table(checks: &[Check]) -> String {
    let nodes = checks.iter().any(|c| c.node.is_some());
    let wn = checks.iter().map(|c| c.node.as_deref().unwrap_or("all").len()).max().unwrap_or(0);
    let wc = checks.iter().map(|c| c.name.len()).max().unwrap_or(0);
    let mut out = String::new();
    for c in checks {
        let verdict = if c.ok {
            "ok"
        } else if c.waived {
            "waived"
        } else {
            "FAILED"
        };
        if nodes {
            out += &format!("  {:<wn$}  {:<wc$}  {:<6}  {}\n", c.node.as_deref().unwrap_or("all"), c.name, verdict, c.detail);
        } else {
            out += &format!("  {:<wc$}  {:<6}  {}\n", c.name, verdict, c.detail);
        }
    }
    out
}

/// What a node checks of itself with: the options that bear on the checks.
pub struct NodeInput<'a> {
    pub roots: &'a [String],
    pub out: &'a Path,
    pub cold: bool,
    pub capture_id: Option<&'a str>,
    pub source: &'a Source,
    /// The library asked for (`--requests shim`), its log's size.
    pub requests: Option<u64>,
}

/// The source a capture traces with, and why it was chosen.
#[derive(Debug, Clone)]
pub struct Source {
    pub name: String,
    pub version: Option<String>,
    pub why: String,
    /// The source cannot run here, and why.
    pub broken: Option<String>,
}

/// The strace on the `PATH`: its version, and whether it can trace a child with the line's
/// filter here (ptrace forbidden, `kernel.yama.ptrace_scope` 3, or a seccomp filter refused).
pub fn strace_source(why: &str) -> Source {
    let version = std::process::Command::new("strace").arg("-V").output().ok().filter(|o| o.status.success()).and_then(|o| {
        let t = String::from_utf8_lossy(&o.stdout).into_owned();
        t.lines().next().and_then(|l| l.rsplit(' ').next()).map(str::to_string)
    });
    let broken = match &version {
        None => Some("strace: not found on the PATH, or `strace -V` failed".to_string()),
        Some(_) => match std::process::Command::new("strace").args(["-f", "--seccomp-bpf", "-o", "/dev/null", "--", "true"]).stdin(std::process::Stdio::null()).output() {
            Ok(o) if o.status.success() => None,
            Ok(o) => Some(format!("strace cannot trace a child here: {}", String::from_utf8_lossy(&o.stderr).trim())),
            Err(e) => Some(format!("strace: {e}")),
        },
    };
    Source { name: "strace".into(), version, why: why.into(), broken }
}

/// The eBPF source: this binary's probes, loaded and passed by the verifier with this
/// process's privilege (then unloaded), or why they cannot be.
pub fn ebpf_source(why: &str) -> Source {
    let (version, broken) = match crate::ebpf::usable() {
        Ok(how) => (Some(format!("aeiou-trace {} ({how})", env!("CARGO_PKG_VERSION"))), None),
        Err(e) => (None, Some(e)),
    };
    Source { name: "ebpf".into(), version, why: why.into(), broken }
}

/// Another capture running on this host: its pid and capture id (its `--capture-id`, else its
/// `SLURM_JOB_ID` where its environment is readable).
fn other_captures() -> Vec<(i32, Option<String>)> {
    let me = std::process::id() as i32;
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc") else { return out };
    for e in dir.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<i32>().ok()) else { continue };
        if pid == me {
            continue;
        }
        let Ok(cmdline) = std::fs::read(e.path().join("cmdline")) else { continue };
        let argv: Vec<String> = cmdline.split(|&b| b == 0).map(|a| String::from_utf8_lossy(a).into_owned()).collect();
        if argv.len() < 2 || Path::new(&argv[0]).file_name().is_none_or(|n| n != "aeiou-trace") || argv[1] != "capture" {
            continue;
        }
        let dashdash = argv.iter().position(|a| a == "--").unwrap_or(argv.len());
        let own = &argv[..dashdash];
        if own.iter().any(|a| a == "--check") {
            continue;
        }
        let mut id = own.iter().position(|a| a == "--capture-id").and_then(|i| own.get(i + 1).cloned()).or_else(|| own.iter().find_map(|a| a.strip_prefix("--capture-id=").map(str::to_string)));
        if id.is_none() {
            id = std::fs::read(e.path().join("environ"))
                .ok()
                .and_then(|env| env.split(|&b| b == 0).find_map(|kv| std::str::from_utf8(kv).ok().and_then(|kv| kv.strip_prefix("SLURM_JOB_ID=")).map(str::to_string)));
        }
        out.push((pid, id));
    }
    out
}

/// Free bytes for an unprivileged user on the file system `path` (resolved, may not exist yet)
/// will be on.
fn free_bytes(path: &Path) -> Option<u64> {
    let mut p = path;
    while !p.exists() {
        p = p.parent()?;
    }
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).ok()?;
    let mut v: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut v) } == 0).then(|| v.f_bavail as u64 * v.f_frsize as u64)
}

/// The checks a node makes of itself, and the roots' records they read.
pub fn node_checks(i: &NodeInput<'_>) -> (Vec<Check>, Vec<Value>, usize) {
    let mounts = mounts_now();
    let mut checks = Vec::new();
    let src = i.source;
    checks.push(match &src.broken {
        None => Check::new("source", true, format!("{} {} ({})", src.name, src.version.as_deref().unwrap_or("?"), src.why)),
        Some(why) => Check::new("source", false, why.clone()),
    });

    let mut roots = Vec::new();
    let mut bad = Vec::new();
    for r in i.roots {
        let (rec, err) = root_record(r, &mounts);
        if let Some(e) = err {
            bad.push(e);
        }
        roots.push(rec);
    }
    checks.push(if !bad.is_empty() {
        Check::new("root", false, bad.join("; "))
    } else if roots.is_empty() {
        Check::new("root", true, "no --root (object endpoints only)")
    } else {
        Check::new("root", true, roots.iter().map(|r| format!("{} on {} {} at {}", r["path"].as_str().unwrap_or(""), r["fs_type"].as_str().unwrap_or(""), r["source"].as_str().unwrap_or(""), r["mount_point"].as_str().unwrap_or(""))).collect::<Vec<_>>().join("; "))
    });

    let clock = clock_state();
    checks.push(match clock["synchronized"].as_bool() {
        Some(true) => Check::new("clock", true, format!("synchronized, estimated error {} µs, at most {} µs", clock["esterror_us"], clock["maxerror_us"])),
        Some(false) => Check::new("clock", false, "the kernel says the clock is not synchronized (adjtimex): start chrony or ntpd, or the traces' times cannot be compared across nodes or with the store's log"),
        None => Check::new("clock", false, format!("adjtimex: {}", clock["error"].as_str().unwrap_or("failed"))),
    });

    let out = lexical(&resolve_new(i.out));
    checks.push(match mount_of(&mounts, &out) {
        Some(m) if network_fs(&m.fs_type) => Check::new("output-local", false, format!("{} is on {} ({} at {}): a trace written to shared storage is load on it; write it to a node-local disk", out.display(), m.fs_type, m.source, m.mount_point)),
        Some(m) => Check::new("output-local", true, format!("{} on {}", out.display(), m.fs_type)),
        None => Check::new("output-local", false, format!("{}: no mount in /proc/self/mountinfo", out.display())),
    });
    let inside: Vec<&str> = roots.iter().filter(|r| r["resolved"].as_str().is_some_and(|p| under(&out, Path::new(p)))).filter_map(|r| r["path"].as_str()).collect();
    checks.push(if inside.is_empty() {
        Check::new("output-outside-roots", true, format!("{} is under no --root", out.display()))
    } else {
        Check::new("output-outside-roots", false, format!("{} is under --root {}: the trace's own writes would be in the trace", out.display(), inside.join(", ")))
    });
    // the request log is reserved whole at the start, and the trace grows beside it
    let need = MIN_FREE.saturating_add(i.requests.unwrap_or(0));
    checks.push(match free_bytes(&out) {
        Some(n) if n >= need => Check::new("space", true, format!("{} free", crate::dryrun::human_bytes(n))),
        Some(n) => Check::new("space", false, format!("{} free under {}, less than {}{}", crate::dryrun::human_bytes(n), out.display(), crate::dryrun::human_bytes(need), if i.requests.is_some() { " (the request log's --requests-buffer in it)" } else { "" })),
        None => Check::new("space", false, format!("statvfs {}: failed", out.display())),
    });

    let others = other_captures();
    let (siblings, strangers): (Vec<_>, Vec<_>) = others.iter().partition(|(_, id)| i.capture_id.is_some() && id.as_deref() == i.capture_id);
    checks.push(if strangers.is_empty() {
        Check::new("alone", true, if siblings.is_empty() { "no other capture on this host".to_string() } else { format!("{} other capture(s) of this capture id on this host", siblings.len()) })
    } else {
        let pids: Vec<String> = strangers.iter().map(|(p, _)| p.to_string()).collect();
        Check::new("alone", false, format!("another capture runs on this host (pid {}): every probe and every tracer slows every traced call on the host", pids.join(", ")))
    });

    checks.push(if !i.cold {
        Check::new("cold", true, "not asked: the page cache is as the host left it")
    } else if unsafe { libc::geteuid() } == 0 {
        Check::new("cold", true, "sync, then 3 into /proc/sys/vm/drop_caches before the command starts")
    } else {
        Check::new("cold", false, "--cold drops the page cache, which needs root (/proc/sys/vm/drop_caches); run the capture as root, or drop the cache beforehand and waive cold")
    });
    checks.push(if i.requests.is_none() {
        Check::new("requests", true, "not asked: no library preloaded (--requests none)")
    } else {
        match crate::requests::library() {
            Ok(p) => Check::new("requests", true, format!("{} preloaded into the command", p.display())),
            Err(e) => Check::new("requests", false, e),
        }
    });
    checks.push(fault_around_check(i, &out));
    (checks, roots, siblings.len() + 1)
}

/// `fault-around` (DESIGN_REVIEW.md §3.98 "Phase 4 step 2"): the eBPF source traces faults on
/// mappings, which show the application's first touches of pages only where every first touch
/// faults: the kernel's fault-around maps the cached pages next to a faulting one, and their
/// touches never fault. The check maps a file of its own and touches two pages side by side;
/// root sets `fault_around_bytes` to one page for the capture (`FaultAround`); anyone else is
/// told how to.
fn fault_around_check(i: &NodeInput<'_>, out: &Path) -> Check {
    if i.source.name != "ebpf" {
        return Check::new("fault-around", true, format!("not needed: {} traces no faults", i.source.name));
    }
    if let Ok((_, l)) = crate::ebpf::kernel_layout() {
        if let Err(why) = l.faults {
            return Check::new("fault-around", true, format!("not needed: faults on mappings are not traced on this kernel ({why})"));
        }
    }
    let dir = existing_dir(out);
    let page = crate::ebpf::page_size();
    match first_touch_faults(&dir) {
        Ok(true) => Check::new("fault-around", true, format!("the kernel maps no page beside a faulting one (a {page}-byte page of a file cached a page at a time, touched beside one touched before, faults; a file under {}); a fault still maps the whole folio its page is in", dir.display())),
        Ok(false) if unsafe { libc::geteuid() } == 0 && Path::new(FAULT_AROUND).exists() => {
            Check::new("fault-around", true, format!("{FAULT_AROUND} {} set to {page} for the capture, then put back", std::fs::read_to_string(FAULT_AROUND).unwrap_or_default().trim()))
        }
        Ok(false) => Check::new(
            "fault-around",
            false,
            format!("a mapped page touched beside one touched before does not fault here (the kernel's fault-around maps the cached pages beside a faulting one), so the trace would miss the application's first touches: as root, note `cat {FAULT_AROUND}`, `echo {page} > {FAULT_AROUND}` before the capture, and put the noted value back after; or run the capture as root, which does both; or waive fault-around (faults then shaped by the host, and said so)"),
        ),
        Err(e) => Check::new("fault-around", false, format!("the check could not map a file of its own under {}: {e}", dir.display())),
    }
}

/// The nearest directory of `p` that exists.
fn existing_dir(p: &Path) -> PathBuf {
    let mut d = p.to_path_buf();
    while !d.is_dir() {
        if !d.pop() {
            return PathBuf::from("/");
        }
    }
    d
}

/// Whether a page of a cached file's mapping faults when the page before it was touched first:
/// a file of 32 pages, unnamed (`O_TMPFILE`), written a page at a time so its pages are cached
/// in folios of a page (one large write caches large folios, and a fault maps a whole folio
/// whatever the setting: DESIGN_REVIEW.md §3.98 "Phase 4 step 2", found at the grant), mapped,
/// and its pages 0 and 1 read, the second's faults counted by `getrusage`: so what it measures
/// is the kernel's fault-around alone.
pub fn first_touch_faults(dir: &Path) -> std::result::Result<bool, String> {
    use std::os::unix::ffi::OsStrExt;
    let page = crate::ebpf::page_size() as usize;
    let len = 32 * page;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_TMPFILE | libc::O_RDWR, 0o600) };
    if fd < 0 {
        return Err(format!("O_TMPFILE: {}", std::io::Error::last_os_error()));
    }
    let buf = vec![0x5au8; page];
    for i in 0..32 {
        let w = unsafe { libc::pwrite(fd, buf.as_ptr() as *const libc::c_void, page, (i * page) as libc::off_t) };
        if w != page as isize {
            unsafe { libc::close(fd) };
            return Err(format!("pwrite: {}", std::io::Error::last_os_error()));
        }
    }
    let m = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0) };
    unsafe { libc::close(fd) };
    if m == libc::MAP_FAILED {
        return Err(format!("mmap: {}", std::io::Error::last_os_error()));
    }
    let faults = || {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) };
        u.ru_minflt + u.ru_majflt
    };
    let p = m as *const u8;
    let _ = unsafe { std::ptr::read_volatile(p) };
    let before = faults();
    let _ = unsafe { std::ptr::read_volatile(p.add(page)) };
    let after = faults();
    unsafe { libc::munmap(m, len) };
    Ok(after > before)
}

/// `fault_around_bytes` set to one page by root for the capture, and put back when the capture
/// ends however it ends (this dropped).
pub struct FaultAround {
    pub before: String,
    at: PathBuf,
}

impl FaultAround {
    pub fn set() -> Result<FaultAround> {
        FaultAround::set_at(Path::new(FAULT_AROUND))
    }

    /// The setting at `at` (`FAULT_AROUND`, or a file standing for it) made one page.
    pub fn set_at(at: &Path) -> Result<FaultAround> {
        let before = std::fs::read_to_string(at).with_context(|| at.display().to_string())?.trim().to_string();
        std::fs::write(at, crate::ebpf::page_size().to_string()).with_context(|| at.display().to_string())?;
        Ok(FaultAround { before, at: at.to_path_buf() })
    }
}

impl Drop for FaultAround {
    fn drop(&mut self) {
        if let Err(e) = std::fs::write(&self.at, &self.before) {
            say(&format!("WARNING: {} could not be put back to {}: {e}; it stays at one page until it is", self.at.display(), self.before));
        }
    }
}

/// What rank 0 compares across the nodes: their documents by rank (`Hello`'s options block)
/// and their clocks against its own.
pub fn cross_checks(nodes: &BTreeMap<i64, Value>, offsets: &BTreeMap<i64, (f64, f64)>) -> Vec<Check> {
    let name = |r: &i64| format!("rank {r} ({})", nodes[r]["host"].as_str().unwrap_or("?"));
    let mut checks = Vec::new();
    let differ = |field: &dyn Fn(&Value) -> String| -> Vec<String> {
        let r0 = nodes.values().next().map(field).unwrap_or_default();
        nodes.iter().filter(|(_, n)| field(n) != r0).map(|(r, n)| format!("{} has {}, rank 0 {}", name(r), field(n), r0)).collect()
    };
    let release = differ(&|n: &Value| n["release"].as_str().unwrap_or("?").to_string());
    checks.push(if release.is_empty() { Check::new("release", true, format!("aeiou-trace {} on every node", nodes.values().next().map(|n| n["release"].as_str().unwrap_or("?")).unwrap_or("?"))) } else { Check::new("release", false, release.join("; ")) });
    let source = differ(&|n: &Value| format!("{} {}, requests {}", n["source"]["name"].as_str().unwrap_or("?"), n["source"]["version"].as_str().unwrap_or("?"), n["source"]["requests"].as_str().unwrap_or("none")));
    checks.push(if source.is_empty() {
        Check::new("same-source", true, "one source and version on every node")
    } else {
        Check::new("same-source", false, format!("{}: one node under a slower source slows a synchronized job and distorts every node's trace", source.join("; ")))
    });
    let roots = nodes.values().next().and_then(|n| n["roots"].as_array()).map_or(0, Vec::len);
    let mut mounts = Vec::new();
    for i in 0..roots {
        let m = differ(&|n: &Value| {
            let r = &n["roots"][i];
            format!("{} {} {}", r["fs_type"].as_str().unwrap_or("?"), r["source"].as_str().unwrap_or("?"), comparable_options(r))
        });
        if !m.is_empty() {
            let path = nodes.values().next().map(|n| n["roots"][i]["path"].as_str().unwrap_or("?").to_string()).unwrap_or_default();
            mounts.push(format!("{path}: {}", m.join("; ")));
        }
    }
    checks.push(if mounts.is_empty() { Check::new("mounts", true, "every --root mounted alike on every node") } else { Check::new("mounts", false, mounts.join("; ")) });
    let far: Vec<String> = offsets.iter().filter(|(_, (o, b))| o.abs() - b > MAX_OFFSET_S).map(|(r, (o, b))| format!("{} is {:+.3} ms from rank 0 (±{:.3} ms)", name(r), o * 1e3, b * 1e3)).collect();
    let worst = offsets.values().map(|(o, _)| o.abs()).fold(0.0, f64::max);
    checks.push(if far.is_empty() {
        Check::new("clock-offset", true, format!("every clock within {:.3} ms of rank 0's", worst * 1e3))
    } else {
        Check::new("clock-offset", false, format!("{}; more than {} ms apart", far.join("; "), MAX_OFFSET_S * 1e3))
    });
    checks
}

// ---------------------------------------------------------------- the capture

/// The options of a capture, checked by the command line.
pub struct Opts {
    pub source: Source,
    pub roots: Vec<String>,
    pub endpoints: Vec<(String, String)>,
    pub cold: bool,
    pub accept: Vec<String>,
    pub check_only: bool,
    /// The capture's library preloaded (`--requests shim`), and its log's size.
    pub requests: bool,
    pub requests_buffer: u64,
    /// The eBPF source's ring buffer (`--buffer`).
    pub buffer: u64,
    /// The quiet time between a thread's faults that ends a run of them (`--fault-gap`), ns.
    pub fault_gap_ns: u64,
    pub capture_id: Option<String>,
    pub ranks: i64,
    pub rank: i64,
    pub coordinator: Option<String>,
    /// `-o` with `%h` and `%p` expanded.
    pub out: PathBuf,
    pub command: Vec<String>,
    /// `--argv recorded`: the command line kept, its secrets redacted; `none`: its program alone.
    pub argv_recorded: bool,
}

/// A duration with its unit (`500us`, `1ms`, `2s`, `0`), in nanoseconds.
pub fn parse_duration_ns(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim();
    let (num, unit) = t.split_at(t.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(t.len()));
    let mult = match unit {
        "ns" => 1.0,
        "us" | "µs" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        "" if num.parse::<f64>() == Ok(0.0) => 1.0,
        _ => return Err("a duration with its unit: ns, us, ms, or s (1ms)".into()),
    };
    let v: f64 = num.parse().map_err(|_| "a duration with its unit: ns, us, ms, or s (1ms)".to_string())?;
    let ns = v * mult;
    if !(0.0..=3.6e12).contains(&ns) {
        return Err("at most an hour".into());
    }
    Ok(ns.round() as u64)
}

/// `-o`'s template: `%h` the host name, `%p` this process's id, `%%` a percent sign.
pub fn expand_out(template: &str, host: &str, pid: u32) -> std::result::Result<String, String> {
    let mut out = String::new();
    let mut it = template.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('h') => out += host,
            Some('p') => out += &pid.to_string(),
            Some('%') => out.push('%'),
            other => return Err(format!("-o {template}: %{}: only %h (the host), %p (the pid), and %% expand", other.map(String::from).unwrap_or_default())),
        }
    }
    Ok(out)
}

/// A signal's name (`SIGTERM`), or its number.
pub fn signal_name(n: i32) -> String {
    let names = [(1, "SIGHUP"), (2, "SIGINT"), (3, "SIGQUIT"), (4, "SIGILL"), (6, "SIGABRT"), (7, "SIGBUS"), (8, "SIGFPE"), (9, "SIGKILL"), (10, "SIGUSR1"), (11, "SIGSEGV"), (12, "SIGUSR2"), (13, "SIGPIPE"), (14, "SIGALRM"), (15, "SIGTERM")];
    names.iter().find(|(k, _)| *k == n).map_or_else(|| format!("signal {n}"), |(_, v)| v.to_string())
}

/// The descriptors the command inherits: this process's open ones without close-on-exec, and
/// what each is.
fn inherited_descriptors() -> Vec<Value> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc/self/fd") else { return out };
    let mut fds: Vec<i32> = dir.flatten().filter_map(|e| e.file_name().to_str().and_then(|n| n.parse().ok())).collect();
    fds.sort();
    for fd in fds {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 || flags & libc::FD_CLOEXEC != 0 {
            continue;
        }
        let target = std::fs::read_link(format!("/proc/self/fd/{fd}")).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        out.push(json!({"fd": fd, "target": target}));
    }
    out
}

fn distribution() -> Option<String> {
    let t = std::fs::read_to_string("/etc/os-release").ok()?;
    t.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map(|v| v.trim_matches('"').to_string())
}

fn sha256_file(p: &Path) -> Result<(u64, String)> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let mut f = std::fs::File::open(p).with_context(|| p.display().to_string())?;
    let n = std::io::copy(&mut f, &mut h)?;
    Ok((n, h.finalize().iter().map(|b| format!("{b:02x}")).collect()))
}

/// The record's `trace`, of the trace.txt written, and whether a file it names has a secret in its
/// name, which is said: the trace is as its source wrote it, and that name its owner's alone.
fn trace_record(trace: &Path) -> Result<Value> {
    let (bytes, sha) = sha256_file(trace)?;
    let secret = crate::strace::names_a_secret(trace)?;
    if secret {
        say("WARNING: trace.txt names a file whose name holds a secret of a URL's, as wget without -O names a download from a presigned one: until that expires, who reads the name can fetch the object. Do not share this directory as it is; send the trace's digest or export, which write REDACTED in its place");
    }
    Ok(json!({"file": "trace.txt", "bytes": bytes, "sha256": sha, "secret_in_a_name": secret}))
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let r = crate::saved::write(&tmp, serde_json::to_string_pretty(v)? + "\n").with_context(|| tmp.display().to_string());
    let r = r.and_then(|_| std::fs::rename(&tmp, path).with_context(|| path.display().to_string()));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// The signals whose default is to end a process with a core.
const DUMPS_CORE: [i32; 10] = [libc::SIGQUIT, libc::SIGILL, libc::SIGABRT, libc::SIGFPE, libc::SIGSEGV, libc::SIGBUS, libc::SIGSYS, libc::SIGTRAP, libc::SIGXCPU, libc::SIGXFSZ];

/// The bytes strace has written beyond its trace: messages on its standard error, the only word
/// it gives of a trace it could not write (its exit status is the command's). What its thread
/// wrote in all is read before the trace's size, so a trace written whole is never less. And
/// whether they are messages for certain: strace ends as its command did, by the same signal, and
/// where a core goes to a program (systemd-coredump, apport) its own core, which no limit of its
/// stops there, is counted too, from the signal until strace is gone.
fn strace_wrote_besides(pid: i32, trace: &Path) -> Option<(u64, bool)> {
    let io = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/io")).ok()?;
    let wrote: u64 = io.lines().find_map(|l| l.strip_prefix("wchar: "))?.trim().parse().ok()?;
    let besides = wrote.saturating_sub(std::fs::metadata(trace).map_or(0, |m| m.len()));
    Some((besides, std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| unsignalled(&s))))
}

/// Whether the process of this `/proc/PID/stat` has met no signal that ends it: the kernel's PF_SIGNALED, set before a
/// core is written and kept to the end. `CoreDumping` of its `status` is 0 again between the core's last byte and the
/// end, and a core seen there was taken for messages (1 crashing command in 850, 2026-12-31).
fn unsignalled(stat: &str) -> bool {
    const PF_SIGNALED: u64 = 0x400;
    stat.rsplit_once(')').and_then(|(_, r)| r.split_whitespace().nth(6)?.parse::<u64>().ok()).is_some_and(|f| f & PF_SIGNALED == 0)
}

/// Whether strace's trace ends as strace ends one: a process's end (`+++ exited with 0 +++`),
/// the last tracee's, since strace waits for them all.
fn ends_whole(trace: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(trace) else { return false };
    let len = f.metadata().map_or(0, |m| m.len());
    let mut tail = Vec::new();
    if f.seek(SeekFrom::Start(len.saturating_sub(512))).is_err() || f.read_to_end(&mut tail).is_err() {
        return false;
    }
    let Some(body) = tail.strip_suffix(b" +++\n") else { return false };
    let line = &body[body.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1)..];
    line.windows(5).any(|w| w == b" +++ ")
}

/// Why a trace strace wrote is not whole (`incomplete_because`): what it wrote besides
/// (`strace_wrote_besides`, the most seen while it ran), and how the trace ends.
fn strace_incomplete(besides: u64, trace: &Path) -> Vec<String> {
    let mut why = vec![];
    if besides > 0 {
        why.push(format!("strace wrote {besides} byte(s) to its standard error: a write of trace.txt that failed (a full disk: \"strace: ... No space left on device\", above), which loses calls, or a warning"));
    }
    if !ends_whole(trace) {
        why.push("strace ended before the processes it traced (killed), or could not write the end of trace.txt".to_string());
    }
    why
}

// A signal sent to the tool, by what the capture is doing (2026-12-29):
//
//   BEFORE   from the directory's claim to the command's start: any signal caught ends the tool by
//            it, nothing started, the claim's files and `fault_around_bytes` put back (`stopped`,
//            asked at every step and while the barrier or an anchor is waited for). Under eBPF the
//            command may be forked by then and held before its `exec`: it is let go unrun.
//   RUNNING  the command's to take: passed on to it, unless a terminal sent it, which the whole
//            foreground process group got. The tool goes on until the command ends.
//   LEFT     the command has ended and processes it started run on (a daemon), the capture with
//            them. A signal of `ENDS` ends it. Under eBPF the tool stops there and they run on,
//            untraced, the trace incomplete (`ran_on`); one caught in the turn that reaps the
//            command is RUNNING's, which may have ended it and be ending them (RC13). Under
//            strace, which ends when its last tracee does, they are sent it, and SIGKILL at a
//            second one, a terminal's only where the terminal did not. Any other signal has no
//            one to go to: the command's pid is no longer its own.
//   WRITING  the command and what it left have ended: the record is written whatever comes, but a
//            SIGQUIT, which ends the tool at once.
//   WAITING  on several ranks, its own record written, for the others' (rank 0) or for rank 0's
//            word that every rank is done: a signal of `ENDS` ends the wait and the tool, the set
//            incomplete (`waited`).
//
// The record's `interrupted` is the first signal that asks for an end (`ENDS`). A sender that
// signals the tool and the command both (a scheduler signalling every process of a step) has the
// command take it twice: the tool cannot know it was sent both.

/// The signals that ask the capture to end.
const ENDS: [libc::c_int; 4] = [libc::SIGHUP, libc::SIGINT, libc::SIGQUIT, libc::SIGTERM];
/// Those with a meaning of the command's own (a scheduler's warning before its time limit, a
/// checkpoint asked for), which would end the tool uncaught: passed on, and they interrupt nothing.
const PASSED: [libc::c_int; 2] = [libc::SIGUSR1, libc::SIGUSR2];

/// The signals caught and not yet acted on, by bit `signo - 1`: those a process sent, and those the
/// kernel did (a terminal's).
static SENT: AtomicU64 = AtomicU64::new(0);
static FROM_TERMINAL: AtomicU64 = AtomicU64::new(0);
/// Whether any was caught, for the barrier to leave off at.
static CAUGHT: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(signo: libc::c_int, info: *mut libc::siginfo_t, _: *mut libc::c_void) {
    let code = if info.is_null() { 0 } else { unsafe { (*info).si_code } };
    let to = if code == libc::SI_KERNEL { &FROM_TERMINAL } else { &SENT };
    to.fetch_or(1 << (signo - 1), Ordering::SeqCst);
    CAUGHT.store(true, Ordering::SeqCst);
}

/// The signals caught since last asked, each with whether a terminal sent it.
fn caught() -> Vec<(libc::c_int, bool)> {
    let (sent, terminal) = (SENT.swap(0, Ordering::SeqCst), FROM_TERMINAL.swap(0, Ordering::SeqCst));
    (1..=64).filter(|n| (sent | terminal) & (1 << (n - 1)) != 0).map(|n| (n, sent & (1 << (n - 1)) == 0)).collect()
}

/// BEFORE: whether a signal was caught, which then is the tool's end.
fn stopped(ended: &mut End) -> bool {
    if ended.before.is_none() {
        ended.before = caught().first().map(|(n, _)| *n);
    }
    ended.before.is_some()
}

/// `signo` caught, unless the tool was started with it ignored (`nohup`, a shell's background
/// job): it stays so for the tool and the command.
fn catch(signo: libc::c_int) {
    if crate::signals::at_start().ignored(signo) {
        return;
    }
    let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
    sa.sa_sigaction = on_signal as *const () as usize;
    sa.sa_flags = libc::SA_SIGINFO;
    unsafe {
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(signo, &sa, std::ptr::null_mut());
    }
}

/// The processes strace traces once its command has ended: those whose tracer it is and whose
/// parent it is not (its own child is the command, or strace before the command's `exec`).
fn left_to(strace: i32) -> Vec<i32> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc") else { return out };
    for e in dir.flatten() {
        let Some(p) = e.file_name().to_str().and_then(|n| n.parse::<i32>().ok()) else { continue };
        let Ok(status) = crate::counters::proc_text(e.path().join("status")) else { continue };
        let of = |k: &str| status.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.trim().parse::<i32>().ok());
        if of("TracerPid:") == Some(strace) && of("PPid:") != Some(strace) {
            out.push(p);
        }
    }
    out
}

/// The processes whose parent is `pid`, those that ended and wait to be reaped left out.
fn children_of(pid: i32) -> Vec<i32> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc") else { return out };
    for e in dir.flatten() {
        let Some(p) = e.file_name().to_str().and_then(|n| n.parse::<i32>().ok()) else { continue };
        let Ok(stat) = crate::counters::proc_text(e.path().join("stat")) else { continue };
        // pid (comm) state ppid ...: comm may hold spaces and parentheses, so after the last ')'
        let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r) else { continue };
        let mut rest = rest.split_whitespace();
        if rest.next() != Some("Z") && rest.next().and_then(|x| x.parse::<i32>().ok()) == Some(pid) {
            out.push(p);
        }
    }
    out
}

/// strace's command: its child once it has `exec`ed, since before that it is strace itself, which
/// a signal would end before the command could take it.
fn tracee_of(strace: i32) -> Vec<i32> {
    let exe = |p: i32| std::fs::read_link(format!("/proc/{p}/exe")).ok();
    let own = exe(strace);
    children_of(strace).into_iter().filter(|&k| own.is_none() || exe(k) != own).collect()
}

/// The command forked and held before its `exec` until `release` (the write end of a pipe the
/// child reads) is written to: its pid, as this process sees it, and `release`. Everything the
/// child needs is made before the fork, so it calls only async-signal-safe functions: the
/// signals put back as the tool was started with them (`signals.rs`), `read`, `execve`, and,
/// where that fails, `write` of the reason to standard error (as a shell and strace give one) and
/// `_exit`.
fn spawn_held(command: &[String], env_extra: &[(String, String)]) -> Result<(i32, i32)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let prog = find_program(&command[0])?;
    let prog = CString::new(prog.as_os_str().as_bytes())?;
    let argv: Vec<CString> = command.iter().map(|a| CString::new(a.as_bytes())).collect::<std::result::Result<_, _>>()?;
    let mut envp: Vec<CString> = Vec::new();
    for (k, v) in original_env() {
        if env_extra.iter().any(|(e, _)| e.as_bytes() == k.as_bytes()) {
            continue;
        }
        let mut kv = k.as_bytes().to_vec();
        kv.push(b'=');
        kv.extend_from_slice(v.as_bytes());
        envp.push(CString::new(kv)?);
    }
    for (k, v) in env_extra {
        envp.push(CString::new(format!("{k}={v}"))?);
    }
    let mut argv_p: Vec<*const libc::c_char> = argv.iter().map(|a| a.as_ptr()).collect();
    argv_p.push(std::ptr::null());
    let mut envp_p: Vec<*const libc::c_char> = envp.iter().map(|a| a.as_ptr()).collect();
    envp_p.push(std::ptr::null());
    // by errno (Linux's, 1 to 133)
    let refused: Vec<String> = (0..134).map(|e| format!("aeiou-trace capture: {}: cannot be executed: {}\n", command[0], crate::ebpf_text::errno_message(e))).collect();
    let mut fds = [0i32; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        bail!("pipe2: {}", std::io::Error::last_os_error());
    }
    let start = crate::signals::at_start();
    // no handler of the tool's takes a signal in the child
    let blocked = crate::signals::Blocked::all();
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        bail!("fork: {}", std::io::Error::last_os_error());
    }
    if pid == 0 {
        start.restore();
        unsafe {
            // its own copy of the write end would keep the pipe open once the tool closes its
            libc::close(fds[1]);
            let mut b = 0u8;
            let r = loop {
                let r = libc::read(fds[0], &mut b as *mut u8 as *mut libc::c_void, 1);
                if r >= 0 || *libc::__errno_location() != libc::EINTR {
                    break r;
                }
            };
            if r != 1 {
                libc::_exit(1);
            }
            libc::execve(prog.as_ptr(), argv_p.as_ptr(), envp_p.as_ptr());
            if let Some(m) = refused.get(*libc::__errno_location() as usize) {
                libc::write(2, m.as_ptr() as *const libc::c_void, m.len());
            }
            libc::_exit(127);
        }
    }
    drop(blocked);
    unsafe { libc::close(fds[0]) };
    Ok((pid, fds[1]))
}

/// The environment this process was started with. Under file capabilities the process is
/// secure-exec, and glibc strips `LD_PRELOAD`, `LD_LIBRARY_PATH`, `TMPDIR`, and others from its
/// own copy at start, which would make the command's another run: the strings the kernel
/// placed are the user's, untouched.
fn original_env() -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
    use std::os::unix::ffi::OsStrExt;
    if unsafe { libc::getauxval(libc::AT_SECURE) } == 0 {
        return std::env::vars_os().collect();
    }
    // a secure-exec process is not dumpable, so its /proc/self/environ is root's to read: the
    // strings themselves, where the kernel put them (fields 50 and 51 of /proc/self/stat),
    // which glibc's removals leave in place (it moves only the pointers to them)
    let stat = crate::counters::proc_text("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = stat.rsplit_once(')').map_or("", |(_, r)| r).split_whitespace().collect();
    let (Some(a), Some(b)) = (f.get(47).and_then(|x| x.parse::<usize>().ok()), f.get(48).and_then(|x| x.parse::<usize>().ok())) else { return std::env::vars_os().collect() };
    if b <= a {
        return std::env::vars_os().collect();
    }
    let raw = unsafe { std::slice::from_raw_parts(a as *const u8, b - a) };
    raw.split(|&b| b == 0)
        .filter(|kv| !kv.is_empty())
        .filter_map(|kv| {
            let i = kv.iter().position(|&b| b == b'=')?;
            Some((std::ffi::OsStr::from_bytes(&kv[..i]).to_os_string(), std::ffi::OsStr::from_bytes(&kv[i + 1..]).to_os_string()))
        })
        .collect()
}

/// A command's program as `execvp` finds it: a name with a `/` as it is, else the first
/// executable file of that name on the `PATH`.
fn find_program(name: &str) -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    if name.contains('/') {
        let p = PathBuf::from(name);
        let m = std::fs::metadata(&p).map_err(|e| anyhow!("{name}: {}", crate::ebpf_text::errno_message(e.raw_os_error().unwrap_or(0))))?;
        if !m.is_file() || m.permissions().mode() & 0o111 == 0 {
            bail!("{name}: not a file that can be executed");
        }
        return Ok(p);
    }
    let path = original_env().into_iter().find(|(k, _)| k == "PATH").map(|(_, v)| v).unwrap_or_else(|| "/usr/bin:/bin".into());
    for d in std::env::split_paths(&path) {
        let p = d.join(name);
        if std::fs::metadata(&p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0) {
            return Ok(p);
        }
    }
    bail!("{name}: not found on the PATH")
}

/// How a process ended, from `waitpid`'s status.
fn exit_of(status: i32) -> Value {
    if libc::WIFEXITED(status) {
        json!({"status": libc::WEXITSTATUS(status)})
    } else if libc::WIFSIGNALED(status) {
        json!({"signal": signal_name(libc::WTERMSIG(status))})
    } else {
        json!({"status": null})
    }
}

/// Why an eBPF trace is not whole where `n` processes of the command still ran at its end.
fn ran_on(n: u64) -> Option<String> {
    (n > 0).then(|| format!("{n} process(es) the command started still ran when a signal ended the capture, and ran on untraced (let them end before it)"))
}

/// `incomplete_because` of a record whose capture is under way, or was killed.
const DID_NOT_FINISH: &str = "the capture did not finish: the tool was killed, or is still running (in_progress)";

/// How several captures on one host each get a directory.
const OWN_DIRECTORY: &str = "captures started together on one host, give each its own directory: %p in -o is its pid";

/// The capture's directory taken by this capture alone, before anything is started: a
/// `capture.json` made only if there is none, saying a capture is under way (`in_progress`) and
/// not `complete`, which the record at the end replaces. Dropped before the command is started
/// (`started`), it takes away what this capture made; a tool killed later leaves it, and the
/// next capture given the directory is told what it holds (`taken`).
struct Claim {
    dir: PathBuf,
    made: bool,
    started: bool,
}

impl Claim {
    fn take(dir: &Path, first: &Value) -> Result<Claim> {
        let made = !dir.exists();
        std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
        let path = dir.join("capture.json");
        let mut f = match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => bail!("{}", taken(dir)),
            Err(e) => return Err(e).with_context(|| path.display().to_string()),
        };
        let claim = Claim { dir: dir.to_path_buf(), made, started: false };
        f.write_all((serde_json::to_string_pretty(first)? + "\n").as_bytes()).with_context(|| path.display().to_string())?;
        // something else put there since the check at the start
        if std::fs::read_dir(dir)?.flatten().any(|e| e.file_name() != "capture.json") {
            bail!("{}: is not empty: a capture directory is new or empty", dir.display());
        }
        Ok(claim)
    }

    /// The command exists: what the capture made stays, whatever becomes of it.
    fn started(&mut self) {
        self.started = true;
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        if self.started {
            return;
        }
        for f in [crate::requests::LOG, crate::ebpf::FILE, "capture.json"] {
            let _ = std::fs::remove_file(self.dir.join(f));
        }
        if self.made {
            // only if it is empty
            let _ = std::fs::remove_dir(&self.dir);
        }
    }
}

/// When a process started, in the clock ticks after boot `/proc` counts (`None`: it is gone),
/// which with its pid names it.
fn started_at(pid: u64) -> Option<u64> {
    let stat = crate::counters::proc_text(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(')')?.1.split_whitespace().nth(19)?.parse().ok()
}

/// The `in_progress` of a capture's record from its start to its end: which process writes it.
fn in_progress(host: &str) -> Value {
    let pid = std::process::id();
    json!({"pid": pid, "started_ticks": started_at(pid as u64), "host": host, "began": unix_now()})
}

/// Why a directory that is not empty is refused, and what to do: a capture is writing it, one
/// that did not finish left it, or it holds something else.
fn taken(dir: &Path) -> String {
    let d = dir.display();
    // another capture taking it now may not have written its record yet
    let mut rec = Value::Null;
    for _ in 0..50 {
        match std::fs::read_to_string(dir.join("capture.json")) {
            Ok(t) if t.trim().is_empty() => std::thread::sleep(Duration::from_millis(10)),
            Ok(t) => {
                rec = serde_json::from_str(&t).unwrap_or(Value::Null);
                break;
            }
            Err(_) => break,
        }
    }
    let p = &rec["in_progress"];
    let Some(pid) = p["pid"].as_u64() else {
        return format!("{d}: is not empty: a capture directory is new or empty ({OWN_DIRECTORY})");
    };
    let here = p["host"].as_str() == Some(hostname().as_str());
    if here && started_at(pid).is_some_and(|t| Some(t) == p["started_ticks"].as_u64()) {
        return format!("{d}: another capture (pid {pid}) is writing it; {OWN_DIRECTORY}");
    }
    let whose = format!("pid {pid} on {}, begun at {}", p["host"].as_str().unwrap_or("?"), p["began"]);
    let kept = if dir.join(crate::ebpf::FILE).exists() {
        format!("its records as far as it wrote them are kept, and aeiou-trace capture --convert {d} writes their trace.txt")
    } else if dir.join(crate::requests::LOG).exists() {
        format!("its trace.txt is what strace had written, and aeiou-trace capture --convert {d} writes {} of the requests recorded", crate::requests::FILE)
    } else {
        "its trace.txt is what strace had written".to_string()
    };
    if here {
        format!("{d}: the capture that wrote it ({whose}) did not finish: it was killed; {kept}. To capture again, give another -o, or remove the directory")
    } else {
        format!("{d}: a capture on another host ({whose}) is writing it, or did not finish; give another -o (%h is the host), or, if it was killed, remove the directory ({kept})")
    }
}

/// Two ranks on one host given one directory, which only one of them can write.
fn one_directory(nodes: &BTreeMap<i64, Value>) -> Option<String> {
    let mut seen: BTreeMap<(&str, &str), i64> = BTreeMap::new();
    for (r, n) in nodes {
        let (Some(h), Some(d)) = (n["host"].as_str(), n["directory"].as_str()) else { continue };
        if let Some(first) = seen.insert((h, d), *r) {
            return Some(format!("ranks {first} and {r} on {h} have one capture directory, {d}; nothing was started on any rank: {OWN_DIRECTORY}"));
        }
    }
    None
}

/// The barrier every rank's command waits at.
const START: &str = "capture-start";

/// The coordinator of a capture on several nodes: this rank's client, and rank 0's server.
struct Joined {
    tcp: Tcp,
    /// Set, it ends what `tcp` waits for.
    leave: Arc<AtomicBool>,
    server: Option<Server>,
}

/// What a node sends in `Hello`: its facts, its source, its roots, its checks.
fn node_doc(o: &Opts, roots: &[Value], checks: &[Check]) -> Value {
    json!({
        "host": hostname(),
        "release": env!("CARGO_PKG_VERSION"),
        "source": {"name": o.source.name, "version": o.source.version, "requests": if o.requests { "shim" } else { "none" }},
        "roots": roots,
        "out": o.out,
        "directory": lexical(&resolve_new(&o.out)),
        "checks": checks.iter().map(Check::json).collect::<Vec<_>>(),
    })
}

/// Print to standard error, prefixed.
pub(crate) fn say(msg: &str) {
    let mut e = std::io::stderr().lock();
    for l in msg.lines() {
        let _ = writeln!(e, "aeiou-trace capture: {l}");
    }
}

/// What `run` ends the tool with, whatever became of the capture: the command's wait status once
/// it has ended, or the signal that came before it was started, and whether its record was written.
#[derive(Default)]
struct End {
    before: Option<libc::c_int>,
    status: Option<i32>,
    recorded: bool,
}

/// Run the capture: the checks, then (unless `--check`) the command under the source. The
/// command's exit status (or the signal that ended it, raised again here once the record is
/// written and everything the capture changed is put back, as strace does) is the tool's, also
/// where the record could not be written.
pub fn run(o: Opts) -> Result<i32> {
    let record = o.out.join("capture.json");
    let mut end = End::default();
    let r = capture(o, &mut end);
    if let Some(sig) = end.before {
        say(&format!("{} before the command was started: nothing was run", signal_name(sig)));
        // a wait status of a process the signal ended
        return Ok(end_as(sig));
    }
    match (r, end.status) {
        (Ok(()), None) => Ok(0),
        (Ok(()), Some(status)) => Ok(end_as(status)),
        (Err(e), Some(status)) if !end.recorded => {
            say(&format!("THE CAPTURE'S RECORD COULD NOT BE WRITTEN: {e:#}; {} says in_progress and complete: false, and what was traced is kept beside it", record.display()));
            Ok(end_as(status))
        }
        (Err(e), _) => Err(e),
    }
}

/// The tool's end as the command's: its exit status, or its signal raised here.
fn end_as(status: i32) -> i32 {
    if libc::WIFSIGNALED(status) {
        let sig = libc::WTERMSIG(status);
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
        return 128 + sig;
    }
    libc::WEXITSTATUS(status)
}

fn capture(o: Opts, ended: &mut End) -> Result<()> {
    let host = hostname();
    if std::fs::metadata(&o.out).is_ok_and(|m| !m.is_dir()) {
        bail!("{}: is not a directory: -o names the directory the capture is written into, new or empty", o.out.display());
    }
    if o.out.exists() && std::fs::read_dir(&o.out).map(|mut d| d.next().is_some()).unwrap_or(true) {
        bail!("{}", taken(&o.out));
    }
    // a mistyped command, before anything is made: strace would start, trace nothing, and leave the
    // directory taken by a capture that reads as cut short
    if let (false, Some(name)) = (o.check_only, o.command.first()) {
        find_program(name)?;
    }
    let (mut checks, roots, on_host) = node_checks(&NodeInput { roots: &o.roots, out: &o.out, cold: o.cold, capture_id: o.capture_id.as_deref(), source: &o.source, requests: o.requests.then_some(o.requests_buffer) });
    waive(&mut checks, &o.accept);
    if unsafe { libc::geteuid() } == 0 && !o.check_only {
        say("WARNING: running as root: the command runs as root too, which is another run of an application that runs as a user (the record says so)");
    }

    // several nodes: every node's checks, and rank 0's comparison of them, before any command
    let mut joined = None;
    let mut offset = None;
    if o.ranks > 1 {
        let addr = o.coordinator.as_deref().expect("checked");
        let server = if o.rank == 0 { Some(Server::start(addr, o.ranks)?) } else { None };
        // a port open to every network is said
        if let Some(s) = server.iter().find(|s| s.addr.ip().is_unspecified()) {
            say(&s.listening());
        }
        let identity = json!({(crate::coord::VERSION): env!("CARGO_PKG_VERSION"), "capture_id": o.capture_id, "check": o.check_only});
        for c in checks.iter_mut() {
            c.node = Some(format!("rank {} ({host})", o.rank));
        }
        let leave = Arc::new(AtomicBool::new(false));
        let tcp = Tcp::connect(addr, o.rank, o.ranks, &host, &identity, &node_doc(&o, &roots, &checks), &[(START.to_string(), 1)], leave.clone());
        // rank 0 going no further tells the ranks not yet connected too
        let refuse = |s: &Server, e: &anyhow::Error| s.refuse(&format!("{e:#}"), || crate::run::stop_signal().is_some());
        let tcp = tcp.inspect_err(|e| server.iter().for_each(|s| refuse(s, e)))?;
        if let Some(s) = &server {
            let verdict = (|| -> Result<Value> {
                s.all_facts()?;
                let nodes: BTreeMap<i64, Value> = s.hosts().into_iter().map(|(r, _, doc)| (r, doc)).collect();
                if let Some(same) = one_directory(&nodes) {
                    bail!("{same}");
                }
                let offsets = s.clocks(CLOCK_ROUNDS)?;
                let mut all: Vec<Check> = nodes.values().flat_map(|n| n["checks"].as_array().cloned().unwrap_or_default()).map(|c| Check::of(&c)).collect();
                let mut cross = cross_checks(&nodes, &offsets);
                waive(&mut cross, &o.accept);
                all.extend(cross);
                let offsets: BTreeMap<String, Value> = offsets.iter().map(|(r, (off, b))| (r.to_string(), json!({"offset_s": off, "bound_s": b}))).collect();
                Ok(json!({"checks": all.iter().map(Check::json).collect::<Vec<_>>(), "offsets": offsets}))
            })();
            let verdict = match verdict {
                Ok(v) => v,
                Err(e) => {
                    refuse(s, &e);
                    return Err(e);
                }
            };
            let all: Vec<Check> = verdict["checks"].as_array().unwrap().iter().map(Check::of).collect();
            if all.iter().any(Check::fails) {
                let msg = format!("a check failed; nothing was started on any rank:\n{}", table(&all));
                s.stop(&msg);
                bail!("{msg}");
            }
            s.share(verdict);
        }
        let started = tcp.ready_shared();
        let (_, _, shared) = started.map_err(|e| anyhow!("{e:#}"))?;
        checks = shared["checks"].as_array().cloned().unwrap_or_default().iter().map(Check::of).collect();
        offset = Some(shared["offsets"][o.rank.to_string()].clone());
        joined = Some(Joined { tcp, leave, server });
    } else if checks.iter().any(Check::fails) {
        bail!("a check failed; nothing was started:\n{}", table(&checks));
    }
    let waived: Vec<&Check> = checks.iter().filter(|c| c.waived).collect();
    say(&format!("checks:\n{}", table(&checks)));
    let waivers: Vec<String> = {
        let mut w: Vec<String> = Vec::new();
        for n in &o.accept {
            if !w.contains(n) {
                w.push(n.clone());
            }
        }
        w
    };
    if !waived.is_empty() {
        say(&format!("waived by --accept: {}", waived.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")));
    }

    if o.check_only {
        if let Some(j) = joined {
            finish(&j, &o, json!({"rank": o.rank, "host": host, "check": true}), None)?;
        }
        return Ok(());
    }

    let (argv, redacted) = if o.argv_recorded { scrub_argv(&o.command) } else { (o.command.iter().take(1).cloned().collect(), Vec::new()) };
    let mut command_rec = json!({"argv": argv, "redacted": redacted, "argv_kept": if o.argv_recorded { "recorded" } else { "none" }, "cwd": std::env::current_dir().ok(), "uid": unsafe { libc::getuid() }, "gid": unsafe { libc::getgid() }, "as_root": unsafe { libc::geteuid() } == 0});
    // the directory by the name the shell reached it by, where a link leads to it: the names the
    // command makes of `$PWD` (RC6)
    if let Some(pwd) = std::env::var("PWD").ok().filter(|p| std::env::current_dir().is_ok_and(|c| c != Path::new(p) && Path::new(p).canonicalize().is_ok_and(|r| r == c))) {
        command_rec["pwd"] = json!(pwd);
    }
    for s in ENDS.into_iter().chain(PASSED) {
        catch(s);
    }
    // the directory this capture's from here, its record saying what a killed one leaves
    let mut claim = Claim::take(
        &o.out,
        &json!({
            "aeiou_capture": 1,
            "tool": {"name": "aeiou-trace", "version": env!("CARGO_PKG_VERSION")},
            "in_progress": in_progress(&host),
            "complete": false,
            "incomplete_because": [DID_NOT_FINISH],
            "host": {"name": host},
            "source": {"name": o.source.name, "version": o.source.version, "why": o.source.why},
            "command": command_rec,
            "capture_id": o.capture_id,
            "rank": (o.ranks > 1).then_some(o.rank),
            "ranks": (o.ranks > 1).then_some(o.ranks),
            "roots": roots,
            "endpoints": o.endpoints.iter().map(|(u, s)| json!({"url": scrub_url(u), "scheme": s})).collect::<Vec<_>>(),
            "checks": checks.iter().map(Check::json).collect::<Vec<_>>(),
            "waivers": waivers,
            "trace": {"file": "trace.txt"},
        }),
    )?;
    let out = std::fs::canonicalize(&o.out)?;
    let trace = out.join("trace.txt");
    let inherited = inherited_descriptors();
    if stopped(ended) {
        return Ok(());
    }
    let cache_drop = if o.cold { Some(crate::cold::drop_caches()?) } else { None };
    let ebpf = o.source.name == "ebpf";
    // every first touch of a page to fault (the fault-around check): set by root, then seen
    let mut fault_around = None;
    let mut first_touch = None;
    if ebpf && crate::ebpf::kernel_layout().is_ok_and(|(_, l)| l.faults.is_ok()) {
        let mut seen = first_touch_faults(&out).unwrap_or(false);
        if !seen && unsafe { libc::geteuid() } == 0 && Path::new(FAULT_AROUND).exists() {
            fault_around = Some(FaultAround::set()?);
            seen = first_touch_faults(&out).unwrap_or(false);
            let waived = checks.iter().any(|c| c.name == "fault-around" && c.waived);
            if !seen && !waived {
                bail!("{FAULT_AROUND} at one page, and a page of a file cached a page at a time, touched beside one touched before, still does not fault: the trace would miss the application's first touches; nothing was started. Waive fault-around to capture anyway");
            }
        }
        first_touch = Some(seen);
    }
    let mut line: Vec<String> = if ebpf {
        let n = crate::ebpf::calls().iter().flatten().filter(|c| !c.quiet).count();
        vec![format!("raw_tracepoint:sys_enter,sys_exit ({n} calls: {TRACE_SET}), raw_tracepoint:sched_process_fork,sched_process_exit; ring buffer {}", crate::ebpf::human(o.buffer))]
    } else {
        strace_line()
    };
    // the library, unless its check failed and was waived
    let requests_check = checks.iter().find(|c| c.name == "requests").cloned();
    let library = match (o.requests, crate::requests::library()) {
        (true, Ok(lib)) => Some(lib),
        _ => None,
    };
    let log = out.join(crate::requests::LOG);
    let mut env_extra: Vec<(String, String)> = Vec::new();
    if let Some(lib) = &library {
        crate::requests::create_log(&log, o.requests_buffer)?;
        // in the command's environment alone (strace's -E), the user's own preloads after it
        let preload = match original_env().into_iter().find(|(k, _)| k == "LD_PRELOAD").map(|(_, v)| v.to_string_lossy().into_owned()) {
            Some(p) if !p.is_empty() => format!("{}:{p}", lib.display()),
            _ => lib.display().to_string(),
        };
        env_extra.push(("LD_PRELOAD".into(), preload));
        env_extra.push(("AEIOU_CAPTURE_LOG".into(), log.display().to_string()));
        if !ebpf {
            for (k, v) in &env_extra {
                line.extend(["-E".to_string(), format!("{k}={v}")]);
            }
        }
    }
    if !ebpf {
        line.push("-o".into());
        line.push(trace.to_string_lossy().into_owned());
        line.push("--".into());
        line.extend(o.command.iter().cloned());
    }

    // the probes attached and every capability given up before the command exists
    let privilege = if ebpf { crate::ebpf::privilege() } else { None };
    let mut probes = if ebpf {
        let p = crate::ebpf::Probes::attach(crate::ebpf::load(o.buffer)?)?;
        if unsafe { libc::geteuid() } != 0 {
            crate::ebpf::drop_privilege()?;
        }
        Some(p)
    } else {
        None
    };
    let uring = probes.as_ref().map(|p| p.uring_header());
    let uring_traced = uring.as_ref().is_some_and(|u| u["traced"] == true);
    if let Some(Value::String(why)) = uring.as_ref().map(|u| &u["why"]) {
        say(&format!("io_uring's requests are not traced: {why}"));
    }
    let faults = probes.as_ref().map(|p| {
        let mut f = p.faults_header();
        if f["traced"] == true {
            f["gap_ns"] = json!(o.fault_gap_ns);
            f["first_touch"] = json!(first_touch == Some(true));
        }
        f
    });
    let faults_traced = faults.as_ref().is_some_and(|f| f["traced"] == true);
    if let Some(Value::String(why)) = faults.as_ref().map(|f| &f["why"]) {
        say(&format!("faults on mappings are not traced: {why}"));
    }
    if faults_traced {
        line[0] += &format!(", fentry,fexit:handle_mm_fault (faults on mappings of files; runs end after {} µs quiet)", o.fault_gap_ns as f64 / 1e3);
    }
    let aio = probes.as_ref().map(|p| p.aio_header());
    // the function libaio's completions are traced at, when they are
    let aio_at = aio.as_ref().and_then(|a| a["layout"]["complete"].as_str().map(str::to_string));
    if let Some(Value::String(why)) = aio.as_ref().map(|a| &a["why"]) {
        say(&format!("libaio's completions are not traced: {why}"));
    }
    if let Some(f) = &aio_at {
        line[0] += &format!(", fentry:{f} (libaio's completions)");
    }
    let paio = probes.as_ref().map(|p| p.paio_header());
    let paio_traced = paio.as_ref().is_some_and(|a| a["traced"] == true);
    if let Some(Value::String(why)) = paio.as_ref().map(|a| &a["why"]) {
        say(&format!("POSIX AIO is not traced: {why}"));
    }
    if let Some(Value::Array(libs)) = paio.as_ref().map(|a| &a["layout"]["libraries"]) {
        line[0] += &format!(", uprobe,uretprobe:{} (POSIX AIO)", libs.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(","));
    }

    let arrived = unix_now();
    if let Some(j) = &joined {
        let met = j.tcp.barrier(START, &CAUGHT);
        if stopped(ended) {
            return Ok(());
        }
        met?;
    }
    let released = unix_now();
    let anchor_id = o.capture_id.clone().unwrap_or_else(|| format!("{host}-{}", std::process::id()));
    // apart: an endpoint that does not answer holds one for its time limit, and a signal does not wait
    let sending = {
        let to: Vec<(String, String)> = o.endpoints.iter().map(|(u, _)| (u.clone(), format!("aeiou-anchor-{anchor_id}-start"))).collect();
        std::thread::Builder::new().name("anchors".into()).spawn(move || to.iter().map(|(u, name)| crate::requests::anchor(u, name)).collect::<Vec<Value>>())?
    };
    while !sending.is_finished() && !stopped(ended) {
        std::thread::sleep(Duration::from_millis(5));
    }
    if stopped(ended) {
        return Ok(());
    }
    let mut anchors = sending.join().map_err(|_| anyhow!("the anchors' thread panicked"))?;
    let start = json!({"realtime": unix_now(), "realtime_minus_monotonic": realtime_minus_monotonic()});
    // the clocks watched while the command runs: the wall clock's steps and the system clock's rate
    let clock_stop = Arc::new(AtomicBool::new(false));
    let clock_watch = {
        let stop = clock_stop.clone();
        std::thread::Builder::new().name("clock-watch".into()).spawn(move || {
            let first = ClockSample::now();
            let (mut prev, mut steps) = (first, Vec::new());
            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(CLOCK_SAMPLE);
                let now = ClockSample::now();
                steps.extend(clock_steps(&[prev, now]));
                prev = now;
            }
            (first, prev, steps)
        })?
    };
    let bin = out.join(crate::ebpf::FILE);
    let stop = Arc::new(AtomicBool::new(false));
    let (pid, mut strace_child, reader) = match probes.as_mut() {
        Some(p) => {
            // every orphan of the command is this process's to wait for, as strace -f waits
            unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) };
            let (pid, release) = spawn_held(&o.command, &env_extra)?;
            p.seed(pid as u32)?;
            let header = json!({
                "arch": crate::ebpf::ARCH,
                "kernel": crate::run::host_facts()["kernel"],
                "realtime_minus_monotonic": start["realtime_minus_monotonic"],
                "seed": pid,
                "cwd": std::env::current_dir().ok(),
                "inherited": inherited,
                "uring": p.uring_header(),
                "faults": faults,
                "aio": aio,
                "posix_aio": paio,
            });
            let reader = p.read_into(&bin, &header, stop.clone())?;
            if stopped(ended) {
                // held still: its read finds the pipe closed, and it ends without its exec
                unsafe {
                    libc::close(release);
                    libc::waitpid(pid, std::ptr::null_mut(), 0);
                }
                stop.store(true, Ordering::SeqCst);
                let _ = reader.join();
                return Ok(());
            }
            claim.started();
            unsafe {
                libc::write(release, b"x".as_ptr() as *const libc::c_void, 1);
                libc::close(release);
            }
            (pid, None, Some(reader))
        }
        None => {
            use std::os::unix::process::CommandExt;
            let mut cmd = std::process::Command::new(&line[0]);
            cmd.args(&line[1..]);
            let signals = crate::signals::at_start();
            // after what Command does to the signals itself
            unsafe {
                cmd.pre_exec(move || {
                    signals.restore();
                    Ok(())
                })
            };
            if stopped(ended) {
                return Ok(());
            }
            let child = cmd.spawn().with_context(|| "strace".to_string())?;
            claim.started();
            (child.id() as i32, Some(child), None)
        }
    };
    let mut interrupted: Option<String> = None;
    let mut status = None;
    // what strace wrote besides its trace, and what it had by its end, which may be its core
    let (mut besides, mut at_end) = (0, 0);
    // LEFT, and a signal that ends the capture has come
    let mut left = false;
    loop {
        if !ebpf {
            match strace_wrote_besides(pid, &trace) {
                Some((b, true)) => besides = besides.max(b),
                Some((b, false)) => at_end = at_end.max(b),
                None => (),
            }
        }
        let had_ended = status.is_some();
        let mut st = 0;
        // under eBPF every descendant, as strace -f waits for every tracee; the command's own
        // status is the one kept
        let r = unsafe { libc::waitpid(if ebpf { -1 } else { pid }, &mut st, libc::WNOHANG) };
        if r == pid {
            status = Some(st);
            if !ebpf {
                if !(libc::WIFSIGNALED(st) && DUMPS_CORE.contains(&libc::WTERMSIG(st))) {
                    besides = besides.max(at_end);
                }
                break;
            }
        }
        if r < 0 {
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::ECHILD) && status.is_some() {
                break;
            }
            if e.raw_os_error() != Some(libc::EINTR) {
                if let Some(c) = strace_child.as_mut() {
                    let _ = c.wait();
                }
                bail!("waitpid: {e}");
            }
        }
        for (sig, terminal) in caught() {
            if ENDS.contains(&sig) {
                interrupted.get_or_insert_with(|| signal_name(sig));
            }
            // LEFT, under eBPF
            if ebpf && status.is_some() {
                left |= had_ended && ENDS.contains(&sig);
                continue;
            }
            // a terminal's signal reached the command's process group already; one sent to
            // this process alone (kill, a launcher, a scheduler's time limit) is passed on
            let mut kids = if ebpf { vec![pid] } else { tracee_of(pid) };
            for _ in 0..100 {
                if !kids.is_empty() {
                    break;
                }
                let behind = left_to(pid);
                if !behind.is_empty() {
                    if ENDS.contains(&sig) {
                        let to = if left { libc::SIGKILL } else { sig };
                        let had_it = |k: i32| terminal && !left && unsafe { libc::getpgid(k) == libc::getpgrp() };
                        for k in behind.into_iter().filter(|&k| !had_it(k)) {
                            unsafe { libc::kill(k, to) };
                        }
                        left = true;
                    }
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
                kids = tracee_of(pid);
            }
            if !terminal {
                for k in kids {
                    unsafe { libc::kill(k, sig) };
                }
            }
        }
        if ebpf && left {
            break;
        }
        if r <= 0 {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    // one that ended the command (a terminal's reaches both at once) and was not read above, the
    // command reaped first: there is no one left to pass it on to
    for (sig, _) in caught().into_iter().filter(|(sig, _)| ENDS.contains(sig)) {
        interrupted.get_or_insert_with(|| signal_name(sig));
    }
    // WRITING
    if !crate::signals::at_start().ignored(libc::SIGQUIT) {
        unsafe { libc::signal(libc::SIGQUIT, libc::SIG_DFL) };
    }
    let status = status.expect("the command's status");
    ended.status = Some(status);
    // the check taken again before fault_around_bytes is put back: the setting is the host's, and
    // another capture as root ending, or an administrator, may have changed it under this one
    let first_touch_at_end = (first_touch == Some(true)).then(|| first_touch_faults(&out).unwrap_or(false));
    let first_touch_why = first_touch_why(first_touch, first_touch_at_end);
    if first_touch_at_end == Some(false) {
        say(&format!("WARNING: the host's fault-around changed during the capture: a mapped page touched beside one touched before does not fault now, so the trace may miss first touches of pages; the record and the trace say so ({FAULT_AROUND} {})", if fault_around.is_some() { "was set to one page by this capture" } else { "was one page at the start" }));
    }
    // fault_around_bytes put back as soon as the command has ended
    let fault_around: Option<String> = fault_around.map(|a| a.before.clone());
    let ebpf_rec = match (probes, reader) {
        (Some(p), Some(reader)) => {
            // before the reader stops: what one of these does from here on may not be read
            let at_end = p.traced_at_end()?;
            stop.store(true, Ordering::SeqCst);
            let reading = reader.join().map_err(|_| anyhow!("the reader thread panicked"))?;
            let losses = p.losses()?;
            let skipped = p.skipped();
            drop(p);
            let mut tail = crate::ebpf_text::not_written_gap(&reading.lost);
            tail.extend(crate::ebpf_text::trailing_gaps(&losses));
            if !tail.is_empty() {
                // the record says the losses where the file cannot
                if let Err(e) = std::fs::OpenOptions::new().append(true).open(&bin).and_then(|mut f| f.write_all(&tail)) {
                    say(&format!("WARNING: {}: the losses' marks could not be written: {e}: capture.json alone says what was lost", bin.display()));
                }
            }
            let stats = crate::ebpf_text::convert(&bin, &trace, first_touch_why).unwrap_or_else(|e| {
                say(&format!("WARNING: {}: {e:#}", trace.display()));
                crate::ebpf_text::Stats { error: Some(format!("{e:#}")), ..Default::default() }
            });
            let rec = crate::ebpf::losses_record(&losses, &skipped, &reading, o.buffer, &stats.windows);
            Some((rec, reading, stats, at_end))
        }
        _ => None,
    };
    let end = json!({"realtime": unix_now(), "realtime_minus_monotonic": realtime_minus_monotonic()});
    clock_stop.store(true, Ordering::Relaxed);
    let (clock_first, clock_last, clock_steps_seen) = clock_watch.join().map_err(|_| anyhow!("the clock watch panicked"))?;
    let clock_rate = clock_rate_ppm(&clock_first, &ClockSample::now()).or(clock_rate_ppm(&clock_first, &clock_last));
    let clock_said = clock_warnings(&clock_steps_seen, clock_rate, &o.source.name);
    for w in &clock_said {
        say(&format!("WARNING: {w}"));
    }
    let exit = exit_of(status);
    anchors.extend(o.endpoints.iter().map(|(u, _)| crate::requests::anchor(u, &format!("aeiou-anchor-{anchor_id}-end"))));
    let requests = match &library {
        Some(lib) => {
            // the requests' own trouble (a disk full by now) loses no more than them: the log is
            // kept, and the record written
            let r = crate::requests::execs(&trace).and_then(|e| crate::requests::convert(&log, &out.join(crate::requests::FILE), &e, &o.endpoints.iter().map(|(u, _)| u.clone()).collect::<Vec<_>>()));
            let mut r = r.unwrap_or_else(|e| requests_failed(&e));
            let (_, sha) = sha256_file(lib)?;
            r["source"] = json!("shim");
            r["library"] = json!({"path": lib, "sha256": sha});
            r["visible_calls"] = json!(crate::requests::VISIBLE);
            say_requests(&r);
            r
        }
        None if o.requests => json!({"source": "none", "why": format!("the requests check failed and was waived: {}", requests_check.map(|c| c.detail).unwrap_or_default())}),
        None => json!({"source": "none", "why": "not asked (--requests none, the default without an --endpoint)"}),
    };

    // the checks again at the end: what changed during the capture
    let mut changes = root_changes(&roots, &mounts_now());
    let clock_end = clock_state();
    let clock_start = checks.iter().find(|c| c.name == "clock").map(|c| c.ok);
    if clock_end["synchronized"].as_bool() != clock_start {
        changes.push(json!(format!("the clock was {} and is {}", if clock_start == Some(true) { "synchronized" } else { "not synchronized" }, if clock_end["synchronized"] == true { "synchronized" } else { "not synchronized" })));
    }

    let traced = trace_record(&trace)?;
    let environment: serde_json::Map<String, Value> = ENVIRONMENT.iter().filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), json!(v)))).collect();
    let mut clock = json!({
        "start": checks.iter().find(|c| c.name == "clock").map(|c| c.detail.clone()),
        "end": clock_end,
        "steps": clock_steps_seen.iter().map(|s| json!({"at": s.at, "by": s.by})).collect::<Vec<_>>(),
        "rate_ppm": clock_rate,
        "warnings": clock_said,
    });
    if let Some(off) = &offset {
        clock["offset_to_rank_0"] = off.clone();
    }
    let facts = crate::run::host_facts();
    // the line as run, its command as the record keeps it
    if !ebpf {
        line.truncate(line.len() - o.command.len());
        line.extend(argv.iter().cloned());
    }
    let faults_lines = if faults_traced { faults_not_seen(first_touch_why) } else { Vec::new() };
    let not_seen = NOT_SEEN_STRACE
            .iter()
            .filter(|n| !(uring_traced && n.starts_with("io_uring operations")) && !(faults_traced && n.starts_with("loads and stores")) && !(aio_at.is_some() && n.starts_with("when a libaio request")) && !(paio_traced && n.starts_with("which thread issued a POSIX AIO")))
            .chain(if aio_at.as_deref() == Some("aio_complete_rw") { [NOT_SEEN_AIO_RW].iter() } else { [].iter() })
            .chain(if paio_traced { NOT_SEEN_PAIO.iter() } else { [].iter() })
            .chain(if uring_traced { NOT_SEEN_URING.iter() } else { [].iter() })
            .chain(faults_lines.iter())
            .chain(if ebpf { NOT_SEEN_EBPF.iter() } else { [].iter() })
            .map(|n| if library.is_some() && n.starts_with("object-store requests") { crate::requests::NOT_SEEN } else { n }).collect::<Vec<_>>();
    // why the trace is not whole, if it is not
    let because: Vec<String> = match &ebpf_rec {
        Some((l, _, s, n)) => crate::ebpf::incomplete_because(l, &s.json()).into_iter().chain(ran_on(*n as u64)).collect(),
        None => strace_incomplete(besides, &trace),
    };
    let aio_rec = aio.as_ref().map(|a| json!({"traced": a["traced"], "why": a.get("why"), "completions_at": a["layout"].get("complete")}));
    let mut rec = json!({
        "aeiou_capture": 1,
        "tool": {"name": "aeiou-trace", "version": env!("CARGO_PKG_VERSION")},
        "host": {"name": host, "kernel": facts["kernel"], "distribution": distribution(), "cpus": facts["cpus"], "cpus_online": facts["cpus_online"], "memory": facts["memory"], "cgroup_memory_max": facts["cgroup_memory_max"]},
        "source": {"name": o.source.name, "version": o.source.version, "why": o.source.why, "line": line, "privilege": privilege},
        "command": command_rec,
        "environment": environment,
        "inherited_descriptors": inherited,
        "capture_id": o.capture_id,
        "rank": (o.ranks > 1).then_some(o.rank),
        "ranks": (o.ranks > 1).then_some(o.ranks),
        "coordinator": o.coordinator,
        "captures_on_host": on_host,
        "barrier": {"arrived": arrived, "released": released},
        "start": start,
        "end": end,
        "exit": exit,
        "interrupted": interrupted,
        "roots": roots,
        "endpoints": o.endpoints.iter().map(|(u, s)| json!({"url": scrub_url(u), "scheme": s})).collect::<Vec<_>>(),
        "cache": if cache_drop.is_some() { "dropped" } else { "not dropped" },
        "cache_drop": cache_drop,
        "losses": match &ebpf_rec {
            Some((l, _, _, _)) => l.clone(),
            None => json!({"events": 0, "note": "strace loses no call it can write: it stops the traced thread instead, and the application is slower"}),
        },
        "complete": because.is_empty(),
        "processes_traced_at_end": ebpf_rec.as_ref().map(|(_, _, _, n)| n),
        "paths_not_copied": ebpf_rec.as_ref().map_or(0, |(_, _, s, _)| s.paths_not_copied),
        "reader": ebpf_rec.as_ref().map(|(_, r, _, _)| json!({"records": r.records, "bytes": r.bytes, "seconds": r.seconds, "peak_records_per_s": r.peak_records_per_s, "peak_bytes_per_s": r.peak_bytes_per_s, "file": crate::ebpf::FILE})),
        "conversion": ebpf_rec.as_ref().map(|(_, _, s, _)| s.json()),
        "uring": uring.as_ref().map(|u| json!({"traced": u["traced"], "why": u.get("why")})),
        "faults": faults.as_ref().map(|f| json!({
            "traced": f["traced"],
            "why": f.get("why"),
            "gap_ns": f.get("gap_ns"),
            "first_touch_observed": f.get("first_touch").map(|t| json!(t == true && first_touch_at_end != Some(false))),
            "first_touch_at_end": first_touch_at_end,
            "fault_around": {"set_by_capture": fault_around.is_some(), "before": fault_around},
        })),
        "not_seen": not_seen,
        "requests": requests,
        "anchors": anchors,
        "mountstats": "not taken: a traced run's wire counts are not the application's (the tracer's own calls are among them, and the application is slower); take them from an untraced run",
        "clock": clock,
        "checks": checks.iter().map(Check::json).collect::<Vec<_>>(),
        "waivers": waivers,
        "changes_at_end": changes,
        "trace": traced,
    });
    if !because.is_empty() {
        rec["incomplete_because"] = json!(because);
    }
    // apart: one key more and the macro passes its recursion limit
    rec["aio"] = json!(aio_rec);
    rec["posix_aio"] = json!(paio.as_ref().map(|a| json!({"traced": a["traced"], "why": a.get("why"), "libraries": a["layout"].get("libraries")})));
    write_json(&out.join("capture.json"), &rec)?;
    ended.recorded = true;
    for c in &changes {
        say(&format!("changed during the capture: {}", c.as_str().unwrap_or("")));
    }
    if !because.is_empty() {
        say(&match &ebpf_rec {
            Some((l, _, _, _)) => crate::ebpf::loss_box(l, &because),
            None => crate::ebpf::incomplete_box(&because, &[], &["-o on a disk with room for the trace, and strace left to end by itself".to_string()]),
        });
    }
    if let Some((_, _, s, _)) = ebpf_rec.as_ref().filter(|r| r.2.calls_unnamed > 0) {
        say(&crate::ebpf::unnamed_calls(s.calls_unnamed));
    }
    if let Some((_, _, s, _)) = ebpf_rec.as_ref().filter(|r| r.2.links_changed_since_opened > 0) {
        say(&crate::ebpf::links_changed(s.links_changed_since_opened));
    }
    say(&format!("written: {}", out.display()));

    if let Some(j) = &joined {
        let summary = json!({
            "rank": o.rank,
            "host": host,
            "directory": out,
            "source": o.source.name,
            "losses": rec["losses"]["events"],
            "complete": rec["complete"],
            "clock_offset_s": offset.as_ref().map(|v| v["offset_s"].clone()),
            "clock_bound_s": offset.as_ref().map(|v| v["bound_s"].clone()),
            "exit": rec["exit"],
            "interrupted": rec["interrupted"],
            "trace_sha256": rec["trace"]["sha256"],
            "requests": rec["requests"]["requests"],
            "requests_dropped": rec["requests"]["log"]["dropped"],
            "waived": checks.iter().filter(|c| c.waived).map(|c| json!({"name": c.name, "node": c.node})).collect::<Vec<_>>(),
            "changes_at_end": rec["changes_at_end"],
        });
        finish(j, &o, summary, Some(&out))?;
    }

    Ok(())
}

/// The record's account of a request log that could not be converted.
fn requests_failed(e: &anyhow::Error) -> Value {
    let mut r = json!({"file": Value::Null, "log": {"file": crate::requests::LOG}, "complete": false, "error": format!("{e:#}")});
    r["incomplete_because"] = json!(crate::requests::incomplete_because(&r));
    r
}

/// What a conversion's account of the requests has to say to the person.
fn say_requests(r: &Value) {
    if r["error"].is_string() {
        say(&format!("WARNING: {}", crate::requests::incomplete_because(r).join("; ")));
    }
    let l = &r["log"];
    if l["dropped"].as_u64().unwrap_or(0) > 0 {
        say(&format!(
            "WARNING: the request log was full: {} record(s) dropped ({} bytes) of a {}-byte log; capture again with a larger --requests-buffer",
            l["dropped"], l["dropped_bytes"], l["capacity"]
        ));
    }
    if let Some(w) = crate::requests::not_followed(&r) {
        say(&format!("WARNING: {}: {w}", crate::requests::FILE));
    }
    let missed = r["processes"]["not_reached"].as_array().cloned().unwrap_or_default();
    if !missed.is_empty() {
        let names: Vec<String> = missed.iter().map(|p| format!("{} (pid {})", p["exe"].as_str().unwrap_or("?"), p["pid"])).collect();
        say(&format!("WARNING: {} process(es) began without the library (LD_PRELOAD dropped from its environment, or a static or setuid binary); their requests are not in {}: {}", missed.len(), crate::requests::FILE, names.join(", ")));
    }
    if let Some(w) = crate::requests::connections_not_seen(r, true) {
        say(&format!("WARNING: {}: {w}", crate::requests::FILE));
    }
    if let Some(w) = crate::requests::connections_not_seen(r, false) {
        say(&format!("note: {w}"));
    }
    let told: Vec<&Value> = r["connections_not_seen"].as_array().into_iter().flatten().map(|c| &c["pid"]).collect();
    for p in r["processes"]["connected_without_heads"].as_array().cloned().unwrap_or_default().iter().filter(|p| !told.contains(&&p["pid"])) {
        say(&format!("note: {} (pid {}) connected to {} and the library saw no HTTP head: TLS inside the program, HTTP/2, or not HTTP", p["exe"].as_str().unwrap_or("?"), p["pid"], p["peers"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")).unwrap_or_default()));
    }
}

/// `--convert DIR`: the capture's `trace.txt` written again from its `syscalls.bin`, and its
/// `requests.jsonl` from its `requests.bin`, each where the capture has the records, and its
/// record's `trace`, `conversion`, and `requests` updated, with when and by which version.
pub fn convert_again(dir: &Path) -> Result<()> {
    let (bin, log) = (dir.join(crate::ebpf::FILE), dir.join(crate::requests::LOG));
    if !bin.is_file() && !log.is_file() {
        bail!("{}: no {} (a capture under --source ebpf keeps one) nor {} (one with --requests shim): nothing to convert", dir.display(), crate::ebpf::FILE, crate::requests::LOG);
    }
    let rec_path = dir.join("capture.json");
    let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(&rec_path).with_context(|| rec_path.display().to_string())?).with_context(|| rec_path.display().to_string())?;
    let p = &rec["in_progress"];
    if let Some(pid) = p["pid"].as_u64().filter(|_| p["host"].as_str() == Some(hostname().as_str())) {
        if started_at(pid).is_some_and(|t| Some(t) == p["started_ticks"].as_u64()) {
            bail!("{}: a capture (pid {pid}) is writing it; it converts its own records at its end", dir.display());
        }
    }
    let trace = dir.join("trace.txt");
    if bin.is_file() {
        convert_trace(&bin, &trace, &mut rec)?;
    }
    if log.is_file() {
        // a trace is asked only which processes began
        let execs = if trace.is_file() { crate::requests::execs(&trace)? } else { Vec::new() };
        let endpoints: Vec<String> = rec["endpoints"].as_array().into_iter().flatten().filter_map(|e| e["url"].as_str().map(str::to_string)).collect();
        let mut r = crate::requests::converted(&log, &dir.join(crate::requests::FILE), &execs, &endpoints, false)?;
        for k in ["library", "visible_calls"] {
            r[k] = rec["requests"][k].clone();
        }
        r["source"] = json!("shim");
        say_requests(&r);
        say(&format!("written: {} ({} requests)", dir.join(crate::requests::FILE).display(), r["requests"]));
        rec["requests"] = r;
    }
    rec["converted_again"] = json!({"by": format!("aeiou-trace {}", env!("CARGO_PKG_VERSION")), "at": unix_now()});
    write_json(&rec_path, &rec)
}

/// The eBPF source's records as `trace.txt`, and what of them the record `rec` says.
fn convert_trace(bin: &Path, trace: &Path, rec: &mut Value) -> Result<()> {
    // the check's verdict at the capture's end, which syscalls.bin's header cannot hold (the
    // start passed where the end was taken: the end is taken only then)
    let why = first_touch_why(rec["faults"]["first_touch_observed"].as_bool().map(|o| o || rec["faults"]["first_touch_at_end"].is_boolean()), rec["faults"]["first_touch_at_end"].as_bool());
    let stats = crate::ebpf_text::convert(bin, trace, why)?;
    rec["trace"] = trace_record(trace)?;
    rec["conversion"] = stats.json();
    let mut because = if rec["in_progress"].is_object() { vec![DID_NOT_FINISH.to_string()] } else { vec![] };
    because.extend(crate::ebpf::incomplete_because(&rec["losses"], &rec["conversion"]));
    because.extend(ran_on(rec["processes_traced_at_end"].as_u64().unwrap_or(0)));
    rec["complete"] = json!(because.is_empty());
    if because.is_empty() {
        rec.as_object_mut().expect("a record").remove("incomplete_because");
    } else {
        rec["incomplete_because"] = json!(because);
    }
    if stats.links_changed_since_opened > 0 {
        say(&crate::ebpf::links_changed(stats.links_changed_since_opened));
    }
    say(&format!("written: {} ({} calls)", trace.display(), stats.calls));
    Ok(())
}

/// `wait`, a wait on the other ranks once this one's record is written, which is as long as their
/// commands run: a line says so when it is not short, and a signal that asks for an end (`ENDS`)
/// ends it by `leave`, given why (RC4: every signal was caught and none looked at).
fn waited<T>(rank: i64, wait: impl FnOnce() -> Result<T>, leave: impl Fn(&str) + Send) -> Result<T> {
    let over = AtomicBool::new(false);
    let (r, left) = std::thread::scope(|s| {
        let over = &over;
        let watch = std::thread::Builder::new().spawn_scoped(s, move || {
            let t0 = Instant::now();
            let mut said = false;
            while !over.load(Ordering::SeqCst) {
                if let Some((sig, _)) = caught().into_iter().find(|(sig, _)| ENDS.contains(sig)) {
                    let why = format!("{} on rank {rank} as it waited for the other ranks' captures; its own is whole", signal_name(sig));
                    leave(&why);
                    return Some(why);
                }
                if !said && t0.elapsed() >= Duration::from_secs(1) {
                    said = true;
                    say("waiting for the other ranks' captures to end; Ctrl-C ends the wait, this rank's capture kept and the set incomplete");
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            None
        });
        if let Err(e) = &watch {
            say(&format!("waiting for the other ranks' captures; no signal but KILL ends the wait: {}", crate::run::refused_thread("the watch for one", std::io::Error::from_raw_os_error(e.raw_os_error().unwrap_or(0)))));
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(wait)).unwrap_or_else(|p| Err(crate::run::panicked(p)));
        over.store(true, Ordering::SeqCst);
        (r, watch.ok().and_then(|w| w.join().ok().flatten()))
    });
    match (r, left) {
        (Err(_), Some(why)) => Err(anyhow!("{why}")),
        (r, _) => r,
    }
}

/// The end on several nodes: this rank's summary to rank 0, which gathers every rank's,
/// measures the clocks again, and writes `capture-set.json` into its directory.
fn finish(j: &Joined, o: &Opts, summary: Value, dir: Option<&Path>) -> Result<()> {
    let sent = j.tcp.done(&summary);
    if let Some(s) = &j.server {
        // rank 0 records the set whatever became of its own connection: a rank lost during the
        // capture failed the coordinator, and the set says so
        let gathered = waited(o.rank, || s.gathered(), |why| s.stop(why));
        let clocks_end = if gathered.is_ok() { s.clocks(CLOCK_ROUNDS).ok() } else { None };
        let (nodes, status) = match &gathered {
            Ok(g) => (g.values().cloned().collect::<Vec<_>>(), "complete".to_string()),
            Err(e) => (s.done_so_far().values().cloned().collect(), format!("incomplete: {e:#}")),
        };
        if let Some(dir) = dir {
            let set = json!({
                "aeiou_capture_set": 1,
                "capture_id": o.capture_id,
                "ranks": o.ranks,
                "coordinator": o.coordinator,
                "nodes": nodes,
                "clock_end": clocks_end.map(|c| c.iter().map(|(r, (off, b))| (r.to_string(), json!({"offset_s": off, "bound_s": b}))).collect::<serde_json::Map<_, _>>()),
                "status": status,
            });
            write_json(&dir.join("capture-set.json"), &set)?;
            say(&format!("capture set: {}", dir.join("capture-set.json").display()));
        }
        s.finish(gathered.is_ok(), 0, gathered.as_ref().err().map(|e| format!("{e:#}")));
        gathered?;
    } else {
        sent?;
        let leave = |why: &str| {
            j.tcp.stop(why);
            j.leave.store(true, Ordering::SeqCst);
        };
        let (ok, _, error) = waited(o.rank, || j.tcp.result(), leave)?;
        if !ok {
            bail!("the capture set is incomplete: {}", error.unwrap_or_else(|| "rank 0 says no more".to_string()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a core goes to a program its bytes are in `wchar`, and the kernel says `CoreDumping: 0` again before the
    /// process is gone: one crash in three looked like a strace that
    /// runs and wrote a megabyte of messages. (A limit of 0 keeps a core out of this directory, and a piped one comes all the same.)
    #[test]
    fn a_core_is_never_taken_for_messages() {
        for _ in 0..50 {
            let mut c = std::process::Command::new("/bin/sh").args(["-c", "ulimit -c 0; kill -SEGV $$"]).spawn().unwrap();
            while let Some((n, running)) = strace_wrote_besides(c.id() as i32, Path::new("/nonexistent")) {
                assert!(!running || n == 0, "{n} bytes of a core");
                if c.try_wait().unwrap().is_some() {
                    break;
                }
            }
        }
        assert!(unsignalled("7 (a) b) S 1 7 7 0 -1 4194304 9") && !unsignalled("7 (a) b) S 1 7 7 0 -1 4195328 9") && !unsignalled(""));
    }

    /// A signal between the fork and the release leaves the command unrun: the tool closes the
    /// pipe and waits for the child (RC4: the child held the pipe's write end too, so its read
    /// never ended, nor the tool's wait).
    #[test]
    fn a_held_command_let_go_unrun_ends() {
        let (pid, release) = spawn_held(&["/bin/true".to_string()], &[]).unwrap();
        // SAFETY: the descriptor is this test's, and the child its own to wait for
        unsafe { libc::close(release) };
        for _ in 0..100 {
            let mut st = 0;
            if unsafe { libc::waitpid(pid, &mut st, libc::WNOHANG) } == pid {
                assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 1, "status {st}: the command was run");
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        unsafe {
            libc::kill(pid, libc::SIGKILL);
            libc::waitpid(pid, std::ptr::null_mut(), 0);
        }
        panic!("the command held is still there 10 s after its pipe was closed");
    }

    /// A step is the wall clock jumping against the monotonic clock between two samples by more
    /// than slewing can move it; a slew, however long, is none. The rate is the system clock's
    /// against the hardware counter, in ppm (found on a WSL2 host 2026-12-16: tick 10599, +6%).
    #[test]
    fn the_clock_watch_finds_steps_and_the_clocks_rate() {
        let s = |wall: f64, mono: f64| ClockSample { wall, mono, raw: mono };
        let samples = [s(1000.0, 10.0), s(1000.2, 10.2), s(999.6, 10.4), s(999.8, 10.6), s(1000.0, 10.8), s(1001.0, 11.0)];
        let steps = clock_steps(&samples);
        assert_eq!(steps.len(), 2, "{steps:?}");
        assert!((steps[0].by + 0.8).abs() < 1e-9 && (steps[0].at - 999.6).abs() < 1e-9);
        assert!((steps[1].by - 0.8).abs() < 1e-9);
        // slewing at NTP's limit, 500 ppm, for an hour: no step
        let slow: Vec<ClockSample> = (0..18000).map(|i| s(1000.0 + i as f64 * 0.2 * 1.0005, 10.0 + i as f64 * 0.2)).collect();
        assert!(clock_steps(&slow).is_empty());
        assert!(clock_steps(&[]).is_empty() && clock_steps(&samples[..1]).is_empty());
        let a = ClockSample { wall: 0.0, mono: 100.0, raw: 100.0 };
        let b = ClockSample { wall: 0.0, mono: 110.6, raw: 110.0 };
        assert!((clock_rate_ppm(&a, &b).unwrap() - 60_000.0).abs() < 1e-6);
        assert_eq!(clock_rate_ppm(&a, &a), None);
        let w = clock_warnings(&steps, Some(60_000.0), "strace");
        assert!(w[0].contains("stepped 2 time(s)") && w[0].contains("largest -0.800 s") && w[0].contains("--source ebpf"), "{w:?}");
        assert!(w[1].contains("runs 6.00% fast") && w[1].contains("every duration"), "{w:?}");
        let e = clock_warnings(&steps, Some(100.0), "ebpf");
        assert_eq!(e.len(), 1);
        assert!(e[0].contains("the eBPF source stamps with the monotonic clock"), "{e:?}");
        assert!(clock_warnings(&[], Some(-400.0), "strace").is_empty());
        assert!(clock_warnings(&[], Some(-1500.0), "strace")[0].contains("runs 0.15% slow"));
    }

    #[test]
    fn a_root_the_application_removed_is_said_removed_and_an_unchanged_one_says_nothing() {
        // IO500 removes its data directory at its end (found 2026-12-14, brief item 88's A2)
        let d = std::env::temp_dir().join(format!("aeiou-capture-root-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let path = d.to_str().unwrap().to_string();
        let mounts = mounts_now();
        let (rec, err) = root_record(&path, &mounts);
        assert!(err.is_none(), "{err:?}");
        assert!(root_changes(&[rec.clone()], &mounts).is_empty());
        std::fs::remove_dir(&d).unwrap();
        let c = root_changes(&[rec], &mounts);
        assert_eq!(c.len(), 1, "{c:?}");
        let c = c[0].as_str().unwrap();
        assert!(c.starts_with(&format!("--root {path}: not there at the end (")) && c.contains("No such file"), "{c}");
    }

    #[test]
    fn the_command_is_found_as_execvp_finds_it_in_the_users_environment() {
        assert_eq!(find_program("/bin/sh").unwrap(), PathBuf::from("/bin/sh"));
        for (not, why) in [("./no-such-program-aeiou", "./no-such-program-aeiou: No such file or directory"), ("/etc/passwd", "/etc/passwd: not a file that can be executed"), ("/usr/", "/usr/: not a file")] {
            let e = find_program(not).unwrap_err().to_string();
            assert!(e.starts_with(why), "{e}");
        }
        let sh = find_program("sh").unwrap();
        assert!(sh.is_absolute() && sh.ends_with("sh"), "{}", sh.display());
        assert!(find_program("no-such-program-aeiou").unwrap_err().to_string().contains("not found on the PATH"));
        // not secure-exec here: the process's own environment
        let env = original_env();
        assert!(env.iter().any(|(k, _)| k == "PATH"));
        assert_eq!(env.len(), std::env::vars_os().count());
    }

    const INFO: &str = "\
22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw
40 22 0:50 / /mnt/data rw,relatime shared:2 - nfs4 filer:/export/a rw,vers=4.2,rsize=1048576,clientaddr=10.0.0.5,addr=10.0.0.1
41 40 0:51 / /mnt/data/sub\\040dir rw - tmpfs none rw
42 22 0:52 / /mnt/data rw - nfs4 filer2:/b rw,vers=3
";

    #[test]
    fn mountinfo_is_read_with_its_escapes_and_the_last_mount_over_a_point_wins() {
        let m = mountinfo(INFO);
        assert_eq!(m.len(), 4);
        assert_eq!(m[2].mount_point, "/mnt/data/sub dir");
        assert_eq!(m[1].super_options, "rw,vers=4.2,rsize=1048576,clientaddr=10.0.0.5,addr=10.0.0.1");
        assert_eq!(mount_of(&m, Path::new("/home/x")).unwrap().fs_type, "ext4");
        assert_eq!(mount_of(&m, Path::new("/mnt/data/f")).unwrap().source, "filer2:/b");
        assert_eq!(mount_of(&m, Path::new("/mnt/data/sub dir/f")).unwrap().fs_type, "tmpfs");
        // by whole components: /mnt/database is not under /mnt/data
        assert_eq!(mount_of(&m, Path::new("/mnt/database")).unwrap().fs_type, "ext4");
        assert!(mountinfo("garbage\n").is_empty());
    }

    #[test]
    fn options_compare_without_the_client_s_own_address() {
        let a = json!({"options": "rw,relatime", "super_options": "rw,vers=4.2,clientaddr=10.0.0.5"});
        let b = json!({"options": "relatime,rw", "super_options": "rw,vers=4.2,clientaddr=10.0.0.6"});
        assert_eq!(comparable_options(&a), comparable_options(&b));
        let c = json!({"options": "rw,relatime", "super_options": "rw,vers=3"});
        assert_ne!(comparable_options(&a), comparable_options(&c));
    }

    /// How strace ends a trace, and how a cut one ends (RC2 review, C14).
    #[test]
    fn a_trace_strace_did_not_end_is_said_so() {
        let t = std::env::temp_dir().join(format!("aeiou-ends-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&t);
        for (body, whole) in [
            ("7 1.5 exit_group(0) = ?\n7 1.6 +++ exited with 0 +++\n", true),
            ("7 1.6 +++ killed by SIGKILL (core dumped) +++\n", true),
            ("7 1.5 exit_group(0) = ?\n7 1.6 +++ exited wi", false),
            ("7 1.6 +++ exited with 0 +++\n8 1.7 read(3, ", false),
            ("7 1.5 close(3) = 0\n", false),
            ("", false),
        ] {
            std::fs::write(&t, body).unwrap();
            assert_eq!(ends_whole(&t), whole, "{body}");
        }
        std::fs::write(&t, "7 1.6 +++ exited with 0 +++\n").unwrap();
        assert!(strace_incomplete(0, &t).is_empty());
        assert!(strace_incomplete(9, &t)[0].contains("strace wrote 9 byte(s)"));
        std::fs::remove_file(&t).unwrap();
        assert_eq!(strace_incomplete(0, &t).len(), 1);
    }

    #[test]
    fn network_file_systems_are_named() {
        for t in ["nfs", "nfs4", "lustre", "fuse.s3fs", "fuse", "cifs", "9p"] {
            assert!(network_fs(t), "{t}");
        }
        for t in ["ext4", "xfs", "tmpfs", "btrfs", "overlay"] {
            assert!(!network_fs(t), "{t}");
        }
    }

    #[test]
    fn the_output_template_expands_host_pid_and_percent() {
        assert_eq!(expand_out("/l/cap-%h-%p-%%", "n1", 42).unwrap(), "/l/cap-n1-42-%");
        assert!(expand_out("/l/%x", "n1", 1).unwrap_err().contains("%x: only %h"));
        assert!(expand_out("/l/%", "n1", 1).unwrap_err().contains("%: only %h"));
    }

    fn node(host: &str, release: &str, fs: &str, opts: &str) -> Value {
        json!({"host": host, "release": release, "source": {"name": "strace", "version": "6.8"}, "roots": [{"path": "/mnt/data", "fs_type": fs, "source": "filer:/a", "options": "rw", "super_options": opts}]})
    }

    #[test]
    fn rank_0_compares_releases_sources_mounts_and_clocks() {
        let mut nodes = BTreeMap::new();
        nodes.insert(0, node("a", "0.3.0", "nfs4", "vers=4.2,clientaddr=1"));
        nodes.insert(1, node("b", "0.3.0", "nfs4", "vers=4.2,clientaddr=2"));
        let offsets: BTreeMap<i64, (f64, f64)> = [(0, (0.0, 0.0001)), (1, (0.002, 0.0001))].into();
        let c = cross_checks(&nodes, &offsets);
        assert!(c.iter().all(|c| c.ok), "{c:?}");
        assert_eq!(c.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["release", "same-source", "mounts", "clock-offset"]);

        nodes.insert(2, node("c", "0.2.0", "nfs4", "vers=3,clientaddr=3"));
        let offsets: BTreeMap<i64, (f64, f64)> = [(0, (0.0, 0.0)), (1, (0.0, 0.0)), (2, (-0.5, 0.001))].into();
        let c = cross_checks(&nodes, &offsets);
        let by = |n: &str| c.iter().find(|c| c.name == n).unwrap();
        assert!(!by("release").ok && by("release").detail.contains("rank 2 (c) has 0.2.0, rank 0 0.3.0"), "{:?}", by("release"));
        assert!(!by("mounts").ok && by("mounts").detail.starts_with("/mnt/data: rank 2 (c)"), "{:?}", by("mounts"));
        assert!(!by("clock-offset").ok && by("clock-offset").detail.contains("rank 2 (c) is -500.000 ms"), "{:?}", by("clock-offset"));
        assert!(by("same-source").ok);
    }

    #[test]
    fn waivers_mark_failed_checks_and_the_table_says_which() {
        let mut c = vec![Check::new("space", false, "little"), Check::new("clock", false, "unsynchronized"), Check::new("root", true, "/d on ext4")];
        waive(&mut c, &["clock".into(), "root".into()]);
        assert!(c[0].fails() && !c[1].fails() && c[1].waived && !c[2].waived);
        let t = table(&c);
        assert!(t.contains("space  FAILED  little") && t.contains("clock  waived  unsynchronized") && t.contains("root   ok      /d on ext4"), "{t}");
        c[0].node = Some("rank 1 (b)".into());
        let t = table(&c);
        assert!(t.contains("rank 1 (b)  space") && t.contains("all         clock"), "{t}");
        assert_eq!(Check::of(&c[0].json()), c[0]);
    }

    #[test]
    fn a_new_directory_resolves_through_what_exists() {
        let d = std::env::temp_dir();
        let r = resolve_new(&d.join("aeiou-capture-none").join("x"));
        assert_eq!(r, std::fs::canonicalize(&d).unwrap().join("aeiou-capture-none").join("x"));
        assert_eq!(lexical(Path::new("/a/b/../c/./d")), PathBuf::from("/a/c/d"));
        assert_eq!(signal_name(15), "SIGTERM");
        assert_eq!(signal_name(40), "signal 40");
        assert_eq!(unescape("a\\040b\\134c"), "a b\\c");
    }

    #[test]
    fn root_s_fault_around_is_one_page_for_the_capture_and_put_back_however_it_ends() {
        let d = std::env::temp_dir().join(format!("aeiou-fault-around-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("fault_around_bytes");
        std::fs::write(&f, "65536\n").unwrap();
        {
            let a = FaultAround::set_at(&f).unwrap();
            assert_eq!(a.before, "65536");
            assert_eq!(std::fs::read_to_string(&f).unwrap(), crate::ebpf::page_size().to_string());
        }
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "65536");
        // a panic in the capture puts it back too
        let g = f.clone();
        let r = std::panic::catch_unwind(move || {
            let _a = FaultAround::set_at(&g).unwrap();
            panic!("the capture failed");
        });
        assert!(r.is_err());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "65536");
        assert!(FaultAround::set_at(&d.join("missing")).is_err());
        // one that cannot be put back says so and does not panic
        let a = FaultAround::set_at(&f).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        drop(a);
    }

    /// Why a first touch may not fault, from the check at the capture's start (`None` where
    /// faults are not traced; `false` only where it was waived) and at its end (taken only where
    /// the start passed), and the line of `not_seen` that goes with it.
    #[test]
    fn a_fault_around_changed_during_the_capture_is_its_own_reason() {
        use crate::ebpf_text::{FAULT_AROUND_CHANGED, FAULT_AROUND_WAIVED};
        assert_eq!(first_touch_why(None, None), None);
        assert_eq!(first_touch_why(Some(true), Some(true)), None);
        assert_eq!(first_touch_why(Some(false), None), Some(FAULT_AROUND_WAIVED));
        assert_eq!(first_touch_why(Some(true), Some(false)), Some(FAULT_AROUND_CHANGED));
        assert_eq!(faults_not_seen(None), &NOT_SEEN_FAULTS[..4]);
        let waived = faults_not_seen(Some(FAULT_AROUND_WAIVED));
        assert_eq!((waived.len(), waived[4]), (5, NOT_SEEN_FAULTS[4]));
        let changed = faults_not_seen(Some(FAULT_AROUND_CHANGED));
        assert_eq!(&changed[..4], &NOT_SEEN_FAULTS[..4]);
        assert!(changed[4].starts_with("first touches of pages the kernel's fault-around mapped") && changed[4].contains("changed during the capture") && changed[4].contains("at its start and at its end"), "{}", changed[4]);
    }

    #[test]
    fn the_fault_gap_is_a_duration_with_its_unit() {
        assert_eq!(parse_duration_ns("1ms"), Ok(1_000_000));
        assert_eq!(parse_duration_ns("500us"), Ok(500_000));
        assert_eq!(parse_duration_ns("2.5ms"), Ok(2_500_000));
        assert_eq!(parse_duration_ns("1s"), Ok(1_000_000_000));
        assert_eq!(parse_duration_ns("250ns"), Ok(250));
        assert_eq!(parse_duration_ns("0"), Ok(0));
        assert!(parse_duration_ns("5").unwrap_err().contains("with its unit"));
        assert!(parse_duration_ns("ms").is_err());
        assert!(parse_duration_ns("1m").is_err());
        assert!(parse_duration_ns("2h").is_err());
        assert!(parse_duration_ns("7200s").unwrap_err().contains("at most an hour"));
    }

    #[test]
    fn the_first_touch_check_maps_a_file_of_its_own_and_leaves_nothing() {
        let d = std::env::temp_dir().join(format!("aeiou-first-touch-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        // either answer is this host's; the check runs and leaves no file
        let seen = first_touch_faults(&d).unwrap();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        let around: Option<u64> = std::fs::read_to_string(FAULT_AROUND).ok().and_then(|v| v.trim().parse().ok());
        if let Some(a) = around {
            assert_eq!(seen, a <= crate::ebpf::page_size(), "fault_around_bytes {a}");
        }
        assert!(first_touch_faults(&d.join("missing")).unwrap_err().contains("O_TMPFILE"));
        assert_eq!(existing_dir(&d.join("a/b/c")), d);
        assert_eq!(existing_dir(Path::new("relative/none")), Path::new("/"));
        std::fs::remove_dir_all(&d).unwrap();
        // strace's source needs no such check
        let src = strace_source("t");
        let c = fault_around_check(&NodeInput { roots: &[], out: &d, cold: false, capture_id: None, source: &src, requests: None }, &d);
        assert!(c.ok && c.detail.contains("traces no faults"), "{c:?}");
    }

    #[test]
    fn the_strace_line_prints_no_argument_list_environment_or_bytes() {
        let l = strace_line();
        assert_eq!(&l[..3], ["strace", "-f", "--seccomp-bpf"]);
        // paths, and not -yy: it lists every socket of the host at each new connection
        assert!(l.contains(&"-y".to_string()) && !l.contains(&"-yy".to_string()), "{l:?}");
        // -v for whole arrays, but execve's lists as addresses and every string's bytes cut at 0
        for w in [["-v", "-e"], ["-e", "verbose=!execve,execveat"], ["-s", "0"], ["-e", TRACE_SET]] {
            assert!(l.windows(2).any(|p| p == w), "{w:?}: {l:?}");
        }
    }

    #[test]
    fn secret_values_on_a_command_line_are_redacted_and_their_places_listed() {
        let argv: Vec<String> = [
            "env", "AWS_SECRET_ACCESS_KEY=abc", "PATH=/bin", "train.py", "--password=hunter2", "--token", "t0k", "--Auth-Header", "-v", "--batch=8",
            "--data", "s3://user:pw@host/b", "DSN=postgres://u:p@db/x", "--session-id=1", "https://h/x?a=b", "--key-file", "/k",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (got, at) = scrub_argv(&argv);
        assert_eq!(
            got,
            [
                "env", "AWS_SECRET_ACCESS_KEY=<redacted>", "PATH=/bin", "train.py", "--password=<redacted>", "--token", "<redacted>", "--Auth-Header", "-v", "--batch=8",
                "--data", "s3://user:<redacted>@host/b", "DSN=postgres://u:<redacted>@db/x", "--session-id=<redacted>", "https://h/x?a=b", "--key-file", "<redacted>",
            ]
        );
        // an option's value is the next argument unless that is an option itself
        assert_eq!(at, [1, 4, 6, 11, 12, 13, 16]);
        // the program is never taken for an option, a URL's user alone is no secret
        // nor a script's text for a name
        let script = "echo \"$TOKEN\"; a=1";
        let (got, at) = scrub_argv(&["--token=x".into(), "http://user@h/".into(), "http://h:9000/b".into(), script.into(), "---key=x".into()]);
        assert_eq!((got.as_slice(), at.as_slice()), (["--token=x".to_string(), "http://user@h/".into(), "http://h:9000/b".into(), script.into(), "---key=x".into()].as_slice(), [].as_slice()));
        assert_eq!(scrub_url("http://a:b@h:9000/p"), "http://a:<redacted>@h:9000/p");
        assert_eq!(scrub_url("s3://bucket/pre"), "s3://bucket/pre");
        // a presigned URL, alone, as an option's value, and in a script's text; a header
        let signed = "https://b.example/k?partNumber=1&X-Amz-Credential=AKIA&X-Amz-Signature=beef";
        let clean = "https://b.example/k?partNumber=1&X-Amz-Credential=<redacted>&X-Amz-Signature=<redacted>";
        let argv = ["curl".to_string(), signed.into(), format!("--url={signed}"), format!("curl -o x '{signed}' && curl \"http://u:p@h/é?sig=z\""), "Authorization: Bearer t".into(), "Range: bytes=0-9".into()];
        let (got, at) = scrub_argv(&argv);
        assert_eq!(got, ["curl".to_string(), clean.into(), format!("--url={clean}"), format!("curl -o x '{clean}' && curl \"http://u:<redacted>@h/é?sig=<redacted>\""), "Authorization: <redacted>".into(), "Range: bytes=0-9".into()]);
        assert_eq!(at, [1, 2, 3, 4]);
        assert_eq!(scrub_url("http://u:p'w@h/"), "http://u:<redacted>@h/");
        // a header or a variable as an option's value, its name in the value (RC3)
        let argv = ["curl", "--header=Authorization: Bearer ZZ3", "--header=X-Api-Key:ZZ4", "-H", "Cookie: ZZ5", "--env=API_KEY=ZZ6", "--header=Range: bytes=0-9", "--time=12:30", "--mount=/a:/b"].map(String::from);
        let (got, at) = scrub_argv(&argv);
        assert_eq!(got, ["curl", "--header=Authorization: <redacted>", "--header=X-Api-Key:<redacted>", "-H", "Cookie: <redacted>", "--env=API_KEY=<redacted>", "--header=Range: bytes=0-9", "--time=12:30", "--mount=/a:/b"]);
        assert_eq!(at, [1, 2, 4, 5]);
    }

    /// The short names of a secret, as a name's last word: `pass` is not a word a name may hold
    /// (`--bypass`), so `--pass X` and `DB_PASS=X` were kept (RC5).
    #[test]
    fn a_secret_under_a_short_name_is_redacted() {
        for (argv, want) in [
            (vec!["--pass", "ZZ"], vec!["--pass", REDACTED]),
            (vec!["-pwd=ZZ"], vec!["-pwd=<redacted>"]),
            (vec!["DB_PASS=ZZ", "MYSQL_PWD=ZZ"], vec!["DB_PASS=<redacted>", "MYSQL_PWD=<redacted>"]),
            (vec!["--key.passphrase", "ZZ", "--sig", "ZZ"], vec!["--key.passphrase", REDACTED, "--sig", REDACTED]),
            (vec!["--hmac=ZZ", "--bearer", "ZZ"], vec!["--hmac=<redacted>", "--bearer", REDACTED]),
            // not one's: the shell's directory, a word that ends so, one further on
            (vec!["PWD=/data", "--bypass", "a", "--compass=n", "--pass-count=2"], vec!["PWD=/data", "--bypass", "a", "--compass=n", "--pass-count=2"]),
        ] {
            let of = |v: &[&str]| std::iter::once("x").chain(v.iter().copied()).map(String::from).collect::<Vec<_>>();
            assert_eq!(scrub_argv(&of(&argv)).0, of(&want));
        }
    }

    /// A secret inside an argument's text, a script's, a connection string's, a document's, and
    /// one under Hydra's `+`, were kept (RC6), where the guide says no file of a capture holds one.
    /// `ZZ` stands for a secret, and each must be gone, the names kept.
    #[test]
    fn a_secret_in_a_text_is_redacted() {
        let of = |a: &str| scrub_argv(&["x".to_string(), a.to_string()]).0.remove(1);
        for (a, want) in [
            // the shell's
            ("export WANDB_API_KEY=ZZ; true --token ZZ; HF_TOKEN=ZZ true", "export WANDB_API_KEY=R; true --token R; HF_TOKEN=R true"),
            ("cd /w && HF_TOKEN='ZZ ZZ' python t.py --password \"ZZ \\\" ZZ\" --lr 1", "cd /w && HF_TOKEN='R' python t.py --password \"R\" --lr 1"),
            ("x; KEY=a\"ZZ ZZ\"ZZ y; KEY=ZZ\\ ZZ z", "x; KEY=R y; KEY=R z"),
            ("x --token \\\n  ZZ \\\n  --epochs 3", "x --token \\\n  R \\\n  --epochs 3"),
            ("setenv API_KEY ZZ; run", "setenv API_KEY R; run"),
            ("export PATH=/bin; A_TOKEN+=ZZ; b", "export PATH=/bin; A_TOKEN+=R; b"),
            ("curl -H 'Authorization: Bearer ZZ' -H \"X-Api-Key: ZZ\" -H 'Cookie: a=\"ZZ\"; b=ZZ' h", "curl -H 'Authorization: R' -H \"X-Api-Key: R\" -H 'Cookie: R' h"),
            ("curl -o f 'https://h/x?sig=ZZ&a=1' && b --sig ZZ", "curl -o f 'https://h/x?sig=R&a=1' && b --sig R"),
            ("sh -c \"python -c \\\"login(token=\\\\\\\"ZZ\\\\\\\")\\\"\"", "sh -c \"python -c \\\"login(token=\\\\\\\"R\\\\\\\")\\\"\""),
            // a program's
            ("import os; os.environ[\"HF_TOKEN\"] = \"ZZ\"; os.environ.setdefault('S_KEY', 'ZZ'); f(token='ZZ', n=1)", "import os; os.environ[\"HF_TOKEN\"] = \"R\"; os.environ.setdefault('S_KEY', 'R'); f(token='R', n=1)"),
            ("run([\"a\", \"--token\", \"ZZ\", \"--n\", \"1\"])", "run([\"a\", \"--token\", \"R\", \"--n\", \"1\"])"),
            ("password = ZZ\nuser = me", "password = R\nuser = me"),
            // connection strings and documents
            ("host=h password=ZZ user=u", "host=h password=R user=u"),
            ("Protocol=https;AccountKey=ZZ==;", "Protocol=https;AccountKey=R;"),
            ("jdbc:db://h/d;password=ZZ", "jdbc:db://h/d;password=R"),
            ("{\"password\": \"ZZ\", \"token\":\"ZZ\", \"n\": 1}", "{\"password\": \"R\", \"token\":\"R\", \"n\": 1}"),
            ("{\"url\":\"http://h/x\",\"secret\":\"ZZ\"}", "{\"url\":\"http://h/x\",\"secret\":\"R\"}"),
            ("{password: ZZ, n: 1}", "{password: R, n: 1}"),
            ("--conf={\"a.secret\": \"ZZ\"}", "--conf={\"a.secret\": \"R\"}"),
            // lists, a command's output, a program's expression: to what closes it, or the end
            ("{\"api_keys\": [\"ZZ\", \"ZZ\"], \"n\": 1}", "{\"api_keys\": R, \"n\": 1}"),
            ("f(token=(\"ZZ\"), secrets=[\"ZZ\", \"ZZ\"], n=1)", "f(token=R, secrets=R, n=1)"),
            ("w; TOKEN=(ZZ ZZ) x; y", "w; TOKEN=R x; y"),
            ("export HF_TOKEN=$(echo ZZ); y", "export HF_TOKEN=R; y"),
            ("w; HF_TOKEN=\"$(printf \"%s\" \"ZZ ZZ\")\" y", "w; HF_TOKEN=\"R\" y"),
            ("w; KEY='a'\"ZZ ZZ\"ZZ y", "w; KEY='R y"),
            ("x; KEY=$(echo ZZ ZZ", "x; KEY=R"),
            ("token = os.environ.get('HF_TOKEN', 'ZZ'); y", "token = R; y"),
            ("h = {'Authorization': 'Bearer ' + 'ZZ', 'n': 1}", "h = {'Authorization': 'R', 'n': 1}"),
            // SQL's, and a list of variables'
            ("CREATE SECRET s (TYPE s3, KEY_ID 'ZZ', SECRET 'ZZ', REGION 'us'); SELECT 1", "CREATE SECRET s (TYPE s3, KEY_ID 'R', SECRET 'R', REGION 'us'); SELECT 1"),
            ("{\"env\":[{\"name\":\"HF_TOKEN\",\"value\":\"ZZ\"},{\"name\": \"A\", \"value\": \"b\"}]}", "{\"env\":[{\"name\":\"HF_TOKEN\",\"value\":\"R\"},{\"name\": \"A\", \"value\": \"b\"}]}"),
            ("{\"name\":\"HF_TOKEN\",\"type\":\"s\",\"value\":\"ZZ\"}", "{\"name\":\"HF_TOKEN\",\"type\":\"s\",\"value\":\"R\"}"),
            ("[{\"key\":\"HF_TOKEN\",\"value\":\"ZZ\"},{\"key\": \"ZZ\", \"n\": 1}]", "[{\"key\":\"HF_TOKEN\",\"value\":\"R\"},{\"key\": \"R\", \"n\": 1}]"),
            ("env:\n- name: HF_TOKEN\n  value: ZZ ZZ\n- name: A\n  value: b", "env:\n- name: HF_TOKEN\n  value: R\n- name: A\n  value: b"),
            ("a: 1\npassword: it's ZZ\nb: 2", "a: 1\npassword: R\nb: 2"),
            // Hydra's
            ("+wandb.api_key=ZZ", "+wandb.api_key=R"),
            ("++trainer.hf_token=ZZ", "++trainer.hf_token=R"),
            ("--creds=ZZ", "--creds=R"),
        ] {
            assert_eq!(of(a).replace(REDACTED, "R"), want, "{a}");
            assert!(!of(a).contains("ZZ"), "{}", of(a));
        }
        // no name of a secret, or nothing after it, and what is not ASCII whole
        for a in [
            "echo \"$TOKEN\"; a=1", "python train.py --data /mnt/tokens:/t --lr 3e-4 'é — ü'", "test -n \"$KEY\" && KEY= run", "http://token:9000/key/x", "---key=x", "a\\", "--token", "ls /d/key=3/x",
            "x --token --lr 1", "key\\é", "\"", "+", "x KEY=\"\"",
        ] {
            assert_eq!(of(a), a);
        }
        for a in ["x KEY=\\é b", "x token: \\é", "x KEY=é\\", "x KEY='é", "x \\\"KEY\\\": \\\"é"] {
            assert!(!of(a).contains('é'), "{}", of(a));
        }
        // whatever the text, it is read to its end
        let parts = ["KEY", "--token", "=", ":", " ", "\"", "'", "\\", "é", "://", "?", "&", ",", "]", "+", "\n", "x", "auth", "Bearer", "$(", "[", "}", "value:"];
        let mut x = 88172645463325252u64;
        for _ in 0..20_000 {
            let t: String = (0..12).map(|_| (x ^= x << 13, x ^= x >> 7, x ^= x << 17, parts[(x >> 16) as usize % parts.len()]).3).collect();
            of(&t);
        }
    }

    /// A process's name is bytes, any but a NUL: one that is not UTF-8 was no process at all to
    /// `/proc`'s readers here (RC5), so a signal never reached the command, and what a command
    /// left running was not seen.
    #[test]
    fn a_process_whose_name_is_not_utf8_is_seen() {
        use std::os::unix::{ffi::OsStrExt, process::CommandExt};
        let d = std::env::temp_dir().join(format!("aeiou-comm-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&d);
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join(std::ffi::OsStr::from_bytes(b"s\xffp"));
        std::os::unix::fs::symlink("/bin/sleep", &bin).unwrap();
        let mut c = std::process::Command::new(&bin).arg0("sleep").arg("60").spawn().unwrap();
        let (started, children) = (started_at(c.id() as u64), children_of(std::process::id() as i32));
        let named = std::fs::read(format!("/proc/{}/comm", c.id())).unwrap();
        c.kill().unwrap();
        c.wait().unwrap();
        assert_eq!(named, b"s\xffp\n");
        assert!(started.is_some() && children.contains(&(c.id() as i32)), "{started:?} {children:?}");
    }

    /// A wait on the other ranks goes on where the kernel refuses the thread that would end it at
    /// a signal (RC5: a panic, once this rank's capture was written). `RLIMIT_NPROC` binds no root.
    #[test]
    fn a_wait_goes_on_without_the_thread_the_kernel_refuses() {
        // SAFETY: no arguments, no side effects
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let mut had = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `had` outlives both calls; the limit is this test's process's, put back after
        let r = unsafe {
            assert_eq!(libc::getrlimit(libc::RLIMIT_NPROC, &mut had), 0);
            assert_eq!(libc::setrlimit(libc::RLIMIT_NPROC, &libc::rlimit { rlim_cur: 0, ..had }), 0);
            let r = std::panic::catch_unwind(|| waited(0, || Ok(7), |_| ()));
            assert_eq!(libc::setrlimit(libc::RLIMIT_NPROC, &had), 0);
            r
        };
        assert_eq!(r.expect("no panic").unwrap(), 7);
    }
}

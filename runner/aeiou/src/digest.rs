//! `aeiou-trace digest`: the structural summary of a trace that a fit is made from
//! (`PROJECT_BRIEF.md` item 47; `DESIGN_REVIEW.md` §3.86 for what it can and cannot decide, §3.87
//! for its design, §3.88 for its sites, verdicts, and questions, §3.89 for this port and the
//! version-2 document), with a verdict per site on what the trace decides and an `open` list of
//! what it does not, ranked by how far the candidates diverge at the scale the benchmark will run.
//!
//! The digest reads the calls `aeiou-trace export` writes (the exporter's event stream, so
//! descriptor tables, `clone`, `dup`, and positions are the one resolver's), or an exported trace
//! file, and reduces them to:
//!
//! - **path templates**: every run of digits in a path is a field (`train/{a:05}/sample_{b:09}.npz`),
//!   a run of 16 or more hex digits with a letter in it, or a dashed UUID, a hex field (`{a:x32}`), and so a
//!   directory named for the first digits of the hash below it (`{a:x2}/{b:x64}`); per template, how
//!   many values each field took and their range, the op mix, bytes, request sizes, and how each
//!   open moved through its file (`whole`, `sequential`, `positioned`). No raw path unless asked.
//! - **lanes and phases**: a lane is a traced task; a unit is the calls on one open from `open` to
//!   `close` (a path call, or an `io_submit`, is a unit of one op); a unit's motif is its op
//!   sequence with repeats collapsed (`read+`, `(lseek read)+`); a phase is a run of units of one
//!   motif on one template, with the repeat counts and the think time between units.
//! - **sites** of six kinds (`set`, `keyed`, `bulk_write`, `restore`, `within`, `metadata`), each with its
//!   verdicts, the facts a person can give about it at scale, and the bounds the trace sets on them;
//!   a `within` site over two files or more has a set's too (2027-01-01, RC12).
//! - **open**: every undecided verdict as a question in the application's terms, ranked.
//! - **metrics**: the `aeiou_metrics: 2` numbers over the same calls (`export::FileMetrics`).
//!
//! It streams: an open's ops are folded into its unit at its close and dropped; a site keeps one
//! record per open; paths are kept once per template; the offsets of one open are kept, as a count
//! per offset, only while that open could still be a template's one open or one reader (a
//! `within` site). The Python digest's tests are its specification (`tests/digest/`).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;
use std::rc::Rc;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::export::{self, FileMetrics, Opener, TRACE_FORMAT};
use crate::metrics::LogHist;
use crate::objectlog;
use crate::odds::{ln_fact, ln_touch_all, met_if_skewed, normal_below, p_agree, p_as_few, p_passes, p_shuffled, rate_of, top_if_even, top_if_skewed, MANY_PATHS};
use crate::strace;
use crate::trace::Line;

pub const FORMAT: u64 = 2;

/// A fast hash for the digest's maps (rustc's FxHash): every call looks something up.
#[derive(Default, Clone, Copy)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(v as u64);
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Fx>>;
type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<Fx>>;
const P_REFUTE: f64 = 0.05; // a candidate whose chance of producing the evidence is below this is refuted
const MAX_PERIOD: usize = 4; // the longest cycle of ops collapsed in a motif
const WITHIN_MIN_READS: u64 = 8;
/// A loader goes over its file a few times at most (`torch.load` two or three, `h5py` one), or once
/// a column and mostly forward (Parquet); `n` reads in no order go over it some n/3 times, back at
/// every second (RC11).
const SCAN_TIMES: f64 = 5.0;
/// The most separate ranges a path's written bytes are kept as (G19); past it, the path's
/// rewrites are judged by its opens, as before, and the digest says so.
const MAX_WRITTEN_RANGES: usize = 1 << 16;

/// The byte ranges a path has had written, joined where they touch: `start -> end`.
#[derive(Default)]
struct Written(BTreeMap<i64, i64>);

impl Written {
    /// The parts of `[start, end)` written before.
    fn held(&self, start: i64, end: i64) -> Vec<(i64, i64)> {
        let first = self.0.range(..=start).next_back().into_iter();
        first.chain(self.0.range(start.saturating_add(1)..end)).map(|(&s, &e)| (s.max(start), e.min(end))).filter(|(s, e)| s < e).collect()
    }

    /// `[start, end)` written: how many bytes of it had been written before.
    fn add(&mut self, start: i64, end: i64) -> i64 {
        let (mut lo, mut hi, mut again) = (start, end, 0);
        // the range at or before `start`, and every one beginning by `end` (touching joins)
        let first = self.0.range(..=start).next_back().map(|(&s, _)| s);
        let starts: Vec<i64> = first.into_iter().chain(self.0.range(start.saturating_add(1)..=end).map(|(&s, _)| s)).collect();
        for st in starts {
            let en = self.0[&st];
            if en < start {
                continue;
            }
            again += (en.min(end) - st.max(start)).max(0);
            lo = lo.min(st);
            hi = hi.max(en);
            self.0.remove(&st);
        }
        self.0.insert(lo, hi);
        again
    }
}
const SIMULTANEOUS: f64 = 0.25; // a save's lanes start together when their first opens fall within this share of its length
pub const UNKNOWN: &str = "unknown";

/// By how much bursts must be told from one another for whole seconds to tell them.
const WHOLE_MARGIN: i64 = 5_000_000_000;

/// What settles a verdict made of times, where the trace has none.
const NEEDS_TIMES: &str = "a trace with each call's time in microseconds (strace -ttt -T, as aeiou-trace capture takes it)";

/// Why a trace's times say nothing (RC8), from its header's notes, or None: it has none, or whole
/// seconds, which its stamps' own text tells (`WHOLE_SECONDS`), never how soon its calls came.
pub fn times_not_told(header: &Value) -> Option<String> {
    let n = |k: &str| header["notes"][k].as_u64().unwrap_or(0);
    let what = if n(export::WHOLE_SECONDS) > 0 {
        "the trace's times are whole seconds (strace -t)"
    } else if 2 * n(export::NO_TIMES) > header["lines"].as_u64().unwrap_or(0) {
        "the trace has no times"
    } else {
        return None;
    };
    Some(format!("{what}: orders are its lines', and what is made of times (a bulk write's saves, what it keeps of them, lags, lifetimes) is undecided or left out{}; -ttt settles it", if n(export::WHOLE_SECONDS) > 0 { ", but for saves and pauses many seconds long" } else { "" }))
}

fn ln_refute() -> f64 {
    (1.0 / P_REFUTE).ln()
}

/// The options a document is made with.
pub struct Opts {
    /// Passes over a set the open questions are projected over (`--epochs`).
    pub epochs: i64,
    /// The corpus a set's files were chosen among (`--candidates`).
    pub candidates: Option<i64>,
    /// Every raw path under its template (`--paths`).
    pub paths: bool,
}

// ---------------------------------------------------------------- formatting as the Python did

/// `format(x, ".Pg")`.
pub fn fmt_g(x: f64, p: usize) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return if x.is_nan() { "nan".into() } else if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let p = p.max(1);
    let e = format!("{:.*e}", p - 1, x);
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= p as i32 {
        format!("{}e{}{:02}", strip(m), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - exp) as usize, x))
    }
}

/// `format(x, ".P%")`.
pub(crate) fn pct(x: f64, p: usize) -> String {
    format!("{:.*}%", p, x * 100.0)
}

/// A float as the Python's `str` writes it: `0.05`, `1.0`.
fn py_float(x: f64) -> String {
    let s = format!("{x}");
    if s.contains('.') || s.contains('e') || !x.is_finite() { s } else { format!("{s}.0") }
}

/// A value as the Python's f-string writes it.
pub(crate) fn py(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) if n.is_f64() => py_float(n.as_f64().unwrap()),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{s}'"),
        other => py(other),
    }
}

pub fn bytes_text(n: i64) -> String {
    for (unit, div) in [("GiB", 1i64 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)] {
        if n >= div {
            return format!("{:.1} {unit}", n as f64 / div as f64);
        }
    }
    format!("{n} B")
}

pub fn ns_text(ns: f64) -> String {
    if ns >= 1e9 {
        format!("{:.2} s", ns / 1e9)
    } else if ns >= 1e6 {
        format!("{:.1} ms", ns / 1e6)
    } else if ns >= 1e3 {
        format!("{:.0} us", ns / 1e3)
    } else {
        format!("{ns:.0} ns")
    }
}

/// The lower bound of the bucket holding the median of a histogram as the document writes it.
fn p50(h: &Value) -> i64 {
    let half = h["n"].as_f64().unwrap_or(0.0) / 2.0;
    let mut acc = 0.0;
    for b in h["buckets"].as_array().into_iter().flatten() {
        acc += b[1].as_f64().unwrap_or(0.0);
        if acc >= half {
            return b[0].as_i64().unwrap_or(0);
        }
    }
    h["max"].as_i64().unwrap_or(0)
}

fn hist(h: &LogHist) -> Value {
    json!({"n": h.n, "mean": h.mean(), "max": h.max, "buckets": h.rows()})
}

fn add(h: &mut LogHist, v: i64) {
    h.add(v.max(0) as u64, 1);
}

// ---------------------------------------------------------------- templates

/// One varying run in a template: its kind, the widths and values it took.
struct Field {
    hex: bool,
    /// A temporary name's random part (`tmp_key`), of any letters.
    text: bool,
    widths: BTreeSet<usize>,
    values: HashSet<String>,
    lo: Option<u64>,
    hi: Option<u64>,
}

impl Field {
    fn new(hex: bool, text: bool) -> Field {
        Field { hex: hex || text, text, widths: BTreeSet::new(), values: HashSet::default(), lo: None, hi: None }
    }

    fn add(&mut self, text: &str) {
        self.widths.insert(text.len());
        if !self.values.contains(text) {
            self.values.insert(text.to_string());
        }
        if !self.hex {
            if let Ok(v) = text.parse::<u64>() {
                self.lo = Some(self.lo.map_or(v, |l| l.min(v)));
                self.hi = Some(self.hi.map_or(v, |h| h.max(v)));
            }
        }
    }

    fn width(&self) -> Option<usize> {
        match (self.widths.len(), self.widths.iter().next()) {
            (1, Some(&w)) if w > 1 => Some(w),
            _ => None,
        }
    }

    fn placeholder(&self, i: usize) -> String {
        let n = field_name(i);
        match (self.hex, self.width()) {
            (true, Some(w)) if self.text => format!("{{{n}:s{w}}}"),
            (true, Some(w)) => format!("{{{n}:x{w}}}"),
            (true, None) => format!("{{{n}:x}}"),
            (false, Some(w)) => format!("{{{n}:0{w}}}"),
            (false, None) => format!("{{{n}}}"),
        }
    }

    fn out(&self, i: usize) -> Map<String, Value> {
        let mut d = Map::new();
        d.insert("name".into(), json!(field_name(i)));
        d.insert("kind".into(), json!(if self.text { "text" } else if self.hex { "hex" } else { "int" }));
        d.insert("width".into(), json!(self.width()));
        d.insert("values".into(), json!(self.values.len()));
        if !self.hex {
            d.insert("min".into(), json!(self.lo));
            d.insert("max".into(), json!(self.hi));
        }
        d
    }
}

fn field_name(i: usize) -> String {
    if i < 26 { ((b'a' + i as u8) as char).to_string() } else { format!("f{i}") }
}

const MARK: char = '\0';
/// The mark of a temporary name's field (`split_tmp`), which no number's is: two of `MARK`, as no two
/// fields of `split` meet. A name with a number there has another key.
const TEXT_MARK: &str = "\0\0";

/// The length of a UUID as text, `8-4-4-4-12` hex digits.
const UUID: usize = 36;

fn is_uuid(b: &[u8]) -> bool {
    b.len() >= UUID && b[..UUID].iter().enumerate().all(|(i, c)| if matches!(i, 8 | 13 | 18 | 23) { *c == b'-' } else { c.is_ascii_hexdigit() })
}

/// The template key of a path (fields marked) and its field values with their kinds (hex or
/// not): a UUID with its dashes, in either case; a run of 16 or more hex digits, of one case (an
/// uppercase one beside no other hex digit); else a run of digits
/// (`[0-9a-f]{16,}|[0-9A-F]{16,}|[0-9]+`).
pub fn split(path: &str) -> (String, Vec<(bool, &str)>) {
    let b = path.as_bytes();
    let hexd = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
    let (mut key, mut fields, mut i, mut from) = (String::with_capacity(path.len()), Vec::new(), 0, 0);
    while i < b.len() {
        let run = |is: &dyn Fn(u8) -> bool| i + b[i..].iter().take_while(|&&c| is(c)).count();
        let j = run(&hexd);
        // a UUID or an uppercase run is whole: no hex digit of either case before it or after
        let whole = |end: usize| (i == 0 || !b[i - 1].is_ascii_hexdigit()) && b.get(end).is_none_or(|c| !c.is_ascii_hexdigit());
        let up = run(&|c: u8| c.is_ascii_digit() || (b'A'..=b'F').contains(&c));
        let uuid = is_uuid(&b[i..]) && whole(i + UUID);
        let end = if uuid {
            i + UUID
        } else if up - i >= 16 && up > j && whole(up) {
            up
        } else if j - i >= 16 {
            j
        } else if b[i].is_ascii_digit() {
            let mut k = i;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            k
        } else {
            i += 1;
            continue;
        };
        let text = &path[i..end];
        key.push_str(&path[from..i]);
        key.push(MARK);
        fields.push((uuid || text.len() >= 16 && !text.bytes().all(|c| c.is_ascii_digit()), text));
        i = end;
        from = end;
    }
    key.push_str(&path[from..]);
    (key, fields)
}

/// The random part of a name Python's `tempfile` makes: eight of these after `tmp`.
const TMP: usize = 8;

fn is_tmp(c: u8) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_'
}

/// Whether `comp` is a name Rust's `tempfile` makes, safetensors' among them: `.tmp` and six
/// letters or digits (RC7).
fn is_rust_tmp(comp: &str) -> bool {
    comp.len() == 10 && comp.strip_prefix(".tmp").is_some_and(|r| r.bytes().all(|c| c.is_ascii_alphanumeric()))
}

/// Whether such a name in `path` may be a word (`.tmpfolder`, `.tmpImages`): two of these confirm nothing.
fn may_be_word(path: &str) -> bool {
    path.split('/').any(|c| is_rust_tmp(c) && c.as_bytes()[4].is_ascii_alphabetic() && c.bytes().skip(5).all(|c| c.is_ascii_lowercase()))
}

/// `path` split as `split` splits it, but with each of `marks`, `(from, to, text)` in order and
/// apart, a field of its own: a temporary name's of any letters (`text`), or a hash directory's.
fn split_at<'p>(path: &'p str, marks: &[(usize, usize, bool)]) -> (String, Vec<(bool, &'p str)>, Vec<bool>) {
    let (mut key, mut fields) = split(&path[..marks.first().map_or(path.len(), |m| m.0)]);
    let mut text = vec![false; fields.len()];
    for (i, &(from, to, any)) in marks.iter().enumerate() {
        key.push_str(TEXT_MARK);
        fields.push((true, &path[from..to]));
        text.push(any);
        let (k, f) = split(&path[to..marks.get(i + 1).map_or(path.len(), |m| m.0)]);
        key.push_str(&k);
        fields.extend(f);
        text.resize(fields.len(), false);
    }
    (key, fields, text)
}

/// The marks of the temporary names in `path`: the eight characters after `tmp` in each component
/// that is `tmp`, them, and a suffix from a `.` or nothing, and the six after `.tmp` in each that
/// `is_rust_tmp`.
fn tmp_marks(path: &str) -> Vec<(usize, usize, bool)> {
    let (b, mut at, mut out) = (path.as_bytes(), 0, Vec::new());
    for comp in path.split('/') {
        let rust = is_rust_tmp(comp);
        let (t, end) = if rust { (at + 4, at + 10) } else { (at + 3, at + 3 + TMP) };
        at += comp.len() + 1;
        if rust || comp.starts_with("tmp") && comp.len() >= 3 + TMP && b[t..end].iter().all(|&c| is_tmp(c)) && b.get(end).is_none_or(|c| matches!(c, b'.' | b'/')) {
            out.push((t, end, true));
        }
    }
    out
}

/// The hash directories of a trace: under which path (its key, `split`'s), and how many digits
/// each level's name has (`FansSeen`).
pub(crate) type Fans = std::collections::HashMap<String, Vec<usize>>;

/// The marks of the hash directories in `path`.
fn fan_marks(path: &str, fans: &Fans) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    if fans.is_empty() {
        return out;
    }
    let comps = components(path);
    let mut i = 0;
    while i < comps.len() {
        let widths = if is_short_hex(&path[comps[i].0..comps[i].1]) { fans.get(&split(&path[..comps[i].0]).0) } else { None };
        let n = widths.map_or(0, |w| w.iter().zip(&comps[i..]).take_while(|(w, (a, z))| z - a == **w && is_short_hex(&path[*a..*z])).count());
        out.extend(comps[i..i + n].iter().map(|&(a, z)| (a, z, false)));
        i += n.max(1);
    }
    out
}

/// Where each component of `path` begins and ends.
fn components(path: &str) -> Vec<(usize, usize)> {
    let mut at = 0;
    path.split('/').map(|c| {
        let a = at;
        at += c.len() + 1;
        (a, a + c.len())
    }).collect()
}

/// Two to four hex digits of one case: what a hash directory's name is, and `be`, `ad`, `cafe`.
fn is_short_hex(c: &str) -> bool {
    let b = c.as_bytes();
    (2..=4).contains(&b.len()) && (b.iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) || b.iter().all(|c| matches!(c, b'0'..=b'9' | b'A'..=b'F')))
}

/// `split`, the hash directories fields too.
fn split_fans<'p>(path: &'p str, fans: &Fans) -> (String, Vec<(bool, &'p str)>) {
    let (key, fields, _) = split_at(path, &fan_marks(path, fans));
    (key, fields)
}

/// `split_fans`, the temporary names' random parts fields too, and which those are. `None` where
/// there is none.
fn split_tmp<'p>(path: &'p str, fans: &Fans) -> Option<(String, Vec<(bool, &'p str)>, Vec<bool>)> {
    let mut marks = tmp_marks(path);
    if marks.is_empty() {
        return None;
    }
    marks.extend(fan_marks(path, fans));
    marks.sort_unstable();
    Some(split_at(path, &marks))
}

/// What the paths of a trace, all read before the digest reads its calls, say of directories named
/// for the first digits of the hash of what is in them (RC7): `3f/3f9a...`, the hash whole below
/// them, or git's `3f/9a...`, two digits and the other 38 of a SHA-1. Nothing else a path holds shows
/// it: numbered and dated directories hold UUIDs and MD5s as well.
#[derive(Default)]
pub(crate) struct FansSeen(HashMap<String, FanSeen>);

/// Those under one path.
#[derive(Default)]
struct FanSeen {
    widths: Vec<usize>,
    first: String,
    /// A second directory was seen, as one alone shows nothing.
    second: bool,
    /// One's name held a letter: where all are digits they are numbers.
    letter: bool,
    /// The paths whose directories are their hash's, and the others there with a hash below a
    /// directory of such a name: in a directory named for anything else, `be`, one hash in 256
    /// begins with its digits.
    shown: u64,
    others: u64,
}

impl FansSeen {
    pub(crate) fn see(&mut self, path: &str) {
        let comps = components(path);
        let short = |i: usize| comps.get(i).is_some_and(|&(a, z)| is_short_hex(&path[a..z]));
        if !(0..comps.len()).any(short) {
            return;
        }
        let hashes: Vec<(usize, &str)> = split(path).1.into_iter().filter(|(hex, _)| *hex).map(|(_, h)| (h.as_ptr() as usize - path.as_ptr() as usize, h)).collect();
        let Some(&(last, _)) = hashes.last() else { return };
        let mut i = 0;
        while i < comps.len() && comps[i].0 < last {
            if !short(i) {
                i += 1;
                continue;
            }
            let shown = (1..=4).take_while(|n| short(i + n - 1)).filter(|n| {
                let digits: String = comps[i..i + n].iter().map(|&(a, z)| &path[a..z]).collect();
                let end = comps[i + n - 1].1;
                hashes.iter().any(|&(at, h)| at > end && (h.starts_with(&digits) || at == end + 1 && *n == 1 && (digits.len(), h.len()) == (2, 38) && path.as_bytes().get(at + h.len()).is_none_or(|c| matches!(c, b'.' | b'/'))))
            }).last();
            let widths: Vec<usize> = comps[i..i + shown.unwrap_or(0)].iter().map(|(a, z)| z - a).collect();
            let fan = self.0.entry(split(&path[..comps[i].0]).0).or_default();
            if fan.widths.is_empty() {
                fan.widths.clone_from(&widths);
            }
            if !widths.is_empty() && fan.widths == widths {
                let name = &path[comps[i].0..comps[i + widths.len() - 1].1];
                if fan.first.is_empty() {
                    fan.first = name.to_string();
                }
                fan.second |= fan.first != name;
                fan.letter |= name.bytes().any(|c| c.is_ascii_alphabetic());
                fan.shown += 1;
            } else {
                fan.others += 1;
            }
            i += widths.len().max(1);
        }
    }

    pub(crate) fn fans(self) -> Fans {
        self.0.into_iter().filter(|(_, f)| f.second && f.letter && f.shown * 8 >= f.others).map(|(k, f)| (k, f.widths)).collect()
    }
}

/// One open of a template, as a site judges it.
#[derive(Default)]
struct Touch {
    t: i64,
    path: u32,
    lane: i64,
    /// The process its lane is of, and its end (`Digester::process`).
    process: (i64, i64),
    first: i64,
    last: i64,
    bytes: [i64; 2],
    /// When its first read and its first write that moved bytes began.
    began: [i64; 2],
    /// Fsynced, by itself or by another open of the file after it wrote.
    synced: bool,
    /// Opened to make its file (`CREAT`) or to empty it (`TRUNC`).
    makes: bool,
    span: i64,
    ndata: u64,
    positioned: bool,
    closed: bool,
    /// It wrote a byte of its path another open had written.
    rewrote: bool,
    /// It wrote again, of its own bytes, half or more of them (RC9).
    perhaps: bool,
    /// Some of its reads were mapped ranges, whose bytes touched the trace does not show (RC9).
    mapped: bool,
    /// Where its data began in the file (RC10).
    began_at: BeganAt,
    /// How it moved through its file, where it moved at `WITHIN_MIN_READS` positions or more:
    /// a few numbers, made when it ended (G20, 2026-12-17; before, the offsets themselves, kept
    /// only while it could be the template's one open or one reader).
    within: Option<Box<Within>>,
}

/// Where an open's data began, its runs joined where they touch: the offsets by their hash, the last, the
/// power of two they are all multiples of (as a mask, 0 where the one offset is 0), and the
/// shortest run that begins past the file's first byte.
#[derive(Default, Clone, Copy)]
struct BeganAt {
    offsets: u64,
    last: i64,
    bits: u64,
    shortest: i64,
}

impl BeganAt {
    fn of(runs: &[(i64, i64)]) -> BeganAt {
        let mut runs = runs.to_vec();
        runs.sort_unstable();
        let mut joined: Vec<(i64, i64)> = vec![];
        for (from, to) in runs {
            match joined.last_mut() {
                Some(l) if from <= l.1 => l.1 = l.1.max(to),
                _ => joined.push((from, to)),
            }
        }
        let mut h = Fx::default();
        joined.iter().for_each(|r| h.write_u64(r.0 as u64));
        let past = || joined.iter().filter(|r| r.0 > 0);
        BeganAt { offsets: h.finish(), last: joined.last().map_or(0, |r| r.0), bits: past().fold(0, |b, r| b | r.0 as u64), shortest: past().map(|r| r.1 - r.0).min().unwrap_or(i64::MAX) }
    }
}

/// One open's moves through its file, summed for a `within` site.
#[derive(Default)]
struct Within {
    n: u64,
    distinct: u64,
    /// The moves at the commonest tenth of its offsets, and how many offsets that is.
    top: u64,
    tenth: u64,
    /// The bytes those moves moved, and all did (RC13): of the offsets moved at as often as the last
    /// of that tenth, their part of what those moved.
    weight: (f64, f64),
    /// The mean and the variance of those moves under a uniform spread over its offsets.
    even: (f64, f64),
    /// Of the offsets of its span, at the spacing they have, the mean and the variance of how
    /// many a skewed spread would have met.
    met: (f64, f64),
    span: i64,
    /// It went over its file a few times at most, or forward at two jumps in three or more.
    onward: bool,
    /// It read in no order past doubt: over its file four times as often as that, and back at two
    /// jumps in five or more.
    strewn: bool,
    runs: LogHist,
    /// Where all its reads began, whatever their order, and the last (RC12): `BeganAt` is of an
    /// open's first few runs, which Arrow's threads read in another order at each open.
    places: (u64, i64),
}

impl Within {
    fn of(data: &Data) -> Within {
        let (n, d) = (data.n, data.counts.len() as u64);
        let mut counts: Vec<u64> = data.counts.values().map(|c| c.0).collect();
        let top = 1.max((counts.len() as f64 / 10.0).ceil() as usize);
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let least = counts.get(top - 1).copied().unwrap_or(0);
        let of_those = |f: &dyn Fn(u64) -> bool| data.counts.values().filter(|c| f(c.0)).fold((0, 0), |(k, b), c| (k + 1, b + c.1));
        let (more, alike) = (of_those(&|c| c > least), of_those(&|c| c == least));
        let part = (top as i64 - more.0) as f64 / alike.0.max(1) as f64;
        let weight = (more.1 as f64 + part * alike.1 as f64, data.moved as f64);
        let first = data.counts.keys().min().copied().unwrap_or(0);
        let (last, apart) = data.counts.keys().fold((first, 0), |(m, g), &o| (m.max(o), gcd(g, (o - first).unsigned_abs())));
        let of = (last - first).unsigned_abs() as f64 / apart.max(1) as f64 + 1.0;
        let times = data.travel / data.span.unwrap_or(0).max(1) as f64;
        let onward = times <= SCAN_TIMES || 3 * data.back < data.runs;
        let mut at: Vec<i64> = data.counts.keys().copied().collect();
        at.sort_unstable();
        let mut h = Fx::default();
        at.iter().for_each(|&o| h.write_u64(o as u64));
        let strewn = times > 4.0 * SCAN_TIMES && 5 * data.back >= 2 * data.runs;
        Within { n, distinct: d, top: counts.iter().take(top).sum(), tenth: top as u64, weight, even: top_if_even(n, d, top as u64), met: met_if_skewed(n, of), span: data.span.unwrap_or(0), onward, strewn, runs: data.run_hist.clone(), places: (h.finish(), last) }
    }

    /// Of an open that moved `bytes` of a file of `size`: it was read whole, three quarters of it, and
    /// it came back to an offset three times at most (a zip's directory, `torch.load`) or at under
    /// a quarter of its reads (DCP, at a sixth), as no search does (RC9).
    fn whole(&self, bytes: i64, size: i64) -> bool {
        4 * bytes >= 3 * size && self.few_again()
    }

    /// It came back to an offset three times at most, or at under a quarter of its reads.
    fn few_again(&self) -> bool {
        self.n - self.distinct <= 3 || 4 * (self.n - self.distinct) < self.n
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct Template {
    id: usize,
    key: String,
    kinds: Vec<bool>,
    /// The fields that are a temporary name's (`split_tmp`): its paths split so. Empty where
    /// there is none.
    text: Vec<bool>,
    /// The trace's hash directories (`Digester::fans`).
    fans: Rc<Fans>,
    index: HashMap<String, u32>,
    paths: Vec<String>,
    opens: u64,
    ops: Vec<(String, u64)>,
    bytes: [i64; 2],
    /// Of its reads, the mapped ranges: how many, and their bytes.
    mapped: [i64; 2],
    size: [LogHist; 2],
    offsets: BTreeMap<&'static str, u64>,
    runs: LogHist,
    touches: Vec<Touch>,
    removes: Vec<(i64, u32)>,
    /// Its files removed, or replaced, under a name a rename gave them (`Digester::wrote`): when,
    /// and the open that wrote each.
    gone: Vec<(i64, usize)>,
    /// Its written files renamed over a file the trace had written or sized: the path here, and the
    /// name it took, by template and path id.
    over: Vec<(u32, (usize, u32))>,
    /// Its paths a rename gave their files: each file's template before, and whether the trace wrote it.
    from: HashMap<u32, (usize, bool)>,
    space: Space,
    /// Each lane's op kinds on its paths: (lane, name, count, first, last), for a `metadata`
    /// site's life (G21), each time with its call's place among the template's: calls begun at one
    /// time are in the trace's order (RC8).
    life: Vec<(i64, String, u64, (i64, u64), (i64, u64))>,
    called: u64,
    /// Where in it a lane's op kind (its place in `ops`) is.
    life_at: HashMap<(i64, usize), usize>,
    /// Each path's first call: (when, lane), by path id.
    born: Vec<(i64, i64)>,
    /// Every path's written bytes over the trace (G19, 2026-12-17): kept across a truncate and
    /// an unlink, so a name written again from the start is written again; moved by a rename.
    written: HashMap<u32, Written>,
    /// Paths whose written bytes broke into more than `MAX_WRITTEN_RANGES` ranges.
    untracked: HashSet<u32>,
    /// `Digester::untimed`.
    untimed: bool,
    /// Its calls' seconds are told.
    seconds: bool,
}

/// What a template's calls did to the space its files hold (`DESIGN_REVIEW.md` §3.92): a
/// truncate, by an open's `TRUNC` or a call, is the filesystem's work of taking a file's extents
/// apart and reclaiming their space, deferred and finished soon after, and an open that truncates
/// reads nothing where one that does not may read the whole file. Paths are counted once each.
#[derive(Default)]
struct Space {
    /// Opens with `TRUNC` that succeeded; of them, on a path an earlier open had written (data
    /// discarded) and on a path the trace had not touched before (what it held is not known).
    trunc_opens: u64,
    trunc_written: u64,
    trunc_unseen: u64,
    truncate: u64,
    ftruncate: u64,
    /// `truncate` and `ftruncate` to length 0.
    to_zero: u64,
    /// `fallocate` by mode (`KEEP_SIZE|PUNCH_HOLE`); mode 0 is `allocate`.
    fallocate: BTreeMap<String, u64>,
    /// The bytes of the ranges `PUNCH_HOLE` freed and `COLLAPSE_RANGE` removed.
    freed_ranges: i64,
    /// Paths an open has written, and has not unlinked or truncated to 0 since.
    written: HashSet<u32>,
    /// The bytes truncates discarded from files whose size the trace shows, and the truncates of
    /// one it does not: a size is known once a truncate set it (an open with `TRUNC`, a
    /// `truncate`, an `ftruncate`), and moved by every write and allocation after it, never
    /// guessed for a file the trace found already there.
    truncated_bytes: i64,
    unknown_size: u64,
    size: HashMap<u32, i64>,
}

impl Space {
    /// Path `p` truncated to `len`: what it discarded, when its size was known.
    fn truncated(&mut self, p: u32, len: i64) {
        match self.size.insert(p, len) {
            Some(was) => self.truncated_bytes += (was - len).max(0),
            None => self.unknown_size += 1,
        }
    }

    /// A write to path `p` that ended at `end`.
    fn wrote(&mut self, p: u32, end: i64) {
        if let Some(s) = self.size.get_mut(&p) {
            *s = (*s).max(end);
        }
    }

    /// A `truncate`, `ftruncate`, or `fallocate` that succeeded, on path `p` of the template.
    fn changed(&mut self, op: &str, p: u32, e: &Ev) {
        let len = e.len.unwrap_or(0);
        match op {
            "truncate" | "ftruncate" => {
                if op == "truncate" {
                    self.truncate += 1;
                } else {
                    self.ftruncate += 1;
                }
                if len == 0 {
                    self.to_zero += 1;
                    self.written.remove(&p);
                }
                self.truncated(p, len);
            }
            "fallocate" => {
                let mode: Vec<&str> = e.mode.as_ref().and_then(Value::as_array).map(|m| m.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if mode.iter().any(|f| *f == "PUNCH_HOLE" || *f == "COLLAPSE_RANGE") {
                    self.freed_ranges += len.max(0);
                }
                let has = |f: &str| mode.contains(&f);
                let end = e.offset.unwrap_or(0) + len;
                if let Some(s) = self.size.get_mut(&p) {
                    // the size a mode leaves (`ast::FallocFlag`): extended by an allocation or a
                    // zeroed range without KEEP_SIZE, moved by a range collapsed or inserted
                    if has("COLLAPSE_RANGE") {
                        *s = (*s - len).max(0);
                    } else if has("INSERT_RANGE") {
                        *s += len;
                    } else if !has("KEEP_SIZE") && !has("PUNCH_HOLE") && !has("UNSHARE_RANGE") {
                        *s = (*s).max(end);
                    }
                }
                let key = if mode.is_empty() { "allocate".to_string() } else { mode.join("|") };
                *self.fallocate.entry(key).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    fn any(&self) -> bool {
        self.trunc_opens + self.truncate + self.ftruncate > 0 || !self.fallocate.is_empty()
    }

    fn out(&self) -> Value {
        json!({
            "truncating_opens": self.trunc_opens,
            "truncating_opens_of_written": self.trunc_written,
            "truncating_opens_of_unseen": self.trunc_unseen,
            "truncate": self.truncate,
            "ftruncate": self.ftruncate,
            "to_zero": self.to_zero,
            "fallocate": self.fallocate.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<Map<_, _>>(),
            "freed_ranges_bytes": self.freed_ranges,
            "truncated_bytes": self.truncated_bytes,
            "truncates_of_unknown_size": self.unknown_size,
        })
    }
}

impl Template {
    fn count(&mut self, op: &str, t: i64, lane: i64) {
        let k = match self.ops.iter().position(|(k, _)| k == op) {
            Some(k) => k,
            None => {
                self.ops.push((op.to_string(), 0));
                self.ops.len() - 1
            }
        };
        self.ops[k].1 += 1;
        #[cfg(test)]
        tests::LOOKED.with(|c| c.set(c.get() + 1));
        self.called += 1;
        let (next, t) = (self.life.len(), (t, self.called));
        let at = *self.life_at.entry((lane, k)).or_insert(next);
        if at == next {
            self.life.push((lane, op.to_string(), 1, t, t));
        } else {
            let (_, _, n, _, last) = &mut self.life[at];
            *n += 1;
            *last = (*last).max(t);
        }
    }

    fn name(&self) -> String {
        let fields = self.fields_over(0..self.paths.len() as u32);
        let mut out = String::new();
        for (i, part) in self.key.replace(TEXT_MARK, "\0").split(MARK).enumerate() {
            if i > 0 {
                out.push_str(&fields[i - 1].placeholder(i - 1));
            }
            out.push_str(part);
        }
        out
    }

    fn fields_over(&self, paths: impl IntoIterator<Item = u32>) -> Vec<Field> {
        let mut fields: Vec<Field> = self.kinds.iter().enumerate().map(|(i, &h)| Field::new(h, self.text.get(i) == Some(&true))).collect();
        for p in paths {
            let path = &self.paths[p as usize];
            let values = if self.text.is_empty() { split_fans(path, &self.fans).1 } else { split_tmp(path, &self.fans).expect("a path of this template").1 };
            for (f, (_, text)) in fields.iter_mut().zip(values) {
                f.add(text);
            }
        }
        fields
    }

    fn out(&self, raw: bool, name: &str) -> Value {
        let fields = self.fields_over(0..self.paths.len() as u32);
        let mut ops = self.ops.clone();
        ops.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let mut d = json!({
            "id": self.id,
            "template": name,
            "paths": self.paths.len(),
            "fields": fields.iter().enumerate().map(|(i, f)| Value::Object(f.out(i))).collect::<Vec<_>>(),
            "opens": self.opens,
            "ops": ops.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<Map<_, _>>(),
            "bytes_read": self.bytes[0],
            "bytes_written": self.bytes[1],
            "read_size": hist(&self.size[0]),
            "write_size": hist(&self.size[1]),
            "offsets": self.offsets.iter().map(|(k, n)| (k.to_string(), json!(n))).collect::<Map<_, _>>(),
            "runs_per_open": hist(&self.runs),
        });
        if self.mapped[0] > 0 {
            d["mapped"] = json!({"ranges": self.mapped[0], "bytes": self.mapped[1]});
        }
        if self.space.any() {
            d["space"] = self.space.out();
        }
        if raw {
            let mut p = self.paths.clone();
            p.sort();
            d["raw_paths"] = json!(p);
        }
        d
    }
}

// ---------------------------------------------------------------- units, motifs, phases

/// The op sequence as groups: the shortest cycle of up to `MAX_PERIOD` ops that repeats at a
/// position is one group with its count; anything else a group of one.
pub fn compress<T: PartialEq + Clone>(ops: &[T]) -> Vec<(Vec<T>, u64)> {
    let (mut out, mut i, n) = (Vec::new(), 0, ops.len());
    while i < n {
        let mut hit = None;
        for l in 1..=MAX_PERIOD {
            if i + 2 * l > n {
                break;
            }
            let unit = &ops[i..i + l];
            let mut r = 1;
            while i + (r + 1) * l <= n && &ops[i + r * l..i + (r + 1) * l] == unit {
                r += 1;
            }
            if r >= 2 {
                hit = Some((l, r));
                break;
            }
        }
        match hit {
            Some((l, r)) => {
                out.push((ops[i..i + l].to_vec(), r as u64));
                i += l * r;
            }
            None => {
                out.push((vec![ops[i].clone()], 1));
                i += 1;
            }
        }
    }
    out
}

fn plus(group: &str) -> String {
    if group.contains(' ') { format!("({group})+") } else { format!("{group}+") }
}

/// How an open moved through its file, kept as its data arrives.
#[derive(Default, Clone)]
struct Data {
    n: u64,
    first_off: i64,
    end: Option<i64>,
    runs: u64,
    cur: u64,
    run_hist: LogHist,
    /// At each offset its moves, and the bytes they moved.
    counts: HashMap<i64, (u64, i64)>,
    span: Option<i64>,
    /// Its first runs that moved bytes, start and end: all of them, in an open that is no
    /// `within` site's.
    ranges: Vec<(i64, i64)>,
    /// The bytes moved so far, and how far apart the offsets of its moves lie, one to the next,
    /// summed: of the moves of half the mean of those before or more, so a format's headers, read
    /// between its data, count for nothing (RC11).
    moved: i64,
    at: i64,
    travel: f64,
    /// Its runs that began before the end of the one before.
    back: u64,
}

impl Data {
    fn add(&mut self, off: i64, moved: i64) {
        if self.n == 0 {
            self.first_off = off;
        }
        self.n += 1;
        if self.end == Some(off) {
            self.cur += 1;
        } else {
            if self.cur > 0 {
                self.run_hist.add(self.cur, 1);
            }
            self.back += self.end.is_some_and(|e| off < e) as u64;
            self.cur = 1;
            self.runs += 1;
        }
        let n = self.ranges.len() as u64;
        match self.ranges.last_mut() {
            Some(r) if r.1 == off => r.1 += moved,
            _ if moved > 0 && n < WITHIN_MIN_READS => self.ranges.push((off, off + moved)),
            _ => {}
        }
        self.moved += moved;
        if 2.0 * moved as f64 * self.n as f64 >= self.moved as f64 {
            self.travel += (off - self.at).abs() as f64;
            self.at = off;
        }
        self.end = Some(off + moved);
        self.span = Some(self.span.map_or(off + moved, |s| s.max(off + moved)));
        let c = self.counts.entry(off).or_insert((0, 0));
        *c = (c.0 + 1, c.1 + moved);
    }

    /// The class and the number of sequential runs.
    fn class(&self) -> (&'static str, u64) {
        if self.n == 0 {
            ("none", 0)
        } else if self.runs > 1 {
            ("positioned", self.runs)
        } else if self.first_off == 0 {
            ("whole", 1)
        } else {
            ("sequential", 1)
        }
    }

    fn finish(&mut self) {
        if self.cur > 0 {
            self.run_hist.add(self.cur, 1);
            self.cur = 0;
        }
    }
}

struct Open {
    lane: i64,
    slot: u64,
    tpl: usize,
    touch: usize,
    path: u32,
    ops: Vec<u16>,
    first: i64,
    last: i64,
    bytes: [i64; 2],
    began: [i64; 2],
    synced: bool,
    pos: i64,
    data: Data,
    /// Opened `O_APPEND`: a write with no offset goes after the file's end, never over a byte.
    append: bool,
    rewrote: bool,
    /// What it wrote, and which of it it wrote again: a header filled in before the close, or a
    /// save over the one before (RC9).
    own: Written,
    twice: Written,
    mapped: bool,
    /// Closed by a line, and named by later ones (`Digester::late`).
    closed: bool,
}

impl Open {
    fn op(&mut self, id: u16, t: i64, dur: i64) {
        self.ops.push(id);
        self.last = self.last.max(t + dur);
    }
}

/// A unit folded: its motif's groups (by id), for the phases.
struct Unit {
    first: i64,
    last: i64,
    template: i64,
    key: u32,
    groups: Vec<(u32, u64)>,
    ops: u64,
    bytes: [i64; 2],
}

/// Units of one motif on one template, one after another in a lane: a phase as it grows.
struct Run {
    key: u32,
    template: i64,
    units: u64,
    ops: u64,
    bytes: [i64; 2],
    /// Per group that repeats, by id, how often.
    repeats: BTreeMap<u32, LogHist>,
    think: LogHist,
    first: i64,
    last: i64,
    /// The first unit's start, and the latest start.
    begun: i64,
    newest: i64,
    groups: Vec<(u32, u64)>,
    rich: i64,
}

impl Run {
    fn new(u: &Unit) -> Run {
        Run { key: u.key, template: u.template, units: 0, ops: 0, bytes: [0, 0], repeats: BTreeMap::new(), think: LogHist::default(), first: u.first, last: i64::MIN, begun: u.first, newest: u.first, groups: vec![], rich: -1 }
    }

    fn add(&mut self, u: Unit) {
        self.units += 1;
        self.ops += u.ops;
        self.bytes[0] += u.bytes[0];
        self.bytes[1] += u.bytes[1];
        let mut repeated = 0;
        for (g, r) in &u.groups {
            if *r >= 2 {
                repeated += 1;
                self.repeats.entry(*g).or_default().add(*r, 1);
            }
        }
        if repeated > self.rich {
            self.rich = repeated;
            self.groups = u.groups;
        }
        if self.last != i64::MIN && u.first > self.last {
            add(&mut self.think, u.first - self.last);
        }
        self.first = self.first.min(u.first);
        self.last = self.last.max(u.last);
        self.newest = self.newest.max(u.first);
    }

    /// The units of `o`, which follow this run's: they closed before its last did, so none
    /// waited for it, unless a clock was stepped.
    fn follow(&mut self, mut o: Run) {
        if o.newest <= self.last {
            o.think = LogHist::default();
        } else if o.begun > self.last {
            add(&mut self.think, o.begun - self.last);
        }
        self.merge(o);
    }

    fn merge(&mut self, o: Run) {
        self.units += o.units;
        self.ops += o.ops;
        self.bytes[0] += o.bytes[0];
        self.bytes[1] += o.bytes[1];
        for (g, h) in &o.repeats {
            self.repeats.entry(*g).or_default().merge(h);
        }
        self.think.merge(&o.think);
        if o.rich > self.rich {
            self.rich = o.rich;
            self.groups = o.groups;
        }
        self.first = self.first.min(o.first);
        self.last = self.last.max(o.last);
        self.newest = self.newest.max(o.newest);
    }

    fn motif(&self, groups: &[String]) -> String {
        let of = |(g, _): &(u32, u64)| {
            let text = &groups[*g as usize];
            if self.repeats.contains_key(g) { plus(text) } else { text.clone() }
        };
        self.groups.iter().map(of).collect::<Vec<_>>().join(" ")
    }
}

/// The most phases a lane keeps in order. One that turns from one behaviour to another more
/// often (an image and its label, open by open) has them folded, one a template and motif.
const PHASES_KEPT: usize = 1000;

enum Entry {
    /// An open not closed yet: what it will be is not known.
    Open,
    Run(Box<Run>),
    /// Runs folded away stood here: what is on either side is not one run.
    Folded,
}

/// A lane's units as runs, in the order they began: an open takes its place as it opens, and the
/// units after it wait as runs, so what is held follows the runs and the opens open at once,
/// never the units.
#[derive(Default)]
struct Lane {
    next: u64,
    entries: BTreeMap<u64, Entry>,
    runs: usize,
    /// Once there are more than `PHASES_KEPT`: a run a template and motif, with the place of its
    /// first, and how many runs were folded.
    folded: Option<(HashMap<(i64, String), (u64, Run)>, u64)>,
}

impl Lane {
    fn slot(&mut self) -> u64 {
        self.next += 1;
        self.entries.insert(self.next, Entry::Open);
        self.next
    }

    fn before(&self, at: u64) -> Option<(u64, &Entry)> {
        self.entries.range(..at).next_back().map(|(k, e)| (*k, e))
    }

    fn after(&self, at: u64) -> Option<(u64, &Entry)> {
        self.entries.range(at + 1..).next().map(|(k, e)| (*k, e))
    }

    fn place(&mut self, slot: u64, u: Unit, groups: &[String]) {
        let same = |e: Option<(u64, &Entry)>| match e {
            Some((k, Entry::Run(r))) if r.key == u.key && r.template == u.template => Some(k),
            _ => None,
        };
        let (prev, next) = (same(self.before(slot)), same(self.after(slot)));
        let at = prev.unwrap_or(slot);
        if prev.is_some() {
            self.entries.remove(&slot);
        } else {
            self.entries.insert(slot, Entry::Run(Box::new(Run::new(&u))));
            self.runs += 1;
        }
        let after = next.and_then(|k| self.entries.remove(&k));
        let Some(Entry::Run(run)) = self.entries.get_mut(&at) else { unreachable!("a run was put there") };
        run.add(u);
        if let Some(Entry::Run(o)) = after {
            run.follow(*o);
            self.runs -= 1;
        }
        if self.folded.is_some() {
            let near = [self.before(at).map(|e| e.0), Some(at), self.after(at).map(|e| e.0)];
            for k in near.into_iter().flatten() {
                self.settle(k, groups);
            }
        } else if self.runs > PHASES_KEPT {
            self.folded = Some(Default::default());
            for k in self.entries.keys().copied().collect::<Vec<_>>() {
                self.settle(k, groups);
            }
        }
    }

    /// Fold the run at `at` if it can grow no more: nothing open beside it, nor the lane's next
    /// unit to come after it.
    fn settle(&mut self, at: u64, groups: &[String]) {
        let shut = |e: Option<(u64, &Entry)>| e.map(|(_, e)| !matches!(e, Entry::Open));
        if matches!(self.entries.get(&at), Some(Entry::Run(_))) && shut(self.before(at)).unwrap_or(true) && shut(self.after(at)).unwrap_or(false) {
            self.fold(at, groups);
        }
    }

    fn fold(&mut self, at: u64, groups: &[String]) {
        let beside = [self.before(at), self.after(at)].iter().flatten().any(|(_, e)| matches!(e, Entry::Folded));
        let Some(Entry::Run(run)) = self.entries.remove(&at) else { return };
        if !beside {
            self.entries.insert(at, Entry::Folded);
        }
        self.runs -= 1;
        let (by, n) = self.folded.get_or_insert_with(Default::default);
        *n += 1;
        match by.entry((run.template, run.motif(groups))) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((at, *run));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let (first, r) = o.get_mut();
                *first = (*first).min(at);
                r.merge(*run);
            }
        }
    }

    /// The trace's end: with no open left, everything folded if anything was.
    fn finish(&mut self, groups: &[String]) {
        if self.folded.is_some() {
            for k in self.entries.keys().copied().collect::<Vec<_>>() {
                self.fold_run(k, groups);
            }
        }
    }

    fn fold_run(&mut self, at: u64, groups: &[String]) {
        if matches!(self.entries.get(&at), Some(Entry::Run(_))) {
            self.fold(at, groups);
        }
    }

    /// The phases: the runs in order, or the folded in the order each first came.
    fn phases(&self) -> Vec<&Run> {
        match &self.folded {
            Some((by, _)) => {
                let mut v: Vec<&(u64, Run)> = by.values().collect();
                v.sort_by_key(|(first, _)| *first);
                v.into_iter().map(|(_, r)| r).collect()
            }
            None => self.entries.values().filter_map(|e| if let Entry::Run(r) = e { Some(&**r) } else { None }).collect(),
        }
    }
}

// ---------------------------------------------------------------- the digester

#[derive(Default)]
struct Digester {
    templates: HashMap<String, usize>,
    /// By `split_tmp`'s key: `split`'s of the one name seen of it, `None` once a second was.
    tmp_seen: HashMap<String, Option<String>>,
    by_id: Vec<Template>,
    /// Every path's (template, path id) under each directory above it, so a directory's rename
    /// moves its files without a look at any other (`FS_API_SWEEP.md` S-26).
    below: HashMap<String, Vec<(usize, u32)>>,
    /// The open that wrote the file at a name, by (template, path id): the template and the touch of
    /// each, moved by the file's renames and its directory's, so its removal is its save's (RC6);
    /// and every open that wrote it since its last fsync, whose bytes the next one syncs.
    wrote: HashMap<(usize, u32), ((usize, usize), Vec<(usize, usize)>)>,
    opens: HashMap<i64, Open>,
    /// The opens named after a close line, and the ops that name each still to come: each ends at
    /// its last, where any other ends at its close.
    late: export::Late,
    /// The hash directories, known from every path before the first call is read.
    fans: Rc<Fans>,
    lanes: BTreeMap<i64, Lane>,
    /// The process each lane is of and when it had ended, where the trace tells them (the header's
    /// `processes`, `Exporter::lanes_processes`).
    processes: Vec<(i64, Option<i64>)>,
    /// The first start and the last end of a unit.
    span: Option<(i64, i64)>,
    lane_ops: BTreeMap<i64, u64>,
    ops: u64,
    notes: BTreeMap<String, u64>,
    op_names: Vec<String>,
    groups: Vec<String>,
    group_ids: HashMap<Vec<u16>, u32>,
    keys: Vec<String>,
    key_ids: HashMap<String, u32>,
    /// The trace's times are not told (`times_not_told`): a call's `t` is its second, where there is
    /// one, and its line's number in nanoseconds, so that every order is the lines'.
    untimed: bool,
    /// The call being read: (when, lane), a new path's first call.
    now: (i64, i64),
}

/// An exported line as the digest reads it: every field optional, as the Python read a dict.
#[derive(Deserialize, Default)]
struct Ev {
    #[serde(default)]
    lane: i64,
    #[serde(default)]
    t: i64,
    #[serde(default)]
    dur: i64,
    #[serde(default)]
    op: String,
    fd: Option<i64>,
    path: Option<String>,
    to: Option<String>,
    ret: Option<Value>,
    offset: Option<i64>,
    len: Option<i64>,
    ops: Option<Vec<Ev>>,
    /// An open's flags, a `fallocate`'s mode flags (the line's `flags` and `mode`).
    flags: Option<Vec<String>>,
    mode: Option<Value>,
    /// A read that is an `mmap` of the range.
    #[serde(default)]
    mapped: bool,
}

impl Ev {
    fn ret(&self) -> Option<i64> {
        self.ret.as_ref().and_then(Value::as_i64)
    }

    /// Whether the call failed: its `ret` is then an error's name.
    fn failed(&self) -> bool {
        self.ret.as_ref().is_some_and(Value::is_string)
    }
}

impl Digester {
    /// What the pass before learned, before the first call.
    fn reads_after(&mut self, a: export::Ahead) {
        (self.late, self.fans) = (a.late, Rc::new(a.fans));
    }

    /// The process a lane is of, and when it had ended; one no process is known of is its own, and
    /// one whose end is not in the trace never does.
    fn process(&self, lane: i64) -> (i64, i64) {
        self.processes.get(lane as usize).map_or((-1 - lane, i64::MAX), |&(p, end)| (p, end.unwrap_or(i64::MAX)))
    }

    fn op_id(&mut self, name: &str) -> u16 {
        // a few dozen names at most: a scan beats a hash
        if let Some(i) = self.op_names.iter().position(|n| n == name) {
            return i as u16;
        }
        self.op_names.push(name.to_string());
        (self.op_names.len() - 1) as u16
    }

    fn note(&mut self, k: &str) {
        *self.notes.entry(k.to_string()).or_insert(0) += 1;
    }

    /// The template of `path`: its key and its fields, `split`'s, or `split_tmp`'s once the trace
    /// has shown two names that differ in what follows `tmp` and nowhere else but in numbers, not
    /// both words by their look (`may_be_word`). The
    /// first such name's template, its paths all of that shape, becomes the template of them all.
    fn split_seen<'p>(&mut self, path: &'p str) -> (String, Vec<(bool, &'p str)>, Vec<bool>) {
        let (key, values) = split_fans(path, &self.fans);
        let Some((tmp, tvalues, text)) = path.contains("tmp").then(|| split_tmp(path, &self.fans)).flatten() else { return (key, values, Vec::new()) };
        match self.tmp_seen.get(&tmp) {
            None => {
                self.tmp_seen.insert(tmp, Some(key.clone()));
                return (key, values, Vec::new());
            }
            Some(Some(first)) if *first == key || may_be_word(first) && may_be_word(path) => return (key, values, Vec::new()),
            Some(Some(first)) => {
                if let Some(&id) = self.templates.get(first) {
                    let t = &mut self.by_id[id];
                    if t.paths.iter().all(|p| split_tmp(p, &self.fans).is_some_and(|(k, ..)| k == tmp)) {
                        self.templates.remove(first);
                        self.templates.insert(tmp.clone(), id);
                        (t.key, t.kinds, t.text) = (tmp.clone(), tvalues.iter().map(|(h, _)| *h).collect(), text.clone());
                    }
                }
                self.tmp_seen.insert(tmp.clone(), None);
            }
            // a path the first template kept stays its
            Some(None) if self.templates.get(&key).is_some_and(|&i| self.by_id[i].index.contains_key(path)) => return (key, values, Vec::new()),
            Some(None) => {}
        }
        (tmp, tvalues, text)
    }

    /// Whether an earlier call named `path`.
    fn known(&self, path: &str) -> bool {
        let has = |key: &str| self.templates.get(key).is_some_and(|&i| self.by_id[i].index.contains_key(path));
        has(&split_fans(path, &self.fans).0) || path.contains("tmp") && split_tmp(path, &self.fans).is_some_and(|(key, ..)| has(&key))
    }

    fn template(&mut self, path: &str) -> (usize, u32) {
        let (key, values, text) = self.split_seen(path);
        let id = match self.templates.get(&key) {
            Some(&i) => i,
            None => {
                let id = self.by_id.len();
                self.by_id.push(Template {
                    id,
                    key: key.clone(),
                    kinds: values.iter().map(|(h, _)| *h).collect(),
                    text,
                    fans: self.fans.clone(),
                    index: HashMap::default(),
                    paths: Vec::new(),
                    opens: 0,
                    ops: Vec::new(),
                    bytes: [0, 0],
                    mapped: [0, 0],
                    size: [LogHist::default(), LogHist::default()],
                    offsets: BTreeMap::new(),
                    runs: LogHist::default(),
                    touches: Vec::new(),
                    removes: Vec::new(),
                    gone: Vec::new(),
                    over: Vec::new(),
                    from: HashMap::default(),
                    space: Space::default(),
                    written: HashMap::default(),
                    untracked: HashSet::default(),
                    life: Vec::new(),
                    life_at: HashMap::default(),
                    called: 0,
                    untimed: false,
                    seconds: false,
                    born: Vec::new(),
                });
                self.templates.insert(key, id);
                id
            }
        };
        let t = &mut self.by_id[id];
        let p = match t.index.get(path) {
            Some(&p) => p,
            None => {
                let p = t.paths.len() as u32;
                t.paths.push(path.to_string());
                t.born.push(self.now);
                t.index.insert(path.to_string(), p);
                for (k, _) in path.match_indices('/') {
                    self.below.entry(path[..k].to_string()).or_default().push((id, p));
                }
                p
            }
        };
        (id, p)
    }

    /// A rename's file keeps its size and its writes under its new name; a file the trace wrote
    /// or sized there before is replaced, a removal (`FS_API_SWEEP.md` S-26).
    fn renamed(&mut self, t: i64, (tpl, p): (usize, u32), (t2, p2): (usize, u32)) {
        let (by, before) = (self.wrote.remove(&(tpl, p)), self.wrote.remove(&(t2, p2)));
        let (is, before) = (by.as_ref().map(|w| w.0), before.map(|w| w.0));
        if let Some(by) = by {
            self.wrote.insert((t2, p2), by);
        }
        let (size, written) = (self.by_id[tpl].space.size.remove(&p), self.by_id[tpl].space.written.remove(&p));
        // the written bytes go with the name, and replace what the target's held
        let bytes = self.by_id[tpl].written.remove(&p);
        self.by_id[t2].written.remove(&p2);
        if let Some(b) = bytes {
            self.by_id[t2].written.insert(p2, b);
        }
        let sp = &mut self.by_id[t2].space;
        let replaced = sp.size.remove(&p2).is_some() | sp.written.remove(&p2);
        if let Some(n) = size {
            sp.size.insert(p2, n);
        }
        if written {
            sp.written.insert(p2);
        }
        if t2 != tpl {
            self.by_id[t2].from.insert(p2, (tpl, is.is_some()));
        }
        if replaced {
            if written {
                self.by_id[tpl].over.push((p, (t2, p2)));
            }
            // a save under a name it was given goes as another takes the name; one written for
            // that name is `over`'s
            let its = before.filter(|&b| self.moved(b, (t2, p2)) && !is.is_some_and(|by| by.0 == b.0 && !self.moved(by, (tpl, p))));
            if let Some((w, i)) = its {
                self.by_id[w].gone.push((t, i));
            }
            // once, as an unlink's (RC6: a rotation's were counted by both)
            if its.is_none_or(|b| b.0 != t2) {
                self.by_id[t2].removes.push((t, p2));
            }
        }
    }

    /// Whether the file the touch `by` wrote had another name than `at` then.
    fn moved(&self, by: (usize, usize), at: (usize, u32)) -> bool {
        (by.0, self.by_id[by.0].touches[by.1].path) != at
    }

    fn slot(&mut self, lane: i64) -> u64 {
        self.lanes.entry(lane).or_default().slot()
    }

    fn fold(&mut self, ops: &[u16]) -> (u32, Vec<(u32, u64)>) {
        let groups = compress(ops);
        let mut out = Vec::with_capacity(groups.len());
        let mut key = String::new();
        for (g, r) in groups {
            let id = match self.group_ids.get(&g) {
                Some(&i) => i,
                None => {
                    let text = g.iter().map(|&o| self.op_names[o as usize].as_str()).collect::<Vec<_>>().join(" ");
                    let i = self.groups.len() as u32;
                    self.groups.push(text);
                    self.group_ids.insert(g, i);
                    i
                }
            };
            if !key.is_empty() {
                key.push(' ');
            }
            key.push_str(&self.groups[id as usize]);
            out.push((id, r));
        }
        let k = match self.key_ids.get(&key) {
            Some(&i) => i,
            None => {
                let i = self.keys.len() as u32;
                self.keys.push(key.clone());
                self.key_ids.insert(key, i);
                i
            }
        };
        (k, out)
    }

    /// A call on a path, a unit of one op.
    fn path_op(&mut self, lane: i64, op: &str, t: i64, dur: i64, tpl: usize) {
        self.by_id[tpl].count(op, t, self.now.1);
        let slot = self.slot(lane);
        let id = self.op_id(op);
        let (key, groups) = self.fold(&[id]);
        self.place(lane, slot, Unit { first: t, last: t + dur, template: tpl as i64, key, groups, ops: 1, bytes: [0, 0] });
    }

    fn place(&mut self, lane: i64, slot: u64, u: Unit) {
        let (first, last) = self.span.unwrap_or((u.first, u.last));
        self.span = Some((first.min(u.first), last.max(u.last)));
        self.lanes.get_mut(&lane).unwrap().place(slot, u, &self.groups);
    }

    fn data(&mut self, e: &Ev, t: i64, dur: i64, member: Option<i64>) {
        let oid = member.unwrap_or(e.fd.unwrap_or(-1));
        let op = e.op.as_str();
        let Some(u) = self.opens.get_mut(&oid) else {
            self.note("data_on_unknown_open");
            return;
        };
        let kind = usize::from(op != "read");
        let n = e.ret().unwrap_or(0);
        let len = e.len.unwrap_or(0);
        let off = match e.offset {
            Some(o) => o,
            None => {
                let o = u.pos;
                u.pos = o + n;
                o
            }
        };
        if u.bytes[kind] == 0 && n > 0 {
            // after the other kind's, where both began at one time (RC8)
            u.began[kind] = if u.bytes[1 - kind] > 0 { t.max(u.began[1 - kind] + 1) } else { t };
            if kind == 1 {
                let w = self.wrote.entry((u.tpl, u.path)).or_default();
                w.0 = (u.tpl, u.touch);
                w.1.push(w.0);
            }
        }
        u.bytes[kind] += n;
        u.mapped |= e.mapped;
        u.data.add(off, n);
        let (tpl, path) = (u.tpl, u.path);
        if member.is_none() {
            let id = self.op_id(op);
            self.opens.get_mut(&oid).unwrap().op(id, t, dur); // a submit's members are the submit unit's ops, not the open's
        }
        let tp = &mut self.by_id[tpl];
        tp.count(op, t, self.now.1);
        tp.bytes[kind] += n;
        if e.mapped {
            tp.mapped = [tp.mapped[0] + 1, tp.mapped[1] + n];
        }
        tp.size[kind].add(len.max(0) as u64, 1);
        if kind == 1 && n > 0 {
            tp.space.written.insert(path);
            tp.space.wrote(path, off + n);
            let append = self.opens.get(&oid).is_some_and(|u| u.append);
            let tp = &mut self.by_id[tpl];
            // an append to a file of unknown size is exported with offsets from 0 where two lanes
            // share its open: no place in the file, and never over a byte (RC6)
            let appended = append && (e.offset.is_none() || !tp.space.size.contains_key(&path));
            if !appended && !tp.untracked.contains(&path) {
                let w = tp.written.entry(path).or_default();
                let again = w.add(off, off + n);
                if w.0.len() > MAX_WRITTEN_RANGES {
                    tp.written.remove(&path);
                    tp.untracked.insert(path);
                    self.note("rewrites_judged_by_opens");
                }
                let u = self.opens.get_mut(&oid).unwrap();
                if again > 0 {
                    for (s, e) in u.own.held(off, off + n) {
                        u.twice.add(s, e);
                    }
                }
                let own = u.own.add(off, off + n);
                if u.own.0.len().max(u.twice.0.len()) > MAX_WRITTEN_RANGES {
                    u.own.0.clear(); // what it writes again of these is then taken for another's
                    u.twice.0.clear();
                }
                u.rewrote |= again > own;
            }
        }
    }

    fn event(&mut self, e: &Ev) {
        self.read(e);
        if self.late.is_empty() || e.op == "open" {
            return;
        }
        for fd in e.fd.into_iter().chain(e.ops.iter().flatten().filter_map(|m| m.fd)) {
            let Some(n) = self.late.get_mut(&fd) else { continue };
            *n -= 1;
            if *n == 0 {
                self.late.remove(&fd);
                if let Some(u) = self.opens.remove(&fd) {
                    self.retire(u, true);
                }
            }
        }
    }

    fn read(&mut self, e: &Ev) {
        let (lane, op, t, dur) = (e.lane, e.op.as_str(), e.t, e.dur);
        self.now = (t, lane);
        self.ops += 1;
        *self.lane_ops.entry(lane).or_insert(0) += 1;
        match op {
            // it opened nothing: a call on its path, never a touch of a set nor an open to close
            "open" if e.failed() => {
                let (tpl, _) = self.template(e.path.as_deref().unwrap_or(""));
                self.path_op(lane, op, t, dur, tpl);
            }
            "open" => {
                let path = e.path.as_deref().unwrap_or("");
                let truncating = e.flags.as_ref().is_some_and(|f| f.iter().any(|x| x == "TRUNC"));
                let unseen = truncating && !self.known(path);
                let (tpl, p) = self.template(path);
                if truncating {
                    let sp = &mut self.by_id[tpl].space;
                    sp.trunc_opens += 1;
                    sp.trunc_unseen += u64::from(unseen);
                    if sp.written.remove(&p) {
                        sp.trunc_written += 1;
                    }
                    sp.truncated(p, 0);
                    // what the opens before wrote is gone, and no fsync's
                    if let Some(w) = self.wrote.get_mut(&(tpl, p)) {
                        w.1.clear();
                    }
                }
                let open = self.op_id("open");
                let slot = self.slot(lane);
                let process = self.process(lane);
                let tp = &mut self.by_id[tpl];
                tp.opens += 1;
                tp.count("open", t, self.now.1);
                let makes = truncating || e.flags.as_ref().is_some_and(|f| f.iter().any(|x| x == "CREAT"));
                tp.touches.push(Touch { t, path: p, lane, process, first: t, last: t + dur, makes, ..Default::default() });
                let touch = tp.touches.len() - 1;
                let append = e.flags.as_ref().is_some_and(|f| f.iter().any(|x| x == "APPEND"));
                let o = Open { lane, slot, tpl, touch, path: p, ops: vec![open], first: t, last: t + dur, bytes: [0, 0], began: [0, 0], synced: false, pos: 0, data: Data::default(), append, rewrote: false, own: Written::default(), twice: Written::default(), mapped: false, closed: false };
                if let Some(old) = self.opens.insert(e.fd.unwrap_or(-1), o) {
                    self.retire(old, false);
                }
            }
            "read" | "write" => self.data(e, t, dur, None),
            "submit" => {
                let members = e.ops.as_deref().unwrap_or(&[]);
                let slot = self.slot(lane);
                let mut ops = vec![self.op_id("submit")];
                *self.notes.entry("submit_members".into()).or_insert(0) += members.len() as u64;
                let mut template = -1i64;
                for sub in members {
                    let fd = sub.fd.unwrap_or(-1);
                    let Some(m) = self.opens.get(&fd) else {
                        self.note("data_on_unknown_open");
                        continue;
                    };
                    let mt = m.tpl as i64;
                    self.data(sub, t, dur, Some(fd));
                    if template < 0 {
                        template = mt;
                    }
                }
                let member = self.op_id("member");
                ops.extend(std::iter::repeat_n(member, members.len()));
                let (key, groups) = self.fold(&ops);
                self.place(lane, slot, Unit { first: t, last: t + dur, template, key, groups, ops: ops.len() as u64, bytes: [0, 0] });
            }
            "close" => {
                let fd = e.fd.unwrap_or(-1);
                let id = self.op_id("close");
                let Some(u) = self.opens.get_mut(&fd) else {
                    self.note("close_of_unknown_open");
                    return;
                };
                u.op(id, t, dur);
                u.closed = true;
                let tpl = u.tpl;
                self.by_id[tpl].count("close", t, self.now.1);
                if !self.late.contains_key(&fd) {
                    let u = self.opens.remove(&fd).unwrap();
                    self.retire(u, true);
                }
            }
            _ if e.fd.is_some() => {
                let fd = e.fd.unwrap();
                let id = self.op_id(op);
                let Some(u) = self.opens.get_mut(&fd) else {
                    self.note(&format!("{op}_on_unknown_open"));
                    return;
                };
                if op == "lseek" {
                    // the position it set; a 0 is exported without its `ret`, as every call's 0 is
                    match &e.ret {
                        None => u.pos = 0,
                        Some(r) => {
                            if let Some(r) = r.as_i64() {
                                u.pos = r;
                            }
                        }
                    }
                }
                let sync = op == "fsync" || op == "fdatasync";
                u.synced |= sync;
                u.op(id, t, dur);
                let (tpl, path) = (u.tpl, u.path);
                if sync {
                    // the file's bytes are synced, whichever opens wrote them
                    for (i, k) in self.wrote.get_mut(&(tpl, path)).map(|w| std::mem::take(&mut w.1)).unwrap_or_default() {
                        self.by_id[i].touches[k].synced = true;
                    }
                }
                self.by_id[tpl].count(op, t, self.now.1);
                if e.ret.as_ref().map_or(true, |r| !r.is_string()) {
                    self.by_id[tpl].space.changed(op, path, e);
                }
            }
            _ => {
                // a path op: a unit of one op
                let path = e.path.as_deref().unwrap_or("");
                let (tpl, p) = self.template(path);
                self.path_op(lane, op, t, dur, tpl);
                if op == "rmdir" && !e.failed() {
                    self.by_id[tpl].removes.push((t, p));
                }
                if op == "unlink" && e.ret.as_ref().map_or(true, |r| r.as_i64() == Some(0)) {
                    let by = self.wrote.remove(&(tpl, p)).map(|w| w.0).filter(|&b| self.moved(b, (tpl, p)));
                    if let Some((w, i)) = by {
                        self.by_id[w].gone.push((t, i));
                    }
                    if by.is_none_or(|b| b.0 != tpl) {
                        self.by_id[tpl].removes.push((t, p));
                    }
                    self.by_id[tpl].space.written.remove(&p);
                    self.by_id[tpl].space.size.remove(&p);
                }
                if op == "truncate" && e.ret.as_ref().map_or(true, |r| !r.is_string()) {
                    self.by_id[tpl].space.changed(op, p, e);
                }
                if op == "rename" {
                    if let Some(to) = e.to.as_deref() {
                        let (t2, p2) = self.template(to);
                        self.by_id[t2].count("renamed_to", t, self.now.1);
                        if e.ret.as_ref().map_or(true, |r| !r.is_string()) {
                            self.renamed(t, (tpl, p), (t2, p2));
                            // a directory's files move with it (FS_API_SWEEP.md S-26)
                            let (from, to) = (format!("{path}/"), to.to_string());
                            let under: Vec<(usize, u32, String)> = self
                                .below
                                .get(path)
                                .into_iter()
                                .flatten()
                                .filter(|&&(i, q)| self.by_id[i].space.size.contains_key(&q) || self.by_id[i].space.written.contains(&q))
                                .map(|&(i, q)| (i, q, format!("{to}/{}", &self.by_id[i].paths[q as usize][from.len()..])))
                                .collect();
                            for (i, q, moved) in under {
                                let dst = self.template(&moved);
                                self.renamed(t, (i, q), dst);
                            }
                        }
                    }
                }
            }
        }
    }

    /// An open's end: its unit folded, its touch filled, its offsets class counted when it closed
    /// (or the trace ended with it open), not when another open took its id.
    fn retire(&mut self, mut u: Open, counted: bool) {
        let (key, groups) = self.fold(&u.ops);
        self.place(u.lane, u.slot, Unit { first: u.first, last: u.last, template: u.tpl as i64, key, groups, ops: u.ops.len() as u64, bytes: u.bytes });
        u.data.finish();
        let (cls, runs) = u.data.class();
        let tp = &mut self.by_id[u.tpl];
        if counted {
            *tp.offsets.entry(if u.mapped { "mapped" } else { cls }).or_insert(0) += 1;
            if runs > 0 {
                tp.runs.add(runs, 1);
            }
        }
        let th = &mut tp.touches[u.touch];
        th.last = u.last;
        th.bytes = u.bytes;
        th.began = u.began;
        th.synced |= u.synced;
        th.span = u.data.span.unwrap_or(0);
        th.ndata = u.data.n;
        th.positioned = cls == "positioned";
        th.closed = true;
        th.mapped = u.mapped;
        th.began_at = BeganAt::of(&u.data.ranges);
        th.rewrote = u.rewrote;
        let sum = |w: &Written| w.0.iter().map(|(s, e)| e - s).sum::<i64>();
        th.perhaps = !th.rewrote && !u.twice.0.is_empty() && 2 * sum(&u.twice) >= sum(&u.own);
        if th.positioned && th.ndata >= WITHIN_MIN_READS {
            th.within = Some(Box::new(Within::of(&u.data)));
        }
    }

    fn finish(&mut self) {
        let mut open: Vec<(i64, Open)> = self.opens.drain().collect();
        open.sort_by_key(|(_, u)| (u.tpl, u.touch));
        for (_, u) in open {
            if !u.closed {
                *self.notes.entry("opens_not_closed".into()).or_insert(0) += 1;
            }
            self.retire(u, true);
        }
        for lane in self.lanes.values_mut() {
            lane.finish(&self.groups);
        }
    }

    fn lanes_out(&self) -> Vec<Value> {
        let mut out = Vec::new();
        let none = LogHist::default();
        for (lane, l) in &self.lanes {
            // in the trace's order (a lane's slots are taken as its calls come), never by the
            // stamps: a wall clock stepped during the capture would reorder them
            let phases: Vec<Value> = l
                .phases()
                .iter()
                .map(|p| {
                    json!({
                        "motif": p.motif(&self.groups),
                        "template": p.template,
                        "units": p.units,
                        "repeats": p.repeats.iter().map(|(g, h)| (plus(&self.groups[*g as usize]), hist(h))).collect::<BTreeMap<_, _>>(),
                        "ops": p.ops,
                        "bytes_read": p.bytes[0],
                        "bytes_written": p.bytes[1],
                        "think": hist(if self.untimed { &none } else { &p.think }),
                        "first": told(p.first, self.untimed),
                        "last": told(p.last, self.untimed),
                    })
                })
                .collect();
            let mut doc = json!({"lane": lane, "ops": self.lane_ops.get(lane).copied().unwrap_or(0), "phases": phases});
            if let Some((_, n)) = &l.folded {
                doc["phases_folded"] = json!(n);
            }
            out.push(doc);
        }
        out
    }
}

// ---------------------------------------------------------------- the verdicts

/// A time as the trace told it: without the line's number an untimed one has.
fn told(t: i64, untimed: bool) -> i64 {
    if untimed { t - t.rem_euclid(1_000_000_000) } else { t }
}

/// Greedy passes: a pass ends at the first path it already holds.
fn epochs_of(paths: &[u32]) -> Vec<Vec<u32>> {
    let (mut out, mut cur, mut seen) = (Vec::new(), Vec::new(), HashSet::default());
    for &p in paths {
        if seen.contains(&p) {
            out.push(std::mem::take(&mut cur));
            seen.clear();
        }
        cur.push(p);
        seen.insert(p);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The chance that `k` draws with replacement from `n` repeat nothing.
pub fn p_no_repeat(k: i64, n: i64) -> f64 {
    if n > 0 { (-((k * (k - 1)) as f64) / ((2 * n) as f64)).exp() } else { 0.0 }
}

/// The smallest corpus from which `k` draws with replacement have at least a 5 % chance of no repeat.
pub fn candidates_for_choose(k: i64) -> i64 {
    k.max(((k * (k - 1)) as f64 / (2.0 * ln_refute())).ceil() as i64)
}

/// The fewest draws with replacement from `n` that repeat with 95 % probability.
pub fn touches_to_decide(n: i64) -> i64 {
    let mut k = 2i64.max(((1.0 + (1.0 + (8 * n) as f64 * ln_refute()).sqrt()) / 2.0).floor() as i64); // the real root, never above the answer
    while p_no_repeat(k, n) > P_REFUTE {
        k += 1;
    }
    k
}

/// The passes the trace completed: the last one is partial unless it is as long as the first.
fn full_passes(epochs: &[Vec<u32>]) -> &[Vec<u32>] {
    if epochs.len() <= 1 {
        return &[];
    }
    if epochs[epochs.len() - 1].len() == epochs[0].len() { epochs } else { &epochs[..epochs.len() - 1] }
}

/// The chance that a draw with replacement which touches these paths, `counts` touches each,
/// touches them as evenly or more: given the paths it touched, it is the same whatever corpus
/// they were drawn from. Exact for fewer than `MANY_PATHS` whose touches differ by one at most,
/// 1 (not judged) where they differ by more; from there on, by the spread of the touches (their
/// squared distance from the mean) against that of Poisson counts of at least 1.
fn p_even(counts: &[u64]) -> f64 {
    let (d, k) = (counts.len(), counts.iter().sum::<u64>());
    let (least, most) = (counts.iter().min().copied().unwrap_or(0), counts.iter().max().copied().unwrap_or(0));
    if d < 2 || most < 2 {
        return 1.0;
    }
    if d < MANY_PATHS {
        if most - least > 1 {
            return 1.0;
        }
        // the ways to touch `r` of the paths `most` times and the rest once fewer, over the ways
        // to touch every one of them
        let r = counts.iter().filter(|&&c| c == most).count() as u64;
        let ways = ln_fact(k) - r as f64 * ln_fact(most) - (d as u64 - r) as f64 * ln_fact(most - 1);
        let choices = ln_fact(d as u64) - ln_fact(r) - ln_fact(d as u64 - r);
        return (ways + choices - k as f64 * (d as f64).ln() - ln_touch_all(k, d)).exp().min(1.0);
    }
    let m = k as f64 / d as f64;
    let spread: f64 = counts.iter().map(|&c| (c as f64 - m).powi(2)).sum();
    // the count's moments about its mean: the Poisson's own once a 0 is out of the question
    let (v, m3, m4) = if m > 40.0 {
        (m, m, m + 3.0 * m * m)
    } else {
        let l = rate_of(m);
        let (mut p, mut at) = (l / f64::exp_m1(l), [0.0f64; 3]);
        for c in 1..400 {
            let x = c as f64 - m;
            for (i, a) in at.iter_mut().enumerate() {
                *a += p * x.powi(i as i32 + 2);
            }
            p *= l / (c + 1) as f64;
        }
        (at[0], at[1], at[2])
    };
    let var = m4 - v * v - m3 * m3 / v; // the spread's, a path, the touches' sum given
    if !(var > 1e-12) {
        return 1.0;
    }
    normal_below((spread - (d - 1) as f64 * v) / (d as f64 * var).sqrt())
}

/// The passes over `d` paths, more than `seen`, whose equal touches refute a draw.
fn passes_to_decide(d: usize, seen: u64) -> u64 {
    let mut e = seen + 1;
    while e < 100 && p_even(&vec![e; d]) >= P_REFUTE {
        e += 1;
    }
    e
}

/// The passes of `l` over `d` paths, one after another, that a draw would seldom make.
fn clean_passes_to_decide(l: usize, d: usize) -> usize {
    (2..100).find(|&e| p_passes(&vec![l; e], d) < P_REFUTE).unwrap_or(100)
}

/// The chance below which touches that differ by two or more are too even for a draw: stricter
/// than `P_REFUTE`, for they show no pass, and a draw that came out even by chance is to be
/// called one. So too for passes longer than a draw's, undecided up to `P_REFUTE` (RC9).
const P_UNEVEN: f64 = 0.001;

/// The files a lane may be ahead of the others by: over a set of no more a lane, the lanes'
/// passes may overlap by the whole of it.
const IN_HAND: usize = 4;

/// A set's touches as passes that may overlap (RC2, 2026-12-29): prefetch and several workers
/// begin a pass before the last one ends, which cuts the greedy passes short, so the k-th touch
/// of every path is taken as pass k's.
struct Passes {
    least: u64,
    most: u64,
    /// The longest stretch of touches from a pass's first to the end of the pass before it.
    overlap: i64,
    /// `overlap` is less than a pass, and no pass begins before the one two before it ends.
    apart: bool,
    /// `p_even` of the paths' touches.
    p: f64,
}

impl Passes {
    fn of(paths: &[u32]) -> Passes {
        let mut seen: HashMap<u32, u64> = HashMap::default();
        let mut span: Vec<(i64, i64)> = Vec::new(); // each pass's first and last touch
        for (i, &p) in paths.iter().enumerate() {
            let c = seen.entry(p).or_insert(0);
            match span.get_mut(*c as usize) {
                Some(s) => s.1 = i as i64,
                None => span.push((i as i64, i as i64)),
            }
            *c += 1;
        }
        let counts: Vec<u64> = seen.values().copied().collect();
        let overlap = span.windows(2).map(|w| (w[0].1 - w[1].0 + 1).max(0)).max().unwrap_or(0);
        let apart = overlap < counts.len() as i64 && span.windows(3).all(|w| w[0].1 < w[2].0);
        Passes { least: counts.iter().min().copied().unwrap_or(0), most: counts.iter().max().copied().unwrap_or(0), overlap, apart, p: p_even(&counts) }
    }

    /// Every path touched as often as the others, or once less, the last pass cut short.
    fn even(&self) -> bool {
        self.most - self.least <= 1
    }

    fn refute_a_draw(&self) -> bool {
        self.p < if self.even() { P_REFUTE } else { P_UNEVEN }
    }

    /// Why a draw is refuted, over `d` paths.
    fn why(&self, d: i64) -> String {
        let times = match (self.least == self.most, self.even()) {
            (true, _) => format!("{} times each", self.most),
            (_, true) => format!("{} or {} times each", self.least, self.most),
            _ => format!("{} to {} times each", self.least, self.most),
        };
        let p = if self.p < 1e-6 { "below 1e-06".to_string() } else { fmt_g(self.p, 2) };
        format!("{d} paths touched {times}, as evenly as a draw with replacement touches them with probability {p}")
    }
}

/// Whether greedy passes are a permutation's as they stand: two or more of one length, over
/// about as many paths.
fn equal_passes(full: &[Vec<u32>], d: i64) -> bool {
    full.len() >= 2 && full.iter().all(|e| e.len() == full[0].len()) && (d as f64) < 1.5 * full[0].len() as f64
}

/// The whole passes a set's touches show: the greedy ones, or, where those are not a permutation's
/// as they stand, no more than the times every path was touched: passes that overlap make more greedy
/// ones, and a path may be touched several times a pass, as files validated on several times an epoch
/// are beside those trained on (RC12).
fn passes_shown(paths: &[u32]) -> i64 {
    let epochs = epochs_of(paths);
    let full = full_passes(&epochs);
    let d = paths.iter().collect::<HashSet<_>>().len() as i64;
    let n = full.len() as i64;
    if n < 2 || equal_passes(full, d) {
        return n;
    }
    n.min(Passes::of(paths).least as i64)
}

/// The corpus a draw with replacement would have been from (RC9), to touch `d` distinct paths in
/// `k < d` touches or more, no larger than `candidates`; and the chance that it then makes as few
/// greedy passes as these: each touch repeats one of its pass by the files the pass holds over the
/// corpus, so a draw's repeats are a Poisson count whose mean is their sum.
fn p_passes_as_long(epochs: &[Vec<u32>], k: i64, d: i64, candidates: Option<i64>) -> (f64, f64) {
    let implied = k as f64 / rate_of(k as f64 / d as f64);
    let n = candidates.map_or(implied, |c| implied.min(c as f64));
    let pairs: f64 = epochs.iter().map(|e| e.len() as f64 * (e.len() as f64 - 1.0) / 2.0).sum();
    (n, p_as_few(epochs.len() as u64 - 1, pairs / n))
}

/// The shortest epoch a job is taken to stop after (RC9); over a small set, half the mean of its
/// greedy passes, where that is less.
const LEAST_EPOCH: usize = 16;

/// Whether passes of some one length would hold no path twice, counted from the first touch or back
/// from the last (RC9): epochs stopped after so many files, which nothing in the trace is then
/// against, however many of them a greedy pass runs over.
fn epochs_of_one_length(paths: &[u32], epochs: &[Vec<u32>]) -> bool {
    let (k, most) = (paths.len(), epochs.iter().map(Vec::len).max().unwrap_or(0));
    let mut last: HashMap<u32, usize> = HashMap::default();
    // each repeat within reach of a pass, by how far back and where: the nearest, which refute
    // most lengths, first
    let mut repeats: Vec<(usize, usize)> = paths.iter().enumerate().filter_map(|(i, &p)| last.insert(p, i).map(|b| (i - b, b))).filter(|r| r.0 < 2 * most).collect();
    repeats.sort_unstable();
    let least = k.div_ceil(2 * epochs.len()).clamp(2, LEAST_EPOCH);
    // no greedy pass is longer than `most`, and a pass without a repeat lies within two of them
    [false, true].iter().any(|&back| {
        (least..2 * most).any(|l| {
            l < k && repeats.iter().take_while(|r| r.0 < l).all(|&(d, b)| {
                let b = if back { k - 1 - b - d } else { b };
                b / l != (b + d) / l
            })
        })
    })
}

fn top_share(mut counts: Vec<u64>, total: f64) -> f64 {
    let top = 1.max((counts.len() as f64 / 10.0).ceil() as usize);
    counts.sort_unstable_by(|a, b| b.cmp(a));
    counts.iter().take(top).sum::<u64>() as f64 / total
}

fn selection_of(paths: &[u32], epochs: &[Vec<u32>], lanes: usize, candidates: Option<i64>, notes: &mut BTreeMap<String, Value>, tid: usize) -> Value {
    let k = paths.len() as i64;
    let d = paths.iter().collect::<HashSet<_>>().len() as i64;
    let full = full_passes(epochs);
    let lengths: Vec<i64> = full.iter().map(|e| e.len() as i64).collect();
    let mut candidates = candidates;
    if let Some(c) = candidates {
        if c < d {
            notes.insert("candidates".into(), json!(format!("--candidates {c} is fewer than the {d} distinct paths of template {tid}; the paths seen were used")));
            candidates = Some(d);
        }
    }
    let mut out = json!({"verdict": "undecided", "consistent": [], "refuted": {}});
    if full.is_empty() {
        out["consume"] = json!({"epoch": k});
        let n_star = candidates_for_choose(k);
        out["candidates_for_choose"] = json!(n_star);
        if let Some(c) = candidates {
            let p = p_no_repeat(k, c);
            out["p_no_repeat_under_choose"] = json!(p);
            if p < P_REFUTE {
                out["verdict"] = json!("consume");
                out["consistent"] = json!(["consume"]);
                out["refuted"]["choose"] = json!(format!("no repeat in {k} touches of {c} candidates has probability {} under a draw with replacement", fmt_g(p, 2)));
                out["settles"] = json!("decided");
                return out;
            }
            let ttd = touches_to_decide(c);
            out["touches_to_decide"] = json!(ttd);
            out["consistent"] = json!(["consume", "choose"]);
            out["settles"] = json!(format!("a second pass over the set: a repeat only after all {k} decides a permutation, an earlier one a draw; or {ttd} touches of {c} candidates, after which a draw with replacement has repeated with 95 % probability"));
            return out;
        }
        out["consistent"] = json!(["consume", "choose"]);
        out["settles"] = json!(format!("a second pass over the set (a repeat decides it), or the corpus size: fewer than {n_star} candidates refutes a draw with replacement (no repeat in {k} touches would have probability below {})", py_float(P_REFUTE)));
        return out;
    }
    let l = lengths[0];
    let equal = lengths.iter().all(|&x| x == l);
    if equal_passes(full, d) {
        out["consume"] = json!({"epoch": l});
        if d > l {
            out["consume"]["seen_not_every_pass"] = json!(d - l);
        }
        // every pass, the last though it is cut short (RC5: over two to four files a draw
        // makes passes of one length up to a third of the time)
        let lens: Vec<usize> = epochs.iter().map(Vec::len).collect();
        let p = p_passes(&lens, d as usize);
        if p >= P_REFUTE {
            out["p_passes_under_choose"] = json!(p);
            out["consistent"] = json!(["consume", "choose"]);
            out["settles"] = json!(format!("{} passes over the {d} path{}: a draw with replacement makes passes like these with probability {}, and that many less than {} of the time", clean_passes_to_decide(l as usize, d as usize), if d == 1 { "" } else { "s" }, fmt_g(p, 2), py_float(P_REFUTE)));
            return out;
        }
        out["verdict"] = json!("consume");
        out["consistent"] = json!(["consume"]);
        out["refuted"]["choose"] = json!(format!("{} full passes of equal length {l} over {d} paths; a draw with replacement repeats after about sqrt(pi N / 2) touches and its passes have unequal lengths", full.len()));
        out["settles"] = json!("decided");
        return out;
    }
    let mut per_path: HashMap<u32, u64> = HashMap::default();
    for &p in paths {
        *per_path.entry(p).or_insert(0) += 1;
    }
    let mut counts = LogHist::default();
    for &c in per_path.values() {
        counts.add(c, 1);
    }
    let share = top_share(per_path.values().copied().collect(), k as f64);
    let mean = lengths.iter().sum::<i64>() as f64 / lengths.len() as f64;
    let implied = (2.0 * mean * mean / std::f64::consts::PI).round_ties_even() as i64;
    let choose = json!({"candidates_implied": implied, "touches_per_path": hist(&counts), "top_10pct_share": share});
    if full.len() == 1 {
        out["consume"] = json!({"epoch": l});
        out["choose"] = choose;
        out["consistent"] = json!(["consume", "choose"]);
        out["settles"] = json!(format!("a second full pass: the same length {l} again is a permutation over the set; an earlier repeat, a draw with replacement from about {implied} candidates"));
        return out;
    }
    // greedy passes that are not a permutation's: passes that overlap, or a draw
    let ps = Passes::of(paths);
    if ps.refute_a_draw() {
        out["consistent"] = json!(["consume"]);
        let mut why = ps.why(d);
        if ps.even() && ps.apart {
            out["verdict"] = json!("consume");
            out["consume"] = json!({"epoch": d, "overlap": ps.overlap});
            out["settles"] = json!("decided");
            why += &format!("; the passes overlap, over at most {} touches at a boundary, as prefetch and several workers make them", ps.overlap);
        } else {
            out["settles"] = json!("a trace whose passes do not overlap (one worker, no prefetch), or the application's sampler: the touches are too even for a draw with replacement, and show no pass that touches each path once");
        }
        out["refuted"]["choose"] = json!(why);
        return out;
    }
    // too few touches to tell passes that overlap from a draw; where the last is not whole,
    // those that would overlap by more than half the set are taken for a draw, unless the set is
    // no more than the lanes may have in hand at once (RC5)
    if ps.even() && (ps.least == ps.most || 2 * ps.overlap <= d || lanes > 1 && d <= (IN_HAND * lanes) as i64) {
        out["choose"] = choose;
        out["consume"] = json!({"epoch": d, "overlap": ps.overlap});
        out["consistent"] = json!(["consume", "choose"]);
        out["settles"] = json!(format!("{} passes over the {d} paths: each touched as often as the others is a permutation whose passes overlap; touches that differ by two or more, a draw with replacement", passes_to_decide(d as usize, ps.most)));
        return out;
    }
    // passes that each take a part of the set, as epochs stopped early do (RC9)
    let (n, p) = p_passes_as_long(epochs, k, d, candidates);
    if p < P_REFUTE || epochs_of_one_length(paths, epochs) {
        const SETTLES: &str = "the steps an epoch takes, or the application's sampler: a pass may take a part of the set, as an epoch stopped early does";
        out["consistent"] = json!(["consume", "choose"]);
        out["settles"] = json!(SETTLES);
        if p < P_UNEVEN {
            out["consistent"] = json!(["consume"]);
            let p = if p < 1e-6 { "below 1e-06".to_string() } else { fmt_g(p, 2) };
            out["refuted"]["choose"] = json!(format!("{k} touches of {d} paths in {} passes without a repeat: a draw with replacement from about {n:.0} candidates, which so many distinct paths imply, repeats as seldom with probability {p}", epochs.len()));
        } else {
            out["choose"] = choose;
        }
        return out;
    }
    out["verdict"] = json!("choose");
    out["consistent"] = json!(["choose"]);
    out["choose"] = choose;
    let why = if !equal {
        format!("passes of unequal length {}-{}", lengths.iter().min().unwrap(), lengths.iter().max().unwrap())
    } else {
        format!("passes of equal length {l} but {d} distinct paths, more than a set of {l}")
    };
    out["refuted"]["consume"] = json!(format!("{why}: a permutation pass over the set touches each path once"));
    out["settles"] = json!("decided");
    out
}

/// What a set's reads of its files read, where they did not read each from the same places.
struct Parts {
    /// A number for each read's part, the path and where in it its data began: one of its own for
    /// a file that was mapped, whose parts the trace does not show.
    ids: Vec<u32>,
    /// The same, without a lane's touches of the part it touched last: a file's head tried several
    /// times over, or a read made again, is no second touch.
    anew: Vec<u32>,
    /// The path of each part, by its number, and the last place in it its data began.
    of: Vec<(u32, i64)>,
    mapped: bool,
    /// The parts begin on blocks, and are no longer than a reader that reads whole blocks (stdio)
    /// makes of several records in one.
    blocks: bool,
}

/// Where an open's reads began, and the last: a set's by `BeganAt`, a `within` site's by every read.
fn places_of(t: &Touch, within: bool) -> (u64, i64) {
    t.within.as_ref().filter(|_| within).map_or((t.began_at.offsets, t.began_at.last), |w| w.places)
}

/// Whether the opens that come back to a file of a `within` site read it from the places its first
/// open did, three in four of them (RC12), as passes over a data set do and the queries of a search
/// do not. The same queries run twice do too, and show no passes: a search's opens go back and forth
/// over the file or come back to its offsets, so three in four must do neither.
fn come_back_alike(touches: &[&Touch]) -> bool {
    let read_through = touches.iter().filter(|t| t.within.as_ref().is_some_and(|w| w.onward && w.few_again())).count();
    if 4 * read_through < 3 * touches.len() {
        return false;
    }
    let mut first: HashMap<u32, u64> = HashMap::default();
    let (mut back, mut alike) = (0, 0);
    for t in touches {
        let at = places_of(t, true).0;
        match first.get(&t.path) {
            Some(was) => (back, alike) = (back + 1, alike + usize::from(*was == at)),
            None => {
                first.insert(t.path, at);
            }
        }
    }
    4 * alike >= 3 * back
}

/// The parts of its files a set read (RC10), or None where each open of a path read it from the
/// same places: a path touched again for another part, as a loader that opens a shard for each
/// record touches it, is not the sample touched again. Where a file is opened several times in a
/// row, its header by an open of its own say, a lane's opens of it in a row are one read of it.
fn parts_read(touches: &[&Touch], within: bool) -> Option<Parts> {
    let mapped: HashSet<u32> = touches.iter().filter(|t| t.mapped).map(|t| t.path).collect();
    let mut first: HashMap<u32, u64> = HashMap::default();
    if mapped.is_empty() && touches.iter().all(|t| *first.entry(t.path).or_insert(places_of(t, within).0) == places_of(t, within).0) {
        return None;
    }
    let (mut reads, mut last): (Vec<(u32, Vec<u64>, i64, i64)>, HashMap<i64, usize>) = (vec![], HashMap::default());
    for t in touches {
        let (offsets, end) = places_of(t, within);
        match last.get(&t.lane) {
            Some(&i) if reads[i].0 == t.path => {
                reads[i].1.push(offsets);
                reads[i].3 = reads[i].3.max(end);
            }
            _ => {
                last.insert(t.lane, reads.len());
                reads.push((t.path, vec![offsets], t.lane, end));
            }
        }
    }
    // one file's opens are all in a row, whatever they are for
    if touches.len() * 2 < reads.len() * 3 || touches.iter().all(|t| t.path == touches[0].path) {
        reads = touches.iter().map(|t| { let (offsets, end) = places_of(t, within); (t.path, vec![offsets], t.lane, end) }).collect();
    }
    for r in &mut reads {
        r.1.sort_unstable();
        r.1.dedup();
    }
    let mut seen: HashMap<(u32, &[u64], usize), u32> = HashMap::default();
    let (mut ids, mut anew, mut of, mut before) = (vec![], vec![], vec![], HashMap::<i64, u32>::default());
    for (i, (path, at, lane, last)) in reads.iter().enumerate() {
        let n = seen.len() as u32;
        let id = *seen.entry((*path, at, if mapped.contains(path) { i + 1 } else { 0 })).or_insert(n);
        if id == n {
            of.push((*path, *last));
        }
        ids.push(id);
        if before.insert(*lane, id) != Some(id) {
            anew.push(id);
        }
    }
    let block = 1i64 << touches.iter().fold(0, |b, t| b | t.began_at.bits).trailing_zeros().min(40);
    let shortest = touches.iter().map(|t| t.began_at.shortest).min().unwrap_or(0);
    Some(Parts { ids, anew, of, mapped: !mapped.is_empty(), blocks: block >= 4096 && shortest < 3 * block })
}

impl Parts {
    /// What the parts show, and the touches that show it. A file's head or its foot, an index read
    /// once by each worker or for each record, comes again among parts that do not, and a few such
    /// repeats pass for a draw from many: a draw stands only where it does without the first and the
    /// last part of each file, unless those are most of what was read.
    fn judged(&self, lanes: usize) -> (Value, Vec<u32>) {
        let judge = |ids: &[u32]| selection_of(ids, &epochs_of(ids), lanes, None, &mut BTreeMap::new(), 0);
        let all = judge(&self.ids);
        if all["verdict"] != "choose" {
            return (all, self.ids.clone());
        }
        let mut ends: HashMap<u32, (i64, i64)> = HashMap::default();
        for &(path, at) in &self.of {
            let e = ends.entry(path).or_insert((at, at));
            *e = (e.0.min(at), e.1.max(at));
        }
        let end = |i: u32| {
            let (path, at) = self.of[i as usize];
            at == ends[&path].0 || at == ends[&path].1
        };
        let rest: Vec<u32> = self.anew.iter().copied().filter(|&i| !end(i)).collect();
        if rest.len() * 3 < self.anew.len() {
            return (all, self.ids.clone());
        }
        let by = judge(&rest);
        match by["verdict"].as_str() {
            Some("choose") => (all, self.ids.clone()),
            _ => (by, rest),
        }
    }
}

/// Whether each lane came to its one file once (RC10): by one open, or by a second while the first
/// was held, as safetensors makes them, one for the header and one for the tensors.
fn come_to_once(touches: &[&Touch]) -> bool {
    let mut held: HashMap<i64, (i64, usize)> = HashMap::default();
    touches.iter().all(|t| {
        let h = held.entry(t.lane).or_insert((t.last, 0));
        h.1 += 1;
        h.1 == 1 || h.1 == 2 && t.t <= h.0
    })
}

/// A selection that came out a draw of files, or passes over one file, by what its opens read of
/// them (RC10): a draw stands where the parts come again as a draw's do too; else what the parts
/// show, which a file that comes again for another part is not against. Over one file (nanoGPT's
/// `get_batch`, a memory map made for each batch) every touch is a pass, whatever it reads, so its
/// parts may show that it was not, but never decide a draw.
fn selection_by_parts(files: Value, d: usize, parts: &Parts, lanes: usize) -> Value {
    let (by, ids) = parts.judged(lanes);
    let (k, n) = (ids.len(), ids.iter().collect::<HashSet<_>>().len());
    if by["verdict"] == "choose" && !parts.blocks && files["verdict"] == "choose" {
        return files;
    }
    let mut out = json!({"verdict": "undecided", "consistent": ["consume", "choose"], "refuted": {}, "consume": {"epoch": d}});
    let source = "the application's sampler, or the trace of a second whole pass";
    if parts.mapped {
        out["settles"] = json!("the application's source: its files were mapped, which shows no part of them read, and a file that comes again may be opened for another record, or drawn again");
        return out;
    }
    (out["parts"], out["consume"]) = (json!(n), by["consume"].clone());
    if by["verdict"] == "choose" && !parts.blocks {
        // a part of one file that holds several records is read again for each, and no count of
        // one file's few parts tells that from a draw
        out["settles"] = json!(format!("the application's source: {k} reads of its one file read {n} parts of it, and a part that comes again may be read for each record it holds (`consume`), or its record drawn again (`choose`)"));
        return out;
    }
    if by["verdict"] == "choose" {
        out["settles"] = json!(format!("the application's source: {k} reads of its files read {n} parts of them, blocks that may each hold several records, so neither a file nor a block that comes again shows a record drawn again"));
        return out;
    }
    for f in ["verdict", "consistent"] {
        out[f] = by[f].clone();
    }
    if let Some(why) = by["refuted"]["choose"].as_str() {
        out["refuted"]["choose"] = json!(format!("by the parts of its files it read, each a path and where in it: {}", why.replace("paths", "parts")));
    }
    out["settles"] = if by["verdict"] == "undecided" { {
        let or = if out["refuted"]["choose"].is_null() { " (`consume`), or drawn again and read elsewhere (`choose`)" } else { "" };
        json!(format!("{source}: {k} reads of its files read {n} parts of them, so a file that comes again may be opened for another record{or}"))
    } } else { json!("decided") };
    out
}

/// Where most of `ids` were touched the same number of times, two or more, the rest fewer, and a
/// draw touches so many alike less than once in 1,000,000: why no draw with replacement made them. A loader that
/// reads a whole file, or a row group, for each record of it touches each as often as it has
/// records, but the last of a file, which has fewer (RC10).
fn alike_but_a_few(ids: &[u32]) -> Option<String> {
    let (mut times, mut alike): (HashMap<u32, u64>, BTreeMap<u64, usize>) = Default::default();
    ids.iter().for_each(|&i| *times.entry(i).or_insert(0) += 1);
    times.values().for_each(|&c| *alike.entry(c).or_insert(0) += 1);
    let (&c, &m) = alike.iter().max_by_key(|a| a.1)?;
    if c < 2 || alike.keys().last() != Some(&c) {
        return None;
    }
    // at the rate that gives `c` the best chance, and no less likely than Chernoff's bound says
    let l = rate_of(c as f64);
    let q = (c as f64 * l.ln() - ln_fact(c)).exp() / f64::exp_m1(l);
    let (d, share) = (times.len() as f64, m as f64 / times.len() as f64);
    let apart = share * (share / q).ln() + if share < 1.0 { (1.0 - share) * ((1.0 - share) / (1.0 - q)).ln() } else { 0.0 };
    (share > q && (-d * apart).exp() < 1e-6).then(|| format!("{m} of {} touched {c} times each, as a draw with replacement touches so many alike with probability below 1e-06", times.len()))
}

/// Adjacent pairs of `seqs` by rank: how many, how many ascend, how many step by one, and the
/// positive steps' counts.
fn pair_stats<'a>(seqs: impl IntoIterator<Item = &'a Vec<u32>>, ranks: &HashMap<u32, i64>) -> (i64, i64, i64, BTreeMap<i64, i64>) {
    let (mut pairs, mut asc, mut one, mut steps) = (0i64, 0i64, 0i64, BTreeMap::new());
    for e in seqs {
        for w in e.windows(2) {
            pairs += 1;
            let delta = ranks[&w[1]] - ranks[&w[0]];
            asc += i64::from(delta > 0);
            one += i64::from(delta == 1);
            if delta > 0 {
                *steps.entry(delta).or_insert(0) += 1;
            }
        }
    }
    (pairs, asc, one, steps)
}

/// The pairs past which a shuffle is no longer in doubt: an order of another kind makes one of
/// `p_shuffled`'s chances small long before.
const MANY_PAIRS: i64 = 40;

/// The chance below which an order is no shuffle's: far below `P_REFUTE`, since what else it is
/// the trace does not say.
const P_ORDERED: f64 = 1e-4;

/// The two commonest steps forward, the smaller ones among equals, and their counts. Of a scan split
/// by the batch, the step within a batch and the skip to the next.
fn two_steps(steps: &BTreeMap<i64, i64>) -> ((i64, i64), (i64, i64)) {
    let most = |but: i64| steps.iter().filter(|(&k, _)| k != but).fold((0i64, 0i64), |best, (&k, &c)| if c > best.1 { (k, c) } else { best });
    let first = most(0);
    (first, most(first.0))
}

/// The verdict of pairs: `sequential` when nine in ten step by one step (`step`, 1 a scan of
/// the set, more a lane's share of a scan split among lanes), or by that and one larger, its `skip`
/// (a scan split among lanes by the batch, or among ranks and then so, RC13), and none goes back, as the steps between shuffled
/// blocks of neighbours do (but those `begun_again` counts); undecided where nine in ten step by one
/// step and some go back, or where
/// so few skips would all go forward by chance, each as a coin falls (RC9); `other` where a shuffle
/// all but never makes the ascents, the turns, or the commonest step they have (`p_shuffled`, less than
/// `P_ORDERED`), steps an earlier pass had already left out (RC13), undecided where it is so by those
/// alone; `permuted` where it does so `P_REFUTE` of the time or more, or the pairs are
/// more than `MANY_PAIRS`; else undecided (RC5: until then a share of ascents near a half was a
/// shuffle, as two scans in turn have, and any share was near it below ten pairs).
fn order_verdict(out: &mut Value, (pairs, asc, one, steps): (i64, i64, i64, BTreeMap<i64, i64>), again: impl Fn(i64) -> i64, p: impl Fn(bool) -> f64) {
    let ratio = |x: i64| if pairs > 0 { json!(x as f64 / pairs as f64) } else { Value::Null };
    out["pairs"] = json!(pairs);
    out["ascending"] = ratio(asc);
    out["step_of_one"] = ratio(one);
    if pairs < 8 {
        out["verdict"] = json!("undecided");
        out["settles"] = json!("at least 8 consecutive touches within one pass");
        return;
    }
    // the commonest step, the smallest among equals
    let (step, n) = steps.iter().fold((0i64, 0i64), |best, (&k, &c)| if c > best.1 { (k, c) } else { best });
    if n as f64 / pairs as f64 >= 0.9 {
        let back = pairs - asc - again(step);
        if back == 0 {
            out["verdict"] = json!("sequential");
            out["step"] = json!(step);
        } else {
            out["verdict"] = json!("undecided");
            out["settles"] = json!(format!("the application's source: {back} of {pairs} steps go back, other than to begin the scan again: a scan of several pieces out of their order does so, and blocks of neighbours read in a shuffled order"));
        }
        return;
    }
    // a batch in a row and a skip over the other workers' (RC9): steps of one, or of the ranks, and of one other
    let ((step, n), (skip, m)) = two_steps(&steps);
    if (n + m) as f64 / pairs as f64 >= 0.9 && asc + again(step) == pairs {
        if 0.5f64.powi((asc - n) as i32) < P_REFUTE {
            out["verdict"] = json!("sequential");
            out["step"] = json!(step.min(skip));
            out["skip"] = json!(step.max(skip));
        } else {
            out["verdict"] = json!("undecided");
            out["settles"] = json!(format!("five or more skips: blocks of neighbours read in a shuffled order go forward at each of {} by chance", asc - n));
        }
        return;
    }
    let all = p(false);
    if all < P_ORDERED && p(true) >= P_ORDERED {
        out["verdict"] = json!("undecided");
        out["settles"] = json!("the application's source: the same files follow one another pass after pass, as they do in an order shuffled once and kept (a validation split's, a shuffle of one seed) and in a sort the trace does not show");
    } else if all < P_ORDERED {
        out["verdict"] = json!("other");
        out["note"] = json!("neither a scan (steps of one) nor a permutation (its ascents, its turns, or a step it repeats are not a shuffle's): interleaved scans, or a sort the trace does not show");
    } else if all >= P_REFUTE || pairs > MANY_PAIRS {
        out["verdict"] = json!("permuted");
    } else {
        out["verdict"] = json!("undecided");
        out["settles"] = json!(format!("more than {MANY_PAIRS} consecutive touches within the passes: a shuffle makes ascents, turns, or a repeated step like these with probability {}", fmt_g(all, 2)));
    }
}

/// How many steps back in a lane's passes a scan of step `step` takes (RC9): from its last path to
/// its first, each to within a step, and then up to where it had begun, as a scan begun again inside
/// a pass does (resumed midway, a first file missing in an epoch, files opened twice); or from or to
/// one path alone, out of its turn (a rank's share padded with the set's first file). Blocks of
/// neighbours in a shuffled order take others. A climb from the beginning to the end that another
/// follows from another file (RC13) is a scan begun again only where the set was, a path of the second
/// read before by some lane (threads whose shares move from pass to pass). Where no lane had read
/// any, the scan goes on to other files: rounds over folders, the first file of each and then the
/// second, or every other file and then the rest. Nor is a step back a scan's where the set was
/// read less than half as often during the climb before it as it has files between that climb's ends: a round
/// reads one file a folder. `at` is where each touch lies among the set's, and
/// `first_read` where each path's first does.
fn begun_again(passes: &[Vec<u32>], at: &[usize], ranks: &HashMap<u32, i64>, first_read: &HashMap<u32, usize>, step: i64) -> i64 {
    let of: Vec<u32> = passes.concat();
    let all: Vec<i64> = of.iter().map(|p| ranks[p]).collect();
    let (Some(lo), Some(hi)) = (all.iter().min(), all.iter().max()) else { return 0 };
    // where the climb each touch is in began, and where it ends
    let (mut from, mut to) = (all.clone(), all.clone());
    for i in 1..all.len() {
        if all[i] >= all[i - 1] {
            from[i] = from[i - 1];
        }
    }
    for i in (1..all.len()).rev() {
        if all[i] >= all[i - 1] {
            to[i - 1] = to[i];
        }
    }
    let next = |i: usize| i + 1 < all.len() && (1..=step).contains(&(all[i + 1] - all[i]));
    let alone = |i: usize| !next(i) && !(i > 0 && next(i - 1));
    let end = |i: usize| (i + 1..all.len()).find(|&j| all[j] < all[j - 1]).unwrap_or(all.len());
    // the climb that ends before `i`, but for a last path alone: the set was read at least half
    // as often meanwhile as it has files there
    let climbed = |i: usize| {
        let start = (1..i).rev().find(|&j| all[j] < all[j - 1]).unwrap_or(0);
        let last = if i - 1 > start && alone(i - 1) { i - 2 } else { i - 1 };
        2 * (at[i] - at[start]) as i64 >= all[last] - all[start]
    };
    let (mut n, mut first) = (0, 0);
    for e in passes {
        for i in first + 1..first + e.len() {
            let (a, b) = (all[i - 1], all[i]);
            let round = hi - a < step && b - lo < step && to[i] + step >= from[i - 1];
            let round = round && (from[i - 1] - lo >= step || from[i - 1] == b || (i..end(i)).any(|j| first_read[&of[j]] < at[i]));
            n += i64::from(b < a && climbed(i) && (round || alone(i - 1) || alone(i)));
        }
        first += e.len();
    }
    n
}

/// The passes, each cut at every step that an earlier one took, from the same path to the same (RC13).
fn first_steps(passes: &[Vec<u32>]) -> Vec<Vec<Vec<u32>>> {
    let mut seen = HashSet::default();
    passes.iter().map(|e| e.chunk_by(|&a, &b| seen.insert((a, b))).map(<[u32]>::to_vec).collect()).collect()
}

/// A set's order (G24, 2026-12-17): each lane's, over the lane's own passes (a pass ends where
/// the lane touches a path again), so lanes that each scan their share read as the scans they
/// are; the lanes' interleaving, the merged passes' order, is the run's, shown as `merged` and
/// never the verdict.
///
/// The chance that shuffles made the passes is taken twice, the second time over their steps taken
/// for the first time alone (`first_steps`, RC13): a pass in the order of the one before is no
/// shuffle of its own, and no evidence of its own.
fn order_of(lanes: &[Vec<u32>], at: &[Vec<usize>], merged: &[Vec<u32>], ranks: &HashMap<u32, i64>, first_read: &HashMap<u32, usize>) -> Value {
    let by_lane: Vec<Vec<Vec<u32>>> = lanes.iter().map(|l| epochs_of(l)).collect();
    let again = |step: i64| by_lane.iter().zip(at).map(|(e, at)| begun_again(e, at, ranks, first_read, step)).sum();
    let own = by_lane.concat();
    let mut out = json!({});
    let ranked = |v: &[Vec<u32>], anew: bool| {
        let passes = if anew { first_steps(v) } else { v.iter().map(|e| vec![e.clone()]).collect() };
        p_shuffled(&passes.iter().map(|e| e.iter().map(|c| c.iter().map(|p| ranks[p]).collect()).collect()).collect::<Vec<_>>())
    };
    order_verdict(&mut out, pair_stats(&own, ranks), again, |anew| ranked(&own, anew));
    out["lanes"] = json!(lanes.len());
    let mut m = json!({});
    let all: Vec<usize> = (0..merged.iter().map(Vec::len).sum()).collect();
    order_verdict(&mut m, pair_stats(merged, ranks), |step| begun_again(merged, &all, ranks, first_read, step), |anew| ranked(merged, anew));
    for k in ["settles", "note"] {
        m.as_object_mut().unwrap().remove(k);
    }
    out["merged"] = m;
    out
}

/// A set's order by whichever sort of its names it is a scan of (RC12): the numbers in them as numbers
/// (`natural_cmp`), or the names as text, whole paths as Python's `sorted(glob(...))` has them or each
/// directory's in turn as `ImageFolder` and a sorted `os.walk` do (`f.10` before `f.2`), then said
/// (`sorted`). The text is taken only where its steps are a scan's and the numbers' are not, or go back
/// more often: an order that is no scan is judged by the numbers alone, and no shuffle twice.
fn order_by_name(tp: &Template, lanes: &[Vec<u32>], at: &[Vec<usize>], merged: &[Vec<u32>], paths: &[u32]) -> Value {
    let names = |p: &u32| tp.paths[*p as usize].as_str();
    let mut sorted: Vec<u32> = paths.iter().copied().collect::<HashSet<_>>().into_iter().collect();
    sorted.sort_by(|a, b| natural_cmp(names(a), names(b)));
    let ranks_of = |sorted: &[u32]| -> HashMap<u32, i64> { sorted.iter().enumerate().map(|(i, &p)| (p, i as i64)).collect() };
    let mut first_read: HashMap<u32, usize> = HashMap::default();
    paths.iter().enumerate().for_each(|(i, &p)| _ = first_read.entry(p).or_insert(i));
    let mut out = order_of(lanes, at, merged, &ranks_of(&sorted), &first_read);
    let own: Vec<Vec<u32>> = lanes.iter().flat_map(|l| epochs_of(l)).collect();
    let mut seen = vec![sorted.clone()];
    for dirs in [false, true] {
        sorted.sort_by(|a, b| if dirs { names(a).split('/').cmp(names(b).split('/')) } else { names(a).cmp(names(b)) });
        if seen.contains(&sorted) {
            continue;
        }
        let ranks = ranks_of(&sorted);
        let (pairs, asc, _, steps) = pair_stats(&own, &ranks);
        let ((step, n), (_, m)) = two_steps(&steps);
        // the steps of a scan, or of one that lanes split by the batch
        let scan = 10 * n >= 9 * pairs || 10 * (n + m) >= 9 * pairs && asc + lanes.iter().zip(at).map(|(l, at)| begun_again(&epochs_of(l), at, &ranks, &first_read, step)).sum::<i64>() == pairs;
        if pairs >= 8 && scan && (out["verdict"] != "sequential" || asc as f64 / pairs as f64 > out["ascending"].as_f64().unwrap_or(0.0)) {
            let text = order_of(lanes, at, merged, &ranks, &first_read);
            if text["verdict"] == "sequential" || out["verdict"] != "sequential" {
                out = text;
                out["sorted"] = json!("text");
            }
        }
        seen.push(sorted.clone());
    }
    out
}

/// How a set's lanes share its paths: `one_lane`, `disjoint` (no path touched by two lanes),
/// `same` (every lane every path), or `overlapping`; with each lane's touches, which follow
/// the run where lanes take work as they free (G27).
fn shares_of(lanes: &[Vec<u32>]) -> Value {
    let sets: Vec<HashSet<u32>> = lanes.iter().map(|l| l.iter().copied().collect()).collect();
    let verdict = if sets.len() <= 1 {
        "one_lane"
    } else if sets.iter().map(HashSet::len).sum::<usize>() == sets.iter().flatten().collect::<HashSet<_>>().len() {
        "disjoint"
    } else if sets.iter().all(|x| *x == sets[0]) {
        "same"
    } else {
        "overlapping"
    };
    json!({"lanes": lanes.len(), "verdict": verdict, "touches": lanes.iter().map(Vec::len).collect::<Vec<_>>()})
}

/// Paths in their natural order (G24): by their fields as `split` reads them, a number as the
/// number it is (`f.10` after `f.9`, zero-padded or not) and a hex key as its text; paths of
/// different keys by their text.
fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let ((ka, fa), (kb, fb)) = (split(a), split(b));
    if ka != kb {
        return a.cmp(b);
    }
    let num = |t: &str| t.trim_start_matches('0').len();
    for (&(ha, x), &(_, y)) in fa.iter().zip(&fb) {
        let c = if ha { x.cmp(y) } else { num(x).cmp(&num(y)).then(x.trim_start_matches('0').cmp(y.trim_start_matches('0'))).then(x.len().cmp(&y.len())) };
        if c.is_ne() {
            return c;
        }
    }
    std::cmp::Ordering::Equal
}

fn size_of(touches: &[&Touch]) -> Value {
    if touches.iter().any(|t| t.mapped) {
        return json!({"verdict": "undecided", "settles": "the application's source: its files were mapped, and a mapped range says what may be read, not what was (a capture with --source ebpf counts the pages touched)"});
    }
    let totals: Vec<i64> = touches.iter().map(|t| t.bytes[0] + t.bytes[1]).collect();
    if totals.iter().all(|&b| b == totals[0]) {
        return json!({"verdict": "constant", "bytes": totals[0]});
    }
    let mut by_path: HashMap<u32, HashSet<i64>> = HashMap::default();
    let mut seen: HashMap<u32, u64> = HashMap::default();
    let mut order = Vec::new();
    for (t, b) in touches.iter().zip(&totals) {
        by_path.entry(t.path).or_default().insert(*b);
        let c = seen.entry(t.path).or_insert(0);
        if *c == 0 {
            order.push(t.path);
        }
        *c += 1;
    }
    let repeated: Vec<u32> = order.into_iter().filter(|p| seen[p] > 1).collect();
    if repeated.is_empty() {
        return json!({"verdict": "undecided", "settles": "a repeat of a path: the same bytes again is a size per path, other bytes a draw per open"});
    }
    let differing = repeated.iter().filter(|p| by_path[p].len() > 1).count();
    if differing > 0 {
        return json!({"verdict": "drawn", "paths_with_differing_bytes": differing, "repeated_paths": repeated.len()});
    }
    // the chance that a size drawn at every open, from sizes as common as the paths' own, agrees
    // at each repeat (RC5: until then one repeat decided, of two sizes a coin's toss)
    let mut sizes: HashMap<i64, u64> = HashMap::default();
    for &b in by_path.values().flatten() {
        *sizes.entry(b).or_insert(0) += 1;
    }
    let p = p_agree(&sizes.values().copied().collect::<Vec<_>>(), &repeated.iter().map(|p| seen[p]).collect::<Vec<_>>());
    if p >= P_REFUTE {
        return json!({"verdict": "undecided", "repeated_paths": repeated.len(), "settles": format!("more repeats of a path: {} read the same bytes again, as sizes drawn per open from those seen do with probability {}", repeated.len(), fmt_g(p, 2))});
    }
    json!({"verdict": "per-path", "repeated_paths": repeated.len()})
}

// ---------------------------------------------------------------- the site kinds (§3.88, revised 2026-10-30)
//
// A site is what the digest judges: a template, or, where a template is two phases, the opens of
// one of them (`phase` `write` or `read`). Five kinds: a `set`, opened twice or more and read (a
// sample set: selection, order, size); `keyed`, its writes and reads interleaving within the trace
// (a KV cache: keys, hits, the lag from a key's write to its reads, where the keys came from; a hex
// field in the name only supports it); `bulk_write`, opened twice or more and only written, or the
// writes of a template whose writes all come before its reads or after a restore (a checkpoint, an
// index build: its saves, every field of the name, rewrites, syncs, retention, and whether it is a
// checkpoint); `restore`, reads before a template's first write of paths it never writes, starting
// in the trace's first quarter (a load of an earlier checkpoint; later, they are a reader), or those
// of a job started again in the trace, from a save of its own (`resumes_of`, RC12); `within`,
// one open read at many offsets (an index traversal: reuse, skew, runs), or the opens that do so,
// which over several files have a set's questions and facts too (RC12). Each kind has its facts
// (what a person knows about the scale) and its questions. All the writes before all the reads is
// two phases, a bulk write and a reader; a trace is otherwise one phase (finding phases within it
// is brief item 51).

pub const FACT_NAMES: [&str; 7] = ["candidates", "passes", "keys", "requests", "size", "keep", "writers"]; // plus values:<field>

fn fact_ask(name: &str) -> &'static str {
    match name {
        "candidates" => "How many files of this kind does the application have at the scale it runs?",
        "passes" => "How many passes over them will the benchmark run?",
        "keys" => "How many distinct keys does the application hold at the scale it runs (its pool)?",
        "requests" => "How many requests will the benchmark serve?",
        "size" => "How large is this file at the scale the application runs, in bytes?",
        "keep" => "How many saves of this kind does the application keep (its retention policy)?",
        "writers" => "How many processes write each save at the scale the application runs (plain DDP: rank 0 alone)?",
        "items" => "How many items of this kind does the application make or touch at the scale it runs?",
        _ => "",
    }
}

const BULK_PASSES: &str = "How many times will the benchmark write this kind of file (checkpoints, builds)?";
const WITHIN_REQUESTS: &str = "How many queries will the benchmark run?";
/// The same of a site that may be a data set as well (`Part::as_set`).
const WITHIN_SET_REQUESTS: &str = "How many queries will the benchmark run, where its files are searched as an index is? Enter where nothing queries them.";

fn ask(q: &str) -> &'static str {
    match q {
        "selection" => "Does the application revisit a sample within one pass over the set (a draw with replacement), or touch each exactly once per pass (a permutation)?",
        "size" => "Is the number of bytes read from a file a property of the file (its size), or chosen per access?",
        "order" => "Within a pass, does the application take the files in their sorted order, or in a shuffled one?",
        "origin" => "The trace reads keys it never wrote. Were they written by an earlier run of the application (a warm cache), or by another process the trace does not cover?",
        "reuse" => "Is a key read again after its first read (a request repeating a prefix, a neighbor found again), or is each key read once?",
        "skew" => "Are the offsets read spread evenly over the file, or do a few parts of it take most of the reads?",
        "memory" => "Does this file fit in memory at the scale the application runs, so that reads after the first hit the page cache, or does it exceed it?",
        "dependency" => "Does each read's offset depend on what the previous read returned (a graph walk, a tree descent), or are the offsets independent of one another?",
        "label" => "Is this kind of file a checkpoint (the application's state, written to survive a failure and read back only after one), or output (an index build, a dataset, results)?",
        _ => "",
    }
}

/// Every question, in the order a site's kinds ask them.
pub const QUESTIONS: [&str; 9] = ["selection", "size", "order", "origin", "reuse", "skew", "memory", "dependency", "label"];

/// The candidate answers of a question.
pub fn candidates_of(q: &str) -> Option<[&'static str; 2]> {
    Some(match q {
        "selection" => ["consume", "choose"],
        "size" => ["per-path", "drawn"],
        "order" => ["sequential", "permuted"],
        "origin" => ["earlier_run", "other_writer"],
        "reuse" => ["once", "repeated"],
        "skew" => ["uniform", "skewed"],
        "memory" => ["fits", "exceeds"],
        "dependency" => ["dependent", "independent"],
        "label" => ["checkpoint", "output"],
        _ => return None,
    })
}

/// The questions of a site of `kind`; a `within` site that is judged `as_set` too has a set's
/// after its own.
fn questions_of(kind: &str, as_set: bool) -> &'static [&'static str] {
    match kind {
        "within" if as_set => &["skew", "memory", "dependency", "selection", "size", "order"],
        "set" => &["selection", "size", "order"],
        "keyed" => &["origin", "reuse", "size"],
        "bulk_write" => &["label", "size"],
        "restore" => &["size"],
        "metadata" => &[],
        _ => &["skew", "memory", "dependency"],
    }
}

/// The questions of a document's site.
fn site_questions(s: &Value) -> &'static [&'static str] {
    questions_of(s["kind"].as_str().unwrap_or(""), s.get("selection").is_some())
}

/// The kind of site `s`, where another site of its template and phase `has` what an answer names
/// too (a set and a `within` over several files, RC12): an item or an answer then says which.
pub(crate) fn kind_if_two(sites: &[Value], s: &Value, has: &dyn Fn(&Value) -> bool) -> Option<Value> {
    let two = sites.iter().filter(|o| o["template"] == s["template"] && o["phase"] == s["phase"] && has(o)).count() > 1;
    two.then(|| s["kind"].clone())
}

fn at_scale(q: &str) -> &'static str {
    match q {
        "size" => "the op multiset is the same in distribution; which file gets which bytes differs",
        "order" => "the op multiset is the same; the order within a pass differs, which read-ahead sees",
        "origin" => "a warm cache serves hits the benchmark must first write; another writer is a second actor the abstract must model",
        "reuse" => "a key read again is a hit the pool must hold; keys read once make the pool a write-once log",
        "skew" => "a skewed spread keeps a hot set in the page cache at scale; a uniform one does not",
        "memory" => "a file that fits is read from storage once; one that exceeds memory is read from storage at every query",
        "dependency" => "a dependent walk is a chain of reads each waiting on the last; independent offsets can be issued together",
        "label" => "a checkpoint is saved at an interval, its saves kept or deleted by a retention policy, and read only after a failure; output is written once per build",
        _ => "",
    }
}

const LABEL_SETTLES: &str = "not from a trace: the application's documentation or its record (a checkpoint holds its state and is read back only after a failure)";

/// A site's opens: a template's, or one phase's of a template that is two (`phase`).
struct Part {
    tpl: usize,
    kind: &'static str,
    phase: Option<&'static str>,
    touches: Vec<usize>,
    read_after: bool,
    restored: usize,
    /// How many starts of a job after its first loaded a save of an earlier one (`resumes_of`).
    resumed: usize,
    bulk: Option<Value>,
    /// Its opens are judged as a set's: a `set`, and a `within` site over two files or more, which
    /// may be an index of several files or a data set read in passes, some columns of each file
    /// say (RC12). Which file is opened and where in it the reads fall are two questions.
    as_set: bool,
}

fn is_within(tp: &Template, touches: &[usize]) -> bool {
    touches.len() == 1 && {
        let t = &tp.touches[touches[0]];
        t.ndata >= WITHIN_MIN_READS && t.positioned
    }
}

impl Part {
    fn new(tp: &Template, kind: &'static str, phase: Option<&'static str>, touches: Vec<usize>, read_after: bool, restored: usize) -> Part {
        Part::of_starts(tp, kind, phase, touches, read_after, restored, 0)
    }

    fn of_starts(tp: &Template, kind: &'static str, phase: Option<&'static str>, touches: Vec<usize>, read_after: bool, restored: usize, resumed: usize) -> Part {
        let as_set = kind == "set" || kind == "within" && touches.iter().any(|&i| tp.touches[i].path != tp.touches[touches[0]].path);
        let mut p = Part { tpl: tp.id, kind, phase, touches, read_after, restored, resumed, bulk: None, as_set };
        if kind == "bulk_write" {
            p.bulk = Some(bulk_of(tp, &p));
        }
        p
    }

    fn paths<'a>(&'a self, tp: &'a Template) -> impl Iterator<Item = u32> + 'a {
        self.touches.iter().map(|&i| tp.touches[i].path)
    }

    fn touches<'a>(&self, tp: &'a Template) -> Vec<&'a Touch> {
        self.touches.iter().map(|&i| &tp.touches[i]).collect()
    }

    fn asks(&self, q: &str) -> bool {
        questions_of(self.kind, self.as_set).contains(&q)
    }

    fn has_fact(&self, name: &str) -> bool {
        facts_of(self).iter().any(|(n, _)| n == name)
    }
}

/// Of the sites that have the question or the fact an answer names, those it means: where it names
/// no kind, one that had it before a `within` site had a `set`'s (RC12), if there is one, so that
/// an answers file of before means what it did.
fn meant<'p>(having: Vec<&'p Part>, a: &Value) -> Vec<&'p Part> {
    let newly = |p: &Part| p.kind == "within" && if a.get("fact").is_some() { a["fact"] == "candidates" || a["fact"] == "passes" } else { a["question"] == "selection" || a["question"] == "size" || a["question"] == "order" };
    let before: Vec<&Part> = having.iter().copied().filter(|p| !newly(p)).collect();
    if a.get("kind").is_some() || before.is_empty() { having } else { before }
}

fn half(tp: &Template, kind: &'static str, phase: &'static str, touches: Vec<usize>, read_after: bool, restored: usize) -> Vec<Part> {
    if kind == "set" && touches.len() >= 2 {
        return reads_apart(tp, Some(phase), touches, restored);
    }
    // a restore of one file is one, at however many positions it is read (RC9), where it read it
    // whole; a part's restore reads as a search, which the within site says (`restored`)
    let whole = |i: usize| tp.touches[i].within.as_ref().is_none_or(|w| w.whole(tp.touches[i].bytes[0], w.span));
    if touches.len() >= 2 || kind == "restore" && touches.first().is_some_and(|&i| whole(i)) {
        return vec![Part::new(tp, kind, Some(phase), touches, read_after, restored)];
    }
    if kind != "bulk_write" && is_within(tp, &touches) {
        return vec![Part::new(tp, "within", Some(phase), touches, false, restored)];
    }
    vec![]
}

/// A set's opens, those that read at many positions apart (G20): a `within` site of their own,
/// and the rest a set where two or more are left. Those that read their file whole as a loader does
/// (`torch.load`, an `.npz`, `h5py`) are the set's, all of them or none (RC11): where three in four
/// of the files read at many positions were read whole, and half or more of the opens that read
/// them so went `onward`. One population's opens lie on both sides of any limit (Parquet's column
/// chunks, read on Arrow's threads), so no open is judged by its order alone but one `strewn`.
fn reads_apart(tp: &Template, phase: Option<&'static str>, touches: Vec<usize>, restored: usize) -> Vec<Part> {
    // how far into each file any of them read: an open that read a file's beginning read no whole file
    let mut size: HashMap<u32, i64> = HashMap::default();
    for t in touches.iter().map(|&i| &tp.touches[i]) {
        size.entry(t.path).and_modify(|s| *s = t.span.max(*s)).or_insert(t.span);
    }
    let many = |t: &Touch| t.within.is_some() && t.bytes[1] == 0 && t.bytes[0] > 0;
    let whole = |t: &Touch| many(t) && t.within.as_ref().is_some_and(|w| w.whole(t.bytes[0], size[&t.path]) && !w.strewn);
    let files = |of: &dyn Fn(&Touch) -> bool| touches.iter().map(|&i| &tp.touches[i]).filter(|t| of(t)).map(|t| t.path).collect::<HashSet<u32>>().len();
    let wholes: Vec<&Within> = touches.iter().map(|&i| &tp.touches[i]).filter(|t| whole(t)).filter_map(|t| t.within.as_deref()).collect();
    let scans = 4 * files(&whole) >= 3 * files(&many) && 2 * wholes.iter().filter(|w| w.onward).count() >= wholes.len();
    let (mut within, mut rest): (Vec<usize>, Vec<usize>) = touches.iter().partition(|&&i| many(&tp.touches[i]) && !(scans && whole(&tp.touches[i])));
    if rest.len() < 2 {
        (within, rest) = touches.iter().partition(|&&i| many(&tp.touches[i]));
    }
    if within.is_empty() {
        return vec![Part::new(tp, "set", phase, touches, false, 0)];
    }
    let mut out = vec![];
    if rest.len() >= 2 {
        out.push(Part::new(tp, "set", phase, rest, false, 0));
    }
    out.push(Part::new(tp, "within", phase, within, false, restored));
    out.sort_by_key(|p| p.touches.iter().map(|&i| tp.touches[i].t).min());
    out
}

/// Of the opens of a template whose data went one way, those that moved some, and one that found or
/// made an empty file: a read at a file's end, or an open that made a file no open wrote. An open
/// for a stat, an fsync, an advice, or a copy in the kernel is no save and no sample's read (RC6).
fn moving(tp: &Template, touches: &[usize]) -> Vec<usize> {
    let moved = |u: &Touch| u.bytes != [0, 0];
    let held: HashSet<u32> = touches.iter().map(|&i| &tp.touches[i]).filter(|u| moved(u)).map(|u| u.path).collect();
    let empty = |u: &Touch| !held.contains(&u.path) && if tp.bytes[1] > 0 { u.makes } else { u.ndata > 0 };
    touches.iter().copied().filter(|&i| moved(&tp.touches[i]) || empty(&tp.touches[i])).collect()
}

/// Whether a template written and read is a job's saves, the job started again in the trace (RC12): of
/// its starts, processes that came once every one of the start before had ended, how many loaded a save
/// of an earlier start, one or more of them then writing their own; and whether a start that wrote
/// nothing read more than one save, as an evaluation of them all does. A save is one file, or all the
/// files written so far that one field's value names (`step-40/`, `iter_40_`), another naming others.
/// None, a keyed store, where anything else shows: a read after the start's own first write, a path
/// written once it was read, more than one save read by a start that writes, as a cache's hits and a
/// merge's inputs are, or one older than the last two (the last may be cut short); a hex field of more
/// values than starts, a key's hash; or no start that wrote two saves, of those that loaded one and
/// those loaded from, as of steps that each take the last one's output.
fn resumes_of(tp: &Template, w: &[usize], r: &[usize]) -> Option<(usize, bool)> {
    let (saves, margin) = saves_of(tp, &w.iter().map(|&i| &tp.touches[i]).collect::<Vec<_>>());
    if tp.untimed && !(tp.seconds && margin >= WHOLE_MARGIN) {
        return None;
    }
    let mut order: Vec<(i64, usize, bool)> = w.iter().map(|&i| (tp.touches[i].t, i, true)).chain(r.iter().map(|&i| (tp.touches[i].t, i, false))).collect();
    order.sort_unstable();
    let (mut starts, mut end): (Vec<Vec<(usize, bool)>>, i64) = (vec![], i64::MIN);
    for (t, i, wrote) in order {
        if starts.is_empty() || end < told(t, tp.untimed) {
            starts.push(vec![]);
        }
        end = end.max(tp.touches[i].process.1);
        starts.last_mut().unwrap().push((i, wrote));
    }
    if starts.len() < 2 || tp.fields_over(w.iter().map(|&i| tp.touches[i].path)).iter().any(|f| f.hex && f.values.len() > starts.len()) {
        return None;
    }
    let mut saved: HashMap<u32, Vec<usize>> = HashMap::default(); // path -> the saves that wrote it
    for (k, s) in saves.iter().enumerate() {
        s.paths.iter().for_each(|p| saved.entry(*p).or_default().push(k));
    }
    let fields: HashMap<u32, Vec<&str>> = w.iter().map(|&i| tp.touches[i].path).map(|p| {
        let name = &tp.paths[p as usize];
        let split = if tp.text.is_empty() { split_fans(name, &tp.fans).1 } else { split_tmp(name, &tp.fans).expect("a path of this template").1 };
        (p, split.into_iter().map(|(_, v)| v).collect())
    }).collect();
    // what each start wrote; and how many saves those are, told apart by field `f`, else by their bursts
    let wrote_by: Vec<HashSet<u32>> = starts.iter().map(|s| s.iter().filter(|x| x.1).map(|x| tp.touches[x.0].path).collect()).collect();
    let several = |k: usize, f: Option<usize>| match f {
        Some(f) => wrote_by[k].iter().map(|p| fields[p][f]).collect::<HashSet<_>>().len() > 1,
        None => saves.iter().filter(|s| s.paths.iter().any(|p| wrote_by[k].contains(p))).count() > 1,
    };
    let (mut read, mut resumed, mut shown, mut others) = (HashSet::<u32>::default(), 0, false, false);
    for (n, s) in starts.iter().enumerate() {
        let begun = tp.touches[s[0].0].first;
        let before = saves.partition_point(|x| x.first < begun);
        let (mut wrote, mut loaded) = (false, HashSet::<u32>::default());
        for &(i, writes) in s {
            let p = tp.touches[i].path;
            if writes && read.contains(&p) || !writes && wrote {
                return None;
            }
            wrote |= writes;
            if !writes {
                read.insert(p);
                loaded.insert(p);
            }
        }
        if loaded.is_empty() || before == 0 {
            continue; // the job's first start, or one that found nothing, or a save from before the trace
        }
        // the one save it loaded: a file, or a field whose value names those read and no others
        let earlier: HashSet<u32> = wrote_by[..n].iter().flatten().copied().collect();
        let any = *loaded.iter().next().unwrap();
        let names = |f: usize| {
            let v = fields[&any][f];
            fields.values().any(|o| o[f] != v) && earlier.iter().filter(|p| fields[*p][f] == v).count() == loaded.len() && loaded.iter().all(|p| fields[p][f] == v)
        };
        let save = if !loaded.is_subset(&earlier) { None } else if loaded.len() == 1 { Some(None) } else { (0..fields[&any].len()).find(|&f| names(f)).map(Some) };
        let Some(by) = save else {
            if wrote {
                return None;
            }
            others = true;
            continue;
        };
        resumed += 1;
        if wrote {
            if !loaded.iter().flat_map(|p| &saved[p]).any(|&k| k < before && k + 2 >= before) {
                return None;
            }
            shown |= several(n, by) || (0..n).any(|k| !wrote_by[k].is_disjoint(&loaded) && several(k, by));
        }
    }
    shown.then_some((resumed, others))
}

/// The sites of a template, in time order. `early` ends the trace's first quarter, within which
/// a restore's reads start (§3.88, 2026-10-31: an application restoring a checkpoint does its
/// start-up I/O, reads the model, then the parameters and optimizer state, the checkpoint).
///
/// The opens that only read, each at `WITHIN_MIN_READS` positions or more, are a `within` site
/// of their own however many (G20, 2026-12-17: IO500's rnd4K reads a file ior-easy wrote and read
/// whole, and fell into that read's set), but for those that read their file whole as a loader
/// does (`reads_apart`, RC11), and the rest are judged as before.
fn parts_of(tp: &Template, early: i64) -> Vec<Part> {
    let mut touches: Vec<usize> = (0..tp.touches.len()).collect();
    touches.sort_by_key(|&i| tp.touches[i].t);
    // no data moved: its items' life, never a sample set's questions (G21, 2026-12-17)
    if tp.bytes == [0, 0] && (touches.len() >= 2 || tp.paths.len() >= 2) {
        return vec![Part::new(tp, "metadata", None, touches, false, 0)];
    }
    if tp.bytes[0] == 0 || tp.bytes[1] == 0 {
        touches = moving(tp, &touches);
    }
    if touches.len() < 2 {
        return if !touches.is_empty() && is_within(tp, &touches) { vec![Part::new(tp, "within", None, touches, false, 0)] } else { vec![] };
    }
    let w: Vec<usize> = touches.iter().copied().filter(|&i| tp.touches[i].bytes[1] > 0).collect();
    let r: Vec<usize> = touches.iter().copied().filter(|&i| tp.touches[i].bytes[0] > 0).collect();
    if !w.is_empty() && !r.is_empty() {
        let both = w.iter().any(|&i| tp.touches[i].bytes[0] > 0);
        let t = |i: usize| tp.touches[i].t;
        if !both && t(*w.last().unwrap()) < t(r[0]) {
            let mut out = half(tp, "bulk_write", "write", w, true, 0);
            out.extend(half(tp, "set", "read", r, false, 0));
            return out;
        }
        let rp: HashSet<u32> = r.iter().map(|&i| tp.touches[i].path).collect();
        let wp: HashSet<u32> = w.iter().map(|&i| tp.touches[i].path).collect();
        if !both && t(*r.last().unwrap()) < t(w[0]) && rp.is_disjoint(&wp) {
            if r.iter().all(|&i| tp.touches[i].first <= early) {
                let mut out = half(tp, "restore", "read", r, false, rp.len());
                let restored = if out.iter().any(|p| p.kind == "restore") { rp.len() } else { 0 };
                out.extend(half(tp, "bulk_write", "write", w, false, restored));
                return out;
            }
            let mut out = half(tp, "set", "read", r, false, rp.len());
            out.extend(half(tp, "bulk_write", "write", w, false, 0));
            return out;
        }
        if let Some((resumed, others)) = (!both).then(|| resumes_of(tp, &w, &r)).flatten() {
            let mut out = if others { half(tp, "set", "read", r, false, 0) } else { vec![Part::of_starts(tp, "restore", Some("read"), r, false, 0, resumed)] };
            out.push(Part::of_starts(tp, "bulk_write", Some("write"), w, false, 0, resumed));
            out.sort_by_key(|p| p.touches.iter().map(|&i| tp.touches[i].t).min());
            return out;
        }
        return vec![Part::new(tp, "keyed", None, touches, false, 0)];
    }
    if w.is_empty() {
        return reads_apart(tp, None, touches, 0);
    }
    vec![Part::new(tp, "bulk_write", None, touches, false, 0)]
}

/// The template's fields over this part's paths only.
fn fields_of(tp: &Template, part: &Part) -> Vec<Map<String, Value>> {
    tp.fields_over(part.paths(tp)).iter().enumerate().map(|(i, f)| f.out(i)).collect()
}

/// The facts a person can give about a site at scale: (name, question).
fn facts_of(part: &Part) -> Vec<(String, String)> {
    let f = |n: &str| (n.to_string(), fact_ask(n).to_string());
    match part.kind {
        "set" => vec![f("candidates"), f("passes")],
        "keyed" => vec![f("keys"), f("requests")],
        "bulk_write" => {
            let b = part.bulk.as_ref().unwrap();
            let mut out: Vec<(String, String)> = b["fields"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|o| o["kind"] == "int" && o["verdict"] != "constant")
                .map(|o| {
                    let name = o["name"].as_str().unwrap();
                    (format!("values:{name}"), format!("How many values does field {name} ({}..{} in the trace) take at the scale the application runs?", py(&o["min"]), py(&o["max"])))
                })
                .collect();
            out.push(("passes".into(), BULK_PASSES.into()));
            out.push(f("keep"));
            if b["saves"]["verdict"] == "one_writer" {
                out.push(f("writers"));
            }
            out
        }
        "within" if part.as_set => vec![f("size"), ("requests".into(), WITHIN_SET_REQUESTS.into()), f("candidates"), f("passes")],
        "within" => vec![f("size"), ("requests".into(), WITHIN_REQUESTS.into())],
        "metadata" => vec![f("items")],
        _ => vec![],
    }
}

/// The least value of a fact the trace allows, and what it shows; None when it allows any.
fn fact_bound(tp: &Template, part: &Part, fact: &str) -> Option<(i64, String)> {
    match fact {
        "items" => {
            let n = tp.paths.len() as i64;
            Some((n, format!("the trace touched {n} items of this template")))
        }
        "candidates" | "keys" => {
            let d = part.paths(tp).collect::<HashSet<_>>().len() as i64;
            Some((d, format!("the trace touched {d} distinct {} of this template", if fact == "candidates" { "paths" } else { "keys" })))
        }
        // a search that goes through its shards at every query shows passes, and as many at scale as
        // it then has queries
        "passes" if part.kind == "within" && !come_back_alike(&part.touches(tp)) => None,
        "passes" if part.as_set => {
            let paths: Vec<u32> = part.paths(tp).collect();
            let (mut n, d) = (passes_shown(&paths), paths.iter().collect::<HashSet<_>>().len());
            // files opened again for other parts of them, or for another record of the same: passes
            // that are no permutation's are the parts', where those are shown to be passes
            let touches = part.touches(tp);
            let lanes = touches.iter().map(|t| t.lane).collect::<HashSet<_>>().len();
            let files = selection_of(&paths, &epochs_of(&paths), lanes, None, &mut BTreeMap::new(), 0);
            if part.kind == "within" && files["verdict"] == "choose" {
                return None; // shards or files taken at random: no passes to count (RC12)
            }
            if n >= 2 && (d == 1 || files["verdict"] != "consume") {
                if let Some(parts) = parts_read(&touches, part.kind == "within") {
                    let (by, ids) = parts.judged(lanes);
                    if by["verdict"] != "consume" {
                        return None;
                    }
                    n = n.min(passes_shown(&ids));
                } else if d > 1 && !Passes::of(&paths).refute_a_draw() && alike_but_a_few(&paths).is_some() {
                    return None;
                }
            }
            Some((n, format!("the trace shows {n} full passes over the set")))
        }
        "passes" => {
            let n = part.bulk.as_ref()?["saves"]["count"].as_i64().unwrap_or(0);
            Some((n, format!("the trace shows {n} saves")))
        }
        "keep" => {
            let b = part.bulk.as_ref()?;
            let (rt, n) = (&b["retention"], b["saves"]["count"].as_i64().unwrap_or(0));
            match rt["verdict"].as_str() {
                Some("kept") => Some(match rt["held"].as_i64() {
                    Some(k) => (k, format!("the trace kept {k} of its {n} saves, the others written over")),
                    None => (n, format!("the trace kept all {n} saves")),
                }),
                Some("keeps") => {
                    let k = rt["n"].as_i64().unwrap_or(0);
                    Some((k, format!("the trace kept {k} saves at once")))
                }
                _ => None,
            }
        }
        "size" => {
            let span = span_of(&part.touches(tp));
            Some((span, format!("the trace read up to byte {span} of this file")))
        }
        _ => {
            let name = fact.strip_prefix("values:")?;
            fields_of(tp, part).into_iter().find(|o| o["name"] == name).map(|o| {
                let v = o["values"].as_i64().unwrap_or(0);
                (v, format!("field {name} took {v} values in the trace"))
            })
        }
    }
}

/// Why the trace contradicts a fact, or None.
fn fact_check(tp: &Template, part: &Part, fact: &str, value: i64) -> Option<String> {
    let (least, why) = fact_bound(tp, part, fact)?;
    (value < least).then(|| format!("{why}; {value} is {}", if fact == "size" { "smaller" } else { "fewer" }))
}

fn span_of(touches: &[&Touch]) -> i64 {
    touches.iter().filter(|t| t.ndata > 0).map(|t| t.span).max().unwrap_or(0)
}

/// What a site's opens show of the files opened, one after another: the verdicts, the passes, and
/// the projection a `set` has, and a `within` site over several files beside its own.
#[allow(clippy::too_many_arguments)]
fn as_a_set(s: &mut Value, within: bool, tp: &Template, touches: &[&Touch], paths: &[u32], facts: &BTreeMap<String, i64>, candidates: Option<i64>, epochs: i64, notes: &mut BTreeMap<String, Value>) {
    let epochs_seen = epochs_of(paths);
    // each lane's paths in time order, and where among the set's touches, the lanes in the order they first touched the set
    let mut lane_of: Vec<i64> = vec![];
    let mut by_lane: HashMap<i64, (Vec<u32>, Vec<usize>)> = HashMap::default();
    for (i, (t, &p)) in touches.iter().zip(paths).enumerate() {
        let l = by_lane.entry(t.lane).or_insert_with(|| {
            lane_of.push(t.lane);
            Default::default()
        });
        l.0.push(p);
        l.1.push(i);
    }
    let (lanes, at): (Vec<Vec<u32>>, Vec<Vec<usize>>) = lane_of.iter().map(|l| by_lane.remove(l).unwrap()).unzip();
    let c = facts.get("candidates").copied().or(candidates);
    s["epochs"] = json!(epochs_seen.iter().map(Vec::len).collect::<Vec<_>>());
    s["selection"] = selection_of(paths, &epochs_seen, lanes.len(), c, notes, tp.id);
    let (draw, d) = (s["selection"]["verdict"] == "choose", paths.iter().collect::<HashSet<_>>().len());
    let parts = if draw || d == 1 && s["selection"]["verdict"] == "consume" && !come_to_once(touches) { parts_read(touches, within) } else { None };
    if let Some(parts) = &parts {
        s["selection"] = selection_by_parts(s["selection"].take(), d, parts, lanes.len());
    }
    if let Some(why) = alike_but_a_few(parts.as_ref().map_or(paths, |p| &p.ids)).filter(|_| draw && s["selection"]["verdict"] == "choose") {
        let what = if parts.is_some() { "parts of its files" } else { "paths" };
        s["selection"] = json!({"verdict": "undecided", "consistent": ["consume"], "consume": {"epoch": d}, "refuted": {"choose": format!("{what}: {why}")},
            "settles": "the application's sampler: what is read whole for each record of it comes again in one pass over the records"});
    }
    s["order"] = order_by_name(tp, &lanes, &at, &epochs_seen, paths);
    s["shares"] = shares_of(&lanes);
    s["size"] = size_of(touches);
    (s["projection"]["candidates"], s["projection"]["passes"]) = (json!(c), json!(facts.get("passes").copied().unwrap_or(epochs)));
}

/// A site: its kind's verdicts, its facts with the bounds the trace sets, and its `projection`,
/// the facts at scale (`--candidates` and `--epochs` for a set, else what the owner asserted)
/// with which were asserted.
fn site_of(tp: &Template, part: &Part, facts: &BTreeMap<String, i64>, candidates: Option<i64>, epochs: i64, notes: &mut BTreeMap<String, Value>) -> Value {
    let touches = part.touches(tp);
    let paths: Vec<u32> = part.paths(tp).collect();
    let distinct = paths.iter().collect::<HashSet<_>>().len();
    let mut s = json!({"template": tp.id, "phase": part.phase, "kind": part.kind, "touches": paths.len(), "distinct": distinct});
    let hex_name = tp.kinds.iter().any(|&h| h);
    let fact = |n: &str| facts.get(n).map_or(Value::Null, |v| json!(v));
    match part.kind {
        "set" => {
            as_a_set(&mut s, part.kind == "within", tp, &touches, &paths, facts, candidates, epochs, notes);
            if hex_name && part.phase.is_none() {
                s["note"] = json!("names with a hex field, read and never written: a keyed store written elsewhere fits it as well");
            }
        }
        "keyed" => {
            s["hex_name"] = json!(hex_name);
            for (k, v) in keyed_of(&touches, tp.untimed).as_object().unwrap() {
                s[k] = v.clone();
            }
            s["size"] = size_of(&touches);
            s["projection"] = json!({"keys": fact("keys"), "requests": fact("requests")});
        }
        "bulk_write" => {
            for (k, v) in part.bulk.as_ref().unwrap().as_object().unwrap() {
                s[k] = v.clone();
            }
            s["size"] = size_of(&touches);
            s["projection"] = facts_of(part).iter().map(|(n, _)| (n.clone(), fact(n))).collect::<Map<_, _>>().into();
        }
        "metadata" => {
            for (k, v) in metadata_of(tp).as_object().unwrap() {
                s[k] = v.clone();
            }
            s["projection"] = json!({"items": fact("items")});
        }
        "restore" => {
            s["restore"] = json!({"files": distinct, "bytes": touches.iter().map(|t| t.bytes[0]).sum::<i64>()});
            if part.resumed > 0 {
                s["restore"]["resumed"] = json!(part.resumed);
            }
            s["size"] = size_of(&touches);
            s["projection"] = json!({});
        }
        _ => {
            for (k, v) in within_of(&touches).as_object().unwrap() {
                s[k] = v.clone();
            }
            if touches.len() > 1 {
                s["opens"] = json!(touches.len());
            }
            if part.restored > 0 {
                s["note"] = json!("read before this template's first write: a restore, of a part of the file as one rank's of a checkpoint is, or begun after the trace's first quarter, fits it as well as a search");
            }
            s["projection"] = json!({"size": fact("size"), "requests": fact("requests")});
            if part.as_set {
                let n = asked_both_ways(&paths);
                s["note"] = json!(s["note"].as_str().map_or(n.clone(), |was| format!("{was}; {n}")));
                as_a_set(&mut s, part.kind == "within", tp, &touches, &paths, facts, candidates, epochs, notes);
            }
        }
    }
    s["projection"]["asserted"] = json!(facts.keys().collect::<Vec<_>>());
    s["facts"] = facts_of(part)
        .into_iter()
        .map(|(name, q)| {
            let mut f = json!({"name": name, "ask": q});
            if let Some((least, why)) = fact_bound(tp, part, &name).filter(|(l, _)| *l >= 2) {
                f["least"] = json!(least);
                f["why"] = json!(why);
            }
            f
        })
        .collect();
    s
}

/// Keys, hits, and the lag from a key's write to each later read.
fn keyed_of(touches: &[&Touch], untimed: bool) -> Value {
    let mut last_write: HashMap<u32, usize> = HashMap::default(); // path -> its latest write's touch
    let mut seen_read: HashMap<u32, u64> = HashMap::default();
    let mut written: HashMap<u32, u64> = HashMap::default();
    let (mut reads, mut writes, mut after, mut before, mut rereads) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut lag_ns, mut lag_touches) = (LogHist::default(), LogHist::default());
    // by when the bytes moved, an open doing both by which it did first (RC5: by the opens, a key
    // read and then written over in one open was read after its write, and its first bytes traced)
    let mut moves: Vec<(i64, usize, usize)> = vec![];
    for (i, u) in touches.iter().enumerate() {
        moves.extend((0..2).filter(|&k| u.bytes[k] > 0).map(|k| (u.began[k], i, k)));
    }
    moves.sort_unstable();
    for (_, i, kind) in moves {
        let (u, p) = (touches[i], touches[i].path);
        if kind == 1 {
            writes += 1;
            *written.entry(p).or_insert(0) += 1;
            last_write.insert(p, i);
        } else {
            reads += 1;
            if let Some(&w) = last_write.get(&p) {
                after += 1;
                if !untimed {
                    add(&mut lag_ns, u.first - touches[w].first);
                }
                add(&mut lag_touches, i as i64 - w as i64);
            } else {
                before += 1;
            }
            let c = seen_read.entry(p).or_insert(0);
            if *c > 0 {
                rereads += 1;
            }
            *c += 1;
        }
    }
    let mut per_key = LogHist::default();
    for &c in seen_read.values() {
        per_key.add(c, 1);
    }
    let share = top_share(seen_read.values().copied().collect(), reads as f64);
    let keys_reread = seen_read.values().filter(|&&c| c > 1).count();
    let keys = touches.iter().map(|t| t.path).collect::<HashSet<_>>().len();
    let lag = json!({"verdict": if after > 0 { "write_then_read" } else { "no_read_after_write" }, "ns": hist(&lag_ns), "touches": hist(&lag_touches)});
    let origin = if before == 0 {
        json!({"verdict": "traced", "settles": "decided"})
    } else {
        json!({"verdict": "undecided", "consistent": ["earlier_run", "other_writer"], "refuted": {},
               "settles": "a trace from the application's start, or of every process that writes this kind of file: a key read before any write is then a miss or another writer's"})
    };
    let reuse = if keys_reread > 0 {
        json!({"verdict": "repeated", "keys_reread": keys_reread, "settles": "decided"})
    } else {
        json!({"verdict": "undecided", "consistent": ["once", "repeated"], "refuted": {}, "keys_reread": 0,
               "settles": "a longer trace: a request repeating a prefix, or a neighbor found again, reads a key a second time"})
    };
    json!({
        "access": {"keys": keys, "written": written.len(), "read": seen_read.len(), "reads": reads, "writes": writes,
                   "written_once_share": written.values().filter(|&&c| c == 1).count() as f64 / written.len() as f64,
                   "read_after_write": after, "read_before_write": before, "rereads": rereads,
                   "reread_share": rereads as f64 / reads as f64, "top_10pct_share": share, "reads_per_key": hist(&per_key)},
        "lag": lag, "origin": origin, "reuse": reuse,
    })
}

/// One burst of a bulk write: the opens that overlap, or follow within the burst's own length.
struct Save {
    first: i64,
    last: i64,
    lanes: Vec<(i64, i64)>, // lane -> its first open, in the order the lanes came
    /// The processes those lanes are of, each with its end.
    processes: Vec<(i64, i64)>,
    paths: Vec<u32>,
}

impl Save {
    fn spread(&self) -> i64 {
        let firsts = self.lanes.iter().map(|(_, f)| *f);
        firsts.clone().max().unwrap() - firsts.min().unwrap()
    }

    fn simultaneous(&self) -> bool {
        self.lanes.len() >= 2 && self.spread() as f64 <= SIMULTANEOUS * (self.last - self.first) as f64
    }
}

/// The bursts: an open starting later after the burst than the burst has lasted begins the next. With
/// them, by how little time the nearest of those was told.
fn saves_of(tp: &Template, touches: &[&Touch]) -> (Vec<Save>, i64) {
    let mut margin = i64::MAX;
    let mut sorted: Vec<&&Touch> = touches.iter().collect();
    sorted.sort_by_key(|t| t.first);
    let mut out: Vec<Save> = Vec::new();
    let mut lanes: HashSet<i64> = HashSet::default(); // the last save's
    for u in sorted {
        margin = out.last().map_or(margin, |cur| margin.min(((u.first - cur.last) - (cur.last - cur.first)).abs()));
        match out.last_mut() {
            Some(cur) if u.first - cur.last <= cur.last - cur.first => {
                cur.last = cur.last.max(u.last);
                #[cfg(test)]
                tests::LOOKED.with(|c| c.set(c.get() + 1));
                if lanes.insert(u.lane) {
                    cur.lanes.push((u.lane, u.first));
                    cur.processes.push(u.process);
                }
                cur.paths.push(u.path);
            }
            _ => {
                out.push(Save { first: u.first, last: u.last, lanes: vec![(u.lane, u.first)], processes: vec![u.process], paths: vec![u.path] });
                lanes.clear();
                lanes.insert(u.lane);
            }
        }
    }
    (a_directory_a_save(tp, out), margin)
}

/// The bursts, those of one save's directory joined (RC8): files a pause parts, as rank 0's written
/// once the model is, ten seconds after the other ranks'. Only where the directory's name tells the
/// saves apart, each directory written in one stretch of bursts and never come back to; and there
/// only bursts of other processes and other files each, by processes that write in other
/// directories too: one that writes there again (a run's checkpoints, a directory a run) begins a
/// save, and one seen once may be a task made for that save.
fn a_directory_a_save(tp: &Template, bursts: Vec<Save>) -> Vec<Save> {
    fn dir(p: &str) -> &str {
        p.rsplit_once('/').map_or("", |(d, _)| d)
    }
    let of = |s: &Save| {
        let d = dir(&tp.paths[s.paths[0] as usize]);
        s.paths.iter().all(|p| dir(&tp.paths[*p as usize]) == d).then(|| d.to_string())
    };
    let mut stretches: Vec<(Option<String>, Vec<Save>)> = vec![];
    for s in bursts {
        let d = of(&s);
        match stretches.last_mut() {
            Some((last, its)) if d.is_some() && *last == d => its.push(s),
            _ => stretches.push((d, vec![s])),
        }
    }
    let dirs: HashSet<&String> = stretches.iter().filter_map(|(d, _)| d.as_ref()).collect();
    let told = dirs.len() > 1 && dirs.len() == stretches.iter().filter(|(d, _)| d.is_some()).count();
    let mut writes_in: HashMap<(i64, i64), u64> = HashMap::default();
    for (_, its) in &stretches {
        its.iter().flat_map(|s| &s.processes).collect::<HashSet<_>>().into_iter().for_each(|p| *writes_in.entry(*p).or_insert(0) += 1);
    }
    let mut out = vec![];
    for (_, its) in stretches {
        let (mut by, mut files) = (HashSet::default(), HashSet::default());
        let one = told
            && its.iter().all(|s| {
                let (p, f): (HashSet<(i64, i64)>, HashSet<u32>) = (s.processes.iter().copied().collect(), s.paths.iter().copied().collect());
                p.iter().all(|p| writes_in[p] > 1 && by.insert(*p)) && f.iter().all(|f| files.insert(*f))
            });
        let mut its = its.into_iter();
        let mut save = its.next().unwrap();
        for s in its {
            if one {
                save.last = save.last.max(s.last);
                save.lanes.extend(s.lanes);
                save.processes.extend(s.processes);
                save.paths.extend(s.paths);
            } else {
                out.push(std::mem::replace(&mut save, s));
            }
        }
        out.push(save);
    }
    out
}

/// What the trace deleted of this template's saves, under the names it wrote or the ones renames
/// gave them: nothing (`kept`), only saves an already
/// stable later one replaced (`keeps` N, the most it held at once after a deletion), or a save
/// before the next was stable (`unsafe`). A save written over is held no more, and `kept` then says
/// how many are (`held`). A path the trace never wrote is a save from before it.
/// Undecided where saves so near one another that a burst holds several may have been that next
/// one: other files of the deleted file's burst were opened after it closed, and closed before
/// its deletion (RC5: saves a pause shorter than a save apart, each deleted after the next, were
/// one burst, and `unsafe`).
fn retention_of(tp: &Template, saves: &[Save], touches: &[&Touch], resumed: bool) -> Value {
    // the saves that wrote each path: a removal is the first's, but, of a job started again, which writes
    // anew what its end cut short, the last's before it (RC12)
    let mut saves_of_path: HashMap<u32, Vec<i64>> = HashMap::default();
    for (i, sv) in saves.iter().enumerate() {
        for p in &sv.paths {
            saves_of_path.entry(*p).or_default().push(i as i64);
        }
    }
    let save_of = |p: u32, t: i64| saves_of_path.get(&p).map_or(-1, |k| k.iter().rev().find(|&&k| resumed && saves[k as usize].first <= t).copied().unwrap_or(k[0]));
    let its = |u: &Touch| saves.partition_point(|s| s.first <= u.first) as i64 - 1;
    let ends: Vec<i64> = saves.iter().map(|s| s.last).collect();
    // of each burst its opens as they began, each with the first end of it and those after it
    let mut opens: Vec<Vec<(i64, i64)>> = vec![vec![]; saves.len()];
    let mut closed: HashMap<u32, i64> = HashMap::default();
    for u in touches {
        opens[its(u) as usize].push((u.first, u.last));
        closed.entry(u.path).and_modify(|e| *e = (*e).max(u.last)).or_insert(u.last);
    }
    for o in &mut opens {
        o.sort_unstable();
        (1..o.len()).rev().for_each(|i| o[i - 1].1 = o[i - 1].1.min(o[i].1));
    }
    // a save whose every path a later one wrote again is gone from that one's first write on (RC9)
    let mut again: Vec<HashSet<u32>> = vec![HashSet::default(); saves.len()];
    for u in touches.iter().filter(|u| u.rewrote || tp.untracked.contains(&u.path)) {
        again[its(u) as usize].insert(u.path);
    }
    let (mut next, mut over): (HashMap<u32, i64>, Vec<i64>) = (HashMap::default(), vec![i64::MAX; saves.len()]);
    for (i, s) in saves.iter().enumerate().rev() {
        over[i] = s.paths.iter().map(|p| next.get(p).copied().unwrap_or(i64::MAX)).max().unwrap_or(i64::MAX);
        next.extend(again[i].iter().map(|p| (*p, s.first)));
    }
    let (mut deleted, mut unsafe_, mut untold, mut held) = (0u64, 0u64, 0u64, 0usize);
    let mut dead: HashSet<usize> = HashSet::default();
    // when, of which path, of which save, and that file's end
    let mut removes: Vec<(i64, u32, i64, Option<i64>)> = tp.removes.iter().map(|&(t, p)| (t, p, save_of(p, t), closed.get(&p).copied())).collect();
    removes.extend(tp.gone.iter().map(|&(t, i)| (t, &tp.touches[i])).map(|(t, u)| (t, u.path, its(u), Some(u.last))));
    removes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| tp.paths[a.1 as usize].cmp(&tp.paths[b.1 as usize])));
    for (t, _, k, end) in removes {
        deleted += 1;
        if !((k + 1) as usize..saves.len()).any(|j| ends[j] <= t) {
            let after = end.zip(opens.get(k as usize)).is_some_and(|(end, o)| o.get(o.partition_point(|x| x.0 < end)).is_some_and(|x| x.1 <= t));
            if after { untold += 1 } else { unsafe_ += 1 }
        }
        if k >= 0 {
            dead.insert(k as usize);
        }
        held = held.max(ends.iter().enumerate().filter(|(j, e)| **e <= t && over[*j] > t && !dead.contains(j)).count());
    }
    if deleted == 0 {
        let live = over.iter().filter(|&&t| t == i64::MAX).count();
        let mut kept = json!({"verdict": "kept", "deleted": 0, "unsafe": 0});
        if live < saves.len() {
            kept["held"] = json!(live);
        }
        return kept;
    }
    if unsafe_ > 0 {
        return json!({"verdict": "unsafe", "deleted": deleted, "unsafe": unsafe_,
                      "note": "an earlier save deleted before the next was stable, which contradicts what a checkpoint is for"});
    }
    if untold > 0 {
        return json!({"verdict": "undecided", "consistent": ["keeps", "unsafe"], "deleted": deleted, "unsafe": 0, "untold": untold,
                      "settles": "a trace whose saves are further apart than one lasts: files were written between a deleted one and its deletion with no such pause, and whether they were the next save's their times do not say"});
    }
    json!({"verdict": "keeps", "n": held, "deleted": deleted, "unsafe": 0})
}

/// What supports a checkpoint where its retention is `keeps`.
const STABLE_FIRST: &str = "earlier saves deleted only once the next was stable";

/// A retention the trace's `notes` leave in doubt: files written through a symbolic link whose
/// removals went by another name than theirs, and so were not seen as theirs; or a removal of a
/// name of a file that a hard link had given another, which removes no save (RC6); or files
/// removed, or a save renamed over another, by requests of `io_uring`, whose names the trace does
/// not hold (RC10).
fn by_other_names(b: &mut Value, notes: &Value) {
    let seen = |ops: &[&str]| ops.iter().any(|k| !notes[format!("not_counted:{k}")].is_null());
    let (gone, over) = (seen(&["aeiou_uring_sqe:IORING_OP_UNLINKAT", "aeiou_uring_sqe:IORING_OP_RENAMEAT"]), seen(&["aeiou_uring_sqe:IORING_OP_RENAMEAT"]));
    if gone {
        let settles = "the application's source: it used io_uring, and the trace does not hold the names of the files it removed or renamed so (not_counted:aeiou_uring_sqe)";
        let (deleted, unsafe_) = (b["retention"]["deleted"].clone(), b["retention"]["unsafe"].clone());
        b["retention"] = json!({"verdict": "undecided", "consistent": ["kept", "keeps", "unsafe"], "deleted": deleted, "unsafe": unsafe_, "settles": settles});
        if let Some(supports) = b["label"]["supports"].as_array_mut() {
            supports.retain(|s| !s.as_str().is_some_and(|s| s.starts_with(STABLE_FIRST)));
        }
        if over && b["rewrite"]["verdict"] == "new_names" {
            b["rewrite"]["verdict"] = json!("undecided");
            b["rewrite"]["consistent"] = json!(["new_names", "replaced"]);
            b["rewrite"]["settles"] = json!(settles);
        }
        return;
    }
    let retention = &mut b["retention"];
    if retention["verdict"] == "kept" && !notes[strace::LINKED_WRITES].is_null() {
        retention["verdict"] = json!("undecided");
        retention["consistent"] = json!(["kept", "keeps", "unsafe"]);
        retention["settles"] = json!("a trace of the application given its directories by the names they have, not through a symbolic link: files were written through one, and a removal by the link's name is not told from another file's");
    }
    if retention["verdict"] == "unsafe" && seen(&["link", "linkat", "aeiou_uring_sqe:IORING_OP_LINKAT"]) {
        retention["verdict"] = json!("undecided");
        retention["consistent"] = json!(["kept", "keeps", "unsafe"]);
        retention["settles"] = json!("the application's source: files were given second names by hard links (not_counted:link), and a removal of one name of a file with another, as a temporary name linked to its last one and removed, deletes no save");
        retention.as_object_mut().unwrap().remove("note");
    }
}

/// The saves (bursts) and their cadence; every field a part of the name that varies or stays
/// over the saves; the paths written again; the syncs; the retention; and whether it is a
/// checkpoint, which the trace refutes (a rewrite, a read after the first write) but never decides.
fn bulk_of(tp: &Template, part: &Part) -> Value {
    let touches = part.touches(tp);
    let (saves, margin) = saves_of(tp, &touches);
    // whole seconds tell bursts that seconds enough part: each of the three stamps a second early
    let untimed = tp.untimed && !(tp.seconds && margin >= WHOLE_MARGIN);
    let saves = if untimed {
        // how many there were is not known: one that holds them all, never told of
        vec![Save { first: i64::MIN, last: i64::MAX, lanes: vec![(0, 0)], processes: vec![(0, 0)], paths: vec![] }]
    } else {
        saves
    };
    let mut per_path: HashMap<u32, u64> = HashMap::default();
    for p in part.paths(tp) {
        *per_path.entry(p).or_insert(0) += 1;
    }
    // a byte written again (G19), or, where a path's bytes were too scattered to keep, a path
    // written by more than one open
    let again: HashSet<u32> = touches.iter().filter(|t| t.rewrote).map(|t| t.path).collect();
    let rewritten = per_path.iter().filter(|(p, &c)| again.contains(p) || (c > 1 && tp.untracked.contains(p))).count();
    let writers = per_path.values().copied().max().unwrap_or(0);
    let fields: Vec<Value> = fields_of(tp, part)
        .into_iter()
        .map(|mut o| {
            if o["values"].as_u64().unwrap_or(0) >= 2 {
                o.insert("verdict".into(), json!("varies"));
            } else if saves.len() >= 2 {
                o.insert("verdict".into(), json!("constant"));
            } else {
                let name = o["name"].as_str().unwrap().to_string();
                o.insert("verdict".into(), json!("undecided"));
                o.insert("settles".into(), if untimed { json!(NEEDS_TIMES) } else { json!(format!("a second save: a field keeping its one value over the saves is the same in every save's name; how many values it takes at scale is the fact values:{name}")) });
            }
            Value::Object(o)
        })
        .collect();
    let multi: Vec<&Save> = saves.iter().filter(|s| s.lanes.len() >= 2).collect();
    // several processes, each a save alone (RC8): one writer where each had ended before the next
    // one's first write (one forked for each save, a job started again); else, alive side by side,
    // the staggered writers they are where two of their writes overlap, for whether two do is the run's
    let mut alone: Vec<(i64, (i64, i64))> = vec![];
    let mut met = HashSet::default();
    alone.extend(saves.iter().filter(|s| s.lanes.len() == 1 && met.insert(s.processes[0].0)).map(|s| (s.first, s.processes[0])));
    let in_turn = alone.windows(2).all(|w| w[0].1.1 < told(w[1].0, tp.untimed));
    let verdict = if !in_turn || multi.iter().any(|s| !s.simultaneous()) {
        "staggered"
    } else if multi.is_empty() {
        "one_writer"
    } else if multi.len() == saves.len() {
        "simultaneous"
    } else {
        "mixed"
    };
    // how near to one another lanes start, no whole second tells
    let verdict = if untimed || tp.untimed && verdict != "one_writer" { "undecided" } else { verdict };
    let (mut lanes, mut spread, mut length, mut interval) = (LogHist::default(), LogHist::default(), LogHist::default(), LogHist::default());
    for (i, sv) in saves.iter().enumerate() {
        if untimed {
            break;
        }
        lanes.add(sv.lanes.len() as u64, 1);
        add(&mut spread, told(sv.spread(), tp.untimed));
        add(&mut length, told(sv.last - sv.first, tp.untimed));
        if i > 0 {
            add(&mut interval, told(sv.first - saves[i - 1].first, tp.untimed));
        }
    }
    // a save written under another name and renamed over the one before (RC4 review): each name
    // it took holds one save, the one before gone only as the next, whole, took its name
    let mine: HashSet<u32> = per_path.keys().copied().collect();
    let over: Vec<(usize, u32)> = tp.over.iter().filter(|(p, _)| mine.contains(p)).map(|(_, to)| *to).collect();
    let mut retention = retention_of(tp, &saves, &touches, part.resumed > 0);
    if retention["deleted"] == 0 && !over.is_empty() {
        retention = json!({"verdict": "keeps", "n": 1, "deleted": over.len(), "unsafe": 0});
    } else if untimed && retention["deleted"] != 0 {
        retention = json!({"verdict": "undecided", "consistent": ["keeps", "unsafe"], "deleted": retention["deleted"], "unsafe": 0, "settles": NEEDS_TIMES});
    }
    let synced = touches.iter().filter(|t| t.synced).count();
    let mut rewrite = json!({"verdict": if rewritten > 0 { "overwrite" } else { "new_names" }, "rewritten_paths": rewritten});
    if writers > 1 {
        // several opens wrote one path: of one save (disjoint stripes) or of several (a name
        // written again), which `rewritten_paths` tells apart
        rewrite["writers"] = json!(writers);
    }
    if rewritten == 0 && !over.is_empty() {
        let names: HashSet<(usize, u32)> = over.iter().copied().collect();
        rewrite = json!({"verdict": "replaced", "rewritten_paths": 0, "replaced_paths": names.len(), "replaced": over.len(),
                         "note": "each save written under another name and renamed over the one before it, so no file is written in place"});
    }
    let perhaps = touches.iter().filter(|t| t.perhaps).map(|t| t.path).collect::<HashSet<_>>().len();
    if rewrite["verdict"] == "new_names" && perhaps > 0 {
        rewrite["verdict"] = json!("undecided");
        rewrite["consistent"] = json!(["new_names", "overwrite"]);
        rewrite["settles"] = json!(format!("the application's source: {perhaps} path(s) had half or more of their bytes written again by the one open that made them, a small file's headers filled in, zeros written first, or a save over the last"));
    }
    let (mut against, mut supports): (Vec<String>, Vec<String>) = (vec![], vec![]);
    // a job started again writes again what its end cut short, or what came after the save it loaded
    let (mut by, mut later): (HashMap<u32, i64>, HashSet<u32>) = (HashMap::default(), again.iter().chain(&tp.untracked).copied().collect());
    for t in &touches {
        let end = by.entry(t.path).or_insert(i64::MIN);
        if part.resumed == 0 || (t.rewrote || tp.untracked.contains(&t.path)) && *end >= told(t.t, tp.untimed) {
            later.remove(&t.path);
        }
        *end = (*end).max(t.process.1);
    }
    let itself = per_path.iter().filter(|(p, &c)| !later.contains(p) && (again.contains(p) || c > 1 && tp.untracked.contains(p))).count();
    if itself > 0 {
        rewrite["note"] = json!("a checkpoint is never overwritten: a rewritten path is evidence against one");
        against.push(format!("{itself} path(s) written again: a checkpoint is never overwritten"));
    } else if rewritten > 0 {
        rewrite["note"] = json!("written again only by the job started again: a save its end cut short, or one after the save it loaded, which is no evidence against a checkpoint");
    }
    if part.read_after {
        against.push("read after its first write: a checkpoint is read only after a failure, in another trace".into());
    }
    if verdict == "simultaneous" {
        supports.push("every save starts on all its lanes together".into());
    } else if verdict == "one_writer" {
        let lane = if saves.iter().all(|s| s.lanes[0].0 == saves[0].lanes[0].0) {
            "lane"
        } else if alone.len() > 1 {
            "process at a time, each ended before the next one's first write"
        } else {
            "process, a thread of it a save"
        };
        supports.push(format!("one writing {lane}, as plain DDP's rank 0"));
    }
    if synced == touches.len() {
        supports.push("every file fsynced".into());
    }
    if part.restored > 0 {
        supports.push(format!("{} file(s) of it read before its first write and never written: a restore", part.restored));
    }
    if part.resumed > 0 {
        supports.push(format!("{} later start(s), the processes before ended, read one save before any write of their own: a restart, or a step that takes the last one's output", part.resumed));
    }
    if retention["verdict"] == "keeps" && itself == 0 {
        supports.push(format!("{STABLE_FIRST} (keeps {})", retention["n"]));
    }
    let label = if !against.is_empty() {
        json!({"verdict": "output", "refuted": {"checkpoint": against.join("; ")}, "supports": supports, "settles": "decided"})
    } else {
        json!({"verdict": "undecided", "consistent": ["checkpoint", "output"], "refuted": {}, "supports": supports, "settles": LABEL_SETTLES})
    };
    let mut found = json!({"verdict": verdict, "count": saves.len(), "lanes": hist(&lanes), "start_spread_ns": hist(&spread),
                           "duration_ns": hist(&length), "interval_ns": hist(&interval)});
    if untimed {
        found["count"] = Value::Null;
    }
    if verdict == "undecided" {
        found["settles"] = json!(NEEDS_TIMES);
        found["consistent"] = json!(["one_writer", "simultaneous", "staggered", "mixed"]);
    }
    json!({"fields": fields, "rewrite": rewrite, "sync": {"fsync_share": synced as f64 / touches.len() as f64, "opens": touches.len()},
           "saves": found,
           "retention": retention, "label": label})
}

/// A template that moves no data (G21): its items; their life, judged as each lane's order of
/// stages (each op kind but `close` in the order the lane began it, `a > b`; the lanes' distinct
/// orders, sorted, joined by `; `), since which lane does how many items, and so whether one
/// lane's stages overlap, is the run's; the stages over all lanes shown with `phases`, `then`
/// where a stage began after every stage before it ended, `with` where it overlaps one; the
/// items each lane made (shown, the run's split); and how long an item lived, from its first
/// call to its removal.
fn metadata_of(tp: &Template) -> Value {
    let mut lanes: BTreeMap<i64, Vec<((i64, u64), &str)>> = BTreeMap::new();
    let mut all: BTreeMap<&str, (u64, (i64, u64), (i64, u64))> = BTreeMap::new();
    for (lane, k, n, first, last) in tp.life.iter().filter(|(_, k, ..)| k != "close") {
        lanes.entry(*lane).or_default().push((*first, k.as_str()));
        let a = all.entry(k.as_str()).or_insert((0, *first, *last));
        a.0 += n;
        a.1 = a.1.min(*first);
        a.2 = a.2.max(*last);
    }
    let mut lives: Vec<String> = vec![];
    for stages in lanes.values_mut() {
        stages.sort();
        let life = stages.iter().map(|(_, k)| *k).collect::<Vec<_>>().join(" > ");
        if !lives.contains(&life) {
            lives.push(life);
        }
    }
    lives.sort();
    let verdict = lives.join("; ");
    let mut stages: Vec<(&str, u64, (i64, u64), (i64, u64))> = all.iter().map(|(k, &(n, f, l))| (*k, n, f, l)).collect();
    stages.sort_by_key(|&(_, _, f, _)| f);
    let (mut phases, mut end) = (String::new(), (i64::MIN, 0));
    for (k, _, first, last) in &stages {
        if !phases.is_empty() {
            phases += if *first > end { " then " } else { " with " };
        }
        phases += k;
        end = end.max(*last);
    }
    let mut by_lane: BTreeMap<i64, u64> = BTreeMap::new();
    for &(_, lane) in &tp.born {
        *by_lane.entry(lane).or_insert(0) += 1;
    }
    let mut lived = LogHist::default();
    for &(t, p) in tp.removes.iter().filter(|_| !tp.untimed) {
        lived.add((t - tp.born[p as usize].0).max(0) as u64, 1);
    }
    json!({
        "items": tp.paths.len(),
        "life": {"verdict": verdict, "settles": "decided", "lives": lives.len(), "phases": phases,
                 "stages": stages.iter().map(|(k, n, first, last)| json!({"op": k, "count": n, "first_ns": told(first.0, tp.untimed), "last_ns": told(last.0, tp.untimed)})).collect::<Vec<_>>()},
        "items_a_lane": by_lane.values().collect::<Vec<_>>(),
        "lifetime": {"removed": tp.removes.len(), "ns": hist(&lived)},
    })
}

/// Why a `within` site over several files has a search's questions and a set's (RC12): an index of
/// several files is read so, and so is a training set, some columns of each file.
fn asked_both_ways(paths: &[u32]) -> String {
    let mut opens: HashMap<u32, u64> = HashMap::default();
    paths.iter().for_each(|p| *opens.entry(*p).or_insert(0) += 1);
    let (least, most) = (opens.values().min().unwrap_or(&0), opens.values().max().unwrap_or(&0));
    let times = if least == most { format!("{most}") } else { format!("{least} to {most}") };
    format!("{} files, each opened {times} time(s), asked both as a search of them (skew, memory, dependency, requests) and as a data set read in passes (selection, order, size, candidates, passes): answer what applies, and don't know to the rest", opens.len())
}

/// Reuse and skew of the offsets one open read, and the sequential runs.
/// Over several opens (G20), their moves summed: the distinct offsets each open's own, the top
/// tenth each open's, a uniform spread's share weighted by their moves, the longest span.
fn within_of(touches: &[&Touch]) -> Value {
    let w0 = Within::default();
    let ws: Vec<&Within> = touches.iter().map(|t| t.within.as_deref().unwrap_or(&w0)).collect();
    let (n, d) = (ws.iter().map(|w| w.n).sum::<u64>(), ws.iter().map(|w| w.distinct).sum::<u64>());
    let share = ws.iter().map(|w| w.top).sum::<u64>() as f64 / n as f64;
    let sum = |f: &dyn Fn(&Within) -> f64| ws.iter().map(|w| f(w)).sum::<f64>();
    let weight = sum(&|w| w.weight.0) / sum(&|w| w.weight.1).max(1.0);
    let even = (sum(&|w| w.even.0), sum(&|w| w.even.1));
    let uniform = even.0 / n as f64;
    let span = ws.iter().map(|w| w.span).max().unwrap_or(0);
    let mut runs = LogHist::default();
    for w in &ws {
        runs.merge(&w.runs);
    }
    let mut skew = json!({"top_10pct_share": share, "uniform_share": uniform});
    let undecided = |skew: &mut Value, settles: String| {
        skew["verdict"] = json!("undecided");
        skew["consistent"] = json!(["uniform", "skewed"]);
        skew["refuted"] = json!({});
        skew["settles"] = json!(settles);
    };
    // the chance of a sum this far above its mean; an even one where nothing could vary
    let above = |x: f64, (mean, var): (f64, f64)| normal_below(if var > 1e-9 { (mean - x) / var.sqrt() } else { 0.0 });
    let top = sum(&|w| w.top as f64);
    // the chance that skewed reads look as even: by the top tenth's part, or by how many of the
    // file's offsets were met, more than a skewed spread meets
    let by_share = 1.0 - above(top, top_if_skewed(n, d, ws.iter().map(|w| w.tenth).sum()));
    let by_met = above(d as f64, (sum(&|w| w.met.0), sum(&|w| w.met.1)));
    let as_even = (2.0 * by_share.min(by_met)).min(1.0);
    if n < 50 {
        undecided(&mut skew, format!("50 or more reads ({n} seen): the share the top tenth of the offsets takes against a uniform spread's"));
    } else if share >= 1.5 * uniform && above(top, even) < P_REFUTE && weight < 1.5 * uniform {
        undecided(&mut skew, format!("the application's source: the top tenth of the offsets took {share:.2} of the reads and {weight:.2} of the bytes, as where a few bytes are read before each record (SQLite's change counter, a header), which says nothing of how the records are spread"));
    } else if share >= 1.5 * uniform && above(top, even) < P_REFUTE {
        skew["verdict"] = json!("skewed");
        skew["settles"] = json!("decided");
    } else if share <= 1.2 * uniform && as_even < P_REFUTE {
        skew["verdict"] = json!("uniform");
        skew["settles"] = json!("decided");
    } else if share <= 1.2 * uniform {
        undecided(&mut skew, format!("more reads: {n} at {d} offsets look as even with probability {} were a tenth of the file's offsets to take half of them", fmt_g(as_even, 2)));
    } else {
        undecided(&mut skew, format!("more reads: a top-tenth share settling within 1.2x of a uniform spread's ({uniform:.2}) is uniform, above 1.5x skewed"));
    }
    json!({
        "reads": n, "distinct_offsets": d, "reuse_share": 1.0 - d as f64 / n as f64, "span": span, "runs": hist(&runs), "skew": skew,
        "memory": {"verdict": "undecided", "consistent": ["fits", "exceeds"], "refuted": {},
                   "settles": "not from a trace: the file's size at scale against the hosts' memory (the facts `size` and the host's memory)"},
        "dependency": {"verdict": "undecided", "consistent": ["dependent", "independent"], "refuted": {},
                       "settles": "not from a trace: the application's source, or a trace with the same query twice (a dependent walk repeats its offsets exactly)"},
    })
}

/// The undecided verdicts as questions, ranked by the candidates' divergence at scale: for a
/// set's selection the share of the set a draw never reads at the site's passes (its
/// `projection`, a fact the owner gave, else `--epochs`); zero, with what differs said, for the rest.
/// The index of the site an open item asks of: its template and phase, and of the sites there
/// (a set and a `within` since G20) the one of the `kind` it names, or that has the question.
pub(crate) fn asking(sites: &[Value], it: &Value) -> usize {
    let q = it["question"].as_str().unwrap_or("");
    sites
        .iter()
        .position(|s| s["template"] == it["site"] && s["phase"] == *it.get("phase").unwrap_or(&Value::Null) && it.get("kind").is_none_or(|k| *k == s["kind"]) && site_questions(s).contains(&q))
        .unwrap()
}

fn open_of(sites: &[Value], epochs: i64) -> Vec<Value> {
    let mut items = Vec::new();
    for s in sites {
        for q in site_questions(s) {
            let v = &s[*q];
            if v["verdict"] != "undecided" {
                continue;
            }
            let mut it = json!({"site": s["template"], "question": q, "candidates": candidates_of(q).unwrap(), "settles": v["settles"], "divergence": 0.0, "ask": ask(q)});
            if !s["phase"].is_null() {
                it["phase"] = s["phase"].clone();
            }
            if let Some(k) = kind_if_two(sites, s, &|o| site_questions(o).contains(q)) {
                it["kind"] = k;
            }
            let e = s["projection"].get("passes").and_then(Value::as_i64).filter(|&p| p != 0).unwrap_or(epochs);
            if *q == "selection" {
                let never = (-(e as f64)).exp();
                it["divergence"] = json!(never);
                it["at_scale"] = json!({
                    "epochs": e,
                    "measure": "share of the set never read; share of touches that re-read a path",
                    "consume": {"never_read_share": 0.0, "repeat_share": (e - 1) as f64 / e as f64},
                    "choose": {"never_read_share": never, "repeat_share": 1.0 - (1.0 - never) / e as f64},
                });
            } else {
                it["at_scale"] = json!({"epochs": e, "note": at_scale(q)});
            }
            items.push(it);
        }
    }
    ranked(items)
}

fn ranked(mut items: Vec<Value>) -> Vec<Value> {
    items.sort_by(|a, b| b["divergence"].as_f64().unwrap().partial_cmp(&a["divergence"].as_f64().unwrap()).unwrap());
    for (i, it) in items.iter_mut().enumerate() {
        it["rank"] = json!(i + 1);
    }
    items
}

/// What decided a verdict, said against the candidate an answer named.
fn evidence(q: &str, v: &Value, against: &str) -> String {
    match q {
        "selection" => match v["refuted"].get(against).and_then(Value::as_str) {
            Some(s) if !s.is_empty() => s.to_string(),
            _ => format!("passes {}", v.get("consume").and_then(|c| c.get("epoch")).map(py).unwrap_or_default()).trim().to_string(),
        },
        "order" => format!("ascending {:.2} of {} adjacent pairs, step of one {:.2}", v["ascending"].as_f64().unwrap_or(0.0), v["pairs"], v["step_of_one"].as_f64().unwrap_or(0.0)),
        "origin" => "every key read was written earlier in the trace".into(),
        "reuse" => format!("{} key(s) read more than once", v["keys_reread"]),
        "skew" => {
            let share = format!("the top tenth of the offsets took {:.2} of the reads, about {:.2} under a uniform spread", v["top_10pct_share"].as_f64().unwrap_or(0.0), v["uniform_share"].as_f64().unwrap_or(0.0));
            share + if v["verdict"] == "uniform" { ", uniform within noise" } else { "" }
        }
        "label" => py(&v["refuted"]["checkpoint"]),
        _ if v["verdict"] == "constant" => format!("every open moved {} B", v["bytes"]),
        _ if v["verdict"] == "per-path" => format!("{} repeated path(s) always moved the same bytes", v["repeated_paths"]),
        _ => format!("{} of {} repeated path(s) moved differing bytes", v["paths_with_differing_bytes"], v["repeated_paths"]),
    }
}

// ---------------------------------------------------------------- the analysis

/// A trace reduced to what the document is made from, kept so that answers can be applied and
/// the document remade without reading the trace again.
pub struct Analysis {
    pub header: Value,
    pub source: String,
    pub root: String,
    /// The lanes set aside as `aeiou run`'s own (G28), by their exported number.
    runner_lanes: Vec<i64>,
    d: Digester,
    parts: Vec<Vec<Part>>,
    names: Vec<String>,
    metrics: Value,
}

/// The options of the `metrics` section, `aeiou-trace metrics`'s: an instance per process tree
/// (`--instance-root`), chains of `io_submit` rounds (`--chain-gap-us`), both an strace's alone,
/// and the block metrics (`--metrics-block`).
#[derive(Debug, Clone, Default)]
pub struct MetricsOpts {
    pub instance_roots: Vec<i64>,
    pub chain_gap_us: Option<f64>,
    pub block: Option<u64>,
    /// The trace is a capture of `aeiou run` (its record's command): the runner's own lanes, with a
    /// call on a `.aeiou` name or every call on the root, are set aside before the analysis (G28).
    pub runner: bool,
    /// The links the capture's record tells of (`strace::Opts::links`).
    pub links: Vec<(i64, Vec<strace::Link>)>,
}

/// Reads exported lines, the header first, into a digester and the metrics.
struct Reader {
    no: usize,
    header: Option<Value>,
    d: Digester,
    fm: FileMetrics,
    skipped: u64,
    /// The trace is `aeiou run`'s, whose threads are each a writer of the abstract, not one process's.
    runner: bool,
}

impl Reader {
    fn new(block: Option<u64>) -> Reader {
        Reader { no: 0, header: None, d: Digester::default(), fm: FileMetrics::new(block), skipped: 0, runner: false }
    }

    fn line(&mut self, line: &str) -> Result<()> {
        self.no += 1;
        let no = self.no;
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        if self.header.is_some() {
            let mut ev: Ev = match serde_json::from_str(line) {
                Ok(ev) => ev,
                Err(e) => match serde_json::from_str::<Value>(line) {
                    Err(e) => bail!("line {no}: {e}"),
                    Ok(v) if !v.is_object() => bail!("line {no}: not a JSON object"),
                    Ok(_) => bail!("line {no}: {e}"),
                },
            };
            ev.path.iter().chain(&ev.to).try_for_each(|p| crate::trace::no_nul(p)).with_context(|| format!("line {no}"))?;
            if self.d.untimed {
                (ev.t, ev.dur) = (ev.t + no as i64, told(ev.dur, true));
            }
            self.d.event(&ev);
            // the metrics read the line as the runner does; a line it refuses is counted, not read
            match serde_json::from_str::<Line>(line) {
                Ok(l) if self.fm.line(&l).is_ok() => {}
                _ => self.skipped += 1,
            }
            return Ok(());
        }
        let doc: Value = serde_json::from_str(line).map_err(|e| anyhow!("line {no}: {e}"))?;
        if !doc.is_object() {
            bail!("line {no}: not a JSON object");
        }
        if doc.get("aeiou_trace").and_then(Value::as_u64) != Some(TRACE_FORMAT) {
            bail!("not an aeiou_trace: {TRACE_FORMAT} file");
        }
        self.d.untimed = times_not_told(&doc).is_some();
        if !self.runner {
            self.d.processes = Deserialize::deserialize(&doc["processes"]).unwrap_or_default();
        }
        self.header = Some(doc);
        Ok(())
    }
}

/// Exported lines written by an export, read as they are written.
struct Sink<'a> {
    buf: Vec<u8>,
    r: &'a mut Reader,
    err: Option<anyhow::Error>,
    /// Lanes whose lines are not read (G28).
    skip: HashSet<i64>,
    /// The export's, there once it writes.
    ahead: &'a RefCell<export::Ahead>,
}

/// The number of `"key":N` in an exported line at or after byte `from`, and where it ends; the
/// line is not parsed. A quote inside a string is escaped, so no name is taken for a key.
fn number_of(line: &str, key: &str, from: usize) -> Option<(i64, usize)> {
    let mut at = from;
    loop {
        at += line.get(at..)?.find(key)? + key.len();
        let Some(rest) = line[at..].trim_start().strip_prefix(':') else { continue };
        let rest = rest.trim_start();
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        if let Ok(v) = rest[..n].parse() {
            return Some((v, line.len() - rest.len() + n));
        }
    }
}

/// `export::Ahead` of an exported file: a pass over it that looks at the ids and the paths alone.
fn ahead_of(input: impl std::io::BufRead) -> Result<export::Ahead> {
    #[derive(Deserialize)]
    struct Names {
        path: Option<String>,
        to: Option<String>,
    }
    let mut fans = FansSeen::default();
    // per open id: the ops that name it, whether closed, whether named after
    let mut opens: HashMap<i64, (u64, bool, bool)> = HashMap::default();
    strace::for_each_line(input, |line| {
        let is = |op: &str| line.split("\"op\"").nth(1).and_then(|r| r.trim_start().strip_prefix(':')).is_some_and(|r| r.trim_start().starts_with(op));
        let (open, close) = (is("\"open\""), is("\"close\""));
        if let Some(n) = line.contains("\"path\"").then(|| serde_json::from_str::<Names>(line).ok()).flatten() {
            n.path.iter().chain(&n.to).for_each(|p| fans.see(p));
        }
        let mut at = 0;
        while let Some((fd, end)) = number_of(line, "\"fd\"", at) {
            at = end;
            if open {
                opens.insert(fd, (0, false, false));
            } else if let Some(o) = opens.get_mut(&fd) {
                *o = (o.0 + 1, o.1 || close, o.2 || o.1);
            }
        }
        Ok(())
    })?;
    Ok(export::Ahead { late: opens.into_iter().filter(|(_, o)| o.2).map(|(fd, o)| (fd, o.0)).collect(), fans: fans.fans() })
}

/// An exported line's lane, read without parsing the line: `{"lane":N,...`.
fn lane_of(line: &str) -> Option<i64> {
    let rest = line.strip_prefix("{\"lane\":")?;
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    rest[..n].parse().ok()
}

/// Whether a path is the runner's own: a name with a component beginning `.aeiou`, which no
/// workload's name may (V13).
fn runners_name(p: &str) -> bool {
    p.split('/').any(|c| c.starts_with(".aeiou"))
}

/// What a call says of whose lane it is on: the runner's, on a name of its own; nothing, on the
/// root; what the runner does too, before the gate, to the workload's names, a stat of a file
/// (a dataset's `st_blksize`) or a call on a directory (a namespace's root made, listed, and
/// synced); or the workload's.
#[derive(Clone, Copy, PartialEq)]
enum Whose {
    Runners,
    Roots,
    Either,
    Workloads,
}

fn whose(op: &str, path: &str, flags: &Value) -> Whose {
    if runners_name(path) {
        Whose::Runners
    } else if path.is_empty() || path == "." {
        Whose::Roots
    } else if matches!(op, "stat" | "mkdir") || (op == "open" && flags.as_array().is_some_and(|f| f.iter().any(|x| x == "DIRECTORY"))) {
        Whose::Either
    } else {
        Whose::Workloads
    }
}

/// The first pass over a capture of `aeiou run` (G28): the lanes, and whose each one's calls
/// are, on a path or through an open of it, whichever lane made that open.
#[derive(Default)]
struct Survey {
    buf: Vec<u8>,
    lanes: BTreeSet<i64>,
    /// The lanes with a call the runner never makes.
    working: HashSet<i64>,
    /// Those with a call either makes, and those with one on a name of the runner's own.
    either: HashSet<i64>,
    runners: HashSet<i64>,
    /// By open id.
    opens: Vec<Whose>,
}

impl Survey {
    /// One exported line.
    fn line(&mut self, lane: i64, line: &str) {
        self.lanes.insert(lane);
        // the lines of a lane known to work say nothing more, but for its opens and a name of the
        // runner's own
        let known = self.working.contains(&lane);
        if known && !line.contains("\"op\":\"open\"") && !line.contains(".aeiou") {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else { return };
        let op = v["op"].as_str().unwrap_or("");
        let id = |v: &Value| v.get("fd").and_then(Value::as_u64).map(|n| n as usize);
        let mut calls: Vec<Whose> = ["path", "to"].iter().filter_map(|k| v.get(*k).and_then(Value::as_str)).map(|p| whose(op, p, &v["flags"])).collect();
        // ids are given in order
        if let (Some(w), true) = (calls.first(), op == "open" && id(&v) == Some(self.opens.len())) {
            self.opens.push(*w);
        }
        let members = v.get("ops").and_then(Value::as_array).into_iter().flatten();
        calls.extend(std::iter::once(&v).chain(members).filter_map(|m| self.opens.get(id(m)?).copied()));
        for w in calls {
            match w {
                Whose::Runners => self.runners.insert(lane),
                Whose::Either => self.either.insert(lane),
                Whose::Workloads => self.working.insert(lane),
                Whose::Roots => false,
            };
        }
    }

    /// The lanes of the runner's own: one with a call on a `.aeiou` name, whatever else it calls,
    /// for a run issues every op on threads that do nothing else (`run.rs`'s, a loop's, a
    /// submit's, a trace's, a timeline's), and no workload's name is a `.aeiou` one (V13), so the
    /// rest of that lane is the runner's too: a root made, listed, flushed, or emptied, a file
    /// looked at for its block size or its pages in the cache (RC5: until then a call the runner
    /// was not known to make on a workload's name, an open of a root without O_DIRECTORY, kept
    /// the lane); or one whose every call is on the root. None when no lane did the workload (a
    /// trace of nothing else is not the runner's to set aside).
    fn runners(&self) -> Vec<i64> {
        let own = |l: &i64| self.runners.contains(l) || (!self.working.contains(l) && !self.either.contains(l));
        let set: Vec<i64> = self.lanes.iter().copied().filter(own).collect();
        if set.len() == self.lanes.len() { vec![] } else { set }
    }
}

impl Write for Survey {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(b);
        let mut from = 0;
        while let Some(i) = self.buf[from..].iter().position(|&c| c == b'\n') {
            let line = String::from_utf8_lossy(&self.buf[from..from + i]).into_owned();
            from += i + 1;
            let Some(lane) = lane_of(&line) else { continue };
            self.line(lane, &line);
        }
        self.buf.drain(..from);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Write for Sink<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(b);
        let mut from = 0;
        while let Some(i) = self.buf[from..].iter().position(|&c| c == b'\n') {
            let line = String::from_utf8_lossy(&self.buf[from..from + i + 1]).into_owned();
            from += i + 1;
            if lane_of(&line).is_some_and(|l| self.skip.contains(&l)) {
                continue;
            }
            if self.r.header.is_none() {
                self.r.d.reads_after(self.ahead.take());
            }
            if self.err.is_none() {
                if let Err(e) = self.r.line(&line) {
                    self.err = Some(e);
                }
            }
        }
        self.buf.drain(..from);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Read an exported trace file (carries its root; `root`, when given, must be it), or an strace
/// or an object-store request log (needs `root`: the directory, or the bucket and prefix), whose
/// calls the export turns into the exported lines. `first` is the input's first line. The
/// metrics are an strace's own, read in the export's first pass (`aeiou-trace metrics` of it);
/// a file's and a log's are of the exported lines, which are all they have.
pub fn analyze(open: &Opener, first: &str, root: Option<&str>, exclude: &[String], cwd: Option<&str>, m: &MetricsOpts) -> Result<Analysis> {
    let mut r = Reader::new(m.block);
    r.runner = m.runner;
    let mut runner_lanes = vec![];
    let source;
    let root_out;
    let mut traced = None;
    let is_strace = !first.starts_with("{\"aeiou_trace\"") && objectlog::source_of(first).is_none();
    if !is_strace {
        if let Some(opt) = strace_only(m) {
            bail!("{opt}: only an strace has the process tree and the rounds' ends it needs");
        }
    }
    if first.starts_with("{\"aeiou_trace\"") {
        r.d.reads_after(ahead_of(crate::exclude::excluding(open()?, exclude))?);
        strace::for_each_line(crate::exclude::excluding(open()?, exclude), |line| r.line(line))?;
        let header = r.header.clone().unwrap_or(json!({}));
        let hroot = header.get("root").and_then(Value::as_str).unwrap_or("").to_string();
        if let Some(root) = root {
            its_root(&hroot, root)?;
        }
        if r.d.ops == 0 {
            bail!("{}", no_call(exclude));
        }
        // an exported file is a trace's, except the one a dry run emits (`emit.rs`), which stays
        // the dry run's: `aeiou-trace compare` judges it as the abstract's side
        source = if header.get("source").and_then(Value::as_str) == Some("dry-run") { "dry-run" } else { "trace" }.to_string();
        root_out = hroot;
    } else {
        let Some(root) = root else {
            bail!("an strace or an object-store request log needs --root (the directory, or BUCKET[/PREFIX])");
        };
        let mut skip = HashSet::default();
        if m.runner && objectlog::source_of(first).is_none() {
            let mut survey = Survey::default();
            export::strace_with_metrics(open, &strace::abspath(root), exclude, cwd, &m.links, None, None, None, &mut survey)?;
            runner_lanes = survey.runners();
            skip.extend(runner_lanes.iter().copied());
        }
        let ahead = RefCell::default();
        let mut sink = Sink { buf: Vec::new(), r: &mut r, err: None, skip, ahead: &ahead };
        let summary = if let Some(kind) = objectlog::source_of(first) {
            let s = objectlog::export(open, root, exclude, kind, Some(&ahead), &mut sink)?;
            if s.lines == 0 {
                bail!("{}", objectlog::none_under(root, &s.header));
            }
            s
        } else {
            let mo = strace::Opts { instance_roots: m.instance_roots.clone(), chain_gap_us: m.chain_gap_us, block: m.block, ..Default::default() };
            let (s, doc) = export::strace_with_metrics(open, &strace::abspath(root), exclude, cwd, &m.links, Some(&mo), Some(&ahead), None, &mut sink)?;
            traced = doc;
            if s.lines == 0 {
                let r = s.header["root"].as_str().unwrap_or("").to_string();
                bail!("{}", strace::nothing_counted(&[r], if exclude.is_empty() { &[] } else { &["--exclude"] }, s.seen));
            }
            s
        };
        if let Some(e) = sink.err.take() {
            return Err(e);
        }
        source = summary.header.get("source").and_then(Value::as_str).unwrap_or("strace").to_string();
        root_out = summary.header.get("root").and_then(Value::as_str).unwrap_or("").to_string();
    }
    let header = r.header.take().unwrap_or(json!({}));
    let mut d = r.d;
    d.finish();
    let mut mh = header.clone();
    mh["source"] = json!(source);
    let metrics = match traced {
        Some(doc) => doc,
        None => {
            let mut metrics = r.fm.document(&mh)?;
            if r.skipped > 0 {
                metrics["notes"]["lines_not_counted"] = json!(r.skipped);
            }
            metrics
        }
    };
    let untimed = d.untimed;
    d.by_id.iter_mut().for_each(|t| (t.untimed, t.seconds) = (untimed, !header["notes"][export::WHOLE_SECONDS].is_null()));
    let (start, end) = d.span.unwrap_or((0, 0));
    let early = start + (end - start).div_euclid(4);
    let mut parts: Vec<Vec<Part>> = d.by_id.iter().map(|t| parts_of(t, early)).collect();
    for b in parts.iter_mut().flatten().filter_map(|p| p.bulk.as_mut()) {
        by_other_names(b, &header["notes"]);
    }
    let names = d.by_id.iter().map(Template::name).collect();
    Ok(Analysis { header, source, root: root_out, runner_lanes, d, parts, names, metrics })
}

/// Refuse a `--root` that is not the one an exported trace file carries: a directory, or, for an
/// object log's export, a bucket and prefix.
pub fn its_root(carried: &str, root: &str) -> Result<()> {
    if carried.is_empty() {
        bail!("an exported trace file of an abstract's dry run has no root, its paths being relative to a run's --root; leave --root {root} out");
    }
    if strace::abspath(root) != carried && root.trim_matches('/') != carried {
        bail!("an exported trace file carries its root ({carried}); --root {root} is not it");
    }
    Ok(())
}

/// Why an exported trace file gave no call.
pub fn no_call(exclude: &[String]) -> &'static str {
    if exclude.is_empty() { "a trace file with no call in it" } else { "a trace file with no call in it that --exclude leaves" }
}

/// The first of the options only an strace can answer, as the command line names it.
pub fn strace_only(m: &MetricsOpts) -> Option<&'static str> {
    if !m.instance_roots.is_empty() {
        Some("--instance-root")
    } else if m.chain_gap_us.is_some() {
        Some("--chain-gap-us")
    } else {
        None
    }
}

impl Analysis {
    /// The source a capture's record names for this trace (`aeiou-trace capture`'s `ebpf` writes
    /// strace's text, which alone says `strace`): the document's and its metrics' (G25).
    pub fn captured_by(&mut self, source: &str) {
        self.source = source.to_string();
        self.metrics["source"] = json!(source);
    }

    /// The `metrics` section: `aeiou-trace metrics` of the same input.
    pub fn metrics(&self) -> &Value {
        &self.metrics
    }

    fn part(&self, tid: usize, phase: Option<&str>) -> &Part {
        self.parts[tid].iter().find(|p| p.phase == phase).unwrap()
    }

    /// The digest document, with `answers` (facts and answers to open questions, §3.88) checked
    /// against the trace and recorded under `asserted` with `by` and `at` (an answer carrying its
    /// own `by`, a record's, keeps it), or under `rejected` with why; the verdicts stay the
    /// trace's. `application` is what the owner or a record said the traced application is, with
    /// the blind spots that follow, each also a note.
    pub fn document(&self, o: &Opts, answers: &[Value], by: Option<&str>, at: Option<&str>, application: &Value) -> Value {
        let mut notes: BTreeMap<String, Value> = BTreeMap::new();
        if !self.runner_lanes.is_empty() {
            let n = self.runner_lanes.len();
            notes.insert(
                "runner_lanes".into(),
                json!(format!("{n} lane{} set aside as `aeiou run`'s own (the capture's command): a call on a `.aeiou` name, by path or through an open, which no workload's lane makes, or every call on the root; `metrics` counts them", if n == 1 { "" } else { "s" })),
            );
        }
        if let Some(m) = self.header.get("notes").and_then(Value::as_object) {
            for (k, v) in m {
                notes.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in &self.d.notes {
            notes.insert(k.clone(), json!(v));
        }
        if let Some(why) = times_not_told(&self.header) {
            notes.insert("times_not_told".into(), json!(why));
        }
        for b in application.get("blind_spots").and_then(Value::as_array).into_iter().flatten() {
            notes.insert(format!("blind_spot_{}", py(&b["kind"])), b["note"].clone());
        }
        let mut asserted: Vec<Value> = Vec::new();
        let mut rejected: Vec<(usize, Value)> = Vec::new(); // (the answer's index, so rejections keep the answers' order)
        let mut facts: HashMap<(usize, Option<&str>, &str), BTreeMap<String, i64>> = HashMap::default(); // a site: its template, phase, and kind
        let mut questions: Vec<(usize, Vec<&Part>)> = Vec::new();
        let reject = |rejected: &mut Vec<(usize, Value)>, i: usize, why: String| {
            let mut a = answers[i].clone();
            if !a.is_object() {
                a = json!({});
            }
            a["why"] = json!(why);
            rejected.push((i, a));
        };
        let truthy = |v: Option<&Value>| v.filter(|x| !matches!(x, Value::Null | Value::Bool(false)) && x.as_str() != Some("") && x.as_i64() != Some(0)).cloned();
        let record = |asserted: &mut Vec<Value>, part: &Part, a: &Value, kind: &str, value: Value| -> Value {
            let mut e = Map::new();
            e.insert("site".into(), json!(part.tpl));
            e.insert("template".into(), json!(self.names[part.tpl]));
            e.insert(kind.into(), a[kind].clone());
            e.insert(if kind == "fact" { "value" } else { "answer" }.into(), value);
            if let Some(p) = part.phase {
                e.insert("phase".into(), json!(p));
            }
            let name = a[kind].as_str().unwrap_or("");
            if self.parts[part.tpl].iter().filter(|p| p.phase == part.phase && if kind == "fact" { p.has_fact(name) } else { p.asks(name) }).count() > 1 {
                e.insert("kind".into(), json!(part.kind));
            }
            if let Some(n) = truthy(a.get("note")) {
                e.insert("note".into(), n);
            }
            e.insert("by".into(), truthy(a.get("by")).unwrap_or_else(|| json!(by)));
            e.insert("at".into(), truthy(a.get("at")).unwrap_or_else(|| json!(at)));
            if let Some(s) = truthy(a.get("source")) {
                e.insert("source".into(), s);
            }
            let e = Value::Object(e);
            asserted.push(e.clone());
            e
        };

        for (i, a) in answers.iter().enumerate() {
            // the sites an answer is about: its template's, or the one of the phase it names
            let tid = a.get("template").and_then(Value::as_str).and_then(|n| self.names.iter().position(|x| x == n));
            let Some(tid) = tid else {
                reject(&mut rejected, i, "no such template in the trace".into());
                continue;
            };
            let mut ps: Vec<&Part> = self.parts[tid].iter().collect();
            if ps.is_empty() {
                reject(&mut rejected, i, if a.get("fact").is_some() { "not a site".into() } else { "not a site: the template was opened once and read in one run, or never opened".into() });
                continue;
            }
            if let Some(ph) = a.get("phase") {
                let named: Vec<&Part> = ps.iter().copied().filter(|p| p.phase.map_or(false, |x| ph.as_str() == Some(x))).collect();
                if named.is_empty() {
                    let have: Vec<&str> = ps.iter().filter_map(|p| p.phase).collect();
                    reject(&mut rejected, i, format!("no such phase here: {}", if have.is_empty() { "none".into() } else { have.join(", ") }));
                    continue;
                }
                ps = named;
            }
            if let Some(k) = a.get("kind") {
                let named: Vec<&Part> = ps.iter().copied().filter(|p| k.as_str() == Some(p.kind)).collect();
                if named.is_empty() {
                    reject(&mut rejected, i, format!("no such kind here: {}", ps.iter().map(|p| p.kind).collect::<Vec<_>>().join(", ")));
                    continue;
                }
                ps = named;
            }
            if let Some(fact) = a.get("fact") {
                let name = fact.as_str().unwrap_or("\0");
                let v = a.get("value");
                let having: Vec<&Part> = meant(ps.iter().copied().filter(|p| p.has_fact(name)).collect(), a);
                if having.is_empty() {
                    let names: Vec<String> = facts_of(ps[0]).into_iter().map(|(n, _)| n).collect();
                    reject(&mut rejected, i, format!("no such fact for a {} site: {}", ps[0].kind, if names.is_empty() { "none".into() } else { names.join(", ") }));
                    continue;
                }
                let value = match v.and_then(|v| if v.is_i64() || v.is_u64() { v.as_i64() } else { None }) {
                    Some(x) if x >= 1 => x,
                    _ => {
                        reject(&mut rejected, i, "not a whole number of at least 1".into());
                        continue;
                    }
                };
                if let Some(why) = having.iter().find_map(|p| fact_check(&self.d.by_id[p.tpl], p, name, value)) {
                    reject(&mut rejected, i, why);
                    continue;
                }
                for p in having {
                    facts.entry((p.tpl, p.phase, p.kind)).or_default().insert(name.to_string(), value);
                    record(&mut asserted, p, a, "fact", json!(value));
                }
            } else if a.get("question").is_some() {
                questions.push((i, ps));
            } else {
                reject(&mut rejected, i, "neither a fact nor a question".into());
            }
        }

        let empty = BTreeMap::new();
        let mut sites: Vec<Value> = Vec::new();
        for (tid, ps) in self.parts.iter().enumerate() {
            for p in ps {
                let tp = &self.d.by_id[tid];
                let mut s = site_of(tp, p, facts.get(&(tid, p.phase, p.kind)).unwrap_or(&empty), o.candidates, o.epochs, &mut notes);
                // one data set whose files lie on both sides of `WITHIN_MIN_READS` is two sites (RC12)
                if let Some(other) = ps.iter().find(|q| p.kind == "within" && p.as_set && q.kind == "set" && q.phase == p.phase) {
                    let (mine, its): (HashSet<u32>, HashSet<u32>) = (p.paths(tp).collect(), other.paths(tp).collect());
                    if mine.is_disjoint(&its) {
                        s["note"] = json!(format!("{}; {} other file(s) of the template are the set beside it, which may be of the same data set: its files are then both sites'", s["note"].as_str().unwrap_or(""), its.len()));
                    }
                }
                // files written here, or brought here, under another name (RC8): no writer elsewhere
                let of: HashSet<u32> = if tp.from.is_empty() { HashSet::default() } else { p.paths(tp).collect() };
                let mut renamed: BTreeMap<(bool, usize), usize> = BTreeMap::new();
                of.iter().filter_map(|q| tp.from.get(q)).for_each(|&(t, wrote)| *renamed.entry((!wrote, t)).or_insert(0) += 1);
                if p.kind == "set" && s["note"].is_string() && !renamed.is_empty() {
                    let rest = of.len() - renamed.values().sum::<usize>();
                    let each: Vec<String> = renamed.iter().map(|(&(there, t), n)| format!("{n} of {} {} {} and renamed", of.len(), if there { "there as" } else { "written as" }, self.names[t])).collect();
                    let rest = if rest > 0 { format!("; the other {rest} read and never written: a keyed store written elsewhere fits them as well") } else { String::new() };
                    s["note"] = json!(format!("names with a hex field, read, {}: a keyed store that writes under another name first fits them as well{rest}", each.join(", ")));
                }
                sites.push(s);
            }
        }
        // a site is its template, phase, and kind: one phase may hold a set and a `within` (G20)
        let index_of = |sites: &[Value], tid: usize, phase: Option<&str>, kind: &str| sites.iter().position(|s| s["template"] == json!(tid) && s["phase"].as_str() == phase && s["kind"] == kind).unwrap();

        for (i, ps) in questions {
            let a = &answers[i];
            let q = a["question"].as_str().unwrap_or("\0");
            let ans = a.get("answer").cloned().unwrap_or(Value::Null);
            let having: Vec<(&Part, usize)> = meant(ps.iter().copied().filter(|p| p.asks(q)).collect(), a).into_iter().map(|p| (p, index_of(&sites, p.tpl, p.phase, p.kind))).collect();
            if having.is_empty() {
                reject(&mut rejected, i, format!("no such question for a {} site: {}", ps[0].kind, questions_of(ps[0].kind, ps[0].as_set).join(", ")));
                continue;
            }
            let cands = candidates_of(q).unwrap();
            let ans_s = ans.as_str().unwrap_or("\0");
            if !cands.contains(&ans_s) && ans_s != UNKNOWN {
                reject(&mut rejected, i, format!("not one of {}, {UNKNOWN}", cands.join(", ")));
                continue;
            }
            for (p, si) in having {
                let v = &sites[si][q];
                let verdict = v["verdict"].as_str().unwrap_or("").to_string();
                if verdict != "undecided" {
                    if ans_s == verdict || ans_s == UNKNOWN {
                        let n = notes.get("redundant_answers").and_then(Value::as_i64).unwrap_or(0);
                        notes.insert("redundant_answers".into(), json!(n + 1));
                    } else {
                        let why = format!("the trace decided {verdict}: {}", evidence(q, v, ans_s));
                        reject(&mut rejected, i, why);
                    }
                } else if v["refuted"].get(ans_s).is_some_and(Value::is_string) {
                    let why = format!("the trace refuted {ans_s}: {}", evidence(q, v, ans_s));
                    reject(&mut rejected, i, why);
                } else {
                    let e = record(&mut asserted, p, a, "question", ans.clone());
                    let mut mine = Map::new();
                    for k in ["answer", "by", "at", "note"] {
                        if let Some(x) = e.get(k) {
                            mine.insert(k.into(), x.clone());
                        }
                    }
                    sites[si][q]["asserted"] = Value::Object(mine);
                }
            }
        }

        let mut open_items = Vec::new();
        for mut it in open_of(&sites, o.epochs) {
            let si = asking(&sites, &it);
            let answer = sites[si][it["question"].as_str().unwrap()].get("asserted").and_then(|a| a.get("answer")).cloned();
            match answer {
                None => open_items.push(it),
                Some(a) if a == UNKNOWN => {
                    it["answered"] = json!(UNKNOWN);
                    open_items.push(it);
                }
                _ => {}
            }
        }
        rejected.sort_by_key(|(i, _)| *i);
        let rejected: Vec<Value> = rejected.into_iter().map(|(_, r)| r).collect();
        if !rejected.is_empty() {
            notes.insert("rejected_answers".into(), json!(rejected.len()));
        }
        json!({
            "aeiou_digest": FORMAT,
            "source": self.source,
            "root": self.root,
            "ops": self.d.ops,
            "contexts": self.d.lane_ops.len(),
            "projection": {"epochs": o.epochs, "candidates": o.candidates},
            "notes": notes,
            "templates": self.d.by_id.iter().map(|t| t.out(o.paths, &self.names[t.id])).collect::<Vec<_>>(),
            "lanes": self.d.lanes_out(),
            "sites": sites,
            "open": ranked(open_items),
            "asserted": asserted,
            "rejected": rejected,
            "application": application,
            "metrics": self.metrics,
        })
    }

    /// The facts of a site and whether the trace contradicts a value of one (for the tests).
    pub fn fact_names(&self, tid: usize, phase: Option<&str>) -> Vec<String> {
        facts_of(self.part(tid, phase)).into_iter().map(|(n, _)| n).collect()
    }
}

// ---------------------------------------------------------------- the text

/// A site as the report and the interview name it: its template, and its phase when the template is two.
pub fn site_name(site: &Value, phase: &Value) -> String {
    match phase.as_str() {
        Some(p) => format!("{}/{p}", py(site)),
        None => py(site),
    }
}

/// The same of an open item or an answer, with the kind it names where two sites of one phase have
/// its question or fact.
pub fn item_name(it: &Value) -> String {
    let name = site_name(&it["site"], it.get("phase").unwrap_or(&Value::Null));
    it.get("kind").and_then(Value::as_str).map_or(name.clone(), |k| format!("{name} ({k})"))
}

/// One line of evidence about a site, by kind.
pub fn site_line(s: &Value) -> String {
    let f2 = |v: &Value| format!("{:.2}", v.as_f64().unwrap_or(0.0));
    match s["kind"].as_str().unwrap_or("") {
        "set" => format!("{} touches of {} paths, passes {}", s["touches"], s["distinct"], py(&s["epochs"])),
        "keyed" => {
            let a = &s["access"];
            format!("keyed: {} keys, {} written, {} reads ({} after a write, {} re-reads)", a["keys"], a["written"], a["reads"], a["read_after_write"], a["rereads"])
        }
        "bulk_write" => format!(
            "bulk write: {} files in {} save(s), {} rewritten, fsync on {}",
            s["distinct"],
            s["saves"]["count"].as_u64().map_or("an unknown number of".into(), |n| n.to_string()),
            s["rewrite"]["rewritten_paths"],
            pct(s["sync"]["fsync_share"].as_f64().unwrap_or(0.0), 0)
        ),
        "restore" => {
            let when = s["restore"]["resumed"].as_u64().map_or("before the first write".into(), |n| format!("by {n} later start(s), the processes before ended, before any write of their own"));
            format!("restore: {} files, {} read {when}", s["restore"]["files"], bytes_text(s["restore"]["bytes"].as_i64().unwrap_or(0)))
        }
        "metadata" => format!("metadata: {} items, {} removed, no data moved", s["items"], s["lifetime"]["removed"]),
        _ => {
            let line = format!(
                "within one open: {} reads at {} offsets over {}, top tenth {}",
                s["reads"],
                s["distinct_offsets"],
                bytes_text(s["span"].as_i64().unwrap_or(0)),
                f2(&s["skew"]["top_10pct_share"])
            );
            match s["epochs"].as_array() {
                // a search's passes may be as many as its opens
                Some(e) => {
                    let n = |x: Option<u64>| x.unwrap_or(0);
                    let passes = if e.len() <= 12 { format!("passes {}", py(&s["epochs"])) } else { format!("{} passes of {} to {}", e.len(), n(e.iter().filter_map(Value::as_u64).min()), n(e.iter().filter_map(Value::as_u64).max())) };
                    format!("{line}; {} opens of {} files, {passes}", s["touches"], s["distinct"])
                }
                None => line,
            }
        }
    }
}

fn asserted_text(v: &Value) -> String {
    match v.get("asserted") {
        Some(a) if a.is_object() => format!("; asserted {}", py(&a["answer"])),
        _ => String::new(),
    }
}

fn verdict_line(name: &str, v: &Value) -> String {
    let mut line = format!("    {name}: {}", py(&v["verdict"]));
    if v["verdict"] == "undecided" {
        line += &format!("; settles: {}", py(&v["settles"]));
    }
    line + &asserted_text(v)
}

fn size_line(z: &Value) -> String {
    let mut line = format!("    size: {}", py(&z["verdict"]));
    if z["verdict"] == "constant" {
        line += &format!(" {} B", z["bytes"]);
    } else if z["verdict"] == "undecided" {
        line += &format!("; settles: {}", py(&z["settles"]));
    }
    line + &asserted_text(z)
}

/// What a set's opens show of the files opened, and a `within` site's over several files.
fn set_lines(s: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let sel = &s["selection"];
    let mut line = format!("    selection: {}", py(&sel["verdict"]));
    if sel["verdict"] == "undecided" {
        let cons: Vec<String> = sel["consistent"].as_array().into_iter().flatten().map(py).collect();
        line += &format!(" - {}", cons.join(" or "));
        if let Some(n) = sel.get("candidates_for_choose") {
            line += &format!(" (a draw needs a corpus of at least {n})");
        }
    }
    for (k, why) in sel["refuted"].as_object().into_iter().flatten() {
        line += &format!("; {k} refuted: {}", py(why));
    }
    if let Some(st) = sel.get("settles").and_then(Value::as_str).filter(|s| !s.is_empty() && *s != "decided") {
        line += &format!("; settles: {st}");
    }
    out.push(line + &asserted_text(sel));
    let o = &s["order"];
    let mut line = format!("    order: {}", py(&o["verdict"]));
    if o["pairs"].as_i64().unwrap_or(0) != 0 {
        line += &format!(" (ascending {:.2} of {} pairs, step of one {:.2})", o["ascending"].as_f64().unwrap_or(0.0), o["pairs"], o["step_of_one"].as_f64().unwrap_or(0.0));
    }
    if o["sorted"] == "text" {
        line += ", the names sorted as text (10 before 2)";
    }
    if let Some(k) = o.get("step").and_then(Value::as_i64).filter(|&k| k != 1) {
        line += &format!(", a step of {k}");
    }
    if let Some(k) = o.get("skip").and_then(Value::as_i64) {
        line += &format!(", in runs a step of {k} apart");
    }
    // a lane's order over several lanes (G24): the lanes' interleaving beside it, the run's
    if let Some(n) = o.get("lanes").and_then(Value::as_i64).filter(|&n| n > 1) {
        line += &format!("; each lane's, over {n} lanes (merged, the run's interleaving: {})", py(&o["merged"]["verdict"]));
    }
    if let Some(n) = o.get("note").and_then(Value::as_str).filter(|n| !n.is_empty()) {
        line += &format!("; {n}");
    }
    out.push(line + &asserted_text(o));
    let sh = &s["shares"];
    if sh["lanes"].as_i64().unwrap_or(0) > 1 {
        let t: Vec<String> = sh["touches"].as_array().map(|a| a.iter().map(|x| x.to_string()).collect()).unwrap_or_default();
        out.push(format!("    shares: {} over {} lanes (touches a lane {}, which the run may split)", py(&sh["verdict"]), sh["lanes"], t.join(", ")));
    }
    out
}

fn kind_lines(s: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match s["kind"].as_str().unwrap_or("") {
        "metadata" => {
            out.push(format!("    life: {} (each lane's); phases: {} (the run's, shown)", py(&s["life"]["verdict"]), py(&s["life"]["phases"])));
            let lanes: Vec<String> = s["items_a_lane"].as_array().into_iter().flatten().map(py).collect();
            out.push(format!("    items a lane: {} (the run's split, shown)", lanes.join(", ")));
            let lt = &s["lifetime"];
            if lt["ns"]["n"].as_u64().unwrap_or(0) > 0 {
                out.push(format!("    lifetime: p50 {} over {} removed", ns_text(p50(&lt["ns"]) as f64), lt["removed"]));
            }
        }
        "keyed" => {
            let lag = &s["lag"];
            let mut line = format!("    lag: {}", py(&lag["verdict"]));
            if lag["ns"]["n"].as_u64().unwrap_or(0) > 0 {
                line += &format!(" (write to read p50 {}, {} touches between, {} read(s))", ns_text(p50(&lag["ns"]) as f64), p50(&lag["touches"]), lag["ns"]["n"]);
            }
            out.push(line);
            for q in ["origin", "reuse"] {
                out.push(verdict_line(q, &s[q]));
            }
        }
        "bulk_write" => {
            let sv = &s["saves"];
            let mut line = match sv["count"].as_u64() {
                Some(n) => format!("    saves: {}, {n} save(s)", py(&sv["verdict"])),
                None => verdict_line("saves", sv),
            };
            if sv["interval_ns"]["n"].as_u64().unwrap_or(0) > 0 {
                line += &format!(", interval p50 {}", ns_text(p50(&sv["interval_ns"]) as f64));
            }
            out.push(line);
            let rt = &s["retention"];
            let mut line = format!("    retention: {}", py(&rt["verdict"]));
            if rt["verdict"] == "keeps" {
                line += &format!(" {}", rt["n"]);
            }
            if let Some(n) = rt["held"].as_u64() {
                line += &format!(" (nothing deleted; {n} held, the others written over)");
            }
            if rt["verdict"] == "undecided" {
                if let Some(n) = rt["untold"].as_u64() {
                    line += &format!(" ({n} file(s) deleted after others of the same burst were written)");
                }
                line += &format!("; settles: {}", py(&rt["settles"]));
            }
            if rt["unsafe"].as_u64().unwrap_or(0) > 0 {
                line += &format!(" ({} file(s) deleted before the next save was stable)", rt["unsafe"]);
            }
            out.push(line);
            let r = &s["rewrite"];
            let how = if r["verdict"] == "replaced" { format!("{} path(s) replaced by a rename, {} time(s)", r["replaced_paths"], r["replaced"]) } else { format!("{} path(s) written again", r["rewritten_paths"]) };
            let settles = if r["verdict"] == "undecided" { format!("; settles: {}", py(&r["settles"])) } else { String::new() };
            out.push(format!("    rewrite: {} ({how}){settles}", py(&r["verdict"])));
            for f in s["fields"].as_array().into_iter().flatten() {
                let rng = if f["kind"] == "int" { format!(" {}..{}", py(&f["min"]), py(&f["max"])) } else { String::new() };
                let n = f["values"].as_i64().unwrap_or(0);
                let mut line = format!("    field {}: {} ({} value{}{rng})", py(&f["name"]), py(&f["verdict"]), n, if n != 1 { "s" } else { "" });
                if f["verdict"] == "undecided" {
                    line += &format!("; settles: {}", py(&f["settles"]));
                }
                out.push(line);
            }
            let lb = &s["label"];
            let mut line = format!("    label: {}", py(&lb["verdict"]));
            for (k, why) in lb["refuted"].as_object().into_iter().flatten() {
                line += &format!("; {k} refuted: {}", py(why));
            }
            let supports: Vec<String> = lb["supports"].as_array().into_iter().flatten().map(py).collect();
            if !supports.is_empty() {
                line += &format!("; supports: {}", supports.join(", "));
            }
            if lb["verdict"] == "undecided" {
                line += &format!("; settles: {}", py(&lb["settles"]));
            }
            out.push(line + &asserted_text(lb));
        }
        "restore" => {}
        _ => {
            out.push(format!("    reuse: {:.2} of the reads revisit an offset; runs p50 {} max {}", s["reuse_share"].as_f64().unwrap_or(0.0), p50(&s["runs"]), s["runs"]["max"]));
            for q in ["skew", "memory", "dependency"] {
                out.push(verdict_line(q, &s[q]));
            }
            if s.get("selection").is_some() {
                out.extend(set_lines(s));
            }
            if let Some(n) = s["note"].as_str() {
                out.push(format!("    note: {n}"));
            }
        }
    }
    if s.get("size").is_some() {
        out.push(size_line(&s["size"]));
    }
    out
}

/// The order a site's projection is written in: its facts' order.
fn projection_rank(k: &str) -> (usize, String) {
    let r = match k {
        _ if k.starts_with("values:") => 0,
        "candidates" | "keys" | "size" => 1,
        "passes" | "requests" => 2,
        "keep" => 3,
        "writers" => 4,
        _ => 5,
    };
    (r, k.to_string())
}

/// The text report of a document.
/// A template's `space` as the report says it: only what happened.
fn space_text(sp: &Value) -> String {
    let n = |k: &str| sp[k].as_i64().unwrap_or(0);
    let mut parts = Vec::new();
    if n("truncating_opens") > 0 {
        parts.push(format!("{} truncating opens ({} of a path written before, {} of one not seen before)", n("truncating_opens"), n("truncating_opens_of_written"), n("truncating_opens_of_unseen")));
    }
    for k in ["truncate", "ftruncate"] {
        if n(k) > 0 {
            parts.push(format!("{k} {}", n(k)));
        }
    }
    if n("to_zero") > 0 {
        parts.push(format!("{} to length 0", n("to_zero")));
    }
    for (mode, c) in sp["fallocate"].as_object().into_iter().flatten() {
        parts.push(format!("fallocate {mode} {c}"));
    }
    if n("freed_ranges_bytes") > 0 {
        parts.push(format!("ranges freed {}", bytes_text(n("freed_ranges_bytes"))));
    }
    if n("truncated_bytes") > 0 || n("truncates_of_unknown_size") > 0 {
        parts.push(format!("truncates discarded {}, {} of a size the trace does not show", bytes_text(n("truncated_bytes")), n("truncates_of_unknown_size")));
    }
    parts.join("; ")
}

/// The faults an eBPF capture saw on mappings, as `metrics` holds them: how many, over what bytes.
fn faults_text(doc: &Value, of: &str) -> Option<String> {
    let f = &doc["metrics"]["faults"];
    f["faults"].as_u64().filter(|&n| n > 0).map(|n| format!("{n}{of} over {}", bytes_text(f["bytes"].as_i64().unwrap_or(0))))
}

/// What a document's reads of mapped ranges do not say (RC9), or None where it has none.
pub fn mapped_not_read(doc: &Value) -> Option<String> {
    let sum = |k: &str| doc["templates"].as_array().into_iter().flatten().filter_map(|t| t["mapped"][k].as_i64()).sum::<i64>();
    let (ranges, bytes) = (sum("ranges"), sum("bytes"));
    let seen = faults_text(doc, " faults").map_or("a capture with --source ebpf counts the pages touched".into(), |f| format!("the capture saw {f} (metrics.faults), what the kernel mapped around each not counted"));
    (ranges > 0).then(|| format!("{ranges} mapped range(s), {} in all, are counted as reads of every byte, where the application may have read a part of them, or only written there: their files' sizes and offsets are not decided; {seen}", bytes_text(bytes)))
}

pub fn render(doc: &Value) -> String {
    let mut out: Vec<String> = Vec::new();
    let arr = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let what = match doc.get("trace") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => py(&doc["root"]),
    };
    let (templates, sites, open) = (arr(&doc["templates"]), arr(&doc["sites"]), arr(&doc["open"]));
    let (asserted, rejected) = (arr(&doc["asserted"]), arr(&doc["rejected"]));
    let mut head = format!(
        "digest of {what}: {} ops on {} lane(s) under {}; {} path template(s), {} site(s), {} open question(s)",
        doc["ops"],
        doc["contexts"],
        py(&doc["root"]),
        templates.len(),
        sites.len(),
        open.len()
    );
    if !asserted.is_empty() {
        head += &format!(", {} asserted", asserted.len());
    }
    if !rejected.is_empty() {
        head += &format!(", {} rejected", rejected.len());
    }
    out.push(head);
    out.push("templates:".into());
    for t in &templates {
        let mut ops: Vec<(&String, i64)> = t["ops"].as_object().into_iter().flatten().map(|(k, v)| (k, v.as_i64().unwrap_or(0))).collect();
        ops.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let ops: Vec<String> = ops.iter().map(|(k, v)| format!("{k} {v}")).collect();
        let mut line = format!("  {:>3}  {}  {} paths, {} opens; ops {}", py(&t["id"]), py(&t["template"]), t["paths"], t["opens"], ops.join(", "));
        if t["bytes_read"].as_i64().unwrap_or(0) != 0 {
            line += &format!("; read {} (request p50 {})", bytes_text(t["bytes_read"].as_i64().unwrap_or(0)), bytes_text(p50(&t["read_size"])));
            if let Some(b) = t["mapped"]["bytes"].as_i64() {
                line += &format!(", {} of it mapped ranges, not bytes touched", bytes_text(b));
            }
        }
        if t["bytes_written"].as_i64().unwrap_or(0) != 0 {
            line += &format!("; wrote {} (request p50 {})", bytes_text(t["bytes_written"].as_i64().unwrap_or(0)), bytes_text(p50(&t["write_size"])));
        }
        let offs: Vec<String> = t["offsets"].as_object().into_iter().flatten().map(|(k, v)| format!("{k} {v}")).collect();
        if !offs.is_empty() {
            line += &format!("; offsets {}", offs.join(", "));
        }
        out.push(line);
        if let Some(sp) = t.get("space") {
            out.push(format!("       space: {}", space_text(sp)));
        }
        for f in arr(&t["fields"]) {
            let rng = if f["kind"] == "int" { format!(" {}..{}", py(&f["min"]), py(&f["max"])) } else { String::new() };
            let width = match f["width"].as_i64() {
                Some(w) if w != 0 => format!("width {w}"),
                _ => "no fixed width".into(),
            };
            out.push(format!("       {}: {}, {width}, {} value(s){rng}", py(&f["name"]), py(&f["kind"]), f["values"]));
        }
        for p in arr(&t["raw_paths"]) {
            out.push(format!("       {}", py(&p)));
        }
    }
    if let Some(f) = faults_text(doc, ",") {
        out.push(format!("  faults on mappings: {f} (metrics.faults)"));
    }
    out.push("lanes:".into());
    for lane in arr(&doc["lanes"]) {
        let folded = lane["phases_folded"].as_u64().map_or(String::new(), |n| format!("; {n} phases, folded by template and motif"));
        out.push(format!("  lane {}: {} ops{folded}", lane["lane"], lane["ops"]));
        for (i, p) in arr(&lane["phases"]).iter().enumerate() {
            let mut line = format!("    phase {}  {} x{} on template {}", i + 1, py(&p["motif"]), p["units"], p["template"]);
            let reps: Vec<String> = p["repeats"].as_object().into_iter().flatten().map(|(k, h)| format!("{k} p50 {} max {}", p50(h), h["max"])).collect();
            if !reps.is_empty() {
                line += &format!("; repeats {}", reps.join(", "));
            }
            if p["think"]["n"].as_u64().unwrap_or(0) > 0 {
                line += &format!("; think p50 {}", ns_text(p50(&p["think"]) as f64));
            }
            if p["bytes_read"].as_i64().unwrap_or(0) != 0 {
                line += &format!("; read {}", bytes_text(p["bytes_read"].as_i64().unwrap_or(0)));
            }
            if p["bytes_written"].as_i64().unwrap_or(0) != 0 {
                line += &format!("; wrote {}", bytes_text(p["bytes_written"].as_i64().unwrap_or(0)));
            }
            out.push(line);
        }
    }
    out.push("sites:".into());
    for s in &sites {
        let mut line = format!("  site {} (template {}): {}", site_name(&s["template"], &s["phase"]), s["template"], site_line(s));
        if let Some(pr) = s.get("projection").filter(|p| p.is_object()) {
            let asserted_facts: Vec<String> = pr["asserted"].as_array().into_iter().flatten().map(py).collect();
            if !asserted_facts.is_empty() {
                let mut kv: Vec<(&String, &Value)> = pr.as_object().unwrap().iter().filter(|(k, v)| *k != "asserted" && !v.is_null()).collect();
                kv.sort_by_key(|(k, _)| projection_rank(k));
                let kv: Vec<String> = kv.iter().map(|(k, v)| format!("{k} {}", py(v))).collect();
                line += &format!("; projected at {} (asserted: {})", kv.join(", "), asserted_facts.join(", "));
            }
        }
        out.push(line);
        if s["kind"] != "set" {
            out.extend(kind_lines(s));
            continue;
        }
        out.extend(set_lines(s));
        out.push(size_line(&s["size"]));
    }
    let pr = &doc["projection"];
    let cands = match pr["candidates"].as_i64() {
        Some(c) if c != 0 => format!(", {c} candidates"),
        _ => String::new(),
    };
    out.push(format!("open questions (projected over {} pass(es){cands}):", pr["epochs"]));
    if open.is_empty() {
        out.push("  none: the trace decides every verdict".into());
    }
    for it in &open {
        let cands: Vec<String> = it["candidates"].as_array().into_iter().flatten().map(py).collect();
        let mut line = format!(
            "  {}. site {} {}: {}; divergence {:.3}",
            it["rank"],
            item_name(it),
            py(&it["question"]),
            cands.join(" | "),
            it["divergence"].as_f64().unwrap_or(0.0)
        );
        if let Some(a) = it.get("answered") {
            line += &format!("; answered: {}", py(a));
        }
        out.push(line);
        out.push(format!("     ask: {}", py(&it["ask"])));
        out.push(format!("     settles: {}", py(&it["settles"])));
        let sc = &it["at_scale"];
        if sc.get("choose").is_some() {
            let f3 = |v: &Value| format!("{:.3}", v.as_f64().unwrap_or(0.0));
            out.push(format!(
                "     at {} pass(es): never read {} under choose, {} under consume; re-reads {} and {} of the touches",
                sc["epochs"],
                f3(&sc["choose"]["never_read_share"]),
                f3(&sc["consume"]["never_read_share"]),
                f3(&sc["choose"]["repeat_share"]),
                f3(&sc["consume"]["repeat_share"])
            ));
        } else if let Some(n) = sc.get("note") {
            out.push(format!("     at scale: {}", py(n)));
        }
    }
    let app = &doc["application"];
    if app.is_object() && !app.as_object().unwrap().is_empty() {
        let mut line = format!("application: {}", py(&app["display"]));
        match app.get("version").and_then(Value::as_str).filter(|v| !v.is_empty()) {
            Some(v) => line += &format!(" {v}"),
            None => line += " (version unknown)",
        }
        match app.get("record").filter(|r| !r.is_null() && r.as_str() != Some("")) {
            Some(r) => {
                line += &format!("; record {}", py(r));
                if app.get("exact") != Some(&json!(true)) {
                    line += ", suggestions only";
                }
            }
            None => line += "; no record",
        }
        out.push(line);
        for (k, v) in app.get("options").and_then(Value::as_object).into_iter().flatten() {
            out.push(format!("  {k}: {}", py(v)));
        }
        for b in app.get("blind_spots").and_then(Value::as_array).into_iter().flatten() {
            out.push(format!("  blind spot ({}): {}", py(&b["kind"]), py(&b["note"])));
        }
    }
    if !asserted.is_empty() {
        out.push("asserted:".into());
        for a in &asserted {
            let (kind, value) = if a.get("fact").is_some() { ("fact", &a["value"]) } else { ("question", &a["answer"]) };
            let mut line = format!("  site {} {}: {}", item_name(a), py(&a[kind]), py(value));
            if let Some(n) = a.get("note").and_then(Value::as_str).filter(|n| !n.is_empty()) {
                line += &format!(" ({n})");
            }
            out.push(line + &format!("; by {}, {}", py(&a["by"]), py(&a["at"])));
        }
    }
    if !rejected.is_empty() {
        out.push("rejected:".into());
        let get = |r: &Value, k: &str| py(r.get(k).unwrap_or(&Value::Null));
        for r in &rejected {
            let what = if r.get("fact").is_some() { format!("{} {}", get(r, "fact"), get(r, "value")) } else { format!("{} {}", get(r, "question"), get(r, "answer")) };
            let what = r.get("kind").and_then(Value::as_str).map_or(what.clone(), |k| format!("({k}) {what}"));
            out.push(format!("  {} {what}: {}", get(r, "template"), get(r, "why")));
        }
    }
    out.iter().map(|l| printable(l)).collect::<Vec<_>>().join("\n") + "\n"
}

/// A line of text for a terminal: a control character, which a file's name may hold, escaped (RC5).
pub(crate) fn printable(line: &str) -> String {
    line.chars().map(|c| if c.is_control() { c.escape_default().to_string() } else { c.to_string() }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The entries of a lane looked at, in a template's lives and in its saves.
        pub(crate) static LOOKED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// RC4: a template's table of its lanes' op kinds, and a save's of its lanes, were read from
    /// the start at every call, so a trace with a task a file took a time quadratic in its tasks.
    #[test]
    fn a_call_looks_up_its_lane_and_never_walks_the_lanes() {
        let looked = |lanes: usize| {
            let mut text = String::new();
            for i in 0..lanes {
                // a task a file, all in one burst: every open starts before the first has ended
                let (p, f, t) = (1000 + i, format!("/d/{i:06}.bin"), 1_700_000_000.0 + i as f64 * 1e-5);
                text += &format!("{p} {t:.6} openat(AT_FDCWD</d>, \"{f}\", O_WRONLY|O_CREAT, 0666) = 3<{f}> <0.000001>\n");
            }
            for i in 0..lanes {
                let (p, f, t) = (1000 + i, format!("/d/{i:06}.bin"), 1_700_000_001.0 + i as f64 * 1e-5);
                text += &format!("{p} {t:.6} write(3<{f}>, \"x\"..., 100) = 100 <0.000001>\n");
                text += &format!("{p} {:.6} close(3<{f}>) = 0 <0.000001>\n", t + 2e-6);
            }
            let first = text.lines().next().map(|l| format!("{l}\n")).unwrap();
            let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
            LOOKED.with(|c| c.set(0));
            let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
            let doc = an.document(&Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null);
            assert_eq!(doc["lanes"].as_array().unwrap().len(), lanes);
            LOOKED.with(|c| c.get())
        };
        let (a, b) = (looked(100), looked(400));
        assert!(a >= 300 && b <= 5 * a, "{a} entries looked at for 100 lanes, {b} for 400");
    }

    /// A lane's phases are in the order its calls are in the trace, whatever their stamps say:
    /// a host's wall clock stepped back during the capture (strace stamps with it) must not
    /// reorder them (found in IO500's blind test, 2026-12-16: a 0.81 s step put mdtest-hard-stat
    /// after mdtest-easy-delete).
    #[test]
    fn a_lanes_phases_follow_the_trace_not_a_stepped_clock() {
        let mut text = String::new();
        let mut t = 1_700_000_000.0_f64;
        for (dir, op) in [("w", "write"), ("w", "write"), ("r", "read"), ("r", "read")] {
            if dir == "r" && op == "read" && text.contains("/d/r/") == false {
                t -= 5.0; // the wall clock steps back between the writes and the reads
            }
            for i in 0..3 {
                let path = format!("/d/{dir}/{i}.bin");
                let flags = if op == "write" { "O_WRONLY|O_CREAT" } else { "O_RDONLY" };
                text += &format!("100 {t:.6} openat(AT_FDCWD</d>, \"{path}\", {flags}) = 3<{path}> <0.000010>\n");
                t += 0.001;
                text += &format!("100 {t:.6} {op}(3<{path}>, \"x\"..., 100) = 100 <0.000010>\n");
                t += 0.001;
                text += &format!("100 {t:.6} close(3<{path}>) = 0 <0.000005>\n");
                t += 0.001;
            }
        }
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        let doc = an.document(&Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null);
        let templates: Vec<String> = doc["templates"].as_array().unwrap().iter().map(|t| t["template"].as_str().unwrap().to_string()).collect();
        let phases: Vec<String> = doc["lanes"][0]["phases"].as_array().unwrap().iter().map(|p| templates[p["template"].as_u64().unwrap() as usize].clone()).collect();
        assert_eq!(phases.first().map(String::as_str), Some("w/{a}.bin"), "{phases:?}");
        assert_eq!(phases.last().map(String::as_str), Some("r/{a}.bin"), "{phases:?}");
    }

    /// The first site of an strace in which each `(pid, path)` is an open, a read, and a close,
    /// a millisecond apart, in the order given.
    fn first_set(reads: &[(u32, String)]) -> Value {
        let (mut text, mut t) = (String::new(), 1_700_000_000.0f64);
        for (pid, p) in reads {
            let path = format!("/d/{p}");
            text += &format!("{pid} {t:.6} openat(AT_FDCWD</d>, \"{path}\", O_RDONLY) = 3<{path}> <0.000010>\n");
            text += &format!("{pid} {:.6} read(3<{path}>, \"x\"..., 100) = 100 <0.000010>\n", t + 0.0002);
            text += &format!("{pid} {:.6} close(3<{path}>) = 0 <0.000005>\n", t + 0.0004);
            t += 0.001;
        }
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        let doc = an.document(&Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null);
        doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "set").cloned().unwrap_or_else(|| panic!("no set site: {doc}"))
    }

    /// G24 (stage B, 2026-12-17): a set's order is each lane's own, the lanes' interleaving shown
    /// and never judged; how the lanes share the set is said. IO500's mdtest-easy: four ranks,
    /// each making its own items in order in its own tree, read as `permuted` or `other` merged.
    #[test]
    fn a_sets_order_is_each_lanes_own_and_its_shares_are_said() {
        // four lanes, each scanning its own share (names not zero-padded: f.10 after f.9)
        let mut reads = vec![];
        for i in 0..12 {
            for lane in 0..4u32 {
                reads.push((100 + lane, format!("t{lane}/f.{i}")));
            }
        }
        let s = first_set(&reads);
        assert_eq!(s["order"]["verdict"], "sequential", "{}", s["order"]);
        assert_eq!((s["order"]["step"].as_i64(), s["order"]["lanes"].as_i64()), (Some(1), Some(4)), "{}", s["order"]);
        assert!(s["order"]["merged"]["verdict"].is_string() && s["order"]["merged"]["verdict"] != "sequential", "{}", s["order"]);
        assert_eq!(s["shares"], serde_json::json!({"lanes": 4, "verdict": "disjoint", "touches": [12, 12, 12, 12]}));
        let report = render(&serde_json::json!({"sites": [s.clone()], "templates": [], "lanes": [], "notes": {}}));
        assert!(report.contains("order: sequential (ascending 1.00 of 44 pairs, step of one 1.00); each lane's, over 4 lanes (merged, the run's interleaving: other)"), "{report}");
        assert!(report.contains("    shares: disjoint over 4 lanes (touches a lane 12, 12, 12, 12, which the run may split)"), "{report}");

        // four workers taking every fourth of one sorted list: each lane a scan of step 4
        let reads: Vec<(u32, String)> = (0..48).map(|i| (100 + (i % 4) as u32, format!("s/f.{i}"))).collect();
        let s = first_set(&reads);
        assert_eq!((s["order"]["verdict"].as_str(), s["order"]["step"].as_i64()), (Some("sequential"), Some(4)), "{}", s["order"]);
        assert_eq!(s["order"]["merged"]["verdict"], "sequential", "{}", s["order"]);
        assert_eq!(s["shares"]["verdict"], "disjoint");

        // one lane, names not zero-padded, in their numeric order: a scan, not a shuffle
        let reads: Vec<(u32, String)> = (0..20).map(|i| (100, format!("s/f.{i}"))).collect();
        let s = first_set(&reads);
        assert_eq!((s["order"]["verdict"].as_str(), s["order"]["step"].as_i64()), (Some("sequential"), Some(1)), "{}", s["order"]);
        assert_eq!(s["shares"], serde_json::json!({"lanes": 1, "verdict": "one_lane", "touches": [20]}));

        // two lanes, each reading every path in its own shuffle: each permuted, the set the same
        let shuffle = |m: u64| -> Vec<usize> {
            let (mut idx, mut below): (Vec<usize>, _) = ((0..40).collect(), numbers(m));
            (1..40).rev().for_each(|i| idx.swap(i, below(i + 1)));
            idx
        };
        let (a, b) = (shuffle(1), shuffle(2));
        let reads: Vec<(u32, String)> = (0..40).flat_map(|k| [(100, format!("s/f.{}", a[k])), (101, format!("s/f.{}", b[k]))]).collect();
        let s = first_set(&reads);
        assert_eq!(s["order"]["verdict"], "permuted", "{}", s["order"]);
        assert_eq!(s["shares"]["verdict"], "same");
    }

    /// Numbers below the argument, the same for one seed (xorshift).
    fn numbers(seed: u64) -> impl FnMut(usize) -> usize {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move |n| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 16) as usize % n
        }
    }

    fn shuffled(mut v: Vec<usize>, r: &mut impl FnMut(usize) -> usize) -> Vec<usize> {
        for i in (1..v.len()).rev() {
            v.swap(i, r(i + 1));
        }
        v
    }

    /// The set of files read whole in this order, by two lanes in turn.
    fn set_of(ids: &[usize]) -> Value {
        first_set(&ids.iter().enumerate().map(|(k, i)| (100 + (k % 2) as u32, format!("s/{i:04}.bin"))).collect::<Vec<_>>())
    }

    /// RC12: files named by unpadded numbers and read in the order `sorted` gives the names, `img_10`
    /// before `img_2`, had the order `other`, and the true answer `sequential` was refused.
    #[test]
    fn a_scan_in_the_order_of_the_names_as_text_is_one() {
        let order = |reads: &[(u32, String)]| first_set(reads)["order"].clone();
        let by = |names: &[String], dirs: bool| {
            let mut v = names.to_vec();
            v.sort_by(|a, b| if dirs { a.split('/').cmp(b.split('/')) } else { a.cmp(b) });
            v
        };
        let said = |o: &Value| (o["verdict"].as_str().unwrap().to_string(), o["sorted"].as_str().unwrap_or("").to_string(), o["step"].as_i64().unwrap_or(0));
        let text = |step| ("sequential".to_string(), "text".to_string(), step);
        for n in [12usize, 40, 150, 1000] {
            let names: Vec<String> = (0..n).map(|i| format!("v/img_{i}.npy")).collect();
            let sorted = by(&names, false);
            let passes = |v: &[String], lane: &dyn Fn(usize) -> u32| (0..2).flat_map(|_| v.iter().enumerate().map(|(i, p)| (100 + lane(i), p.clone()))).collect::<Vec<_>>();
            assert_eq!(said(&order(&passes(&sorted, &|_| 0))), text(1), "{n}");
            // ranks that take every other file, workers that take batches of four
            if n >= 40 {
                assert_eq!(said(&order(&passes(&sorted, &|i| (i % 2) as u32))), text(2), "{n}");
            }
            if n >= 150 {
                let o = order(&passes(&sorted, &|i| (i / 4 % 2) as u32));
                assert_eq!((said(&o), &o["skip"]), (text(1), &json!(5)), "{n}: {o}");
            }
            // in the order of the numbers it is what it was
            let o = order(&passes(&names, &|_| 0));
            assert_eq!((said(&o), o.get("sorted")), (("sequential".into(), String::new(), 1), None), "{n}");
        }
        // a directory at a time, as ImageFolder, and whole paths, as sorted: `a-b/` is before `a/` in
        // the second alone
        let names: Vec<String> = ["s/a", "s/a-b"].iter().flat_map(|d| (0..25).map(move |i| format!("{d}/{i}.jpg"))).collect();
        let (dirs, whole) = (by(&names, true), by(&names, false));
        assert_ne!(dirs, whole);
        let site = |v: &[String]| first_set(&v.iter().filter(|p| p.starts_with("s/a/")).map(|p| (100, p.clone())).collect::<Vec<_>>())["order"].clone();
        assert_eq!((said(&site(&dirs)), said(&site(&whole))), (text(1), text(1)));
        let names: Vec<String> = [1, 2, 10].iter().flat_map(|c| (0..25).map(move |i| format!("c{c}/{i}.jpg"))).collect();
        assert_eq!(said(&order(&by(&names, true).into_iter().map(|p| (100, p)).collect::<Vec<_>>())), text(1));
        // one step back, as a validation set of two runs of it: not refused either answer
        let mut two = by(&(0..40).map(|i| format!("v/img_{i}.npy")).collect::<Vec<_>>(), false);
        two.rotate_left(15);
        two.swap(0, 24);
        assert_ne!(order(&two.into_iter().map(|p| (100, p)).collect::<Vec<_>>())["verdict"], "other");

        // no shuffle is one by the second look, of few files or many, nor loses `permuted`
        let r = &mut numbers(5);
        for (n, passes, least) in [(12usize, 1, 0), (12, 4, 150), (40, 1, 150), (110, 1, 198), (110, 2, 198)] {
            let mut permuted = 0;
            for _ in 0..200 {
                let reads: Vec<(u32, String)> = (0..passes).flat_map(|_| shuffled((0..n).collect(), r)).map(|i| (100, format!("v/img_{i}.npy"))).collect();
                let o = order(&reads);
                assert!(o["verdict"] != "sequential" && o.get("sorted").is_none(), "{n} files: {o}");
                permuted += usize::from(o["verdict"] == "permuted");
            }
            assert!(permuted >= least, "{n} files in {passes} passes: {permuted} of 200 permuted");
        }
    }

    /// Passes that overlap (prefetch, several workers) are passes still (RC2, 2026-12-29): four
    /// shuffles of 64 files, one pair swapped at each boundary, read as a draw with replacement
    /// ("passes of unequal length 8-63"), every file touched exactly four times.
    #[test]
    fn passes_that_overlap_are_not_a_draw() {
        let r = &mut numbers(1);
        let mut ids: Vec<usize> = vec![];
        for _ in 0..4 {
            ids.extend(shuffled((0..64).collect(), r));
        }
        for b in [64, 128, 192] {
            ids.swap(b - 1, b);
        }
        let s = set_of(&ids);
        let sel = &s["selection"];
        assert!(s["epochs"].as_array().unwrap().len() > 4, "the greedy passes are not the passes: {}", s["epochs"]);
        assert_eq!((sel["verdict"].as_str(), sel["consume"].clone()), (Some("consume"), json!({"epoch": 64, "overlap": 2})), "{sel}");
        assert!(sel["refuted"]["choose"].as_str().unwrap().contains("the passes overlap"), "{sel}");
        assert_eq!(s["facts"][1]["least"], 4, "four passes, not the greedy ones' count: {}", s["facts"]);

        // the last pass cut short
        ids.truncate(64 * 3 + 40);
        let s = set_of(&ids);
        assert_eq!((s["selection"]["verdict"].as_str(), s["facts"][1]["least"].as_i64()), (Some("consume"), Some(3)), "{}", s["selection"]);

        // four copies of the list shuffled as one: too even for a draw, and no pass to be seen
        let ids = shuffled((0..256).map(|i| i % 64).collect(), r);
        let sel = &set_of(&ids)["selection"];
        assert_eq!((sel["verdict"].as_str(), sel["consistent"].clone()), (Some("undecided"), json!(["consume"])), "{sel}");
        assert!(sel["refuted"]["choose"].is_string(), "{sel}");

        // passes that leave a different few out, and overlap
        let mut ids: Vec<usize> = vec![];
        for _ in 0..5 {
            ids.extend(shuffled((0..100).collect(), r).into_iter().take(96));
        }
        for b in [96, 192, 288, 384] {
            ids[b - 6..b + 6].reverse();
        }
        let sel = &set_of(&ids)["selection"];
        assert_eq!((sel["verdict"].as_str(), sel["consistent"].clone()), (Some("undecided"), json!(["consume"])), "{sel}");

        // three files twice, overlapping: a draw does as much one time in six
        let sel = &set_of(&[0, 1, 0, 2, 1, 2])["selection"];
        assert_eq!((sel["verdict"].as_str(), sel["consistent"].clone()), (Some("undecided"), json!(["consume", "choose"])), "{sel}");
        assert!(sel["settles"].as_str().unwrap().starts_with("6 passes"), "{sel}");
    }

    /// And a draw is a draw: uniform, over a corpus larger than what it touched, or of files of
    /// more than one weight.
    #[test]
    fn a_draw_with_replacement_is_still_one() {
        let mut between = 0;
        for seed in 1..40 {
            let r = &mut numbers(seed);
            for (n, k) in [(64, 256), (50, 120), (400, 600), (12, 60)] {
                let ids: Vec<usize> = (0..k).map(|_| r(n)).collect();
                let sel = &set_of(&ids)["selection"];
                // one in some thirty is as a few passes over a part of the set would be (RC9)
                between += i32::from(sel["verdict"] == "undecided");
                assert!(sel["verdict"] == "choose" || sel["consistent"] == json!(["consume", "choose"]), "seed {seed}, {k} of {n}: {sel}");
            }
            // 8 files of 64 weighing four times the others, each pass a shuffle of the weighted list
            let list: Vec<usize> = (0..64).chain((0..8).cycle().take(24)).collect();
            let mut ids = vec![];
            for _ in 0..4 {
                ids.extend(shuffled(list.clone(), r));
            }
            let sel = &set_of(&ids)["selection"];
            between += i32::from(sel["verdict"] == "undecided");
            assert!(sel["verdict"] == "choose" || sel["consistent"] == json!(["consume", "choose"]), "seed {seed}, two weights: {sel}");
        }
        assert!(between <= 12, "{between} of 195 undecided");
    }

    /// Passes of one length are a permutation's only where a draw with replacement would seldom
    /// make them (RC5, 2026-12-30): two files read a b a b came of a draw one time in four and
    /// were `consume`, decided. Over few files the false verdicts stay near one in twenty.
    #[test]
    fn equal_passes_over_few_files_may_be_a_draw() {
        let sel = &set_of(&[0, 1, 0, 1])["selection"];
        assert_eq!((sel["verdict"].as_str(), sel["consistent"].clone()), (Some("undecided"), json!(["consume", "choose"])), "{sel}");
        assert!(sel["settles"].as_str().unwrap().starts_with("5 passes"), "{sel}");
        assert_eq!(set_of(&[0, 1].repeat(5))["selection"]["verdict"], "consume");
        // four files twice: 1.4 %; three: 6.7 %
        assert_eq!(set_of(&[0, 1, 2, 3, 2, 0, 3, 1])["selection"]["verdict"], "consume");
        assert_eq!(set_of(&[0, 1, 2, 2, 0, 1])["selection"]["verdict"], "undecided");
        // three of four a pass, another left out each time: not a draw decided, either
        assert_eq!(set_of(&[0, 1, 2, 2, 3, 0])["selection"]["verdict"], "undecided");
        // a hundred files, two passes that leave four out
        let r = &mut numbers(5);
        let ids: Vec<usize> = (0..2).flat_map(|_| shuffled((0..100).collect(), r).into_iter().take(96)).collect();
        assert_eq!(set_of(&ids)["selection"]["verdict"], "consume");
        for (n, k) in [(2, 3), (2, 4), (2, 6), (3, 4), (3, 6), (4, 6), (4, 8), (6, 9)] {
            let wrong = (0..400).filter(|seed| {
                let r = &mut numbers(1000 + seed);
                // one lane, its passes as they are
                let ids: Vec<(u32, String)> = (0..k).map(|_| (100, format!("s/{:04}.bin", r(n)))).collect();
                first_set(&ids)["selection"]["verdict"] == "consume"
            }).count();
            assert!(wrong <= 30, "{wrong} of 400 draws of {k} over {n} files are `consume`");
        }
    }

    /// The set read by several workers, each a few files ahead of the others: over a few files
    /// their passes overlap by more than the set, which is no evidence of a draw (RC5).
    #[test]
    fn a_few_files_and_many_workers_are_no_draw() {
        for n in [3usize, 4, 8] {
            for seed in 0..100 {
                let r = &mut numbers(seed);
                let mut ids: Vec<usize> = (0..2).flat_map(|_| shuffled((0..n).collect(), r)).collect();
                ids.truncate(2 * n - 1); // the last pass cut short
                let mut at: Vec<(usize, usize)> = (0..ids.len()).map(|i| (1000 * (i / 4) + r(3000), i)).collect();
                at.sort();
                let reads: Vec<(u32, String)> = at.iter().map(|&(_, i)| (100 + (i % 4) as u32, format!("s/{:04}.bin", ids[i]))).collect();
                assert_ne!(first_set(&reads)["selection"]["verdict"], "choose", "{n} files, seed {seed}");
            }
        }
    }

    /// A set's order is `permuted` only where no order of another kind shows, and never `other`
    /// for a shuffle too short to judge (RC5, 2026-12-30): a reverse scan of ten files and two
    /// scans in turn were `permuted`, and one shuffle of ten files in five was `other`.
    #[test]
    fn an_order_is_permuted_only_where_no_other_shows() {
        let order = |ids: &[usize]| first_set(&ids.iter().map(|i| (100, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
        for n in 9..=40usize {
            let down: Vec<usize> = (0..n).rev().collect();
            assert_eq!(order(&down)["verdict"], "other", "{n} files, down: {}", order(&down));
            let odd: Vec<usize> = (0..n).step_by(2).chain((1..n).step_by(2)).collect();
            assert_ne!(order(&odd)["verdict"], "permuted", "{n} files, every other: {}", order(&odd));
            let h = n / 2;
            let two: Vec<usize> = (0..h).flat_map(|i| [i, h + i]).collect();
            let zigzag: Vec<usize> = (0..h).flat_map(|i| [i, 2 * h - 1 - i]).collect();
            if 2 * h > 9 {
                assert_ne!(order(&two)["verdict"], "permuted", "{n} files, two scans in turn: {}", order(&two));
                assert_ne!(order(&zigzag)["verdict"], "permuted", "{n} files, from both ends: {}", order(&zigzag));
            }
        }
        let long: Vec<usize> = (0..200).flat_map(|i| [i, 200 + i]).collect();
        assert_eq!(order(&long)["verdict"], "other");
        for n in [9usize, 10, 12, 16, 24, 40, 300] {
            let mut of = std::collections::BTreeMap::new();
            for seed in 0..200 {
                let o = order(&shuffled((0..n).collect(), &mut numbers(77 + seed)));
                *of.entry(o["verdict"].as_str().unwrap().to_string()).or_insert(0) += 1;
            }
            assert!(of.get("other").copied().unwrap_or(0) <= 2 && !of.contains_key("sequential"), "{n} files shuffled: {of:?}");
            assert!(of["permuted"] >= if n >= 41 { 198 } else { 150 }, "{n} files shuffled: {of:?}");
        }
    }

    /// RC13: an order shuffled once and read so in every pass, a validation split's after each epoch, was
    /// counted as new evidence each time: `other` once the trace was long enough, and `permuted` refused.
    #[test]
    fn an_order_kept_from_pass_to_pass_is_no_new_evidence() {
        let order = |ids: &[usize]| first_set(&ids.iter().map(|i| (100, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
        for seed in 0..40 {
            let r = &mut numbers(seed + 1);
            let all = shuffled((0..240).collect(), r);
            let (val, train) = all.split_at(48);
            for epochs in [3, 10, 30] {
                let ids: Vec<usize> = (0..epochs).flat_map(|_| [shuffled(train.to_vec(), r), val.to_vec()].concat()).collect();
                let (split, fixed) = (order(&ids), order(&val.repeat(epochs)));
                for o in [&split, &fixed] {
                    assert!(o["verdict"] == "permuted" || o["verdict"] == "undecided", "seed {seed}, {epochs} epochs: {o}");
                }
            }
        }
        // what one pass shows is shown still, however often it comes again
        let two: Vec<usize> = (0..50).flat_map(|i| [i, 50 + i]).collect();
        let down: Vec<usize> = (0..50).rev().collect();
        for passes in [1, 10] {
            assert_eq!(order(&two.repeat(passes))["verdict"], "other", "{passes} passes of two scans in turn");
            assert_eq!(order(&down.repeat(passes))["verdict"], "other", "{passes} passes back");
        }
        // and what only the repeats show is asked, never `permuted`: pairs of files, the pairs shuffled
        let r = &mut numbers(3);
        let pairs: Vec<usize> = (0..10).flat_map(|_| shuffled((0..6).collect(), r)).flat_map(|b| [2 * b, 2 * b + 1]).collect();
        assert_eq!(order(&pairs)["verdict"], "undecided", "{}", order(&pairs));
    }

    /// One open's reads of a file, at these blocks.
    fn skew_of(blocks: &[usize]) -> Value {
        let mut calls = vec![(100, "openat(AT_FDCWD</d>, \"/d/f\", O_RDONLY) = 3</d/f>".to_string())];
        calls.extend(blocks.iter().map(|b| (100, format!("pread64(3</d/f>, \"x\"..., 4096, {}) = 4096", 8192 * b))));
        calls.push((100, "close(3</d/f>) = 0".to_string()));
        let sites = sites_of_calls(&calls);
        sites.iter().find(|s| s["kind"] == "within").unwrap()["skew"].clone()
    }

    /// The top tenth of a few offsets is one of them, whose even share is no tenth, and reads
    /// that meet no offset twice show no spread at all (RC5, 2026-12-30): four offsets read
    /// forty times each in turn were `skewed`, and a hot tenth taking half of 100 reads over
    /// 100,000 offsets was `uniform`, both decided.
    #[test]
    fn a_skew_is_judged_by_what_the_reads_can_show() {
        for d in 2..=40usize {
            let even: Vec<usize> = (0..40 * d).map(|i| i % d).collect();
            assert_ne!(skew_of(&even)["verdict"], "skewed", "{d} offsets in turn: {}", skew_of(&even));
        }
        let many: Vec<usize> = (0..4000).map(|i| i * 7 % 40).collect();
        assert_eq!(skew_of(&many)["verdict"], "uniform", "{}", skew_of(&many));
        for seed in 0..20 {
            let r = &mut numbers(seed + 5);
            for (n, d) in [(50, 4), (400, 4), (100, 16), (2000, 16), (2000, 64)] {
                let v: Vec<usize> = (0..n).map(|_| r(d)).collect();
                assert_ne!(skew_of(&v)["verdict"], "skewed", "seed {seed}, {n} even reads of {d}: {}", skew_of(&v));
            }
            for (n, d) in [(100, 1000), (100, 100_000), (2000, 100_000)] {
                let v: Vec<usize> = (0..n).map(|_| if r(2) == 0 { r(d / 10) } else { r(d) }).collect();
                assert_ne!(skew_of(&v)["verdict"], "uniform", "seed {seed}, {n} reads of {d}, a tenth of them hot: {}", skew_of(&v));
            }
            let v: Vec<usize> = (0..4000).map(|_| if r(2) == 0 { r(100) } else { r(1000) }).collect();
            assert_eq!(skew_of(&v)["verdict"], "skewed", "seed {seed}: {}", skew_of(&v));
        }
    }

    /// RC13: a few bytes read before each record, as SQLite reads 16 at offset 24 to see whether its file
    /// changed, were the hot tenth of even lookups: `skewed`, decided, and `uniform` refused.
    #[test]
    fn a_small_read_before_each_record_is_no_hot_set() {
        let skew = |at: &[usize], head: Option<(usize, usize)>| -> Value {
            let mut calls = vec![(100, "openat(AT_FDCWD</d>, \"/d/f\", O_RDONLY) = 3</d/f>".to_string())];
            let read = |off: usize, len: usize| (100, format!("pread64(3</d/f>, \"x\"..., {len}, {off}) = {len}"));
            calls.extend(at.iter().flat_map(|p| head.map(|(o, l)| read(o, l)).into_iter().chain([read(4096 * p, 4096)])));
            calls.push((100, "close(3</d/f>) = 0".to_string()));
            sites_of_calls(&calls).iter().find(|s| s["kind"] == "within").unwrap()["skew"].clone()
        };
        for seed in 0..10 {
            let r = &mut numbers(seed + 9);
            for (n, d) in [(4000, 3000), (4000, 300), (1000, 20_000)] {
                let v: Vec<usize> = (0..n).map(|_| 1 + r(d)).collect();
                let s = skew(&v, Some((24, 16)));
                assert_eq!(s["verdict"], "undecided", "seed {seed}, {n} even reads of {d} pages: {s}");
                assert!(s["settles"].as_str().unwrap().contains("of the bytes"), "{s}");
            }
            // a tenth of the pages taking half of the lookups is one still, with the small read and without
            let v: Vec<usize> = (0..4000).map(|_| 1 + if r(2) == 0 { r(300) } else { r(3000) }).collect();
            for head in [None, Some((24, 16))] {
                assert_eq!(skew(&v, head)["verdict"], "skewed", "seed {seed}: {}", skew(&v, head));
            }
            // and so is a page as large as the others read before each
            let v: Vec<usize> = (0..4000).map(|_| 1 + r(3000)).collect();
            assert_eq!(skew(&v, Some((0, 4096)))["verdict"], "skewed", "{}", skew(&v, Some((0, 4096))));
        }
    }

    /// The same bytes again are a size per path only where a size drawn at each open would
    /// seldom agree so (RC5, 2026-12-30): of two sizes in even parts, one repeat agrees half the time.
    #[test]
    fn a_deletion_among_saves_too_near_to_tell_apart_is_not_unsafe() {
        // six saves of two files, each deleted once the next is written, a pause of a file's length
        // between saves: one burst (RC5: `unsafe`, 10 file(s) deleted before the next was stable)
        let save = |calls: &mut Vec<(u32, String)>, s: usize, pause: usize| {
            for r in 0..2 {
                calls.push((100, open_w(&format!("c/s{s}/r{r}.pt"), 3, "")));
                calls.extend((0..4).map(|_| (100, format!("write(3</d/c/s{s}/r{r}.pt>, \"x\"..., 4096) = 4096"))));
                calls.push((100, format!("close(3</d/c/s{s}/r{r}.pt>) = 0")));
            }
            calls.extend((0..pause).map(|_| (100, "stat(\"/d/other\", {}) = 0".to_string())));
        };
        let gone = |calls: &mut Vec<(u32, String)>, s: usize| calls.extend((0..2).map(|r| (100, format!("unlink(\"/d/c/s{s}/r{r}.pt\") = 0"))));
        let of = |pause: usize| {
            let mut calls = vec![];
            for s in 0..6 {
                save(&mut calls, s, pause);
                if s > 0 {
                    gone(&mut calls, s - 1);
                }
            }
            bulk_sites(&calls)[0]["retention"].clone()
        };
        let r = of(3);
        assert_eq!((&r["verdict"], &r["untold"], &r["unsafe"]), (&json!("undecided"), &json!(10), &json!(0)), "{r}");
        assert_eq!(of(60), json!({"verdict": "keeps", "n": 1, "deleted": 10, "unsafe": 0}));
        // deleted before anything else was written: unsafe, near or far
        let mut calls = vec![];
        for s in 0..3 {
            save(&mut calls, s, 3);
            gone(&mut calls, s);
        }
        let r = bulk_sites(&calls)[0]["retention"].clone();
        assert_eq!(r["verdict"], "unsafe", "{r}");
    }

    #[test]
    fn a_keys_bytes_are_traced_only_where_its_write_came_first() {
        // ten keys, each opened once and both read and written: which came first says where its
        // bytes are from (RC5)
        let of = |ops: [&str; 2]| {
            let mut calls = vec![];
            for i in 0..10 {
                calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/kv/{i:04}.bin\", O_RDWR) = 3</d/kv/{i:04}.bin>")));
                calls.extend(ops.iter().map(|op| (100, format!("{op}(3</d/kv/{i:04}.bin>, \"x\"..., 4096, 0) = 4096"))));
                calls.push((100, format!("close(3</d/kv/{i:04}.bin>) = 0")));
            }
            sites_of_calls(&calls)[0].clone()
        };
        let s = of(["pread64", "pwrite64"]);
        assert_eq!((&s["kind"], &s["origin"]["verdict"], &s["lag"]["verdict"]), (&json!("keyed"), &json!("undecided"), &json!("no_read_after_write")));
        assert_eq!((&s["access"]["read_before_write"], &s["access"]["read_after_write"]), (&json!(10), &json!(0)));
        let s = of(["pwrite64", "pread64"]);
        assert_eq!((&s["origin"]["verdict"], &s["lag"]["verdict"], &s["access"]["read_after_write"]), (&json!("traced"), &json!("write_then_read"), &json!(10)));
    }

    #[test]
    fn a_size_is_a_paths_only_where_a_draw_would_not_agree() {
        let size = |reads: &[(usize, u64)]| {
            let mut calls = vec![];
            for (i, n) in reads {
                calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s/{i:04}.bin\", O_RDONLY) = 3</d/s/{i:04}.bin>")));
                calls.push((100, format!("read(3</d/s/{i:04}.bin>, \"\"..., 1048576) = {n}")));
                calls.push((100, format!("close(3</d/s/{i:04}.bin>) = 0")));
            }
            sites_of_calls(&calls)[0]["size"].clone()
        };
        let of = |i: usize| 1000 * (1 + i as u64 % 2);
        let some = |again: usize| (0..16).chain(0..again).map(|i| (i, of(i))).collect::<Vec<_>>();
        assert_eq!(size(&some(1))["verdict"], "undecided", "{}", size(&some(1)));
        assert_eq!(size(&some(4))["verdict"], "undecided", "one time in 16: {}", size(&some(4)));
        assert_eq!(size(&some(5))["verdict"], "per-path", "one time in 32: {}", size(&some(5)));
        // sizes all their own: a second pass over a few files decides
        let own: Vec<(usize, u64)> = (0..8).chain(0..2).map(|i| (i, 5000 + 7 * i as u64)).collect();
        assert_eq!(size(&own)["verdict"], "per-path", "{}", size(&own));
    }

    /// The chance of touches this even, against its value counted out: 8 draws that touch 4
    /// paths touch each twice in 2520 of 40,824 ways.
    #[test]
    fn the_chance_of_even_touches() {
        assert!((p_even(&[2; 4]) - 2520.0 / 40824.0).abs() < 1e-9);
        assert!((p_even(&[2, 1, 1]) - 1.0).abs() < 1e-9, "four draws that touch three paths fall no other way");
        assert_eq!(p_even(&[5, 1, 1]), 1.0, "too few paths to judge an uneven one");
        assert!(p_even(&[4; 64]) < 1e-6 && p_even(&[1000; 64]) < 1e-6);
        // two repeats in 100 touches say nothing
        let mut c = vec![1u64; 98];
        c[0] = 2;
        c[1] = 2;
        assert!(p_even(&c) > 0.3, "{}", p_even(&c));
        // the exact and the approximate agree where they meet
        assert!(p_even(&[2; 29]) < 1e-3 && p_even(&[2; 30]) < 1e-3);
        // three paths e times each: 9.3 % at 3, 6.7 % at 4, 5.3 % at 5, 4.4 % at 6
        assert_eq!(passes_to_decide(3, 2), 6);
    }

    /// Epochs stopped early, each a part of a new shuffle, are not a draw (RC9, 2026-12-31): three
    /// of 160 files of 1,000 were `choose`, decided, and the true answer refused. Where a draw
    /// makes passes as long too seldom it is refuted; where they may be either, undecided.
    #[test]
    fn epochs_stopped_early_are_no_draw() {
        let of = |n: usize, take: usize, e: usize, seed: u64| -> Vec<usize> {
            let r = &mut numbers(seed);
            (0..e).flat_map(|_| shuffled((0..n).collect(), r).into_iter().take(take)).collect()
        };
        let judge = |ids: &[usize], c: Option<i64>| {
            let paths: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            selection_of(&paths, &epochs_of(&paths), 1, c, &mut BTreeMap::new(), 0)
        };
        for seed in 1..40 {
            // the last two: a rank's quarter of each epoch, and all but a tenth
            for (n, take, e) in [(1000, 160, 3), (5000, 500, 3), (50_000, 2000, 3), (1000, 250, 4), (1000, 900, 3)] {
                // the corpus at scale, more than the trace's, makes no draw of them
                for c in [None, Some(n as i64), Some(10_000_000)] {
                    let sel = judge(&of(n, take, e, seed), c);
                    assert_eq!(sel["consistent"], json!(["consume"]), "seed {seed}, {e} of {take} of {n}, {c:?}: {sel}");
                    assert!(sel["refuted"]["choose"].is_string() && sel["refuted"].get("consume").is_none(), "{sel}");
                }
            }
            // the last four: epochs so short that a greedy pass runs over several
            for (n, take, e) in [(1000, 80, 5), (2000, 96, 4), (10_000, 160, 6), (1000, 40, 10), (100_000, 160, 40), (100_000, 160, 20), (1000, 16, 30), (5000, 40, 20)] {
                let sel = judge(&of(n, take, e, seed), None);
                assert_eq!(sel["verdict"], "undecided", "seed {seed}, {e} of {take} of {n}: {sel}");
                // and after a few files read before the first of them
                let first = of(n, 20, 1, seed + 100);
                let sel = judge(&[first, of(n, take, e, seed)].concat(), None);
                assert_ne!(sel["verdict"], "choose", "seed {seed}, 20 and {e} of {take} of {n}: {sel}");
            }
        }
        // a draw is refuted once in 200 at most, its corpus given or not, small or large, its files of one weight
        // or a tenth of them ten times the rest's, and is called one nine times in ten where it
        // touched most of its files twice
        for (n, k) in [(64, 256), (200, 400), (1000, 480), (1000, 1200), (5000, 5000), (5000, 20_000)] {
            for hot in [false, true] {
                for c in [None, Some(n as i64)] {
                    let (mut choose, mut refuted) = (0, 0);
                    for seed in 0..200 {
                        let r = &mut numbers(7000 + seed);
                        let ids: Vec<usize> = (0..k).map(|_| if hot && r(19) < 10 { r(n / 10) } else { r(n) }).collect();
                        let sel = judge(&ids, c);
                        assert_ne!(sel["verdict"], "consume", "seed {seed}, {k} of {n}, hot {hot}, {c:?}: {sel}");
                        refuted += i32::from(sel["refuted"]["choose"].is_string());
                        choose += i32::from(sel["verdict"] == "choose");
                    }
                    assert!(choose >= if k < n { 150 } else { 180 } && refuted <= 1, "{k} of {n}, hot {hot}, {c:?}: {choose} of 200 draws called one, {refuted} refuted");
                }
            }
        }
        // the owner's answer: the true one taken, the other refused with why
        let mut calls = vec![];
        for i in of(1000, 160, 3, 1) {
            calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s/{i:04}.bin\", O_RDONLY) = 3</d/s/{i:04}.bin>")));
            calls.push((100, format!("read(3</d/s/{i:04}.bin>, \"\"..., 100) = 100")));
            calls.push((100, format!("close(3</d/s/{i:04}.bin>) = 0")));
        }
        let ask = |answer: &str| doc_answered(&calls, &[json!({"template": "s/{a:04}.bin", "question": "selection", "answer": answer})]);
        assert_eq!(ask("consume")["asserted"][0]["answer"], "consume");
        assert!(ask("choose")["rejected"][0]["why"].as_str().unwrap().contains("without a repeat"), "{}", ask("choose")["rejected"]);
    }

    /// A loader's workers each read a batch in a row and skip the others' (RC9, 2026-12-31): a scan
    /// split by batches, `other` where a batch had fewer than ten files, and `sequential` refused.
    #[test]
    fn a_scan_split_by_batches_is_sequential() {
        for (batch, workers) in [(2, 2), (8, 4), (8, 2), (16, 4)] {
            let mut reads = vec![];
            for _ in 0..2 {
                reads.extend((0..batch * workers * 5 + 3).map(|i| (100 + (i / batch % workers) as u32, format!("s/{i:04}.bin"))));
            }
            let o = first_set(&reads)["order"].clone();
            assert_eq!((o["verdict"].as_str(), o["step"].as_i64()), (Some("sequential"), Some(1)), "{workers} workers, batches of {batch}: {o}");
            if batch < 10 {
                assert_eq!(o["skip"].as_i64(), Some((batch * (workers - 1) + 1) as i64), "{o}");
            }
        }
        // blocks of neighbours, the blocks in a shuffled order, read by one process or dealt to
        // several, are no scan; nor are four shards in turn, eight files of each
        let order = |reads: &[(u32, usize)]| first_set(&reads.iter().map(|&(l, i)| (l, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
        for seed in 0..40 {
            for (n, block, workers) in [(80, 8, 1), (64, 8, 1), (200, 5, 1), (128, 16, 1), (1000, 100, 1), (200, 8, 4), (64, 8, 2)] {
                let ids = shuffled((0..n / block).collect(), &mut numbers(seed));
                let o = order(&ids.iter().enumerate().flat_map(|(k, b)| (0..block).map(move |i| (100 + k as u32 % workers, *b as usize * block as usize + i as usize))).collect::<Vec<_>>());
                // a shuffle may leave the blocks in their order, each step then one
                assert!(o["verdict"] != "sequential" || o["step_of_one"] == 1.0, "seed {seed}, {n} in blocks of {block} on {workers}: {o}");
            }
        }
        // a scan that steps back is one still where it begins again, touched before or not, and
        // where one file is read out of its turn
        let rg = |a: usize, b: usize| (a..b).map(|i| (100u32, i)).collect::<Vec<_>>();
        let padded = |n: usize, ranks: usize| (0..2).flat_map(|_| (0..n.next_multiple_of(ranks)).map(|i| (100 + (i % ranks) as u32, i % n))).collect::<Vec<_>>();
        for (what, reads, step) in [
            ("four ranks, padded", padded(101, 4), 4),
            ("eight ranks, padded", padded(1003, 8), 8),
            ("resumed midway", [rg(50, 100), rg(0, 100), rg(0, 100)].concat(), 1),
            ("validation first", [rg(900, 1000), rg(0, 900), rg(900, 1000), rg(0, 900)].concat(), 1),
            ("the first file missing", [rg(1, 100), rg(0, 100)].concat(), 1),
            ("the last file first", [rg(99, 100), rg(0, 100)].concat(), 1),
            ("a middle file first", [rg(40, 41), rg(0, 100)].concat(), 1),
            ("four threads", (0..206).map(|i| (100 + ((i + i / 103) % 4) as u32, i % 103)).collect(), 4),
        ] {
            let o = order(&reads);
            assert_eq!((o["verdict"].as_str(), o["step"].as_i64()), (Some("sequential"), Some(step)), "{what}: {o}");
        }
        // each file opened twice in a row, for its header and then its data, over four epochs
        let o = order(&(0..4).flat_map(|_| (0..32).map(|i| (100, i / 2))).collect::<Vec<_>>());
        assert_eq!(o["verdict"], "sequential", "{o}");
        let o = order(&(0..5).flat_map(|r| (0..4).flat_map(move |s| (0..8).map(move |i| (100, s * 40 + r * 8 + i)))).collect::<Vec<_>>());
        assert_ne!(o["verdict"], "sequential", "{o}");
        for seed in 0..200 {
            let ids = shuffled((0..9).collect(), &mut numbers(seed));
            let o = first_set(&ids.iter().map(|i| (100, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
            assert_ne!(o["verdict"], "sequential", "{ids:?}: {o}");
        }
    }

    /// RC13: a scan split among ranks and, by the batch, among each rank's workers takes a step of the
    /// ranks within a batch and a skip between them: `other` where a batch had fewer than ten files of a
    /// rank, and `sequential` refused.
    #[test]
    fn a_scan_split_by_ranks_and_batches_is_sequential() {
        // the lane and the place in the list of each touch, the lanes side by side
        let dealt = |n: usize, ranks: usize, workers: usize, batch: usize| -> Vec<(u32, usize)> {
            (0..n / ranks).flat_map(|k| (0..ranks).map(move |r| ((100 + r * workers + k / batch % workers) as u32, k * ranks + r))).collect()
        };
        for (ranks, workers, batch) in [(2, 2, 2), (2, 2, 4), (2, 2, 8), (4, 2, 4), (2, 4, 4), (3, 3, 6)] {
            let once = dealt(480, ranks, workers, batch);
            let skip = ranks * (batch * (workers - 1) + 1);
            let o = first_set(&once.repeat(2).iter().map(|&(l, i)| (l, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
            let said = (o["verdict"].as_str(), o["step"].as_u64(), o["skip"].as_u64());
            assert_eq!(said, (Some("sequential"), Some(ranks as u64), Some(skip as u64)), "{ranks} ranks of {workers} workers, batches of {batch}: {o}");
            // the names in their order as text
            let mut names: Vec<String> = (0..480).map(|i| format!("v/img_{i}.npy")).collect();
            names.sort();
            let o = first_set(&once.iter().map(|&(l, i)| (l, names[i].clone())).collect::<Vec<_>>())["order"].clone();
            assert_eq!((o["verdict"].as_str(), o["step"].as_u64(), o["sorted"].as_str()), (Some("sequential"), Some(ranks as u64), Some("text")), "{o}");
        }
        // blocks of every second file, the blocks in a shuffled order, and two scans in turn, are none
        let order = |ids: &[usize]| first_set(&ids.iter().map(|i| (100, format!("s/{i:04}.bin"))).collect::<Vec<_>>())["order"].clone();
        for seed in 0..40 {
            for (blocks, of) in [(10, 8), (40, 5), (12, 4), (50, 2)] {
                let ids: Vec<usize> = shuffled((0..blocks).collect(), &mut numbers(seed)).iter().flat_map(|b| (0..of).map(move |k| b / 2 * 2 * of + b % 2 + 2 * k)).collect();
                assert_ne!(order(&ids)["verdict"], "sequential", "seed {seed}, {blocks} blocks of {of}: {}", order(&ids));
            }
        }
    }

    /// RC13: rounds over equal folders, the first file of each and then the second, go back once a round
    /// from the last folder to the first, which a step as long as a folder took for the scan begun again.
    #[test]
    fn rounds_over_folders_are_no_scan() {
        let order = |reads: &[(u32, String)]| first_set(reads)["order"].clone();
        for (folders, files, workers, batch) in [(12, 50, 1, 1), (16, 25, 1, 1), (100, 3, 1, 1), (12, 100, 4, 4), (20, 20, 2, 2), (24, 50, 4, 8)] {
            let round: Vec<String> = (0..files).flat_map(|i| (0..folders).map(move |f| format!("c{f:03}/{i:04}.bin"))).collect();
            let reads: Vec<(u32, String)> = (0..2u32).flat_map(|e| round.iter().enumerate().map(move |(k, p)| (100 + 10 * e + (k / batch % workers) as u32, p.clone()))).collect();
            let one = reads.iter().map(|(_, p)| (100, p.clone())).collect::<Vec<_>>();
            for r in [&reads, &one] {
                let o = order(r);
                assert!(o["verdict"] == "other" || o["verdict"] == "undecided", "{folders} folders of {files}, {workers} workers: {o}");
            }
        }
        // folders of two sizes (400 files over 12), by one process, and equal ones from midway on: a round's
        // last file is reached by the other step
        let two: Vec<String> = (0..400).map(|i| format!("c{:02}/{:04}.bin", i % 12, i / 12)).collect();
        let midway: Vec<String> = (437..1200).map(|i| format!("c{:02}/{:04}.bin", i % 12, i / 12)).collect();
        for list in [&two, &midway] {
            for passes in [1, 2] {
                let o = order(&(0..passes).flat_map(|_| list.iter().map(|p| (100, p.clone()))).collect::<Vec<_>>());
                assert!(o["verdict"] == "other" || o["verdict"] == "undecided", "{} files, {passes} passes: {o}", list.len());
            }
        }
        // every other file and then the rest, by one process
        let halves: Vec<(u32, String)> = (0..2).flat_map(|_| (0..200).step_by(2).chain((1..200).step_by(2))).map(|i| (100, format!("s/{i:04}.bin"))).collect();
        assert_eq!(order(&halves)["verdict"], "undecided", "{}", order(&halves));
        // four threads that go on dealing where the pass before ended are each a scan, begun again with the set
        let threads: Vec<(u32, String)> = (0..8 * 103).map(|i| (100 + i as u32 % 4, format!("s/{:04}.bin", i % 103))).collect();
        // and a scan whose first file one pass misses, by two ranks
        let missed: Vec<(u32, String)> = (1..100).chain(0..100).chain(0..100).enumerate().map(|(k, i)| (100 + k as u32 % 2, format!("s/{i:04}.bin"))).collect();
        assert_eq!(order(&missed)["verdict"], "sequential", "{}", order(&missed));
        for t in [&threads[..], &threads[34..]] {
            assert_eq!((order(t)["verdict"].as_str(), order(t)["step"].as_i64()), (Some("sequential"), Some(4)), "{}", order(t));
        }
    }

    /// The answers `given` to one document of opens of `s/{i}.bin`, each by its calls (`{f}` its
    /// descriptor): its set site and what was rejected.
    fn opened_for(opens: &[(usize, Vec<String>)], given: &[Value]) -> (Value, Value) {
        let mut calls = vec![];
        for (k, (i, reads)) in opens.iter().enumerate() {
            let (pid, f) = (100 + (k / 2 % 2) as u32, format!("3</d/s/{i:04}.bin>"));
            calls.push((pid, format!("openat(AT_FDCWD</d>, \"/d/s/{i:04}.bin\", O_RDONLY) = {f}")));
            calls.extend(reads.iter().map(|c| (pid, c.replace("{f}", &f))));
            calls.push((pid, format!("close({f}) = 0")));
        }
        let doc = doc_answered(&calls, given);
        (doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "set").unwrap().clone(), doc["rejected"].clone())
    }

    /// RC10: a loader that opens a shard for each record it reads (MosaicML's MDSReader, a seek
    /// and a read in `__getitem__`) touches a shard again for another record, and was `choose`,
    /// decided, the true answer refused.
    #[test]
    fn a_shard_opened_for_each_record_is_no_draw_of_shards() {
        // 20 shards of 200 records, the last half full: an index entry read, then the record
        let pread = |at: usize, n: usize| format!("pread64({f}, \"\"..., {n}, {at}) = {n}", f = "{f}");
        let mds = |r: usize| (r / 200, vec![pread(4 + r % 200 * 4, 8), pread(1000 + r % 200 * 5003, 4000 + r % 7)]);
        let says = [json!({"template": "s/{a:04}.bin", "question": "selection", "answer": "consume"}), json!({"template": "s/{a:04}.bin", "fact": "passes", "value": 1})];
        let r = &mut numbers(1);
        let epoch = |r: &mut _| shuffled((0..3900).collect(), r);
        for (opens, what) in [(epoch(r), "one epoch"), (epoch(r)[..2000].to_vec(), "one cut short"), ((0..3900).collect(), "a scan")] {
            let (s, rejected) = opened_for(&opens.iter().map(|&i| mds(i)).collect::<Vec<_>>(), &says);
            let sel = &s["selection"];
            assert_eq!((&sel["verdict"], &sel["consistent"], &rejected), (&json!("undecided"), &json!(["consume", "choose"]), &json!([])), "{what}: {sel}");
            assert!(sel["settles"].as_str().unwrap().contains("parts of them"), "{what}: {sel}");
        }
        // every shard full: too even for a draw, and as little a pass a touch of each
        let (_, rejected) = opened_for(&shuffled((0..4000).collect(), r).into_iter().map(mds).collect::<Vec<_>>(), &says);
        assert_eq!(rejected, json!([]));
        // two epochs: each record twice, whatever the shards say
        let two = [epoch(r), epoch(r)].concat();
        let (s, rejected) = opened_for(&two.iter().map(|&i| mds(i)).collect::<Vec<_>>(), &says);
        assert_eq!((&s["selection"]["verdict"], &s["selection"]["consume"]["epoch"]), (&json!("consume"), &json!(3900)), "{}", s["selection"]);
        assert_eq!(rejected[0]["why"], "the trace shows 2 full passes over the set; 1 is fewer", "{rejected}");

        // records drawn with replacement come again themselves
        let drawn: Vec<usize> = (0..3900).map(|_| r(3900)).collect();
        let (s, _) = opened_for(&drawn.iter().map(|&i| mds(i)).collect::<Vec<_>>(), &[]);
        assert_eq!(s["selection"]["verdict"], "choose", "{}", s["selection"]);
        // but not where a part is a block that may hold several (stdio reads whole pages)
        let page = |r: usize| (r / 200, vec![pread(r % 200 * 300 / 4096 * 4096, 4096)]);
        let (s, _) = opened_for(&epoch(r)[..400].iter().map(|&i| page(i)).collect::<Vec<_>>(), &[]);
        assert_eq!(s["selection"]["consistent"], json!(["consume", "choose"]), "{}", s["selection"]);
        // a header read by an open of its own before each record's is the file's, not the record's
        let header = |r: usize| [(r / 200, vec![pread(0, 64)]), mds(r)];
        let (s, rejected) = opened_for(&epoch(r)[..2000].iter().flat_map(|&i| header(i)).collect::<Vec<_>>(), &says);
        assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{}", s["selection"]);
        let (s, _) = opened_for(&drawn.iter().flat_map(|&i| header(i)).collect::<Vec<_>>(), &[]);
        assert_eq!(s["selection"]["verdict"], "choose", "{}", s["selection"]);
        // nor where the files are mapped, which shows no part
        let map = |r: usize| (r / 200, vec!["read({f}, \"\"..., 128) = 128".to_string(), "mmap(NULL, 1048576, PROT_READ, MAP_SHARED, {f}, 0) = 0x7f0000000000".to_string()]);
        let (s, rejected) = opened_for(&epoch(r)[..400].iter().map(|&i| map(i)).collect::<Vec<_>>(), &says);
        assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{}", s["selection"]);
        // as numpy.load maps one, its header read by another open
        let load = |r: usize| [(r / 200, vec![pread(0, 128)]), map(r)];
        let (s, rejected) = opened_for(&epoch(r)[..400].iter().flat_map(|&i| load(i)).collect::<Vec<_>>(), &says);
        assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{}", s["selection"]);

        // files drawn and read whole, in two reads or in one, some cut short, by two threads' reads
        // in either order, and by the same pieces each time: a draw of files as before
        let files: Vec<usize> = (0..400).map(|_| r(64)).collect();
        let whole = |k: usize| match k % 5 {
            0 => vec![pread(0, 9000)],
            1 => vec![pread(0, 4096), pread(4096, 4904)],
            2 => vec![pread(4096, 4904), pread(0, 4096)],
            3 => vec![pread(0, 4096)],
            _ => vec![pread(0, 9000), pread(0, 128)],
        };
        let pieces = |_: usize| vec![pread(9000, 22), pread(0, 128), pread(4096, 4000)];
        for read in [&whole as &dyn Fn(usize) -> Vec<String>, &pieces] {
            let (s, _) = opened_for(&files.iter().enumerate().map(|(k, &i)| (i, read(k))).collect::<Vec<_>>(), &[]);
            assert_eq!(s["selection"]["verdict"], "choose", "{}", s["selection"]);
        }
    }

    /// RC10: a head or an index read again and again among records each read once, and what is read
    /// whole for each record of it, were draws, decided, or whole passes; and one file's touches
    /// passes, whatever they read.
    #[test]
    fn what_is_read_again_for_other_records_is_no_draw() {
        let says = [json!({"template": "s/{a:04}.bin", "question": "selection", "answer": "consume"}), json!({"template": "s/{a:04}.bin", "fact": "passes", "value": 1})];
        let pread = |at: usize, n: usize| vec![format!("pread64({f}, \"\"..., {n}, {at}) = {n}", f = "{f}")];
        let rec = |r: usize| (r / 150, pread(10_000 + r % 150 * 9001, 4000 + r % 7));
        let head = |f: usize| (f, pread(0, 8192));
        let r = &mut numbers(3);
        let recs: Vec<_> = shuffled((0..1460).collect(), r).into_iter().map(rec).collect();
        // `tarfile.open` tries its compressions, each by an open that reads the head
        let tried: Vec<_> = (0..10).flat_map(|f| vec![head(f); 3]).chain(recs.clone()).collect();
        // each of two workers reads a shard's index when it first needs it
        let mut met = HashSet::default();
        let lazy: Vec<_> = recs.iter().enumerate().flat_map(|(k, x)| if met.insert((k % 2, x.0)) { vec![head(x.0), x.clone()] } else { vec![x.clone()] }).collect();
        let mut again = recs.clone();
        again.insert(700, recs[699].clone());
        for (opens, what) in [(tried, "heads tried"), (lazy, "an index a worker"), (again, "one read again")] {
            let (s, rejected) = opened_for(&opens, &says);
            assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{what}: {}", s["selection"]);
        }

        // six files of eight row groups, each read whole for each of its 25 records, the last of 8
        let group = |r: usize| (r / 200, pread(r % 200 / 25 * 1_000_003, 400_000));
        let whole = |r: usize| (r / 100, pread(0, 400_000));
        for (n, read) in [(1183, &group as &dyn Fn(usize) -> (usize, Vec<String>)), (967, &whole)] {
            let (s, rejected) = opened_for(&shuffled((0..n).collect(), r).into_iter().map(read).collect::<Vec<_>>(), &says);
            assert_eq!((&s["selection"]["verdict"], &s["selection"]["consistent"], &rejected), (&json!("undecided"), &json!(["consume"]), &json!([])), "{}", s["selection"]);
            let (s, _) = opened_for(&(0..n).map(|_| read(r(n))).collect::<Vec<_>>(), &[]);
            assert_eq!(s["selection"]["verdict"], "choose", "{}", s["selection"]);
        }

        // one file: mapped anew for each batch; read whole it is passes as before
        let chosen = [json!({"template": "s/{a:04}.bin", "question": "selection", "answer": "choose"})];
        let map = vec!["mmap(NULL, 1048576, PROT_READ, MAP_SHARED, {f}, 0) = 0x7f0000000000".to_string()];
        let (s, rejected) = opened_for(&vec![(0, map); 300], &chosen);
        assert_eq!((&s["selection"]["verdict"], &s["selection"]["consistent"], &rejected), (&json!("undecided"), &json!(["consume", "choose"]), &json!([])), "{}", s["selection"]);
        // a row group read whole for each of its records, the last group short, or half an epoch
        let all = shuffled((0..2000).collect(), r);
        for (records, what) in [(&all[..], "an epoch"), (&all[..1000], "half of one"), (&(0..2000).collect::<Vec<_>>()[..], "a scan")] {
            let opens: Vec<_> = records.iter().map(|&i| (0, pread(4 + i / 375 * 150_001, 150_000))).collect();
            for (given, answer) in [(&says[..], "consume"), (&chosen[..], "choose")] {
                let (s, rejected) = opened_for(&opens, given);
                assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{what}, {answer}: {}", s["selection"]);
            }
        }
        // or its records drawn
        let (s, rejected) = opened_for(&(0..900).map(|_| (0, rec(r(900)).1)).collect::<Vec<_>>(), &chosen);
        assert_eq!((&s["selection"]["verdict"], &rejected), (&json!("undecided"), &json!([])), "{}", s["selection"]);
        assert_eq!(opened_for(&vec![head(0); 30], &[]).0["selection"]["verdict"], "consume");
    }

    /// RC10: one file loaded once by each process, as safetensors maps it (a second open while the
    /// first is held), is a pass of each; mapped anew for each batch it is not shown to be.
    #[test]
    fn a_file_each_process_loads_once_is_passes_over_it() {
        let f = |fd: u32| format!("{fd}</d/s/0000.bin>");
        let open = |fd: u32| format!("openat(AT_FDCWD</d>, \"/d/s/0000.bin\", O_RDONLY) = {}", f(fd));
        let map = |fd: u32| format!("mmap(NULL, 1048576, PROT_READ, MAP_PRIVATE, {}, 0) = 0x7f0000000000", f(fd));
        let close = |fd: u32| format!("close({}) = 0", f(fd));
        let of = |ranks: u32, loads: usize, load: &[String]| {
            let calls: Vec<(u32, String)> = (0..loads).flat_map(|_| load.iter().flat_map(|c| (0..ranks).map(|r| (100 + r, c.clone()))).collect::<Vec<_>>()).collect();
            let doc = doc_answered(&calls, &[json!({"template": "s/{a:04}.bin", "question": "selection", "answer": "consume"}), json!({"template": "s/{a:04}.bin", "fact": "passes", "value": ranks})]);
            assert_eq!(doc["rejected"], json!([]), "{ranks} {loads}");
            doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "set").unwrap()["selection"]["verdict"].clone()
        };
        let held = [open(3), map(3), open(4), map(4), close(4), close(3)];
        // the array of the batch before let go only once the next is made
        let (first, rest) = ([open(3), map(3)], [open(4), map(4), close(3), open(3), map(3), close(4)]);
        // one process's two opens are too few to decide by, loaded once or not
        for (ranks, once) in [(1, "undecided"), (4, "consume")] {
            assert_eq!(of(ranks, 1, &held), once, "{ranks}");
            assert_eq!(of(ranks, 20, &held), "undecided", "{ranks}");
            assert_eq!(of(ranks, 20, &[open(3), map(3), close(3)]), "undecided", "{ranks}");
            let chain: Vec<String> = first.iter().cloned().chain((0..20).flat_map(|_| rest.clone())).collect();
            assert_eq!(of(ranks, 1, &chain), "undecided", "{ranks}");
        }
    }

    /// RC10: files removed or renamed through io_uring, whose names a trace does not hold, were
    /// `kept`, decided, and the owner's `keep` refused.
    #[test]
    fn a_removal_the_trace_cannot_place_leaves_retention_undecided() {
        // six saves, and after each a request of the ring (`op`), or the unlink of the one before the last
        let of = |op: &str, unlinks: bool, format: bool| {
            let mut text = if format { "0 1700000000.000000 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---\n".to_string() } else { String::new() };
            text += "9 1700000000.000001 io_uring_setup(64, 0x7ffe) = 5 <0.000010>\n";
            for i in 0..6 {
                let (t, p) = (1_700_000_001 + i, format!("ck/s{i}.pt"));
                text += &format!("9 {t}.000000 {} <0.000001>\n9 {t}.000100 write(3</d/{p}>, \"\"..., 4096) = 4096 <0.000001>\n9 {t}.000200 close(3</d/{p}>) = 0 <0.000001>\n", open_w(&p, 3, "|O_TRUNC"));
                if !op.is_empty() && i > 1 {
                    text += &format!("9 {t}.500000 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_{op}, user_data=0x0) = 0\n9 {t}.500100 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=0) = 0\n");
                }
                if unlinks && i > 1 {
                    text += &format!("9 {t}.600000 unlink(\"/d/ck/s{}.pt\") = 0 <0.000001>\n", i - 2);
                }
            }
            let doc = doc_of_text_answered(&text, &[json!({"template": "ck/s{a}.pt", "fact": "keep", "value": 1})]);
            let s = &doc["sites"][0];
            (s["retention"]["verdict"].as_str().unwrap().to_string(), s["rewrite"]["verdict"].as_str().unwrap().to_string(), doc["rejected"] == json!([]), s["label"]["supports"].to_string().contains("deleted only once"))
        };
        let (new, asked) = ("new_names".to_string(), "undecided".to_string());
        assert_eq!(of("UNLINKAT", false, true), (asked.clone(), new.clone(), true, false));
        assert_eq!(of("UNLINKAT", true, true), (asked.clone(), new.clone(), true, false));
        // a rename may have put a save over the one before it
        assert_eq!(of("RENAMEAT", false, true), (asked.clone(), asked.clone(), true, false));
        // a strace shows no request of a ring, and a ring alone (libuv makes one) is no removal
        assert_eq!(of("", false, false), ("kept".into(), new.clone(), false, false));
        // what removes nothing leaves the verdicts
        assert_eq!(of("MKDIRAT", false, true), ("kept".into(), new.clone(), false, false));
        assert_eq!(of("", false, true), ("kept".into(), new.clone(), false, false));
        assert_eq!(of("", true, true), ("keeps".into(), new.clone(), false, true));
    }

    /// An answer the trace refuted is refused, though the verdict stays undecided.
    #[test]
    fn an_answer_the_trace_refutes_is_refused() {
        let r = &mut numbers(3);
        let mut calls = vec![];
        for i in shuffled((0..256).map(|i| i % 64).collect(), r) {
            calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s/{i:04}.bin\", O_RDONLY) = 3</d/s/{i:04}.bin>")));
            calls.push((100, format!("read(3</d/s/{i:04}.bin>, \"\"..., 100) = 100")));
            calls.push((100, format!("close(3</d/s/{i:04}.bin>) = 0")));
        }
        let ask = |answer: &str| doc_answered(&calls, &[json!({"template": "s/{a:04}.bin", "question": "selection", "answer": answer})]);
        let doc = ask("choose");
        assert_eq!(doc["asserted"], json!([]));
        assert!(doc["rejected"][0]["why"].as_str().unwrap().starts_with("the trace refuted choose: "), "{}", doc["rejected"]);
        assert_eq!(ask("consume")["asserted"][0]["answer"], "consume");
    }

    /// The bulk write sites of an strace of `(pid, line)`, a millisecond apart: each line a call
    /// with its fd 3 bound to the path in the open before it.
    fn bulk_sites(calls: &[(u32, String)]) -> Vec<Value> {
        sites_of_calls(calls).into_iter().filter(|s| s["kind"] == "bulk_write").collect()
    }

    fn sites_of_calls(calls: &[(u32, String)]) -> Vec<Value> {
        doc_of_calls(calls)["sites"].as_array().unwrap().clone()
    }

    fn doc_of_calls(calls: &[(u32, String)]) -> Value {
        doc_answered(calls, &[])
    }

    fn doc_answered(calls: &[(u32, String)], answers: &[Value]) -> Value {
        let (mut text, mut t) = (String::new(), 1_700_000_000.0f64);
        for (pid, c) in calls {
            text += &format!("{pid} {t:.6} {c} <0.000010>\n");
            t += 0.001;
        }
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        an.document(&Opts { epochs: 1, candidates: None, paths: false }, answers, None, None, &Value::Null)
    }

    /// The document of an strace's own text.
    fn doc_of_text(text: &str) -> Value {
        doc_of_text_answered(text, &[])
    }

    fn doc_of_text_answered(text: &str, answers: &[Value]) -> Value {
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        an.document(&Opts { epochs: 1, candidates: None, paths: false }, answers, None, None, &Value::Null)
    }

    const FORK: &str = "child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f";
    const THREAD: &str = "child_stack=0x7f, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, parent_tid=[0], tls=0x7f, child_tidptr=0x7f";

    /// Task 9's children, made by `how`, and then the calls, `(when, pid, call)`, as strace writes them.
    fn traced(children: &[u32], how: &str, mut calls: Vec<(f64, u32, String)>) -> String {
        calls.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut text = String::from("9 1700000000.000000 execve(\"/usr/bin/x\", 0x7f, 0x7f) = 0 <0.000100>\n");
        for (i, c) in children.iter().enumerate() {
            text += &format!("9 1700000000.0001{i:02} clone({how}) = {c} <0.000010>\n");
        }
        for (t, pid, c) in calls {
            text += &format!("{pid} {:.6} {c} <0.000001>\n", 1_700_000_000.0 + t);
        }
        text
    }

    /// One file written by `pid` from `t` on, for `dur` seconds.
    fn file_written(calls: &mut Vec<(f64, u32, String)>, pid: u32, t: f64, path: &str, dur: f64) {
        calls.push((t, pid, open_w(path, 3, "|O_TRUNC")));
        calls.push((t + dur / 2.0, pid, format!("write(3</d/{path}>, \"\"..., 4096) = 4096")));
        calls.push((t + dur, pid, format!("close(3</d/{path}>) = 0")));
    }

    /// RC8: `one_writer` was said of any bulk write whose files never overlapped, whoever wrote
    /// them: four processes, a shard each in turn, "as plain DDP's rank 0". One writer is one process.
    #[test]
    fn one_writer_is_one_process() {
        let shards = |pid: &dyn Fn(u32) -> u32| {
            let mut calls = vec![];
            (0..16).for_each(|i| file_written(&mut calls, pid(i), 1.0 + f64::from(i) * 0.05, &format!("shard-{i:05}.npy"), 0.001));
            calls
        };
        let saves = |text: &str| {
            let doc = doc_of_text(text);
            let s = doc["sites"][0].clone();
            assert_eq!((&s["kind"], &s["saves"]["count"]), (&json!("bulk_write"), &json!(16)), "{s}");
            (s["saves"]["verdict"].as_str().unwrap().to_string(), s["label"]["supports"].to_string())
        };
        // four processes in turn: what the same program is where two of its writes overlap
        let four = traced(&[11, 12, 13, 14], FORK, shards(&|i| 11 + i % 4));
        let (v, why) = saves(&four);
        assert_eq!(v, "staggered");
        assert!(!why.contains("one writing"), "{why}");
        let mut calls = shards(&|i| 11 + i % 4);
        file_written(&mut calls, 12, 1.0006, "shard-00001.npy", 0.001);
        calls.retain(|(t, _, c)| !(c.contains("shard-00001") && *t > 1.04 && *t < 1.06));
        let doc = doc_of_text(&traced(&[11, 12, 13, 14], FORK, calls));
        assert_eq!((&doc["sites"][0]["saves"]["count"], &doc["sites"][0]["saves"]["verdict"]), (&json!(15), &json!("staggered")), "{}", doc["sites"][0]);
        // one process
        let (v, why) = saves(&traced(&[11], FORK, shards(&|_| 11)));
        assert_eq!(v, "one_writer");
        assert!(why.contains("one writing lane, as plain DDP's rank 0"), "{why}");
        // one process, a thread a save, as an async checkpoint makes them
        let threads: Vec<u32> = (11..27).collect();
        let text = traced(&threads, THREAD, shards(&|i| 11 + i));
        let (v, why) = saves(&text);
        assert_eq!(v, "one_writer");
        assert!(why.contains("one writing process"), "{why}");
        // threads the trace does not show to be of one process: not claimed
        let unshown: String = text.lines().filter(|l| !l.contains("clone(")).map(|l| format!("{l}\n")).collect();
        assert_eq!(saves(&unshown).0, "staggered");
        // an exported file's header has them
        let mut out = vec![];
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        crate::export::strace(&opener, "/d", &[], None, &mut out).unwrap();
        let file = String::from_utf8(out).unwrap();
        assert_eq!(saves(&file).0, "one_writer");
        // one written before it did has lanes alone
        let mut header: Value = serde_json::from_str(file.lines().next().unwrap()).unwrap();
        header.as_object_mut().unwrap().remove("processes").unwrap();
        assert_eq!(saves(&format!("{header}\n{}", file.split_once('\n').unwrap().1)).0, "staggered");
        // a capture of `aeiou run`: its threads are the abstract's writers
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap();
        let an = analyze(&opener, &first, Some("/d"), &[], None, &MetricsOpts { runner: true, ..Default::default() }).unwrap();
        assert_eq!(an.document(&Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null)["sites"][0]["saves"]["verdict"], "staggered");
        // a thread seen before its clone returned is of the process still
        let mut early: Vec<&str> = text.lines().collect();
        let at = early.iter().position(|l| l.contains("= 11 <")).unwrap();
        let half = format!("9 1700000000.000100 clone({THREAD} <unfinished ...>");
        early[at] = &half;
        let close = early.iter().position(|l| l.contains("close(") && l.starts_with("11 ")).unwrap();
        early.insert(close + 1, "9 1700000001.001100 <... clone resumed>) = 11 <0.900000>");
        assert_eq!(saves(&(early.join("\n") + "\n")).0, "one_writer");
    }

    /// RC8's review: a process for each save, each ended before the next began, writes as one writer
    /// does and can never overlap; workers alive side by side are several, whether or not they met.
    #[test]
    fn writers_that_end_before_the_next_are_one() {
        let of = |ends: &dyn Fn(u32) -> Option<f64>, pid: &dyn Fn(u32) -> u32, how: &str| {
            let mut calls = vec![];
            (0..8).for_each(|i| file_written(&mut calls, pid(i), 1.0 + f64::from(i), &format!("ep{i}.ckpt"), 0.001));
            let mut pids: Vec<u32> = (0..8).map(pid).collect();
            let text = traced(&{ pids.sort_unstable(); pids.dedup(); pids }, how, calls);
            let mut lines: Vec<(f64, String)> = text.lines().map(|l| (l.split(' ').nth(1).unwrap().parse().unwrap(), l.to_string())).collect();
            lines.extend((0..8).filter_map(|i| ends(i).map(|t| (1_700_000_000.0 + t, format!("{} {:.6} +++ exited with 0 +++", pid(i), 1_700_000_000.0 + t)))));
            lines.sort_by(|a, b| a.0.total_cmp(&b.0));
            lines.into_iter().map(|(_, l)| l + "\n").collect::<String>()
        };
        let saves = |text: &str| {
            let s = doc_of_text(text)["sites"][0].take();
            assert_eq!(s["saves"]["count"], 8, "{s}");
            (s["saves"]["verdict"].as_str().unwrap().to_string(), s["label"]["supports"].to_string(), s["facts"].to_string().contains("\"writers\""))
        };
        let each = |i: u32| 11 + i;
        let soon = of(&|i| Some(1.5 + f64::from(i)), &each, FORK);
        let (v, why, asked) = saves(&soon);
        assert!(v == "one_writer" && why.contains("one writing process at a time") && asked, "{v} {why}");
        // one of them there still as the next writes, or its end not in the trace
        assert_eq!(saves(&of(&|i| Some(if i == 3 { 5.0005 } else { 1.5 + f64::from(i) }), &each, FORK)).0, "staggered");
        assert_eq!(saves(&of(&|i| (i != 3).then(|| 1.5 + f64::from(i)), &each, FORK)).0, "staggered");
        // a pool's workers, ended together
        assert_eq!(saves(&of(&|i| (i < 4).then_some(20.0), &|i| 11 + i % 4, FORK)).0, "staggered");
        // a process ends with its last thread
        assert_eq!(saves(&of(&|i| Some(1.5 + f64::from(i)), &each, THREAD)).0, "one_writer");

        // a number used again is another process's: here by a fork alive beside the thread before it
        let mut calls = vec![];
        for (i, pid) in [(0, 11), (1, 9), (2, 11), (3, 9)] {
            file_written(&mut calls, pid, 1.0 + f64::from(i), &format!("ep{i}.ckpt"), 0.001);
        }
        calls.push((2.5, 9, format!("clone({FORK}) = 11")));
        let text = traced(&[11], THREAD, calls);
        let text = text.replacen("9 1700000002.000000 ", "11 1700000001.500000 +++ exited with 0 +++\n9 1700000002.000000 ", 1);
        assert_eq!(doc_of_text(&text)["sites"][0]["saves"]["verdict"], "staggered", "{text}");

        // two threads that run before either clone returned: whose they are is told after
        let mut calls: Vec<(f64, u32, String)> = [8, 9].iter().map(|&p| (0.5, p, format!("clone({THREAD} <unfinished ...>"))).collect();
        (0..4).for_each(|i| file_written(&mut calls, 11 + i % 2, 1.0 + f64::from(i), &format!("ep{i}.ckpt"), 0.001));
        calls.extend([(9.0, 8, "<... clone resumed>) = 12".into()), (9.0, 9, "<... clone resumed>) = 11".into())]);
        let text = traced(&[8], THREAD, calls).replace("unfinished ...> <0.000001>", "unfinished ...>");
        assert_eq!(doc_of_text(&text)["sites"][0]["saves"]["verdict"], "one_writer", "{text}");
    }

    /// RC12: a job started again in the trace, from its last checkpoint, had its checkpoints digested as
    /// a keyed store, asked how many keys its cache holds, and `label checkpoint` was refused.
    #[test]
    fn a_job_started_again_reads_its_checkpoint_and_goes_on_saving() {
        type Calls = Vec<(f64, u32, String)>;
        let file_read = |calls: &mut Calls, pid: u32, t: f64, path: &str| {
            calls.push((t, pid, format!("openat(AT_FDCWD</d>, \"/d/{path}\", O_RDONLY) = 3</d/{path}>")));
            calls.push((t + 0.001, pid, format!("read(3</d/{path}>, \"\"..., 4096) = 4096")));
            calls.push((t + 0.002, pid, format!("close(3</d/{path}>) = 0")));
        };
        // what each start does, 100 s apart, its ranks ended 90 s after it began: read these, write these
        let of = |starts: &[(&[&str], &[&str])], ranks: u32, alive: bool| {
            let (mut calls, mut pids): (Calls, Vec<u32>) = (vec![], vec![]);
            for (s, (reads, writes)) in starts.iter().enumerate() {
                let t = 1.0 + 100.0 * s as f64;
                for r in 0..ranks {
                    let (pid, late) = (11 + 10 * s as u32 + r, f64::from(r) * 1e-5);
                    pids.push(pid);
                    let name = |f: &str| if ranks > 1 { format!("step-{f}/r{r}.pt") } else { format!("ckpt_{f}.pt") };
                    reads.iter().enumerate().for_each(|(i, f)| file_read(&mut calls, pid, t + i as f64 + late, &name(f)));
                    writes.iter().enumerate().for_each(|(i, f)| file_written(&mut calls, pid, t + 40.0 + i as f64 * 5.0 + late, &name(f), 0.01));
                    if !alive {
                        calls.push((t + 90.0, pid, "+++ exited with 0 +++".into()));
                    }
                }
            }
            traced(&pids, FORK, calls).lines().map(|l| if l.contains("+++") { l.trim_end_matches(" <0.000001>").to_string() + "\n" } else { format!("{l}\n") }).collect::<String>()
        };
        let sites = |text: &str| -> Vec<Value> { doc_of_text(text)["sites"].as_array().unwrap().clone() };
        let kinds = |text: &str| -> String { sites(text).iter().map(|s| s["kind"].as_str().unwrap().to_string()).collect::<Vec<_>>().join(" ") };
        let (one, two): (&[&str], &[&str]) = (&["10", "20", "30", "40", "50"], &["60", "70", "80", "90", "100"]);

        for ranks in [1, 2] {
            let text = of(&[(&[], one), (&["50"], two)], ranks, false);
            let s = sites(&text);
            assert_eq!(kinds(&text), "bulk_write restore", "{s:?}");
            assert_eq!((&s[0]["saves"]["count"], &s[0]["saves"]["verdict"]), (&json!(10), &json!(if ranks == 1 { "one_writer" } else { "simultaneous" })), "{}", s[0]);
            assert_eq!((&s[0]["retention"]["verdict"], &s[0]["label"]["verdict"], &s[0]["label"]["refuted"]), (&json!("kept"), &json!("undecided"), &json!({})), "{}", s[0]);
            assert!(s[0]["label"]["supports"].to_string().contains("a restart"), "{}", s[0]["label"]);
            assert_eq!(s[1]["restore"], json!({"files": ranks, "bytes": 4096 * ranks, "resumed": 1}));
            let doc = doc_of_text(&text);
            let name = doc["templates"][0]["template"].clone();
            let doc = doc_of_text_answered(&text, &[json!({"template": name, "phase": "write", "question": "label", "answer": "checkpoint"}), json!({"template": name, "phase": "write", "fact": "keep", "value": 10})]);
            assert_eq!((&doc["rejected"], doc["asserted"].as_array().unwrap().len()), (&json!([]), 2), "{}", doc["rejected"]);
            assert!(render(&doc).contains("read by 1 later start(s), the processes before ended"), "{}", render(&doc));
            // the first start's processes there still: not one job started again
            assert_eq!(kinds(&of(&[(&[], one), (&["50"], two)], ranks, true)), "keyed");
        }
        // one save and then several, and one that loads and does not save; one save a start is as well a
        // step that takes the last one's output (the newest state in, the next out)
        assert_eq!(kinds(&of(&[(&[], &["10"]), (&["10"], &["20", "30"]), (&["30"], &[])], 1, false)), "bulk_write restore");
        assert_eq!(kinds(&of(&[(&[], &["10"]), (&["10"], &["20"]), (&["20"], &["30"]), (&["30"], &["40"])], 1, false)), "keyed");
        // the save its end cut short, or those after the one it loaded, written again: no evidence
        // against a checkpoint; written twice by one start, or read and then written, it is
        let s = sites(&of(&[(&[], one), (&["40"], &["50", "60"])], 1, false));
        assert_eq!((&s[0]["rewrite"]["verdict"], &s[0]["rewrite"]["rewritten_paths"], &s[0]["retention"]["held"], &s[0]["label"]["verdict"]), (&json!("overwrite"), &json!(1), &json!(6), &json!("undecided")), "{}", s[0]);
        let s = sites(&of(&[(&[], one), (&["40"], &["50", "60", "60"])], 1, false));
        assert_eq!((&s[0]["kind"], &s[0]["label"]["verdict"]), (&json!("bulk_write"), &json!("output")), "{}", s[0]);
        assert!(s[0]["label"]["refuted"]["checkpoint"].as_str().unwrap().starts_with("1 path(s)"), "{}", s[0]["label"]);
        assert_eq!(kinds(&of(&[(&[], one), (&["50"], &["50", "60"])], 1, false)), "keyed");
        // the same, two kept: the one written anew is one save, and its removal that one's
        let mut text: Vec<String> = of(&[(&[], one), (&["40"], &["50", "60", "70", "80"])], 1, false).lines().map(|l| format!("{l}\n")).collect();
        for (pid, t, f) in [(11, 1052.0, "10"), (11, 1057.0, "20"), (21, 1142.0, "30"), (21, 1147.0, "40"), (21, 1152.0, "50"), (21, 1157.0, "60")] {
            text.push(format!("{pid} {:.6} unlink(\"/d/ckpt_{f}.pt\") = 0 <0.000001>\n", 1_699_999_000.0 + t));
        }
        text.sort_by(|a, b| a.split(' ').nth(1).cmp(&b.split(' ').nth(1)));
        let s = sites(&text.concat());
        assert_eq!((&s[0]["retention"]["verdict"], &s[0]["retention"]["n"]), (&json!("keeps"), &json!(2)), "{}", s[0]);
        // an evaluation of them all, after: a reader
        assert_eq!(kinds(&of(&[(&[], one), (&["50"], two), (&[one, two].concat(), &[])], 1, false)), "bulk_write set");

        // stores whose second process finds what the first made: all of it, an old one, or reading on
        assert_eq!(kinds(&of(&[(&[], one), (one, two)], 1, false)), "keyed");
        assert_eq!(kinds(&of(&[(&[], one), (&["10"], two)], 1, false)), "keyed");
        let mut calls: Calls = vec![];
        one.iter().enumerate().for_each(|(i, f)| file_written(&mut calls, 11, 1.0 + i as f64, &format!("ckpt_{f}.pt"), 0.01));
        file_read(&mut calls, 12, 20.0, "ckpt_50.pt");
        two.iter().enumerate().for_each(|(i, f)| file_written(&mut calls, 12, 21.0 + i as f64, &format!("ckpt_{f}.pt"), 0.01));
        let served = |more: &[(f64, &str)]| {
            let mut calls = calls.clone();
            more.iter().for_each(|(t, f)| file_read(&mut calls, 12, *t, &format!("ckpt_{f}.pt")));
            traced(&[11, 12], FORK, calls).replacen("12 1700000020.000000 ", "11 1700000010.000000 +++ exited with 0 +++\n12 1700000020.000000 ", 1)
        };
        assert_eq!((kinds(&served(&[])), kinds(&served(&[(23.5, "50")])), kinds(&served(&[(30.0, "60")]))), ("bulk_write restore".into(), "keyed".into(), "keyed".into()));
        // processes one after another that are no job started again: each reads these, then writes these, a
        // file begun `apart` seconds after the last
        let runs = |starts: &[(Vec<String>, Vec<String>)], apart: f64| {
            let (mut calls, mut ends): (Calls, Vec<String>) = (vec![], vec![]);
            for (s, (reads, writes)) in starts.iter().enumerate() {
                let (t, pid) = (1.0 + 100.0 * s as f64, 11 + s as u32);
                reads.iter().enumerate().for_each(|(i, f)| file_read(&mut calls, pid, t + 0.01 * i as f64, f));
                // batches of ten, a second between
                writes.iter().enumerate().for_each(|(i, f)| file_written(&mut calls, pid, t + 40.0 + (i / 10) as f64 + apart * (i % 10) as f64, f, 0.0008));
                ends.push(format!("{pid} {:.6} +++ exited with 0 +++", 1_700_000_090.0 + t));
            }
            let pids: Vec<u32> = (0..starts.len() as u32).map(|s| 11 + s).collect();
            let mut lines: Vec<String> = traced(&pids, FORK, calls).lines().map(String::from).chain(ends).collect();
            lines.sort_by(|a, b| a.split(' ').nth(1).cmp(&b.split(' ').nth(1)));
            lines.join("\n") + "\n"
        };
        let ids = |r: std::ops::Range<u32>| r.map(|i| format!("emb_{i:03}.npy")).collect::<Vec<_>>();
        // an embedding cache over overlapping ids, its hits the last two batches, or exactly the last
        for hits in [20, 10] {
            let text = runs(&[(vec![], ids(0..60)), (ids(60 - hits..60), ids(60..100)), (ids(100 - hits..100), ids(100..140))], 0.0005);
            assert_eq!(kinds(&text), "keyed", "{hits} hits");
            let name = doc_of_text(&text)["templates"][0]["template"].clone();
            let doc = doc_of_text_answered(&text, &[json!({"template": name, "fact": "keys", "value": 1000}), json!({"template": name, "fact": "requests", "value": 5000})]);
            assert_eq!(doc["rejected"], json!([]));
        }
        // a store of numbered blocks started again; a merge of the newest two segments into the next
        let blocks = |r: std::ops::Range<u32>| r.map(|i| format!("blk_{i}.bin")).collect::<Vec<_>>();
        assert_eq!(kinds(&runs(&[(vec![], blocks(0..10)), (blocks(0..10), blocks(10..20)), (blocks(10..20), blocks(20..30))], 0.0005)), "keyed");
        assert_eq!(kinds(&runs(&[(vec![], blocks(0..4)), (blocks(2..4), blocks(4..5)), (vec![], blocks(5..8)), (blocks(6..8), blocks(8..9))], 0.05)), "keyed");
        // stages that each read all the parts of the one before, written in a burst or one by one
        let stage = |s: u32| (0..8).map(|p| format!("stage_{s}/part_{p}.npy")).collect::<Vec<_>>();
        for apart in [0.0005, 0.05] {
            assert_eq!(kinds(&runs(&[(vec![], stage(0)), (stage(0), stage(1)), (stage(1), stage(2)), (stage(2), stage(3))], apart)), "keyed", "{apart}");
        }
        // saves of four files each, parted by pauses or not, are a job's, its first start's one or several;
        // a part of one is not told from a store's hits
        let shards = |steps: &[u32]| steps.iter().flat_map(|s| (0..4).map(move |p| format!("step-{s}/shard_{p}.pt"))).collect::<Vec<_>>();
        for (apart, first) in [(0.0005, &[10, 20, 30][..]), (0.05, &[10, 20, 30]), (0.0005, &[30])] {
            assert_eq!(kinds(&runs(&[(vec![], shards(first)), (shards(&[30]), shards(&[40, 50]))], apart)), "bulk_write restore", "{apart} {first:?}");
        }
        assert_eq!(kinds(&runs(&[(vec![], shards(&[10, 20, 30])), (shards(&[30])[..2].to_vec(), shards(&[40, 50]))], 0.0005)), "keyed");
        // keys that are hashes, whichever the second process reads
        let hashed = served(&[]).split("ckpt_").map(|p| match p.split_once(".pt") {
            Some((n, rest)) if n.parse::<u64>().is_ok() => format!("ckpt_{:016x}.pt{rest}", 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(n.parse().unwrap())),
            _ => p.to_string(),
        }).collect::<String>();
        assert_eq!(kinds(&hashed), "keyed");
    }

    /// RC8: a save whose files a pause parts was two: rank 0 writes its `rng_state_0.pth` once the
    /// model is written, ten seconds after the others wrote theirs, and eight checkpoints with two
    /// kept were sixteen saves, keeping five, so the owner's own `keep` 2 was refused.
    #[test]
    fn a_save_parted_by_a_pause_is_one() {
        let ranks = |dir: &dyn Fn(usize) -> String, own: &dyn Fn(usize) -> f64| {
            let mut calls = vec![];
            for s in 0..8 {
                let t = 1.0 + 60.0 * s as f64;
                for r in 0..4u32 {
                    let at = if r == 0 { t + own(s) } else { t + f64::from(r) * 1e-5 };
                    file_written(&mut calls, 11 + r, at, &format!("{}/rng_state_{r}.pth", dir(s)), 0.001);
                }
                if s >= 2 && dir(s) != dir(s - 2) {
                    calls.extend((0..4).map(|r| (t + 11.0 + f64::from(r) * 1e-4, 11, format!("unlink(\"/d/{}/rng_state_{r}.pth\") = 0", dir(s - 2)))));
                }
            }
            calls
        };
        let of = |calls: Vec<(f64, u32, String)>| {
            let mut s = doc_of_text(&traced(&[11, 12, 13, 14], FORK, calls))["sites"][0].take();
            (s["saves"].take(), s["retention"].take())
        };
        let each = |s: usize| format!("out/checkpoint-{}", (s + 1) * 100);
        let calls = ranks(&each, &|_| 10.1);
        let (saves, kept) = of(calls.clone());
        assert_eq!((&saves["count"], &saves["verdict"], &saves["lanes"]["max"]), (&json!(8), &json!("staggered"), &json!(4)), "{saves}");
        assert_eq!((&kept["verdict"], &kept["n"], &kept["deleted"]), (&json!("keeps"), &json!(2), &json!(24)), "{kept}");
        assert!(saves["interval_ns"]["mean"].as_f64().unwrap() > 5e10, "{saves}");
        // the owner's answers are the trace's
        let text = traced(&[11, 12, 13, 14], FORK, calls);
        let name = doc_of_text(&text)["templates"][0]["template"].clone();
        let a = |fact: &str, value: i64| json!({"template": name, "fact": fact, "value": value});
        let doc = doc_of_text_answered(&text, &[a("keep", 2), a("passes", 8)]);
        assert_eq!((&doc["rejected"], doc["asserted"].as_array().unwrap().len()), (&json!([]), 2), "{}", doc["rejected"]);
        // whether the pause parts a save or not does not change what it is
        assert_eq!(of(ranks(&each, &|s| if s % 2 == 0 { 10.1 } else { 0.0012 })).0["count"], 8);
        // one directory written again on purpose, or two in turn: each time a save, as before
        assert_eq!(of(ranks(&|_| "out/last".into(), &|_| 0.0)).0["count"], 8);
        assert_eq!(of(ranks(&|s| format!("out/slot{}", s % 2), &|_| 0.0)).0["count"], 8);
        assert_eq!(of(ranks(&|s| format!("out/run{}/last", s / 4), &|_| 0.0)).0["count"], 8);
        // a directory come back to (one written by two processes apart, then the other, then it again)
        let turns = |w: &[(u32, f64, &str)]| {
            let mut calls = vec![];
            w.iter().for_each(|(pid, t, path)| file_written(&mut calls, *pid, *t, path, 0.001));
            of(calls).0["count"].clone()
        };
        let apart = [(11, 1.0, "c/s1/r1.pt"), (12, 2.0, "c/s1/r2.pt"), (11, 60.0, "c/s2/r1.pt"), (12, 61.0, "c/s2/r2.pt")];
        assert_eq!(turns(&apart), 2);
        assert_eq!(turns(&[&apart[..], &[(11, 120.0, "c/s1/r1.pt"), (12, 121.0, "c/s1/r2.pt")]].concat()), 6, "a directory come back to");
        // one file by two processes, a pause between, is written twice
        assert_eq!(turns(&[&apart[..3], &[(12, 61.0, "c/s2/r1.pt")]].concat()), 3, "one file in two bursts");
        // one process twice in a directory
        assert_eq!(turns(&[&apart[..3], &[(11, 61.0, "c/s2/r2.pt"), (12, 120.0, "c/s3/r1.pt")]].concat()), 4, "one process in two bursts");
        // a process that writes in no other directory: a task made for its own save
        assert_eq!(turns(&[&apart[..], &[(13, 120.0, "c/s3/r1.pt"), (14, 121.0, "c/s3/r2.pt")]].concat()), 4, "processes seen once");
        // two runs of four checkpoints each, in one process or a thread a save: eight saves
        for how in [FORK, THREAD] {
            let mut calls = vec![];
            (0..8u32).for_each(|s| file_written(&mut calls, if how == FORK { 11 } else { 11 + s }, 1.0 + 60.0 * f64::from(s), &format!("run-{}/ckpt-{}.pt", s / 4, s % 4), 0.001));
            let s = doc_of_text(&traced(&(11..19).collect::<Vec<_>>(), how, calls))["sites"][0].take();
            assert_eq!((&s["saves"]["count"], &s["saves"]["verdict"]), (&json!(8), &json!("one_writer")), "{s}");
        }
        // workers that take shards in turn, many a directory: no worker's shards are one save
        let mut calls = vec![];
        (0..32u32).for_each(|i| file_written(&mut calls, 11 + i % 4, 1.0 + f64::from(i), &format!("part-{}/shard-{i}.npy", i / 16), 0.001));
        assert_eq!(of(calls).0["count"], 32);
    }

    /// RC8: two kinds of call begun in one microsecond, as an eBPF capture's stamps often are, were
    /// ordered by their names: `cat`'s open, fstat, fadvise read as `open > fadvise > fstat`.
    #[test]
    fn stages_begun_at_one_time_keep_the_traces_order() {
        let life = |calls: &[(f64, u32, String)]| doc_of_text(&traced(&[], FORK, calls.to_vec()))["sites"][0]["life"].clone();
        let mut calls = vec![];
        for i in 1..3u32 {
            let (f, t) = (format!("3</d/f{i}>"), f64::from(i));
            calls.push((t, 9, format!("openat(AT_FDCWD</d>, \"/d/f{i}\", O_RDONLY) = {f}")));
            calls.push((t + 14e-6, 9, format!("fstat({f}, 0x7ffd) = 0")));
            calls.push((t + 14e-6, 9, format!("fadvise64({f}, 0, 0, POSIX_FADV_SEQUENTIAL) = 0")));
            calls.push((t + 2e-4, 9, format!("close({f}) = 0")));
        }
        let l = life(&calls);
        assert_eq!((&l["verdict"], &l["phases"]), (&json!("open > fstat > fadvise"), &json!("open with fstat with fadvise")), "{l}");
        assert_eq!(l["stages"].as_array().unwrap().iter().map(|s| s["op"].as_str().unwrap()).collect::<Vec<_>>(), ["open", "fstat", "fadvise"]);
        // one after the other in one microsecond: `then`, as at any other time
        let l = life(&[(1.0, 9, "newfstatat(AT_FDCWD</d>, \"/d/a1\", {st_mode=S_IFREG|0644, st_size=0}, 0) = 0".into()),
            (1.0, 9, "newfstatat(AT_FDCWD</d>, \"/d/a2\", {st_mode=S_IFREG|0644, st_size=0}, 0) = 0".into()),
            (1.0, 9, "access(\"/d/a1\", F_OK) = 0".into()), (1.0, 9, "access(\"/d/a2\", F_OK) = 0".into())]);
        assert_eq!((&l["verdict"], &l["phases"]), (&json!("stat > access"), &json!("stat then access")), "{l}");
        // a key written and read in one open and one microsecond is read after its write
        let mut calls = vec![];
        for i in 0..10u32 {
            let (f, t) = (format!("3</d/kv/{i:04}.bin>"), f64::from(i));
            calls.push((t, 9, format!("openat(AT_FDCWD</d>, \"/d/kv/{i:04}.bin\", O_RDWR|O_CREAT, 0644) = {f}")));
            calls.push((t + 1e-3, 9, format!("pwrite64({f}, \"\"..., 100, 0) = 100")));
            calls.push((t + 1e-3, 9, format!("pread64({f}, \"\"..., 100, 0) = 100")));
            calls.push((t + 2e-3, 9, format!("close({f}) = 0")));
        }
        let s = doc_of_text(&traced(&[], FORK, calls))["sites"][0].take();
        assert_eq!((&s["origin"]["verdict"], &s["lag"]["verdict"]), (&json!("traced"), &json!("write_then_read")), "{s}");
    }

    /// RC8: a trace with no times, or whole seconds (`strace -t`), was judged as if every call
    /// were at once: one save for eight, keys read before they were written, a life in the
    /// alphabet's order, with nothing said. What times make is undecided, orders are the lines'.
    #[test]
    fn a_trace_without_times_says_so_and_keeps_the_lines_order() {
        // eight saves a minute apart, two kept
        let mut calls = vec![];
        for s in 0..8u32 {
            let t = 1.0 + 60.0 * f64::from(s);
            (0..4).for_each(|r| file_written(&mut calls, 9, t + f64::from(r) * 0.0015, &format!("ckpt/s{s}/r{r}.pt"), 0.001));
            if s >= 2 {
                calls.extend((0..4).map(|r| (t + 1.0, 9, format!("unlink(\"/d/ckpt/s{}/r{r}.pt\") = 0", s - 2))));
            }
        }
        let full = traced(&[], FORK, calls);
        // the same trace as `strace -ttt`, `-t`, and neither print it, `-T` or not
        let with = |stamp: &dyn Fn(f64) -> String, dur: bool| -> String {
            full.lines()
                .map(|l| {
                    let mut p = l.splitn(3, ' ');
                    let (pid, t, call) = (p.next().unwrap(), p.next().unwrap().parse::<f64>().unwrap(), p.next().unwrap());
                    let call = if dur { call } else { call.rsplit_once(" <").unwrap().0 };
                    format!("{pid} {}{call}\n", stamp(t))
                })
                .collect()
        };
        let clock = |t: f64| { let s = t as u64 % 86_400; format!("{:02}:{:02}:{:02} ", s / 3600, s / 60 % 60, s % 60) };
        let good = doc_of_text(&full);
        assert_eq!((&good["sites"][0]["saves"]["count"], &good["sites"][0]["retention"]["n"]), (&json!(8), &json!(2)));
        assert!(good["notes"].get("times_not_told").is_none(), "{}", good["notes"]);
        for text in [with(&clock, true), with(&clock, false), with(&|_| String::new(), false), with(&|_| String::new(), true)] {
            let doc = doc_of_text(&text);
            let s = &doc["sites"][0];
            for k in ["saves", "retention"] {
                assert_eq!(s[k]["verdict"], "undecided", "{}", s[k]);
                assert!(s[k]["settles"].as_str().unwrap().contains("-ttt"), "{}", s[k]);
            }
            assert_eq!((&s["saves"]["count"], &s["saves"]["interval_ns"]["n"]), (&Value::Null, &json!(0)));
            assert!(doc["notes"]["times_not_told"].as_str().unwrap().contains("-ttt"), "{}", doc["notes"]);
            assert!(render(&doc).contains("saves: undecided; settles: "), "{}", render(&doc));
            // the owner's facts are not refused for what was not seen
            let a = |fact: &str| json!({"template": "ckpt/s{a}/r{b}.pt", "fact": fact, "value": 2});
            assert_eq!(doc_of_text_answered(&text, &[a("keep"), a("passes")])["rejected"], json!([]));
            // nothing deleted needs no time
            let none: String = text.lines().filter(|l| !l.contains("unlink")).map(|l| format!("{l}\n")).collect();
            assert_eq!(doc_of_text(&none)["sites"][0]["retention"]["verdict"], "kept");
        }

        // orders are the lines': a life, and a write before its read
        let mut lines = vec![];
        for i in 0..4 {
            lines.push(format!("mkdir(\"/d/m{i}\", 0777) = 0"));
            lines.push(format!("newfstatat(AT_FDCWD</d>, \"/d/m{i}\", {{st_mode=S_IFDIR|0755, st_size=0}}, 0) = 0"));
            lines.push(format!("access(\"/d/m{i}\", F_OK) = 0"));
            lines.push(format!("rmdir(\"/d/m{i}\") = 0"));
        }
        for i in 0..8 {
            lines.push(open_w(&format!("kv/{i:04}.bin"), 3, ""));
            lines.push(format!("write(3</d/kv/{i:04}.bin>, \"\"..., 4096) = 4096"));
            lines.push(format!("close(3</d/kv/{i:04}.bin>) = 0"));
            lines.push(format!("openat(AT_FDCWD</d>, \"/d/kv/{i:04}.bin\", O_RDONLY) = 3</d/kv/{i:04}.bin>"));
            lines.push(format!("read(3</d/kv/{i:04}.bin>, \"\"..., 4096) = 4096"));
            lines.push(format!("close(3</d/kv/{i:04}.bin>) = 0"));
        }
        for stamp in ["", "10:00:01 "] {
            let doc = doc_of_text(&lines.iter().map(|l| format!("9 {stamp}{l}\n")).collect::<String>());
            let (m, k) = (&doc["sites"][0], &doc["sites"][1]);
            assert_eq!(m["life"]["verdict"], "mkdir > stat > access > rmdir", "{m}");
            assert_eq!((&m["lifetime"]["removed"], &m["lifetime"]["ns"]["n"]), (&json!(4), &json!(0)), "no lifetime is known: {m}");
            // nor does a line's number show in a time
            let p = &doc["lanes"][0]["phases"][0];
            assert_eq!([&p["first"], &p["last"], &m["life"]["stages"][1]["first_ns"], &m["life"]["stages"][1]["last_ns"]], [&json!(0); 4], "{m}");
            assert_eq!((&k["kind"], &k["origin"]["verdict"], &k["access"]["read_after_write"]), (&json!("keyed"), &json!("traced"), &json!(8)), "{k}");
            assert_eq!(k["lag"]["ns"]["n"], 0, "no lag is known: {k}");
            assert_eq!(k["lag"]["touches"]["n"], 8);
        }

        // a program done within a second, or within a microsecond, is not one of whole seconds
        let quick: String = lines.iter().map(|l| format!("9 1700000000.000000 {l} <0.000001>\n")).collect();
        assert!(doc_of_text(&quick)["notes"].get("times_not_told").is_none());
        let quick: String = lines.iter().map(|l| format!("9 10:00:01.000000 {l}\n")).collect();
        assert!(doc_of_text(&quick)["notes"].get("times_not_told").is_none());
    }

    /// RC8: a keyed store that writes a temporary name and renames it to the key's was noted as
    /// `read and never written`, its writer elsewhere, where the trace holds the writes.
    #[test]
    fn a_set_renamed_into_place_is_not_never_written() {
        let of = |place: &dyn Fn(usize) -> Vec<String>| {
            let mut calls: Vec<(u32, String)> = (0..12).flat_map(place).map(|c| (100, c)).collect();
            for i in 0..12 {
                let f = format!("kv/{:016x}.kv", 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1));
                calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/{f}\", O_RDONLY) = 3</d/{f}>")));
                calls.push((100, format!("read(3</d/{f}>, \"\"..., 4096) = 4096")));
                calls.push((100, format!("close(3</d/{f}>) = 0")));
            }
            let s = sites_of_calls(&calls).into_iter().find(|s| s["kind"] == "set").unwrap();
            s["note"].as_str().unwrap().to_string()
        };
        let name = |i: usize| format!("kv/{:016x}.kv", 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1));
        let elsewhere = of(&|_| vec![]);
        assert!(elsewhere.contains("read and never written") && elsewhere.contains("written elsewhere"), "{elsewhere}");
        let here = of(&|i| {
            let f = name(i);
            vec![open_w(&format!("{f}.tmp"), 3, ""), format!("write(3</d/{f}.tmp>, \"\"..., 4096) = 4096"), format!("close(3</d/{f}.tmp>) = 0"), format!("rename(\"/d/{f}.tmp\", \"/d/{f}\") = 0")]
        });
        assert!(here.contains("kv/{a:x16}.kv.tmp") || here.contains(".kv.tmp"), "{here}");
        assert!(!here.contains("never written") && !here.contains("elsewhere"), "{here}");
        // renamed there from a name the trace did not write: from where, and no claim of who wrote it
        let moved = of(&|i| vec![format!("rename(\"/d/in/{i}.part\", \"/d/{}\") = 0", name(i))]);
        assert!(moved.contains("12 of 12 there as in/{a}.part and renamed") && !moved.contains("never written") && !moved.contains("written as"), "{moved}");
        // a warm cache: some written here, one brought here, the most from before, each said of its own
        let warm = of(&|i| match i {
            0 | 1 => vec![open_w(&format!("{}.tmp", name(i)), 3, ""), format!("write(3</d/{0}.tmp>, \"\"..., 4096) = 4096", name(i)), format!("close(3</d/{0}.tmp>) = 0", name(i)), format!("rename(\"/d/{0}.tmp\", \"/d/{0}\") = 0", name(i))],
            2 => vec![format!("rename(\"/d/in/{i}.part\", \"/d/{}\") = 0", name(i))],
            _ => vec![],
        });
        for says in ["2 of 12 written as ", ".kv.tmp and renamed", "1 of 12 there as in/{a}.part", "the other 9 read and never written: a keyed store written elsewhere"] {
            assert!(warm.contains(says), "{says}: {warm}");
        }
    }

    /// RC8's review: `strace -t` of a long job tells its saves, a pause of minutes between them, as well
    /// as -ttt does; not which lanes began together, nor saves a second or two apart.
    #[test]
    fn whole_seconds_tell_saves_that_are_minutes_apart() {
        // `ranks` files of `dur` seconds a save, each made by a lane of its own, a save every `every`;
        // three kept, the oldest removed as the next is whole
        let of = |ranks: u32, dur: f64, every: f64, keep: u32, before: f64| {
            let mut calls = vec![];
            for s in 0..8u32 {
                let t = 0.7 + every * f64::from(s);
                (0..ranks).for_each(|r| file_written(&mut calls, 9 + r, t + f64::from(r) * 0.01, &format!("ckpt/s{s}-{r}.pt"), dur));
                if s >= keep {
                    (0..ranks).for_each(|r| calls.push((t + dur + 0.2 - before, 9, format!("unlink(\"/d/ckpt/s{}-{r}.pt\") = 0", s - keep))));
                }
            }
            let fine = traced(&[10, 11], FORK, calls);
            let whole: String = fine
                .lines()
                .map(|l| {
                    let mut p = l.splitn(3, ' ');
                    let (pid, t, call) = (p.next().unwrap(), p.next().unwrap().parse::<f64>().unwrap() as u64 % 86_400, p.next().unwrap());
                    format!("{pid} {:02}:{:02}:{:02} {call}\n", t / 3600, t / 60 % 60, t % 60)
                })
                .collect();
            [fine, whole].map(|t| doc_of_text(&t)["sites"][0].take())
        };
        let [f, w] = of(1, 41.0, 600.0, 3, 0.0);
        assert_eq!((&w["saves"]["verdict"], &w["saves"]["count"], &w["saves"]["interval_ns"]), (&json!("one_writer"), &json!(8), &f["saves"]["interval_ns"]), "{w}");
        assert_eq!((&w["retention"], &w["retention"]["n"]), (&f["retention"], &json!(3)));
        assert!((w["saves"]["duration_ns"]["mean"].as_f64().unwrap() - 41e9).abs() <= 1e9, "{w}");
        // several lanes: how many saves, and what is kept, not how they start
        let [f, w] = of(3, 41.0, 600.0, 3, 0.0);
        assert_eq!((&f["saves"]["verdict"], &w["saves"]["verdict"], &w["saves"]["count"]), (&json!("simultaneous"), &json!("undecided"), &json!(8)), "{w}");
        assert_eq!(w["retention"], f["retention"]);
        assert!(w["saves"]["settles"].as_str().unwrap().contains("-ttt") && !w["label"]["supports"].to_string().contains("together"), "{w}");
        // the one before removed within the second the next is made whole in: the lines tell
        assert_eq!(of(1, 41.0, 600.0, 1, 0.0).map(|s| s["retention"]["verdict"].clone()), ["keeps", "keeps"]);
        assert_eq!(of(1, 41.0, 600.0, 1, 0.3).map(|s| s["retention"]["verdict"].clone()), ["unsafe", "unsafe"]);
        // pauses of a few seconds more than a save, and files of a second: not told
        for (dur, every) in [(10.0, 24.0), (0.5, 600.0)] {
            let [_, w] = of(2, dur, every, 3, 0.0);
            assert_eq!((&w["saves"]["verdict"], &w["saves"]["count"], &w["retention"]["verdict"]), (&json!("undecided"), &Value::Null, &json!("undecided")), "{w}");
        }
    }

    /// An open that failed is a call on its path and opened nothing (RC2, 2026-12-29): counted
    /// among the ops, a unit of its own, never an open left open nor a touch of the set. 64
    /// files read once each in order, each open first refused with EMFILE, read as 128 touches
    /// drawn with replacement.
    #[test]
    fn a_failed_open_touches_nothing() {
        let trace = |failing: bool| {
            let mut calls = vec![];
            for i in 0..64 {
                if failing {
                    calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s{i:04}.bin\", O_RDONLY) = -1 EMFILE (Too many open files)")));
                }
                calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s{i:04}.bin\", O_RDONLY) = 3</d/s{i:04}.bin>")));
                calls.push((100, format!("read(3</d/s{i:04}.bin>, \"\"..., 4096) = 4096")));
                calls.push((100, format!("close(3</d/s{i:04}.bin>) = 0")));
            }
            doc_of_calls(&calls)
        };
        let (good, bad) = (trace(false), trace(true));
        assert_eq!(bad["sites"], good["sites"]);
        assert_eq!(bad["sites"][0]["touches"], 64);
        assert!(bad["notes"].get("opens_not_closed").is_none(), "{}", bad["notes"]);
        let t = &bad["templates"][0];
        assert_eq!((t["opens"].as_i64(), t["ops"]["open"].as_i64(), t["offsets"].clone()), (Some(64), Some(128), good["templates"][0]["offsets"].clone()), "{t}");
        assert_eq!(bad["ops"], 256);
    }

    fn open_w(path: &str, fd: u32, flags: &str) -> String {
        format!("openat(AT_FDCWD</d>, \"/d/{path}\", O_WRONLY|O_CREAT{flags}, 0644) = {fd}</d/{path}>")
    }

    /// G19 (stage B, 2026-12-17): a rewrite is a byte written again, not a path. IO500's ior-hard:
    /// four ranks write disjoint stripes of one file, each once, and read as `overwrite`. A
    /// name written again from the start is one, truncated or unlinked between or not; an
    /// append is never one.
    #[test]
    fn a_rewrite_is_a_byte_written_again() {
        // four writers of one file, interleaved, disjoint stripes
        let mut calls = vec![];
        for r in 0..4u32 {
            calls.push((100 + r, open_w("h/file", 3 + r, "")));
        }
        for seg in 0..4i64 {
            for r in 0..4u32 {
                calls.push((100 + r, format!("pwrite64({}</d/h/file>, \"x\"..., 1000, {}) = 1000", 3 + r, (seg * 4 + r as i64) * 1000)));
            }
        }
        for r in 0..4u32 {
            calls.push((100 + r, format!("close({}</d/h/file>) = 0", 3 + r)));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!(s["rewrite"], serde_json::json!({"verdict": "new_names", "rewritten_paths": 0, "writers": 4}), "{s}");

        // latest.pt saved twice over itself, truncated between: the name written again
        let mut calls = vec![];
        for _ in 0..2 {
            calls.push((100, open_w("c/latest.pt", 3, "|O_TRUNC")));
            calls.push((100, "write(3</d/c/latest.pt>, \"x\"..., 4096) = 4096".to_string()));
            calls.push((100, "close(3</d/c/latest.pt>) = 0".to_string()));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!((s["rewrite"]["verdict"].as_str(), s["rewrite"]["rewritten_paths"].as_i64()), (Some("overwrite"), Some(1)), "{s}");

        // unlinked and made again under its name
        let mut calls = vec![];
        for _ in 0..2 {
            calls.push((100, open_w("c/latest.pt", 3, "")));
            calls.push((100, "write(3</d/c/latest.pt>, \"x\"..., 4096) = 4096".to_string()));
            calls.push((100, "close(3</d/c/latest.pt>) = 0".to_string()));
            calls.push((100, "unlink(\"/d/c/latest.pt\") = 0".to_string()));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!(s["rewrite"]["verdict"], "overwrite", "{s}");

        // each save written beside it and renamed over it, the usual atomic checkpoint, under one
        // name for the new file or a name of its own each time (RC4 review)
        for one in [true, false] {
            let mut calls = vec![];
            for i in 0..4 {
                let tmp = if one { "c/ckpt.tmp".to_string() } else { format!("c/ckpt.tmp{i}") };
                calls.push((100, open_w(&tmp, 3, "|O_TRUNC")));
                calls.push((100, format!("write(3</d/{tmp}>, \"x\"..., 4096) = 4096")));
                calls.push((100, format!("fsync(3</d/{tmp}>) = 0")));
                calls.push((100, format!("close(3</d/{tmp}>) = 0")));
                calls.push((100, format!("rename(\"/d/{tmp}\", \"/d/c/ckpt\") = 0")));
            }
            let s = &bulk_sites(&calls)[0];
            let r = &s["rewrite"];
            assert_eq!((r["verdict"].as_str(), r["replaced_paths"].as_i64(), r["replaced"].as_i64()), (Some("replaced"), Some(1), Some(3)), "{s}");
            assert_eq!(s["retention"], serde_json::json!({"verdict": "keeps", "n": 1, "deleted": 3, "unsafe": 0}), "{s}");
        }

        // two opens appending to a log the trace did not make: each write after the last
        let mut calls = vec![];
        for _ in 0..2 {
            calls.push((100, "openat(AT_FDCWD</d>, \"/d/l/log\", O_WRONLY|O_APPEND) = 3</d/l/log>".to_string()));
            calls.push((100, "write(3</d/l/log>, \"x\"..., 100) = 100".to_string()));
            calls.push((100, "close(3</d/l/log>) = 0".to_string()));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!(s["rewrite"]["verdict"], "new_names", "{s}");
    }

    /// Bytes one open wrote again are no rewrite by themselves (RC9, 2026-12-31): zip and HDF5
    /// fill in a header before they close, and a Keras checkpoint of a new name each save was
    /// `output`, decided. An open that wrote half its file again or more, each byte counted once, is
    /// undecided, synced between or not: zeros and then the data, or a save in place.
    #[test]
    fn a_header_filled_in_by_its_own_open_is_no_rewrite() {
        // two files, each written by one open: `first` bytes, a sync or none, then `again` at 0, `times`
        let of = |first: u32, again: u32, times: usize, sync: bool| {
            let mut calls = vec![];
            for i in 0..2 {
                let p = format!("c/model-{i:02}.keras");
                calls.push((100, open_w(&p, 3, "|O_TRUNC")));
                calls.push((100, format!("write(3</d/{p}>, \"x\"..., {first}) = {first}")));
                for _ in 0..times {
                    if sync {
                        calls.push((100, format!("fsync(3</d/{p}>) = 0")));
                    }
                    calls.push((100, format!("pwrite64(3</d/{p}>, \"x\"..., {again}, 0) = {again}")));
                }
                calls.push((100, format!("close(3</d/{p}>) = 0")));
            }
            let s = bulk_sites(&calls)[0].clone();
            (s["rewrite"]["verdict"].as_str().unwrap().to_string(), s["rewrite"]["rewritten_paths"].as_i64().unwrap(), s["label"]["verdict"].as_str().unwrap().to_string())
        };
        let is = |v: &str, n: i64, l: &str| (v.to_string(), n, l.to_string());
        assert_eq!(of(4096, 30, 1, false), is("new_names", 0, "undecided"));
        assert_eq!(of(4096, 30, 1, true), is("new_names", 0, "undecided"), "a header filled in once the body is stable");
        assert_eq!(of(4096, 4096, 3, true), is("undecided", 0, "undecided"), "saved in place, or zeros made stable first");
        assert_eq!(of(65536, 4096, 64, true), is("new_names", 0, "undecided"), "a header of a sixteenth written again 64 times");
        assert_eq!(of(65536, 4096, 64, false), is("new_names", 0, "undecided"));
        assert_eq!(of(4096, 4096, 3, false), is("undecided", 0, "undecided"));

        // two opens of one file at once, writing the same bytes: another's, whichever closed first
        let mut calls = vec![(100, open_w("h/file", 3, "")), (101, open_w("h/file", 4, ""))];
        calls.extend([(100, 3), (101, 4)].map(|(pid, fd)| (pid, format!("pwrite64({fd}</d/h/file>, \"x\"..., 1000, 0) = 1000"))));
        calls.extend([(100, 3), (101, 4)].map(|(pid, fd)| (pid, format!("close({fd}</d/h/file>) = 0"))));
        assert_eq!(bulk_sites(&calls)[0]["rewrite"]["verdict"], "overwrite");
    }

    /// A file saved over itself holds one save (RC9, 2026-12-31): six saves of `last.pt`, then its
    /// removal, "kept 5", and the true answer, 1, was refused; without the removal, all 6.
    #[test]
    fn a_save_written_over_is_held_no_more() {
        // saves of these names in turn, those of `gone` removed at the end; the least `keep` taken
        let of = |names: &[&str], gone: &[&str], template: &str| {
            let mut calls = vec![];
            for p in names {
                calls.push((100, open_w(p, 3, "|O_TRUNC")));
                calls.push((100, format!("write(3</d/{p}>, \"x\"..., 4096) = 4096")));
                calls.push((100, format!("close(3</d/{p}>) = 0")));
                calls.extend((0..20).map(|_| (100, "stat(\"/d/other\", {}) = 0".to_string())));
            }
            calls.extend(gone.iter().map(|p| (100, format!("unlink(\"/d/{p}\") = 0"))));
            let least = (1..10).find(|k| doc_answered(&calls, &[json!({"template": template, "fact": "keep", "value": k})])["rejected"] == json!([])).unwrap();
            let s = bulk_sites(&calls)[0].clone();
            (s["saves"]["count"].as_i64().unwrap(), s["retention"]["verdict"].as_str().unwrap().to_string(), s["retention"]["n"].as_i64(), least)
        };
        assert_eq!(of(&["last.pt"; 6], &["last.pt"], "last.pt"), (6, "keeps".into(), Some(1), 1));
        assert_eq!(of(&["last.pt"; 6], &[], "last.pt"), (6, "kept".into(), None, 1));
        // three names in turn hold three; new names hold them all
        let turn = ["c0.pt", "c1.pt", "c2.pt", "c0.pt", "c1.pt", "c2.pt", "c0.pt"];
        assert_eq!(of(&turn, &[], "c{a}.pt"), (7, "kept".into(), None, 3));
        assert_eq!(of(&["c0.pt", "c1.pt", "c2.pt", "c3.pt"], &[], "c{a}.pt"), (4, "kept".into(), None, 4));
        assert_eq!(of(&["c0.pt", "c1.pt", "c2.pt", "c3.pt"], &["c0.pt"], "c{a}.pt"), (4, "keeps".into(), Some(3), 3));

        // one file grown by a save at a time, each at its end: nothing is written over
        let mut calls = vec![];
        for i in 0..4 {
            calls.push((100, open_w("all.bin", 3, "")));
            calls.push((100, format!("pwrite64(3</d/all.bin>, \"x\"..., 4096, {}) = 4096", i * 4096)));
            calls.push((100, "close(3</d/all.bin>) = 0".to_string()));
            calls.extend((0..20).map(|_| (100, "stat(\"/d/other\", {}) = 0".to_string())));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!((&s["saves"]["count"], &s["retention"]), (&json!(4), &json!({"verdict": "kept", "deleted": 0, "unsafe": 0})));
    }

    /// A restore of one file is a restore, at however many positions it is read (RC9, 2026-12-31):
    /// one process's `torch.load` was a `within` site, asked about its queries.
    #[test]
    fn a_restore_of_one_file_is_a_restore() {
        // the offsets of 4 KiB reads, in order, of `step_5.pt` before three saves beside it
        let of = |offsets: &[usize]| {
            let mut calls = vec![(100, "openat(AT_FDCWD</d>, \"/d/ck/step_5.pt\", O_RDONLY) = 3</d/ck/step_5.pt>".to_string())];
            calls.extend(offsets.iter().map(|i| (100, format!("pread64(3</d/ck/step_5.pt>, \"x\"..., 4096, {}) = 4096", 4096 * i))));
            calls.push((100, "close(3</d/ck/step_5.pt>) = 0".to_string()));
            calls.extend((0..60).map(|_| (100, "stat(\"/d/other\", {}) = 0".to_string())));
            for s in 6..9 {
                let p = format!("ck/step_{s}.pt");
                calls.push((100, open_w(&p, 3, "")));
                calls.push((100, format!("write(3</d/{p}>, \"x\"..., 40960) = 40960")));
                calls.push((100, format!("close(3</d/{p}>) = 0")));
            }
            let doc = doc_of_calls(&calls);
            let sites: Vec<Value> = doc["sites"].as_array().unwrap().iter().filter(|s| s["phase"].is_string()).cloned().collect();
            (sites.iter().map(|s| s["kind"].as_str().unwrap().to_string()).collect::<Vec<_>>(), sites, render(&doc))
        };
        for positions in [1, 10] {
            let (kinds, sites, _) = of(&(0..positions).map(|i| (i * 7) % 10).collect::<Vec<_>>());
            assert_eq!(kinds, ["restore", "bulk_write"], "{positions} positions: {sites:?}");
            assert_eq!(sites[0]["restore"], json!({"files": 1, "bytes": positions * 4096}));
            assert!(sites[1]["label"]["supports"].to_string().contains("a restore"), "{}", sites[1]["label"]);
        }
        // an index searched, then added to: a seventh of its reads come back to an offset; or 12
        // large pages of 8
        let r = &mut numbers(1);
        let (kinds, sites, _) = of(&(0..300).map(|_| r(1024)).collect::<Vec<_>>());
        assert_eq!(kinds, ["within", "bulk_write"], "{sites:?}");
        assert!(sites[0]["note"].as_str().unwrap().contains("a restore") && !sites[1]["label"]["supports"].to_string().contains("a restore"), "{sites:?}");
        // one rank's quarter of a checkpoint, a tensor's part at a time: either, and it says so
        let (kinds, sites, report) = of(&(0..100).map(|i| 4 * ((i * 7) % 100)).collect::<Vec<_>>());
        assert_eq!(kinds, ["within", "bulk_write"], "{sites:?}");
        assert!(sites[0]["note"].as_str().unwrap().contains("of a part of the file") && report.contains("of a part of the file"), "{report}");
        // whole, its zip's directory read again: `torch.load` of one tensor, 12 reads, 3 again; and a
        // DCP load, every offset in six read again, whatever its size
        for offsets in [vec![8, 7, 8, 7, 0, 1, 2, 7, 3, 4, 5, 6], (0..480).map(|i| i - i % 6 + if i % 6 == 5 { 0 } else { i % 6 }).collect()] {
            let (kinds, sites, _) = of(&offsets);
            assert_eq!(kinds, ["restore", "bulk_write"], "{sites:?}");
        }
        // most of it, in no order, a few offsets twice, as a zip's directory is
        let (kinds, sites, _) = of(&(0..100).map(|i| (i * 7) % 100).chain([99, 98, 99]).collect::<Vec<_>>());
        assert_eq!(kinds, ["restore", "bulk_write"], "{sites:?}");
    }

    /// A mapped range is not bytes read (RC9, 2026-12-31): a token file mapped at every batch for a
    /// few pages was `offsets whole`, its size `constant`, and 3.0 GiB read, unsaid.
    #[test]
    fn a_mapped_range_is_said_apart_from_what_was_read() {
        let of = |header: bool, map: bool| {
            let mut calls = vec![];
            for _ in 0..3 {
                for i in 0..4 {
                    calls.push((100, format!("openat(AT_FDCWD</d>, \"/d/s/{i:04}.bin\", O_RDONLY) = 3</d/s/{i:04}.bin>")));
                    if header || !map {
                        calls.push((100, format!("read(3</d/s/{i:04}.bin>, \"\"..., 128) = 128")));
                    }
                    if map {
                        calls.push((100, format!("mmap(NULL, 1048576, PROT_READ, MAP_SHARED, 3</d/s/{i:04}.bin>, 0) = 0x7f0000000000")));
                    }
                    calls.push((100, format!("close(3</d/s/{i:04}.bin>) = 0")));
                }
            }
            doc_of_calls(&calls)
        };
        let doc = of(false, true);
        let (t, s) = (&doc["templates"][0], &doc["sites"][0]);
        assert_eq!((&t["mapped"], &t["offsets"]), (&json!({"ranges": 12, "bytes": 12 << 20}), &json!({"mapped": 12})), "{t}");
        assert_eq!(s["size"]["verdict"], "undecided", "{}", s["size"]);
        let report = render(&doc);
        assert!(report.contains("read 12.0 MiB (request p50 1.0 MiB), 12.0 MiB of it mapped ranges, not bytes touched"), "{report}");
        let why = mapped_not_read(&doc).unwrap();
        assert!(why.contains("12 mapped range(s)") && why.contains("or only written there") && why.contains("--source ebpf"), "{why}");
        // the verdicts that no mapping touches are those of the same files read
        let read = of(false, false);
        assert_eq!((&s["selection"], &s["order"]), (&read["sites"][0]["selection"], &read["sites"][0]["order"]));
        assert_eq!((&read["sites"][0]["size"]["verdict"], &read["templates"][0]["offsets"]), (&json!("constant"), &json!({"whole": 12})));
        assert!(read["templates"][0].get("mapped").is_none() && mapped_not_read(&read).is_none());
        // a header read and the rest mapped, as numpy does
        assert_eq!(of(true, true)["sites"][0]["size"]["verdict"], "undecided");
        // the faults an eBPF capture saw are said
        let mut seen = doc.clone();
        seen["metrics"]["faults"] = json!({"faults": 30, "bytes": 122_880});
        assert!(render(&seen).contains("faults on mappings: 30, over 120.0 KiB"), "{}", render(&seen));
        assert!(mapped_not_read(&seen).unwrap().contains("30 faults over 120.0 KiB"), "{:?}", mapped_not_read(&seen));
    }

    /// G20 (stage B, 2026-12-17): the opens of a template that read at many positions are a
    /// `within` site of their own, however many, and the template's other opens keep theirs.
    /// IO500's ior-easy: each rank writes its file, reads it whole, then reads 4 KiB blocks of it
    /// in IOR's LFSR order, each once.
    #[test]
    fn opens_that_read_at_many_positions_are_a_within_site_of_their_own() {
        let sites = sites_of_calls(&set_and_within());
        let kinds: Vec<(&str, Option<&str>, i64)> = sites.iter().map(|s| (s["kind"].as_str().unwrap(), s["phase"].as_str(), s["touches"].as_i64().unwrap())).collect();
        assert_eq!(kinds, [("bulk_write", Some("write"), 4), ("set", Some("read"), 4), ("within", Some("read"), 4)], "{sites:?}");
        assert_eq!(sites[1]["size"]["verdict"], "constant", "the whole-file reads alone: {}", sites[1]["size"]);
        let w = &sites[2];
        assert_eq!((w["reads"].as_i64(), w["distinct_offsets"].as_i64(), w["reuse_share"].as_f64(), w["opens"].as_i64()), (Some(64), Some(64), Some(0.0), Some(4)), "{w}");
    }

    /// A training set of one file a sample, read whole by `torch.load`, `np.load` of an `.npz`, or
    /// `h5py`, is a set (RC11, 2027-01-01): each read at eight places or more, they were a search,
    /// with no selection, order, or passes. The reads are those of real captures, and the same
    /// bytes read in no order stay a `within` site.
    #[test]
    fn a_file_a_loader_reads_whole_is_a_sets_however_many_places_it_reads() {
        let torch = vec![(0, 4096), (0, 4096), (56610, 4096), (60684, 22), (60664, 42), (60608, 98), (60152, 554), (59986, 720), (59920, 786), (271, 4096), (0, 4096), (4096, 55808)];
        let npz = vec![(0, 4096), (70364, 22), (70344, 42), (70262, 124), (0, 4096), (4096, 4096), (8192, 61440), (69632, 754)];
        let h5 = vec![(0, 8), (0, 48), (48, 48), (96, 512), (136, 544), (1072, 328), (680, 512), (800, 512), (2048, 72192), (1400, 512), (74240, 8), (1672, 512), (74248, 72)];
        // twenty datasets, the header of each at the file's start and read before it
        let many: Vec<(i64, i64)> = (0..20).flat_map(|k| [(800 + 272 * k, 512), (8192 + 50_000 * k, 50_000)]).collect();
        // a Parquet file of ten columns in six row groups, a column at a time
        let columns: Vec<(i64, i64)> = (0..60).map(|i| ((i % 6 * 10 + i / 6) * 9000, 9000)).collect();
        let blocks: Vec<(i64, i64)> = (0..64).map(|i| ((i * 37) % 64 * 4096, 4096)).collect();
        // small records in no order, and records of eight pages
        let records: Vec<(i64, i64)> = (0..500).map(|i| ((i * 181) % 500 * 300, 300)).collect();
        let pages: Vec<(i64, i64)> = (0..512).map(|i| (((i / 8 * 37) % 64 * 8 + i % 8) * 4096, 4096)).collect();
        for (reads, kind) in [(torch, "set"), (npz, "set"), (h5, "set"), (many, "set"), (columns, "set"), (blocks, "within"), (records, "within"), (pages, "within")] {
            let mut calls = vec![];
            for step in [7, 11] {
                for i in 0..40 {
                    let p = format!("/d/s/{:04}.bin", (i * step) % 40);
                    calls.push((100, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
                    calls.extend(reads.iter().map(|(o, n)| (100, format!("pread64(3<{p}>, \"x\"..., {n}, {o}) = {n}"))));
                    calls.push((100, format!("close(3<{p}>) = 0")));
                }
            }
            let sites = sites_of_calls(&calls);
            assert_eq!((sites.len(), sites[0]["kind"].as_str(), sites[0]["touches"].as_i64()), (1, Some(kind), Some(80)), "{reads:?}: {sites:?}");
            if kind == "set" {
                assert_eq!((&sites[0]["selection"]["verdict"], &sites[0]["epochs"]), (&json!("consume"), &json!([40, 40])), "{reads:?}: {}", sites[0]);
            }
        }
    }

    /// One population's opens are the set's all or none (RC11): whole Parquet files of thirty column
    /// chunks, read on Arrow's threads in an order that differs at each open, go over their files
    /// three to seven times, and were parted at five, 42 opens a set and 18 a search. Opens in no
    /// order past doubt are a search beside them.
    #[test]
    fn opens_of_one_population_are_not_parted_by_their_order() {
        let of = |strewn: bool| {
            let r = &mut numbers(1);
            let mut calls = vec![];
            for pass in 0..2 {
                for i in 0..40i64 {
                    let p = format!("/d/s/{:04}.bin", (i * 7) % 40);
                    calls.push((100, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
                    // in order, but each up to fifteen places late
                    let mut chunks: Vec<(usize, i64)> = (0..30).map(|k| (k as usize + r(16), k)).collect();
                    chunks.sort();
                    let mut chunks: Vec<i64> = chunks.iter().map(|c| c.1).collect();
                    if strewn && pass == 1 {
                        chunks = (0..480).map(|k| k * 241 % 480).collect();
                    }
                    let n = 480 * 4096 / chunks.len() as i64;
                    calls.extend(chunks.iter().map(|c| (100, format!("pread64(3<{p}>, \"x\"..., {n}, {}) = {n}", c * n))));
                    calls.push((100, format!("close(3<{p}>) = 0")));
                }
            }
            let sites = sites_of_calls(&calls);
            sites.iter().map(|s| (s["kind"].as_str().unwrap().to_string(), s["touches"].as_i64().unwrap())).collect::<Vec<_>>()
        };
        assert_eq!(of(false), [("set".to_string(), 80)]);
        assert_eq!(of(true), [("set".to_string(), 40), ("within".to_string(), 40)]);
    }

    /// Opens of `s/{file}.bin` by one process, each of 4 KiB reads at the blocks given.
    fn opens_at(opens: &[(usize, Vec<i64>)]) -> Vec<(u32, String)> {
        let mut calls = vec![];
        for (i, blocks) in opens {
            let p = format!("/d/s/{i:04}.bin");
            calls.push((100, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
            calls.extend(blocks.iter().map(|b| (100, format!("pread64(3<{p}>, \"x\"..., 4096, {}) = 4096", b * 4096))));
            calls.push((100, format!("close(3<{p}>) = 0")));
        }
        calls
    }

    /// An answer of `a` (`fact` or `question`, its name, and its value) for `s/{a:04}.bin`, and the
    /// kind it names.
    fn given(what: &str, name: &str, v: Value, kind: Option<&str>) -> Value {
        let mut a = json!({"template": "s/{a:04}.bin", what: name, if what == "fact" { "value" } else { "answer" }: v, "by": "tester"});
        if let Some(k) = kind {
            a["kind"] = json!(k);
        }
        a
    }

    /// A training set of which each open reads some parts of its file, as some columns of a Parquet
    /// file are read, is a `within` site, and has a set's passes, verdicts, questions, and facts
    /// beside its own (RC12): its true answers were refused. Over one file nothing is new.
    #[test]
    fn a_within_site_of_several_files_has_a_sets_questions_too() {
        // three columns of twelve in four row groups, a column at a time, the files shuffled each epoch
        let columns: Vec<i64> = (0..12).map(|k| k % 4 * 12 + k / 4 * 5).collect();
        let of = |files: usize| {
            let r = &mut numbers(3);
            opens_at(&(0..2).flat_map(|_| shuffled((0..files).collect(), r)).map(|i| (i, columns.clone())).collect::<Vec<_>>())
        };
        let doc = doc_of_calls(&of(40));
        let s = &doc["sites"][0];
        assert_eq!((&s["kind"], &s["epochs"], &s["selection"]["verdict"]), (&json!("within"), &json!([40, 40]), &json!("consume")), "{s}");
        assert_eq!((&s["order"]["verdict"], &s["shares"]["verdict"], &s["size"]["verdict"]), (&json!("permuted"), &json!("one_lane"), &json!("constant")), "{s}");
        let facts = |s: &Value| s["facts"].as_array().unwrap().iter().map(|f| (f["name"].as_str().unwrap().to_string(), f["least"].as_i64())).collect::<Vec<_>>();
        assert_eq!(facts(s).iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), ["size", "requests", "candidates", "passes"]);
        assert_eq!(facts(s)[2..], [("candidates".to_string(), Some(40)), ("passes".to_string(), Some(2))]);
        assert!(s["note"].as_str().unwrap().starts_with("40 files, each opened 2 time(s), asked both as a search"), "{s}");
        let text = render(&doc);
        for line in ["; 80 opens of 40 files, passes [40, 40]", "    selection: consume", "    order: permuted", "    skew: ", "    note: 40 files, each opened 2 time(s)"] {
            assert!(text.contains(line), "{line}: {text}");
        }
        let truth = [given("fact", "candidates", json!(4000), None), given("fact", "passes", json!(10), None), given("question", "selection", json!("consume"), None), given("question", "dependency", json!("independent"), None)];
        let doc = doc_answered(&of(40), &truth);
        assert_eq!(doc["rejected"], json!([]));
        let p = &doc["sites"][0]["projection"];
        assert_eq!((&p["candidates"], &p["passes"], &p["size"]), (&json!(4000), &json!(10), &Value::Null), "{p}");
        let wrong = [given("fact", "candidates", json!(39), None), given("fact", "passes", json!(1), None), given("question", "selection", json!("choose"), None)];
        assert_eq!(doc_answered(&of(40), &wrong)["rejected"].as_array().unwrap().len(), 3);
        let one = doc_of_calls(&of(1));
        let s = &one["sites"][0];
        assert_eq!((&s["kind"], s.get("note"), s.get("selection"), s.get("epochs")), (&json!("within"), None, None, None), "{s}");
        assert_eq!(facts(s), [("size".to_string(), Some(47 * 4096)), ("requests".to_string(), None)]);
        assert_eq!(s["facts"][1]["ask"], WITHIN_REQUESTS);
    }

    /// Opens that read the same places in another order each time, as Arrow's threads make them, read
    /// the same parts: files drawn with replacement are a draw. Passes so read have no least number,
    /// since a search run twice reads so too (RC12); read in the file's order, they have one.
    #[test]
    fn the_places_an_open_reads_are_the_same_in_any_order() {
        let r = &mut numbers(5);
        let some = |r: &mut dyn FnMut(usize) -> usize| {
            let mut at: Vec<(usize, i64)> = (0..24).map(|k| (r(1000), k * 9)).collect();
            at.sort_unstable();
            at.into_iter().map(|x| x.1).collect::<Vec<i64>>()
        };
        let files: Vec<usize> = (0..2).flat_map(|_| shuffled((0..40).collect(), r)).collect();
        for forward in [false, true] {
            let passes: Vec<_> = files.iter().map(|&i| (i, if forward { (0..24).map(|k| k * 9).collect() } else { some(r) })).collect();
            let s = doc_of_calls(&opens_at(&passes))["sites"][0].clone();
            let least = if forward { json!(2) } else { json!(null) };
            assert_eq!((&s["kind"], &s["selection"]["verdict"], &s["facts"][3]["least"]), (&json!("within"), &json!("consume"), &least), "{s}");
        }
        let drawn: Vec<_> = (0..300).map(|_| (r(40), some(r))).collect();
        let doc = doc_answered(&opens_at(&drawn), &[given("fact", "passes", json!(8), None)]);
        assert_eq!(doc["rejected"], json!([]), "300 draws of 40 files are 7.5 passes, and make more greedy ones");
        let s = doc["sites"][0].clone();
        assert_eq!((&s["kind"], &s["selection"]["verdict"]), (&json!("within"), &json!("choose")), "{s}");
    }

    /// A job that validates several times an epoch, on files beside those it trains on, reads some files
    /// more often than it makes passes (RC12): the most-read file's count, and the greedy passes', refused
    /// the true number. What every file was read is shown still.
    #[test]
    fn files_read_several_times_a_pass_raise_no_least_number_of_passes() {
        // `tr` files trained on in each of 3 epochs, `va` validated after each `every` of them, which
        // the next files read by the other lane may overtake
        let job = |tr: usize, va: usize, every: usize, seed: u64| {
            let (r, mut ids) = (&mut numbers(seed), vec![]);
            for _ in 0..3 {
                for some in shuffled((0..tr).collect(), r).chunks(every) {
                    ids.extend(some);
                    ids.extend(tr..tr + va);
                }
            }
            for b in (3..ids.len() - 1).step_by(7) {
                ids.swap(b, b + 1);
            }
            ids
        };
        let whole = |i: &usize| (*i, vec!["pread64({f}, \"\"..., 4096, 0) = 4096".to_string()]);
        let passes = |n: i64| [json!({"template": "s/{a:04}.bin", "fact": "passes", "value": n})];
        for (tr, va, every) in [(40, 8, 14), (40, 8, 20), (12, 3, 4), (8, 2, 4), (200, 20, 25)] {
            for seed in 1..6 {
                let opens: Vec<_> = job(tr, va, every, seed).iter().map(whole).collect();
                let (s, rejected) = opened_for(&opens, &passes(3));
                assert_eq!(rejected, json!([]), "{tr} {va} {every} {seed}: {}", s["facts"]);
            }
        }
        // the files of a `within` site, and a number that no file's reads allow
        let columns: Vec<i64> = (0..12).map(|k| k % 4 * 12 + k / 4 * 5).collect();
        let opens: Vec<_> = job(40, 8, 14, 1).iter().map(|&i| (i, columns.clone())).collect();
        let doc = doc_answered(&opens_at(&opens), &[given("fact", "passes", json!(3), None)]);
        assert_eq!((&doc["sites"][0]["kind"], &doc["rejected"]), (&json!("within"), &json!([])));
        let (s, rejected) = opened_for(&job(40, 8, 14, 1).iter().map(whole).collect::<Vec<_>>(), &passes(2));
        assert_eq!(rejected[0]["why"], "the trace shows 3 full passes over the set; 2 is fewer", "{}", s["facts"]);

        // one file read twice more, as by a look at its shape before each of two runs
        let r = &mut numbers(2);
        let mut ids: Vec<usize> = vec![0, 0];
        ids.extend((0..4).flat_map(|_| shuffled((0..40).collect(), r)));
        let (s, rejected) = opened_for(&ids.iter().map(whole).collect::<Vec<_>>(), &passes(4));
        assert_eq!((&rejected, &s["facts"][1]["least"]), (&json!([]), &json!(4)));
    }

    /// Files of one to six row groups, of which three columns are read, lie on both sides of eight
    /// reads (RC12): each site's passes are its files', no true answer is refused, and the note says
    /// that the other files are beside it.
    #[test]
    fn a_data_set_parted_by_its_files_reads_says_so() {
        let r = &mut numbers(11);
        let opens: Vec<_> = (0..2).flat_map(|_| shuffled((0..42).collect(), r)).map(|i| (i, (0..3 * (1 + i as i64 % 6)).map(|k| k * 20 + 7).collect())).collect();
        let truth = [None, Some("within")].map(|k| [given("fact", "candidates", json!(42), k), given("fact", "passes", json!(2), k), given("question", "selection", json!("consume"), k)]).concat();
        let doc = doc_answered(&opens_at(&opens), &truth);
        assert_eq!(doc["rejected"], json!([]));
        let sites: Vec<(&Value, &Value)> = doc["sites"].as_array().unwrap().iter().map(|s| (&s["kind"], &s["epochs"])).collect();
        assert!(sites.contains(&(&json!("set"), &json!([14, 14]))) && sites.contains(&(&json!("within"), &json!([28, 28]))), "{sites:?}");
        let w = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "within").unwrap();
        assert!(w["note"].as_str().unwrap().contains("; 14 other file(s) of the template are the set beside it"), "{w}");
    }

    /// The same queries run twice over three shards, by two processes (a DiskANN index in parts): each
    /// shard is read alike at both, and that is a search again, not a pass (RC12).
    #[test]
    fn the_same_search_run_twice_shows_no_least_number_of_passes() {
        let r = &mut numbers(3);
        let walks: Vec<Vec<i64>> = (0..3).map(|_| (0..200).map(|_| r(4000) as i64).collect()).collect();
        let opens: Vec<_> = [0, 1, 2, 2, 0, 1].iter().map(|&i| (i, walks[i].clone())).collect();
        let doc = doc_answered(&opens_at(&opens), &[given("fact", "passes", json!(1), None)]);
        assert_eq!((&doc["sites"][0]["kind"], &doc["rejected"]), (&json!("within"), &json!([])), "{}", doc["sites"][0]);
    }

    /// A search over several shards keeps its answers, and none of a set's that is true of it is
    /// refused (RC12): one that goes through every shard at each query shows passes, and its
    /// benchmark may run fewer queries than the trace; one that takes a shard at random is no pass.
    #[test]
    fn a_search_over_several_shards_is_refused_no_true_answer() {
        let mut passes = 0;
        for shards in [2, 4, 8] {
            for seed in 0..20 {
                let r = &mut numbers(seed);
                let query = |i: usize, r: &mut dyn FnMut(usize) -> usize| (i, (0..12).map(|_| r(5000) as i64).collect::<Vec<i64>>());
                let every: Vec<_> = (0..30 * shards).map(|k| query(k % shards, r)).collect();
                let doc = doc_answered(&opens_at(&every), &[given("fact", "passes", json!(3), None), given("fact", "requests", json!(3), None), given("question", "selection", json!("consume"), None)]);
                assert_eq!((&doc["sites"][0]["kind"], &doc["rejected"]), (&json!("within"), &json!([])), "{shards}");
                let random: Vec<_> = (0..60).map(|_| { let i = r(shards); query(i, r) }).collect();
                let doc = doc_answered(&opens_at(&random), &[given("fact", "passes", json!(1), None), given("fact", "candidates", json!(shards), None)]);
                assert_eq!(doc["rejected"], json!([]), "{shards}");
                // one trace in twenty may refute a draw that was one, of whatever it is a draw
                let s = doc["sites"][0]["selection"].clone();
                assert!(s["verdict"] != "choose", "the shards' parts are not drawn again: {s}");
                passes += u32::from(s["verdict"] == "consume");
            }
        }
        assert!(passes <= 6, "{passes} of 60 draws called passes");
    }

    /// One phase may hold a set and a `within` site that have one question (RC12): an open item, an
    /// assertion, and an answer say which by `kind`, and an answer that names none is the set's, as
    /// it was before.
    #[test]
    fn an_answer_of_a_phase_of_two_sites_names_its_kind() {
        let calls = set_and_within();
        let give = |v: Value, kind: Option<&str>| {
            let mut a = v;
            a["template"] = json!("e/f.{a}");
            if let Some(k) = kind {
                a["kind"] = json!(k);
            }
            a
        };
        let doc = doc_of_calls(&calls);
        let items = |doc: &Value, q: &str| doc["open"].as_array().unwrap().iter().filter(|it| it["question"] == q).map(|it| it.get("kind").cloned()).collect::<Vec<_>>();
        assert_eq!(items(&doc, "selection"), [Some(json!("set")), Some(json!("within"))]);
        assert_eq!(items(&doc, "dependency"), [None]);
        assert!(render(&doc).contains("site 0/read (within) selection: "), "{}", render(&doc));
        let (select, pass) = (json!({"question": "selection", "answer": "consume"}), json!({"fact": "passes", "value": 5}));
        for (kind, told) in [(None, "set"), (Some("set"), "set"), (Some("within"), "within")] {
            let doc = doc_answered(&calls, &[give(select.clone(), kind), give(pass.clone(), kind)]);
            assert_eq!(doc["rejected"], json!([]), "{kind:?}");
            for s in doc["sites"].as_array().unwrap().iter().filter(|s| s["phase"] == "read") {
                let mine = s["kind"] == told;
                assert_eq!((s["selection"].get("asserted").is_some(), s["projection"]["passes"] == 5), (mine, mine), "{kind:?}: {s}");
            }
            // `passes` is the bulk write's too where no phase is named, as before
            let kinds: Vec<&Value> = doc["asserted"].as_array().unwrap().iter().filter(|a| a["phase"] == "read").map(|a| &a["kind"]).collect();
            assert_eq!(kinds, [told, told], "{}", doc["asserted"]);
            assert_eq!(items(&doc, "selection").len(), 1);
        }
        let both = doc_answered(&calls, &[give(select.clone(), Some("set")), give(select.clone(), Some("within"))]);
        assert_eq!((both["asserted"].as_array().unwrap().len(), items(&both, "selection").len()), (2, 0));
        let bad = doc_answered(&calls, &[give(json!({"question": "selection", "answer": "consume", "phase": "read"}), Some("keyed")), give(json!({"question": "order", "answer": "permuted"}), Some("no"))]);
        let why: Vec<&Value> = bad["rejected"].as_array().unwrap().iter().map(|r| &r["why"]).collect();
        assert_eq!(why, ["no such kind here: set, within", "no such kind here: bulk_write, set, within"]);
    }

    /// An answer that names neither phase nor kind is what it was where a template's reads are a
    /// `within` site of several files: its bulk write's (RC12).
    #[test]
    fn an_answer_of_before_is_the_bulk_writes_alone() {
        let calls: Vec<_> = set_and_within().into_iter().enumerate().filter(|(i, _)| !(12..24).contains(i)).map(|(_, c)| c).collect();
        let doc = doc_answered(&calls, &[json!({"template": "e/f.{a}", "fact": "passes", "value": 7})]);
        let sites: Vec<(&str, &Value)> = doc["sites"].as_array().unwrap().iter().map(|s| (s["kind"].as_str().unwrap(), &s["projection"]["passes"])).collect();
        assert_eq!(sites, [("bulk_write", &json!(7)), ("within", &json!(1))], "{}", doc["sites"]);
        assert_eq!(doc["asserted"].as_array().unwrap().len(), 1);
    }

    /// Files of which a few opens alone read all they span are a search's still: one population is
    /// not parted by the reads' chance (RC11). And a pass over the files' headers is no pass of the
    /// set's that reads them whole.
    #[test]
    fn a_few_opens_that_read_their_files_whole_make_no_set() {
        let of = |reads: &dyn Fn(usize, usize) -> Vec<i64>| {
            let mut calls = vec![];
            for pass in 0..3 {
                for i in 0..40 {
                    let p = format!("/d/s/{:04}.bin", (i * 7) % 40);
                    calls.push((100, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
                    calls.extend(reads(pass, i).iter().map(|o| (100, format!("pread64(3<{p}>, \"x\"..., 4096, {}) = 4096", o * 4096))));
                    calls.push((100, format!("close(3<{p}>) = 0")));
                }
            }
            sites_of_calls(&calls).iter().map(|s| (s["kind"].as_str().unwrap().to_string(), s["touches"].as_i64().unwrap())).collect::<Vec<_>>()
        };
        // three columns of sixty-four, in files where two of the forty hold no more
        let sites = of(&|_, i| (0..12).map(|k| if i < 2 { (k + 1) % 12 } else { k * 5 + k % 2 }).collect());
        assert_eq!(sites, [("within".to_string(), 120)]);
        let sites = of(&|pass, _| (0..if pass == 0 { 9 } else { 40 }).map(|k| k * 2 % if pass == 0 { 9 } else { 41 }).collect());
        assert_eq!(sites, [("within".to_string(), 40), ("set".to_string(), 80)]);
    }

    /// One sample an open from a few files, as `h5py.File` opened for each item: an open that read a
    /// sample near its file's beginning read all it spans, and no whole file (RC11).
    #[test]
    fn an_open_that_reads_a_files_beginning_did_not_read_it_whole() {
        let mut calls = vec![];
        let r = &mut numbers(1);
        for _ in 0..400 {
            let (p, k) = (format!("/d/s/{:04}.h5", r(4)), r(100) as i64);
            calls.push((100, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
            let header = [(0, 8), (0, 48), (48, 48), (96, 512), (136, 544), (1072, 328), (680, 512), (800, 512)];
            calls.extend(header.iter().chain(&[(2048 + 3000 * k, 3000)]).map(|(o, n)| (100, format!("pread64(3<{p}>, \"x\"..., {n}, {o}) = {n}"))));
            calls.push((100, format!("close(3<{p}>) = 0")));
        }
        let sites = sites_of_calls(&calls);
        assert_eq!((sites.len(), sites[0]["kind"].as_str(), sites[0]["touches"].as_i64()), (1, Some("within"), Some(400)), "{sites:?}");
    }

    /// One phase of one template may hold two sites since G20 (a set and a `within`): an answer
    /// reaches the site that has its question, and an open item is the site's that asks it
    /// (found 2026-12-17 by the IO500 record: its `dependency` for ior-easy's rnd4K reads was
    /// refused as "the trace decided : null", looked for on the set).
    #[test]
    fn an_answer_reaches_the_site_of_its_question_when_a_phase_holds_two() {
        let calls = set_and_within();
        let (mut text, mut t) = (String::new(), 1_700_000_000.0f64);
        for (pid, c) in &calls {
            text += &format!("{pid} {t:.6} {c} <0.000010>\n");
            t += 0.001;
        }
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        let o = Opts { epochs: 1, candidates: None, paths: false };
        let before = an.document(&o, &[], None, None, &Value::Null);
        let asks = |doc: &Value| doc["open"].as_array().unwrap().iter().map(|it| it["question"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert!(asks(&before).contains(&"dependency".to_string()), "{}", before["open"]);
        let answers = [json!({"template": "e/f.{a}", "question": "dependency", "answer": "independent", "by": "tester"})];
        let doc = an.document(&o, &answers, None, None, &Value::Null);
        assert_eq!(doc["rejected"], json!([]));
        assert_eq!(doc["sites"][2]["dependency"]["asserted"]["answer"], "independent", "{}", doc["sites"][2]);
        assert!(doc["sites"][1].get("dependency").is_none());
        assert!(!asks(&doc).contains(&"dependency".to_string()), "{}", doc["open"]);
    }

    /// A file each of four ranks writes, reads whole once, then reads at 16 positions.
    fn set_and_within() -> Vec<(u32, String)> {
        let mut calls = vec![];
        let f = |r: u32| format!("e/f.{r}");
        for r in 0..4u32 {
            calls.push((100 + r, open_w(&f(r), 3, "")));
            calls.push((100 + r, format!("write(3</d/{}>, \"x\"..., 65536) = 65536", f(r))));
            calls.push((100 + r, format!("close(3</d/{}>) = 0", f(r))));
        }
        for r in 0..4u32 {
            calls.push((100 + r, format!("openat(AT_FDCWD</d>, \"/d/{}\", O_RDONLY) = 3</d/{}>", f(r), f(r))));
            calls.push((100 + r, format!("read(3</d/{}>, \"x\"..., 65536) = 65536", f(r))));
            calls.push((100 + r, format!("close(3</d/{}>) = 0", f(r))));
        }
        for r in 0..4u32 {
            calls.push((100 + r, format!("openat(AT_FDCWD</d>, \"/d/{}\", O_RDONLY) = 3</d/{}>", f(r), f(r))));
            for i in 0..16u64 {
                let block = (i * 7 + r as u64) % 16; // a permutation of the 16 blocks
                calls.push((100 + r, format!("pread64(3</d/{}>, \"x\"..., 4096, {}) = 4096", f(r), block * 4096)));
            }
            calls.push((100 + r, format!("close(3</d/{}>) = 0", f(r))));
        }
        calls
    }

    /// An `lseek` to 0 is exported without its `ret`, a 0 left out as every call's is; the
    /// position is 0 then, not where the last read left it (found on IO500's rnd4K, 2026-12-17:
    /// one block a rank read "twice", the read after the seek to block 0 put after the one before).
    #[test]
    fn a_seek_to_zero_moves_the_position_to_zero() {
        let mut calls = vec![(100, "openat(AT_FDCWD</d>, \"/d/f\", O_RDONLY) = 3</d/f>".to_string())];
        for b in [3u64, 0, 5, 1, 7, 2, 6, 4] {
            calls.push((100, format!("lseek(3</d/f>, {}, SEEK_SET) = {}", b * 4096, b * 4096)));
            calls.push((100, "read(3</d/f>, \"x\"..., 4096) = 4096".to_string()));
        }
        calls.push((100, "close(3</d/f>) = 0".to_string()));
        let s = &sites_of_calls(&calls)[0];
        assert_eq!((s["kind"].as_str(), s["reads"].as_i64(), s["distinct_offsets"].as_i64()), (Some("within"), Some(8), Some(8)), "{s}");
    }

    /// G21 (stage B, 2026-12-17): a template that moves no data is a `metadata` site: its items'
    /// life, the items a lane made, how long an item lived, and one fact, how many items at scale;
    /// no question of a sample set's. IO500's mdtest-easy: each rank creates its files, then
    /// every rank stats them all, then each removes its own.
    #[test]
    fn a_template_that_moves_no_data_is_a_metadata_site() {
        let f = |r: u32, i: u32| format!("m/file.{r}.{i}");
        let mut calls = vec![];
        for r in 0..4u32 {
            for i in 0..3 {
                calls.push((100 + r, format!("openat(AT_FDCWD</d>, \"/d/{}\", O_WRONLY|O_CREAT, 0644) = 3</d/{}>", f(r, i), f(r, i))));
                calls.push((100 + r, format!("close(3</d/{}>) = 0", f(r, i))));
            }
        }
        for r in 0..4u32 {
            for o in 0..4u32 {
                for i in 0..3 {
                    calls.push((100 + r, format!("newfstatat(AT_FDCWD</d>, \"/d/{}\", {{st_mode=S_IFREG|0644, st_size=0}}, 0) = 0", f(o, i))));
                }
            }
        }
        for r in 0..4u32 {
            for i in 0..3 {
                calls.push((100 + r, format!("unlink(\"/d/{}\") = 0", f(r, i))));
            }
        }
        let sites = sites_of_calls(&calls);
        assert_eq!(sites.len(), 1, "{sites:?}");
        let s = &sites[0];
        assert_eq!((s["kind"].as_str(), s["items"].as_i64()), (Some("metadata"), Some(12)), "{s}");
        assert_eq!((s["life"]["verdict"].as_str(), s["life"]["phases"].as_str()), (Some("open > stat > unlink"), Some("open then stat then unlink")), "{}", s["life"]);
        assert_eq!(s["life"]["stages"].as_array().unwrap().iter().map(|g| g["count"].as_i64().unwrap()).collect::<Vec<_>>(), [12, 48, 12]);
        assert_eq!(s["items_a_lane"], serde_json::json!([3, 3, 3, 3]));
        assert_eq!((s["lifetime"]["removed"].as_i64(), s["lifetime"]["ns"]["n"].as_i64()), (Some(12), Some(12)), "{}", s["lifetime"]);
        assert_eq!(s["facts"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap()).collect::<Vec<_>>(), ["items"]);

        // the lanes' interleaving is the run's: one lane stats its files while another still
        // creates, and each lane's life is the same
        let mut calls = vec![];
        for r in 0..2u32 {
            for i in 0..3 {
                calls.push((100 + r, format!("openat(AT_FDCWD</d>, \"/d/{}\", O_WRONLY|O_CREAT, 0644) = 3</d/{}>", f(r, i), f(r, i))));
                calls.push((100 + r, format!("close(3</d/{}>) = 0", f(r, i))));
            }
            for i in 0..3 {
                calls.push((100 + r, format!("newfstatat(AT_FDCWD</d>, \"/d/{}\", {{st_mode=S_IFREG|0644, st_size=0}}, 0) = 0", f(r, i))));
            }
        }
        let s = &sites_of_calls(&calls)[0];
        assert_eq!((s["life"]["verdict"].as_str(), s["life"]["lives"].as_i64(), s["life"]["phases"].as_str()), (Some("open > stat"), Some(1), Some("open with stat")), "{}", s["life"]);
    }

    #[test]
    fn written_ranges_join_and_say_a_byte_written_again() {
        let mut w = Written::default();
        assert_eq!(w.add(10, 20), 0);
        assert_eq!(w.add(30, 40), 0);
        assert_eq!(w.add(20, 30), 0, "touching ranges join, no byte again");
        assert_eq!(w.0.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), [(10, 40)]);
        assert_eq!(w.add(39, 41), 1, "one byte again");
        assert_eq!(w.add(0, 10), 0);
        assert_eq!(w.add(5, 6), 1);
        w.add(50, 60);
        assert_eq!(w.add(35, 55), 11, "of two ranges");
        w.0 = BTreeMap::from([(0, 41)]);
        assert_eq!(w.0.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), [(0, 41)]);
    }

    /// Past `MAX_WRITTEN_RANGES` a path's rewrites are judged by its opens, and said.
    #[test]
    fn a_path_too_scattered_to_keep_is_judged_by_its_opens() {
        let mut calls = vec![];
        for o in 0..2 {
            calls.push((100, open_w("s/f", 3, "")));
            for i in 0..(MAX_WRITTEN_RANGES as i64 / 2 + 1) {
                calls.push((100, format!("pwrite64(3</d/s/f>, \"x\"..., 1, {}) = 1", (2 * i + o) * 2)));
            }
            calls.push((100, "close(3</d/s/f>) = 0".to_string()));
        }
        let s = &bulk_sites(&calls)[0];
        assert_eq!((s["rewrite"]["verdict"].as_str(), s["rewrite"]["writers"].as_i64()), (Some("overwrite"), Some(2)), "{}", s["rewrite"]);
    }

    #[test]
    fn paths_sort_by_their_fields() {
        use std::cmp::Ordering::*;
        assert_eq!(natural_cmp("s/f.9", "s/f.10"), Less);
        assert_eq!(natural_cmp("s/f.010", "s/f.9"), Greater);
        assert_eq!(natural_cmp("s/f.10", "s/f.010"), Less);
        assert_eq!(natural_cmp("t1/f.2", "t0/f.30"), Greater);
        assert_eq!(natural_cmp("s/f.3", "s/f.3"), Equal);
        // a hex key is text: no number is read out of it
        assert_eq!(natural_cmp("kv/3f2a9c0e1b7d4e6f8a9b0c1d2e3f4a5b.pt", "kv/0000111122223333444455556666777a.pt"), Greater);
        assert_eq!(natural_cmp("a/x", "b/1"), Less);
    }

    #[test]
    fn a_path_splits_into_its_template_and_fields() {
        let (k, f) = split("train/00012/sample_000000345.npz");
        assert_eq!(k, "train/\0/sample_\0.npz");
        assert_eq!(f, vec![(false, "00012"), (false, "000000345")]);
        let (k, f) = split("kv/0123456789abcdef0123/x7");
        assert_eq!(k, "kv/\0/x\0");
        assert_eq!(f, vec![(true, "0123456789abcdef0123"), (false, "7")]);
        // sixteen digits and no letter is a number; a short hex run is a literal around its digits
        assert_eq!(split("1234567890123456").1, vec![(false, "1234567890123456")]);
        assert_eq!(split("ab12cd").0, "ab\0cd");
        assert_eq!(split("plain").1, vec![]);
    }

    /// A dashed UUID is one hex field, in either case, and so is a run of 16 or more uppercase
    /// hex digits (RC2, 2026-12-29): split at its digits, each name was a template of its own,
    /// its letters in the document, and no site. A word of both cases is no field.
    #[test]
    fn a_uuid_is_one_hex_field_and_uppercase_hex_is_hex() {
        let u = "3f2a9c0e-1b7d-4e6f-8a9b-0c1d2e3f4a5b";
        let up = u.to_uppercase();
        for id in [u, up.as_str(), "12345678-1234-1234-1234-123456789012"] {
            assert_eq!(split(&format!("d/{id}.bin")), ("d/\0.bin".to_string(), vec![(true, id)]));
            assert_eq!(split(&format!("ckpt_{id}_7")), ("ckpt_\0_\0".to_string(), vec![(true, id), (false, "7")]));
        }
        let hash = "0123456789ABCDEF0123";
        assert_eq!(split(&format!("kv/{hash}.pt")), ("kv/\0.pt".to_string(), vec![(true, hash)]));
        // what is not one keeps its letters, a number in it a field as ever: a group too long or
        // too short, 15 digits, a run of both cases
        for (p, key) in [
            ("a3f2a9c0e-1b7d-4e6f-8a9b-0c1d2e3f4a5b", "a\0f\0a\0c\0e-\0b\0d-\0e\0f-\0a\0b-\0c\0d\0e\0f\0a\0b"),
            ("3f2a9c0e-1b7d-4e6f-8a9b", "\0f\0a\0c\0e-\0b\0d-\0e\0f-\0a\0b"),
            ("ABCDEFABCDEFABC", "ABCDEFABCDEFABC"),
            ("DEADBEEFDEADBEEFdeadbeef", "DEADBEEFDEADBEEFdeadbeef"),
            ("FeedFaceDeadBeefFeedFace", "FeedFaceDeadBeefFeedFace"),
            ("New-Data-Set-Copy-abc", "New-Data-Set-Copy-abc"),
        ] {
            assert_eq!(split(p).0, key, "{p}");
        }
        // two hundred such names are one template and one site
        for upper in [false, true] {
            let mut reads = vec![];
            for i in 0..200u64 {
                let x = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let id = format!("{:08x}-{:04x}-4{:03x}-a{:03x}-{:012x}", x >> 32, (x >> 16) & 0xffff, x & 0xfff, (x >> 40) & 0xfff, x.rotate_left(21) >> 16);
                reads.push((100, format!("{}.bin", if upper { id.to_uppercase() } else { id })));
            }
            let s = first_set(&reads);
            assert_eq!((s["touches"].as_i64(), s["distinct"].as_i64()), (Some(200), Some(200)), "{s}");
        }
    }

    /// RC4: a file written under a random temporary name (Python's `tempfile`: `tmp` and eight of
    /// `[a-z0-9_]`) and renamed made a template a file, 34 KB of memory and 1.8 KB of document
    /// each, and no site, as a UUID did. A name of that shape the trace has once is its own.
    #[test]
    fn a_temporary_name_is_one_field_once_a_second_is_seen() {
        const A: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
        let mut x = 7u64;
        let mut random = || {
            let c = |_| {
                x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                A[(x >> 33) as usize % A.len()] as char
            };
            (0..8).map(c).collect::<String>()
        };
        let mut calls = vec![];
        for i in 0..200 {
            let (tmp, to) = (format!("out/tmp{}.incomplete", random()), format!("out/part-{i:05}.arrow"));
            calls.push((1, format!("openat(AT_FDCWD</d>, \"/d/{tmp}\", O_RDWR|O_CREAT|O_EXCL, 0600) = 3</d/{tmp}>")));
            calls.push((1, format!("write(3</d/{tmp}>, \"\"..., 4096) = 4096")));
            calls.push((1, format!("close(3</d/{tmp}>) = 0")));
            calls.push((1, format!("rename(\"/d/{tmp}\", \"/d/{to}\") = 0")));
        }
        // names of the shape that the job wrote down: one of each, whatever is under it
        for p in ["tmpdownload/a.bin", "tmpdownload/b.bin", "tmp_shard_7/x.bin", "tmpdownloads/a.bin"] {
            calls.push((1, format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = 3</d/{p}>")));
            calls.push((1, format!("close(3</d/{p}>) = 0")));
        }
        let d = doc_of_calls(&calls);
        let t: Vec<(&str, i64)> = d["templates"].as_array().unwrap().iter().map(|t| (t["template"].as_str().unwrap(), t["paths"].as_i64().unwrap())).collect();
        assert_eq!(&t[..t.len().min(6)], &[
            ("out/tmp{a:s8}.incomplete", 200),
            ("out/part-{a:05}.arrow", 200),
            ("tmpdownload/a.bin", 1),
            ("tmpdownload/b.bin", 1),
            ("tmp_shard_{a}/x.bin", 1),
            ("tmpdownloads/a.bin", 1),
        ], "{} templates", t.len());
        assert_eq!(t.len(), 6);
        let f = &d["templates"][0]["fields"][0];
        assert_eq!((f["kind"].as_str(), f["width"].as_i64(), f["values"].as_i64()), (Some("text"), Some(8), Some(200)), "{f}");
    }

    /// RC7: the temporary names of Rust's `tempfile` (`.tmp` and six letters or digits), under
    /// which safetensors writes a file before its rename, made a template a file and no save, so
    /// two runs of one program were judged unlike. A name is a word until a second shows it is not.
    #[test]
    fn a_rust_temporary_name_is_one_field_once_a_second_is_seen() {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        let mut x = 11u64;
        let mut random = || {
            let c = |_| {
                x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                A[(x >> 33) as usize % A.len()] as char
            };
            (0..6).map(c).collect::<String>()
        };
        let mut calls = vec![];
        for i in 0..40 {
            let (tmp, to) = (format!("m/.tmp{}", random()), format!("m/step-{i:03}.safetensors"));
            calls.push((1, format!("openat(AT_FDCWD</d>, \"/d/{tmp}\", O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC, 0600) = 3</d/{tmp}>")));
            calls.push((1, format!("write(3</d/{tmp}>, \"\"..., 4096) = 4096")));
            calls.push((1, format!("close(3</d/{tmp}>) = 0")));
            calls.push((1, format!("rename(\"/d/{tmp}\", \"/d/{to}\") = 0")));
        }
        let d = doc_of_calls(&calls);
        let t: Vec<(&str, i64)> = d["templates"].as_array().unwrap().iter().map(|t| (t["template"].as_str().unwrap(), t["paths"].as_i64().unwrap())).collect();
        assert_eq!(t, [("m/.tmp{a:s6}", 40), ("m/step-{a:03}.safetensors", 40)]);
        assert_eq!(d["sites"].as_array().unwrap().iter().filter(|s| s["kind"] == "bulk_write").count(), 1, "{}", d["sites"]);

        for (names, want) in [
            (".tmpfile .tmpfiles .tmp .tmp1 .tmpaB3xYz.bin .tmpqR7tUv.bin", ".tmp{a}=1 .tmpaB{a}xYz.bin=1 .tmpfile=1 .tmpfiles=1 .tmp=1 .tmpqR{a}tUv.bin=1"),
            // two of the length, both words; a name of the shape beside them
            (".tmpfolder/a .tmpbackup/a .tmpfolder/a", ".tmpbackup/a=1 .tmpfolder/a=1"),
            (".tmpImages/a .tmpModels/a", ".tmpImages/a=1 .tmpModels/a=1"),
            (".tmpfolder/a .tmpaB3xYz/a .tmpQrStUv/a", ".tmp{a:s6}/a=3"),
            // only digits: a number, as any run of them
            (".tmp123456 .tmp234567", ".tmp{a:06}=2"),
            (".tmpaB3xYz/tmpk3j9x_2a .tmpQ8StUv/tmpq8w7e6r5", ".tmp{a:s6}/tmp{b:s8}=2"),
        ] {
            let names: Vec<String> = names.split(' ').map(String::from).collect();
            let mut got: Vec<String> = templates_of(&names).into_iter().map(|(t, p)| format!("{t}={}", p.len())).collect();
            let mut want: Vec<String> = want.split(' ').map(String::from).collect();
            (got.sort(), want.sort());
            assert_eq!(got, want, "{names:?}");
        }
    }

    /// `n` hex digits, another run of them each call.
    fn hex(x: &mut u64, n: usize) -> String {
        (0..n).map(|_| {
            *x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            char::from_digit((*x >> 33) as u32 % 16, 16).unwrap()
        }).collect()
    }

    /// RC7: files spread over directories by the first digits of their hash (`3f/3f9a...`, git's
    /// `3f/9a...`) made a template and a site a directory's name, digits and letters apart, so a
    /// store of 400 keys had 44 sites and two runs of one program were judged unlike.
    #[test]
    fn a_directory_of_a_hashs_first_digits_is_a_field() {
        let mut x = 5u64;
        let mut keys = |n: usize| (0..60).map(|_| hex(&mut x, n)).collect::<Vec<_>>();
        let k = keys(64);
        let sha1 = keys(40);
        let of = |f: &dyn Fn(&str) -> String, k: &[String]| k.iter().map(|h| f(h)).collect::<Vec<_>>();
        let git: Vec<String> = of(&|h| format!("o/{}/{}", &h[..2], &h[2..]), &sha1).into_iter().chain(["o/pack/pack-1.idx".into(), "o/info/packs".into()]).collect();
        let plain = of(&|h| format!("{}/{h}.kv", &h[..2]), &k);
        let mut made: Vec<String> = of(&|h| h[..2].to_string(), &k);
        made.extend(plain.clone());
        // written under a name without the hash, then renamed (opened, here) by it
        let tmp: Vec<String> = k.iter().enumerate().flat_map(|(i, h)| [format!("{}/w-{i}.part", &h[..2]), format!("{}/kv_{h}", &h[..2])]).collect();
        let locale = |l: &str| of(&|h| format!("{l}/{h}"), &k);
        // a hash in 256 begins with its directory's letters by chance
        let words: Vec<String> = ["be", "ad", "cafe"].iter().flat_map(|l| locale(l).into_iter().chain([format!("{l}/{l}{}", "0123456789abcdef0123"), format!("{l}/notes.txt")])).collect();
        let (mut y, mut z) = (7u64, 9u64);
        let mut uuid = || [8, 4, 4, 4, 12].map(|n| hex(&mut z, n)).join("-");
        let shards: Vec<String> = (0..300).map(|i| format!("train/{:04}/{}.jpg", i % 50, uuid())).collect();
        let dated = |name: &mut dyn FnMut() -> String| (0..280).map(|i| format!("2026/{:02}/{:02}/{}", 11 + i % 2, 1 + i % 28, name())).collect::<Vec<_>>();
        for (what, names, want) in [
            ("the hash whole", plain.clone(), vec!["{a:x2}/{b:x64}.kv"]),
            ("its directories made first", made, vec!["{a:x2}", "{a:x2}/{b:x64}.kv"]),
            ("the rest of it", git, vec!["o/info/packs", "o/pack/pack-{a}.idx", "o/{a:x2}/{b:x38}"]),
            ("two levels", of(&|h| format!("s/{}/{}/{h}/data", &h[..2], &h[2..4]), &k), vec!["s/{a:x2}/{b:x2}/{c:x64}/data"]),
            ("uppercase", of(&|h| format!("{0}/{1}", &h[..3], h).to_uppercase(), &k), vec!["{a:x3}/{b:x64}"]),
            ("other files beside them", tmp, vec!["{a:x2}/kv_{b:x64}", "{a:x2}/w-{b}.part"]),
            ("words", words, vec!["ad/notes.txt", "ad/{a:x}", "be/notes.txt", "be/{a:x}", "cafe/notes.txt", "cafe/{a:x}"]),
            ("one directory", locale(&"ab"[..]).iter().take(3).map(|p| p.replacen("ab/", "ab/ab", 1)).collect(), vec!["ab/{a:x66}"]),
            // numbered and dated directories, whatever the length of the names below them
            ("shards of UUIDs", shards.clone(), vec!["train/{a:04}/{b:x36}.jpg"]),
            ("shards of UUIDs, unpadded", (0..2000).map(|i| format!("train/{i}/{}.jpg", uuid())).collect(), vec!["train/{a}/{b:x36}.jpg"]),
            ("days of MD5s", dated(&mut || hex(&mut y, 32)), vec!["{a:04}/{b:02}/{c:02}/{d:x32}"]),
            ("days of ObjectIds", dated(&mut || hex(&mut y, 24)), vec!["{a:04}/{b:02}/{c:02}/{d:x24}"]),
            ("days of UUIDs", dated(&mut || uuid()).iter().map(|p| p[5..].to_string()).collect(), vec!["{a:02}/{b:02}/{c:x36}"]),
            ("shards of 38 digits", (0..50).map(|i| format!("{i:02}/{}", &sha1[i][2..])).collect(), vec!["{a:02}/{b:x38}"]),
            ("numbers", (0..40).map(|i| format!("{i:02}/{:020}", i * 7)).collect(), vec!["{a:02}/{b:020}"]),
        ] {
            // in this order and the other
            for names in [names.clone(), names.into_iter().rev().collect()] {
                let mut got: Vec<String> = templates_of(&names).into_iter().map(|(t, _)| t).collect();
                got.sort();
                assert_eq!(got, want, "{what}");
            }
        }
        // one shard's readers against fifty's
        let reads = |names: &[String]| doc_of_calls(&names.iter().flat_map(|p| [(1, format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = 3</d/{p}>")), (1, format!("close(3</d/{p}>) = 0"))]).collect::<Vec<_>>());
        let one: Vec<String> = shards.iter().filter(|p| p.starts_with("train/0007/")).cloned().collect();
        assert_eq!(reads(&one)["templates"][0]["template"], reads(&shards)["templates"][0]["template"]);
        // one site; and of the exported file as of the strace
        let calls: Vec<(u32, String)> = plain.iter().chain(&plain).flat_map(|p| [(1, format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = 3</d/{p}>")), (1, format!("read(3</d/{p}>, \"\"..., 4096) = 4096")), (1, format!("close(3</d/{p}>) = 0"))]).collect();
        let d = doc_of_calls(&calls);
        let sites = d["sites"].as_array().unwrap();
        assert_eq!((sites.len(), sites[0]["kind"].as_str(), sites[0]["distinct"].as_i64(), sites[0]["touches"].as_i64()), (1, Some("set"), Some(60), Some(120)), "{}", d["sites"]);
        let text = "{\"aeiou_trace\":1,\"source\":\"strace\",\"root\":\"/d\"}\n".to_string() + &plain.iter().enumerate().map(|(i, p)| format!("{{\"lane\":0,\"t\":{i},\"dur\":0,\"op\":\"stat\",\"path\":\"{p}\"}}\n")).collect::<String>();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, "{\"aeiou_trace\"", None, &[], None, &Default::default()).unwrap();
        assert_eq!(an.names, ["{a:x2}/{b:x64}.kv"]);
    }

    /// The templates a digest makes of `names`, each opened and closed in order; every path is of
    /// one template, the one its own key names.
    fn templates_of(names: &[String]) -> Vec<(String, Vec<String>)> {
        let text: String = names.iter().enumerate().map(|(i, p)| format!("1 {:.6} openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = 3</d/{p}> <0.000010>\n1 {:.6} close(3</d/{p}>) = 0 <0.000010>\n", 1e9 + i as f64 * 0.01, 1e9 + i as f64 * 0.01 + 0.001)).collect();
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
        let mut seen = HashSet::default();
        for t in &an.d.by_id {
            for p in &t.paths {
                assert!(seen.insert(p.clone()), "{p} is of two templates: {names:?}");
                let (key, fields) = if t.text.is_empty() { split_fans(p, &t.fans) } else { split_tmp(p, &t.fans).map(|(k, f, text)| { assert_eq!(text, t.text, "{p}: {names:?}"); (k, f) }).unwrap_or_default() };
                assert!(key == t.key && fields.len() == t.kinds.len(), "{p} is not of `{}`: {names:?}", t.name());
            }
        }
        assert_eq!(seen, names.iter().cloned().collect(), "{names:?}");
        an.document(&Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null);
        an.d.by_id.iter().map(|t| (t.name(), t.paths.clone())).collect()
    }

    /// RC4: a numbered name beside two temporary ones (`tmp1.pt`, `tmpk3j9x_2a.pt`) had the key of
    /// their template, so it was taken as one of its paths and ended the digest in a panic.
    #[test]
    fn a_numbered_name_beside_temporary_ones_is_its_own_template() {
        for (names, want) in [
            ("tmpk3j9x_2a.pt tmpq8w7e6r5.pt tmp1.pt", "tmp{a:s8}.pt=2 tmp{a}.pt=1"),
            ("tmp7 tmpabcdefgh tmpxyzwvuts tmp7 tmp8", "tmp{a}=2 tmp{a:s8}=2"),
            ("r/tmpk3j9x_2a/a r/tmpq8w7e6r5/a r/tmp1/a", "r/tmp{a:s8}/a=2 r/tmp{a}/a=1"),
            // the temporary part in the first component or in the second
            ("tmpabcdefgh/tmp7 tmpxyzwvuts/tmp8 tmp7/tmpabcdefgh tmp8/tmpxyzwvuts", "tmp{a:s8}/tmp{b}=2 tmp{a}/tmp{b:s8}=2"),
        ] {
            let names: Vec<String> = names.split(' ').map(String::from).collect();
            let mut got: Vec<String> = templates_of(&names).into_iter().map(|(t, p)| format!("{t}={}", p.len())).collect();
            let mut want: Vec<String> = want.split(' ').map(String::from).collect();
            (got.sort(), want.sort());
            assert_eq!(got, want, "{names:?}");
        }
    }

    /// Whatever temporary, numbered, hexadecimal, and plain names a trace mixes, in any order.
    #[test]
    fn every_path_is_of_its_template() {
        const PARTS: &[&str] = &["tmp1", "tmp7", "tmp12", "tmpabcdefgh", "tmpxyzwvuts", "tmpk3j9x_2a", "tmpq8w7e6r5", "tmpk4j9x_2a", "tmp12345678", "tmp23456789", "tmp1234567", "tmpdownloads",
            "tmp_shard_1", "tmp_train_1", "tmp", ".tmpaB3xYz", ".tmpQrStUv", ".tmpfolder", ".tmpbackup", ".tmp123456", ".tmpfile", "part-3", "part-04", "a", "b", "01", "de", "be", "0123456789abcdef0", "deadbeefdeadbeef", "tmp0123456789abcdef", "DEADBEEFDEADBEEF", "3f2a9c0e-1b7d-4e6f-8a9b-0c1d2e3f4a5b", "tmp________"];
        const ENDS: &[&str] = &["", "", ".pt", ".7", ".incomplete", "x", "-1"];
        const MIXES: usize = 1500;
        let mut x = 11u64;
        let mut pick = |n: usize| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (x >> 33) as usize % n
        };
        for _ in 0..MIXES {
            // few parts a mix, so names meet
            let few: Vec<&str> = (0..2 + pick(4)).map(|_| PARTS[pick(PARTS.len())]).collect();
            let ends: Vec<&str> = (0..1 + pick(2)).map(|_| ENDS[pick(ENDS.len())]).collect();
            let names: Vec<String> = (0..1 + pick(12)).map(|_| (0..1 + pick(3)).map(|_| format!("{}{}", few[pick(few.len())], ends[pick(ends.len())])).collect::<Vec<_>>().join("/")).collect();
            templates_of(&names);
        }
    }

    /// A lane's phases are bounded by what it does, not by how often it turns from one thing to
    /// another (RC2, 2026-12-29): an image and its label opened in turn made a phase an open,
    /// 76 MB of document for a 44 MB trace. Up to `PHASES_KEPT` they are as they were.
    #[test]
    fn a_lanes_phases_are_folded_once_they_are_many() {
        let open = |p: &str, fd: u32| (1, format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = {fd}</d/{p}>"));
        let read = |p: &str, fd: u32| (1, format!("read({fd}</d/{p}>, \"\"..., 100) = 100"));
        let close = |p: &str, fd: u32| (1, format!("close({fd}</d/{p}>) = 0"));
        let lane = |pairs: usize, held: bool| {
            let mut calls = vec![];
            if held {
                calls.push(open("index", 9));
            }
            for i in 0..pairs {
                for (p, reads) in [(format!("img{i}.jpg"), 1 + i % 2), (format!("lab{i}.txt"), 1)] {
                    calls.push(open(&p, 3));
                    calls.extend((0..reads).map(|_| read(&p, 3)));
                    calls.push(close(&p, 3));
                }
            }
            if held {
                calls.push(close("index", 9));
            }
            doc_of_calls(&calls)["lanes"][0].clone()
        };
        let few = lane(500, false);
        assert_eq!((few["phases"].as_array().unwrap().len(), few.get("phases_folded")), (1000, None));
        for held in [false, true] {
            let many = lane(3000, held);
            let h = usize::from(held);
            let got: Vec<(i64, &str)> = many["phases"].as_array().unwrap().iter().map(|p| (p["units"].as_i64().unwrap(), p["motif"].as_str().unwrap())).collect();
            let want = [(1, "open close"), (1500, "open read close"), (3000, "open read close"), (1500, "open read+ close")];
            assert_eq!(got, want[1 - h..], "in the order each first came");
            assert_eq!(many["phases_folded"], 6000 + h, "the phases there were");
            let (ops, read) = many["phases"].as_array().unwrap().iter().fold((0, 0), |(o, r), p| (o + p["ops"].as_i64().unwrap(), r + p["bytes_read"].as_i64().unwrap()));
            assert_eq!((ops, read), (many["ops"].as_i64().unwrap(), 750_000));
        }
        let report = render(&json!({"sites": [], "templates": [], "lanes": [lane(3000, false)], "notes": {}}));
        assert!(report.contains("6000 phases, folded by template and motif"), "{report}");
    }

    #[test]
    fn compress_takes_the_shortest_cycle_that_repeats() {
        let g = |s: &str| compress(&s.split(' ').collect::<Vec<_>>()).into_iter().map(|(g, r)| (g.join(" "), r)).collect::<Vec<_>>();
        assert_eq!(g("open read read read close"), vec![("open".into(), 1), ("read".into(), 3), ("close".into(), 1)]);
        assert_eq!(g("open lseek read lseek read close"), vec![("open".into(), 1), ("lseek read".into(), 2), ("close".into(), 1)]);
        assert_eq!(g("a b c d e a b c d e"), vec![("a".into(), 1), ("b".into(), 1), ("c".into(), 1), ("d".into(), 1), ("e".into(), 1), ("a".into(), 1), ("b".into(), 1), ("c".into(), 1), ("d".into(), 1), ("e".into(), 1)]);
        assert_eq!(compress::<u8>(&[]), vec![]);
    }

    #[test]
    fn an_opens_offsets_class() {
        let class = |data: &[(i64, i64)]| {
            let mut d = Data::default();
            for &(o, m) in data {
                d.add(o, m);
            }
            d.class()
        };
        assert_eq!(class(&[]), ("none", 0));
        assert_eq!(class(&[(0, 4), (4, 4)]), ("whole", 1));
        assert_eq!(class(&[(8, 4), (12, 4)]), ("sequential", 1));
        assert_eq!(class(&[(0, 4), (100, 4), (104, 4)]), ("positioned", 2));
    }

    #[test]
    fn the_birthday_bounds() {
        assert_eq!(p_no_repeat(5, 0), 0.0);
        assert!((p_no_repeat(2, 1) - (-1.0f64).exp()).abs() < 1e-12);
        for n in [1, 10, 100, 1000, 12345] {
            let k = touches_to_decide(n);
            assert!(p_no_repeat(k, n) <= P_REFUTE && p_no_repeat(k - 1, n) > P_REFUTE || k == 2, "{n}");
        }
        assert_eq!(candidates_for_choose(1), 1);
        let k = 30;
        let n = candidates_for_choose(k);
        assert!(p_no_repeat(k, n) >= P_REFUTE && p_no_repeat(k, n - 1) < P_REFUTE);
    }

    #[test]
    fn the_python_formats() {
        assert_eq!(fmt_g(0.0, 2), "0");
        assert_eq!(fmt_g(0.012345, 2), "0.012");
        assert_eq!(fmt_g(1.5e-7, 2), "1.5e-07");
        assert_eq!(fmt_g(0.5, 2), "0.5");
        assert_eq!(fmt_g(123.0, 2), "1.2e+02");
        assert_eq!(fmt_g(f64::INFINITY, 2), "inf");
        assert_eq!(fmt_g(f64::NEG_INFINITY, 2), "-inf");
        assert_eq!(fmt_g(f64::NAN, 2), "nan");
        assert_eq!(pct(0.5, 0), "50%");
        assert_eq!(py_float(0.05), "0.05");
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(py(&json!(null)), "None");
        assert_eq!(py(&json!(true)), "True");
        assert_eq!(py(&json!(false)), "False");
        assert_eq!(py(&json!([1, "a"])), "[1, 'a']");
        assert_eq!(bytes_text(512), "512 B");
        assert_eq!(bytes_text(1536), "1.5 KiB");
        assert_eq!(bytes_text(3 << 20), "3.0 MiB");
        assert_eq!(bytes_text(5 << 30), "5.0 GiB");
        assert_eq!(ns_text(500.0), "500 ns");
        assert_eq!(ns_text(1500.0), "2 us");
        assert_eq!(ns_text(2.5e6), "2.5 ms");
        assert_eq!(ns_text(3e9), "3.00 s");
        assert_eq!(p50(&json!({"n": 0, "max": 7, "buckets": []})), 7);
        assert_eq!(field_name(27), "f27");
    }
}

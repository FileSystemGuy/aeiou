//! A capture set read as one capture (`IO500_REGISTER.md` G23, 2026-12-17): the directory of
//! rank 0's capture, which holds `capture-set.json` (`capture.rs`, `finish`), stands for every
//! node's. Its traces are merged into one strace stream: each node's lines in their own order (an
//! `<unfinished ...>` and its `resumed` half stay a pair), the nodes' by time on rank 0's clock,
//! each node's stamps less the offset rank 0 measured at the start; each node's pids, a clone's
//! result among them, numbered `rank × PIDS_A_RANK + pid`, so two nodes' pids never meet and a
//! lane's pid names its node; each node's first process an instance. `metrics`, `digest`,
//! `export`, and so `compare`, read the stream as they read one trace. The memory is a line a
//! node.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};


/// The file rank 0 writes into its capture directory.
pub const FILE: &str = "capture-set.json";

/// A node's pids are numbered from its rank times this (`pid_max` is at most 2^22).
pub const PIDS_A_RANK: i64 = 10_000_000;

/// One node's capture, as the set recorded it and as it was found.
pub struct Node {
    pub rank: i64,
    pub host: String,
    pub trace: PathBuf,
    /// Its clock less rank 0's, at the start and at the end, and the bounds rank 0 measured.
    pub offset_s: f64,
    pub bound_s: Option<f64>,
    pub offset_end_s: Option<f64>,
    pub bound_end_s: Option<f64>,
    pub sha256: String,
    pub waived: Vec<Value>,
}

pub struct Set {
    pub dir: PathBuf,
    pub capture_id: Value,
    pub status: Value,
    pub source: String,
    pub nodes: Vec<Node>,
    /// Each node's first process, numbered: the set's instances.
    pub roots: Vec<i64>,
    /// Why the set is not whole: a node's capture that says so, a rank not in it, its end.
    pub incomplete: Vec<String>,
}

/// Why the capture whose record is `rec` is not whole, or none: `complete` false, whatever its
/// reasons.
pub fn incomplete_because(rec: &Value) -> Vec<String> {
    if rec["complete"] != json!(false) {
        return vec![];
    }
    let why: Vec<String> = rec["incomplete_because"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
    if why.is_empty() { vec!["events were lost (capture.json)".into()] } else { why }
}

/// Whether `dir` is a capture set's: rank 0's capture, with the set's record in it.
pub fn is_set(dir: &Path) -> bool {
    dir.is_dir() && dir.join(FILE).is_file()
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// A node hears that it may start within these seconds of rank 0, as a job started again does not.
const LET_GO_WITHIN: f64 = 0.2;

/// The nodes a set's record leaves out, as it would hold them (RC10): a rank lost during the
/// capture ended the coordinator, which then had no node's end to record, and the others' captures
/// are whole. Rank 0's is `dir`; another's is beside it, where its own record says it is of this
/// capture (its identity, its coordinator, and its start) and its trace is the one it recorded. No
/// other capture was let go by this coordinator, at its one address, between rank 0's coming to
/// the start and its command's end: one before or after it, the job started again with no
/// `--capture-id`, began outside that.
fn left_out(dir: &Path, doc: &Value) -> Vec<Value> {
    let read = |d: &Path| std::fs::read_to_string(d.join("capture.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
    let Some(zero) = read(dir) else { return vec![] };
    let (Some(came), Some(start)) = (zero["barrier"]["arrived"].as_f64(), zero["barrier"]["released"].as_f64()) else { return vec![] };
    // a command that ended at once may end before a slow node hears that it may start
    let end = zero["end"]["realtime"].as_f64().unwrap_or(start).max(start + LET_GO_WITHIN);
    // when the rank was let go, on rank 0's clock, and how far off that may be
    let began = |r: &Value| match &r["clock"]["offset_to_rank_0"] {
        _ if r["rank"] == 0 => Some((start, 0.0)),
        offset => Some((r["barrier"]["released"].as_f64()? - offset["offset_s"].as_f64()?, offset["bound_s"].as_f64().unwrap_or(0.0))),
    };
    let mut beside: Vec<PathBuf> = dir.canonicalize().ok().and_then(|d| std::fs::read_dir(d.parent()?).ok()).into_iter().flatten().filter_map(|e| Some(e.ok()?.path())).collect();
    beside.sort();
    let mut known: Vec<Value> = doc["nodes"].as_array().into_iter().flatten().map(|n| n["rank"].clone()).collect();
    let mut nodes = vec![];
    for d in std::iter::once(dir.to_path_buf()).chain(beside) {
        let Some(r) = read(&d) else { continue };
        let same = ["capture_id", "ranks", "coordinator"].iter().all(|k| r[k] == doc[k]) && began(&r).is_some_and(|(b, off)| b >= came - off && b <= end + off);
        if !same || !r["rank"].is_i64() || (r["rank"] == 0 && r != zero) || known.contains(&r["rank"]) || sha256_file(&d.join("trace.txt")).ok().as_deref() != r["trace"]["sha256"].as_str() {
            continue;
        }
        known.push(r["rank"].clone());
        let waived: Vec<Value> = r["checks"].as_array().into_iter().flatten().filter(|c| c["waived"] == true).map(|c| json!({"name": c["name"], "node": c["node"]})).collect();
        let offset = &r["clock"]["offset_to_rank_0"];
        nodes.push(json!({"rank": r["rank"], "host": r["host"]["name"], "directory": d, "source": r["source"]["name"], "complete": r["complete"],
                          "clock_offset_s": offset["offset_s"], "clock_bound_s": offset["bound_s"], "trace_sha256": r["trace"]["sha256"], "waived": waived}));
    }
    nodes
}

impl Set {
    /// The set whose record is in `dir`: every node's trace found, where the set recorded it or,
    /// collected from the nodes, beside `dir` under its own directory's name, and checked to be
    /// the trace the set recorded.
    pub fn open(dir: &Path) -> Result<Set> {
        let path = dir.join(FILE);
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| anyhow!("{}: {e}", path.display()))?).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        if doc["aeiou_capture_set"] != json!(1) {
            return Err(anyhow!("{}: not a capture set this tool reads (aeiou_capture_set: {})", path.display(), doc["aeiou_capture_set"]));
        }
        let mut nodes = vec![];
        let mut sources = vec![];
        let mut incomplete = vec![];
        let status = doc["status"].as_str().unwrap_or("complete");
        if status != "complete" {
            incomplete.push(status.trim_start_matches("incomplete: ").to_string());
        }
        for n in doc["nodes"].as_array().into_iter().flatten().chain(&left_out(dir, &doc)) {
            let rank = n["rank"].as_i64().ok_or_else(|| anyhow!("{}: a node without its rank", path.display()))?;
            let recorded = PathBuf::from(n["directory"].as_str().unwrap_or(""));
            let beside = dir.parent().zip(recorded.file_name()).map(|(p, f)| p.join(f));
            let found = std::iter::once(recorded.clone()).chain(beside.clone()).find(|d| d.join("trace.txt").is_file());
            let Some(found) = found else {
                return Err(anyhow!(
                    "{}: rank {rank}'s capture is not here: no trace.txt in {}{} (collect each node's capture directory beside this one)",
                    path.display(),
                    recorded.display(),
                    beside.map(|b| format!(" nor {}", b.display())).unwrap_or_default()
                ));
            };
            let trace = found.join("trace.txt");
            let sha = sha256_file(&trace)?;
            let want = n["trace_sha256"].as_str().unwrap_or("");
            if sha != want {
                return Err(anyhow!("{}: not the trace the capture set recorded for rank {rank} (sha256 {sha}, the set's {want})", trace.display()));
            }
            // the node's own record, which a conversion since then has put right
            let own = std::fs::read_to_string(found.join("capture.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
            let own = own.filter(|r| r["trace"]["sha256"].as_str() == Some(want));
            incomplete.extend(incomplete_because(own.as_ref().unwrap_or(n)).into_iter().map(|w| format!("rank {rank}: {w}")));
            let clock_end = &doc["clock_end"][rank.to_string()];
            let source = n["source"].as_str().unwrap_or("strace").to_string();
            if !sources.contains(&source) {
                sources.push(source);
            }
            nodes.push(Node {
                rank,
                host: n["host"].as_str().unwrap_or("").to_string(),
                trace,
                // rank 0 is the clock the others are put on: its offset from itself is noise
                offset_s: if rank == 0 { 0.0 } else { n["clock_offset_s"].as_f64().unwrap_or(0.0) },
                bound_s: n["clock_bound_s"].as_f64(),
                offset_end_s: clock_end["offset_s"].as_f64(),
                bound_end_s: clock_end["bound_s"].as_f64(),
                sha256: sha,
                waived: n["waived"].as_array().cloned().unwrap_or_default(),
            });
        }
        if nodes.is_empty() {
            return Err(anyhow!("{}: a capture set with no node, and no rank's capture is here or beside this directory: give a node's own trace.txt", path.display()));
        }
        nodes.sort_by_key(|n| n.rank);
        let absent: Vec<String> = (0..doc["ranks"].as_i64().unwrap_or(0).min(1 << 20)).filter(|r| nodes.binary_search_by_key(r, |n| n.rank).is_err()).map(|r| r.to_string()).collect();
        if !absent.is_empty() {
            let shown = absent.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
            incomplete.push(format!("no capture of {} of its {} ranks ({shown}{})", absent.len(), doc["ranks"], if absent.len() > 8 { ", ..." } else { "" }));
        }
        let mut roots = vec![];
        for n in &nodes {
            let mut first = String::new();
            BufReader::new(File::open(&n.trace)?).read_line(&mut first)?;
            let (pid, _, _) = crate::strace::prefix(&first);
            if pid > 0 {
                roots.push(n.rank * PIDS_A_RANK + pid);
            }
        }
        Ok(Set { dir: dir.to_path_buf(), capture_id: doc["capture_id"].clone(), status: doc["status"].clone(), source: sources.join("+"), nodes, roots, incomplete })
    }

    /// The links each node's own record tells of, by its rank.
    pub fn links(&self) -> Vec<(i64, Vec<crate::strace::Link>)> {
        let of = |n: &Node| std::fs::read_to_string(n.trace.with_file_name("capture.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        self.nodes.iter().map(|n| (n.rank, crate::strace::links(&of(n)))).collect()
    }

    /// What identifies the stream: each node's rank, trace, and offset.
    pub fn sha256(&self) -> String {
        let mut h = Sha256::new();
        for n in &self.nodes {
            h.update(format!("{} {} {}\n", n.rank, n.sha256, n.offset_s).as_bytes());
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The checks the nodes waived, each once.
    pub fn waived(&self) -> Vec<Value> {
        let mut out: Vec<Value> = vec![];
        for w in self.nodes.iter().flat_map(|n| &n.waived) {
            let name = w.get("name").cloned().unwrap_or_else(|| w.clone());
            if !out.contains(&name) {
                out.push(name);
            }
        }
        out
    }

    /// The set as a document says it: its nodes, the offsets their stamps were moved by and the
    /// bounds of them, the offsets at the end (shown: a clock that drifted moved its later
    /// calls by the difference), and where each node's pids begin.
    pub fn json(&self) -> Value {
        json!({
            "directory": self.dir,
            "capture_id": self.capture_id,
            "status": self.status,
            "nodes": self.nodes.iter().map(|n| json!({
                "rank": n.rank, "host": n.host, "trace": n.trace, "trace_sha256": n.sha256,
                "offset_s": n.offset_s, "bound_s": n.bound_s, "offset_end_s": n.offset_end_s, "bound_end_s": n.bound_end_s,
                "pids_from": n.rank * PIDS_A_RANK,
            })).collect::<Vec<_>>(),
        })
    }

    /// The nodes' traces as one, merged on rank 0's clock.
    pub fn reader(&self) -> std::io::Result<Box<dyn BufRead>> {
        let mut nodes = vec![];
        for n in &self.nodes {
            nodes.push(Lines { r: BufReader::with_capacity(1 << 20, File::open(&n.trace)?), rank: n.rank, offset: n.offset_s, last: f64::MIN, head: None });
        }
        let mut m = Merge { nodes, out: Vec::new(), at: 0 };
        for i in 0..m.nodes.len() {
            m.nodes[i].next()?;
        }
        Ok(Box::new(BufReader::with_capacity(1 << 20, m)))
    }
}

/// One node's lines, each rewritten, the next one held.
struct Lines {
    r: BufReader<File>,
    rank: i64,
    offset: f64,
    /// The last stamp read, which a line with none keeps.
    last: f64,
    head: Option<(f64, Vec<u8>)>,
}

impl Lines {
    fn next(&mut self) -> std::io::Result<()> {
        let mut buf = Vec::new();
        if self.r.read_until(b'\n', &mut buf)? == 0 {
            self.head = None;
            return Ok(());
        }
        let (t, out) = rewrite(&String::from_utf8_lossy(&buf), self.rank, self.offset);
        if let Some(t) = t {
            self.last = t;
        }
        let mut out = out.into_bytes();
        if out.last() != Some(&b'\n') {
            out.push(b'\n');
        }
        self.head = Some((self.last, out));
        Ok(())
    }
}

struct Merge {
    nodes: Vec<Lines>,
    out: Vec<u8>,
    at: usize,
}

impl Read for Merge {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.at == self.out.len() {
            // the earliest head; a tie goes to the lower rank
            let next = self.nodes.iter().enumerate().filter_map(|(i, n)| n.head.as_ref().map(|(t, _)| (*t, i))).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let Some((_, i)) = next else { return Ok(0) };
            self.out = self.nodes[i].head.take().unwrap().1;
            self.at = 0;
            self.nodes[i].next()?;
        }
        let n = buf.len().min(self.out.len() - self.at);
        buf[..n].copy_from_slice(&self.out[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// A node's line on rank 0's clock with its pids numbered: the stamp, if the line has one in
/// seconds (`-ttt`, which the capture writes), and the line. A stamp of the time of day is kept
/// as it is, which only a set on one clock reads right.
fn rewrite(line: &str, rank: i64, offset: f64) -> (Option<f64>, String) {
    let (pid, ts, rest) = crate::strace::prefix(line.trim_end_matches('\n'));
    let base = rank * PIDS_A_RANK;
    let (t, stamp) = match ts.filter(|s| !s.contains(':')).and_then(|s| s.parse::<f64>().ok().map(|v| (v, s))) {
        Some((v, s)) => {
            let decimals = s.split_once('.').map_or(0, |(_, f)| f.len());
            (Some(v - offset), format!("{:.*}", decimals, v - offset))
        }
        None => (None, ts.unwrap_or("").to_string()),
    };
    let rest = if base != 0 { renumber_clone(rest, base) } else { rest.to_string() };
    let head = if pid > 0 { format!("{} ", base + pid) } else { String::new() };
    let line = if stamp.is_empty() { format!("{head}{rest}") } else { format!("{head}{stamp} {rest}") };
    (t, line)
}

/// A clone's result is its child's pid: numbered as the node's other pids are.
fn renumber_clone(rest: &str, base: i64) -> String {
    let name = rest.strip_prefix("<... ").unwrap_or(rest);
    let name = &name[..name.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(name.len())];
    if !crate::strace::CLONES.contains(&name) {
        return rest.to_string();
    }
    let Some(at) = rest.rfind(") = ") else { return rest.to_string() };
    let from = at + 4;
    let end = rest[from..].find(|c: char| !c.is_ascii_digit()).map_or(rest.len(), |k| from + k);
    match rest[from..end].parse::<i64>() {
        Ok(child) if child > 0 => format!("{}{}{}", &rest[..from], base + child, &rest[end..]),
        _ => rest.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_moved_to_rank_0s_clock_and_its_pids_numbered() {
        assert_eq!(rewrite("100 1700000002.005000 read(3</d/f>, \"x\"..., 4096) = 4096 <0.000100>\n", 1, 2.0), (Some(1700000000.005), "10000100 1700000000.005000 read(3</d/f>, \"x\"..., 4096) = 4096 <0.000100>".to_string()));
        assert_eq!(rewrite("[pid  7] 10.5 close(3) = 0", 2, 0.3).1, "20000007 10.2 close(3) = 0");
        // rank 0's lines keep their pids; a clone's child is numbered on another rank
        assert_eq!(rewrite("5 1.000000 clone(flags=SIGCHLD) = 6 <0.000010>", 0, 0.0).1, "5 1.000000 clone(flags=SIGCHLD) = 6 <0.000010>");
        assert_eq!(rewrite("5 1.000000 clone3({flags=CLONE_VM}, 88) = 6 <0.000010>", 3, 0.0).1, "30000005 1.000000 clone3({flags=CLONE_VM}, 88) = 30000006 <0.000010>");
        assert_eq!(rewrite("5 1.000000 <... vfork resumed>) = 9", 1, 0.0).1, "10000005 1.000000 <... vfork resumed>) = 10000009");
        assert_eq!(rewrite("5 1.000000 clone(flags=SIGCHLD) = -1 EAGAIN (Resource temporarily unavailable)", 1, 0.0).1, "10000005 1.000000 clone(flags=SIGCHLD) = -1 EAGAIN (Resource temporarily unavailable)");
        assert_eq!(rewrite("5 1.000000 read(3, \"\", 1) = 6", 1, 0.0).1, "10000005 1.000000 read(3, \"\", 1) = 6");
        // a stamp of the time of day, and a line with no stamp, are kept
        assert_eq!(rewrite("5 12:00:01.5 close(3) = 0", 1, 1.0), (None, "10000005 12:00:01.5 close(3) = 0".to_string()));
        assert_eq!(rewrite("strace: Process 5 attached", 1, 1.0).1, "strace: Process 5 attached");
    }
}

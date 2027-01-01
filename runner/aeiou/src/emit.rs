//! `aeiou dry-run --emit-trace FILE` (`DESIGN_REVIEW.md` §3.89, stage 4; `PROJECT_BRIEF.md` item
//! 49): the abstract's op stream written as the runner's trace file (`trace.rs`,
//! `runner/REFERENCE.md` §13), the run side of `aeiou-trace compare`, digested like the trace of
//! an application: no strace, none of the runner's own I/O, no dataset on disk.
//!
//! A **lane** is one context of the metrics walk (`metrics.rs`): an instance's main line, each of
//! its `parallel` sub-actors, each `loader` worker, each lane of a `trace` node, numbered in the
//! order their first ops are written. The instances are walked in turn, one op of each per
//! round (`metrics::interleave`), so lanes of different instances interleave as instances that
//! run at once would, and within an instance the order is the metrics walk's. The clock is that
//! order: the n-th line's `t` is n microseconds and every `dur` is 0; compute is not in it, so a
//! digest's think times say nothing. An open is given an id when it is written, and an op on a
//! path names the open its own lane made, else the latest open of the path in its instance.
//! Every op is written as it succeeds: a dry run has no errors to trace.

use std::collections::HashMap;
use std::io::Write;

use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};

use crate::ast::{Advice, IoctlRequest, Whence};
use crate::eval::Model;
use crate::vm::{Op, OpKind};

/// The open flags by their bit (`vm::flag_bits`), as the trace file spells them.
const FLAGS: [&str; 14] = ["RDONLY", "WRONLY", "RDWR", "CREAT", "TRUNC", "EXCL", "APPEND", "CLOEXEC", "DIRECTORY", "DIRECT", "SYNC", "DSYNC", "NOATIME", "NOFOLLOW"];

/// An open's flags by name, as an abstract writes them, and its mode where one is given.
pub fn flag_names(bits: u64) -> String {
    let names = FLAGS.iter().enumerate().filter(|(i, _)| bits >> i & 1 == 1).map(|(_, f)| *f).collect::<Vec<_>>().join("|");
    crate::vm::open_mode(bits).map_or(names.clone(), |m| format!("{names} mode={m:04o}"))
}

/// One op as the walk gave it, kept past the walk's borrow.
#[derive(Debug, Clone)]
pub struct Walked {
    pub lane: usize,
    pub kind: OpKind,
    pub path: String,
    pub path2: Option<String>,
    pub offset: i64,
    pub len: i64,
    pub bytes: i64,
    pub aux: u64,
    pub positioned: bool,
    /// A timeline's op: its planned time, ns (its lane is then its executor lane's).
    pub plan: Option<i64>,
    /// The lanes of the contexts that forked its own, the nearest first.
    pub above: Vec<usize>,
    /// An op of a `trace` node on an open: the node's first lane, its own of each walk of one, and
    /// the open's id in its file.
    pub traced: Option<(usize, usize)>,
    /// A `trace` node's read or write after `O_DIRECT` was taken off its open (`trace::Built`).
    pub buffered: bool,
}

impl Walked {
    pub fn of(lane: usize, op: &Op) -> Walked {
        Walked {
            lane,
            kind: op.kind,
            path: op.path.to_string(),
            path2: op.path2.map(str::to_string),
            offset: op.offset,
            len: op.len,
            bytes: op.bytes,
            aux: op.aux,
            positioned: op.positioned,
            plan: None,
            above: Vec::new(),
            traced: None,
            buffered: false,
        }
    }
}

/// What an emitted file holds, for its header.
#[derive(Debug, Default)]
pub struct Summary {
    pub lanes: usize,
    pub lines: usize,
    pub opens: usize,
    pub creates: Vec<String>,
    /// A timeline's ops were written at their planned times.
    pub planned: bool,
}

#[derive(Default)]
struct Emitter {
    /// `(instance, lane in it)` → the file's lane.
    lanes: HashMap<(usize, usize), usize>,
    /// `(instance, path)` → the opens on it not yet closed, `(lane in the instance, id, whether it
    /// appends)`.
    held: HashMap<(usize, String), Vec<(usize, usize, bool)>>,
    /// `(instance, Walked::traced)` → a `trace` node's open, `(id, whether it appends)`: its file
    /// says which open each op is on, and may close one twice, or use it after a close, by a
    /// duplicate of its descriptor (Python's `shutil.rmtree`, a shell's `>`).
    traced: HashMap<(usize, (usize, usize)), (usize, bool)>,
    created: std::collections::HashSet<String>,
    s: Summary,
}

impl Emitter {
    fn lane(&mut self, inst: usize, lane: usize) -> usize {
        let n = self.lanes.len();
        *self.lanes.entry((inst, lane)).or_insert(n)
    }

    /// The open an op on `path` names: its own lane's latest, else that of the nearest context
    /// above it that has one, never a sibling's (2026-12-30, RC5: the instance's latest); a close
    /// by the lane that opened it lets it go. A sub-actor's of a file it inherited ends its own use
    /// of it, and the lane that opened it holds it still: a close line of the one open, of which a
    /// trace may have several (`runner/REFERENCE.md` §13). With it, whether it appends.
    fn open_of(&mut self, inst: usize, w: &Walked) -> Result<(usize, bool)> {
        if let Some(o) = w.traced {
            return self.traced.get(&(inst, o)).copied().ok_or_else(|| anyhow!("{} of `{}` with no open of it", w.kind.name(), w.path));
        }
        let held = self.held.get_mut(&(inst, w.path.clone())).filter(|h| !h.is_empty()).ok_or_else(|| anyhow!("{} of `{}` with no open of it", w.kind.name(), w.path))?;
        let of = |lane: usize| held.iter().rposition(|(l, ..)| *l == lane);
        let own = of(w.lane);
        let at = own.or_else(|| w.above.iter().find_map(|l| of(*l))).unwrap_or(held.len() - 1);
        let (_, id, append) = held[at];
        if let Some(at) = own.filter(|_| w.kind == OpKind::Close) {
            held.remove(at);
        }
        Ok((id, append))
    }

    fn created(&mut self, path: &str) {
        if self.created.insert(path.to_string()) {
            self.s.creates.push(path.to_string());
        }
    }

    fn line(&mut self, inst: usize, w: &Walked) -> Result<Value> {
        let mut o = Map::new();
        let mut put = |k: &str, v: Value| {
            o.insert(k.to_string(), v);
        };
        put("op", json!(w.kind.name()));
        match w.kind {
            OpKind::Open => {
                let flags: Vec<&str> = FLAGS.iter().enumerate().filter(|(i, _)| w.aux & (1 << i) != 0).map(|(_, f)| *f).collect();
                let id = self.s.opens;
                self.s.opens += 1;
                let append = flags.contains(&"APPEND");
                match w.traced {
                    Some(o) => _ = self.traced.insert((inst, o), (id, append)),
                    None => self.held.entry((inst, w.path.clone())).or_default().push((w.lane, id, append)),
                }
                if flags.contains(&"CREAT") {
                    self.created(&w.path);
                }
                put("fd", json!(id));
                put("path", json!(w.path));
                put("flags", json!(flags));
                if let Some(m) = crate::vm::open_mode(w.aux) {
                    put("mode", json!(m));
                }
            }
            OpKind::Stat | OpKind::Unlink | OpKind::Rmdir => put("path", json!(w.path)),
            OpKind::Access => {
                put("path", json!(w.path));
                put("mode", json!(crate::ast::AccessMode::names(w.aux as i32)));
            }
            OpKind::Truncate => {
                put("path", json!(w.path));
                put("len", json!(w.len));
            }
            OpKind::Mkdir => {
                self.created(&w.path);
                put("path", json!(w.path));
                put("mode", json!(w.aux));
            }
            OpKind::Rename => {
                put("path", json!(w.path));
                put("to", json!(w.path2.clone().unwrap_or_default()));
            }
            _ => {
                let (id, append) = self.open_of(inst, w)?;
                put("fd", json!(id));
                match w.kind {
                    OpKind::Read | OpKind::Write => {
                        // an append goes to the file's end, not the open's position, which the
                        // reader of a line without an offset takes it for (as `export` writes one)
                        if w.positioned || append {
                            put("offset", json!(w.offset));
                        }
                        put("len", json!(w.len));
                        put("ret", json!(w.bytes));
                        if w.buffered {
                            put("direct", json!(false));
                        }
                    }
                    OpKind::Lseek => {
                        put("offset", json!(w.offset));
                        put("whence", json!(format!("{:?}", Whence::from_code(w.aux))));
                        put("ret", json!(w.bytes));
                    }
                    OpKind::Readdir if w.bytes >= 0 => put("ret", json!(w.bytes)),
                    OpKind::Ioctl => put("request", json!(format!("{:?}", IoctlRequest::from_code(w.aux)))),
                    OpKind::Fadvise => {
                        put("offset", json!(w.offset));
                        put("len", json!(w.len));
                        put("advice", json!(format!("{:?}", Advice::from_code(w.aux))));
                    }
                    OpKind::Ftruncate => put("len", json!(w.len)),
                    OpKind::Fallocate => {
                        put("offset", json!(w.offset));
                        put("len", json!(w.len));
                        if w.aux != 0 {
                            let names: Vec<&str> = crate::ast::FallocFlag::of_mode(w.aux).unwrap_or_default().iter().map(|f| f.name()).collect();
                            put("mode", json!(names));
                        }
                    }
                    _ => {}
                }
            }
        }
        let lane = self.lane(inst, w.lane);
        o.insert("lane".into(), json!(lane));
        // a timeline's op at its planned time; any other at the walk's order
        let t = match w.plan {
            Some(p) => {
                self.s.planned = true;
                p
            }
            None => self.s.lines as i64 * 1000,
        };
        o.insert("t".into(), json!(t));
        o.insert("dur".into(), json!(0));
        self.s.lines += 1;
        Ok(Value::Object(o))
    }
}

/// Walk the model's every instance and write its ops to `out` as trace lines, without the
/// header (whose counts are known only at the end).
pub fn lines(model: &Model<'_>, out: &mut dyn Write) -> Result<Summary> {
    let mut e = Emitter::default();
    crate::metrics::interleave(model, |inst, sink| {
        for w in sink.emitted.as_mut().map(std::mem::take).unwrap_or_default() {
            let line = e.line(inst, &w)?;
            serde_json::to_writer(&mut *out, &line)?;
            out.write_all(b"\n")?;
        }
        Ok(())
    })?;
    e.s.lanes = e.lanes.len();
    Ok(e.s)
}

/// The header of an emitted file: the trace file's fields, and the dry run's identity, which
/// the digest's `metrics` carry as a dry run's metrics document does.
pub fn header(s: &Summary, identity: &Map<String, Value>) -> Value {
    let mut h = json!({
        "aeiou_trace": crate::trace::FORMAT,
        "source": "dry-run",
        "root": "",
        "lanes": s.lanes,
        "lines": s.lines,
        "opens": s.opens,
        "creates": s.creates,
        "notes": {},
        "clock": if s.planned {
            "a timeline's planned time in ns for its ops, each executor lane a lane, compute its gaps; the walk's order, one microsecond per line, for any other op"
        } else {
            "the walk's order, one microsecond per line; no compute"
        },
    });
    for (k, v) in identity {
        h[k] = v.clone();
    }
    h
}

/// The header as one line, `aeiou_trace` its first key: what the tools look for to know a trace
/// file from an strace (the other keys follow in serde's order).
pub fn header_line(h: &Value) -> String {
    let mut rest = h.as_object().cloned().unwrap_or_default();
    let version = rest.remove("aeiou_trace").unwrap_or(Value::Null);
    let rest = serde_json::to_string(&Value::Object(rest)).expect("a header serializes");
    let rest = rest.strip_prefix('{').unwrap_or(&rest);
    if rest == "}" { format!("{{\"aeiou_trace\":{version}}}\n") } else { format!("{{\"aeiou_trace\":{version},{rest}\n") }
}

/// Write the emitted trace file at `path`: the lines beside it first, then the header and the
/// lines renamed into place, so `path` is never a partial file. A device or a pipe is written to,
/// the lines kept in the temporary directory until then (`saved::target`).
pub fn write(model: &Model<'_>, path: &std::path::Path, identity: &Map<String, Value>) -> Result<Summary> {
    let (to, file) = crate::saved::target(path);
    let name = to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let beside = |n: String| if file { to.with_file_name(n) } else { std::env::temp_dir().join(n) };
    let body = beside(format!(".{name}.aeiou-emit-{}", std::process::id()));
    let whole = if file { beside(format!(".{name}.aeiou-emit-{}.whole", std::process::id())) } else { to.clone() };
    let result = (|| -> Result<Summary> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&body).map_err(|e| anyhow!("{}: {e}", path.display()))?);
        let s = lines(model, &mut w)?;
        crate::saved::finish(w).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&whole).map_err(|e| anyhow!("{}: {e}", path.display()))?);
        out.write_all(header_line(&header(&s, identity)).as_bytes())?;
        std::io::copy(&mut std::fs::File::open(&body)?, &mut out)?;
        crate::saved::finish(out).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        if file {
            std::fs::rename(&whole, &to).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        }
        Ok(s)
    })();
    let _ = std::fs::remove_file(&body);
    if file {
        let _ = std::fs::remove_file(&whole);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(lane: usize, kind: OpKind, path: &str) -> Walked {
        Walked { lane, kind, path: path.into(), path2: None, offset: 0, len: 0, bytes: 0, aux: 0, positioned: false, plan: None, above: Vec::new(), traced: None, buffered: false }
    }

    /// A trace's op is on the open its file says: closed twice and used after the first close
    /// through a duplicate of its descriptor, two lanes on one path at once, a path opened again
    /// while the older open is still used; where the path alone was asked, the whole file was
    /// refused ("close of `d` with no open of it").
    #[test]
    fn a_traces_op_names_the_open_its_file_names() {
        let mut e = Emitter::default();
        let mut fd = |lane, kind, walk, oid| e.line(0, &Walked { traced: Some((walk, oid)), ..w(lane, kind, "d") }).map(|l| l["fd"].as_u64().unwrap());
        use OpKind::{Close, Fstat, Open};
        let ops = [(0, Open, 0), (1, Open, 1), (0, Close, 0), (0, Fstat, 0), (1, Close, 1), (0, Close, 0), (1, Fstat, 1), (0, Open, 2), (0, Fstat, 0), (0, Close, 2), (1, Close, 1)];
        for (lane, kind, oid) in ops {
            assert_eq!(fd(lane, kind, 0, oid).unwrap(), oid as u64, "lane {lane} {kind:?}");
        }
        // another walk of a file in the same instance has opens of its own
        assert_eq!((fd(2, Open, 2, 0).unwrap(), fd(2, Close, 2, 0).unwrap()), (3, 3));
        assert!(fd(2, Close, 2, 9).unwrap_err().to_string().contains("with no open of it"));
    }

    /// Every kind of op the VM issues, written as a line the runner's trace loader reads back as
    /// that op (`trace::Line`), with what the file's header says it made.
    #[test]
    fn every_op_kind_is_a_line_the_trace_loader_reads() {
        let mut e = Emitter::default();
        let creat = (1u64 << 1) | (1 << 3) | (0o644 << 32);
        let ops = vec![
            w(0, OpKind::Mkdir, "out").with(|o| o.aux = 0o755),
            w(0, OpKind::Open, "out/a").with(|o| o.aux = creat),
            Walked { offset: 4096, len: 100, bytes: 100, positioned: true, ..w(0, OpKind::Write, "out/a") },
            Walked { len: 100, bytes: 100, ..w(0, OpKind::Write, "out/a") },
            Walked { offset: 10, bytes: 10, aux: 0, ..w(0, OpKind::Lseek, "out/a") },
            Walked { offset: 0, len: 8192, aux: 3, ..w(0, OpKind::Fadvise, "out/a") },
            Walked { len: 4096, ..w(0, OpKind::Ftruncate, "out/a") },
            Walked { offset: 0, len: 8192, ..w(0, OpKind::Fallocate, "out/a") },
            w(0, OpKind::Ioctl, "out/a").with(|o| o.aux = 1),
            Walked { offset: 0, len: 4096, aux: 0x03, ..w(0, OpKind::Fallocate, "out/a") },
            w(0, OpKind::Fsync, "out/a"),
            w(0, OpKind::Fdatasync, "out/a"),
            w(0, OpKind::Fstat, "out/a"),
            w(0, OpKind::Close, "out/a"),
            w(1, OpKind::Open, "out"),
            Walked { bytes: 1, ..w(1, OpKind::Readdir, "out") },
            Walked { bytes: -1, ..w(1, OpKind::Readdir, "out") },
            w(1, OpKind::Close, "out"),
            w(0, OpKind::Stat, "out/a"),
            Walked { path2: Some("out/b".into()), ..w(0, OpKind::Rename, "out/a") },
            Walked { len: 10, ..w(0, OpKind::Truncate, "out/b") },
            w(0, OpKind::Unlink, "out/b"),
            w(0, OpKind::Rmdir, "out"),
        ];
        let lines: Vec<Value> = ops.iter().map(|o| e.line(0, o).unwrap()).collect();
        for (o, l) in ops.iter().zip(&lines) {
            let _: crate::trace::Line = serde_json::from_value(l.clone()).unwrap_or_else(|err| panic!("{l}: {err}"));
            assert_eq!(l["op"], o.kind.name(), "{l}");
        }
        assert_eq!(lines[1]["flags"], json!(["WRONLY", "CREAT"]));
        assert_eq!(lines[1]["mode"], json!(0o644));
        assert_eq!((lines[2]["offset"].as_i64(), lines[3].get("offset")), (Some(4096), None));
        assert_eq!((lines[4]["whence"].as_str(), lines[4]["ret"].as_i64()), (Some("SET"), Some(10)));
        assert_eq!((lines[5]["advice"].as_str(), lines[8]["request"].as_str()), (Some("WILLNEED"), Some("FIONREAD")));
        assert_eq!((lines[15]["ret"].as_i64(), lines[16].get("ret")), (Some(1), None));
        assert_eq!(lines[19]["to"], "out/b");
        // a mode 0 allocation writes no mode, as before contract 0.14; a hole punched names it
        assert_eq!((lines[7].get("mode"), &lines[9]["mode"]), (None, &json!(["KEEP_SIZE", "PUNCH_HOLE"])));
        assert_eq!((&lines[20]["path"], &lines[20]["len"]), (&json!("out/b"), &json!(10)));
        assert_eq!(e.s.creates, vec!["out".to_string(), "out/a".to_string()]);
        assert_eq!((e.s.opens, e.lanes.len(), e.s.lines), (2, 2, ops.len()));
        // an op on a path its instance has not opened is the walk's error, named
        let err = e.line(0, &w(0, OpKind::Read, "nowhere")).unwrap_err();
        assert_eq!(err.to_string(), "read of `nowhere` with no open of it");
    }

    #[test]
    fn an_op_names_its_own_lanes_open_else_its_instances_latest() {
        let mut e = Emitter::default();
        for (lane, kind) in [(0, OpKind::Open), (1, OpKind::Open)] {
            e.line(0, &w(lane, kind, "f")).unwrap();
        }
        assert_eq!(e.line(0, &w(0, OpKind::Fstat, "f")).unwrap()["fd"], 0);
        assert_eq!(e.line(0, &w(2, OpKind::Fstat, "f")).unwrap()["fd"], 1);
        assert_eq!(e.line(0, &w(1, OpKind::Close, "f")).unwrap()["fd"], 1);
        assert_eq!(e.line(0, &w(2, OpKind::Fstat, "f")).unwrap()["fd"], 0);
        // another instance's opens are its own
        assert!(e.line(1, &w(0, OpKind::Fstat, "f")).is_err());
    }

    #[test]
    fn the_header_line_begins_with_its_version() {
        let line = header_line(&json!({"abstract": "x", "aeiou_trace": 1}));
        assert_eq!(line, "{\"aeiou_trace\":1,\"abstract\":\"x\"}\n");
        assert_eq!(header_line(&json!({"aeiou_trace": 1})), "{\"aeiou_trace\":1}\n");
    }

    trait With: Sized {
        fn with(self, f: impl FnOnce(&mut Self)) -> Self;
    }
    impl With for Walked {
        fn with(mut self, f: impl FnOnce(&mut Self)) -> Self {
            f(&mut self);
            self
        }
    }
}

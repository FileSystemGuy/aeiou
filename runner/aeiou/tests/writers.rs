//! The size of an `as_written` object other walks write too (rule V4; RC4): ior-hard's one
//! file, read back on several hosts past the reader's own last block, was planned as a read of
//! nothing, and the run stopped there.

use std::path::Path;
use std::process::{Child, Command, Stdio};

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::vm::{run_actor, Op, OpCtx, OpKind, Sink};
use serde_json::{json, Value};

/// Each read's offset and the bytes it is planned to return.
#[derive(Default)]
struct Reads(Vec<(i64, i64)>);

impl<'m, 'a> Sink<'m, 'a> for Reads {
    fn op(&mut self, op: &Op, _: &OpCtx) -> anyhow::Result<()> {
        if op.kind == OpKind::Read {
            self.0.push((op.offset, op.bytes));
        }
        Ok(())
    }
}

fn model(doc: &Value, replicas: i64) -> &'static Model<'static> {
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc.to_string()).unwrap_or_else(|e| panic!("{e:#}\n{doc}"))));
    let cfg: &'static Config = Box::leak(Box::new(Config { seed: 1, replicas, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()))
}

fn doc(body: Value) -> Value {
    json!({"ast": "0.36", "name": "w",
        "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3}},
        "actors": {"a": {"count": {"param": "replicas"}, "body": body}}})
}

fn object(k: Value) -> Value {
    json!({"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": k}}}}})
}

fn write() -> Vec<Value> {
    vec![json!({"open": {"file": {"ref": "f"}, "flags": ["RDWR", "CREAT"]}}), json!({"write": {"file": {"ref": "f"}, "len": 100, "offset": 0}}), json!({"close": {"file": {"ref": "f"}}})]
}

/// `write`, at `offset`.
fn block(offset: Value) -> Vec<Value> {
    let mut v = write();
    v[1]["write"]["offset"] = offset;
    v
}

fn with(first: Value, rest: Vec<Value>) -> Value {
    json!([vec![first], rest].concat())
}

/// Each write's path and end, and each read's path, offset, length, and planned bytes.
#[derive(Default)]
struct Ops {
    ends: Vec<(String, i64)>,
    reads: Vec<(String, i64, i64, i64)>,
}

impl<'m, 'a> Sink<'m, 'a> for Ops {
    fn op(&mut self, op: &Op, _: &OpCtx) -> anyhow::Result<()> {
        match op.kind {
            OpKind::Write => self.ends.push((op.path.to_string(), op.offset + op.len)),
            OpKind::Read => self.reads.push((op.path.to_string(), op.offset, op.len, op.bytes)),
            _ => {}
        }
        Ok(())
    }
}

/// Every instance of `doc` walked: each read's planned bytes, and those there are when every
/// write of every instance is made.
fn planned_and_there(doc: &Value) -> Vec<(i64, i64)> {
    let m = model(doc, 1);
    let ops: Vec<Ops> = aeiou::vm::actor_counts(m).unwrap().into_iter().flat_map(|(name, n)| (0..n).map(move |id| run_actor(m, name, id, n, Ops::default()).unwrap())).collect();
    let size = |p: &str| ops.iter().flat_map(|o| &o.ends).filter(|e| e.0 == p).map(|e| e.1).max().unwrap();
    ops.iter().flat_map(|o| &o.reads).map(|(p, off, len, bytes)| (*bytes, (size(p) - off).clamp(0, *len))).collect()
}

/// Actors `a`, `b`, ..., each with its instances and its body, over one `as_written` namespace of
/// two fields.
fn two_fields(actors: Vec<(i64, Vec<Value>)>) -> Value {
    let actors: serde_json::Map<String, Value> = actors.into_iter().enumerate().map(|(i, (n, body))| (["a", "b"][i].into(), json!({"count": n, "body": body}))).collect();
    json!({"ast": "0.36", "name": "w", "namespaces": {"o": {"pattern": "o/{kind}-{k}", "fields": {"kind": "int", "k": "int"}, "size": "as_written", "seed": 3}}, "actors": actors})
}

/// A write of the object `(kind, k)`, bound to `f`, by `op` between its open and its close.
fn on(f: &str, kind: i64, k: &Value, op: Vec<Value>) -> Vec<Value> {
    let file = json!({"ref": f});
    let op = op.into_iter().map(|mut o| {
        o.as_object_mut().unwrap().values_mut().for_each(|v| v["file"] = file.clone());
        o
    });
    let mut v = vec![json!({"let": {"name": f, "value": {"object": {"namespace": "o", "fields": {"kind": kind, "k": k}}}}}), json!({"open": {"file": file, "flags": ["RDWR", "CREAT"]}})];
    v.extend(op);
    v.push(json!({"close": {"file": file}}));
    v
}

fn put(len: Value, offset: Value) -> Vec<Value> {
    vec![json!({"write": {"len": len, "offset": offset}})]
}

fn get(offset: i64, len: i64) -> Vec<Value> {
    vec![json!({"read": {"len": len, "offset": offset}})]
}

/// A namespace written by several statements whose names never meet: each file ends where its own
/// writer ends it (round 3's own bug: such a read was planned whole, and the run stopped there).
#[test]
fn a_read_ends_at_its_own_file_s_end_whoever_writes_the_others() {
    let id = json!({"actor": "id"});
    let data = || [on("f", 0, &id, put(json!(150), json!(0))), on("g", 0, &id, get(100, 100))].concat();
    let one = |b: Vec<Value>| two_fields(vec![(3, b)]);
    for (what, doc) in [
        ("another actor's files", two_fields(vec![(3, data()), (3, on("h", 1, &id, put(json!(900), json!(0))))])),
        ("rank 0's metadata", one([data(), vec![json!({"cond": {"if": {"eq": [id, 0]}, "then": on("h", 1, &json!(0), put(json!(900), json!(0)))}})]].concat())),
        ("a second file each", one([data(), on("h", 1, &id, put(json!(900), json!(0)))].concat())),
        ("one name for all, of another kind", one([data(), on("h", 1, &json!(7), put(json!(900), json!({"mul": [id, 900]})))].concat())),
    ] {
        assert_eq!(planned_and_there(&doc), [(50, 50); 3], "{what}");
    }
}

/// What another actor writes after a barrier the read stands before is not there to be read.
#[test]
fn a_read_before_a_barrier_is_not_of_what_is_written_after_it() {
    let (id, wait) = (json!({"actor": "id"}), json!({"barrier": {"scope": "global"}}));
    let mine = || [on("f", 0, &id, put(json!(150), json!(0))), on("g", 0, &id, get(100, 100))].concat();
    let further = |f: &str| on(f, 0, &id, put(json!(100), json!(150)));
    let bytes = |doc: Value| planned_and_there(&doc).iter().map(|b| b.0).collect::<Vec<_>>();
    assert_eq!(bytes(two_fields(vec![(2, [mine(), vec![wait.clone()]].concat()), (2, [vec![wait.clone()], further("h")].concat())])), [50, 50]);
    assert_eq!(bytes(two_fields(vec![(2, [vec![wait.clone()], mine()].concat()), (2, [further("h"), vec![wait.clone()]].concat())])), [100, 100]);
    // a later statement of the same actor's
    let rest = json!({"cond": {"if": {"eq": [id, 0]}, "then": on("h", 0, &json!(1), put(json!(100), json!(150)))}});
    assert_eq!(bytes(two_fields(vec![(2, [mine(), vec![wait.clone(), rest]].concat())])), [50, 50]);
}

/// Two or three statements that write, of one actor or two, their names, offsets, lengths, loops,
/// lanes, and conditions drawn, and after them a read of one's file past its walk's own end: what
/// it is planned to return is what every instance's writes, walked, leave there.
#[test]
fn a_read_returns_what_every_instance_wrote() {
    let mut x = 88172645463325252u64;
    let mut draw = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let (id, n) = (json!({"actor": "id"}), json!({"actor": "count"}));
    let (mut shared, mut alone) = (0, 0);
    for case in 0..400 {
        let actors = 1 + draw(2);
        let counts: Vec<i64> = (0..actors).map(|_| 1 + draw(4) as i64).collect();
        let mut bodies: Vec<Vec<Value>> = vec![vec![]; actors];
        let sites = 2 + draw(2);
        let read = draw(sites);
        let mut last = None;
        for j in 0..sites {
            let (looped, lanes) = (draw(2) == 0, j != read && draw(4) == 0);
            let i = |w: &str| json!({"index": format!("i{j}{w}")});
            let mut names = vec![json!(0), json!(3), id.clone(), json!({"add": [id, 1]}), json!({"div": [id, 2]}), json!({"mod": [id, 2]}), json!({"mod": [{"add": [id, 1]}, n]})];
            let mut offsets = vec![json!(0), json!(100), json!({"mul": [id, 100]}), json!({"add": [50, {"mul": [id, 70]}]})];
            if looped {
                names.push(i(""));
                offsets.extend([json!({"mul": [i(""), 100]}), json!({"mul": [{"add": [{"mul": [i(""), n]}, id]}, 100]})]);
            }
            if lanes {
                offsets.push(json!({"mul": [{"index": format!("p{j}")}, 300]}));
            }
            let (k, offset) = (names[draw(names.len())].clone(), offsets[draw(offsets.len())].clone());
            let len = [json!(100), json!(40), json!({"mul": [{"add": [id, 1]}, 30]})][draw(3)].clone();
            let write = match draw(4) {
                0 => vec![json!({"lseek": {"offset": offset, "whence": "SET"}}), json!({"write": {"len": len}})],
                1 => vec![json!({"write": {"len": len, "repeat": 2}})],
                _ => put(len, offset),
            };
            let (kind, times, when) = (draw(3) as i64 / 2, 1 + draw(4), draw(9));
            let around = |body: Vec<Value>, w: &str| {
                let mut b = body;
                if looped {
                    b = vec![json!({"loop": {"index": format!("i{j}{w}"), "to": times, "body": b}})];
                }
                if lanes {
                    b = vec![json!({"parallel": {"index": format!("p{j}{w}"), "width": 2, "body": b}})];
                }
                let test = [json!({"eq": [id, 0]}), json!({"eq": [id, 1]}), json!({"lt": [id, 2]}), json!({"ne": [id, 0]}), json!({"ge": [id, 1]})];
                test.get(when).map_or(b.clone(), |t| vec![json!({"cond": {"if": t, "then": b}})])
            };
            let a = draw(actors);
            bodies[a].extend(around(on(&format!("f{j}"), kind, &k, write), ""));
            if j == read {
                let k: Value = serde_json::from_str(&k.to_string().replace(&format!("\"i{j}\""), &format!("\"i{j}r\""))).unwrap();
                last = Some((a, around(on("r", kind, &k, get([0, 50, 100][draw(3)], [200, 500, 2000][draw(3)])), "r")));
            }
        }
        let (a, read) = last.unwrap();
        bodies.iter_mut().for_each(|b| b.push(json!({"barrier": {"scope": "global"}})));
        bodies[a].extend(read);
        let doc = two_fields(counts.into_iter().zip(bodies).collect());
        for (planned, there) in planned_and_there(&doc) {
            assert_eq!(planned, there, "case {case}: {doc}");
            if there == 0 { alone += 1 } else { shared += 1 }
        }
    }
    assert!(shared > 500 && alone > 20, "{shared} {alone}");
}

#[test]
fn an_objects_writers_are_read_off_the_document() {
    let id = json!({"actor": "id"});
    let guarded = |test: Value| json!([object(json!(7)), {"cond": {"if": test, "then": write()}}]);
    let own = |k: Value| with(object(k), write());
    let lanes = |k: Value| json!([{"parallel": {"index": "p", "width": 2, "body": with(object(k), write())}}]);
    // the size of the object instance 1 names, of which it wrote 100 bytes
    let size = |body: Value, k: i64, n: i64| {
        let (m, k) = (model(&doc(body), n), aeiou::eval::Value::Int(k));
        m.writers.others(0, "a", 1, &|_| Some(&k)).size(100, || aeiou::writers::Place::END)
    };
    for (what, body, k, want) in [
        ("one name for all, written alike", own(json!(7)), 7, Some(100)),
        ("one name for all, each its block", with(object(json!(7)), block(json!({"mul": [id, 100]}))), 7, Some(400)),
        ("one name for all, each its block, stepped", with(object(json!(7)), vec![json!({"loop": {"index": "s", "to": 7, "step": 3, "body": block(json!({"mul": [{"add": [{"mul": [{"index": "s"}, 4]}, id]}, 100]}))}})]), 7, Some(2800)),
        ("a name of its own", own(id.clone()), 1, Some(100)),
        ("the neighbour's", own(json!({"mod": [{"add": [id, 1]}, {"param": "replicas"}]})), 2, Some(100)),
        ("a file a pair", with(object(json!({"div": [id, 2]})), block(json!({"mul": [id, 100]}))), 0, Some(200)),
        ("a file of every other", with(object(json!({"mod": [id, 2]})), block(json!({"mul": [id, 100]}))), 1, Some(400)),
        ("rank 0 alone", guarded(json!({"eq": [id, 0]})), 7, Some(100)),
        ("two ranks, one each", json!([object(json!(7)), {"cond": {"if": {"eq": [id, 0]}, "then": write()}}, {"cond": {"if": {"eq": [id, 1]}, "then": block(json!(300))}}]), 7, Some(100)),
        ("two ranks, the other further", json!([object(json!(7)), {"cond": {"if": {"eq": [id, 1]}, "then": write()}}, {"cond": {"if": {"eq": [id, 0]}, "then": block(json!(300))}}]), 7, Some(400)),
        ("a lane's own", lanes(json!({"add": [{"mul": [id, 2]}, {"index": "p"}]})), 3, Some(100)),
        ("a step's, each its block", json!([{"loop": {"index": "s", "to": 3, "body": with(object(json!({"index": "s"})), block(id.clone()))}}]), 2, Some(103)),
        ("each where a draw says", with(object(json!(7)), block(json!({"draw": {"uniform": {"lo": 0, "hi": 900}}}))), 7, None),
        ("a name not shown to be one", own(json!({"min": [{"mul": [id, id]}, 7]})), 7, Some(100)),
        ("none written", json!([object(json!(7))]), 7, Some(100)),
    ] {
        assert_eq!(size(body, k, 4), want, "{what}");
    }
    // one instance is one writer, whatever the name
    assert_eq!(size(with(object(json!(7)), block(json!({"mul": [{"add": [id, 3]}, 100]}))), 7, 1), Some(100));
}

/// The committed ior-hard as `dry-run` plans it for `ranks` hosts: its line of ops and bytes.
fn planned(ranks: &str) -> String {
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .arg("dry-run").arg(crate::common::workload_ast("ior_hard.ast.json"))
        .args(["--param", "segments=40", "--replicas", "6", "--ranks", ranks]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let out = String::from_utf8(o.stdout).unwrap();
    out.lines().find(|l| l.starts_with("  ops ")).unwrap().to_string()
}

#[test]
fn ior_hard_reads_back_all_it_wrote_on_any_number_of_hosts() {
    let one = planned("1");
    assert!(one.contains("read 10.76 MiB  written 10.76 MiB"), "{one}");          // 6 × 40 × 47,008 bytes
    for ranks in ["2", "3", "6"] {
        assert_eq!(planned(ranks), one, "{ranks} hosts");
    }
}

#[test]
fn ior_hard_runs_on_two_hosts() {
    let dir = crate::common::tmpdir("writers", "ior-hard");
    let res = crate::common::results("writers", "ior-hard");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let ast = crate::common::workload_ast("ior_hard.ast.json");
    let host = |r: usize| -> Child {
        let root: &Path = &dir;
        Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&ast).arg("--root").arg(root)
            .args(["--param", "segments=5", "--replicas", "4", "--ranks", "2", "--rank", &r.to_string(), "--coordinator", &format!("127.0.0.1:{port}"), "--no-drop-caches"])
            .args(["--results", &res.prefix().display().to_string()])
            .env_remove("AEIOU_CONFIG").stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
    };
    let hosts = [host(0), host(1)];
    for h in hosts {
        let o = h.wait_with_output().unwrap();
        assert!(o.status.success(), "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    }
}

/// A read that states its length: at the end of a file one instance writes, what is there; past
/// the reader's own writes to one that others write, what it asks for, repeated or not.
#[test]
fn a_stated_read_past_its_own_writes_is_whole_where_others_write() {
    let reads = |k: Value, at: Value| {
        let body = json!([object(k), {"open": {"file": {"ref": "f"}, "flags": ["RDWR", "CREAT"]}}, {"write": {"file": {"ref": "f"}, "len": 100, "offset": at}},
            {"read": {"file": {"ref": "f"}, "len": 80, "offset": 50}}, {"read": {"file": {"ref": "f"}, "len": 80, "offset": 10, "repeat": 2}}, {"close": {"file": {"ref": "f"}}}]);
        run_actor(model(&doc(body), 4), "a", 0, 4, Reads::default()).unwrap().0
    };
    assert_eq!(reads(json!({"actor": "id"}), json!(0)), [(50, 50), (10, 80), (90, 10)]);
    assert_eq!(reads(json!(7), json!(0)), [(50, 50), (10, 80), (90, 10)]);            // every instance's end is one
    assert_eq!(reads(json!(7), json!({"mul": [{"actor": "id"}, 100]})), [(50, 80), (10, 80), (90, 80)]);
    assert_eq!(reads(json!(7), json!({"mul": [{"actor": "id"}, 20]})), [(50, 80), (10, 80), (90, 70)]);  // to 160, the furthest's
}

/// Where every instance writes the one object, its size is the furthest one's end, where the
/// document says it: a walk's own where all write alike, another's where a block or a length is
/// its instance's. Where the end may be anyone's and is not known (a position that differs, an
/// append, a truncation), the size is refused.
#[test]
fn a_shared_object_s_size_is_the_furthest_writer_s_and_refused_where_that_is_not_known() {
    let f = json!({"ref": "f"});
    let run = |k: Value, flags: Value, written: Vec<Value>, op: &Value| {
        let mut body = vec![object(k), json!({"open": {"file": f, "flags": flags}})];
        body.extend(written);
        body.extend([op.clone(), json!({"close": {"file": f}})]);
        run_actor(model(&doc(json!(body)), 4), "a", 1, 4, Reads::default()).map(|r| r.0).map_err(|e| format!("{e:#}"))
    };
    let (id, rw) = (json!({"actor": "id"}), json!(["RDWR", "CREAT"]));
    let w = |mut v: Value| {
        v["file"] = f.clone();
        json!({"write": v})
    };
    let eof = json!({"read": {"file": f, "len": 80, "offset": 0, "repeat": "until_eof"}});
    let ops = [(eof.clone(), "until_eof on `o/7`"), (json!({"lseek": {"file": f, "offset": 0, "whence": "END"}}), "lseek END on `o/7`"),
        (json!({"compute": {"ns": {"size": f}}}), "size of `o/7`")];
    let whole = [w(json!({"len": 100, "offset": 0})), w(json!({"len": 100, "repeat": 2}))];
    let plus = |v: Value| -> Vec<Value> { whole.iter().cloned().chain([v]).collect() };
    let seek = json!({"lseek": {"file": f, "offset": id, "whence": "SET"}});
    let bytes = |written: Vec<Value>| run(json!(7), rw.clone(), written, &eof).unwrap().iter().map(|r| r.1).sum::<i64>();
    // where each writes to an end of its own, and it is read off the document
    assert_eq!(bytes(whole.to_vec()), 200);
    assert_eq!(bytes(vec![w(json!({"len": 100, "offset": id}))]), 103);
    assert_eq!(bytes(plus(w(json!({"len": {"add": [id, 1]}, "offset": 0})))), 200);
    assert_eq!(bytes(plus(w(json!({"len": {"add": [id, 1]}, "offset": 250})))), 254);
    for (op, what) in &ops {
        for alike in [whole.to_vec(), plus(json!({"ftruncate": {"file": f, "len": 150}})), plus(json!({"read": {"file": f, "len": 10, "offset": id}})), plus(w(json!({"len": 100, "offset": id})))] {
            run(json!(7), rw.clone(), alike, op).unwrap();
        }
        let mut seeks = vec![seek.clone(), json!({"fstat": {"file": f}})];
        seeks.extend([whole[1].clone()]);
        for (flags, unlike) in [
            (rw.clone(), plus(w(json!({"len": 100, "repeat": id})))),
            (rw.clone(), plus(json!({"ftruncate": {"file": f, "len": id}}))),
            (rw.clone(), seeks),
            (json!(["RDWR", "CREAT", "APPEND"]), vec![w(json!({"len": 100}))]),
            // an offset it states is not where it goes (RC5)
            (json!(["RDWR", "CREAT", "APPEND"]), vec![w(json!({"len": 100, "offset": 0}))]),
        ] {
            let e = run(json!(7), flags.clone(), unlike.clone(), op).unwrap_err();
            assert!(e.contains(what) && e.contains("every instance writes this as_written object"), "{unlike:?}: {e}");
            run(id.clone(), flags, unlike, op).unwrap();
        }
    }
    assert_eq!(run(json!(7), rw, whole.to_vec(), &eof).unwrap(), [(0, 80), (80, 80), (160, 40), (200, 0)]);
}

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
        use aeiou::writers::{Field, Moment, Named, Place, Reader};
        let o = Named { ns: 0, fields: [Some(Field::Int(k))].into() };
        model(&doc(body), n).writers.size(&o, 100, &Reader { actor: "a", me: 1.min(n - 1), now: Moment { at: Place::END, around: &[] }, cut: None }).end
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

/// A lane's file read back by the walk that forked it, whatever the number of lanes, and one a
/// condition's lane alone writes: never planned empty without a word (RC5).
#[test]
fn a_lane_s_file_is_read_back_whole_by_its_parent() {
    let f = || json!({"ref": "f"});
    let g = |k: Value| json!({"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": k}}}}});
    let read = |k: Value| json!([g(k), {"open": {"file": {"ref": "g"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "g"}, "len": 4096, "offset": 0}}, {"close": {"file": {"ref": "g"}}}]);
    let made = |k: Value| json!([object(k), {"open": {"file": f(), "flags": ["RDWR", "CREAT", "TRUNC"]}}, {"write": {"file": f(), "len": 4096, "offset": 0}}, {"close": {"file": f()}}]);
    for width in 1..4 {
        // a file a lane, all read back in a loop
        let each = json!([{"parallel": {"index": "p", "width": width, "body": made(json!({"index": "p"}))}}, {"loop": {"index": "i", "to": width, "body": read(json!({"index": "i"}))}}]);
        // the first lane alone writes
        let first = json!([{"parallel": {"index": "p", "width": width, "body": [{"cond": {"if": {"eq": [{"index": "p"}, 0]}, "then": made(json!(0))}}]}}, {"loop": {"index": "i", "to": 1, "body": read(json!(0))}}]);
        for (body, n) in [(each, width), (first, 1)] {
            let m = model(&doc(body), 1);
            assert_eq!(run_actor(m, "a", 0, 1, Reads::default()).unwrap().0, vec![(0, 4096); n], "width {width}");
            assert!(m.writers.unsure().is_empty(), "{:?}", m.writers.unsure());
        }
    }
}

/// A file a lane empties is shorter than its parent's own writes: said, of a read inside them too,
/// and not of one before the lane, nor of a lane that empties a file nothing was written to.
#[test]
fn a_lane_that_empties_a_file_leaves_its_size_not_sure() {
    let f = || json!({"ref": "f"});
    let open = |flags: Value| json!({"open": {"file": f(), "flags": flags}});
    let (write, read) = (json!({"write": {"file": f(), "len": 100, "offset": 0}}), json!({"read": {"file": f(), "len": 50, "offset": 0}}));
    let (trunc, made) = (open(json!(["RDWR", "CREAT", "TRUNC"])), open(json!(["RDWR", "CREAT"])));
    let lane = |body: Vec<Value>| json!({"parallel": {"index": "p", "width": 1, "body": body}});
    for (what, body, sure) in [
        ("emptied after the write", vec![made.clone(), write.clone(), lane(vec![trunc.clone()]), read.clone()], false),
        ("cut after the write", vec![made.clone(), write.clone(), lane(vec![json!({"ftruncate": {"file": f(), "len": 10}})]), read.clone()], false),
        ("read before", vec![made.clone(), write.clone(), read.clone(), lane(vec![trunc.clone()])], true),
        ("made by the lane", vec![lane(vec![trunc.clone(), write.clone()]), made.clone(), read.clone()], true),
    ] {
        let m = model(&doc(with(object(json!(7)), body)), 1);
        assert_eq!(run_actor(m, "a", 0, 1, Reads::default()).unwrap().0, [(0, 50)], "{what}");
        assert_eq!(m.writers.unsure().is_empty(), sure, "{what}: {:?}", m.writers.unsure());
    }
}

/// A name taken away and made again is a new file: what a lane wrote to the one before is not in
/// it, though the walk that made it again wrote nothing to the first (RC5: a read of it was planned
/// to return the lane's bytes, and the run stopped there).
#[test]
fn a_file_made_again_holds_nothing_a_lane_wrote_to_the_one_before() {
    let (f, g) = (json!({"ref": "f"}), json!({"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 8}}}}}));
    let open = json!({"open": {"file": f, "flags": ["RDWR", "CREAT"]}});
    let write = |len: i64| json!({"write": {"file": f, "len": len, "offset": 0}});
    let lane = |p: &str| json!({"parallel": {"index": p, "width": 1, "body": [open, write(100), {"close": {"file": f}}]}});
    let read = json!({"read": {"file": f, "len": 5000, "offset": 0}});
    for away in [json!({"unlink": {"file": f}}), json!({"rename": {"from": f, "to": {"ref": "g"}}})] {
        // (and a lane's write after it is)
        for (last, want) in [(vec![], 10), (vec![lane("q")], 100)] {
            let body = [vec![g.clone(), lane("p"), away.clone(), open.clone(), write(10)], last, vec![read.clone()]].concat();
            let m = model(&doc(with(object(json!(7)), body)), 1);
            assert_eq!(run_actor(m, "a", 0, 1, Reads::default()).unwrap().0, [(0, want)], "{away}");
            assert!(m.writers.unsure().is_empty(), "{:?}", m.writers.unsure());
        }
    }
}

/// A small document's statements, for one file each of two: what the oracle runs and what is
/// written as an abstract.
#[derive(Clone, Debug)]
enum St {
    Write { f: usize, len: i64, by: Vec<(usize, i64)>, at: i64 },
    Cut { f: usize, len: i64 },
    Trunc { f: usize },
    /// Its name removed and made again, with 5 bytes, by the one walk there is.
    Remade { f: usize },
    /// A range of `len` reserved or inserted: `KEEP_SIZE`, none, or `INSERT_RANGE`.
    Alloc { f: usize, off: i64, len: i64, mode: Option<&'static str> },
    Read { f: usize, eof: bool, site: usize },
    /// The index's number, how often, and whether its turns are lanes.
    Turns { i: usize, n: i64, lanes: bool, body: Vec<St> },
    /// The body where index `i` (the instance for `None`) is `v`.
    When { i: Option<usize>, v: i64, body: Vec<St> },
    Wait,
}

/// The file's sizes as the statements run, lanes one after another, forward or backward, and
/// instances likewise between two barriers.
struct Truth {
    size: [i64; 2],
    /// The second file is opened with `APPEND`.
    append: bool,
    back: bool,
    /// By the read's site, the instance, and the indices around it: the size it found, or `None`
    /// where what it finds is any of several.
    found: std::collections::BTreeMap<(usize, i64, Vec<i64>), Option<i64>>,
    /// Where the walks are, and where each was at what changed a file's size, and whether that
    /// was a cut.
    on: Vec<Step>,
    did: Vec<(usize, bool, Vec<Step>)>,
    #[allow(clippy::type_complexity)]
    reads: Vec<(usize, (usize, i64, Vec<i64>), Vec<Step>)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Step {
    /// A part, a statement, or a loop's turn.
    Next(i64),
    /// An instance or a lane.
    Beside(i64),
}

/// Whether two statements ran beside one another.
fn beside(a: &[Step], b: &[Step]) -> bool {
    a.iter().zip(b).find(|(a, b)| a != b).is_some_and(|(a, _)| matches!(a, Step::Beside(_)))
}

impl Truth {
    fn run(&mut self, me: i64, body: &[St], at: &mut Vec<(usize, i64)>) {
        for (n, s) in body.iter().enumerate() {
            self.on.push(Step::Next(n as i64));
            if let St::Write { f, .. } | St::Cut { f, .. } | St::Trunc { f } | St::Remade { f } | St::Alloc { f, .. } = s {
                self.did.push((*f, !matches!(s, St::Write { .. }), self.on.clone()));
            }
            let v = |i: usize| at.iter().find(|x| x.0 == i).unwrap().1;
            match s {
                St::Write { len: 0, .. } | St::Alloc { mode: Some("KEEP_SIZE"), .. } => {}
                St::Write { f: 1, len, .. } if self.append => self.size[1] += len,
                St::Alloc { f, off, len, mode: None } => self.size[*f] = self.size[*f].max(off + len),
                St::Alloc { f, len, .. } => self.size[*f] += len,
                St::Write { f, len, by, at } => self.size[*f] = self.size[*f].max(at + by.iter().map(|(i, k)| if *i == 99 { me * k } else { v(*i) * k }).sum::<i64>() + len),
                St::Cut { f, len } => self.size[*f] = *len,
                St::Trunc { f } => self.size[*f] = 0,
                St::Remade { f } => self.size[*f] = 5,
                St::Read { f, site, .. } => {
                    let did: Vec<_> = self.did.iter().filter(|d| d.0 == *f).collect();
                    let either = did.iter().enumerate().any(|(i, a)| did[..i].iter().any(|b| (a.1 || b.1) && beside(&a.2, &b.2)));
                    self.reads.push((*f, (*site, me, at.iter().map(|x| x.1).collect()), self.on.clone()));
                    self.found.insert((*site, me, at.iter().map(|x| x.1).collect()), (!either).then_some(self.size[*f]));
                }
                St::Turns { i, n, lanes, body } => {
                    for k in 0..*n {
                        let k = if *lanes && self.back { n - 1 - k } else { k };
                        at.push((*i, k));
                        self.on.push(if *lanes { Step::Beside(k) } else { Step::Next(k) });
                        self.run(me, body, at);
                        self.on.pop();
                        at.pop();
                    }
                }
                St::When { i, v: want, body } => {
                    if i.map_or(me, v) == *want {
                        self.run(me, body, at);
                    }
                }
                St::Wait => {}
            }
            self.on.pop();
        }
    }
}

/// The draws, and whether they are of every statement.
struct Draw(u64, bool);

impl Draw {
    fn of(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    /// Statements under the indices `around`; `next` numbers the indices and the reads.
    fn body(&mut self, depth: usize, around: &[usize], many: bool, alone: bool, next: &mut (usize, usize)) -> Vec<St> {
        let mut out = Vec::new();
        for _ in 0..1 + self.of(3) {
            let f = (self.of(if self.1 { 2 } else { 4 }) == 0) as usize;
            if self.1 && self.of(4) == 0 {
                out.push(match self.of(7) {
                    0 => St::Write { f, len: 0, by: vec![], at: 200 },
                    1..=4 if !many && alone => St::Remade { f },
                    _ => St::Alloc { f, off: [0, 40][self.of(2)], len: [10, 50][self.of(2)], mode: [None, Some("KEEP_SIZE"), Some("INSERT_RANGE")][self.of(3)] },
                });
                if let Some(St::Remade { .. }) = out.last() {
                    next.1 += 1;
                    out.push(St::Read { f, eof: self.of(2) == 0, site: next.1 });
                }
                continue;
            }
            out.push(match self.of(if depth < 3 { 12 } else { 7 }) {
                0..=2 => {
                    let mut by: Vec<(usize, i64)> = around.iter().filter(|_| self.of(3) > 0).copied().collect::<Vec<_>>().into_iter().map(|i| (i, [10, 30, 70][self.of(3)])).collect();
                    if many && self.of(2) == 0 {
                        by.push((99, 40));
                    }
                    St::Write { f, len: [5, 10, 25][self.of(3)], by, at: [0, 0, 20][self.of(3)] }
                }
                3 => St::Cut { f, len: [0, 15, 60][self.of(3)] },
                4 if !many => St::Trunc { f },
                4..=6 => {
                    next.1 += 1;
                    St::Read { f, eof: self.of(2) == 0, site: next.1 }
                }
                7..=10 => {
                    let i = next.0;
                    next.0 += 1;
                    let inner: Vec<usize> = around.iter().copied().chain([i]).collect();
                    let (n, lanes) = (self.of(4) as i64, self.of(3) > 0);
                    St::Turns { i, n, lanes, body: self.body(depth + 1, &inner, many, alone && !lanes, next) }
                }
                _ => {
                    let i = if around.is_empty() || many && self.of(2) == 0 { None } else { Some(around[self.of(around.len())]) };
                    St::When { i, v: self.of(3) as i64, body: self.body(depth + 1, around, many, alone, next) }
                }
            });
        }
        out
    }
}

fn index(i: usize) -> Value {
    if i == 99 { json!({"actor": "id"}) } else { json!({"index": format!("i{i}")}) }
}

fn nodes(body: &[St], append: bool) -> Vec<Value> {
    let r = |f: &usize| json!({"ref": format!("f{f}")});
    let open = |f: &usize, trunc: bool| {
        let more = [("TRUNC", trunc), ("APPEND", append && *f == 1)];
        let flags: Vec<&str> = ["RDWR", "CREAT"].into_iter().chain(more.iter().filter(|m| m.1).map(|m| m.0)).collect();
        json!({"open": {"file": r(f), "flags": flags}})
    };
    body.iter().flat_map(|s| vec![match s {
        St::Remade { f } => return vec![json!({"unlink": {"file": r(f)}}), open(f, false), json!({"write": {"file": r(f), "len": 5, "offset": 0}})],
        St::Alloc { f, off, len, mode } => json!({"fallocate": {"file": r(f), "offset": off, "len": len, "mode": mode.iter().collect::<Vec<_>>()}}),
        St::Write { f, len, by, at } => json!({"write": {"file": r(f), "len": len, "offset": by.iter().fold(json!(at), |e, (i, k)| json!({"add": [e, {"mul": [index(*i), k]}]}))}}),
        St::Cut { f, len } => json!({"ftruncate": {"file": r(f), "len": len}}),
        St::Trunc { f } => open(f, true),
        // the site is in the length, so an op says which read it is
        St::Read { f, eof: true, site } => json!({"read": {"file": r(f), "len": 1_000_000 + site, "offset": 0, "repeat": "until_eof"}}),
        St::Read { f, eof: false, site } => json!({"read": {"file": r(f), "len": 1_000_000 + site, "offset": 0}}),
        St::Turns { i, n, lanes: true, body } => json!({"parallel": {"index": format!("i{i}"), "width": n, "body": nodes(body, append)}}),
        St::Turns { i, n, lanes: false, body } => json!({"loop": {"index": format!("i{i}"), "to": n, "body": nodes(body, append)}}),
        St::When { i, v, body } => json!({"cond": {"if": {"eq": [index(i.unwrap_or(99)), v]}, "then": nodes(body, append)}}),
        St::Wait => json!({"barrier": {"scope": "global"}}),
    }]).collect()
}

/// Every read's length stated.
fn stated(v: &mut Value) {
    match v {
        Value::Object(o) => {
            if o.get("repeat").is_some_and(|r| r == "until_eof") {
                o.remove("repeat");
            }
            o.values_mut().for_each(stated);
        }
        Value::Array(a) => a.iter_mut().for_each(stated),
        _ => {}
    }
}

/// By the read's site, the instance, and the indices: the bytes planned at offset 0.
#[derive(Default)]
struct Planned(std::collections::BTreeMap<(usize, i64, Vec<i64>), i64>);

impl<'m, 'a> Sink<'m, 'a> for Planned {
    fn op(&mut self, op: &Op, c: &OpCtx) -> anyhow::Result<()> {
        if op.kind == OpKind::Read && op.offset == 0 {
            // of an `until_eof` on an empty file the one read
            self.0.entry(((op.len - 1_000_000) as usize, c.actor, c.indices.to_vec())).or_insert(op.bytes);
        }
        Ok(())
    }
}

/// What `Writers::size` must decide, against files written by brute force: small documents of
/// loops, lanes (none, one, or more, one in another), conditions, truncations, and one instance
/// or several between barriers. A read whose size does not hang on which lane or instance came
/// first is planned as it will be found, or the plan says that it is not sure; and one planned
/// wrong without a word is the bug this is here for (RC5: a `parallel` of one lane, and a lane a
/// condition chose, were taken for the reader's own writes: planned to return nothing).
#[test]
fn a_read_is_planned_as_it_is_found_or_the_plan_says_it_is_not_sure() {
    for wide in [false, true] {
    let mut d = Draw(0x9E3779B97F4A7C15, wide);
    let (mut right, mut said, mut open, mut shared, mut racy) = (0, 0, 0, 0, 0);
    let cases: usize = std::env::var("AEIOU_TEST_WRITERS").ok().map_or(3000, |n| n.parse().unwrap());
    for case in 0..cases {
        let count = [1, 1, 2, 3][d.of(4)];
        let append = wide && d.of(3) == 0;
        let mut next = (0, 0);
        let mut parts: Vec<Vec<St>> = Vec::new();
        for _ in 0..if count > 1 { 2 } else { 1 } {
            parts.push(d.body(0, &[], count > 1, true, &mut next));
            parts.push(vec![St::Wait]);
        }
        let mut found = Vec::new();
        for back in [false, true] {
            let mut t = Truth { size: [0; 2], append, back, found: Default::default(), on: vec![], did: vec![], reads: vec![] };
            for (i, p) in parts.iter().enumerate() {
                for k in 0..count {
                    let k = if back { count - 1 - k } else { k };
                    t.on = vec![Step::Next(i as i64), Step::Beside(k)];
                    t.run(k, p, &mut Vec::new());
                }
            }
            for (f, key, on) in std::mem::take(&mut t.reads) {
                if t.did.iter().any(|d| d.0 == f && beside(&d.2, &on)) {
                    t.found.insert(key, None);
                }
            }
            found.push(t.found);
        }
        let mut body = Vec::new();
        for f in 0..2 {
            body.push(json!({"let": {"name": format!("f{f}"), "value": {"object": {"namespace": "o", "fields": {"k": f}}}}}));
            // one instance's file is there empty, and its walk knows it; every instance's is made by each
            body.extend(nodes(&[St::Trunc { f }], append));
        }
        body.push(json!({"barrier": {"scope": "global"}}));
        body.extend(nodes(&parts.concat(), append));
        let mut doc = doc(json!(body));
        doc["actors"]["a"]["count"] = json!(count);
        // V4: `until_eof` is for a handle the document writes through
        if aeiou::load_str(&doc.to_string()).is_err_and(|e| format!("{e:#}").contains("until_eof on an as_written object needs")) {
            stated(&mut doc);
        }
        let m = model(&doc, 1);
        let mut planned = Planned::default();
        let mut refused = false;
        for id in 0..count {
            match run_actor(m, "a", id, count, Planned::default()) {
                Ok(p) => planned.0.extend(p.0),
                Err(e) if format!("{e:#}").contains("every instance writes this as_written object") => refused = true,
                Err(e) => panic!("{e:#}\n{doc}"),
            }
        }
        let unsure = m.writers.unsure();
        for (k, bytes) in planned.0 {
            let (a, b) = (found[0][&k], found[1][&k]);
            let Some(a) = a.filter(|_| a == b) else {
                racy += 1; // whichever comes first
                continue;
            };
            // a size no walk can know, of a read that states its length: the read asks for all
            let whole = bytes == 1_000_000 + k.0 as i64;
            if bytes == a {
                right += 1;
                shared += (a > 0) as usize;
            } else if whole && count > 1 {
                open += 1;
            } else {
                assert!(!unsure.is_empty(), "case {case}, read {k:?} planned {bytes}, found {a}: {doc}");
                said += 1;
            }
        }
        let _ = refused;
    }
    eprintln!("{right} right ({shared} not empty), {said} said not sure, {open} asked whole, {racy} of any of several");
    assert!(shared > cases / if wide { 10 } else { 4 } && said * if wide { 2 } else { 20 } < right && open * if wide { 3 } else { 20 } < right, "{right} {shared} {said} {open}");
    }
}

/// Barriers passed as often as a loop runs are not counted, so whether another actor's write in
/// such a loop is made by now is not known: the plan says so (RC6: it took the writes of every
/// turn as made, 9 MiB read where the run found 6, and said nothing).
#[test]
fn another_actors_writes_between_a_loops_barriers_are_not_taken_as_made() {
    let object = |name: &str| json!({"let": {"name": name, "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}});
    let open = |name: &str| json!({"open": {"file": {"ref": name}, "flags": ["RDWR", "CREAT"]}});
    let wait = json!({"barrier": {"scope": "global"}});
    let mut d = doc(json!([]));
    d["actors"] = json!({
        "writer": {"count": 1, "body": [object("f"), open("f"), {"loop": {"index": "e", "to": 3, "body": [
            {"write": {"file": {"ref": "f"}, "len": 1048576, "offset": {"mul": [{"index": "e"}, 1048576]}}}, wait, wait]}},
            {"close": {"file": {"ref": "f"}}}]},
        "checker": {"count": 1, "body": [object("g"), open("g"), {"loop": {"index": "d", "to": 3, "body": [
            wait, {"write": {"file": {"ref": "g"}, "len": 4096, "offset": 0}},
            {"read": {"file": {"ref": "g"}, "len": 4194304, "offset": 0}}, wait]}},
            {"close": {"file": {"ref": "g"}}}]}});
    let m = model(&d, 1);
    let read = run_actor(m, "checker", 0, 1, Reads::default()).unwrap();
    assert_eq!(read.0.len(), 3);
    assert!(!m.writers.unsure().is_empty(), "planned {:?} with no word", read.0);
}

/// A read of a file another instance or a lane wrote, which the reader wrote nothing to: planned
/// to return all it asks for (V4: it states its length), and said, once a read of the document,
/// where the writes shown end before that (RC7: the dry run said nothing, and the run stopped).
#[test]
fn a_read_past_the_end_others_gave_a_file_is_said_where_the_reader_wrote_nothing() {
    let (f, g) = (json!({"ref": "f"}), json!({"ref": "g"}));
    let wait = json!({"barrier": {"scope": "global"}});
    let write = |len: Value, at: Value| json!([object(json!(7)), {"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": len, "offset": at}}, {"close": {"file": f}}]);
    let rank0 = |len: Value| json!({"cond": {"if": {"eq": [{"actor": "id"}, 0]}, "then": write(len, json!(0))}});
    let lanes = json!({"parallel": {"index": "p", "width": 2, "body": write(json!(2500), json!({"mul": [{"index": "p"}, 2500]}))}});
    let read = |v: Value| {
        let mut r = v;
        r["file"] = g.clone();
        vec![json!({"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 7}}}}}), json!({"open": {"file": g, "flags": ["RDONLY"]}}), json!({"read": r}), json!({"close": {"file": g}})]
    };
    let said = |first: Vec<Value>, reads: Vec<Value>| {
        let m = model(&doc(json!([first, reads].concat())), 2);
        // instance 1 writes nothing of rank 0's file; both read
        let got = run_actor(m, "a", 1, 2, Reads::default()).unwrap().0;
        (got, m.writers.unsure())
    };
    for first in [vec![rank0(json!(5000)), wait.clone()], vec![lanes]] {
        for (r, planned) in [
            (json!({"len": 65536}), vec![(0, 65536)]),
            (json!({"len": 65536, "offset": 4096}), vec![(4096, 65536)]),
            (json!({"len": 4096, "repeat": 2}), vec![(0, 4096), (4096, 4096)]),
        ] {
            let (got, said) = said(first.clone(), read(r.clone()));
            assert_eq!(got, planned, "the plan is as it was: {r}");
            assert!(said.len() == 1 && said[0].starts_with("WARNING: ") && said[0].contains("`o/7`") && said[0].contains("end at byte 5000") && said[0].contains("tate the length"), "{r}: {said:?}");
        }
        // within the end, or of nothing
        for r in [json!({"len": 5000}), json!({"len": 1000, "offset": 4000}), json!({"len": 2500, "repeat": 2}), json!({"len": 0, "offset": 9000}), json!({"len": 9000, "repeat": 0})] {
            assert_eq!(said(first.clone(), read(r.clone())).1, Vec::<String>::new(), "{r}");
        }
        // one read of the document in a loop is one line, two are two
        let one = read(json!({"len": 65536}));
        let two = [&one[..3], &one[2..]].concat();
        for (body, lines) in [(one, 1), (two, 2)] {
            assert_eq!(said(first.clone(), vec![json!({"loop": {"index": "i", "to": 3, "body": body}})]).1.len(), lines);
        }
    }
    // an end the document does not show is not claimed
    let drawn = json!({"draw": {"uniform": {"lo": 1, "hi": 5000}}});
    assert_eq!(said(vec![rank0(drawn), wait], read(json!({"len": 65536}))).1, Vec::<String>::new());
}

/// The run cannot tell a file the storage cut from one that was never so long: its stop says both,
/// the storage first, and speaks of no dataset, nor of what to change in the abstract.
fn stopped_short(out: &str, read: &str) {
    let line = out.lines().find(|l| l.contains("a short read")).unwrap_or_else(|| panic!("{out}"));
    assert!(line.contains(&format!("a short read, {read} bytes: the storage answered short, or")) && line.contains("never as long as the plan"), "{line}");
    assert!(!["dataset", "corpus", "namespace", "tate the length"].iter().any(|w| line.contains(w)), "{line}");
}

/// Files a hook cuts between their writes and their reads, as a storage that loses bytes would: the
/// abstract is right, and nothing says that it is not. Two namespaces of one seed whose names begin
/// alike, the one read of a declared size; a reader that wrote the file; one that did not, and
/// states exactly its writer's length.
#[test]
fn a_file_the_storage_cut_is_not_laid_to_the_abstract() {
    let file = |ns: &str, k: Value| json!({"object": {"namespace": ns, "fields": {"d": "t", "k": k}}});
    let id = json!({"actor": "id"});
    let make = |f: &Value| json!([{"open": {"file": f, "flags": ["WRONLY", "CREAT"], "mode": 420}}, {"write": {"file": f, "len": 5000}}, {"close": {"file": f}}]);
    let list = |v: Value| v.as_array().unwrap().clone();
    let (sized, own, one) = (file("b", id.clone()), file("a", id.clone()), file("a", json!(0)));
    let first = |f: &Value| vec![json!({"cond": {"if": {"eq": [id, 0]}, "then": make(f)}})];
    for (what, f, written, cut) in [("declared", &sized, list(make(&sized)), "b"), ("its own", &own, list(make(&own)), "a"), ("its writer's length", &one, first(&one), "a")] {
        let d = crate::common::tmpdir("writers", "cut");
        let root = d.join("root");
        std::fs::create_dir(&root).unwrap();
        let wait = json!({"barrier": {"scope": "global"}});
        let after = json!([wait, {"hook": {"name": "sync", "scope": "run"}}, wait, {"open": {"file": f, "flags": ["RDONLY"]}}, {"read": {"file": f, "len": 5000}}, {"close": {"file": f}}]);
        // (each namespace is written by someone, so that both are of the document)
        let other = if cut == "a" { file("b", json!(9)) } else { file("a", json!(9)) };
        let (fields, body) = (json!({"d": "str", "k": "int"}), [written, first(&other), list(after)].concat());
        let ast = json!({"ast": "0.41", "name": "w",
            "namespaces": {"a": {"pattern": "{d}a{k}", "fields": fields, "size": "as_written", "seed": 3}, "b": {"pattern": "{d}b{k}", "fields": fields, "size": 5000, "seed": 3}},
            "actors": {"a": {"count": {"param": "replicas"}, "body": body}}});
        let path = d.join("w.ast.json");
        std::fs::write(&path, ast.to_string()).unwrap();
        let dry = Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("dry-run").arg(&path).args(["--replicas", "2"]).env_remove("AEIOU_CONFIG").output().unwrap();
        let dry = String::from_utf8_lossy(&dry.stdout).into_owned() + &String::from_utf8_lossy(&dry.stderr);
        assert!(dry.contains("fingerprint") && !dry.contains("WARNING"), "{what}: {dry}");
        let hook = format!("sync=truncate -s 1000 {}", root.join(format!("t{cut}0")).display());
        let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&path).args(["--replicas", "2", "--hook", &hook, "--root"]).arg(&root).env_remove("AEIOU_CONFIG").output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{what}: {out}");
        assert!(!out.contains("WARNING: a read"), "{what}: {out}");
        stopped_short(&out, "1000 of 5000");
    }
}

/// The same through the program: the dry run says it once, and the run before its gate.
#[test]
fn a_run_says_before_its_gate_that_it_will_stop_at_such_a_read() {
    let d = crate::common::tmpdir("writers", "stated");
    let (f, g) = (json!({"ref": "f"}), json!({"ref": "g"}));
    let ast = doc(json!([
        {"cond": {"if": {"eq": [{"actor": "id"}, 0]}, "then": [object(json!(7)), {"open": {"file": f, "flags": ["WRONLY", "CREAT"], "mode": 420}}, {"write": {"file": f, "len": 5000}}, {"close": {"file": f}}]}},
        {"barrier": {"scope": "global"}},
        {"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 7}}}}},
        {"open": {"file": g, "flags": ["RDONLY"]}}, {"read": {"file": g, "len": 65536}}, {"close": {"file": g}}]));
    let path = d.join("w.ast.json");
    std::fs::write(&path, ast.to_string()).unwrap();
    let root = d.join("root");
    std::fs::create_dir(&root).unwrap();
    let aeiou = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).arg(&path).args(["--replicas", "2"]).env_remove("AEIOU_CONFIG").output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
    };
    let warned = |out: &str| out.matches("the writes of it the abstract shows end at byte 5000").count();
    let (code, out) = aeiou(&["dry-run"]);
    assert_eq!((code, warned(&out)), (Some(0), 1), "{out}");
    let (code, out) = aeiou(&["run", "--root", root.to_str().unwrap()]);
    assert_eq!((code, warned(&out)), (Some(1), 1), "{out}");
    stopped_short(&out, "5000 of 65536");
}

//! The size of an `as_written` object other walks write too (rule V4; RC4): ior-hard's one
//! file, read back on several hosts past the reader's own last block, was planned as a read of
//! nothing, and the run stopped there.

use std::path::Path;
use std::process::{Child, Command, Stdio};

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::vm::{run_actor, Op, OpCtx, OpKind, Sink};
use aeiou::writers::Writers;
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

#[test]
fn an_objects_writers_are_read_off_the_document() {
    use Writers::*;
    let id = json!({"actor": "id"});
    let guarded = |test: Value| json!([object(json!(7)), {"cond": {"if": test, "then": write()}}]);
    let own = |k: Value| with(object(k), write());
    let lanes = |k: Value| json!([{"parallel": {"index": "p", "width": 2, "body": with(object(k), write())}}]);
    for (what, body, want) in [
        ("one name for all, written alike", own(json!(7)), One),
        ("one name for all, each its block", with(object(json!(7)), block(json!({"mul": [id, 100]}))), Every),
        ("a name of its own", own(id.clone()), One),
        ("the neighbour's", own(json!({"mod": [{"add": [id, 1]}, {"param": "replicas"}]})), One),
        ("a file a pair", own(json!({"div": [id, 2]})), Several),
        ("a file of four", own(json!({"mod": [id, 4]})), Several),
        ("rank 0 alone", guarded(json!({"eq": [id, 0]})), One),
        ("some ranks", guarded(json!({"lt": [id, 2]})), Several),
        ("two ranks, one each", json!([object(json!(7)), {"cond": {"if": {"eq": [id, 0]}, "then": write()}}, {"cond": {"if": {"eq": [id, 1]}, "then": write()}}]), Several),
        ("lanes of one instance", lanes(id.clone()), Several),
        ("a lane's own", lanes(json!({"add": [{"mul": [id, 2]}, {"index": "p"}]})), One),
        ("a step's, written alike", json!([{"loop": {"index": "s", "to": 3, "body": with(object(json!({"index": "s"})), write())}}]), One),
        ("a step's, each its block", json!([{"loop": {"index": "s", "to": 3, "body": with(object(json!({"index": "s"})), block(id.clone()))}}]), Every),
        ("each as often as its id", json!([object(json!(7)), {"loop": {"index": "s", "to": id, "body": write()}}]), Several),
        ("none written", json!([object(json!(7))]), One),
    ] {
        assert_eq!(model(&doc(body), 4).writers(0), want, "{what}");
    }
    // one instance is one writer, whatever the name
    assert_eq!(model(&doc(own(json!(7))), 1).writers(0), One);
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
}

/// Where every instance writes the one object to the same end, a walk's own is the size: the whole
/// file written by each and read to its end is accepted, as it always was. Where a block, a
/// length, a count, or an append may be another instance's, the size is refused.
#[test]
fn a_shared_object_s_size_is_known_where_all_write_it_alike_and_refused_elsewhere() {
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
    for (op, what) in &ops {
        for alike in [whole.to_vec(), plus(json!({"ftruncate": {"file": f, "len": 150}})), plus(json!({"read": {"file": f, "len": 10, "offset": id}}))] {
            run(json!(7), rw.clone(), alike, op).unwrap();
        }
        let mut seeks = vec![seek.clone()];
        seeks.extend(whole.to_vec());
        for (flags, unlike) in [
            (rw.clone(), vec![w(json!({"len": 100, "offset": id}))]),
            (rw.clone(), plus(w(json!({"len": {"add": [id, 1]}, "offset": 0})))),
            (rw.clone(), plus(w(json!({"len": 100, "repeat": id})))),
            (rw.clone(), plus(json!({"cond": {"if": {"eq": [id, 1]}, "then": [w(json!({"len": 100}))]}}))),
            (rw.clone(), plus(json!({"ftruncate": {"file": f, "len": id}}))),
            (rw.clone(), seeks),
            (json!(["RDWR", "CREAT", "APPEND"]), whole.to_vec()),
        ] {
            let e = run(json!(7), flags.clone(), unlike.clone(), op).unwrap_err();
            assert!(e.contains(what) && e.contains("every instance writes this as_written object"), "{unlike:?}: {e}");
            run(id.clone(), flags, unlike, op).unwrap();
        }
    }
    assert_eq!(run(json!(7), rw, whole.to_vec(), &eof).unwrap(), [(0, 80), (80, 80), (160, 40), (200, 0)]);
}

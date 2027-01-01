//! `aeiou dry-run --emit-trace` (`DESIGN_REVIEW.md` §3.89, stage 4; `emit.rs`): the op stream as
//! the runner's trace file. At one instance its digest's numbers are the dry run's own metrics
//! but fan-out and depth (a file has no forks to count), it loads as a `trace` node whose dry run
//! measures the same, the header names the dry run so `compare --self` takes its metrics
//! documents, and instances interleave in it.
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn workloads() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workloads")
}

fn npy() -> (PathBuf, PathBuf) {
    let m = workloads().join("input-pipeline/map/npy-per-sample");
    (m.join("npy_per_sample.ast.json"), m.join("params/smoke.params.json"))
}

fn run(bin: &str, args: &[&str]) -> String {
    let o = Command::new(bin).args(args).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

fn aeiou(args: &[&str]) -> String {
    run(env!("CARGO_BIN_EXE_aeiou"), args)
}

fn trace_tool(args: &[&str]) -> String {
    run(env!("CARGO_BIN_EXE_aeiou-trace"), args)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// A total without what a trace file cannot carry.
fn comparable(t: &Value) -> Value {
    let mut t = t.clone();
    let m = t.as_object_mut().unwrap();
    m.remove("fan_out");
    m.remove("depth");
    t
}

/// The dry run's metrics and its emitted file, at `gpus` and `seed`.
fn emitted(d: &Path, tag: &str, gpus: &str, seed: &str) -> (PathBuf, PathBuf) {
    let (ast, params) = npy();
    let (m, t) = (d.join(format!("{tag}.metrics.json")), d.join(format!("{tag}.jsonl")));
    let out = aeiou(&["dry-run", s(&ast), "--params-file", s(&params), "--replicas", gpus, "--seed", seed, "--metrics-json", s(&m), "--emit-trace", s(&t)]);
    assert!(out.contains(&format!("emitted trace {}: ", t.display())), "{out}");
    (m, t)
}

#[test]
fn one_instance_emits_the_dry_runs_numbers() {
    let d = crate::common::tmpdir("emit", "one");
    let (m, t) = emitted(&d, "a", "1", "1");
    let text = std::fs::read_to_string(&t).unwrap();
    let mut lines = text.lines();
    let head = lines.next().unwrap();
    assert!(head.starts_with("{\"aeiou_trace\":1,"), "the tools know a trace file by its first key: {head}");
    let h: Value = serde_json::from_str(head).unwrap();
    let dry = read(&m);
    for k in ["abstract", "sha256", "seed", "gpus", "fingerprint"] {
        assert_eq!(h[k], dry[k], "{k}");
    }
    assert_eq!(h["source"], "dry-run");
    let body: Vec<Value> = lines.map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(h["lines"].as_u64(), Some(body.len() as u64));
    assert!(body.windows(2).all(|w| w[0]["t"].as_i64() < w[1]["t"].as_i64()), "one microsecond per line, in order");
    // the lseeks say where they leave the position, as a traced lseek's result does
    assert!(body.iter().any(|l| l["op"] == "lseek" && l["ret"].as_i64().is_some_and(|r| r > 0)));
    assert_eq!(h["lanes"].as_u64(), Some(body.iter().map(|l| l["lane"].as_u64().unwrap()).max().unwrap() + 1));
    // the digest's numbers are the dry run's, its source the dry run's
    let dg = d.join("a.digest.json");
    trace_tool(&["digest", s(&t), "--no-questions", "-o", s(&dg)]);
    let digest = read(&dg);
    assert_eq!(digest["source"], "dry-run");
    assert_eq!(comparable(&digest["metrics"]["total"]), comparable(&dry["total"]));
    assert_eq!(digest["metrics"]["sha256"], dry["sha256"]);
    let out = trace_tool(&["compare", s(&dg), s(&m), "--only", "mix", "--only", "request", "--only", "extent", "--only", "run", "--only", "popularity", "--max-distance", "0"]);
    assert!(out.contains("dry-run of npy_per_sample seed 1 gpus 1 (order: round-robin)"), "{out}");
}

#[test]
fn an_emitted_file_runs_as_a_trace_node_of_the_same_numbers() {
    let d = crate::common::tmpdir("emit", "node");
    let (m, t) = emitted(&d, "a", "1", "1");
    let text = std::fs::read(&t).unwrap();
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(&text).iter().map(|b| format!("{b:02x}")).collect();
    let ast = d.join("node.ast.json");
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "node", "doc": "the emitted file", "params": {{}}, "datasets": {{}},
                "actors": {{"app": {{"count": 1, "body": [{{"trace": {{"file": "a.jsonl", "sha256": "{sha}"}}}}]}}}}}}"#
        ),
    )
    .unwrap();
    let again = d.join("node.metrics.json");
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--metrics-json", s(&again)]);
    assert_eq!(comparable(&read(&again)["total"]), comparable(&read(&m)["total"]));
}

#[test]
fn instances_interleave_and_another_seed_is_the_digests_own_spread() {
    let d = crate::common::tmpdir("emit", "two");
    let (_, t1) = emitted(&d, "one", "1", "1");
    let (_, t) = emitted(&d, "a", "2", "1");
    let (s2, _) = emitted(&d, "b", "2", "2");
    let h = |p: &Path| -> Value { serde_json::from_str(std::fs::read_to_string(p).unwrap().lines().next().unwrap()).unwrap() };
    assert_eq!(h(&t)["lanes"].as_u64(), h(&t1)["lanes"].as_u64().map(|n| 2 * n), "every lane of each instance");
    let (da, db) = (d.join("a.digest.json"), d.join("one.digest.json"));
    trace_tool(&["digest", s(&t), "--no-questions", "-o", s(&da)]);
    trace_tool(&["digest", s(&t1), "--no-questions", "-o", s(&db)]);
    // two instances at once on the sample files: twice the peak of one
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou-trace")).args(["compare", s(&db), s(&da), "--json"]).output().unwrap();
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let pair = doc["structure"]["pairs"].as_array().unwrap().iter().find(|p| p["a"].as_str().unwrap().contains("sample_")).unwrap().clone();
    let peak = pair["aspects"].as_array().unwrap().iter().find(|x| x["name"] == "peak lanes").unwrap();
    let (pa, pb): (i64, i64) = (peak["a"].as_str().unwrap().parse().unwrap(), peak["b"].as_str().unwrap().parse().unwrap());
    assert_eq!(pb, 2 * pa, "{peak}");
    // the abstract at another seed, as its dry run's metrics, is what B differs from itself by
    let out = trace_tool(&["compare", s(&da), s(&da), "--self", s(&s2)]);
    assert!(out.contains(&format!("self: {}: seed 2\n", s2.display())) && out.lines().last().unwrap().starts_with("accepted: "), "{out}");
}

#[test]
fn a_file_that_cannot_be_written_is_named_and_nothing_is_left_beside_it() {
    let d = crate::common::tmpdir("emit", "unwritable");
    let (ast, params) = npy();
    let to = d.join("no/such/dir/t.jsonl");
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", s(&ast), "--params-file", s(&params), "--replicas", "1", "--emit-trace", s(&to)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains(&format!("{}: No such file or directory", to.display())), "{err}");
    // a directory the file goes in, made read-only once written: the rename refused, no part left
    let ro = d.join("ro");
    std::fs::create_dir(&ro).unwrap();
    let to = ro.join("t.jsonl");
    std::fs::write(&to, "").unwrap();
    std::fs::set_permissions(&ro, std::os::unix::fs::PermissionsExt::from_mode(0o500)).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", s(&ast), "--params-file", s(&params), "--replicas", "1", "--emit-trace", s(&to)]).env_remove("AEIOU_CONFIG").output().unwrap();
    std::fs::set_permissions(&ro, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    if unsafe { libc::geteuid() } != 0 {
        assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(std::fs::read_dir(&ro).unwrap().count(), 1, "only the file that was there");
    }
}

/// A timeline's ops are emitted at their planned times (brief item 72 (7) step 5): `t` is the
/// planned clock in ns, a `compute` a gap a digest reads as think time, and each executor lane a
/// lane of the file, so the file runs as a `trace` node as the executor would issue it; the
/// header says so.
#[test]
fn a_timelines_ops_are_emitted_at_their_planned_times() {
    let rf = |n: &str| serde_json::json!({"ref": n});
    let session = serde_json::json!([
        {"compute": {"ns": {"mul": [{"index": "k"}, 1_000_000]}}},
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"compute": {"ns": 5000}}, {"close": {"file": rf("f")}}]);
    let text = serde_json::json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 0, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"parallel": {"index": "k", "width": 2, "body": session}}]}}]}}}).to_string();
    let d = crate::common::tmpdir("emit", "timeline");
    let ast = d.join("t.ast.json");
    std::fs::write(&ast, text).unwrap();
    let out = d.join("t.trace.jsonl");
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--emit-trace", s(&out)]);
    let text = std::fs::read_to_string(&out).unwrap();
    let mut lines = text.lines();
    let header: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert!(header["clock"].as_str().unwrap().starts_with("a timeline's planned time"), "{header}");
    let ops: Vec<Value> = lines.map(|l| serde_json::from_str(l).unwrap()).collect();
    let at: Vec<(String, i64, i64)> = ops.iter().map(|o| (o["op"].as_str().unwrap().to_string(), o["lane"].as_i64().unwrap(), o["t"].as_i64().unwrap())).collect();
    // sub-lane 0 opens at 0 and closes at 5 µs; sub-lane 1 at 1 ms and 1.005 ms, on a lane of its own
    let lane0 = at[0].1;
    let lane1 = at.iter().find(|x| x.1 != lane0).unwrap().1;
    let mut want = vec![("open".to_string(), lane0, 0), ("close".to_string(), lane0, 5000), ("open".to_string(), lane1, 1_000_000), ("close".to_string(), lane1, 1_005_000)];
    let mut got = at.clone();
    got.sort_by_key(|x| x.2);
    want.sort_by_key(|x| x.2);
    assert_eq!(got, want);
    // the file loads and runs as a trace node: its two lanes, their four ops
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let node = format!(r#"{{"ast": "0.36", "name": "n", "params": {{}}, "datasets": {{}}, "namespaces": {{"kv": {{"pattern": "kv/{{key}}", "fields": {{"key": "int"}}, "size": 0, "seed": 1}}}},
        "actors": {{"app": {{"count": 1, "body": [{{"trace": {{"file": "t.trace.jsonl", "sha256": "{sha}"}}}}]}}}}}}"#);
    let nast = d.join("n.ast.json");
    std::fs::write(&nast, node).unwrap();
    let ndry = aeiou(&["dry-run", s(&nast), "--replicas", "1"]);
    assert!(ndry.contains("open=2") && ndry.contains("close=2"), "{ndry}");
}

/// An append goes to the end of the file wherever the open's position is, which a line without an
/// offset cannot say: it is written with the offset the walk put it at, as `export` writes a real
/// trace's, and so is every read and write of that open after it.
#[test]
fn an_append_is_emitted_where_the_walk_put_it() {
    let d = crate::common::tmpdir("emit", "append");
    let ast = d.join("append.ast.json");
    let f = r#"{"object": {"namespace": "o", "fields": {"v": 1}}}"#;
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "append", "doc": "a file made, then appended to", "params": {{}}, "datasets": {{}},
                "namespaces": {{"o": {{"pattern": "o/{{v}}", "fields": {{"v": "int"}}, "size": "as_written", "seed": 3}}}},
                "actors": {{"app": {{"count": 1, "body": [
                  {{"open": {{"file": {f}, "flags": ["WRONLY", "CREAT"]}}}}, {{"write": {{"file": {f}, "len": 1000}}}}, {{"close": {{"file": {f}}}}},
                  {{"open": {{"file": {f}, "flags": ["RDWR", "APPEND"]}}}}, {{"write": {{"file": {f}, "len": 700, "repeat": 2}}}}, {{"close": {{"file": {f}}}}}]}}}}}}"#
        ),
    )
    .unwrap();
    let (m, t) = (d.join("m.json"), d.join("t.jsonl"));
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--metrics-json", s(&m), "--emit-trace", s(&t)]);
    let again: Value = serde_json::from_str(&trace_tool(&["metrics", s(&t)])).unwrap();
    assert_eq!(comparable(&again["total"]), comparable(&read(&m)["total"]));
    let offsets: Vec<Option<i64>> = std::fs::read_to_string(&t).unwrap().lines().filter(|l| l.contains(r#""op":"write""#))
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["offset"].as_i64()).collect();
    assert_eq!(offsets, [None, Some(1000), Some(1700)]);
}

/// A lane that did not open a file itself uses the open it inherited, whatever its sibling opened
/// (RC5: it took the instance's latest, its sibling's, and closed it before the sibling's read).
#[test]
fn a_lane_names_the_open_it_inherited_not_a_sibling_s() {
    let f = serde_json::json!({"ref": "f"});
    let text = serde_json::json!({"ast": "0.36", "name": "t",
        "namespaces": {"o": {"pattern": "o{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"a": {"count": 1, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
            {"open": {"file": f, "flags": ["RDWR", "CREAT", "TRUNC"]}}, {"write": {"file": f, "len": 4096, "offset": 0}},
            {"parallel": {"index": "p", "width": 2, "body": [
                {"cond": {"if": {"eq": [{"index": "p"}, 1]}, "then": [{"open": {"file": f, "flags": ["RDONLY"]}}]}},
                {"read": {"file": f, "len": 4096, "offset": 0}}, {"close": {"file": f}}]}},
            {"close": {"file": f}}]}}}).to_string();
    let d = crate::common::tmpdir("emit", "sibling-open");
    let (ast, out) = (d.join("t.ast.json"), d.join("t.jsonl"));
    std::fs::write(&ast, text).unwrap();
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--emit-trace", s(&out)]);
    let text = std::fs::read_to_string(&out).unwrap();
    let ops: Vec<Value> = text.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
    // the lane that opened the file again has open 1, the other the actor's
    let by = |fd: i64| ops.iter().filter(|o| o["fd"] == fd && o["op"] != "open").map(|o| (o["lane"].as_i64().unwrap(), o["op"].as_str().unwrap())).collect::<Vec<_>>();
    let again = ops.iter().find(|o| o["op"] == "open" && o["fd"] == 1).unwrap()["lane"].as_i64().unwrap();
    assert_eq!(by(1), [(again, "read"), (again, "close")], "{text}");
    assert_eq!(by(0).len(), 4, "{text}");
}

/// A file its lanes write and close, and the lane that opened it uses after: each lane's close is
/// its own use's end, a close line, and the open lives to its opener's (RC5: the second lane's
/// close ended the emission, "no open of it").
#[test]
fn a_file_closed_by_each_lane_and_by_its_opener_is_emitted() {
    let f = serde_json::json!({"ref": "f"});
    let text = serde_json::json!({"ast": "0.36", "name": "t",
        "namespaces": {"o": {"pattern": "o{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"a": {"count": 1, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
            {"open": {"file": f, "flags": ["RDWR", "CREAT", "TRUNC"]}},
            {"parallel": {"index": "p", "width": 2, "body": [{"write": {"file": f, "len": 4096, "offset": {"mul": [{"index": "p"}, 4096]}}}, {"close": {"file": f}}]}},
            {"fsync": {"file": f}}, {"close": {"file": f}}]}}}).to_string();
    let d = crate::common::tmpdir("emit", "lanes-close");
    let (ast, out) = (d.join("t.ast.json"), d.join("t.jsonl"));
    std::fs::write(&ast, text).unwrap();
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--emit-trace", s(&out)]);
    let text = std::fs::read_to_string(&out).unwrap();
    let ops: Vec<Value> = text.lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(ops.iter().filter(|o| o["op"] == "close" && o["fd"] == 0).count(), 3, "{text}");
    // and it runs as a trace node
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let node = serde_json::json!({"ast": "0.36", "name": "n", "actors": {"app": {"count": 1, "body": [{"trace": {"file": "t.jsonl", "sha256": sha}}]}}}).to_string();
    let (nast, root) = (d.join("n.ast.json"), d.join("root"));
    std::fs::write(&nast, node).unwrap();
    std::fs::create_dir_all(&root).unwrap();
    aeiou(&["run", s(&nast), "--replicas", "1", "--root", s(&root), "--posix", "sync", "--cache", "per-open"]);
    assert_eq!(std::fs::metadata(root.join("o0")).unwrap().len(), 8192);
}

/// Two shells' `>` on one log at once, traced: each opens it, closes that descriptor, and writes
/// through the duplicate. The file a dry run of the trace writes has each op on the open the trace
/// has it on (RC8: "close of `log` with no open of it").
#[test]
fn a_trace_nodes_emitted_ops_are_on_the_traces_opens() {
    let d = crate::common::tmpdir("emit", "trace-opens");
    let open = |lane: u8, fd: u8| format!(r#"{{"lane":{lane},"t":0,"dur":0,"op":"open","fd":{fd},"path":"log","flags":["WRONLY","CREAT","TRUNC"],"mode":420}}"#);
    let on = |lane: u8, fd: u8, op: &str| format!(r#"{{"lane":{lane},"t":0,"dur":0,"op":"{op}","fd":{fd}{}}}"#, if op == "write" { r#","len":5,"ret":5"# } else { "" });
    let mut lines = vec![r#"{"aeiou_trace":1,"source":"strace","root":"","lanes":2,"lines":9,"opens":2,"creates":["log"],"notes":{}}"#.to_string()];
    lines.extend([open(0, 0), open(1, 1), on(0, 0, "close"), on(1, 1, "close"), on(0, 0, "write"), on(1, 1, "write"), on(0, 0, "write"), on(1, 1, "close"), on(0, 0, "close")]);
    let text = lines.join("\n") + "\n";
    std::fs::write(d.join("src.jsonl"), &text).unwrap();
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let (ast, out) = (d.join("n.ast.json"), d.join("out.jsonl"));
    std::fs::write(&ast, serde_json::json!({"ast": "0.36", "name": "n", "actors": {"app": {"count": 1, "body": [{"trace": {"file": "src.jsonl", "sha256": sha}}]}}}).to_string()).unwrap();
    aeiou(&["dry-run", s(&ast), "--replicas", "1", "--emit-trace", s(&out)]);
    let of = |t: &str| t.lines().skip(1).map(|l| serde_json::from_str::<Value>(l).unwrap()).map(|o| (o["lane"].clone(), o["op"].clone(), o["fd"].clone())).collect::<Vec<_>>();
    assert_eq!(of(&std::fs::read_to_string(&out).unwrap()), of(&text));
}

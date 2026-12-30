//! What a lock's constraints read of a run, held to the run (RC3): a `count` that never fired is
//! 0, a measured group with nothing judged has no percentile, an emit's percentile is never under
//! the true one, a stopped run's report says what is not known of it, a host's own report gives
//! its instants on rank 0's clock, and the threads at once are not the threads created.

use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;

fn stat(key: Value) -> Value {
    json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": key}}}, "expect": ["ENOENT"]}})
}

fn kv(ast: &str, body: Value) -> Value {
    json!({"ast": ast, "name": "t", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": body}}})
}

/// A constraint `result.NAME OP N`.
fn c(name: &str, op: &str, n: Value) -> Value {
    json!({"text": format!("{name} {op} {n}"), "expr": {op: [{"result": name}, n]}})
}

/// `aeiou run` of `doc` under a lock with `cons`: the exit status, the output, and the report.
fn run(tag: &str, doc: &Value, cons: Value, more: &[&str]) -> (i32, String, Value) {
    let dir = crate::common::tmpdir("verdict", tag);
    let text = doc.to_string();
    std::fs::write(dir.join("t.ast.json"), &text).unwrap();
    let lock = json!({"lock_version": 1, "name": "toy/job", "constraints": cons,
        "runs": [{"name": "t", "abstract": "t.ast.json", "ast_sha256": aeiou::load_str(&text).unwrap_or_else(|e| panic!("{e:#}")).sha256, "params": {}, "run": {}}]});
    std::fs::write(dir.join("job.lock.json"), lock.to_string()).unwrap();
    std::fs::create_dir_all(dir.join("root")).unwrap();
    let res = crate::common::results("verdict", tag);
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", "--case-file", &s(&dir.join("job.lock.json")), "--workloads", &s(&dir), "--replicas", "1", "--root", &s(&dir.join("root")), "--results", &s(&res.prefix())])
        .args(more).env_remove("AEIOU_CONFIG").output().unwrap();
    (o.status.code().unwrap(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)), res.json())
}

/// A `count` whose statement never ran is 0, in the verdict, the text, the JSON report, and the
/// dry run: a run in which nothing was dropped passes `dropped <= 0`.
#[test]
fn a_count_that_never_fires_is_zero() {
    let doc = kv("0.39", json!([{"timeline": {"name": "tl", "body": [{"parallel": {"index": "s", "width": 2, "body": [
        {"cond": {"if": {"gt": [{"index": "s"}, 5]}, "then": [{"count": {"name": "dropped", "n": 1}}]}},
        {"count": {"name": "asked", "n": 1}}, stat(json!({"index": "s"}))]}}]}}]));
    for posix in ["sync", "io_uring"] {
        let (code, out, rep) = run(&format!("never-{posix}"), &doc, json!([c("count.dropped", "le", json!(0)), c("count.dropped.judged", "eq", json!(0))]), &["--posix", posix]);
        assert_eq!(code, 0, "{out}");
        assert!(out.contains("pass count.dropped le 0  (result.count.dropped = 0)"), "{out}");
        assert!(out.contains("count dropped: 0 from time zero, 0 in the judged window"), "{out}");
        assert_eq!(rep["result"]["timeline"]["counts"], json!({"asked": {"total": 2, "judged": 2}, "dropped": {"total": 0, "judged": 0}}));
    }
    let dir = crate::common::tmpdir("verdict", "never-dry");
    std::fs::write(dir.join("t.ast.json"), doc.to_string()).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", dir.join("t.ast.json").to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(out.contains("count dropped: 0 from time zero, 0 in the judged window, as planned"), "{out}");
}

/// A measured group with no judged instance (every one starts before the window) has a count of
/// 0 and no percentile: a constraint over one does not pass, whatever its form, and says that
/// nothing was judged; marked `invalid`, it makes the run invalid.
#[test]
fn a_group_with_nothing_judged_passes_no_percentile() {
    let doc = kv("0.37", json!([{"timeline": {"name": "tl", "window": {"warmup": 20_000_000, "measured": 50_000_000}, "body": [{"parallel": {"index": "s", "width": 2, "body": [
        {"compute": {"ns": {"mul": [{"add": [{"index": "s"}, 1]}, 5_000_000]}}}, {"group": {"name": "g", "measure": "m", "body": [stat(json!({"index": "s"}))]}}]}}]}}]));
    let (code, out, rep) = run("none", &doc, json!([c("group.m.count", "ge", json!(1)), c("group.m.sum_s", "le", json!(0)), c("group.m.open", "eq", json!(0)),
        c("group.m.p99_s", "le", json!(1)), c("group.m.late_p99_s", "le", json!(1)), c("group.m.p99_c95_s", "le", json!(1)), c("group.m.late_share", "le", json!(1)),
        {"text": "negated", "expr": {"not": {"gt": [{"result": "group.m.max_s"}, 1]}}}]), &[]);
    assert_eq!(code, 3, "{out}");
    assert!(out.contains("FAIL group.m.count ge 1  (result.group.m.count = 0)"), "{out}");
    for ok in ["pass group.m.sum_s le 0", "pass group.m.open eq 0"] {
        assert!(out.contains(ok), "{ok}: {out}");
    }
    for (text, name) in [("group.m.p99_s le 1", "p99_s"), ("group.m.late_p99_s le 1", "late_p99_s"), ("group.m.p99_c95_s le 1", "p99_c95_s"), ("group.m.late_share le 1", "late_share"), ("negated", "max_s")] {
        assert!(out.contains(&format!("FAIL {text}  (result.group.m.{name} = no value: no instance of the group was judged)")), "{name}: {out}");
    }
    assert!(!out.contains("not known here"), "{out}");
    let g = &rep["result"]["timeline"]["groups"]["m"];
    assert_eq!((&g["count"], &g["sum_ns"], &g["p50_ns"], &g["p99_ns"], &g["max_ns"], &g["late_share"]), (&json!(0), &json!(0), &Value::Null, &Value::Null, &Value::Null, &Value::Null), "{g}");
    let mut budget = c("group.m.late_p99_s", "le", json!(1));
    budget["invalid"] = json!(true);
    let (code, out, _) = run("none-invalid", &doc, json!([budget]), &[]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("make it invalid"), "{out}");
}

/// An emit's percentile, of a histogram, is never under the true one: the one value of 110 ms
/// does not pass a limit of 105 ms.
#[test]
fn an_emits_percentile_is_not_under_the_value() {
    let doc = kv("0.41", json!([{"let": {"name": "t0", "value": {"clock": {}}}}, {"compute": {"ns": 110_000_000}}, stat(json!(1)), {"let": {"name": "t1", "value": {"clock": {}}}},
        {"emit": {"name": "h", "value": {"sub": [{"ref": "t1"}, {"ref": "t0"}]}, "reduce": "hist"}}]));
    let (code, out, rep) = run("emit", &doc, json!([c("emit.h.p99", "le", json!(105_000_000))]), &[]);
    assert_eq!(code, 3, "{out}");
    let r = &rep["result"]["results"];
    assert_eq!(r["emit.h.p50"], r["emit.h.max"], "one value: {r}");
}

/// A run stopped at a certain failure: its computes are those it reached, and its counts, demand,
/// and recompute time, which are the whole plan's, are not known, in the text, the JSON, and a
/// constraint, which does not make the run an error.
#[test]
fn a_stopped_runs_report_is_of_the_part_that_ran() {
    // one lane: ten files made back to back, so its lag passes any ceiling, then a second of computes
    let mut lane = vec![json!({"demand": {"values": {"s": 0}}})];
    for k in 0..200 {
        let f = json!({"ref": format!("f{k}")});
        lane.extend([json!({"let": {"name": format!("f{k}"), "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}}), json!({"count": {"name": "made", "n": 1}}),
            json!({"group": {"name": format!("g{k}"), "measure": "m", "body": [{"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": 1}}, {"close": {"file": f}}]}}), json!({"compute": {"ns": 5_000_000}})]);
    }
    let doc = kv("0.39", json!([{"timeline": {"name": "tl", "body": lane}}]));
    for posix in ["sync", "io_uring"] {
        let (code, out, rep) = run(&format!("stopped-{posix}"), &doc, json!([c("count.made", "ge", json!(1))]), &["--posix", posix, "--lag-ceiling", "0.0000001"]);
        assert_eq!(code, 3, "{out}");
        let r = &rep["result"];
        assert_eq!(r["timeline"]["stopped"], true, "{out}");
        assert!(r["compute_ns"].as_u64().unwrap() < 500_000_000, "{posix}: {} of 1 s", r["compute_ns"]);
        for k in ["counts", "open", "recompute", "caches"] {
            assert_eq!(r["timeline"][k], Value::Null, "{posix} {k}");
        }
        assert_eq!((&r["demand"], &rep["identity"]["demand"]), (&Value::Null, &Value::Null));
        assert!(out.contains("not known of a run that stopped: its counts, demand, recompute time, and caches' fill"), "{out}");
    }
    let (code, _, rep) = run("whole", &doc, json!([c("count.made", "eq", json!(200))]), &[]);
    assert_eq!((code, &rep["result"]["compute_ns"], &rep["result"]["timeline"]["counts"]["made"]["total"]), (0, &json!(1_000_000_000), &json!(200)));
}

/// Stopped by a constraint already lost, the run did not pass: a constraint over a count, not
/// known of it, does not pass either, and is no error; nor, marked `invalid`, does it make the
/// run invalid, for nothing was found of it.
#[test]
fn a_stopped_runs_count_is_not_known_and_not_an_error() {
    let doc = kv("0.39", json!([{"timeline": {"name": "tl", "body": [{"group": {"name": "g", "measure": "m", "body": [stat(json!(1))]}}, {"count": {"name": "n", "n": 1}}, {"compute": {"ns": 2_000_000_000}}, stat(json!(2))]}}]));
    let mut n = c("count.n", "ge", json!(1));
    n["invalid"] = json!(true);
    let (code, out, _) = run("lost", &doc, json!([c("group.m.max_s", "le", json!(0)), n]), &[]);
    assert_eq!(code, 3, "{out}");
    assert!(out.contains("the run stopped there") && out.contains("FAIL count.n ge 1  (result.count.n = no value: the run stopped before its plan's end)"), "{out}");
}

/// `window_p99_s` is of every instance's spans in a window: one instance's own p99 above the limit
/// loses nothing while another may still end enough spans under it, so the run goes on to its end
/// and the constraint is judged on the whole (RC4: it stopped there, short of its plan, and
/// passed). Of a group one instance alone has, the window is lost with it and the run stops, not
/// passed, as `max_s` does whoever has it.
#[test]
fn a_window_lost_by_one_instance_of_two_is_not_lost() {
    let grp = |n: &str, ns: u64, k: Value| json!({"group": {"name": n, "measure": "m", "body": [{"compute": {"ns": ns}}, stat(k)]}});
    let doc = |count: i64| {
        let mut d = kv("0.36", json!([{"timeline": {"name": "tl", "body": [{"cond": {"if": {"eq": [{"actor": "id"}, count - 1]},
            "then": [grp("slow", 60_000_000, json!(0)), {"compute": {"ns": 900_000_000}}, stat(json!(1))],
            "else": [{"loop": {"index": "i", "to": 300, "body": [grp("fast", 1_000_000, json!({"index": "i"}))]}}]}}]}}]));
        d["actors"]["gpu"]["count"] = json!(count);
        d
    };
    for posix in ["sync", "io_uring"] {
        let (code, out, rep) = run(&format!("two-{posix}"), &doc(2), json!([c("group.m.window_p99_s", "le", json!(0.05))]), &["--posix", posix]);
        assert_eq!((code, &rep["result"]["timeline"]["stopped"], &rep["result"]["ops"]), (0, &json!(false), &json!(302)), "{out}");
        assert!(!out.contains("certain failure"), "{out}");
        let (code, out, rep) = run(&format!("max-{posix}"), &doc(2), json!([c("group.m.max_s", "le", json!(0.05))]), &["--posix", posix]);
        assert_eq!((code, &rep["result"]["timeline"]["stopped"]), (3, &json!(true)), "{out}");
    }
    let one = kv("0.36", json!([{"timeline": {"name": "tl", "body": [grp("slow", 60_000_000, json!(0)), {"compute": {"ns": 2_000_000_000u64}}, stat(json!(1))]}}]));
    let (code, out, rep) = run("one", &one, json!([c("group.m.window_p99_s", "le", json!(0.05))]), &[]);
    assert_eq!((code, &rep["result"]["timeline"]["stopped"], &rep["result"]["ops"]), (3, &json!(true), &json!(1)), "{out}");
}

/// The constraints known after the run are judged and reported whatever `--lag-ceiling` says: one
/// that makes the run invalid makes it so past the ceiling too (exit 1), and one that does not is
/// in the report beside it (RC4: the ceiling's exit 3 came first and no constraint was judged).
#[test]
fn the_lag_ceiling_hides_no_constraint() {
    let mut lane = Vec::new();
    for k in 0..40 {
        let f = json!({"ref": format!("f{k}")});
        lane.extend([json!({"let": {"name": format!("f{k}"), "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}}),
            json!({"group": {"name": format!("g{k}"), "measure": "m", "body": [{"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": 1}}, {"close": {"file": f}}]}})]);
    }
    let doc = kv("0.37", json!([{"timeline": {"name": "tl", "window": {"warmup": 0, "measured": 5_000_000_000u64}, "body": lane}}]));
    let ceiling = ["--lag-ceiling", "0.0000001"];
    let (code, out, rep) = run("ceiling-fail", &doc, json!([c("group.m.late_p99_s", "lt", json!(0))]), &ceiling);
    assert_eq!((code, &rep["constraints"][0]["passed"]), (3, &json!(false)), "{out}");
    assert!(out.contains("past --lag-ceiling") && out.contains("group.m.late_p99_s lt 0"), "{out}");
    let (code, out, rep) = run("ceiling-pass", &doc, json!([c("elapsed_s", "ge", json!(0))]), &ceiling);
    assert_eq!((code, &rep["constraints"][0]["passed"]), (3, &json!(true)), "{out}");
    let mut budget = c("elapsed_s", "lt", json!(0));
    budget["invalid"] = json!(true);
    let (code, out, rep) = run("ceiling-invalid", &doc, json!([budget]), &ceiling);
    assert_eq!((code, &rep["verdict"]["ok"]), (1, &json!(false)), "{out}");
    assert!(out.contains("make it invalid: elapsed_s lt 0"), "{out}");
}

/// A name the abstract can give and this run did not: a phase in the arm not taken, a phase with no
/// op, an emit never reached, a busy fraction with no second take, a lag with no op issued. The
/// constraint does not pass and says why, and the run is no error (RC4: `not known here`, exit 1).
#[test]
fn a_name_this_run_gave_no_value_is_said_and_not_an_error() {
    let never = json!({"lt": [{"add": [{"actor": "id"}, 1]}, 1]});
    let doc = kv("0.41", json!([
        {"phase": {"name": {"cond": {"if": never, "then": "warm", "else": "serve"}}, "body": [stat(json!(1))]}},
        {"phase": {"name": "idle", "body": [{"compute": {"ns": 1000}}]}},
        {"cond": {"if": never, "then": [{"emit": {"name": "e", "value": 3, "reduce": "sum"}}, {"emit": {"name": "h", "value": 3, "reduce": "hist"}}]}},
        {"loader": {"name": "c", "index": "i", "workers": 1, "prefetch": 1, "batches": 1, "body": [stat(json!(2))]}}, {"take": {"channel": "c"}}]));
    let phase = "no op was issued in a phase of that name";
    let busy = "no instance took twice, and an instance's first take is not counted";
    for (name, why) in [("phase.warm.wall_s", phase), ("phase.idle.end_s", phase), ("emit.e", "no instance reached the emit"), ("emit.h.p99", "no instance reached the emit"),
        ("busy_fraction", busy), ("min_gpu_busy_fraction", busy)] {
        let (code, out, rep) = run("unset", &doc, json!([c("phase.serve.wall_s", "ge", json!(0)), c(name, "ge", json!(0))]), &[]);
        assert_eq!((code, &rep["verdict"]["ok"]), (3, &json!(true)), "{name}: {out}");
        assert!(out.contains(&format!("FAIL {name} ge 0  (result.{name} = no value: {why})")), "{name}: {out}");
        // negated, it does not pass either; marked `invalid`, the run cannot be shown valid
        let not = json!({"text": "not", "invalid": true, "expr": {"not": {"lt": [{"result": name}, 0]}}});
        let (code, out, _) = run("unset-invalid", &doc, json!([not]), &[]);
        assert_eq!(code, 1, "{name}: {out}");
    }
    let doc = kv("0.36", json!([{"timeline": {"name": "tl", "body": [{"compute": {"ns": 1000}}]}}]));
    let (code, out, _) = run("unset-lag", &doc, json!([c("lag.max_s", "le", json!(1))]), &[]);
    assert_eq!(code, 3, "{out}");
    assert!(out.contains("(result.lag.max_s = no value: no lane issued an op)"), "{out}");
    // the least samples a replica reads, of an abstract that consumes no dataset: refused when the lock is read
    let cons = json!([{"text": "s", "expr": {"ge": [{"fact": "min_samples_per_replica"}, 0]}}]);
    let (code, out, _) = run("unset-fact", &doc, cons, &[]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("`fact.min_samples_per_replica` is of consumed datasets, and the abstract has none"), "{out}");
}

/// Every key of the report's top, its options, its case, its constraints, and its result is in the
/// blocks of `REFERENCE.md` §12, and a run that failed after the gate says when it started (RC4).
#[test]
fn a_reports_keys_are_the_references() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../REFERENCE.md")).unwrap();
    let sec = &text[text.find("\n## 12. ").unwrap()..text.find("\n## 13. ").unwrap()];
    let blocks: Vec<&str> = sec.split("\n```\n").collect();
    let known: std::collections::BTreeSet<&str> = [blocks[1], blocks[3]].iter().flat_map(|b| b.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))).collect();
    let f = json!({"object": {"namespace": "kv", "fields": {"key": 5}}});
    let emits = kv("0.41", json!([{"emit": {"name": "e", "value": 3, "reduce": "sum"}}, {"phase": {"name": "p", "body": [stat(json!(1))]}}]));
    let fed = kv("0.36", json!([{"timeline": {"name": "tl", "order": "run", "body": [{"demand": {"values": {"k": 1}}}, {"group": {"name": "g", "measure": "m", "body": [stat(json!(1))]}}]}}]));
    let bad = kv("0.36", json!([{"open": {"file": f, "flags": ["RDONLY"]}}]));
    for (tag, doc, want) in [("keys", emits, 0), ("keys-fed", fed, 0), ("keys-failed", bad, 1)] {
        let (code, out, rep) = run(tag, &doc, json!([c("elapsed_s", "ge", json!(0))]), &[]);
        assert_eq!(code, want, "{out}");
        assert!(rep["started"].is_f64(), "{tag}: {}", rep["started"]);
        assert_eq!(rep["finished"].is_null(), want == 1);
        for at in ["", "/options", "/case", "/constraints/0", "/result", "/verdict", "/identity", "/results", "/results/hosts/0", "/results/hosts/0/roots/0", "/answers", "/result/cold/0"] {
            for k in rep.pointer(at).and_then(Value::as_object).into_iter().flat_map(|o| o.keys()) {
                assert!(known.contains(k.as_str()), "{tag}: `{at}/{k}` is not in REFERENCE.md §12");
            }
        }
    }
}

/// The threads at once are the live ones: a loop of loaders makes two workers each time round,
/// and the last's have ended, while `threads` counts every one made.
#[test]
fn the_threads_peak_is_the_threads_at_once() {
    let doc = kv("0.36", json!([{"loop": {"index": "e", "to": 10, "body": [
        {"loader": {"name": "l", "index": "b", "workers": 2, "prefetch": 1, "batches": 4, "body": [stat(json!({"index": "b"}))]}},
        {"loop": {"index": "i", "to": 4, "body": [{"take": {"channel": "l"}}]}}]}}]));
    let (code, out, rep) = run("loaders", &doc, json!([]), &["--posix", "sync"]);
    assert_eq!((code, &rep["result"]["threads"]), (0, &json!(21)), "{out}");
    let peak = rep["result"]["threads_peak"].as_u64().unwrap();
    // the workers of a round may still be ending as the next's begin
    assert!((3..=7).contains(&peak), "{peak} at once\n{out}");
    assert!(out.contains(&format!("  threads 21 (at most {peak} at once)")), "{out}");
}

/// Each host's own report has its instants on rank 0's clock, as the merged one, and the offset
/// it took them by.
#[test]
fn a_hosts_own_report_is_on_rank_0s_clock() {
    let dir = crate::common::tmpdir("verdict", "offset");
    let doc = json!({"ast": "0.41", "name": "t", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"body": [{"barrier": {"scope": "global"}}, {"let": {"name": "t0", "value": {"clock": {}}}}, stat(json!(1)), {"emit": {"name": "first", "value": {"ref": "t0"}, "reduce": "min"}}]}}});
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, doc.to_string()).unwrap();
    std::fs::create_dir_all(dir.join("root")).unwrap();
    let res = crate::common::results("verdict", "offset");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let hosts: Vec<_> = (0..2).map(|r| {
        Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&ast).args(["--replicas", "2", "--root"]).arg(dir.join("root")).arg("--results").arg(res.prefix())
            .args(["--ranks", "2", "--rank", &r.to_string(), "--coordinator", &format!("127.0.0.1:{port}")]).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap()
    }).collect();
    for h in hosts {
        let o = h.wait_with_output().unwrap();
        assert!(o.status.success(), "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    }
    let read = |f: &str| -> Value { serde_json::from_slice(&std::fs::read(res.run().join(f)).unwrap()).unwrap() };
    let (all, one) = (read("report.json"), read("rank-1.report.json"));
    let own = &one["result"];
    let offset = own["clock_offsets_ns"]["1"].as_i64().unwrap_or_else(|| panic!("no offset: {own}"));
    assert_eq!(offset, all["result"]["clock_offsets_ns"]["1"].as_i64().unwrap(), "the one rank 0 measured");
    assert_eq!(own["results"]["emit.first"].as_f64().unwrap(), own["results"]["emit.first.raw"].as_f64().unwrap() - offset as f64);
}

/// A quantile's rank is ceil(p x n / 100), exact for every whole percentile: as floats 0.28 x 25
/// is above 7, whose rank was 8.
#[test]
fn a_quantiles_rank_is_exact() {
    for p in 1..=99i64 {
        for n in [1, 2, 3, 25, 50, 75, 99, 100, 150, 300, 450, 900, 1000, 1500, 12_345] {
            let v: Vec<i64> = (1..=n).collect();
            assert_eq!(aeiou::exec::quantile(&v, p as f64 / 100.0), (p * n + 99) / 100, "p{p} of {n}");
        }
    }
    // a histogram's too: 7 of 25 values in the first bucket, so its p28 is there
    let mut h = aeiou::run::LatHist::default();
    (0..7).for_each(|_| h.add(1 << 10));
    (0..18).for_each(|_| h.add(1 << 20));
    assert_eq!(h.quantile(0.28), 1 << 10);
}

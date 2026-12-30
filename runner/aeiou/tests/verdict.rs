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

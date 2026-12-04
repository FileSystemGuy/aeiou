//! The gate after a run whose timeline follows the run (brief item 84's stage 3;
//! `DESIGN_REVIEW.md` §3.100, the notes "The books and the gate of a shared cache: the rules"
//! and "Item 84's stage 3: the gate, decided"; `gate.rs`): every host records the answers its
//! timeline's ops got and the changes of names they made; rank 0 gives every host all the
//! changes with the clocks' offsets, each host judges its own answers, and rank 0 sums them. An
//! answer no order of the calls explains, past `--stale-window`, makes the run invalid.

use serde_json::{json, Value};

/// Instance `a` of `gpu`, in a timeline of run order: instance 0 creates `kv/1`; then, `wait`
/// ns on, each instance `stat`s `kv/1` (present: instance 0 made it) and `kv/2` (absent, unless
/// someone outside the run makes it meanwhile).
fn doc(wait: i64) -> String {
    let f = json!({"ref": "made"});
    let stat = |key: Value| json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": key}}}, "expect": ["ENOENT"]}});
    // 50 ms in, as a session's first op follows its arrival: an op planned at 0 is issued before
    // its lane's thread is on time, which the host's lateness counts
    let lane = vec![json!({"compute": {"ns": 50_000_000}}),
                    json!({"cond": {"if": {"eq": [{"actor": "id"}, 0]}, "then": [
                        json!({"let": {"name": "made", "value": {"object": {"namespace": "kv", "fields": {"key": 1}}}}}),
                        json!({"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}),
                        json!({"write": {"file": f, "len": 1}}),
                        json!({"close": {"file": f}})]}}),
                    json!({"demand": {"values": {"lane": {"actor": "id"}}}}),
                    json!({"compute": {"ns": wait}}), stat(json!(1)), stat(json!(2))];
    json!({"ast": "0.33", "name": "gate", "params": {},
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"body": [{"timeline": {"name": "tl", "order": "run", "body": lane}}]}}})
    .to_string()
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// `aeiou run AST` on `ranks` processes over one root, with one run's directory under `res`.
fn run(dir: &std::path::Path, res: &crate::common::Results, ast: &std::path::Path, ranks: i64, extra: &[&str]) -> Vec<(bool, String, String)> {
    wait(spawn(dir, res, ast, ranks, extra))
}

fn wait(children: Vec<std::process::Child>) -> Vec<(bool, String, String)> {
    children.into_iter().map(|c| {
        let o = c.wait_with_output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    }).collect()
}

fn spawn(dir: &std::path::Path, res: &crate::common::Results, ast: &std::path::Path, ranks: i64, extra: &[&str]) -> Vec<std::process::Child> {
    let port = free_port();
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let mut children = Vec::new();
    for rank in 0..ranks {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg("run").arg(ast).args(["--replicas", "2", "--root"]).arg(&root).arg("--results").arg(res.prefix());
        if ranks > 1 {
            c.args(["--ranks", &ranks.to_string(), "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")]);
        }
        c.args(extra);
        children.push(c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap());
        if rank == 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    children
}

/// One host: its answers are judged by its own changes, every one legal; the answers' files
/// are beside the order log, and the JSON report carries the verdict.
#[test]
fn one_hosts_answers_are_judged_by_its_own_changes() {
    let dir = crate::common::tmpdir("gate", "one");
    let ast = dir.join("gate.ast.json");
    std::fs::write(&ast, doc(200_000_000)).unwrap();
    let res = crate::common::results("gate", "one");
    let r = run(&dir, &res, &ast, 1, &[]);
    let (ok, out, err) = &r[0];
    assert!(ok, "{out}\n{err}");
    assert!(out.contains("answers judged 4: 4 legal, 0 stale (most 0.000 s, window 60.000 s), 0 illegal; clocks within 0.000 ms of rank 0's"), "{out}");
    assert!(res.run().join("order/gpu.0.answers").exists() && res.run().join("order/gpu.1.answers").exists());
    let doc = res.json();
    assert_eq!(doc["answers"]["judged"], 4);
    assert_eq!(doc["answers"]["illegal"], 0);
    assert_eq!(doc["answers"]["window_s"], 60.0);
    assert_eq!(doc["options"]["stale_window"], 60.0);
}

/// Two hosts on one root: rank 1's `stat` finds the file rank 0 made, which only the changes
/// rank 0 gave it explain; each host judges its own answers and rank 0 sums them. The hosts'
/// demands are summed too: the merged run's is the dry run's, and `--expect-demand` holds it.
#[test]
fn two_hosts_judge_their_answers_by_every_hosts_changes() {
    let dir = crate::common::tmpdir("gate", "two");
    let ast = dir.join("gate.ast.json");
    std::fs::write(&ast, doc(200_000_000)).unwrap();
    let dry = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("dry-run").arg(&ast).args(["--replicas", "2"]).output().unwrap();
    let demand = String::from_utf8_lossy(&dry.stdout).lines().find_map(|l| l.strip_prefix("demand ")).expect("a demand line").to_string();
    assert!(demand.ends_with("(2 statements)"), "{demand}");
    let hex = demand.split_whitespace().next().unwrap().to_string();
    let res = crate::common::results("gate", "two");
    let r = run(&dir, &res, &ast, 2, &["--stale-window", "5", "--expect-demand", &hex]);
    for (rank, (ok, out, err)) in r.iter().enumerate() {
        assert!(ok, "rank {rank}: {out}\n{err}");
    }
    assert!(r[0].1.contains("answers judged 4: 4 legal, 0 stale (most 0.000 s, window 5.000 s), 0 illegal; clocks within"), "{}", r[0].1);
    assert!(r[1].1.contains("this host's answers judged 2: 2 legal"), "{}", r[1].1);
    assert!(r[0].1.contains(&format!("demand {demand}")) && r[0].1.contains("demand matches"), "{}", r[0].1);
    // every host's order log is in the one run's directory, and replays the whole run
    let again = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("dry-run").arg(&ast).args(["--replicas", "2", "--order"]).arg(res.run()).output().unwrap();
    assert!(again.status.success(), "{}", String::from_utf8_lossy(&again.stderr));
    let fp = |t: &str| t.lines().filter_map(|l| l.strip_prefix("fingerprint ")).last().map(|f| f.split_whitespace().next().unwrap().to_string());
    assert_eq!(fp(&String::from_utf8_lossy(&again.stdout)), fp(&r[0].1), "the merged run's fingerprint");
    assert!(res.run().join("order/gpu.1.answers").exists());
    // each host's text, and each host's verdict on the run's directory, rank 0's report has both
    assert!(res.run().join("rank-0.txt").exists() && res.run().join("rank-1.txt").exists());
    let doc = res.json();
    assert_eq!(doc["results"]["hosts"].as_array().unwrap().len(), 2, "{}", doc["results"]);
    assert_eq!(doc["results"]["hosts"][1]["roots"][0]["verdict"], "apart");
}

/// A file made by someone outside the run, which no host recorded, answered present is an answer
/// no order of the run's calls explains: the run is invalid, on every host, with the answer
/// named. Here the test makes `kv/2` once instance 0's `kv/1` is there, 2 s before the stats.
#[test]
fn an_answer_no_order_explains_makes_the_run_invalid() {
    let dir = crate::common::tmpdir("gate", "illegal");
    let ast = dir.join("gate.ast.json");
    std::fs::write(&ast, doc(2_000_000_000)).unwrap();
    let res = crate::common::results("gate", "illegal");
    let children = spawn(&dir, &res, &ast, 2, &[]);
    let t0 = std::time::Instant::now();
    while !dir.join("root/kv/1").exists() {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "kv/1 never made");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::fs::write(dir.join("root/kv/2"), b"x").unwrap();
    let r = wait(children);
    let (ok, out, err) = &r[0];
    assert!(!ok, "{out}");
    assert!(out.contains("answers judged 4: 2 legal, 0 stale (most 0.000 s, window 60.000 s), 2 illegal"), "{out}");
    assert!(out.contains(&format!("  illegal: stat name {:016x} answered present at ", aeiou::gate::name_of("kv/2"))) && out.contains("no create of it can have come before"), "{out}");
    assert!(err.contains("2 answers of the storage no order of the run's calls explains, within the stale window of 60.000 s: the run is invalid"), "{err}");
    assert!(!r[1].0, "rank 1 fails with rank 0: {}", r[1].2);
    assert!(r[1].2.contains("rank 0: 2 answers of the storage"), "{}", r[1].2);
    // a bad window is refused
    let bad = run(&dir, &crate::common::results("gate", "bad"), &ast, 1, &["--stale-window", "-1"]);
    assert!(!bad[0].0 && bad[0].2.contains("--stale-window -1: a number of seconds, 0 or more"), "{}", bad[0].2);
}

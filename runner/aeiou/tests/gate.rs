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
    json!({"ast": "0.36", "name": "gate", "params": {},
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

/// `body` in a timeline of run order (or `around` it, before it) over a dataset `x` of 16 files
/// and an `input` namespace `in` of one object an instance.
fn given(around: Value, body: Value) -> Value {
    let mut all = around.as_array().unwrap().clone();
    all.push(json!({"timeline": {"name": "tl", "order": "run", "body": body}}));
    json!({"ast": "0.36", "name": "t",
        "datasets": {"x": {"pattern": "x/{id mod 4}/{id}", "layout": "whole", "access": "indexed", "count": 16, "size": {"const": 100}, "seed": 4}},
        "namespaces": {"o": {"pattern": "in/{k}", "fields": {"k": "int"}, "size": 64, "seed": 7, "input": true}},
        "actors": {"a": {"body": all}}})
}

/// The files of a dataset and of an `input` namespace existed before the run (V12, V14), and no
/// op of it makes one: an answer that finds one is legal, in the timeline or around it, and one
/// that does not find a dataset's is illegal, named by its path (RC3: every such run was declared
/// invalid, no create having come before). An input's writer may never have made a name, so there
/// or not there throughout are both legal, and the two in one run are not.
#[test]
fn a_dataset_s_and_an_input_s_files_were_there_before_the_run() {
    let dir = crate::common::tmpdir("gate", "given");
    let aeiou = |args: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).output().unwrap();
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = dir.join("t.ast.json");
    let put = |d: &Value| std::fs::write(&ast, d.to_string()).unwrap();
    let (a, r) = (ast.to_str().unwrap(), root.to_str().unwrap());
    let f = json!({"ref": "f"});
    let object = json!({"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"actor": "id"}}}}}});
    // the input's writer, on this root
    let mut w = given(json!([]), json!([]));
    w["namespaces"]["o"].as_object_mut().unwrap().remove("input");
    w["actors"]["a"]["body"] = json!([object, {"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": 64}}, {"close": {"file": f}}]);
    put(&w);
    for o in [aeiou(&["datagen", a, "--root", r]), aeiou(&["run", a, "--root", r, "--replicas", "2", "--no-drop-caches"])] {
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    }
    let x = |id: i64| json!({"file": {"dataset": "x", "id": id}});
    let ops = |id: i64| json!([{"stat": {"file": x(id), "expect": ["ENOENT"]}}, {"open": {"file": f, "flags": ["RDONLY"]}}, {"read": {"file": f, "len": 64}}, {"close": {"file": f}},
        {"open": {"file": {"dir": {"dataset": "x", "id": 1}}, "flags": ["RDONLY", "DIRECTORY"]}}, {"close": {"file": {"dir": {"dataset": "x", "id": 1}}}}]);
    let mut inside = vec![object.clone()];
    inside.extend(ops(5).as_array().unwrap().iter().cloned());
    let mut before = inside.clone();
    before.push(json!({"compute": {"ns": 1}}));
    for (what, d) in [("in the timeline", given(json!([]), json!(inside))), ("before it", given(json!(before), json!([{"stat": {"file": x(6)}}])))] {
        put(&d);
        let judged = if what == "before it" { 8 } else { 6 };
        for posix in ["sync", "io_uring"] {
            let res = crate::common::results("gate", "given");
            let o = aeiou(&["run", a, "--root", r, "--replicas", "2", "--no-drop-caches", "--posix", posix, "--results", res.prefix().to_str().unwrap()]);
            let out = String::from_utf8_lossy(&o.stdout);
            assert!(o.status.success(), "{what}, {posix}: {out}{}", String::from_utf8_lossy(&o.stderr));
            assert!(out.contains(&format!("answers judged {judged}: {judged} legal, 0 stale")), "{what}, {posix}: {out}");
        }
    }
    // one that is not there: no order of the run's calls explains it
    std::fs::remove_file(root.join("x/1/5")).unwrap();
    put(&given(json!([]), json!(inside)));
    let res = crate::common::results("gate", "given-gone");
    let o = aeiou(&["run", a, "--root", r, "--replicas", "2", "--no-drop-caches", "--results", res.prefix().to_str().unwrap()]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(!o.status.success() && out.contains("answers judged 6: 4 legal, 0 stale") && out.contains("2 illegal"), "{out}{}", String::from_utf8_lossy(&o.stderr));
    assert!(out.contains("illegal: stat `x/1/5` answered absent at ") && out.contains(": it was there before the run began\n"), "{out}");
    // an input's object found, then (another hand's doing, once `p` is made) lost, or the other
    // way; and one its writer never made, absent throughout
    let at = |k: i64| json!({"object": {"namespace": "o", "fields": {"k": k}}});
    let look = |k: i64| json!({"stat": {"file": at(k), "expect": ["ENOENT"]}});
    let mark = json!({"object": {"namespace": "p", "fields": {"k": 0}}});
    let mut d = given(json!([]), json!([look(1), look(9), {"open": {"file": mark, "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": mark}}, {"compute": {"ns": 2_000_000_000}}, look(1), look(9)]));
    d["namespaces"]["p"] = json!({"pattern": "p/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 2});
    put(&d);
    let (one, p) = (root.join("in/1"), root.join("p/0"));
    for change in ["none", "lost", "found"] {
        let _ = std::fs::remove_file(&p);
        let res = crate::common::results("gate", "given-input");
        let prefix = res.prefix();
        let args = ["run", a, "--root", r, "--replicas", "1", "--no-drop-caches", "--clean-namespaces", "--results", prefix.to_str().unwrap()];
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        if change != "none" {
            let t = std::time::Instant::now();
            while !p.exists() {
                assert!(t.elapsed().as_secs() < 60, "{change}: the run made no `p/0`");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if change == "lost" { std::fs::remove_file(&one).unwrap() } else { std::fs::write(&one, [0u8; 64]).unwrap() }
        }
        let o = child.wait_with_output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        let all = format!("{change}: {out}{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(o.status.success(), change == "none", "{all}");
        if change == "none" {
            assert!(out.contains("answers judged 4: 4 legal, 0 stale"), "{all}");
        } else {
            assert!(out.contains("answers judged 4: 3 legal, 0 stale") && out.contains("1 illegal"), "{all}");
            assert!(out.contains("illegal: stat `in/1` answered present at ") && out.contains(": rank 0 found it absent at "), "{all}");
        }
    }
}

/// Each of two instances makes and removes `files` files in a timeline of run order, `pad`
/// characters in each name: two changes of names a file, and a measured group.
fn many(files: i64, pad: usize) -> String {
    let f = json!({"object": {"namespace": "kv", "fields": {"key": {"add": [{"mul": [{"actor": "id"}, 100_000_000]}, {"add": [{"mul": [{"index": "s"}, 1_000_000]}, {"index": "i"}]}]}}}});
    let file = json!({"file": {"ref": "f"}});
    let body = json!([{"parallel": {"index": "s", "width": 4, "body": [{"loop": {"index": "i", "to": files / 4, "body": [
        {"let": {"name": "f", "value": f}}, {"group": {"name": "g", "measure": "one", "body": [{"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}, {"close": file}, {"unlink": file}]}}]}}]}}]);
    json!({"ast": "0.36", "name": "many", "params": {},
        "namespaces": {"kv": {"pattern": format!("kv/{{key}}{}", "x".repeat(pad)), "fields": {"key": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"body": [{"timeline": {"name": "tl", "order": "run", "body": body}}]}}})
    .to_string()
}

/// `aeiou run ARGS` over `dir`'s root on `ranks` processes, each given 60 s to end, with the
/// environment `env`: each one's exit status, `None` for one that never ended, and its output.
fn ranks_of(dir: &std::path::Path, res: &crate::common::Results, ranks: usize, env: &[(&str, String)], args: &[&str]) -> Vec<(Option<i32>, String)> {
    let port = free_port();
    let root = dir.join("root");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let out = |rank: usize| dir.join(format!("out-{rank}"));
    let mut children: Vec<_> = (0..ranks).map(|rank| {
        let f = std::fs::File::create(out(rank)).unwrap();
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg("run").args(args).args(["--replicas", "2", "--root"]).arg(&root).arg("--results").arg(res.prefix()).envs(env.iter().map(|(k, v)| (k, v)));
        if ranks > 1 {
            c.args(["--ranks", &ranks.to_string(), "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")]);
        }
        c.stdout(f.try_clone().unwrap()).stderr(f).spawn().unwrap()
    }).collect();
    let t0 = std::time::Instant::now();
    children.iter_mut().enumerate().map(|(rank, c)| {
        let status = loop {
            match c.try_wait().unwrap() {
                Some(s) => break s.code(),
                None if t0.elapsed() > std::time::Duration::from_secs(60) => {
                    c.kill().unwrap();
                    c.wait().unwrap();
                    break None;
                }
                None => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        };
        (status, std::fs::read_to_string(out(rank)).unwrap())
    }).collect()
}

/// Two ranks of `many` with the coordinator's largest frame set to `max_frame`.
fn run_many(tag: &str, files: i64, max_frame: usize, extra: &[&str]) -> Vec<(Option<i32>, String)> {
    let dir = crate::common::tmpdir("gate", tag);
    let ast = dir.join("many.ast.json");
    std::fs::write(&ast, many(files, 200)).unwrap();
    let res = crate::common::results("gate", tag);
    ranks_of(&dir, &res, 2, &[("AEIOU_COORD_MAX_FRAME", max_frame.to_string())], &[&[ast.to_str().unwrap()], extra].concat())
}

/// The changes of names of a large run are more than one frame holds: they go in pieces, and
/// the run is judged (RC2: rank 0 sent every host all of them in one frame, which each refused
/// without reading, and rank 0 waited for ever to write the rest of it).
#[test]
fn changes_of_names_past_a_frame_go_in_pieces() {
    for (rank, (status, out)) in run_many("pieces", 8000, 8 << 20, &[]).iter().enumerate() {
        assert_eq!(*status, Some(0), "rank {rank}: {out}");
        assert!(out.contains(if rank == 0 { "answers judged 16000: 16000 legal" } else { "answers judged 8000: 8000 legal" }), "rank {rank}: {out}");
    }
}

/// A message larger than one may be is never sent: the host whose it is says so, and every
/// host ends with that reason.
#[test]
fn a_message_past_the_largest_is_refused_with_its_size() {
    for (rank, (status, out)) in run_many("oversize", 1000, 12 << 10, &[]).iter().enumerate() {
        assert_eq!(*status, Some(1), "rank {rank}: {out}");
        assert!(out.contains("`Report` message is ") && out.contains("bytes, more than the 12288 a message may be"), "rank {rank}: {out}");
    }
}

/// An illegal answer is printed with its name's path even when only another host changed it:
/// rank 1 (the ranks rotated) makes `kv/1`, someone outside the run removes it, and rank 0,
/// whose answer finds it gone, has the path of it from rank 1.
#[test]
fn an_illegal_answer_of_another_hosts_name_is_printed_with_its_path() {
    let dir = crate::common::tmpdir("gate", "named");
    let ast = dir.join("gate.ast.json");
    std::fs::write(&ast, doc(2_000_000_000)).unwrap();
    let res = crate::common::results("gate", "named");
    let children = spawn(&dir, &res, &ast, 2, &["--rank-rotate", "1", "--stale-window", "0", "--no-drop-caches"]);
    let (t0, made) = (std::time::Instant::now(), dir.join("root/kv/1"));
    while !std::fs::metadata(&made).is_ok_and(|m| m.len() == 1) {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "kv/1 never made");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::thread::sleep(std::time::Duration::from_millis(100));
    std::fs::remove_file(&made).unwrap();
    let r = wait(children);
    let lines: Vec<&str> = r[0].1.lines().filter(|l| l.starts_with("  illegal: ")).collect();
    assert_eq!(lines.len(), 2, "{}\n{}", r[0].1, r[0].2);
    for rank in 0..2 {
        assert!(lines.iter().any(|l| l.starts_with("  illegal: stat `kv/1` answered absent at ") && l.contains(&format!(" on rank {rank}: it surely existed from "))), "{lines:?}");
    }
}

/// A lock beside its abstract in `dir`, with the constraints `cons`, of an abstract of two
/// instances in timelines of run order: instance 0 makes `kv/1` in the measured group `slow`;
/// instance 1, 400 ms on, `stat`s `kv/1` (present) and `kv/2` (absent).
fn case(dir: &std::path::Path, cons: Value) -> [String; 4] {
    let f = json!({"ref": "made"});
    let object = |key: i64| json!({"object": {"namespace": "kv", "fields": {"key": key}}});
    let stat = |key: i64| json!({"stat": {"file": object(key), "expect": ["ENOENT"]}});
    let lane = json!([{"compute": {"ns": 50_000_000}},
        {"cond": {"if": {"eq": [{"actor": "id"}, 0]}, "then": [
            {"let": {"name": "made", "value": object(1)}},
            {"group": {"name": "g", "measure": "slow", "body": [{"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": 1}}, {"close": {"file": f}}]}}]}},
        {"demand": {"values": {"lane": {"actor": "id"}}}},
        {"cond": {"if": {"eq": [{"actor": "id"}, 1]}, "then": [{"compute": {"ns": 400_000_000}}, stat(1), stat(2)]}}]);
    let text = json!({"ast": "0.36", "name": "gate", "params": {},
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"body": [{"timeline": {"name": "tl", "order": "run", "body": lane}}]}}}).to_string();
    std::fs::write(dir.join("gate.ast.json"), &text).unwrap();
    let lock = json!({"lock_version": 1, "name": "toy/job", "constraints": cons,
        "runs": [{"name": "gate", "abstract": "gate.ast.json", "ast_sha256": aeiou::load_str(&text).unwrap().sha256, "params": {}, "run": {}}]});
    std::fs::write(dir.join("job.lock.json"), lock.to_string()).unwrap();
    ["--case-file".into(), dir.join("job.lock.json").display().to_string(), "--workloads".into(), dir.display().to_string()]
}

fn strs(a: &[String]) -> Vec<&str> {
    a.iter().map(String::as_str).collect()
}

/// An instance that stops at a certain failure (a watched constraint already lost) leaves its
/// answers and its changes of names to the gate: another instance's true answer of the name it
/// made is explained, and the run is one that did not pass, never an invalid one. Under the
/// blocking backend and an event loop, on one host and two.
#[test]
fn a_stopped_instances_changes_are_judged_with() {
    for (posix, ranks) in [("sync", 1), ("sync", 2), ("io_uring", 1), ("io_uring", 2)] {
        let tag = format!("stopped-{posix}-{ranks}");
        let dir = crate::common::tmpdir("gate", &tag);
        let lock = case(&dir, json!([{"text": "max", "expr": {"le": [{"result": "group.slow.max_s"}, 0.0]}}]));
        let r = ranks_of(&dir, &crate::common::results("gate", &tag), ranks, &[], &[&strs(&lock)[..], &["--posix", posix]].concat());
        let (status, out) = &r[0];
        assert!(out.contains("the run stopped there"), "{tag}: {out}");
        assert!(out.contains("answers judged 2: 2 legal"), "{tag}: {out}");
        assert_eq!(*status, Some(3), "{tag}: {out}");
    }
}

/// A constraint known after the run, failed: marked `invalid` it makes the run invalid, exit 1
/// and a report that says so on every host; not marked, the run is valid and did not pass, exit
/// 3 on rank 0 alone and no error in any report.
#[test]
fn a_constraint_failed_after_the_run_is_one_verdict_on_every_host() {
    for (invalid, codes) in [(true, [1, 1]), (false, [3, 0])] {
        let tag = format!("after-{invalid}");
        let dir = crate::common::tmpdir("gate", &tag);
        let lock = case(&dir, json!([{"text": "late", "expr": {"le": [{"result": "group.slow.p99_s"}, 0.0]}, "invalid": invalid}]));
        let res = crate::common::results("gate", &tag);
        let r = ranks_of(&dir, &res, 2, &[], &strs(&lock));
        assert_eq!([r[0].0, r[1].0], codes.map(Some), "{tag}: {}\n{}", r[0].1, r[1].1);
        for f in ["report.json", "rank-1.report.json"] {
            let doc: Value = serde_json::from_slice(&std::fs::read(res.run().join(f)).unwrap()).unwrap();
            assert_eq!(doc["verdict"]["ok"], !invalid, "{tag} {f}: {}", doc["verdict"]);
        }
        assert_eq!(r[1].1.contains("constraint(s) not met after the run that make it invalid: late"), invalid, "{tag}: {}", r[1].1);
    }
}

/// Two instances, each with one lane writing 40 files back to back at planned 0, so its lag
/// grows with each.
fn back_to_back() -> String {
    let mut body = vec![];
    for k in 0..40 {
        let f = json!({"ref": format!("f{k}")});
        body.push(json!({"let": {"name": format!("f{k}"), "value": {"object": {"namespace": "kv", "fields": {"key": {"add": [{"mul": [{"actor": "id"}, 1000]}, k]}}}}}}));
        body.extend([json!({"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}), json!({"write": {"file": f, "len": 4096}}), json!({"close": {"file": f}})]);
    }
    json!({"ast": "0.36", "name": "back", "params": {},
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"body": [{"timeline": {"name": "tl", "body": body}}]}}}).to_string()
}

/// The lag ceiling crossed is a valid run that did not pass, on several hosts as on one: rank 0
/// exits 3, the others 0 with the reason printed, and no report has an error.
#[test]
fn the_lag_ceiling_crossed_is_a_valid_run_on_every_host() {
    let dir = crate::common::tmpdir("gate", "ceiling");
    let ast = dir.join("back.ast.json");
    std::fs::write(&ast, back_to_back()).unwrap();
    let res = crate::common::results("gate", "ceiling");
    let r = ranks_of(&dir, &res, 2, &[], &[ast.to_str().unwrap(), "--lag-ceiling", "0.000001"]);
    assert_eq!([r[0].0, r[1].0], [Some(3), Some(0)], "{}\n{}", r[0].1, r[1].1);
    assert!(r[1].1.contains("rank 0: a valid run that did not pass: a lane's lag reached "), "{}", r[1].1);
    for f in ["report.json", "rank-1.report.json"] {
        let doc: Value = serde_json::from_slice(&std::fs::read(res.run().join(f)).unwrap()).unwrap();
        assert_eq!(doc["verdict"]["ok"], true, "{f}: {}", doc["verdict"]);
    }
}

/// A run stopped at a certain failure issued part of its plan: no host judges its fingerprint
/// by `--expect-fingerprint`, as rank 0 does not.
#[test]
fn a_stopped_runs_fingerprint_is_judged_on_no_host() {
    let dir = crate::common::tmpdir("gate", "stopped-fp");
    let ast = dir.join("back.ast.json");
    std::fs::write(&ast, back_to_back()).unwrap();
    let dry = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("dry-run").arg(&ast).args(["--replicas", "2"]).output().unwrap();
    let text = String::from_utf8_lossy(&dry.stdout).into_owned();
    let fp = text.lines().filter_map(|l| l.strip_prefix("fingerprint ")).last().unwrap().split_whitespace().next().unwrap().to_string();
    let r = ranks_of(&dir, &crate::common::results("gate", "stopped-fp"), 2, &[], &[ast.to_str().unwrap(), "--lag-ceiling", "0.000001", "--expect-fingerprint", &fp]);
    assert!(!r[1].1.contains(&format!("--- all 2 hosts: fingerprint {fp}")), "the run did not stop short: {}", r[1].1);
    assert_eq!([r[0].0, r[1].0], [Some(3), Some(0)], "{}\n{}", r[0].1, r[1].1);
    assert!(r[1].1.contains("the run stopped at a certain failure: its fingerprint is not judged"), "{}", r[1].1);
}

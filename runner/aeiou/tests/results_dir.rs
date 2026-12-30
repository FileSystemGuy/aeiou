//! A run's directory, `aeiou run --results PREFIX` (`results.rs`, `runner/REFERENCE.md` §12;
//! `DESIGN_REVIEW.md` §3.100, the note "Load points and the SLA, under debate", P7 (f)), through
//! the binary: what the run writes there, and the gate's check of where it lives.

use serde_json::json;
use std::process::{Command, Stdio};

/// One write of one file: a run that takes a moment and writes under `--root`.
fn plain(dir: &std::path::Path) -> std::path::PathBuf {
    let ast = dir.join("t.ast.json");
    let doc = json!({"ast": "0.36", "name": "t", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": 1}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]}}});
    std::fs::write(&ast, doc.to_string()).unwrap();
    ast
}

fn out(c: &mut Command) -> (Option<i32>, String, String) {
    let o = c.output().unwrap();
    (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn aeiou() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.env_remove("AEIOU_CONFIG");
    c
}

/// The run's directory holds its report, its text, and the gate's verdict on where it lives;
/// the text is what the run printed.
#[test]
fn a_run_writes_its_report_and_its_text_in_its_directory() {
    let dir = crate::common::tmpdir("results", "one");
    let res = crate::common::results("results", "one");
    let ast = plain(&dir);
    let (code, text, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--root"]).arg(dir.join("root")).arg("--results").arg(res.prefix()));
    assert_eq!(code, Some(0), "{text}\n{err}");
    let run = res.run();
    assert!(run.file_name().unwrap().to_str().unwrap().ends_with('Z'), "{}", run.display());
    let copy = std::fs::read_to_string(run.join("rank-0.txt")).unwrap();
    // everything printed before the report's own line, which names the file
    let printed: String = text.lines().filter(|l| !l.starts_with("report ")).map(|l| format!("{l}\n")).collect();
    assert_eq!(copy.lines().filter(|l| !l.starts_with("report ")).map(|l| format!("{l}\n")).collect::<String>(), printed);
    assert!(text.contains(&format!("results {}: apart from the storage under test (1 root(s) checked)", run.display())), "{text}");
    let doc = res.json();
    assert_eq!(doc["verdict"]["ok"], true);
    assert_eq!(doc["results"]["dir"], run.to_str().unwrap());
    let h = &doc["results"]["hosts"][0];
    assert_eq!((&h["rank"], &h["method"], &h["roots"][0]["root"], &h["roots"][0]["verdict"]), (&json!(0), &json!("link_exdev+st_dev"), &json!("--root"), &json!("apart")));
    // a second run under the prefix makes a directory of its own
    let (code, _, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--root"]).arg(dir.join("root2")).arg("--results").arg(res.prefix()));
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(res.runs().len(), 2);
}

/// The results on the file system of the storage under test: the run is refused at the gate,
/// before any op, with each root named, and its report says why.
#[test]
fn results_on_the_storage_under_test_refuse_the_run() {
    let dir = crate::common::tmpdir("results", "same");
    let ast = plain(&dir);
    let root = dir.join("root");
    let (code, text, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--root"]).arg(&root).arg("--results").arg(dir.join("res")));
    assert_eq!(code, Some(1), "{text}\n{err}");
    assert!(err.contains("the results must be apart from the storage under test: --root (") && err.contains("a link from the results' directory into it was made"), "{err}");
    assert!(!root.join("kv/1").exists(), "nothing was issued");
    let run = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.file_name().unwrap().to_str().unwrap().starts_with("res-")).expect("the run's directory");
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(run.join("report.json")).unwrap()).unwrap();
    assert_eq!(doc["verdict"]["ok"], false);
    assert!(doc["verdict"]["error"].as_str().unwrap().contains("must be apart"), "{}", doc["verdict"]);
    // and no probe is left on either side
    assert!(std::fs::read_dir(&root).unwrap().all(|e| !e.unwrap().file_name().to_str().unwrap().starts_with(".aeiou-sep-")));
    assert!(std::fs::read_dir(&run).unwrap().all(|e| !e.unwrap().file_name().to_str().unwrap().starts_with(".aeiou-sep-")));
}

/// With every name placed by an endpoint nothing of the run is under `--root`, so results on its
/// file system are apart from the storage under test: a run of S3 names alone was refused them
/// (RC3 review).
#[test]
fn a_root_that_holds_nothing_of_the_run_is_not_probed() {
    let dir = crate::common::tmpdir("results", "unused");
    let ast = plain(&dir);
    let elsewhere = crate::common::results("results", "unused");
    let at = format!("kv={}", elsewhere.prefix().display());
    let (code, text, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--endpoint", &at, "--root"]).arg(dir.join("root")).arg("--results").arg(dir.join("res")));
    assert_eq!(code, Some(0), "{text}\n{err}");
    assert!(text.contains("apart from the storage under test (1 root(s) checked)"), "{text}");
    // the endpoint's own file system is still refused them
    let (code, _, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--clean-namespaces", "--endpoint", &at, "--root"]).arg(dir.join("root")).arg("--results").arg(elsewhere.prefix().with_file_name("res")));
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("must be apart from the storage under test: --endpoint kv ("), "{err}");
}

/// A name's directory below `--root` on another file system, by a link or a mount: the run says
/// so, in its text and its report, and results on that file system are on the storage under test
/// (RC4 review: `--root`'s own was the only one looked at).
#[test]
fn a_file_system_below_the_root_is_said_and_refused_the_results() {
    let dir = crate::common::tmpdir("results", "below");
    let ast = plain(&dir);
    let (elsewhere, other) = (crate::common::results("results", "below"), crate::common::results("results", "below-data"));
    let data = other.prefix().with_file_name(format!("aeiou-below-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(dir.join("root")).unwrap();
    std::os::unix::fs::symlink(&data, dir.join("root/kv")).unwrap();
    let run = |more: &[&std::ffi::OsStr]| out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--clean-namespaces", "--root"]).arg(dir.join("root")).args(more));
    let (code, text, err) = run(&[]);
    assert_eq!(code, Some(0), "{text}\n{err}");
    let at = data.canonicalize().unwrap();
    assert!(text.contains(&format!("below --root, on another file system: namespace `kv` at {} (", at.display())), "{text}");
    let (code, text, err) = run(&["--results".as_ref(), elsewhere.prefix().as_os_str()]);
    let rep = elsewhere.json();
    let row = rep["other_file_systems"][0].clone();
    std::fs::remove_dir_all(&data).unwrap();
    assert_eq!(code, Some(1), "{text}\n{err}");
    assert!(err.contains("must be apart from the storage under test: namespace `kv` ("), "{err}");
    assert_eq!((&row["name"], &row["path"]), (&json!("namespace `kv`"), &json!(at.to_str().unwrap())), "{rep}");
}

/// `--require-cold` samples what a run reads and did not make: an input namespace whose files are
/// in this host's page cache is refused whoever wrote them (RC4 review: only a manifest naming this
/// host was, and the cold line said the flag given would have sampled).
#[test]
fn require_cold_samples_an_input_namespace() {
    let dir = crate::common::tmpdir("results", "cold");
    let ast = plain(&dir);
    let root = dir.join("root");
    let (code, _, err) = out(aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--root"]).arg(&root));
    assert_eq!(code, Some(0), "{err}");
    // written, says its manifest, by another host
    let m = root.join("kv/.aeiou-namespace.json");
    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&m).unwrap()).unwrap();
    doc["ranks"][0]["host"] = json!("another");
    std::fs::write(&m, doc.to_string()).unwrap();
    let mut rd: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ast).unwrap()).unwrap();
    rd["namespaces"]["kv"]["input"] = json!(true);
    rd["actors"]["gpu"]["body"] = json!([{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": 1}}}}},
        {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]);
    let rast = dir.join("r.ast.json");
    std::fs::write(&rast, rd.to_string()).unwrap();
    assert_eq!(std::fs::read(root.join("kv/1")).unwrap().len(), 4096);
    let run = |more: &[&str]| out(aeiou().arg("run").arg(&rast).args(["--replicas", "1", "--root"]).arg(&root).args(more));
    let (code, text, err) = run(&["--require-cold"]);
    assert_eq!(code, Some(1), "{text}\n{err}");
    assert!(err.contains("namespace `kv`: 1 of 1 sampled pages (1 files) are in this host's page cache at the start (--require-cold)"), "{err}");
    let (code, text, err) = run(&[]);
    assert_eq!(code, Some(0), "{err}");
    assert!(text.contains("caches not dropped, residency not sampled (--require-cold or --drop-caches samples it)"), "{text}");
}

/// Two hosts: rank 0 makes the directory and gives it with its token; both hosts' verdicts are
/// in rank 0's report. A host given --results when rank 0 was not, or not when rank 0 was, is
/// refused: every host gives it or none does.
#[test]
fn every_host_gives_results_or_none_does() {
    let dir = crate::common::tmpdir("results", "two");
    let ast = plain(&dir);
    // each run a root of its own: an output namespace is empty at the start
    let spawn = |port: u16, rank: i64, res: Option<&std::path::Path>| {
        let mut c = aeiou();
        c.arg("run").arg(&ast).args(["--replicas", "2", "--ranks", "2", "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}"), "--root"]).arg(dir.join(format!("root{port}")));
        if let Some(r) = res {
            c.arg("--results").arg(r);
        }
        let child = c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        if rank == 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        child
    };
    let wait = |c: std::process::Child| {
        let o = c.wait_with_output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let port = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let res = crate::common::results("results", "two");
    let p = port();
    let (c0, c1) = (spawn(p, 0, Some(&res.prefix())), spawn(p, 1, Some(&res.prefix())));
    let (r0, r1) = (wait(c0), wait(c1));
    assert_eq!((r0.0, r1.0), (Some(0), Some(0)), "{r0:?}\n{r1:?}");
    let run = res.run();
    assert!(run.join("gate.token").exists() && run.join("rank-0.ready").exists() && run.join("rank-1.ready").exists());
    assert!(run.join("rank-1.txt").exists() && run.join("rank-1.report.json").exists());
    let doc = res.json();
    assert_eq!(doc["results"]["hosts"].as_array().unwrap().iter().map(|h| h["rank"].as_i64().unwrap()).collect::<Vec<_>>(), [0, 1]);
    for (r0, r1, want) in [
        (None, Some(res.prefix()), "rank 0 was not given --results, so it made no run directory"),
        (Some(res.prefix()), None, "rank 0 was given --results and this host was not"),
    ] {
        let p = port();
        let (c0, c1) = (spawn(p, 0, r0.as_deref()), spawn(p, 1, r1.as_deref()));
        let (o0, o1) = (wait(c0), wait(c1));
        assert_ne!(o1.0, Some(0), "{o1:?}");
        assert!(o1.2.contains(want), "{want}: {o1:?}");
        assert_ne!(o0.0, Some(0), "rank 0 fails with rank 1: {o0:?}");
        assert!(o0.2.contains(want) && !o0.2.contains("connection closed"), "rank 0 hears why: {o0:?}");
    }
}

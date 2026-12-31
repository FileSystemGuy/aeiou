//! What a tool does when the storage under it fails (RC4 review): the calls of the real binary,
//! some answered with an error by strace's `inject`, which counts a call per thread.
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};

use crate::common::tmpdir;

/// The binary under strace with `inject` (`SYSCALL:error=EIO:when=2`, or a delay), and with
/// `only` a path the calls it sees are held to.
pub fn faulty(inject: &[&str], only: Option<&Path>) -> Command {
    let mut c = Command::new("strace");
    let calls: Vec<&str> = inject.iter().map(|i| i.split(':').next().unwrap()).collect();
    c.args(["-f", "-qq", "-o", "/dev/null", "-e", &format!("trace={}", calls.join(","))]);
    for i in inject {
        c.args(["-e", &format!("inject={i}")]);
    }
    if let Some(p) = only {
        c.arg("-P").arg(p);
    }
    c.arg(env!("CARGO_BIN_EXE_aeiou")).env_remove("AEIOU_CONFIG");
    c
}

fn plain() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.env_remove("AEIOU_CONFIG");
    c
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn read(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// A dataset of `n` files of 5000 bytes, ten a directory.
fn dataset(dir: &Path, n: i64) -> PathBuf {
    let p = dir.join("ds.ast.json");
    let doc = json!({"ast": "0.36", "name": "ds",
        "datasets": {"d": {"pattern": "d/{id div 10}/f{id}.bin", "layout": "whole", "access": "map", "count": n, "size": 5000, "seed": 7}},
        "actors": {"a": {"count": 1, "body": []}}});
    std::fs::write(&p, doc.to_string()).unwrap();
    p
}

/// The corpus's files by name, and their bytes.
fn corpus(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut v = Vec::new();
    for d in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()) {
        for f in std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
            v.push((f.strip_prefix(root).unwrap().to_path_buf(), std::fs::read(&f).unwrap()));
        }
    }
    v.sort();
    v
}

/// The corpus at `root` was left by a datagen whose storage lost a write: every one of its `n` ids
/// is unfinished, so a file emptied as the loss would leave it is written again by a resume, and
/// the corpus is `whole`'s.
fn nothing_counts(root: &Path, n: i64, whole: &Path) {
    let m = read(&root.join(".aeiou-dataset.json"));
    assert_eq!(m["state"], "writing", "{m:#}");
    assert_eq!(m["progress"]["unfinished"], json!([[0, n]]), "{m:#}");
    assert_eq!((&m["progress"]["files_written"], &m["progress"]["bytes_written"]), (&json!(0), &json!(0)), "{m:#}");
    assert!(m["progress"]["stopped"].is_number(), "{m:#}");
    std::fs::write(root.join("0/f0.bin"), b"").unwrap();
    let o = plain().args(["datagen", "--resume"]).arg(root).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(read(&root.join(".aeiou-dataset.json"))["state"], "complete");
    assert!(corpus(root) == corpus(whole), "the resumed corpus is not a whole datagen's");
}

/// A write the storage lost after it was acknowledged is told once, at a flush: whichever flush
/// is told ends the datagen, and nothing it wrote is taken for written, since which file was lost
/// is not said (it was a line on the progress output, and the corpus `complete`; at the last
/// flush, a manifest with nothing left for a resume to write).
#[test]
fn a_lost_write_ends_the_datagen_and_no_file_counts() {
    let dir = tmpdir("faults", "lost");
    let (n, ast) = (60, dataset(&dir, 60));
    let whole = dir.join("whole");
    assert!(plain().arg("datagen").arg(&ast).arg("--root").arg(&whole).output().unwrap().status.success());
    // the second window's flush: the windows are one thread, and no other flushes twice
    for (tag, window, inject) in [("window", "0.05", "syncfs:error=EIO:when=2"), ("last", "30", "syncfs:error=EIO:when=1")] {
        let root = dir.join(tag);
        let o = faulty(&[inject, "pwrite64:delay_enter=10000"], None).arg("datagen").arg(&ast).arg("--root").arg(&root)
            .args(["--writers", "1", "--progress-secs", window]).output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{tag}: {}{}", String::from_utf8_lossy(&o.stdout), err(&o));
        assert!(err(&o).contains("Input/output error") && err(&o).contains("written again"), "{tag}: {}", err(&o));
        nothing_counts(&root.join("d"), n, &whole.join("d"));
    }
}

/// The same on one of two hosts: both end, and every run that host was handed is unfinished in
/// rank 0's manifest.
#[test]
fn a_lost_write_on_one_host_ends_every_host() {
    let dir = tmpdir("faults", "lost2");
    let (n, ast) = (60, dataset(&dir, 60));
    let whole = dir.join("whole");
    assert!(plain().arg("datagen").arg(&ast).arg("--root").arg(&whole).output().unwrap().status.success());
    for (tag, window, inject) in [("window", "0.05", "syncfs:error=EIO:when=2"), ("last", "30", "syncfs:error=EIO:when=1")] {
        for bad in [0, 1] {
            let root = dir.join(format!("{tag}{bad}"));
            let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
            let hosts: Vec<_> = (0..2).map(|r| {
                let mut c = if r == bad { faulty(&[inject, "pwrite64:delay_enter=10000"], None) } else { faulty(&["pwrite64:delay_enter=10000"], None) };
                c.arg("datagen").arg(&ast).arg("--root").arg(&root).args(["--writers", "1", "--progress-secs", window])
                    .args(["--ranks", "2", "--rank", &r.to_string(), "--coordinator", &format!("127.0.0.1:{port}")])
                    .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
            }).collect();
            for (r, h) in hosts.into_iter().enumerate() {
                let o = h.wait_with_output().unwrap();
                assert_eq!(o.status.code(), Some(1), "{tag}, rank {bad} loses: rank {r}: {}", err(&o));
                assert!(err(&o).contains("Input/output error"), "{tag}, rank {bad} loses: rank {r}: {}", err(&o));
            }
            let m = read(&root.join("d/.aeiou-dataset.json"));
            assert_eq!(m["state"], "writing");
            let left: Vec<(i64, i64)> = serde_json::from_value(m["progress"]["unfinished"].clone()).unwrap();
            // what the other host flushed may count; what this one wrote may not
            let files = m["progress"]["files_written"].as_i64().unwrap();
            assert!(files < n && left.iter().map(|(a, b)| b - a).sum::<i64>() == n - files, "{m:#}");
            for (a, b) in left {
                for f in (a..b).map(|i| root.join(format!("d/{}/f{i}.bin", i / 10))).filter(|f| f.exists()) {
                    std::fs::write(f, b"").unwrap();
                }
            }
            let o = plain().args(["datagen", "--resume"]).arg(root.join("d")).output().unwrap();
            assert!(o.status.success(), "{}", err(&o));
            assert!(corpus(&root.join("d")) == corpus(&whole.join("d")));
        }
    }
}

/// The first file under `root`, relative to it.
fn first_file(root: &Path) -> PathBuf {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        for p in std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
            if p.is_dir() {
                walk(&p, out)
            } else if !p.file_name().unwrap().to_str().unwrap().starts_with(".aeiou") {
                out.push(p)
            }
        }
    }
    let mut v = Vec::new();
    walk(root, &mut v);
    v.sort();
    v[0].strip_prefix(root).unwrap().to_path_buf()
}

/// A client that sends what it holds at the close (NFS, FUSE) says there, and nowhere else, that
/// the storage was full: every kind of file `aeiou datagen` writes is written only once its close
/// has answered so, and the file is unfinished (the error was dropped, and the corpus `complete`).
#[test]
fn a_close_that_fails_fails_the_datagen() {
    let dir = tmpdir("faults", "close");
    let array = dir.join("arr.ast.json");
    std::fs::write(&array, json!({"ast": "0.36", "name": "arr",
        "datasets": {"a": {"pattern": "a/a.bin", "layout": "array", "access": "indexed", "count": 10, "slot": 4096, "size": {"const": 4096}, "seed": 7}},
        "actors": {"a": {"count": 1, "body": []}}}).to_string()).unwrap();
    let state = dir.join("st.ast.json");
    std::fs::write(&state, crate::state::doc().to_string()).unwrap();
    let mut cases: Vec<(&str, PathBuf, Vec<&str>)> = vec![("files", dataset(&dir, 20), vec![]), ("array", array, vec![]), ("state", state, vec!["--param", "unit=1000000"])];
    if cfg!(feature = "formats") {
        cases.push(("container", crate::common::workload_ast("tfrecord_stream"), vec!["--param", "samples=64", "--param", "samples_per_file=16", "--param", "batch=1", "--param", "steps=1", "--param", "cycle=1",
            "--param", "prefetch=1", "--param", "step_time=1", "--param", "decode=0", "--param", "sample_median=20000"]));
    }
    for (tag, ast, args) in &cases {
        let whole = dir.join(format!("{tag}-whole"));
        let o = plain().arg("datagen").arg(ast).arg("--root").arg(&whole).args(args).output().unwrap();
        assert!(o.status.success(), "{tag}: {}", err(&o));
        let (root, file) = (dir.join(tag), first_file(&whole));
        let o = faulty(&["close:error=ENOSPC"], Some(&root.join(&file))).arg("datagen").arg(ast).arg("--root").arg(&root).args(args).output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{tag}: {}{}", String::from_utf8_lossy(&o.stdout), err(&o));
        assert!(err(&o).contains(&format!("closing {}: No space left on device", root.join(&file).display())), "{tag}: {}", err(&o));
        // the same again (a state), or a resume, writes it
        let o = if *tag == "state" {
            plain().arg("datagen").arg(ast).arg("--root").arg(&root).args(args).output().unwrap()
        } else {
            std::fs::write(root.join(&file), b"").unwrap();
            plain().args(["datagen", "--resume"]).arg(root.join(file.iter().next().unwrap())).output().unwrap()
        };
        assert!(o.status.success(), "{tag}: {}", err(&o));
        assert!(std::fs::read(root.join(&file)).unwrap() == std::fs::read(whole.join(&file)).unwrap(), "{tag}");
    }
}

/// A file a tool says it wrote is one whose close said so: of the closes of each command that
/// writes one, failed in turn, one is its file's, and ends it in failure with the file named.
#[test]
fn a_close_that_fails_fails_what_wrote_the_file() {
    let dir = tmpdir("faults", "outputs");
    let ast = dir.join("toy.ast.json");
    let file = json!({"object": {"namespace": "out", "fields": {"k": 1}}});
    std::fs::write(&ast, json!({"ast": "0.36", "name": "toy", "namespaces": {"out": {"pattern": "out/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"a": {"count": 1, "body": [{"open": {"file": file, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": file, "len": 100}}, {"close": {"file": file}}]}}}).to_string()).unwrap();
    let strace = dir.join("s.txt");
    std::fs::write(&strace, "100 1700000000.000000 openat(AT_FDCWD, \"/d/f\", O_RDONLY) = 3</d/f> <0.000010>\n\
        100 1700000000.000100 read(3</d/f>, \"\"..., 4096) = 4096 <0.000010>\n100 1700000000.000200 close(3</d/f>) = 0 <0.000010>\n").unwrap();
    let (a, s) = (ast.to_str().unwrap(), strace.to_str().unwrap());
    let out = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let (runner, trace) = (env!("CARGO_BIN_EXE_aeiou"), env!("CARGO_BIN_EXE_aeiou-trace"));
    for (bin, args, made) in [
        (runner, vec!["dry-run", a, "--replicas", "1", "--metrics", "--metrics-json", &out("m.json")], "m.json"),
        (runner, vec!["dry-run", a, "--replicas", "1", "--emit-trace", &out("t.jsonl")], "t.jsonl"),
        (trace, vec!["export", s, "--root", "/d", "-o", &out("e.jsonl")], "e.jsonl"),
        (trace, vec!["metrics", s, "--root", "/d", "-o", &out("d.json")], "d.json"),
    ] {
        let failed = (1..150).any(|k| {
            let o = Command::new("strace").args(["-f", "-qq", "-o", "/dev/null", "-e", "trace=close", "-e", &format!("inject=close:error=EIO:when={k}")]).arg(bin).args(&args).env_remove("AEIOU_CONFIG").output().unwrap();
            o.status.code() == Some(1) && err(&o).contains(made) && err(&o).contains("Input/output error")
        });
        assert!(failed, "{args:?}: no close that fails ends it");
        let o = Command::new(bin).args(&args).env_remove("AEIOU_CONFIG").output().unwrap();
        assert!(o.status.success() && dir.join(made).exists(), "{args:?}: {}", err(&o));
    }
}

/// What a run leaves in its directory is evidence: a run whose files there were lost after they
/// were taken, or whose order log's or report's close failed, is a failed one that says so.
#[test]
fn a_run_whose_results_are_lost_fails() {
    let dir = tmpdir("faults", "results");
    let ast = dir.join("toy.ast.json");
    let body = json!([{"stat": {"file": {"object": {"namespace": "in", "fields": {"k": {"index": "i"}}}}, "expect": ["ENOENT"]}},
        {"store": {"cache": "t", "keys": {"index": "j", "count": 1, "key": {"index": "i"}}}}]);
    std::fs::write(&ast, json!({"ast": "0.36", "name": "toy", "namespaces": {"in": {"pattern": "in/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"a": {"count": 1, "body": [{"timeline": {"name": "tl", "order": "run", "caches": [{"name": "t", "order": [{"cached": "stored"}], "capacity": 8}],
            "body": [{"parallel": {"index": "l", "width": 1, "body": [{"loop": {"index": "i", "to": 20, "body": body}}]}}]}}]}}}).to_string()).unwrap();
    std::fs::create_dir_all(dir.join("root")).unwrap();
    let once = |inject: Option<&str>| {
        let res = crate::common::results("faults", "lost");
        let mut c = inject.map_or_else(plain, |i| faulty(&[i], None));
        let o = c.arg("run").arg(&ast).arg("--root").arg(dir.join("root")).args(["--replicas", "1", "--posix", "sync", "--no-drop-caches", "--clean-namespaces", "--results"]).arg(res.prefix()).output().unwrap();
        let read = |f: &str| res.runs().first().and_then(|r| std::fs::read_to_string(r.join(f)).ok()).unwrap_or_default();
        (o, read("report.json"), read("order/a.0.order"))
    };
    // a busy machine may make the timeline late, which is not what is asked
    let run = |inject: Option<&str>| (0..20).map(|_| once(inject)).find(|(o, ..)| !err(o).contains("lateness p99")).expect("never on time");
    let (o, _, order) = run(None);
    assert!(o.status.success() && order.lines().count() > 20, "{order}{}", err(&o));
    let (o, report, _) = run(Some("syncfs:error=EIO"));
    assert_eq!(o.status.code(), Some(1), "{}{}", String::from_utf8_lossy(&o.stdout), err(&o));
    assert!(err(&o).contains("the storage lost") && err(&o).contains("Input/output error"), "{}", err(&o));
    assert!(serde_json::from_str::<Value>(&report).unwrap()["verdict"]["error"].as_str().unwrap().contains("Input/output error"), "{report}");
    for (call, what) in [("close", "the order log"), ("close", "report.json"), ("fsync", "report.json")] {
        // which call of its thread the file's own is can differ by one from run to run (a joined thread is listed in
        // /proc a moment longer, and its name read), so a sweep can step over it, as one did in CI: up to three
        let mut said = Vec::new();
        let failed = (0..3).any(|_| (1..150).any(|k| {
            let (o, ..) = run(Some(&format!("{call}:error=EIO:when={k}")));
            if !o.status.success() {
                said.push(format!("{k}: {:?} {}", o.status.code(), err(&o).lines().last().unwrap_or_default()));
            }
            o.status.code() == Some(1) && err(&o).contains(what) && err(&o).contains("Input/output error")
        }));
        assert!(failed, "no {call} that fails is said to be of {what}:\n{}", said.join("\n"));
    }
}

/// A root whose state cannot be asked (a `stat` or a directory's open answered EIO once) is not
/// an empty one: whichever call is refused, the datagen ends and the corpus there stays (it was
/// taken for a root not made yet, and a complete corpus written over).
#[test]
fn a_root_that_cannot_be_looked_at_is_not_empty() {
    let dir = tmpdir("faults", "look");
    let ast = dataset(&dir, 20);
    let root = dir.join("root");
    assert!(plain().arg("datagen").arg(&ast).arg("--root").arg(&root).output().unwrap().status.success());
    let before = corpus(&root.join("d"));
    std::fs::write(&ast, std::fs::read_to_string(&ast).unwrap().replace("5000", "70")).unwrap();
    for call in ["statx", "openat"] {
        for k in 1..6 {
            let inject = format!("{call}:error=EIO:when={k}");
            let o = faulty(&[&inject], Some(&root.join("d"))).arg("datagen").arg(&ast).arg("--root").arg(&root).output().unwrap();
            assert_eq!(o.status.code(), Some(1), "{inject}: {}{}", String::from_utf8_lossy(&o.stdout), err(&o));
            assert!(err(&o).contains(root.join("d").to_str().unwrap()), "{inject}: {}", err(&o));
            assert!(corpus(&root.join("d")) == before, "{inject}: the corpus was written over");
        }
    }
}

/// A manifest is written beside its name and renamed: a write that fails takes its own file back,
/// so the next datagen finds the root as this one did (it was refused as not empty, with no
/// manifest there for a resume).
#[test]
fn a_manifest_that_cannot_be_written_leaves_nothing() {
    let dir = tmpdir("faults", "manifest");
    let (ast, root) = (dataset(&dir, 20), dir.join("root"));
    for inject in ["fsync:error=EIO:when=1", "rename:error=EIO:when=1"] {
        let o = faulty(&[inject], None).arg("datagen").arg(&ast).arg("--root").arg(&root).output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{inject}: {}", err(&o));
        assert_eq!(std::fs::read_dir(root.join("d")).unwrap().count(), 0, "{inject}");
    }
    let o = plain().arg("datagen").arg(&ast).arg("--root").arg(&root).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
}

/// A datagen killed as it wrote its manifest leaves the file it was writing. One old enough that
/// no datagen can be writing it goes with the next datagen of the root, a resume's or a grow's
/// too; a young one is another's until it is old, and says so.
#[test]
fn a_killed_datagens_temporary_manifest_goes_with_the_next() {
    let dir = tmpdir("faults", "killed");
    let ast = dataset(&dir, 20);
    let make = |root: &Path| plain().arg("datagen").arg(&ast).arg("--root").arg(root).output().unwrap();
    let leave = |d: &Path, ago: u64| {
        std::fs::create_dir_all(d).unwrap();
        let at = d.join(".aeiou-dataset.json.tmp.4242");
        std::fs::write(&at, "{").unwrap();
        std::fs::File::open(&at).unwrap().set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(ago)).unwrap();
        at
    };
    let root = dir.join("root");
    let left = leave(&root.join("d"), 5);
    let o = make(&root);
    assert!(o.status.code() == Some(1) && left.exists(), "{}", err(&o));
    assert!(err(&o).contains(".aeiou-dataset.json.tmp.4242") && err(&o).contains("may be writing"), "{}", err(&o));
    leave(&root.join("d"), 3600);
    let o = make(&root);
    assert!(o.status.success() && !left.exists(), "{}", err(&o));
    // beside a finished corpus: a grow takes the old one, and leaves the young one
    leave(&root.join("d"), 3600);
    let o = plain().args(["datagen", "--grow", "30"]).arg(root.join("d")).output().unwrap();
    assert!(o.status.success() && !left.exists(), "{}", err(&o));
    leave(&root.join("d"), 5);
    let o = plain().args(["datagen", "--grow", "40"]).arg(root.join("d")).output().unwrap();
    assert!(o.status.success() && left.exists(), "{}", err(&o));
    // beside anything else the root is not empty, whatever their age
    let other = dir.join("other");
    let left = leave(&other.join("d"), 3600);
    std::fs::write(other.join("d/x"), "x").unwrap();
    let o = make(&other);
    assert!(o.status.code() == Some(1) && left.exists() && err(&o).contains("not empty"), "{}", err(&o));
}

/// `rank-R.txt` is all the host printed, or the run says it is not: a write of it refused is a
/// warning at the end and in the report, whichever line it was (nothing said so).
#[test]
fn a_text_file_cut_short_is_said() {
    let dir = tmpdir("faults", "text");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, json!({"ast": "0.36", "name": "toy", "actors": {"a": {"count": 1, "body": [{"compute": {"ns": 1}}]}}}).to_string()).unwrap();
    std::fs::create_dir_all(dir.join("root")).unwrap();
    let mut said = 0;
    // the calls of the main thread in turn: its lines, each to the terminal and to the text, and
    // the files of the run's directory
    for k in 1..60 {
        let res = crate::common::results("faults", "text");
        let o = faulty(&[&format!("write:error=ENOSPC:when={k}")], None).arg("run").arg(&ast).arg("--root").arg(dir.join("root")).args(["--replicas", "1", "--posix", "sync", "--no-drop-caches", "--clean-namespaces", "--results"]).arg(res.prefix()).output().unwrap();
        if !o.status.success() {
            continue;
        }
        let run = res.run();
        let text = std::fs::read(run.join("rank-0.txt")).unwrap();
        if text == o.stdout {
            continue;
        }
        assert!(err(&o).contains("rank-0.txt") && err(&o).contains("No space left on device"), "write {k}: {}", err(&o));
        let report = read(&run.join("report.json"));
        if !report["results"]["text_lost"].as_str().unwrap_or("").contains("No space left on device") {
            // the last line, the report's own, comes after it is written
            assert!(o.stdout.starts_with(&text) && String::from_utf8_lossy(&o.stdout[text.len()..]).starts_with("report "), "write {k}: {report:#}");
        }
        said += 1;
    }
    assert!(said > 5, "{said} lines of the text were refused");
}

/// A message names what went wrong, and advises what would mend it.
#[test]
fn a_failed_call_is_told_as_it_is() {
    let dir = tmpdir("faults", "words");
    let root = dir.join("root");
    let abs = |name: &str, body: Value| {
        let p = dir.join(format!("{name}.ast.json"));
        let mut d = json!({"ast": "0.36", "name": name, "actors": {"a": {"count": 1, "body": body}}});
        if name == "ds" {
            d["datasets"] = json!({"d": {"pattern": "d/{id div 10}/f{id}.bin", "layout": "whole", "access": "map", "count": 3000, "size": 100, "seed": 7}});
        } else {
            d["namespaces"] = json!({"out": {"pattern": "out/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}});
        }
        std::fs::write(&p, d.to_string()).unwrap();
        p
    };
    let file = json!({"file": {"dataset": "d", "id": 0}});
    let ds = abs("ds", json!([{"stat": {"file": file}}]));
    let run = |mut c: Command, ast: &Path, more: &[&str]| c.arg("run").arg(ast).arg("--root").arg(&root).args(["--replicas", "1", "--posix", "sync", "--no-drop-caches"]).args(more).output().unwrap();
    // a manifest's failure said once: its dataset's name was there twice
    let o = faulty(&["rename:error=EIO:when=2"], None).arg("datagen").arg(&ds).arg("--root").arg(dir.join("marks")).args(["--writers", "1", "--progress-secs", "60"]).output().unwrap();
    assert!(o.status.code() == Some(1) && err(&o).contains("writing its manifest") && err(&o).matches("dataset `d`").count() == 1, "{}", err(&o));
    // no manifest, and one that cannot be read
    let o = run(plain(), &ds, &[]);
    assert!(err(&o).contains("run `aeiou datagen` first: no manifest at"), "{}", err(&o));
    assert!(plain().arg("datagen").arg(&ds).arg("--root").arg(&root).output().unwrap().status.success());
    let o = run(faulty(&["openat:error=ESTALE"], Some(&root.join("d/.aeiou-dataset.json"))), &ds, &[]);
    assert!(o.status.code() == Some(1) && err(&o).contains("cannot read the manifest") && err(&o).contains("Stale file handle"), "{}", err(&o));
    assert!(!err(&o).contains("run `aeiou datagen` first") && !err(&o).contains("no manifest"), "{}", err(&o));
    // cleaning a namespace: a file already gone is cleaned, and an error names the file
    let obj = json!({"object": {"namespace": "out", "fields": {"k": 1}}});
    let out = abs("out", json!([{"open": {"file": obj, "flags": ["RDWR", "CREAT"]}}, {"write": {"file": obj, "len": 100}}, {"lseek": {"file": obj, "offset": 0, "whence": "SET"}}, {"read": {"file": obj, "len": 100}}, {"close": {"file": obj}}]));
    let stale = root.join("out/stale");
    for call in ["unlink", "unlinkat"] {
        for (e, code) in [("ENOENT", 0), ("EACCES", 1)] {
            std::fs::create_dir_all(root.join("out")).unwrap();
            std::fs::write(&stale, "x").unwrap();
            // a run's own, else no flag cleans it
            std::fs::write(root.join("out").join(aeiou::run::NAMESPACE_STARTED), "").unwrap();
            let o = run(faulty(&[&format!("{call}:error={e}")], Some(&stale)), &out, &["--clean-namespaces"]);
            if !stale.exists() {
                continue; // this machine's `remove_file` is the other call
            }
            assert_eq!(o.status.code(), Some(code), "{call} {e}: {}", err(&o));
            assert!(code == 0 || err(&o).contains(&format!("--clean-namespaces: removing {}: Permission denied", stale.display())), "{}", err(&o));
        }
    }
    // a short read of a file the run wrote is no corpus's fault
    let o = run(faulty(&["read:retval=0", "pread64:retval=0"], Some(&root.join("out/1"))), &out, &["--clean-namespaces"]);
    assert!(o.status.code() == Some(1) && err(&o).contains("a short read, 0 of 100 bytes") && !err(&o).contains("the corpus does not match"), "{}", err(&o));
    // one that gives more than the plan's file holds is no short read (RC5 review: "a short read, 99 of 98 bytes")
    let half = abs("half", json!([{"open": {"file": obj, "flags": ["RDWR", "CREAT"]}}, {"write": {"file": obj, "len": 50}}, {"lseek": {"file": obj, "offset": 0, "whence": "SET"}}, {"read": {"file": obj, "len": 100}}, {"close": {"file": obj}}]));
    let o = run(faulty(&["read:retval=99", "pread64:retval=99"], Some(&root.join("out/1"))), &half, &["--clean-namespaces"]);
    assert!(o.status.code() == Some(1) && err(&o).contains("a read of 99 bytes where 50 were planned: the file goes on past the end") && !err(&o).contains("short"), "{}", err(&o));
}

/// A datagen that ends because a manifest of its own could not be written is not writing any
/// more, and says so there: whichever write it was, of a new corpus or a grow, the next command
/// goes on at once (`--resume` was refused for a minute, "it may still be writing").
#[test]
fn a_datagen_that_failed_at_a_manifest_is_finished_at_once() {
    let dir = tmpdir("faults", "stopped");
    let (ast, grown) = (dataset(&dir, 20), dir.join("grown.ast.json"));
    std::fs::write(&grown, std::fs::read_to_string(&ast).unwrap().replace("\"count\":20", "\"count\":30")).unwrap();
    let make = |ast: &Path, root: &Path| {
        let o = plain().arg("datagen").arg(ast).arg("--root").arg(root).output().unwrap();
        assert!(o.status.success(), "{}", err(&o));
        corpus(&root.join("d"))
    };
    let (small, large) = (make(&ast, &dir.join("small")), make(&grown, &dir.join("large")));
    for grow in [false, true] {
        for call in ["rename", "fsync"] {
            for k in 1..8 {
                let root = dir.join(format!("{grow}-{call}-{k}"));
                let d = root.join("d");
                if grow {
                    make(&ast, &root);
                }
                let mut c = faulty(&[&format!("{call}:error=EIO:when={k}")], None);
                if grow { c.args(["datagen", "--grow", "30"]).arg(&d) } else { c.arg("datagen").arg(&ast).arg("--root").arg(&root) };
                let o = c.output().unwrap();
                if o.status.success() {
                    continue; // it makes fewer
                }
                let state = std::fs::read_to_string(d.join(".aeiou-dataset.json")).ok().map(|t| serde_json::from_str::<Value>(&t).unwrap()["state"].clone());
                let mut c = plain();
                match state.as_ref().and_then(|s| s.as_str()) {
                    None => c.arg("datagen").arg(&ast).arg("--root").arg(&root),
                    Some("complete") => c.args(["datagen", "--grow", "30"]).arg(&d),
                    Some(_) => c.args(["datagen", "--resume"]).arg(&d),
                };
                let o = c.output().unwrap();
                assert!(o.status.success(), "grow {grow}, {call} {k}, left {state:?}: {}", err(&o));
                assert!(corpus(&d) == if grow { large.clone() } else { small.clone() }, "grow {grow}, {call} {k}");
            }
        }
    }
}

/// A pipe given as a trace file's name is written to, and a symbolic link followed (RC5: a file was
/// renamed over either, and for root over `/dev/null`).
#[test]
fn a_trace_files_name_that_is_no_file_is_not_replaced() {
    use std::os::unix::fs::FileTypeExt;
    let dir = crate::common::tmpdir("faults", "special");
    let strace = dir.join("s.txt");
    std::fs::write(&strace, "1 10:00:00.000001 openat(AT_FDCWD, \"/r/a\", O_RDONLY) = 3</r/a> <0.000010>\n1 10:00:00.000002 read(3</r/a>, \"\"..., 100) = 100 <0.000010>\n1 10:00:00.000003 close(3</r/a>) = 0 <0.000010>\n").unwrap();
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "t", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": 1, "seed": 1}}, "actors": {"a": {"body": [{"stat": {"file": {"object": {"namespace": "o", "fields": {"k": 0}}}}}]}}}"#).unwrap();
    for tool in ["emit", "export"] {
        let write = |to: &std::path::Path| {
            let mut c = if tool == "emit" {
                let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
                c.args(["dry-run", ast.to_str().unwrap(), "--replicas", "1", "--emit-trace"]).arg(to);
                c
            } else {
                let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou-trace"));
                c.args(["export", "--root", "/r", "-o"]).arg(to).arg(&strace);
                c
            };
            let o = c.env_remove("AEIOU_CONFIG").output().unwrap();
            assert!(o.status.success(), "{tool}: {}", String::from_utf8_lossy(&o.stderr));
        };
        let (plain, link, pipe) = (dir.join(format!("{tool}.jsonl")), dir.join(format!("{tool}.link")), dir.join(format!("{tool}.pipe")));
        std::fs::write(&plain, "old").unwrap();
        std::os::unix::fs::symlink(&plain, &link).unwrap();
        write(&link);
        let text = std::fs::read_to_string(&plain).unwrap();
        assert!(link.symlink_metadata().unwrap().is_symlink() && text.starts_with("{\"aeiou_trace\":"), "{tool}: {text}");
        let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        // held open both ways, so neither side waits, and read once the tool has ended
        let mut held = std::fs::File::options().read(true).write(true).open(&pipe).unwrap();
        write(&pipe);
        assert!(pipe.symlink_metadata().unwrap().file_type().is_fifo(), "{tool}: the pipe was replaced");
        let mut got = vec![0u8; text.len()];
        std::io::Read::read_exact(&mut held, &mut got).unwrap();
        assert_eq!(String::from_utf8(got).unwrap(), text, "{tool}");
    }
    assert!(std::fs::read_dir(&*dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with('.')), "nothing left beside");
}

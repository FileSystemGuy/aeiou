//! The `trace` node (`DESIGN_REVIEW.md` §3.58): a trace file is loaded against its sha256,
//! walked in line order by the dry run (lane and ordinal as the indices), run with one
//! thread per lane (the blocking backends) or one task per lane on an event loop under the
//! open table and path order, checked against `--root` before the gate, cleaned by
//! `--clean-namespaces`, and refused where the design says (V16). The fixtures are written
//! here, as `aeiou-trace export` writes them.
use std::path::{Path, PathBuf};

use aeiou::backend::BackendKind;
use aeiou::dryrun;
use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::run::{self, RunOpts};
use sha2::{Digest, Sha256};

fn tmpdir(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("trace-test", tag)
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Write `lines` as a trace file and an abstract that is one `trace` node in an actor of
/// `count` instances (`None`: the default, `gpus`); returns the abstract's path.
fn abstract_with(dir: &Path, lines: &str, count: Option<i64>) -> PathBuf {
    let text = lines.trim_start().to_string();
    std::fs::write(dir.join("t.jsonl"), &text).unwrap();
    let count = count.map(|c| format!(r#""count": {c},"#)).unwrap_or_default();
    let ast = format!(
        r#"{{"ast": "0.36", "name": "trace_test", "doc": "t", "params": {{}}, "datasets": {{}},
            "actors": {{"app": {{{count} "body": [{{"trace": {{"file": "t.jsonl", "sha256": "{}"}}}}]}}}}}}"#,
        sha(text.as_bytes())
    );
    let p = dir.join("t.ast.json");
    std::fs::write(&p, ast).unwrap();
    p
}

fn leaked(path: &Path, gpus: i64) -> (&'static aeiou::Loaded, &'static Model<'static>) {
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load(path).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(Config { seed: 1, replicas: gpus, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static mut Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    model.traces = loaded.traces.clone();
    (loaded, model)
}

fn opts(root: &Path, backend: BackendKind, clean: bool) -> RunOpts {
    RunOpts {
        root: root.to_path_buf(),
        endpoints: Default::default(),
        backend,
        s3: aeiou::backend::S3Api::Blocking,
        buffer_bytes: 1 << 20,
        threads: 0,
        write_compress: 1,
        time_scale: 0.0,
        uring: Default::default(),
        mmap: Default::default(),
        mmap_consume: Default::default(),
        aio_depth: 0,
        clean_namespaces: clean,
        expect_fingerprint: None,
        expect_demand: None,
        stale_window_ns: 60_000_000_000,
        expect_dataset_ids: vec![],
        rank: 0,
        ranks: 1,
        rank_rotate: 0,
        max_gap: None,
        require_cold: false,
        drop_caches: false,
        timeline: Default::default(),
    }
}

/// Two lanes over a shared open, a file the trace creates and another lane then reads
/// (path order), a group, a failed stat, and gaps.
const FIXTURE: &str = r#"
{"aeiou_trace":1,"source":"strace","root":"/d","lanes":2,"lines":19,"opens":4,"creates":["out/new","out/final"],"notes":{}}
{"lane":0,"t":0,"dur":1000,"op":"open","fd":0,"path":"shared","flags":["RDONLY","CLOEXEC"]}
{"lane":0,"t":2000,"dur":1000,"op":"fstat","fd":0}
{"lane":0,"t":4000,"dur":1000,"op":"read","fd":0,"offset":0,"len":4096,"ret":4096}
{"lane":1,"t":4500,"dur":1000,"op":"read","fd":0,"offset":4096,"len":4096,"ret":4096}
{"lane":1,"t":6000,"dur":1000,"op":"open","fd":1,"path":"own","flags":["RDONLY"]}
{"lane":1,"t":8000,"dur":1000,"op":"read","fd":1,"len":100,"ret":100}
{"lane":1,"t":10000,"dur":1000,"op":"read","fd":1,"len":100,"ret":100}
{"lane":1,"t":12000,"dur":1000,"op":"submit","ops":[{"op":"read","fd":1,"offset":0,"len":50,"ret":50},{"op":"read","fd":1,"offset":100,"len":50,"ret":50},{"op":"read","fd":1,"offset":200,"len":50,"ret":50}]}
{"lane":1,"t":14000,"dur":1000,"op":"close","fd":1}
{"lane":0,"t":15000,"dur":1000,"op":"open","fd":2,"path":"out/new","flags":["WRONLY","CREAT","TRUNC"],"mode":420}
{"lane":0,"t":17000,"dur":1000,"op":"write","fd":2,"len":1000,"ret":1000}
{"lane":0,"t":19000,"dur":1000,"op":"close","fd":2}
{"lane":0,"t":21000,"dur":1000,"op":"rename","path":"out/new","to":"out/final"}
{"lane":1,"t":23000,"dur":1000,"op":"open","fd":3,"path":"out/final","flags":["RDONLY"]}
{"lane":1,"t":25000,"dur":1000,"op":"read","fd":3,"len":4096,"ret":1000}
{"lane":1,"t":27000,"dur":1000,"op":"close","fd":3}
{"lane":1,"t":29000,"dur":1000,"op":"close","fd":0}
{"lane":1,"t":31000,"dur":1000,"op":"stat","path":"missing","ret":"ENOENT"}
{"lane":0,"t":33000,"dur":1000,"op":"close","fd":0}
"#;

fn populate(root: &Path) {
    std::fs::create_dir_all(root.join("out")).unwrap();
    std::fs::write(root.join("shared"), vec![b'x'; 9000]).unwrap();
    std::fs::write(root.join("own"), vec![b'y'; 300]).unwrap();
}

#[test]
fn loads_against_its_sha256_and_indexes_lanes_opens_and_dependencies() {
    let d = tmpdir("load");
    let p = abstract_with(&d, FIXTURE, Some(1));
    let loaded = aeiou::load(&p).unwrap();
    let tf = loaded.traces.get("t.jsonl").expect("the trace is loaded with the document");
    assert_eq!((tf.lanes(), tf.opens.len(), tf.lines.len(), tf.ops), (2, 4, 19, 21));
    // open 0 is used by both lanes (shared), closed twice; the group's members are uses
    assert_eq!((tf.opens[0].uses, tf.opens[0].closes), (3, 2));
    assert_eq!((tf.opens[1].uses, tf.opens[1].closes), (5, 1));
    assert_eq!(tf.header.creates, vec!["out/new", "out/final"]);
    assert_eq!(tf.inputs, vec!["shared", "own"]);
    assert_eq!(tf.read_extent["shared"], 8192);
    assert_eq!(tf.read_extent["own"], 250);
    assert_eq!(tf.peak_open, 3); // lane 0's `shared` and `out/new`, and one of lane 1's
    // path order: the reader's open of out/final waits for the rename (a changing op before it)
    let g_open_final = tf.lines[14].g0;
    let dep = tf.deps(g_open_final);
    assert!(matches!(dep, [d] if !d.mutating && d.mk == 1), "out/final is a path the trace changes: {dep:?}");
    // reads of a never-changed path carry no dependency
    assert!(tf.deps(tf.lines[2].g0).is_empty());

    // a changed file is refused by its hash
    let text = std::fs::read_to_string(d.join("t.jsonl")).unwrap() + "\n";
    std::fs::write(d.join("t.jsonl"), text).unwrap();
    let e = match aeiou::load(&p) {
        Ok(_) => panic!("a changed trace file loaded"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("sha256"), "{e}");
}

#[test]
fn dry_run_walks_in_line_order_with_lane_and_ordinal_as_indices() {
    let d = tmpdir("dry");
    let p = abstract_with(&d, FIXTURE, Some(1));
    let (_, model) = leaked(&p, 1);
    let filter = dryrun::Filter { actor: 0, ..Default::default() };
    let mut r = dryrun::run(model, 1, Some(filter)).unwrap();
    assert_eq!(r.total.total.ops, 21);
    assert_eq!(r.total.total.bytes_read, 4096 * 2 + 200 + 150 + 1000);
    assert_eq!(r.total.total.bytes_written, 1000);
    let lines = r.total.take_lines();
    assert!(lines[0].starts_with("app#0 [0,0] open shared"), "{}", lines[0]);
    assert!(lines[3].starts_with("app#0 [1,0] read shared off=4096"), "{}", lines[3]);
    // the group's members share the line's ordinal; the ordinal counts lines per lane
    assert!(lines[7].starts_with("app#0 [1,4] read own off=0 len=50") && lines[9].starts_with("app#0 [1,4] read own off=200"), "{} / {}", lines[7], lines[9]);
    assert!(lines[10].starts_with("app#0 [1,5] close own"), "{}", lines[10]);
    assert!(lines.last().unwrap().starts_with("app#0 [0,7] close shared"), "{}", lines.last().unwrap());
    // the gaps are compute
    assert!(r.total.compute_ns > 0);

    // the metrics walk sees the same ops, one group of three as a fan-out, a lane as a context
    let m = dryrun::run_with(model, 1, None, Some(aeiou::metrics::Opts::default())).unwrap();
    assert_eq!(m.total.fingerprint, r.total.fingerprint);
    let mm = m.total.metrics.as_ref().unwrap();
    assert_eq!(mm.fan_out.get(&3), Some(&1));
    assert!(mm.depth.is_empty());
}

#[test]
fn runs_with_the_dry_runs_fingerprint_under_every_backend() {
    let d = tmpdir("run");
    let p = abstract_with(&d, FIXTURE, Some(1));
    let (_, model) = leaked(&p, 1);
    let dry = dryrun::run(model, 1, None).unwrap();
    let root = d.join("root");
    populate(&root);
    // the blocking drivers (one thread per lane) and the event loops (one task per lane,
    // the group's members in flight together) must give the same run
    for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Mmap, BackendKind::Uring, BackendKind::LibAio] {
        // what the trace creates must be absent, so every run but the first cleans up
        for p in ["out/final", "out/new"] {
            let _ = std::fs::remove_file(root.join(p));
        }
        let rep = run::run(model, opts(&root, be, false)).unwrap();
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        assert_eq!(rep.stats.ops, 21);
        assert_eq!(rep.stats.bytes_written, 1000);
        assert_eq!(rep.stats.expected_errors, 1);
        assert_eq!(std::fs::metadata(root.join("out/final")).unwrap().len(), 1000);
        if be.event_loop() {
            // the lanes are tasks on the loop, not threads
            assert_eq!(rep.stats.threads, 1, "{}", be.describe());
        }
    }
}

#[test]
fn a_read_over_4_gib_moves_what_sync_moves_under_every_backend() {
    // An SQE carries its length in 32 bits: a read of 4 GiB + 4096 cast whole went to the
    // ring as a read of 4096, and on an 8 KiB file returned 4096 where `pread` returns 8192.
    // The kernel moves at most MAX_RW_COUNT in one call whatever the API, so every backend
    // issues the length `sync` does and returns the same count. Nothing over 8 KiB is touched.
    let lines = r#"
{"aeiou_trace":1,"source":"strace","root":"/d","lanes":1,"lines":3,"opens":1,"creates":[],"notes":{}}
{"lane":0,"t":0,"dur":100,"op":"open","fd":0,"path":"big","flags":["RDONLY"]}
{"lane":0,"t":200,"dur":100,"op":"read","fd":0,"offset":0,"len":4294971392,"ret":8192}
{"lane":0,"t":400,"dur":100,"op":"close","fd":0}
"#;
    let d = tmpdir("over4g");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let dry = dryrun::run(model, 1, None).unwrap();
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("big"), vec![b'z'; 8192]).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring, BackendKind::UringDirect, BackendKind::LibAio] {
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        assert_eq!(rep.stats.bytes_read, 8192, "{}", be.describe());
    }
}

#[test]
fn path_order_makes_a_reader_wait_for_the_writer_whatever_the_lanes_timing() {
    // lane 1 reads a file lane 0 writes much later in the trace; with a time scale the
    // reader would start first, and path order holds it until the write and close are done
    let lines = r#"
{"aeiou_trace":1,"source":"strace","root":"/d","lanes":2,"lines":7,"opens":2,"creates":["f"],"notes":{}}
{"lane":1,"t":0,"dur":100,"op":"stat","path":"other"}
{"lane":0,"t":5000000,"dur":100,"op":"open","fd":0,"path":"f","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":0,"t":5000200,"dur":100,"op":"write","fd":0,"len":8192,"ret":8192}
{"lane":0,"t":5000400,"dur":100,"op":"close","fd":0}
{"lane":1,"t":5000600,"dur":100,"op":"open","fd":1,"path":"f","flags":["RDONLY"]}
{"lane":1,"t":5000800,"dur":100,"op":"read","fd":1,"len":8192,"ret":8192}
{"lane":1,"t":5001000,"dur":100,"op":"close","fd":1}
"#;
    let d = tmpdir("order");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("other"), b"").unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring, BackendKind::LibAio] {
        for _ in 0..5 {
            let _ = std::fs::remove_file(root.join("f"));
            let rep = run::run(model, opts(&root, be, false)).unwrap();
            assert_eq!(rep.stats.ops, 7, "{}", be.describe());
            assert_eq!(rep.stats.bytes_read, 8192, "{}", be.describe());
        }
    }
}

#[test]
fn root_checks_before_the_gate_and_clean_namespaces() {
    let d = tmpdir("checks");
    let p = abstract_with(&d, FIXTURE, Some(1));
    let (loaded, _) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    let root = d.join("root");
    std::fs::create_dir_all(root.join("out")).unwrap();
    // inputs missing
    let e = aeiou::trace::check_root(tf, &root, true).unwrap_err().to_string();
    assert!(e.contains("shared") && e.contains("--root"), "{e}");
    populate(&root);
    // an input shorter than the trace reads
    std::fs::write(root.join("shared"), vec![b'x'; 100]).unwrap();
    let e = aeiou::trace::check_root(tf, &root, true).unwrap_err().to_string();
    assert!(e.contains("100 bytes") && e.contains("8192"), "{e}");
    populate(&root);
    let c = aeiou::trace::check_root(tf, &root, true).unwrap();
    assert_eq!((c.inputs, c.creates), (2, 2));
    // a created path present is refused; `clean` removes exactly the creates
    std::fs::write(root.join("out/final"), b"old").unwrap();
    std::fs::write(root.join("keep"), b"mine").unwrap();
    let e = aeiou::trace::check_root(tf, &root, true).unwrap_err().to_string();
    assert!(e.contains("out/final") && e.contains("--clean-namespaces"), "{e}");
    // a host other than rank 0 does not check the creates (rank 0 checks them after its clean)
    aeiou::trace::check_root(tf, &root, false).unwrap();
    assert_eq!(aeiou::trace::clean(tf, &root).unwrap(), 1);
    assert!(root.join("keep").exists() && !root.join("out/final").exists());
    aeiou::trace::check_root(tf, &root, true).unwrap();
}

/// `--clean-namespaces` never removes what was there before the trace (RC7, 2026-12-31): not what
/// the trace renamed, whichever export wrote the file, nor a directory that holds something the
/// trace did not make; a second replay is refused instead, by name.
#[test]
fn clean_namespaces_keeps_what_the_trace_did_not_make() {
    let d = tmpdir("kept");
    let ops = r#"{"lane":0,"op":"rename","path":"out","to":"out.old"}
{"lane":0,"op":"mkdir","path":"out","mode":493}
{"lane":0,"op":"open","fd":0,"path":"out/new","flags":["WRONLY","CREAT","EXCL"],"mode":420}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"mkdir","path":"t","mode":493}
{"lane":0,"op":"open","fd":1,"path":"t/a","flags":["WRONLY","CREAT","EXCL"],"mode":420}
{"lane":0,"op":"close","fd":1}
{"lane":0,"op":"rename","path":"t","to":"e"}
{"lane":0,"op":"open","fd":2,"path":"out/model","flags":["WRONLY","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"close","fd":2}
{"lane":0,"op":"open","fd":3,"path":"out.old/log","flags":["WRONLY","CREAT","APPEND"],"mode":420}
{"lane":0,"op":"close","fd":3}
"#;
    // this export's header, and v0.10.3's
    for (tag, lists) in [("new", r#""creates":["t","t/a","e","e/a"],"moved_to":["out.old"]"#), ("old", r#""creates":["out.old","out/new","t","t/a","e","out/model","out.old/log"]"#)] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,{lists}}}\n{ops}"), Some(1));
        let root = d.join(tag);
        std::fs::create_dir_all(root.join("out")).unwrap();
        std::fs::write(root.join("out/model"), b"mine").unwrap();
        std::fs::write(root.join("out/log"), b"mine").unwrap();
        let run = || {
            let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
                .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--clean-namespaces", "--no-drop-caches", "--time-scale", "0"])
                .env_remove("AEIOU_CONFIG").output().unwrap();
            (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string())
        };
        let (ok, e) = run();
        assert!(ok, "{tag}: {e}");
        // something of the person's in a directory the trace made
        std::fs::write(root.join("e/mine"), b"mine").unwrap();
        let (ok, e) = run();
        assert!(!ok && e.contains("out.old") && e.contains("put the tree back"), "{tag}: {e}");
        assert!(e.contains("move it aside"), "{tag}: {e}");
        for f in ["model", "log"] {
            assert_eq!(std::fs::read(root.join("out.old").join(f)).unwrap(), b"mine", "{tag}");
        }
        // the tree put back
        std::fs::remove_dir_all(root.join("out")).unwrap();
        std::fs::rename(root.join("out.old"), root.join("out")).unwrap();
        let (ok, e) = run();
        assert!(!ok && e.contains("exists, and the trace creates it") && e.contains("e (") && root.join("e/mine").exists(), "{tag}: {e}");
        assert!(root.join("e/a").exists(), "{tag}: refused before anything is removed");
        std::fs::remove_dir_all(root.join("e")).unwrap();
        let (ok, e) = run();
        assert!(ok && root.join("out.old/model").exists(), "{tag}: {e}");
    }
}

/// A name that is a directory and later a file, made there or renamed there (RC13): the option stopped with
/// "Not a directory" at what the directory had held, some already removed; and what an interrupted replay left
/// of the directory was refused, the export not listing it. A person's file in it is still refused.
#[test]
fn a_directory_that_becomes_a_file_is_cleaned_at_any_point() {
    let d = tmpdir("dir-to-file");
    let made = ["mkdir(\"/d/work\", 0777) = 0", "openat(AT_FDCWD</d>, \"/d/work/w\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</d/work/w>", "close(3</d/work/w>) = 0", "unlink(\"/d/work/w\") = 0", "rmdir(\"/d/work\") = 0"];
    let file = |n: &str| [format!("openat(AT_FDCWD</d>, \"/d/{n}\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</d/{n}>"), format!("close(3</d/{n}>) = 0")];
    for (tag, last) in [("made", file("work").to_vec()), ("renamed", [&file("tmp")[..], &["rename(\"/d/tmp\", \"/d/work\") = 0".to_string()]].concat())] {
        let text: String = made.iter().map(|c| c.to_string()).chain(last).enumerate().map(|(i, c)| format!("7 1700000000.{:06} {c} <0.000010>\n", i * 1000)).collect();
        let mut out = Vec::new();
        aeiou::export::strace(&|| Ok(Box::new(text.as_bytes())), "/d", &[], None, &mut out).unwrap();
        let p = abstract_with(&d, std::str::from_utf8(&out).unwrap(), Some(1));
        let root = d.join(tag);
        std::fs::create_dir_all(&root).unwrap();
        let run = || {
            let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
                .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--clean-namespaces", "--no-drop-caches", "--time-scale", "0"])
                .env_remove("AEIOU_CONFIG").output().unwrap();
            (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string())
        };
        for pass in 0..2 {
            let (ok, e) = run();
            assert!(ok && root.join("work").is_file(), "{tag} {pass}: {e}");
        }
        // stopped while the directory stood
        std::fs::remove_file(root.join("work")).unwrap();
        std::fs::create_dir(root.join("work")).unwrap();
        std::fs::write(root.join("work/w"), b"").unwrap();
        std::fs::write(root.join("work/mine"), b"mine").unwrap();
        let (ok, e) = run();
        assert!(!ok && e.contains("work") && e.contains("exists, and the trace creates it") && root.join("work/mine").exists() && root.join("work/w").exists(), "{tag}: {e}");
        std::fs::remove_file(root.join("work/mine")).unwrap();
        let (ok, e) = run();
        assert!(ok && root.join("work").is_file(), "{tag}: {e}");
    }
}

/// A directory of the person's replaced whole by the trace's own (RC13): a file of it the trace rewrote in
/// place first is not listed, so the run on the tree as it was is not refused, whose advice removed that
/// file; nor after two such swaps, or one by way of another name, nor one a rename brought.
#[test]
fn a_person_s_directory_the_trace_replaces_is_not_listed_by_what_it_held() {
    let d = tmpdir("swapped");
    let file = |p: &str| vec![format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</d/{p}>"), format!("close(3</d/{p}>) = 0")];
    let call = |c: &str| vec![c.to_string() + " = 0"];
    let new = || [call("mkdir(\"/d/out.new\", 0777)"), file("out.new/m")].concat();
    let (rm, mv) = ([call("unlink(\"/d/out/s\")"), call("rmdir(\"/d/out\")")].concat(), call("rename(\"/d/out.new\", \"/d/out\")"));
    let again = [new(), call("unlink(\"/d/out/m\")"), call("rmdir(\"/d/out\")"), mv.clone()].concat();
    let aside = call("rename(\"/d/out\", \"/d/out.old\")");
    for (tag, calls) in [
        ("once", [file("out/s"), new(), rm.clone(), mv.clone()].concat()),
        ("twice", [file("out/s"), new(), rm.clone(), mv.clone(), again].concat()),
        ("aside", [file("out/s"), new(), aside, mv.clone()].concat()),
        // `own` is the trace's, and the person's `out/s` comes to it, where it had made one
        ("brought", [call("mkdir(\"/d/own\", 0777)"), file("own/s"), call("unlink(\"/d/own/s\")"), call("rename(\"/d/out/s\", \"/d/own/s\")"), file("own/s"), call("unlink(\"/d/own/s\")"), call("rmdir(\"/d/own\")"), new(), call("rename(\"/d/out.new\", \"/d/own\")")].concat()),
    ] {
        let text: String = calls.iter().enumerate().map(|(i, c)| format!("7 1700000000.{:06} {c} <0.000010>\n", i * 1000)).collect();
        let mut out = Vec::new();
        aeiou::export::strace(&|| Ok(Box::new(text.as_bytes())), "/d", &[], None, &mut out).unwrap();
        let out = std::str::from_utf8(&out).unwrap();
        let h: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
        let listed: Vec<&str> = h["creates"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
        assert!(!listed.contains(&"out/s") && !listed.contains(&"own/s") && !listed.contains(&"out"), "{tag}: {h}");
        let p = abstract_with(&d, out, Some(1));
        let root = d.join(tag);
        std::fs::create_dir_all(root.join("out")).unwrap();
        std::fs::write(root.join("out/s"), b"mine").unwrap();
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--no-drop-caches", "--time-scale", "0"])
            .env_remove("AEIOU_CONFIG").output().unwrap();
        assert!(o.status.success(), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
    }
}

/// A run that is refused for what is under the root has removed nothing with `--clean-namespaces`,
/// of this trace's or another's (RC8: the trace's other files went first).
#[test]
fn a_refused_clean_removes_nothing() {
    let d = tmpdir("refused-clean");
    for (tag, header, there, missing) in [
        ("in doubt", r#""creates":["out"],"in_doubt":["log"]"#, "log", "log"),
        ("no input", r#""creates":["out"]"#, "out", "in"),
        ("renamed over", r#""creates":["out"],"moved_to":["new"]"#, "new", "new"),
        ("not its own in its directory", r#""creates":["n","n/a","out"]"#, "n/mine", "n"),
        ("the same", r#""creates":["n","n/s","out"]"#, "n/s/mine", "n/s"),
    ] {
        let line = if tag == "no input" { r#"{"lane":0,"op":"stat","path":"in"}"# } else { r#"{"lane":0,"op":"mkdir","path":"x","mode":493}"# };
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,{header}}}\n{line}\n"), Some(1));
        let root = d.join(tag);
        for f in ["out", there] {
            let f = root.join(f);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"mine").unwrap();
        }
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--clean-namespaces", "--no-drop-caches"])
            .env_remove("AEIOU_CONFIG").output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && e.contains(&format!("{missing} (")), "{tag}: {e}");
        assert!(root.join("out").exists() && root.join(there).exists(), "{tag}: {e}");
    }
}

/// A file the trace found there under one name and lists in `creates` under another, a link of the person's
/// between the two (`results -> big/results`, and `mv results/res.csv results/res.bak; seq 100 > results/res.csv`),
/// is refused, the option not offered, and not removed with it (RC12).
#[test]
fn a_file_of_two_names_is_not_removed_by_the_one_the_trace_made() {
    let d = tmpdir("two-names");
    let made = r#"{"lane":0,"op":"open","fd":0,"path":"big/r/f","flags":["WRONLY","CREAT"],"mode":420}"#;
    for (tag, ops, doubt) in [
        ("through a directory it makes later", r#"{"lane":0,"op":"stat","path":"dir"}
{"lane":0,"op":"mkdir","path":"big/r/d","mode":493}"#, ""),
        ("renamed", r#"{"lane":0,"op":"rename","path":"r/f","to":"r/f.bak"}"#, ""),
        ("looked at", r#"{"lane":0,"op":"stat","path":"r/f"}"#, ""),
        ("by a link to it", r#"{"lane":0,"op":"stat","path":"last"}"#, ""),
        ("in doubt", r#"{"lane":0,"op":"open","fd":0,"path":"r/f","flags":["WRONLY","CREAT","APPEND"],"mode":420}"#, r#","in_doubt":["r/f"],"in_doubt_sizes":{"r/f":4}"#),
    ] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[\"big/r/f\",\"big/r/d\",\"out\"]{doubt}}}\n{ops}\n{}\n", if doubt.is_empty() { made } else { "" }), Some(1));
        let root = d.join(tag);
        std::fs::create_dir_all(root.join("big/r")).unwrap();
        std::fs::write(root.join("big/r/f"), b"mine").unwrap();
        std::os::unix::fs::symlink("big/r", root.join("r")).unwrap();
        std::os::unix::fs::symlink("r/f", root.join("last")).unwrap();
        std::fs::create_dir_all(root.join("big/r/d")).unwrap();
        std::os::unix::fs::symlink("big/r/d", root.join("dir")).unwrap();
        for option in [false, true] {
            std::fs::write(root.join("out"), b"left").unwrap();
            let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
                .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", if option { "." } else { root.to_str().unwrap() }, "--no-drop-caches"])
                .current_dir(&root).args(option.then_some("--clean-namespaces")).env_remove("AEIOU_CONFIG").output().unwrap();
            let e = String::from_utf8_lossy(&o.stderr);
            assert!(!o.status.success() && e.contains("big/r/") && e.contains("the same file") && !e.contains("or pass --clean"), "{tag} {option}: {e}");
            assert!(root.join("out").exists() && std::fs::read(root.join("big/r/f")).is_ok_and(|b| b == b"mine"), "{tag} {option}: {e}");
        }
    }
}

/// Two names of one file that lose nothing by the clean are not refused, in place on the program's own tree: a
/// link the trace only removes, to what it made (`rm latest; ln -s run_1 latest`), and a hard link (RC12).
#[test]
fn a_link_the_trace_removes_and_a_hard_link_are_no_second_name() {
    let d = tmpdir("no-second-name");
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":["run_1","run_1/m"]}
{"lane":0,"op":"stat","path":"best"}
{"lane":0,"op":"mkdir","path":"run_1","mode":493}
{"lane":0,"op":"open","fd":0,"path":"run_1/m","flags":["WRONLY","CREAT"],"mode":420}
{"lane":0,"op":"stat","path":"latest"}
{"lane":0,"op":"unlink","path":"latest"}
"#, Some(1));
    let root = d.join("root");
    std::fs::create_dir_all(root.join("run_1")).unwrap();
    std::fs::write(root.join("run_1/m"), b"mine").unwrap();
    std::fs::hard_link(root.join("run_1/m"), root.join("best")).unwrap();
    std::os::unix::fs::symlink("run_1", root.join("latest")).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--no-drop-caches", "--clean-namespaces"])
        .env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read(root.join("best")).unwrap(), b"mine");
}

/// A file in doubt that the clean removes by another right, another trace of the abstract having made
/// it or an output namespace's root being emptied, refuses nothing (RC8); one in a dataset below it does.
#[test]
fn a_clean_s_other_rights_are_not_refused() {
    let d = tmpdir("rights");
    let made = r#"{"aeiou_trace":1,"lanes":1,"creates":["log"]}
{"lane":0,"op":"open","fd":0,"path":"log","flags":["WRONLY","CREAT","EXCL"],"mode":420}
{"lane":0,"op":"close","fd":0}
"#;
    let doubted = |p: &str| made.replace(r#""creates":["log"]"#, &format!(r#""creates":[],"in_doubt":["{p}"]"#)).replace(r#""EXCL""#, r#""APPEND""#).replace(r#""path":"log""#, &format!(r#""path":"{p}""#));
    let (makes, appends, inside, kept) = (made.to_string(), doubted("log"), doubted("out/log"), doubted("out/data/log"));
    let out = r#""out": {"pattern": "out/f_{i}", "fields": {"i": "int"}, "size": 1, "seed": 1}"#;
    for (tag, namespaces, traces, ok) in [
        ("made by another", "", vec![&makes, &appends], true),
        ("made by another, after", "", vec![&appends, &makes], true),
        ("in an output namespace", out, vec![&inside], true),
        ("in an input below it", &format!(r#"{out}, "data": {{"pattern": "out/data/f_{{i}}", "fields": {{"i": "int"}}, "size": 1, "seed": 1, "input": true}}"#), vec![&kept], false),
        ("alone", "", vec![&appends], false),
    ] {
        let mut actors = vec![];
        for (k, t) in traces.iter().enumerate() {
            std::fs::write(d.join(format!("t{k}.jsonl")), t).unwrap();
            actors.push(format!(r#""a{k}": {{"count": 1, "body": [{{"trace": {{"file": "t{k}.jsonl", "sha256": "{}"}}}}]}}"#, sha(t.as_bytes())));
        }
        let ast = format!(r#"{{"ast": "0.36", "name": "rights", "doc": "t", "params": {{}}, "datasets": {{}}, "namespaces": {{{namespaces}}}, "actors": {{{}}}}}"#, actors.join(", "));
        std::fs::write(d.join("r.ast.json"), ast).unwrap();
        let loaded = aeiou::load(&d.join("r.ast.json")).unwrap();
        let root = d.join(tag);
        for f in ["log", "out/log", "out/data/log"] {
            std::fs::create_dir_all(root.join(f).parent().unwrap()).unwrap();
            std::fs::write(root.join(f), b"x").unwrap();
        }
        let mut t: Vec<_> = loaded.traces.values().collect();
        t.sort_by(|x, y| x.name.cmp(&y.name));
        let r = aeiou::trace::check_clean(&loaded.ast, &t, &root);
        assert!(r.is_ok() == ok && r.as_ref().err().is_none_or(|e| e.to_string().contains("it may be your own")), "{tag}: {r:?}");
    }
}

/// A file missing under the root may be one a call the trace file leaves out made (a `link`, git's):
/// the refusal says so (RC7), and says nothing of it where there is none.
#[test]
fn a_missing_input_is_said_to_be_perhaps_a_links() {
    let d = tmpdir("links");
    for (notes, want) in [(r#"{"not_counted:link":9,"calls_not_exported":1}"#, true), (r#"{"not_counted:chmod":2}"#, false)] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[],\"notes\":{notes}}}\n{{\"lane\":0,\"op\":\"stat\",\"path\":\"x\"}}\n"), Some(1));
        let (loaded, _) = leaked(&p, 1);
        let e = aeiou::trace::check_root(loaded.traces.get("t.jsonl").unwrap(), &d, true).unwrap_err().to_string();
        assert!(e.contains("must be under --root") && e.contains("leaves out made it, of link (9)") == want && e.contains("leaves out") == want, "{e}");
    }
}

/// An input whose name an export wrote without its secret is under its own name on the disk: the
/// refusal says what to do (RC13).
#[test]
fn a_missing_input_whose_name_held_a_secret_says_to_give_the_file_the_written_name() {
    let d = tmpdir("redacted-name");
    for (name, want) in [("f?token=REDACTED-1", true), ("f%3Ftoken%3DREDACTED-1", true), ("f?token=5", false)] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[]}}\n{{\"lane\":0,\"op\":\"stat\",\"path\":\"{name}\"}}\n"), Some(1));
        let (loaded, _) = leaked(&p, 1);
        let e = aeiou::trace::check_root(loaded.traces.get("t.jsonl").unwrap(), &d, true).unwrap_err().to_string();
        assert!(e.contains("must be under --root") && e.contains("a hard link to the file, or a copy, under the name as written") == want, "{e}");
    }
}

/// A trace that takes away what it did not make says so before the dry run and the run, once, with
/// how many such paths and the first (RC7); one that takes only its own says nothing.
#[test]
fn a_trace_that_changes_what_was_there_says_so() {
    let d = tmpdir("changes");
    let take = r#"{"lane":0,"op":"stat","path":"prev"}
{"lane":0,"op":"rename","path":"latest","to":"prev"}
{"lane":0,"op":"unlink","path":"old/x"}
{"lane":0,"op":"unlink","path":"gone","ret":"ENOENT"}
{"lane":0,"op":"unlink","path":"prev"}
"#;
    let own = r#"{"lane":0,"op":"mkdir","path":"t","mode":493}
{"lane":0,"op":"rename","path":"t","to":"u"}
{"lane":0,"op":"rmdir","path":"u"}
"#;
    for (tag, ops, want) in [("take", take, 1), ("own", own, 0)] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[]}}\n{ops}"), Some(1));
        let root = d.join(tag);
        std::fs::create_dir_all(root.join("old")).unwrap();
        for f in ["latest", "prev", "old/x"] {
            std::fs::write(root.join(f), b"mine").unwrap();
        }
        for args in [vec!["dry-run", p.to_str().unwrap()], vec!["run", p.to_str().unwrap(), "--root", root.to_str().unwrap(), "--no-drop-caches"]] {
            let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&args).args(["--replicas", "1"]).env_remove("AEIOU_CONFIG").output().unwrap();
            let e = String::from_utf8_lossy(&o.stderr);
            assert!(o.status.success(), "{tag} {}: {e}", args[0]);
            assert_eq!(e.matches("it did not make").count(), want, "{tag} {}: {e}", args[0]);
            assert!(want == 0 || e.contains("renames over 3 path(s) it did not make, `latest` the first") && e.contains("replay on a copy"), "{e}");
        }
    }
}

/// The warning says that a replay does not keep what the program kept of such a file by a hard link, which it does
/// not make (`ln f f.bak; mv n f`: the person's bytes were then in no file, RC12), or in a copy, whose bytes are its own.
#[test]
fn a_file_kept_by_a_link_or_a_copy_is_said_not_to_be_kept() {
    let d = tmpdir("kept-by-link");
    for (notes, want) in [(r#"{"not_counted:link":1,"not_counted:linkat":2}"#, "by a copy or a hard link (it made 3, and a replay makes none)"), (r#"{"not_counted:linkat refused":1}"#, "by a copy or a hard link, is not kept")] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"notes\":{notes}}}\n{{\"lane\":0,\"op\":\"rename\",\"path\":\"n\",\"to\":\"f\"}}\n{{\"lane\":0,\"op\":\"truncate\",\"path\":\"g\",\"len\":1}}\n"), Some(1));
        let (loaded, _) = leaked(&p, 1);
        let w = aeiou::trace::changes(loaded.traces.get("t.jsonl").unwrap()).unwrap();
        assert!(w.contains(want) && w.contains("writes bytes of its own") && !w.contains("as the program did"), "{w}");
    }
}

/// A write, a cut, or a hole in a file that was there before the trace is a change of it too
/// (RC8), one the trace's `CREAT` open found there included; what it made, or only read, or was
/// refused, is none.
#[test]
fn a_trace_that_writes_to_what_was_there_says_so() {
    let d = tmpdir("overwrites");
    let on = |flags: &str, op: &str| format!("{{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"f\",\"flags\":[{flags}]}}\n{op}\n");
    let write = r#"{"lane":0,"op":"write","fd":0,"offset":0,"len":5,"ret":5}"#;
    let read = r#"{"lane":0,"op":"read","fd":0,"offset":0,"len":5,"ret":5}"#;
    let (rw, creat) = (r#""RDWR""#, r#""RDWR","CREAT""#);
    let again = |flags: &str, p: &str| on(flags, write).replace(r#""fd":0"#, r#""fd":1"#).replace(r#""path":"f""#, &format!(r#""path":"{p}""#));
    for (tag, creates, ops, want) in [
        ("write", "", on(rw, write), 1),
        ("two writes", "", on(rw, &format!("{write}\n{write}")), 1),
        ("submit", "", on(rw, &format!(r#"{{"lane":0,"op":"submit","ops":[{}]}}"#, write.replace(r#""lane":0,"#, ""))), 1),
        ("creat of what is there", "", on(creat, write), 1),
        ("creat, then another open writes", "", on(creat, read) + &again(r#""WRONLY","CREAT","APPEND""#, "f"), 1),
        ("creat, then one that only writes", "", on(creat, read) + &again(r#""WRONLY""#, "f"), 1),
        ("creat, then one that truncates", "", on(creat, read) + &again(r#""WRONLY","TRUNC""#, "f"), 1),
        ("creat, renamed, and another open writes", "", on(creat, read) + r#"{"lane":0,"op":"rename","path":"f","to":"g"}"# + "\n" + &again(creat, "g"), 1),
        ("creat, and truncated by its path", "", on(creat, read) + r#"{"lane":0,"op":"truncate","path":"f","len":9}"# + "\n", 1),
        ("creat, and made anew once gone", "", on(creat, read) + &again(r#""WRONLY","CREAT","EXCL""#, "f"), 0),
        ("creat, and removed", "", on(creat, read) + r#"{"lane":0,"op":"unlink","path":"f"}"# + "\n", 1),
        ("creat of it twice, and no write", "", on(creat, read) + &again(creat, "f").replace("write", "read"), 0),
        ("creat of its own, twice", "\"f\"", on(creat, read) + &again(creat, "f"), 0),
        ("creat of its own", "\"f\"", on(creat, write), 0),
        ("trunc", "", on(r#""WRONLY","CREAT","TRUNC""#, read), 1),
        ("refused trunc", "", on(rw, read) + "{\"lane\":0,\"op\":\"open\",\"fd\":1,\"path\":\"f\",\"flags\":[\"WRONLY\",\"TRUNC\"],\"ret\":\"EACCES\"}\n", 0),
        ("ftruncate", "", on(rw, r#"{"lane":0,"op":"ftruncate","fd":0,"len":2}"#), 1),
        ("punch", "", on(rw, r#"{"lane":0,"op":"fallocate","fd":0,"offset":0,"len":4096,"mode":["KEEP_SIZE","PUNCH_HOLE"]}"#), 1),
        ("reserve", "", on(rw, r#"{"lane":0,"op":"fallocate","fd":0,"offset":0,"len":4096,"mode":["KEEP_SIZE"]}"#), 0),
        ("truncate", "", "{\"lane\":0,\"op\":\"truncate\",\"path\":\"f\",\"len\":1}\n".to_string(), 1),
        ("read", "", on(rw, read), 0),
        ("refused write", "", on(rw, r#"{"lane":0,"op":"write","fd":0,"offset":0,"len":5,"ret":"ENOSPC"}"#), 0),
        ("creat in its own directory", "\"d\"", format!("{{\"lane\":0,\"op\":\"mkdir\",\"path\":\"d\",\"mode\":493}}\n{}", on(creat, write).replace("\"path\":\"f\"", "\"path\":\"d/f\"")), 0),
        ("write and unlink", "", on(rw, write) + "{\"lane\":0,\"op\":\"unlink\",\"path\":\"f\"}\n", 1),
    ] {
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[{creates}]}}\n{ops}"), Some(1));
        let (loaded, _) = leaked(&p, 1);
        let w = aeiou::trace::changes(loaded.traces.get("t.jsonl").unwrap());
        assert_eq!(w.is_some(), want > 0, "{tag}: {w:?}");
        assert!(w.as_ref().is_none_or(|w| w.contains("1 path(s) it did not make, `f` the first") && w.contains("writes to") && w.contains("replay on a copy")), "{tag}: {w:?}");
    }
}

/// A file the export could not tell was made by an append or found by it (`in_doubt`) is run
/// where it is absent, and never removed: where it is there, refused as perhaps the person's (RC8).
#[test]
fn a_file_in_doubt_is_never_removed() {
    let d = tmpdir("doubt");
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":["n"],"in_doubt":["log"]}
{"lane":0,"op":"open","fd":0,"path":"log","flags":["WRONLY","CREAT","APPEND"],"mode":420}
{"lane":0,"op":"write","fd":0,"len":5,"ret":5}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"mkdir","path":"n","mode":493}
"#, Some(1));
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let run = || {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--clean-namespaces", "--no-drop-caches", "--time-scale", "0"])
            .env_remove("AEIOU_CONFIG").output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string())
    };
    std::fs::write(root.join("log"), b"mine").unwrap();
    let (ok, e) = run();
    assert!(!ok && e.contains("may be your own") && e.contains("--clean-namespaces does not remove it") && e.contains("output namespace's root"), "{e}");
    assert_eq!(std::fs::read(root.join("log")).unwrap(), b"mine");
    std::fs::remove_file(root.join("log")).unwrap();
    let (ok, e) = run();
    assert!(ok && !e.contains("WARNING: trace"), "{e}");
    assert_eq!(std::fs::metadata(root.join("log")).unwrap().len(), 5);
    let two = abstract_with(&d, "{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[],\"in_doubt\":[\"log\"]}\n{\"lane\":0,\"op\":\"stat\",\"path\":\"x\"}\n", Some(2));
    let (loaded, _) = leaked(&two, 1);
    assert!(aeiou::trace::check_counts(&loaded.ast, &loaded.traces, &[("app", 2)]).is_err());
}

/// A file of `in_doubt` whose size before the trace is told is the one the trace found where it has that size:
/// the run appends to it and never removes it, and is refused on one of any other size (RC10).
#[test]
fn a_file_in_doubt_of_the_size_the_trace_found_is_taken_for_it() {
    let d = tmpdir("doubt-size");
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":["n"],"in_doubt":["log"],"in_doubt_sizes":{"log":4},"notes":{"not_counted:io_uring_setup":1}}
{"lane":0,"op":"open","fd":0,"path":"log","flags":["WRONLY","CREAT","APPEND"],"mode":420}
{"lane":0,"op":"write","fd":0,"len":6,"ret":6}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"log","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":1,"len":8192,"ret":10}
{"lane":0,"op":"close","fd":1}
{"lane":0,"op":"mkdir","path":"n","mode":493}
"#, Some(1));
    for (api, clean) in [("sync", false), ("io_uring", true)] {
        let root = d.join(format!("root-{api}"));
        std::fs::create_dir_all(&root).unwrap();
        let run = || {
            let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.args(["run", p.to_str().unwrap(), "--replicas", "1", "--posix", api, "--root", root.to_str().unwrap(), "--no-drop-caches", "--time-scale", "0"]);
            let o = c.args(clean.then_some("--clean-namespaces")).env_remove("AEIOU_CONFIG").output().unwrap();
            (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string())
        };
        std::fs::write(root.join("log"), b"mine").unwrap();
        let (ok, e) = run();
        assert!(ok && e.contains("writes to"), "{api}: {e}");
        let log = std::fs::read(root.join("log")).unwrap();
        assert!(log.len() == 10 && log.starts_with(b"mine"), "{api}: {log:?}");
        // what the replay left, and one of another size, are refused, by the size and the ring
        for there in [log, b"min".to_vec(), vec![]] {
            std::fs::write(root.join("log"), &there).unwrap();
            let _ = std::fs::remove_dir(root.join("n"));
            let (ok, e) = run();
            assert!(!ok && e.contains("may be your own") && e.contains(&format!("it is {} bytes, and the one the trace may have found was 4", there.len())) && e.contains("--source ebpf"), "{api}: {e}");
            assert_eq!(std::fs::read(root.join("log")).unwrap(), there);
        }
        // nor is a directory
        std::fs::remove_file(root.join("log")).unwrap();
        std::fs::create_dir(root.join("log")).unwrap();
        assert!(!run().0);
    }
}

/// What an open with `CREAT` of a file there before adds to it is the trace's own, to a reader that had the file
/// open (RC11): a log followed by `tail -f` while the job appends to it was held to its size at the end, which
/// no tree before the run has. What the reader finds besides is the file's still, and so is one the trace took
/// the name from.
#[test]
fn what_a_creat_open_adds_to_an_input_is_not_asked_of_it() {
    let read = |n: i64| format!(r#"{{"lane":0,"op":"read","fd":0,"len":8192,"ret":{n}}}"#);
    let add = |fd: usize, flags: &str, at: &str, n: i64| format!(r#"{{"lane":1,"op":"open","fd":{fd},"path":"r","flags":["WRONLY","CREAT"{flags}],"mode":420}}
{{"lane":1,"op":"write","fd":{fd},{at}"len":{n},"ret":{n}}}
{{"lane":1,"op":"close","fd":{fd}}}"#);
    let (app, line) = (r#","APPEND""#, |s: &str| s.to_string());
    let load = |tag: &str, lines: &[String]| {
        let d = tmpdir(tag);
        let text = [line(r#"{"aeiou_trace":1,"lanes":2,"creates":[]}"#), line(r#"{"lane":0,"op":"open","fd":0,"path":"r","flags":["RDONLY"]}"#)].into_iter().chain(lines.iter().cloned()).collect::<Vec<_>>().join("\n");
        let p = abstract_with(&d, &text, Some(1));
        (d, p)
    };
    for (tag, lines, need) in [
        ("python's log", vec![read(9), add(1, app, r#""offset":9,"#, 9), read(9), add(2, app, r#""offset":18,"#, 9), read(9)], 9),
        ("a shell's >>", vec![read(9), add(1, app, "", 9), read(9), add(2, app, "", 9), read(9)], 9),
        ("one of each", vec![read(9), add(1, app, "", 9), read(9), add(2, app, r#""offset":18,"#, 9), read(9)], 9),
        ("read after it alone", vec![add(1, app, "", 9), read(109)], 100),
        ("read short of its end", vec![add(1, app, "", 9), read(50)], 41),
        ("cut, and written anew", vec![read(9), add(1, r#","TRUNC""#, "", 30), line(r#"{"lane":0,"op":"lseek","fd":0,"offset":0,"whence":"SET","ret":0}"#), read(30)], 9),
        ("removed, and made again", vec![line(r#"{"lane":1,"op":"unlink","path":"r"}"#), add(1, app, r#""offset":0,"#, 500), add(2, app, "", 500), read(100)], 100),
        ("rotated, and made again", vec![line(r#"{"lane":1,"op":"rename","path":"r","to":"r.1"}"#), add(1, app, "", 500), add(2, app, r#""offset":500,"#, 500), read(100)], 100),
        ("rotated, and added to there", vec![read(9), line(r#"{"lane":1,"op":"rename","path":"r","to":"r.1"}"#), add(1, app, r#""offset":9,"#, 9).replace(r#""path":"r""#, r#""path":"r.1""#), read(9)], 9),
    ] {
        let (_d, p) = load("adds", &lines);
        let (loaded, _) = leaked(&p, 1);
        assert_eq!(loaded.traces["t.jsonl"].read_extent["r"], need, "{tag}");
    }
    for (tag, at) in [("run-known", r#""offset":9,"#), ("run-unknown", "")] {
        let (d, p) = load(tag, &[read(9), add(1, app, at, 9), read(9), line(r#"{"lane":0,"op":"close","fd":0}"#)]);
        let (loaded, model) = leaked(&p, 1);
        for be in [BackendKind::Sync, BackendKind::Uring] {
            let root = d.join(be.describe());
            std::fs::create_dir(&root).unwrap();
            std::fs::write(root.join("r"), b"a person'").unwrap();
            run::run(model, opts(&root, be, true)).unwrap();
            let after = std::fs::read(root.join("r")).unwrap();
            assert!(after.len() == 18 && after.starts_with(b"a person'"), "{tag}: {after:?}");
            std::fs::write(root.join("r"), b"8 bytes.").unwrap();
            let e = aeiou::trace::check_root(&loaded.traces["t.jsonl"], &root, true).unwrap_err().to_string();
            assert!(e.contains("r is 8 bytes, the trace reads to 9"), "{e}");
        }
    }
}

/// One missing at a name a left-out call made says so though the trace renames it too (RC8).
#[test]
fn a_missing_input_the_trace_renames_may_still_be_a_links() {
    let d = tmpdir("links-taken");
    let p = abstract_with(&d, "{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[],\"notes\":{\"not_counted:symlink\":1}}\n{\"lane\":0,\"op\":\"rename\",\"path\":\"x\",\"to\":\"y\"}\n", Some(1));
    let (loaded, _) = leaked(&p, 1);
    let e = aeiou::trace::check_root(loaded.traces.get("t.jsonl").unwrap(), &d, true).unwrap_err().to_string();
    assert!(e.contains("an earlier replay may have") && e.contains("leaves out made it, of symlink (1)"), "{e}");
}

/// A trace that reads what only a call it leaves out wrote is refused by the run, before anything is
/// issued or removed, by the call's name and the file's (RC8); the check and the dry run, which
/// issue nothing, warn of it.
#[test]
fn a_trace_that_reads_a_left_out_copy_is_refused() {
    let d = tmpdir("unfilled");
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":["n"],"unfilled":[{"path":"n","call":"sendfile"},{"path":"m","call":"FICLONE"}]}
{"lane":0,"op":"mkdir","path":"n","mode":493}
"#, Some(1));
    std::fs::create_dir(d.join("n")).unwrap();
    let (p, root) = (p.to_str().unwrap(), d.to_str().unwrap());
    for (args, ok) in [
        (vec!["check", p], true),
        (vec!["dry-run", p, "--replicas", "1"], true),
        (vec!["run", p, "--replicas", "1", "--root", root, "--no-drop-caches", "--clean-namespaces"], false),
    ] {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&args).env_remove("AEIOU_CONFIG").output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success() == ok && e.contains("`n`") && e.contains("sendfile") && e.contains("2 file(s)"), "{args:?}: {e}");
        assert_eq!(e.contains("WARNING") && e.contains("`aeiou run` refuses it"), ok, "{args:?}: {e}");
    }
    assert!(d.join("n").exists());
}

/// A file of v0.10.3 that left out `mv`'s renames is to be exported again, never cleaned for
/// (RC7); the note of a refused one, which made nothing, is another. And a directory the trace made
/// above one it renamed there carries the hint too.
#[test]
fn an_old_export_is_to_be_made_again() {
    let d = tmpdir("again");
    std::fs::create_dir_all(d.join("ck/step1")).unwrap();
    let mk = r#"{"lane":0,"op":"mkdir","path":"ck","mode":493}
{"lane":0,"op":"mkdir","path":"ck/t","mode":493}
{"lane":0,"op":"rename","path":"ck/t","to":"ck/step1"}
"#;
    let stat = r#"{"lane":0,"op":"stat","path":"x"}
"#;
    let (note, refused) = ("not_exported:renameat2:RENAME_NOREPLACE", "not_exported:renameat2:RENAME_NOREPLACE refused");
    for (note, ops, clean, again) in [(note, mk, false, true), (refused, mk, true, true), (note, stat, false, true), (refused, stat, false, false)] {
        let creates = if ops == mk { r#"["ck","ck/t","ck/step1"]"# } else { "[]" };
        let p = abstract_with(&d, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":{creates},\"notes\":{{\"{note}\":1}}}}\n{ops}"), Some(1));
        let (loaded, _) = leaked(&p, 1);
        let e = aeiou::trace::check_root(loaded.traces.get("t.jsonl").unwrap(), &d, true).unwrap_err().to_string();
        assert_eq!((e.contains("--clean-namespaces"), e.contains("export the trace again")), (clean, again), "{note}: {e}");
    }
}

#[test]
fn v16_a_writing_trace_needs_one_instance() {
    let d = tmpdir("v16");
    let p = abstract_with(&d, FIXTURE, None); // count defaults to replicas
    let (loaded, model) = leaked(&p, 2);
    let counts = aeiou::vm::actor_counts(model).unwrap();
    let e = aeiou::trace::check_counts(&loaded.ast, &loaded.traces, &counts).unwrap_err().to_string();
    assert!(e.contains("V16") && e.contains("2 instances"), "{e}");
    let (loaded, model) = leaked(&p, 1);
    let counts = aeiou::vm::actor_counts(model).unwrap();
    aeiou::trace::check_counts(&loaded.ast, &loaded.traces, &counts).unwrap();
}

#[test]
fn a_path_outside_root_is_refused_at_load_and_nothing_outside_is_touched() {
    let d = tmpdir("escape");
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(d.join("outside/victimdir")).unwrap();
    std::fs::write(d.join("outside/victim"), b"precious").unwrap();
    std::fs::write(d.join("outside/victimdir/keep"), b"precious").unwrap();
    let victim = d.join("outside/victim");
    let cases: [(&str, &str); 7] = [
        // a NUL, where the kernel would end the path (RC5)
        (r#"{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"rename","path":"a","to":"b\u0000c"}"#, "line 2: path \"b\\0c\" holds a NUL"),
        (r#"{"aeiou_trace":1,"lanes":1,"creates":["b\u0000c"]}"#, "line 1: path \"b\\0c\" holds a NUL"),
        // `..` in creates: --clean-namespaces would remove it, the open would truncate it
        (r#"{"aeiou_trace":1,"lanes":1,"creates":["../outside/victimdir"]}
{"lane":0,"op":"stat","path":"x"}"#, "line 1: path `../outside/victimdir` has a `..` component"),
        // an absolute op path
        (&format!(r#"{{"aeiou_trace":1,"lanes":1,"creates":[]}}
{{"lane":0,"op":"open","fd":0,"path":"{}","flags":["WRONLY","CREAT","TRUNC"]}}"#, victim.display()), "line 2: path"),
        // `..` hidden in a group's member and a rename's destination
        (r#"{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"rename","path":"a","to":"b/../../c"}"#, "line 2: path `b/../../c` has a `..` component"),
        // the root itself, changed
        (r#"{"aeiou_trace":1,"lanes":1,"creates":["."]}"#, "line 1: path `.` is --root itself"),
        (r#"{"aeiou_trace":1,"lanes":1,"creates":[]}

{"lane":0,"op":"rmdir","path":""}"#, "line 3: an empty path"),
    ];
    for (lines, want) in cases {
        let p = abstract_with(&d, lines, Some(1));
        let e = match aeiou::load(&p) {
            Ok(_) => panic!("a trace naming a path outside --root loaded: {lines}"),
            Err(e) => format!("{e:#}"),
        };
        assert!(e.contains(want), "{e}");
        if want == "line 2: path" {
            assert!(e.contains("is absolute"), "{e}");
        }
    }
    // the root itself may be read (the exporter writes `.` for it)
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"open","fd":0,"path":".","flags":["RDONLY","DIRECTORY"]}
{"lane":0,"op":"readdir","fd":0}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"stat","path":"./"}"#, Some(1));
    aeiou::load(&p).unwrap();
    // and the reviewer's run, refused before anything is removed or truncated
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"creates":["../outside/victim","../outside/victimdir"]}
{"lane":0,"op":"open","fd":0,"path":"../outside/victim","flags":["WRONLY","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"close","fd":0}"#, Some(1));
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--clean-namespaces", "--time-scale", "0"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("`..` component"), "{err}");
    assert_eq!(std::fs::read(&victim).unwrap(), b"precious");
    assert_eq!(std::fs::read(d.join("outside/victimdir/keep")).unwrap(), b"precious");
}

/// What a trace changes is under `--root` by where the file system puts it, not by its spelling (RC12): a
/// person's `ck -> /scratch/ck`, copied with the tree, led a replay on the copy to the original's files. Each
/// of these is refused before anything is removed, with the option and without, and the link named; what
/// is only read through such a link, or done to the link itself, runs.
#[test]
fn a_link_that_leads_out_of_the_root_is_not_followed_to_change_what_is_there() {
    use std::os::unix::fs::symlink;
    let d = tmpdir("leads-out");
    let open = |p: &str, flags: &str| format!("{{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"{p}\",\"flags\":[{flags}]}}\n");
    let write = "{\"lane\":0,\"op\":\"write\",\"fd\":0,\"offset\":0,\"len\":2,\"ret\":2}\n";
    let read = "{\"lane\":0,\"op\":\"read\",\"fd\":0,\"offset\":0,\"len\":4,\"ret\":4}\n";
    let on = |op: &str, p: &str, more: &str| format!("{{\"lane\":0,\"op\":\"{op}\",\"path\":\"{p}\"{more}}}\n");
    let mv = |p: &str, to: &str| on("rename", p, &format!(",\"to\":\"{to}\""));
    for (tag, creates, ops, link) in [
        ("unlink", "", on("unlink", "ck/a", ""), Some("ck")),
        ("unlink refused then", "", on("unlink", "ck/a", ",\"ret\":\"EACCES\""), Some("ck")),
        ("rmdir", "", on("rmdir", "ck/d", ""), Some("ck")),
        ("rename from", "", mv("ck/a", "b"), Some("ck")),
        ("rename to", "", mv("own", "ck/b"), Some("ck")),
        ("mkdir", "", on("mkdir", "ck/new", ",\"mode\":493"), Some("ck")),
        ("truncate", "", on("truncate", "file", ",\"len\":1"), Some("file")),
        ("open that creates", "", open("ck/new", "\"WRONLY\",\"CREAT\""), Some("ck")),
        ("open that makes what a link names", "", open("none", "\"WRONLY\",\"CREAT\""), Some("none")),
        ("open that cuts", "", open("file", "\"WRONLY\",\"TRUNC\""), Some("file")),
        ("open written to", "", open("file", "\"RDWR\"") + write, Some("file")),
        ("made before", "\"ck/a\"", on("stat", "own", ""), Some("ck")),
        ("a relative link", "", on("unlink", "up/a", ""), Some("up")),
        ("through one that stays inside", "", on("unlink", "sub/in/ck/a", ""), Some("big/ck")),
        ("the link renamed", "", mv("ck", "old") + &on("unlink", "old/a", ""), Some("ck")),
        ("its directory renamed", "", mv("sub", "sub2") + &on("unlink", "sub2/ck/a", ""), Some("sub/ck")),
        ("one that led inside from where it was", "", mv("sub/rel", "rel") + &on("unlink", "rel/a", ""), Some("sub/rel")),
        ("renamed by another name of its directory", "", mv("in/ck", "in/k") + &on("unlink", "big/k/a", ""), Some("big/ck")),
        ("renamed, and gone through by another name", "", on("unlink", "in/k/a", ",\"ret\":\"ENOENT\"") + &mv("big/ck", "big/k") + &on("unlink", "in/k/a", ""), Some("big/ck")),
        ("read", "", open("ck/a", "\"RDONLY\"") + read + &on("stat", "ck/a", "") + &open("file", "\"RDWR\"").replace("\"fd\":0", "\"fd\":1") + &read.replace("\"fd\":0", "\"fd\":1"), None),
        ("nothing to change", "", on("mkdir", "ck/d", ",\"ret\":\"EEXIST\"") + &on("unlink", "ck/none", ",\"ret\":\"ENOENT\""), None),
        ("moved there, where there was nothing then", "", on("rename", "own", ",\"to\":\"ck/new\",\"ret\":\"ENOENT\""), Some("ck")),
        ("moved over what was full then", "", on("rename", "big", ",\"to\":\"ck/d\",\"ret\":\"EEXIST\""), Some("ck")),
        ("made there, where there was nothing then", "", on("mkdir", "ck/new", ",\"ret\":\"ENOENT\""), Some("ck")),
        ("opened there, where there was nothing then", "", on("open", "ck/new", ",\"fd\":0,\"flags\":[\"WRONLY\",\"CREAT\"],\"ret\":\"ENOENT\""), Some("ck")),
        ("nothing to move, and nowhere to make it", "", on("rename", "no", ",\"to\":\"ck/new\",\"ret\":\"ENOENT\"") + &on("rename", "ck/no", ",\"to\":\"ck/new\",\"ret\":\"ENOENT\"") + &on("mkdir", "ck/no/new", ",\"ret\":\"ENOENT\"") + &on("rename", "own", ",\"to\":\"ck/no/new\",\"ret\":\"ENOENT\""), None),
        ("relative, inside", "", on("unlink", "in/a", "") + &on("truncate", "in/b", ",\"len\":1"), None),
        ("absolute, inside", "", on("unlink", "abs/a", ""), None),
        ("the link itself", "", mv("ck", "old") + &on("unlink", "old", ""), None),
        ("a link moved aside and its name made anew", "", mv("file", "file.1") + &open("file", "\"WRONLY\",\"CREAT\"") + write, None),
        ("a link removed and its name made anew", "", on("unlink", "file", "") + &open("file", "\"WRONLY\",\"CREAT\"") + write, None),
        ("a directory in the link's place", "\"ck/new\"", on("unlink", "ck", "") + &on("mkdir", "ck", ",\"mode\":493") + &open("ck/new", "\"WRONLY\",\"CREAT\"") + &on("unlink", "ck/new", ""), None),
        ("not there yet", "", on("mkdir", "n", ",\"mode\":493") + &on("mkdir", "n/m", ",\"mode\":493") + &open("n/m/f", "\"WRONLY\",\"CREAT\""), None),
    ] {
        for option in [false, true] {
            let t = d.join(format!("{tag} {option}"));
            let (real, root, out) = (t.join("real"), t.join("root"), t.join("else"));
            for dir in ["big", "sub/big"] {
                std::fs::create_dir_all(real.join(dir)).unwrap();
            }
            std::fs::create_dir_all(out.join("d")).unwrap();
            std::fs::create_dir_all(t.join("big")).unwrap();
            for f in [real.join("big/a"), real.join("big/b"), real.join("own"), out.join("a"), t.join("big/a")] {
                std::fs::write(f, b"mine").unwrap();
            }
            // --root is a link itself
            symlink("real", &root).unwrap();
            for (link, to) in [("ck", out.clone()), ("file", out.join("a")), ("none", out.join("none")), ("abs", root.join("big")), ("sub/ck", out.clone()), ("big/ck", out.clone()), ("in", "big".into()), ("sub/in", "../in".into()), ("sub/rel", "../big".into()), ("up", "../else".into())] {
                symlink(to, real.join(link)).unwrap();
            }
            let p = abstract_with(&t, &format!("{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[{creates}]}}\n{ops}"), Some(1));
            let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
                .args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--no-drop-caches", "--time-scale", "0"])
                .args(option.then_some("--clean-namespaces")).env_remove("AEIOU_CONFIG").output().unwrap();
            let e = String::from_utf8_lossy(&o.stderr);
            assert_eq!(o.status.success(), link.is_none(), "{tag} {option}: {e}");
            assert!(link.is_none_or(|l| e.contains(&format!("/{l} is a symbolic link to ")) && e.contains("leads out of --root")), "{tag} {option}: {e}");
            let all: Vec<_> = [&out, &t.join("big")].iter().flat_map(|d| std::fs::read_dir(d).unwrap()).map(|e| e.unwrap().file_name()).collect();
            assert_eq!(all.len(), 3, "{tag} {option}: {all:?}");
            assert_eq!(std::fs::read(out.join("a")).unwrap(), b"mine", "{tag} {option}");
        }
    }
}

/// A link one execution renames is at its new name in the next: of the trace in a loop, of one after it in its
/// actor, and of another actor's (RC12: the second `unlink prev/a` removed the original's file). One that only
/// comes before it, and a loop that goes through no such link, run.
#[test]
fn a_link_that_leads_out_is_followed_from_one_execution_to_the_next() {
    let d = tmpdir("leads-out-again");
    let line = |op: &str, p: &str, more: &str| format!("{{\"lane\":0,\"op\":\"{op}\",\"path\":\"{p}\"{more}}}\n");
    let head = "{\"aeiou_trace\":1,\"lanes\":1}\n";
    let (gone, mv) = (line("unlink", "prev/a", ""), line("rename", "latest", ",\"to\":\"prev\""));
    let files = [("both", gone.clone() + &mv), ("unlinks", gone), ("renames", mv), ("log", line("rename", "latest", ",\"to\":\"old\"") + "{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"latest\",\"flags\":[\"WRONLY\",\"CREAT\"]}\n")];
    let node = |f: &str| format!(r#"{{"trace": {{"file": "{f}.jsonl", "sha256": "{}"}}}}"#, sha((head.to_string() + &files.iter().find(|x| x.0 == f).unwrap().1).as_bytes()));
    let again = |b: String| format!(r#"{{"loop": {{"index": "i", "to": 2, "body": [{b}]}}}}"#);
    for (tag, bodies, ok) in [
        ("a loop", vec![again(node("both"))], false),
        ("once", vec![node("both")], true),
        ("after it", vec![node("renames") + "," + &node("unlinks")], false),
        ("before it", vec![node("unlinks") + "," + &node("renames")], true),
        ("before it, in a loop", vec![again(node("unlinks") + "," + &node("renames"))], false),
        ("another actor", vec![node("unlinks"), node("renames")], false),
        ("a loop that renames the link alone", vec![again(node("log"))], true),
    ] {
        let (t, root) = (d.join(tag), d.join(tag).join("root"));
        for (f, ops) in &files {
            std::fs::create_dir_all(root.join("in")).unwrap();
            std::fs::write(t.join(f).with_extension("jsonl"), head.to_string() + ops).unwrap();
        }
        std::fs::create_dir_all(t.join("else")).unwrap();
        std::fs::write(t.join("else/a"), b"mine").unwrap();
        std::fs::write(root.join("in/a"), b"mine").unwrap();
        std::os::unix::fs::symlink("in", root.join("prev")).unwrap();
        std::os::unix::fs::symlink(t.join("else"), root.join("latest")).unwrap();
        let actors: Vec<_> = bodies.iter().enumerate().map(|(i, b)| format!(r#""a{i}": {{"count": 1, "body": [{b}]}}"#)).collect();
        std::fs::write(t.join("t.ast.json"), format!(r#"{{"ast": "0.36", "name": "again", "doc": "t", "params": {{}}, "datasets": {{}}, "actors": {{{}}}}}"#, actors.join(", "))).unwrap();
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", t.join("t.ast.json").to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--no-drop-caches", "--time-scale", "0"])
            .env_remove("AEIOU_CONFIG").output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains("leads out of --root") != ok && t.join("else/a").exists(), "{tag}: {e}");
    }
}

/// The links are looked at on every host before rank 0 removes anything: one that leads out on host 1 alone
/// left host 0's tree cleaned, and the refusal said that nothing was changed (RC12).
#[test]
fn a_link_that_leads_out_on_one_host_stops_the_clean_of_another() {
    let d = tmpdir("leads-out-hosts");
    let p = abstract_with(&d, "{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[\"left\"]}\n{\"lane\":0,\"op\":\"unlink\",\"path\":\"ck/a\"}\n{\"lane\":0,\"op\":\"mkdir\",\"path\":\"left\",\"mode\":493}\n", Some(1));
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut hosts = Vec::new();
    for (rank, to) in [(0, d.join("root0/big")), (1, d.join("else"))] {
        let root = d.join(format!("root{rank}"));
        for dir in [&root.join("left"), &to] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(to.join("a"), b"mine").unwrap();
        std::os::unix::fs::symlink(&to, root.join("ck")).unwrap();
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg("run").arg(&p).args(["--replicas", "2", "--time-scale", "0", "--clean-namespaces", "--no-drop-caches", "--ranks", "2", "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")]).arg("--root").arg(&root);
        hosts.push(c.env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap());
    }
    for (rank, h) in hosts.into_iter().enumerate() {
        let o = h.wait_with_output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && e.contains("leads out of --root"), "rank {rank}: {e}");
    }
    assert!(d.join("root0/left").exists() && d.join("root0/big/a").exists() && d.join("else/a").exists());
}

/// The same below an endpoint, which a link may not lead out of either, but to `--root` (RC12).
#[test]
fn a_link_below_an_endpoint_is_held_to_it() {
    use std::os::unix::fs::symlink;
    let d = tmpdir("leads-out-endpoint");
    for (to, ok) in [("out/real", true), ("root/real", true), ("else", false)] {
        let t = d.join(to.replace('/', "-"));
        let lines = "{\"aeiou_trace\":1,\"lanes\":1}\n{\"lane\":0,\"op\":\"unlink\",\"path\":\"o/ck/a\"}\n";
        for p in ["out/real", "root/real", "else"] {
            std::fs::create_dir_all(t.join(p)).unwrap();
            std::fs::write(t.join(p).join("a"), b"mine").unwrap();
        }
        symlink(t.join(to), t.join("out/ck")).unwrap();
        std::fs::write(t.join("t.jsonl"), lines).unwrap();
        let ast = format!(r#"{{"ast": "0.36", "name": "ep", "doc": "t", "params": {{}}, "datasets": {{}}, "namespaces": {{"o": {{"pattern": "o/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1}}}},
             "actors": {{"app": {{"count": 1, "body": [{{"trace": {{"file": "t.jsonl", "sha256": "{}"}}}}]}}}}}}"#, sha(lines.as_bytes()));
        std::fs::write(t.join("t.ast.json"), ast).unwrap();
        let loaded = aeiou::load(&t.join("t.ast.json")).unwrap();
        let ends = aeiou::endpoint::Endpoints::parse(&loaded.ast, &[format!("o={}", t.join("out").display())]).unwrap();
        let root = t.join("root");
        let r = aeiou::trace::check_links(&loaded.ast, &loaded.traces.values().collect::<Vec<_>>(), &(root.as_path(), &ends));
        assert!(r.is_ok() == ok && r.as_ref().err().is_none_or(|e| e.to_string().contains("leads out of ")), "{to}: {r:?}");
    }
}

/// Several hosts with `--clean-namespaces` and a path the trace creates left by an earlier
/// run: only rank 0 removes it, so only rank 0 may check it absent, after its clean; a check
/// on another host raced that clean and failed the run at random. Made deterministic here:
/// rank 1's view of the root keeps the stale path (another directory with the same inputs,
/// as a client whose cache still shows the removed path would), which nobody but rank 0 is
/// allowed to empty, so a rank 1 that checked the creates would always refuse.
#[test]
fn only_rank_0_checks_what_a_trace_creates_after_its_clean() {
    let d = tmpdir("ranks");
    let p = abstract_with(&d, FIXTURE, Some(1));
    let (root0, root1) = (d.join("root0"), d.join("root1"));
    for r in [&root0, &root1] {
        populate(r);
        std::fs::write(r.join("out/final"), b"old").unwrap();
    }
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut children = Vec::new();
    for (rank, root) in [(0, &root0), (1, &root1)] {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg("run").arg(&p).args(["--replicas", "2", "--time-scale", "0", "--clean-namespaces", "--ranks", "2"]).arg("--root").arg(root);
        c.arg("--rank").arg(rank.to_string()).arg("--coordinator").arg(format!("127.0.0.1:{port}"));
        children.push(c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap());
    }
    let outs: Vec<_> = children.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
    for (rank, o) in outs.iter().enumerate() {
        assert!(o.status.success(), "rank {rank}: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    }
    let r1 = String::from_utf8_lossy(&outs[1].stdout);
    assert!(r1.contains("trace t.jsonl: 2 input path(s) present under --root, 2 to be created checked by rank 0"), "{r1}");
    assert!(String::from_utf8_lossy(&outs[0].stdout).contains("trace t.jsonl: 1 created path(s) removed"));
    // rank 0 cleaned and ran on its root; rank 1 touched nothing on its own
    assert_eq!(std::fs::read(root0.join("out/final")).unwrap().len(), 1000);
    assert_eq!(std::fs::read(root1.join("out/final")).unwrap(), b"old");
}

/// A line the runner cannot execute is refused when the file loads, with its line number,
/// by `check`, `dry-run`, and `run` alike: a `submit` holds one or more positioned reads and
/// writes and nothing else (a nested one panicked the dry run, an `open` in one hung the
/// run), a lane is in range (a huge one allocated without end), the header's line count is
/// never an allocation (a huge one overflowed it), lengths, times, and offsets stay in range,
/// and an open that failed in the trace has no uses.
#[test]
fn a_malformed_line_is_refused_at_load_with_its_line_number() {
    let d = tmpdir("malformed");
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("f"), vec![0u8; 9000]).unwrap();
    let h = r#"{"aeiou_trace":1,"lanes":1,"creates":[]}"#;
    let open = r#"{"lane":0,"op":"open","fd":0,"path":"f","flags":["RDONLY"]}"#;
    let cases: Vec<(String, &str)> = vec![
        (format!("{h}\n\n{}", r#"{"lane":0,"op":"submit","ops":[{"op":"submit","ops":[]}]}"#), "line 3: `submit` member 0 is a nested `submit`"),
        (format!("{h}\n{}", r#"{"lane":0,"op":"submit","ops":[]}"#), "line 2: an empty `submit`"),
        (format!("{h}\n{}", r#"{"lane":0,"op":"submit","ops":[{"op":"open","fd":0,"path":"f","flags":["RDONLY"]}]}"#), "line 2: `submit` member 0 is an op other than a read or a write"),
        (format!("{h}\n{open}\n{}", r#"{"lane":0,"op":"submit","ops":[{"op":"read","fd":0,"offset":0,"len":10},{"op":"close","fd":0}]}"#), "line 3: `submit` member 1 is an op other than"),
        (format!("{h}\n{open}\n{}", r#"{"lane":0,"op":"submit","ops":[{"op":"read","fd":0,"len":10}]}"#), "line 3: `submit` member 0 is a sequential read"),
        (format!("{h}\n{open}\n{}", r#"{"lane":0,"op":"read","fd":0,"offset":0,"len":-5}"#), "line 3: a read of length -5"),
        (format!("{h}\n{}", r#"{"lane":4000000000000,"op":"stat","path":"f"}"#), "line 2: lane 4000000000000 out of range"),
        (format!("{}\n{}", r#"{"aeiou_trace":1,"lines":4000000000000000000,"creates":[]}"#, r#"{"lane":1,"op":"stat","path":"f"}"#), "line 2: lane 1 out of range"),
        (format!("{h}\n{}", r#"{"lane":0,"t":9223372036854775807,"dur":1,"op":"stat","path":"f"}"#), "line 2: `t` 9223372036854775807 and `dur` 1"),
        (format!("{h}\n{open}\n{}", r#"{"lane":0,"op":"read","fd":0,"offset":9223372036854775000,"len":4096,"ret":4096}"#), "line 3: the read's end passes"),
        (format!("{h}\n{}\n{}", r#"{"lane":0,"op":"open","fd":0,"path":"nope","flags":["RDONLY"],"ret":"ENOENT"}"#, r#"{"lane":0,"op":"read","fd":0,"len":10}"#), "line 3: open id 0 is used, and its open failed"),
    ];
    let bin = env!("CARGO_BIN_EXE_aeiou");
    for (lines, want) in &cases {
        let p = abstract_with(&d, lines, Some(1));
        let e = match aeiou::load(&p) {
            Ok(_) => panic!("a malformed trace loaded: {lines}"),
            Err(e) => format!("{e:#}"),
        };
        assert!(e.contains(want), "{e}");
        let (p, root) = (p.to_str().unwrap(), root.to_str().unwrap());
        for args in [vec!["check", p], vec!["dry-run", p, "--replicas", "1"], vec!["run", p, "--replicas", "1", "--root", root, "--time-scale", "0"]] {
            let out = std::process::Command::new(bin).args(&args).output().unwrap();
            let all = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert_eq!(out.status.code(), Some(1), "{} on {lines}: {all}", args[0]);
            assert!(all.contains(want) && !all.contains("panicked"), "{} on {lines}: {all}", args[0]);
        }
    }
    // the header's line count is a hint: a huge one over a well-formed file loads
    let p = abstract_with(&d, r#"{"aeiou_trace":1,"lanes":1,"lines":4000000000000000000,"creates":[]}
{"lane":0,"op":"stat","path":"f"}"#, Some(1));
    aeiou::load(&p).unwrap();
}

#[test]
fn the_root_check_places_a_read_where_the_walk_does_after_a_short_write_or_a_failed_lseek() {
    // `index` (the extents `check_root` holds an input to) and `build` (the walk and the run)
    // share one position rule: a short write moves the position by what it returned, so the
    // read after it ends at 110, not 1100; a failed `lseek` leaves the position where it was
    let lines = r#"
{"aeiou_trace":1,"source":"strace","root":"/d","lanes":1,"lines":7,"opens":1,"creates":[],"notes":{}}
{"lane":0,"t":0,"dur":100,"op":"open","fd":0,"path":"f","flags":["RDWR"]}
{"lane":0,"t":200,"dur":100,"op":"write","fd":0,"len":1000,"ret":10}
{"lane":0,"t":400,"dur":100,"op":"read","fd":0,"len":100,"ret":100}
{"lane":0,"t":600,"dur":100,"op":"lseek","fd":0,"offset":-5,"whence":"SET","ret":"EINVAL"}
{"lane":0,"t":800,"dur":100,"op":"read","fd":0,"len":50,"ret":50}
{"lane":0,"t":1000,"dur":100,"op":"close","fd":0}
"#;
    let d = tmpdir("shortpos");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    let filter = dryrun::Filter { actor: 0, ..Default::default() };
    let mut dry = dryrun::run(model, 1, Some(filter)).unwrap();
    let walked = dry.total.take_lines();
    assert!(walked[2].starts_with("app#0 [0,2] read f off=10 len=100"), "{}", walked[2]);
    assert!(walked[4].starts_with("app#0 [0,4] read f off=110 len=50"), "{}", walked[4]);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    // one byte short of where the application read to is refused, naming that end
    std::fs::write(root.join("f"), vec![b'f'; 159]).unwrap();
    let e = aeiou::trace::check_root(tf, &root, true).unwrap_err().to_string();
    assert!(e.contains("159 bytes") && e.contains("reads to 160"), "{e}");
    for be in [BackendKind::Sync, BackendKind::Uring, BackendKind::LibAio] {
        // the run writes the call's length, so each run starts from the input's size
        std::fs::write(root.join("f"), vec![b'f'; 160]).unwrap();
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        assert_eq!(rep.stats.bytes_read, 150, "{}", be.describe());
    }
}

/// Every op a trace line may hold, issued under the blocking driver and the event loops to
/// the dry run's fingerprint: the descriptor ops on a file the trace makes (sync, truncate,
/// allocate, advise, ioctl, seek, stat, a listing), a read that failed in the trace (its
/// errno the op's `expect`, its count 0), a failed `mkdir`, and the path ops that take it
/// all away again.
#[test]
fn every_op_of_a_trace_runs_to_the_dry_runs_fingerprint() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["dir"]}
{"lane":0,"op":"mkdir","path":"dir","mode":493}
{"lane":0,"op":"mkdir","path":"in","ret":"EEXIST"}
{"lane":0,"op":"open","fd":0,"path":"dir/a","flags":["WRONLY","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"write","fd":0,"len":100,"ret":100}
{"lane":0,"op":"fsync","fd":0}
{"lane":0,"op":"fdatasync","fd":0}
{"lane":0,"op":"ftruncate","fd":0,"len":50}
{"lane":0,"op":"fallocate","fd":0,"offset":0,"len":200}
{"lane":0,"op":"fadvise","fd":0,"advice":"DONTNEED"}
{"lane":0,"op":"ioctl","fd":0,"request":"TCGETS","ret":"ENOTTY"}
{"lane":0,"op":"lseek","fd":0,"offset":0,"whence":"SET","ret":0}
{"lane":0,"op":"read","fd":0,"len":10,"ret":"EBADF"}
{"lane":0,"op":"fstat","fd":0}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"dir","flags":["RDONLY","DIRECTORY"]}
{"lane":0,"op":"readdir","fd":1}
{"lane":0,"op":"close","fd":1}
{"lane":0,"op":"rename","path":"dir/a","to":"dir/b"}
{"lane":0,"op":"stat","path":"dir/b"}
{"lane":0,"op":"truncate","path":"dir/b","len":10}
{"lane":0,"op":"unlink","path":"dir/b"}
{"lane":0,"op":"rmdir","path":"dir"}
"#;
    let d = tmpdir("every-op");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    // `in` is named only by the failed mkdir: no input; `dir` is made by the trace
    assert_eq!(tf.inputs, Vec::<String>::new());
    assert_eq!(tf.ops, 22);
    let dry = dryrun::run(model, 1, None).unwrap();
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("in"), b"x").unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring, BackendKind::LibAio, BackendKind::PosixAio] {
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        assert_eq!((rep.stats.ops, rep.stats.expected_errors, rep.stats.bytes_written), (22, 3, 100), "{}", be.describe());
        assert!(!root.join("dir").exists(), "{}", be.describe());
    }
}

/// A `truncate(2)` by path runs as the trace made it (`DESIGN_REVIEW.md` §3.92): the reads after
/// it find the shorter file, under every API, a mapping of the path this lane holds included,
/// and its own kind in the counts. A trace may truncate a file it did not create, which must
/// then exist, and never `--root` itself.
#[test]
fn a_truncate_by_path_runs_as_traced_under_every_backend() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["f"]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["RDWR","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"write","fd":0,"offset":0,"len":8192,"ret":8192}
{"lane":0,"op":"truncate","path":"f","len":100}
{"lane":0,"op":"read","fd":0,"offset":0,"len":8192,"ret":100}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"truncate","path":"in","len":0}
"#;
    let d = tmpdir("truncate");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    assert_eq!(loaded.traces.get("t.jsonl").unwrap().inputs, vec!["in".to_string()]);
    let dry = dryrun::run(model, 1, None).unwrap();
    let root = d.join("root");
    for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Mmap, BackendKind::Uring, BackendKind::LibAio] {
        std::fs::create_dir_all(&root).unwrap();
        let _ = std::fs::remove_file(root.join("f"));
        std::fs::write(root.join("in"), vec![7u8; 5000]).unwrap();
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        assert_eq!(rep.stats.bytes_read, 100, "{}", be.describe());
        assert_eq!(std::fs::metadata(root.join("f")).unwrap().len(), 100, "{}", be.describe());
        assert_eq!(std::fs::metadata(root.join("in")).unwrap().len(), 0, "{}", be.describe());
    }
    let refused = r#"
{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"truncate","path":".","len":0}
"#;
    let d2 = tmpdir("truncate-root");
    let p2 = abstract_with(&d2, refused, Some(1));
    let err = match aeiou::load(&p2) {
        Ok(_) => panic!("a truncate of --root loaded"),
        Err(e) => format!("{e:#}"),
    };
    assert!(err.contains("is --root itself, and the trace changes it"), "{err}");
}

/// A `truncate` by path shortens the mapping of every open of the path the trace holds, in
/// this lane and in another (`FS_API_SWEEP.md` S-23): a lane's files are the trace's open
/// table, not the lane's own, and a read through a mapping made before the truncate at the old
/// size would fault past the new end (SIGBUS) where it should find the shorter file.
#[test]
fn a_truncate_by_path_shortens_every_mapping_the_trace_holds() {
    let lines = r#"
{"aeiou_trace":1,"lanes":2,"creates":["f"]}
{"lane":0,"t":0,"op":"open","fd":0,"path":"f","flags":["RDWR","CREAT","TRUNC"],"mode":420}
{"lane":0,"t":1,"op":"write","fd":0,"offset":0,"len":16384,"ret":16384}
{"lane":0,"t":2,"op":"read","fd":0,"offset":0,"len":16384,"ret":16384}
{"lane":1,"t":3,"op":"open","fd":1,"path":"f","flags":["RDONLY"]}
{"lane":1,"t":4,"op":"read","fd":1,"offset":0,"len":16384,"ret":16384}
{"lane":0,"t":5,"op":"truncate","path":"f","len":100}
{"lane":0,"t":6,"op":"read","fd":0,"offset":0,"len":16384,"ret":100}
{"lane":1,"t":7,"op":"read","fd":1,"offset":0,"len":16384,"ret":100}
{"lane":1,"t":8,"op":"close","fd":1}
{"lane":0,"t":9,"op":"close","fd":0}
"#;
    let d = tmpdir("truncate-mapped");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    for be in [BackendKind::Mmap, BackendKind::Sync] {
        let _ = std::fs::remove_file(root.join("f"));
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.bytes_read, 2 * 16384 + 2 * 100, "{}", be.describe());
        assert!(rep.stats.unreproduced_errors.is_empty(), "{}: {:?}", be.describe(), rep.stats.unreproduced_errors);
    }
}

/// A trace whose open has `DIRECT` is refused under `--posix mmap` before anything is touched
/// (`FS_API_SWEEP.md` S-24): the mapping would read it through the page cache, another
/// workload; under `sync` it runs.
#[test]
fn a_traced_direct_open_is_refused_under_mmap() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["f"]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["WRONLY","CREAT","TRUNC","DIRECT"],"mode":420}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("direct-mmap");
    let p = abstract_with(&d, lines, Some(1));
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let run = |posix: &str| std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", "--replicas", "1", "--posix", posix, "--root"]).arg(&root).arg(&p).env_remove("AEIOU_CONFIG").output().unwrap();
    let o = run("mmap");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("--posix mmap: the abstract opens with DIRECT (trace `t.jsonl`: f)"), "{err}");
    assert!(!root.join("f").exists());
    let o = run("sync");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

/// A write after the program took `O_DIRECT` off its open runs with it off, in a lane of its own and
/// in a group too, under every backend that runs such a trace, and the mark is in no number (RC9: `dd
/// oflag=direct` of a file that is no multiple of its block size stopped at its last write, `EINVAL`).
/// The same lines written by `dry-run --emit-trace` run too.
#[test]
fn a_write_after_o_direct_is_taken_off_runs_with_it_off() {
    let lines = r#"
{"aeiou_trace":1,"lanes":2,"creates":["f","g"]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["RDWR","CREAT","TRUNC","DIRECT"],"mode":420}
{"lane":0,"op":"write","fd":0,"len":1048576,"ret":1048576}
{"lane":0,"op":"write","fd":0,"len":562816,"ret":562816,"direct":false}
{"lane":1,"op":"write","fd":0,"offset":1611392,"len":11,"ret":11,"direct":false}
{"lane":1,"op":"read","fd":0,"offset":1,"len":5,"ret":5,"direct":false}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"g","flags":["WRONLY","CREAT","TRUNC","DIRECT"],"mode":420}
{"lane":0,"op":"submit","ops":[{"op":"write","fd":1,"offset":0,"len":7,"ret":7,"direct":false},{"op":"write","fd":1,"offset":7,"len":8,"ret":8,"direct":false}]}
{"lane":0,"op":"close","fd":1}
"#;
    let d = tmpdir("direct-off");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let dry = dryrun::run(model, 1, None).unwrap();
    let plain = tmpdir("direct-off-plain");
    let (_, model0) = leaked(&abstract_with(&plain, &lines.replace(r#","direct":false"#, ""), Some(1)), 1);
    assert_eq!(dryrun::run(model0, 1, None).unwrap().total.fingerprint, dry.total.fingerprint, "the mark is no op and no part of one");
    let again = tmpdir("direct-off-again");
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", "--replicas", "1", "--emit-trace"]).arg(d.join("e.jsonl")).arg(&p).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let emitted = std::fs::read_to_string(d.join("e.jsonl")).unwrap();
    assert_eq!(emitted.matches(r#""direct":false"#).count(), 5, "{emitted}");
    let (_, model1) = leaked(&abstract_with(&again, &emitted, Some(1)), 1);
    let root = d.join("root");
    for (model, same) in [(model, true), (model1, false)] {
        for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Uring, BackendKind::LibAio] {
            std::fs::create_dir_all(&root).unwrap();
            for f in ["f", "g"] {
                let _ = std::fs::remove_file(root.join(f));
            }
            let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
            assert!(!same || rep.stats.fingerprint == dry.total.fingerprint, "{}", be.describe());
            assert_eq!(["f", "g"].map(|f| std::fs::metadata(root.join(f)).unwrap().len()), [1611403, 15], "{}", be.describe());
        }
    }
}

/// A `fallocate` runs with its mode (`DESIGN_REVIEW.md` §3.92): a hole punched frees the range
/// and keeps the size, never an allocation, under every API; the mode is in the fingerprint.
#[test]
fn a_fallocate_runs_with_its_mode_under_every_backend() {
    use std::os::unix::fs::MetadataExt;
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["f"]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["RDWR","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"write","fd":0,"offset":0,"len":65536,"ret":65536}
{"lane":0,"op":"fsync","fd":0}
{"lane":0,"op":"fallocate","fd":0,"offset":0,"len":61440,"mode":["KEEP_SIZE","PUNCH_HOLE"]}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("punch");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let dry = dryrun::run(model, 1, None).unwrap();
    let plain = tmpdir("punch-plain");
    let (_, model0) = leaked(&abstract_with(&plain, &lines.replace(r#","mode":["KEEP_SIZE","PUNCH_HOLE"]"#, ""), Some(1)), 1);
    assert_ne!(dryrun::run(model0, 1, None).unwrap().total.fingerprint, dry.total.fingerprint, "the mode is part of the op");
    let root = d.join("root");
    for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Mmap, BackendKind::Uring, BackendKind::LibAio] {
        std::fs::create_dir_all(&root).unwrap();
        let _ = std::fs::remove_file(root.join("f"));
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        let m = std::fs::metadata(root.join("f")).unwrap();
        assert_eq!(m.len(), 65536, "{}: KEEP_SIZE", be.describe());
        assert!(m.blocks() * 512 <= 8192, "{}: {} bytes allocated after the hole", be.describe(), m.blocks() * 512);
    }
}

/// A `fallocate` that keeps the size writes none of what is read past it: the file under `--root`
/// must hold that (RC5: its range counted as made by the trace, and a file too short passed the
/// check before the gate).
#[test]
fn a_fallocate_that_keeps_the_size_makes_nothing_there_to_read() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1}
{"lane":0,"op":"open","fd":0,"path":"in","flags":["RDWR"]}
{"lane":0,"op":"fallocate","fd":0,"offset":0,"len":12288,"mode":["KEEP_SIZE"]}
{"lane":0,"op":"read","fd":0,"offset":8192,"len":4096,"ret":4096}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("keep-size");
    let (loaded, _) = leaked(&abstract_with(&d, lines, Some(1)), 1);
    let t = loaded.traces.values().next().unwrap();
    std::fs::write(d.join("in"), vec![1u8; 4096]).unwrap();
    let e = aeiou::trace::check_root(t, &*d, true).err().expect("4096 bytes, and the trace reads to 12288").to_string();
    assert!(e.contains("in is 4096 bytes, the trace reads to 12288"), "{e}");
}

/// A trace file whose export synthesized the opens it was missing (`DESIGN_REVIEW.md` §3.92)
/// loads, its synthesized open run as any open of an existing path, and `dry-run` and `run`
/// say on stderr that it is incomplete, naming each missing open, and go on.
#[test]
fn a_trace_with_synthesized_opens_runs_and_says_it_is_incomplete() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":[],"missing_opens":[{"path":"held","lane":0,"first":"read"}],"notes":{"opens_synthesized":1}}
{"lane":0,"op":"open","fd":0,"path":"held","flags":["RDONLY"],"synthesized":true}
{"lane":0,"op":"read","fd":0,"len":4096,"ret":4096}
{"lane":0,"op":"read","fd":0,"len":4096,"ret":4096}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("synthesized");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, _) = leaked(&p, 1);
    let t = loaded.traces.get("t.jsonl").unwrap();
    assert_eq!(t.inputs, vec!["held".to_string()], "the open of a path the trace did not create: an input");
    assert_eq!(aeiou::trace::incomplete(t).unwrap(), "WARNING: trace `t.jsonl` is incomplete: 1 descriptor(s) were used without the open that made them (held from before strace began); its export synthesized an open for each at its first use, which this run issues:\n  held (first used by read in lane 0)\n");
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("held"), vec![1u8; 8192]).unwrap();
    for cmd in [vec!["dry-run", p.to_str().unwrap(), "--replicas", "1"], vec!["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--time-scale", "0"]] {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&cmd).env_remove("AEIOU_CONFIG").output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(0), "{cmd:?}: {err}");
        assert!(err.contains("aeiou: WARNING: trace `t.jsonl` is incomplete: 1 descriptor(s)"), "{cmd:?}: {err}");
    }
}

/// A traced error that does not recur is counted by op and errno and warned of loudly, never
/// refused (`FS_API_SWEEP.md` S-15, `DESIGN_REVIEW.md` §3.93 item 5): the trace's ENOSPC may
/// well not reproduce, and the warning says the systems under test differ. One that recurs is
/// an expected error, as before.
#[test]
fn a_traced_error_that_does_not_recur_is_warned_of() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"mkdir","path":"d","ret":"EEXIST"}
{"lane":0,"op":"stat","path":"gone","ret":"ENOENT"}
"#;
    let d = tmpdir("unreproduced");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring] {
        let _ = std::fs::remove_dir(root.join("d"));
        let rep = run::run(model, opts(&root, be, false)).unwrap();
        assert_eq!(rep.stats.expected_errors, 1, "{}", be.describe());
        assert_eq!(rep.stats.unreproduced_errors, [("mkdir EEXIST".to_string(), 1u64)].into_iter().collect(), "{}", be.describe());
    }
    let _ = std::fs::remove_dir(root.join("d"));
    let res = crate::common::results("trace", "unreproduced");
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", p.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--time-scale", "0", "--results", res.prefix().to_str().unwrap()]).env_remove("AEIOU_CONFIG").output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let want = "1 call(s) the trace shows failing succeeded in this run: mkdir EEXIST 1; the system under test differs from the traced one";
    assert!(out.contains(&format!("WARNING: {want}")), "{out}");
    // and in the report a tool reads (RC5: `warnings` was empty)
    assert_eq!(res.json()["result"]["warnings"], serde_json::json!([want]));
}

/// `--require-cold` samples what a trace reads and did not make, as it does a dataset (RC5: a run
/// of a trace alone sampled nothing, passed on a warm host, and said the flag given would have
/// sampled); a file it only looks at, or writes, is none of it.
#[test]
fn require_cold_samples_the_files_a_trace_reads() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["made"]}
{"lane":0,"op":"stat","path":"seen","ret":0}
{"lane":0,"op":"open","fd":0,"path":"made","flags":["RDWR","CREAT"]}
{"lane":0,"op":"write","fd":0,"offset":0,"len":4096,"ret":4096}
{"lane":0,"op":"read","fd":0,"offset":0,"len":4096,"ret":4096}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"in","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":1,"offset":0,"len":4096,"ret":4096}
{"lane":0,"op":"close","fd":1}
"#;
    let warm = |r: &Path| {
        std::fs::write(r.join("in"), vec![7u8; 8192]).unwrap();
        std::fs::write(r.join("seen"), vec![7u8; 8192]).unwrap();
        assert_eq!(std::fs::read(r.join("in")).unwrap().len(), 8192);
    };
    for (posix, code, out, _d) in runs("cold", lines, warm, &["--require-cold"]) {
        assert_eq!(code, Some(1), "{posix}: {out}");
        assert!(out.contains("trace `t.jsonl`: 2 of 2 sampled pages (1 files) are in this host's page cache at the start (--require-cold)"), "{posix}: {out}");
    }
    // nothing it reads is there before it: sampled, and nothing found
    let own: String = lines.lines().filter(|l| !l.contains("\"fd\":1") && !l.contains("seen")).map(|l| format!("{l}\n")).collect();
    let (_, code, out, _d) = runs("cold-own", &own, |_| {}, &["--require-cold"]).remove(0);
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("caches not dropped; the run reads nothing that was there before it") && !out.contains("samples it"), "{out}");
}

/// An open's explicit mode 0 creates a file with mode 0, where it became 0644, and hashes apart
/// from an open with no mode (`FS_API_SWEEP.md` S-21).
#[test]
fn an_explicit_mode_0_is_mode_0() {
    use std::os::unix::fs::PermissionsExt;
    let fingerprint = |mode: &str, tag: &str| {
        let lines = format!("\n{{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[\"f\"]}}\n{{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"f\",\"flags\":[\"WRONLY\",\"CREAT\",\"EXCL\"]{mode}}}\n{{\"lane\":0,\"op\":\"close\",\"fd\":0}}\n");
        let d = tmpdir(tag);
        let p = abstract_with(&d, &lines, Some(1));
        let (_, model) = leaked(&p, 1);
        (d, model, dryrun::run(model, 1, None).unwrap().total.fingerprint)
    };
    let (d, model, zero) = fingerprint(r#","mode":0"#, "mode0");
    let (_, _, absent) = fingerprint("", "mode-absent");
    assert_ne!(zero, absent, "an explicit 0 hashes apart from no mode");
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring] {
        let _ = std::fs::remove_file(root.join("f"));
        run::run(model, opts(&root, be, false)).unwrap();
        assert_eq!(std::fs::metadata(root.join("f")).unwrap().permissions().mode() & 0o7777, 0, "{}", be.describe());
    }
}

/// A read that returned nothing read nothing: one past the end of its file (an HDF5 library
/// probing for its superblock at 512, 1024, 2048, … of a small file, a `pread` at a stale
/// size) says the file was no longer than its offset, never that it was at least that long,
/// so the root check holds the file to the reads that returned bytes (RC1 review: a read of 0
/// at 4096 refused the 100-byte file the application read).
#[test]
fn a_read_that_returned_nothing_asks_nothing_of_the_files_size() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":0,"offset":0,"len":100,"ret":100}
{"lane":0,"op":"read","fd":0,"offset":4096,"len":100,"ret":0}
{"lane":0,"op":"read","fd":0,"offset":100,"len":100,"ret":0}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("eof-probe");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    assert_eq!(tf.read_extent["f"], 100);
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("f"), vec![b'f'; 100]).unwrap();
    aeiou::trace::check_root(tf, &root, true).unwrap();
    let dry = dryrun::run(model, 1, None).unwrap();
    let rep = run::run(model, opts(&root, BackendKind::Sync, false)).unwrap();
    assert_eq!((rep.stats.fingerprint, rep.stats.bytes_read), (dry.total.fingerprint, 100));
    // one byte short of the read that returned bytes is still refused
    std::fs::write(root.join("f"), vec![b'f'; 99]).unwrap();
    let e = aeiou::trace::check_root(tf, &root, true).unwrap_err().to_string();
    assert!(e.contains("99 bytes, the trace reads to 100"), "{e}");
}

/// RC3 (2026-12-29): a directory renamed takes what is below it: files the trace made in it are
/// its own at their new names (a checkpoint written to a temporary directory and committed by its
/// rename), files that were there before the run are inputs by the names they had, and a read of
/// bytes the trace itself wrote past an input's end asks nothing of the input.
#[test]
fn a_renamed_directory_takes_its_files_with_it() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["c.tmp","c.tmp/a","c.tmp/in","c"]}
{"lane":0,"op":"mkdir","path":"c.tmp"}
{"lane":0,"op":"open","fd":0,"path":"c.tmp/a","flags":["WRONLY","CREAT"],"mode":420}
{"lane":0,"op":"write","fd":0,"len":500,"ret":500}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"rename","path":"moved","to":"c.tmp/in"}
{"lane":0,"op":"rename","path":"c.tmp","to":"c"}
{"lane":0,"op":"open","fd":1,"path":"c/a","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":1,"len":4096,"ret":500}
{"lane":0,"op":"close","fd":1}
{"lane":0,"op":"open","fd":2,"path":"c/in","flags":["RDWR"]}
{"lane":0,"op":"read","fd":2,"len":4096,"ret":100}
{"lane":0,"op":"write","fd":2,"len":50,"ret":50}
{"lane":0,"op":"read","fd":2,"offset":0,"len":4096,"ret":150}
{"lane":0,"op":"close","fd":2}
{"lane":0,"op":"rename","path":"old","to":"new"}
{"lane":0,"op":"open","fd":3,"path":"new/sub/x","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":3,"len":4096,"ret":70}
{"lane":0,"op":"close","fd":3}
{"lane":0,"op":"rename","path":"new","to":"new"}
"#;
    let d = tmpdir("dir-rename");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    assert_eq!(tf.inputs, ["moved", "old", "old/sub/x"]);
    assert_eq!((tf.read_extent.len(), tf.read_extent["moved"], tf.read_extent["old/sub/x"]), (2, 100, 70));
    let dry = dryrun::run(model, 1, None).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring] {
        let root = d.join(format!("root-{}", be.describe()));
        std::fs::create_dir_all(root.join("old/sub")).unwrap();
        std::fs::write(root.join("moved"), vec![b'm'; 100]).unwrap();
        std::fs::write(root.join("old/sub/x"), vec![b'x'; 70]).unwrap();
        aeiou::trace::check_root(tf, &root, true).unwrap();
        let rep = run::run(model, opts(&root, be, false)).unwrap();
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint);
    }
}

/// RC3 (2026-12-29): an op waits for the directories above it, as it does for its own path: one
/// made, renamed, or removed by another lane, and those wait for what came before them below.
/// Lane 1's times are all zero and lane 0 is held back, so without the order it runs ahead.
#[test]
fn ops_below_a_directory_wait_for_the_lane_that_makes_moves_or_removes_it() {
    let lines = r#"
{"aeiou_trace":1,"lanes":2,"creates":["d.tmp","d.tmp/a","d"]}
{"lane":0,"t":60000000,"op":"mkdir","path":"d.tmp"}
{"lane":1,"t":0,"op":"mkdir","path":"d.tmp","ret":"EEXIST"}
{"lane":1,"t":0,"op":"open","fd":0,"path":"d.tmp/a","flags":["WRONLY","CREAT"],"mode":420}
{"lane":1,"t":30000000,"op":"write","fd":0,"len":500,"ret":500}
{"lane":1,"t":0,"op":"close","fd":0}
{"lane":0,"t":60000000,"op":"rename","path":"d.tmp","to":"d"}
{"lane":1,"t":0,"op":"stat","path":"d.tmp/a","ret":"ENOENT"}
{"lane":1,"t":0,"op":"open","fd":1,"path":"d/a","flags":["RDONLY"]}
{"lane":1,"t":0,"op":"read","fd":1,"len":500,"ret":500}
{"lane":1,"t":0,"op":"close","fd":1}
{"lane":1,"t":30000000,"op":"unlink","path":"d/a"}
{"lane":0,"t":60000000,"op":"rmdir","path":"d"}
{"lane":1,"t":0,"op":"open","fd":2,"path":"d/b","flags":["RDONLY"],"ret":"ENOENT"}
{"lane":1,"t":0,"op":"stat","path":"alone"}
"#;
    let d = tmpdir("dir-order");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, model) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    let g = |i: usize| tf.lines[i].g0;
    // the open of d/a waits for the rename; a path in no directory the trace changes for nothing
    assert!(tf.deps(g(7)).iter().any(|x| tf.changed[x.path] == "d/" && !x.mutating && x.mk == 1), "{:?}", tf.deps(g(7)));
    assert!(tf.deps(g(13)).is_empty());
    let dry = dryrun::run(model, 1, None).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring] {
        let root = d.join(format!("root-{}", be.describe()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("alone"), "x").unwrap();
        for scale in [1.0, 0.0] {
            let mut o = opts(&root, be, true);
            o.time_scale = scale;
            let rep = run::run(model, o).unwrap_or_else(|e| panic!("{} at {scale}: {e:#}", be.describe()));
            assert_eq!(rep.stats.fingerprint, dry.total.fingerprint);
        }
    }
}

/// RC3 (2026-12-29): a rename of a path to itself, which the kernel takes, waited for itself.
#[test]
fn a_rename_to_itself_is_one_op_on_the_path() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"rename","path":"f","to":"f"}
{"lane":0,"op":"stat","path":"f"}
"#;
    let d = tmpdir("self-rename");
    let p = abstract_with(&d, lines, Some(1));
    let (loaded, _) = leaked(&p, 1);
    let tf = loaded.traces.get("t.jsonl").unwrap();
    assert_eq!(tf.deps(0).len(), 1, "{:?}", tf.deps(0));
    assert_eq!((tf.deps(0)[0].k, tf.deps(1)[0].mk), (0, 1));
}

/// The errno a trace (or an abstract's `expect`) names is matched by its number, whatever the
/// errno: an `O_NOFOLLOW` open of a symlink fails `ELOOP` in the application and in the run
/// alike (RC1 review: an errno outside a short list of names was "E?", so it matched no
/// `expect` and failed a run that did exactly what the application did), and a name's alias
/// (`ENOTSUP` for `EOPNOTSUPP`, `EWOULDBLOCK` for `EAGAIN`) is the same errno.
#[test]
fn every_errno_a_trace_names_matches_the_one_the_run_gets() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":[]}
{"lane":0,"op":"open","fd":0,"path":"link","flags":["RDONLY","NOFOLLOW"],"ret":"ELOOP"}
{"lane":0,"op":"open","fd":1,"path":"f/x","flags":["RDONLY"],"ret":"ENOTDIR"}
{"lane":0,"op":"open","fd":2,"path":"f","flags":["RDONLY"]}
{"lane":0,"op":"lseek","fd":2,"offset":0,"whence":"SET","ret":0}
{"lane":0,"op":"close","fd":2}
"#;
    let d = tmpdir("errno");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("f"), b"x").unwrap();
    std::os::unix::fs::symlink("f", root.join("link")).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring] {
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.expected_errors, 2, "{}", be.describe());
    }
    use aeiou::backend::{errno_is, errno_name};
    assert_eq!([libc::ELOOP, libc::ESPIPE, libc::EOPNOTSUPP, libc::EAGAIN].map(|c| errno_name(c).into_owned()), ["ELOOP", "ESPIPE", "EOPNOTSUPP", "EAGAIN"]);
    assert!(errno_is("ENOTSUP", libc::EOPNOTSUPP) && errno_is("EOPNOTSUPP", libc::EOPNOTSUPP) && errno_is("EWOULDBLOCK", libc::EAGAIN) && errno_is("EDEADLOCK", libc::EDEADLK));
    assert!(!errno_is("ENOENT", libc::EIO) && !errno_is("E?", 0) && !errno_is("ENOSUCH", libc::EIO));
    assert_eq!(errno_name(4095), "E4095");
}

/// A trace's header names a format this runner reads, its opens are numbered in order, its
/// lanes are as many as the header says, and one file is named with one sha256.
#[test]
fn a_trace_of_another_format_or_out_of_order_is_refused_at_load() {
    let d = tmpdir("refused");
    let stat = r#"{"lane":0,"op":"stat","path":"f"}"#;
    for (lines, want) in [
        (format!("{}\n{stat}", r#"{"aeiou_trace":2}"#), "aeiou_trace 2 is not 1"),
        (format!("{}\n{}", r#"{"aeiou_trace":1}"#, r#"{"lane":0,"op":"open","fd":1,"path":"f","flags":["RDONLY"]}"#), "line 2: open id 1 out of order (expected 0)"),
        (format!("{}\n{stat}", r#"{"aeiou_trace":1,"lanes":2}"#), "1 lanes in the file, the header says 2"),
        (format!("{}\n{}", r#"{"aeiou_trace":1}"#, r#"{"lane":0,"op":"submit","ops":[{"op":"write","fd":0,"len":1}]}"#), "`submit` member 0 is a sequential write (no `offset`)"),
        ("\n  \n".to_string(), "empty file"),
        (format!("{}\n{stat}", r#"{"aeiou_trace":1,"creates":["../up"]}"#), "line 1: path `../up` has a `..` component"),
    ] {
        let p = abstract_with(&d, &lines, Some(1));
        let e = format!("{:#}", aeiou::load(&p).err().unwrap_or_else(|| panic!("loaded: {lines}")));
        assert!(e.contains(want), "{e}");
    }
    // one file named twice with two sha256 values; and a trace inside a `cond`'s arms is found
    let text = format!("{}\n{stat}", r#"{"aeiou_trace":1}"#);
    std::fs::write(d.join("t.jsonl"), &text).unwrap();
    let good = sha(text.as_bytes());
    let doc = |other: &str| {
        format!(
            r#"{{"ast": "0.36", "name": "trace_test", "doc": "t", "params": {{}}, "datasets": {{}},
            "actors": {{"app": {{"count": 1, "body": [{{"cond": {{"if": {{"eq": [1, 1]}},
               "then": [{{"trace": {{"file": "t.jsonl", "sha256": "{good}"}}}}],
               "else": [{{"trace": {{"file": "t.jsonl", "sha256": "{other}"}}}}]}}}}]}}}}}}"#
        )
    };
    let p = d.join("two.ast.json");
    std::fs::write(&p, doc(&good)).unwrap();
    let loaded = aeiou::load(&p).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(aeiou::trace::refs(&loaded.ast).len(), 2);
    std::fs::write(&p, doc(&"0".repeat(64))).unwrap();
    let e = format!("{:#}", aeiou::load(&p).err().expect("two sha256 values for one file"));
    assert!(e.contains("trace `t.jsonl` is named with two sha256 values"), "{e}");
}

/// A trace's paths are issued where the run places them: one under the root of a dataset or
/// namespace given an `--endpoint` lives there, so the checks before the gate look for it
/// there too, and `--clean-namespaces` removes what the trace creates there (RC1 review: the
/// checks looked under `--root`, refusing a run whose input was where the run reads it).
#[test]
fn a_traces_paths_are_checked_where_their_endpoints_place_them() {
    let d = tmpdir("endpoint");
    let lines = r#"{"aeiou_trace":1,"lanes":1,"creates":["o/new"]}
{"lane":0,"op":"open","fd":0,"path":"d/f0","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":0,"len":100,"ret":100}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"o/new","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":0,"op":"write","fd":1,"len":10,"ret":10}
{"lane":0,"op":"close","fd":1}"#;
    std::fs::write(d.join("t.jsonl"), lines).unwrap();
    let ast = d.join("t.ast.json");
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "trace_ep", "doc": "t", "params": {{}},
             "datasets": {{"d": {{"layout": "whole", "pattern": "d/f{{id}}", "count": 1, "size": {{"const": 100}}, "seed": 3, "access": "map"}}}},
             "namespaces": {{"o": {{"pattern": "o/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1}}}},
             "actors": {{"app": {{"count": 1, "body": [{{"trace": {{"file": "t.jsonl", "sha256": "{}"}}}}]}}}}}}"#,
            sha(lines.as_bytes())
        ),
    )
    .unwrap();
    let (root, data, out) = (d.join("root"), d.join("data"), d.join("out"));
    std::fs::create_dir_all(&root).unwrap();
    let aeiou = |args: &[&str]| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).env_remove("AEIOU_CONFIG").output().unwrap();
        (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    };
    let (a, r, dd, oo) = (ast.to_str().unwrap(), root.to_str().unwrap(), format!("d={}", data.display()), format!("o={}", out.display()));
    let (ok, o) = aeiou(&["datagen", a, "--root", r, "--endpoint", &dd]);
    assert!(ok, "{o}");
    let run = |extra: &[&str]| {
        let mut args = vec!["run", a, "--replicas", "1", "--root", r, "--endpoint", &dd, "--endpoint", &oo, "--time-scale", "0"];
        args.extend(extra);
        aeiou(&args)
    };
    let (ok, o) = run(&[]);
    assert!(ok, "{o}");
    assert!(o.contains("trace t.jsonl: 1 input path(s) present under --root, 1 to be created absent"), "{o}");
    assert_eq!(std::fs::metadata(out.join("new")).unwrap().len(), 10);
    assert!(!root.join("o").exists() && !root.join("d").exists());
    // the input at its endpoint, short of where the trace reads
    std::fs::write(data.join("f0"), b"short").unwrap();
    let (ok, o) = run(&["--clean-namespaces"]);
    assert!(!ok && o.contains("trace `t.jsonl`: d/f0 is 5 bytes, the trace reads to 100"), "{o}");
    // missing at its endpoint, though a file of that name is under --root
    std::fs::remove_file(data.join("f0")).unwrap();
    std::fs::create_dir_all(root.join("d")).unwrap();
    std::fs::write(root.join("d/f0"), vec![0u8; 100]).unwrap();
    let (ok, o) = run(&["--clean-namespaces"]);
    assert!(!ok && o.contains(&format!("trace `t.jsonl`: d/f0 ({}): No such file or directory", data.join("f0").display())), "{o}");
}

/// A `submit` whose member waits on another lane when that lane's op fails gives up with the
/// abort, which is not the run's cause (2026-12-29, RC3: the thread backends made it the errno
/// EBADF, joined first and reported in place of the open that failed). A use of an open that
/// failed is that open's consequence likewise.
#[test]
fn a_group_waiting_on_a_lane_that_failed_is_not_the_runs_cause() {
    let head = r#"{"aeiou_trace":1,"source":"strace","root":"/d","lanes":2,"lines":4,"opens":2,"creates":[],"notes":{}}"#;
    let use_of = |fd: i64| format!(r#"{{"lane":0,"t":1000,"dur":1000,"op":"submit","ops":[{{"op":"read","fd":{fd},"offset":0,"len":50,"ret":50}},{{"op":"read","fd":{fd},"offset":100,"len":50,"ret":50}}]}}"#);
    let lines = |fd: i64| format!(r#"{head}
{{"lane":1,"t":0,"dur":1000,"op":"open","fd":0,"path":"notdir","flags":["RDONLY","DIRECTORY"]}}
{{"lane":1,"t":500,"dur":100,"op":"open","fd":1,"path":"shared","flags":["RDONLY"]}}
{}
{{"lane":1,"t":9000,"dur":100,"op":"close","fd":1}}"#, use_of(fd));
    let single = lines(0).replace(&use_of(0), r#"{"lane":0,"t":1000,"dur":1000,"op":"read","fd":0,"offset":0,"len":50,"ret":50}"#);
    let mut wrong = Vec::new();
    for (what, text) in [("a group on the next open", lines(1)), ("a group on the failed open", lines(0)), ("a read of the failed open", single)] {
        let d = tmpdir("groupcause");
        let p = abstract_with(&d, &format!("{text}\n"), Some(1));
        let (_, model) = leaked(&p, 1);
        let root = d.join("root");
        std::fs::create_dir_all(&root).unwrap();
        for f in ["notdir", "shared"] {
            std::fs::write(root.join(f), vec![b'z'; 8192]).unwrap();
        }
        for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Uring] {
            let e = format!("{:#}", run::run(model, opts(&root, be, false)).map(|_| ()).expect_err("the open fails"));
            if !(e.contains("open notdir") && e.contains("(ENOTDIR)")) {
                wrong.push(format!("{what}, {}: {e}", be.describe()));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// What a `trace` leaves open ends with the node under every backend (2026-12-29, RC3: the event
/// loops kept each execution's tables, so a trace in a loop held a descriptor an iteration and
/// ran into `RLIMIT_NOFILE` where the thread backends did not).
#[test]
fn a_trace_in_a_loop_holds_the_files_of_one_execution() {
    let text = r#"{"aeiou_trace":1,"source":"strace","root":"/d","lanes":1,"lines":2,"opens":1,"creates":[],"notes":{}}
{"lane":0,"t":0,"dur":1000,"op":"open","fd":0,"path":"f","flags":["RDONLY"]}
{"lane":0,"t":2000,"dur":1000,"op":"read","fd":0,"offset":0,"len":4096,"ret":4096}
"#;
    let d = tmpdir("traceloop");
    std::fs::write(d.join("t.jsonl"), text).unwrap();
    let ast = d.join("t.ast.json");
    std::fs::write(&ast, format!(r#"{{"ast": "0.36", "name": "t", "actors": {{"gpu": {{"body": [{{"loop": {{"index": "i", "to": 300, "body": [{{"trace": {{"file": "t.jsonl", "sha256": "{}"}}}}]}}}}]}}}}}}"#, sha(text.as_bytes()))).unwrap();
    let root = d.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("f"), vec![b'z'; 8192]).unwrap();
    let mut peaks = Vec::new();
    for posix in ["sync", "posix-aio", "mmap", "io_uring", "libaio"] {
        let res = crate::common::results("trace", posix);
        // a process of its own: the peak counts every open of the process
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--no-drop-caches", "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        assert!(o.status.success(), "{posix}: {}", String::from_utf8_lossy(&o.stderr));
        peaks.push((posix, res.json()["result"]["counters"]["open_files_peak"].as_i64().unwrap()));
    }
    assert!(peaks.iter().all(|(_, n)| *n <= 2), "open files at the peak: {peaks:?}");
}

/// RC4: the bytes made for the writes of a `submit` group are in the run's `fill` under every
/// backend. A thread backend's members made them on a state of their own that was dropped.
#[test]
fn a_groups_writes_are_in_the_bytes_made() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["f"]}
{"lane":0,"op":"open","fd":0,"path":"f","flags":["WRONLY","CREAT","TRUNC"],"mode":420}
{"lane":0,"op":"submit","ops":[{"op":"write","fd":0,"offset":0,"len":65536,"ret":65536},{"op":"write","fd":0,"offset":65536,"len":65536,"ret":65536},{"op":"write","fd":0,"offset":131072,"len":65536,"ret":65536}]}
{"lane":0,"op":"close","fd":0}
"#;
    let d = tmpdir("group-fill");
    let p = abstract_with(&d, lines, Some(1));
    let (_, model) = leaked(&p, 1);
    let root = d.join("root");
    for be in [BackendKind::Sync, BackendKind::PosixAio, BackendKind::Mmap, BackendKind::Uring, BackendKind::LibAio] {
        std::fs::create_dir_all(&root).unwrap();
        let _ = std::fs::remove_file(root.join("f"));
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!((rep.stats.fill_bytes, rep.stats.bytes_written), (196_608, 196_608), "{}", be.describe());
        assert_eq!(rep.stats.fill_each.count, 3, "{}", be.describe());
    }
}

/// Run `lines` under every backend in a process of its own, killed after 20 s, and give back
/// what each printed; `make` lays the root out before each.
fn runs(tag: &str, lines: &str, make: impl Fn(&Path), extra: &[&str]) -> Vec<(&'static str, Option<i32>, String, crate::common::TempDir)> {
    runs_as(tag, lines, make, extra, |_| std::process::Command::new("timeout"))
}

/// `runs`, each process started by `timeout` as `start` has it, given the root.
fn runs_as(tag: &str, lines: &str, make: impl Fn(&Path), extra: &[&str], start: impl Fn(&Path) -> std::process::Command) -> Vec<(&'static str, Option<i32>, String, crate::common::TempDir)> {
    ["sync", "posix-aio", "mmap", "io_uring", "libaio"]
        .into_iter()
        .map(|posix| {
            let d = tmpdir(&format!("{tag}-{posix}"));
            let ast = abstract_with(&d, lines, Some(1));
            let root = d.join("root");
            std::fs::create_dir_all(&root).unwrap();
            make(&root);
            let o = start(&root)
                .args(["-s", "KILL", "20", env!("CARGO_BIN_EXE_aeiou"), "run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--no-drop-caches", "--time-scale", "0"])
                .args(extra)
                .env_remove("AEIOU_CONFIG")
                .output()
                .unwrap();
            (posix, o.status.code(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)), d)
        })
        .collect()
}

/// Every `close(2)` of the root's file `x` answered with EIO, the descriptor left open, and no
/// other's: a directory the runner reads for itself may have any number, and `std` panics where
/// closing that fails.
fn closes_of_x_fail(root: &Path) -> std::process::Command {
    let mut c = std::process::Command::new("strace");
    c.args(["-f", "-qq", "-o", "/dev/null", "-e", "trace=close", "-e", "inject=close:error=EIO", "-P"]).arg(root.join("x")).arg("timeout");
    c
}

/// The close after an open's last use fails (as NFS reports a write that did) in a member of a
/// `submit`, or on the lane: the run's error, and not a hang of the member, or the lane, that
/// waits for the same path (RC4: under the thread backends nobody told it).
#[test]
fn a_close_after_the_last_use_that_fails_ends_the_run() {
    let opens = r#"
{"aeiou_trace":1,"lanes":LANES,"creates":["y","x"]}
{"lane":0,"op":"open","fd":0,"path":"y","flags":["RDWR","CREAT"],"mode":438}
{"lane":0,"op":"open","fd":1,"path":"x","flags":["RDWR","CREAT"],"mode":438}
{"lane":0,"op":"open","fd":2,"path":"x","flags":["RDWR"]}
{"lane":0,"op":"close","fd":1}
"#;
    let group = r#"{"lane":0,"op":"submit","ops":[{"op":"write","fd":1,"offset":0,"len":4096,"ret":4096},{"op":"write","fd":2,"offset":4096,"len":4096,"ret":4096}]}
{"lane":0,"op":"close","fd":2}
{"lane":0,"op":"close","fd":0}
"#;
    let lanes = r#"{"lane":0,"op":"write","fd":1,"offset":0,"len":4096,"ret":4096}
{"lane":1,"op":"write","fd":2,"offset":4096,"len":4096,"ret":4096}
{"lane":1,"op":"close","fd":2}
{"lane":0,"op":"close","fd":0}
"#;
    for (tag, n, rest) in [("group", "1", group), ("lanes", "2", lanes)] {
        let text = opens.replace("LANES", n) + rest;
        for (posix, code, out, _d) in runs(&format!("close-{tag}"), &text, |_| {}, &[]) {
            assert_eq!(code, Some(0), "{posix}: {out}");
        }
        for (posix, code, out, _d) in runs_as(&format!("eio-{tag}"), &text, |_| {}, &[], closes_of_x_fail) {
            assert!(code == Some(1) && out.contains("closing open #1 of x after its last use: Input/output error"), "{posix} {tag}: {code:?} {out}");
        }
    }
}

/// A descriptor duplicated, one of the two closed, and the other used on (2026-12-30, RC4): the
/// close waited for the write after it, on its own lane, for ever. A shell's `echo hi > out` is
/// one. The descriptor closes after the last line that names it, so a loop of them holds one.
#[test]
fn a_close_waits_for_no_use_later_in_the_trace() {
    let mut text = String::from("{\"aeiou_trace\":1,\"lanes\":1,\"creates\":[\"out0\",\"out1\",\"out2\"]}\n");
    for i in 0..3 {
        text += &format!(
            "{{\"lane\":0,\"op\":\"open\",\"fd\":{i},\"path\":\"out{i}\",\"flags\":[\"WRONLY\",\"CREAT\",\"TRUNC\"],\"mode\":438}}\n\
             {{\"lane\":0,\"op\":\"close\",\"fd\":{i}}}\n\
             {{\"lane\":0,\"op\":\"write\",\"fd\":{i},\"len\":3,\"ret\":3}}\n"
        );
    }
    for (posix, code, out, d) in runs("late", &text, |_| {}, &[]) {
        assert_eq!(code, Some(0), "{posix}: {out}");
        assert_eq!(std::fs::metadata(d.join("root/out2")).unwrap().len(), 3, "{posix}");
    }
    // the open files the limits count: one at a time, not three to the end
    let d = tmpdir("late-peak");
    let loaded = aeiou::load(&abstract_with(&d, &text, Some(1))).unwrap();
    let tf = loaded.traces.get("t.jsonl").unwrap();
    assert_eq!((tf.peak_open, tf.opens[0].closes, tf.opens[0].after), (1, 1, 1));

    // the use of another lane in flight as this one closed: its line comes after the close's, and
    // on a file the trace writes it waits for it
    let two = r#"
{"aeiou_trace":1,"lanes":2,"creates":["f"]}
{"lane":0,"t":0,"dur":10,"op":"open","fd":0,"path":"f","flags":["WRONLY","CREAT"]}
{"lane":0,"t":20,"dur":10,"op":"write","fd":0,"offset":0,"len":10,"ret":10}
{"lane":0,"t":40,"dur":10,"op":"close","fd":0}
{"lane":1,"t":30,"dur":90,"op":"write","fd":0,"offset":10,"len":5,"ret":5}
{"lane":1,"t":130,"dur":10,"op":"stat","path":"f"}
"#;
    for (posix, code, out, d) in runs("late2", two, |_| {}, &[]) {
        assert_eq!(code, Some(0), "{posix}: {out}");
        assert_eq!(std::fs::metadata(d.join("root/f")).unwrap().len(), 15, "{posix}");
    }
}

/// An object is sent by its close: a trace that writes one after its last close line, or never
/// closes it, is refused before the gate rather than run to an object never made.
#[test]
fn an_object_left_open_to_the_exit_is_refused_before_the_gate() {
    for (after, refused) in [("", false), (r#"{"lane":0,"op":"write","fd":0,"len":3,"ret":3}"#, true)] {
        let d = tmpdir("s3late");
        let text = format!("{{\"aeiou_trace\":1,\"lanes\":1}}\n{{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"o\",\"flags\":[\"WRONLY\",\"CREAT\"]}}\n{{\"lane\":0,\"op\":\"write\",\"fd\":0,\"len\":3,\"ret\":3}}\n{{\"lane\":0,\"op\":\"close\",\"fd\":0}}\n{after}\n");
        let loaded = aeiou::load(&abstract_with(&d, &text, Some(1))).unwrap();
        assert_eq!(loaded.traces["t.jsonl"].left_open().next().is_some(), refused);
    }
}

/// A rename over a file the trace had read (an atomic replace: read, write a temporary, rename)
/// leaves an input, whatever an older export's `creates` lists: the run neither asks for its
/// removal nor removes it under `--clean-namespaces` (2026-12-30, RC4), nor a directory of one.
#[test]
fn an_input_listed_in_creates_is_neither_refused_nor_removed() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1,"creates":["d/latest.tmp","d/latest","d"]}
{"lane":0,"op":"open","fd":0,"path":"d/latest","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":0,"len":5,"ret":5}
{"lane":0,"op":"close","fd":0}
{"lane":0,"op":"open","fd":1,"path":"d/latest.tmp","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":0,"op":"write","fd":1,"len":7,"ret":7}
{"lane":0,"op":"close","fd":1}
{"lane":0,"op":"rename","path":"d/latest.tmp","to":"d/latest"}
"#;
    let make = |r: &Path| {
        std::fs::create_dir(r.join("d")).unwrap();
        std::fs::write(r.join("d/latest"), b"12345").unwrap();
    };
    for extra in [&[][..], &["--clean-namespaces"][..]] {
        for (posix, code, out, d) in runs("replace", lines, make, extra) {
            assert_eq!(code, Some(0), "{posix} {extra:?}: {out}");
            assert_eq!(std::fs::metadata(d.join("root/d/latest")).unwrap().len(), 7, "{posix}");
        }
    }
}

/// An op through an open is ordered by its file's name now, not only by the one it was opened by
/// (2026-12-30, RC4): a log rotated under its writer, read by its new name.
#[test]
fn an_open_s_ops_are_ordered_by_its_files_new_name() {
    let mut text = String::from("{\"aeiou_trace\":1,\"lanes\":2,\"creates\":[\"log\",\"log.1\"]}\n");
    text += "{\"lane\":0,\"op\":\"open\",\"fd\":0,\"path\":\"log\",\"flags\":[\"WRONLY\",\"CREAT\"]}\n{\"lane\":0,\"op\":\"rename\",\"path\":\"log\",\"to\":\"log.1\"}\n{\"lane\":1,\"op\":\"open\",\"fd\":1,\"path\":\"log.1\",\"flags\":[\"RDONLY\"]}\n";
    for i in 0..400 {
        text += &format!("{{\"lane\":0,\"op\":\"write\",\"fd\":0,\"offset\":{},\"len\":4096,\"ret\":4096}}\n", i * 4096);
    }
    text += "{\"lane\":1,\"op\":\"read\",\"fd\":1,\"offset\":1634304,\"len\":4096,\"ret\":4096}\n";
    for (posix, code, out, _d) in runs("rotate", &text, |_| {}, &[]) {
        assert_eq!(code, Some(0), "{posix}: {out}");
    }
}

/// A mapping's read (`mapped`) is not held to its length: the file ends inside it.
#[test]
fn a_mapped_read_past_the_files_end_replays() {
    let lines = r#"
{"aeiou_trace":1,"lanes":1}
{"lane":0,"op":"open","fd":0,"path":"in","flags":["RDONLY"]}
{"lane":0,"op":"read","fd":0,"offset":0,"len":12288,"ret":12288,"mapped":true}
{"lane":0,"op":"read","fd":0,"offset":12288,"len":4096,"ret":4096,"mapped":true}
{"lane":0,"op":"close","fd":0}
"#;
    for (posix, code, out, _d) in runs("mapped", lines, |r| std::fs::write(r.join("in"), vec![7u8; 10000]).unwrap(), &[]) {
        assert_eq!(code, Some(0), "{posix}: {out}");
        // the second mapping is past the end
        assert!(out.contains("1 mapped read(s) got none of the bytes the trace read, 4.00 KiB together"), "{posix}: {out}");
    }
    // a mapping longer than its file is no sign of a wrong one (a shared library's first, by ld.so)
    let first = lines.replace(r#"{"lane":0,"op":"read","fd":0,"offset":12288,"len":4096,"ret":4096,"mapped":true}
"#, "");
    for (size, short) in [(3000, false), (0, true)] {
        for (posix, code, out, _d) in runs(&format!("mapped-{size}"), &first, |r| std::fs::write(r.join("in"), vec![7u8; size]).unwrap(), &[]) {
            assert!(code == Some(0) && out.contains("1 mapped read(s)") == short, "{size} {posix}: {out}");
        }
    }
    for (posix, code, out, _d) in runs("mapped-whole", lines, |r| std::fs::write(r.join("in"), vec![7u8; 16000]).unwrap(), &[]) {
        assert!(code == Some(0) && !out.contains("mapped read(s)"), "{posix}: {out}");
    }
}

/// RC4: every op of a trace woke every lane parked on its tables, so lanes waiting for one late
/// open or path cost each op of the busy lane a wake apiece (64 lanes under `sync`: fifty times
/// the run). A lane is woken when what it waits for has come, and an op nobody waits for wakes no
/// one: what the wakes add up to follows the lanes, never the ops.
#[test]
fn a_waiting_lane_is_woken_once_and_not_by_every_op() {
    use std::fmt::Write;
    let (reads, w) = (3000, 6);
    let mut t = String::from("\n");
    let lines = 2 + reads + 1 + 3 + w * 4 + 1;
    writeln!(t, r#"{{"aeiou_trace":1,"source":"strace","root":"/d","lanes":{},"lines":{lines},"opens":3,"creates":["big","late"],"notes":{{}}}}"#, 1 + 2 * w).unwrap();
    let mut at = 0;
    let mut line = |lane: usize, op: &str| {
        at += 1000;
        writeln!(t, r#"{{"lane":{lane},"t":{at},"dur":500,{op}}}"#).unwrap();
    };
    line(0, r#""op":"open","fd":0,"path":"big","flags":["RDWR","CREAT"]"#);
    line(0, r#""op":"write","fd":0,"offset":0,"len":4096,"ret":4096"#);
    for _ in 0..reads {
        line(0, r#""op":"read","fd":0,"offset":0,"len":4096,"ret":4096"#);
    }
    line(0, r#""op":"close","fd":0"#);
    // after all of it, a file the first six lanes wait for by its path, and the open the others
    // use, whose close waits for them
    line(0, r#""op":"open","fd":1,"path":"late","flags":["RDWR","CREAT","EXCL"]"#);
    line(0, r#""op":"close","fd":1"#);
    line(0, r#""op":"open","fd":2,"path":"shared","flags":["RDONLY"]"#);
    for l in 1..=w {
        line(l, r#""op":"stat","path":"late""#);
    }
    for _ in 0..3 {
        for l in 1..=w {
            line(w + l, r#""op":"read","fd":2,"offset":0,"len":4096,"ret":4096"#);
        }
    }
    line(0, r#""op":"close","fd":2"#);
    let d = tmpdir("wakes");
    let (_, model) = leaked(&abstract_with(&d, &t, Some(1)), 1);
    let dry = dryrun::run(model, 1, None).unwrap();
    for be in [BackendKind::Sync, BackendKind::Uring, BackendKind::LibAio] {
        let root = d.join(format!("root-{}", be.describe().replace(' ', "-")));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("shared"), vec![b'x'; 4096]).unwrap();
        let before = aeiou::waits::WAKES.load(std::sync::atomic::Ordering::Relaxed);
        let rep = run::run(model, opts(&root, be, false)).unwrap_or_else(|e| panic!("{}: {e:#}", be.describe()));
        assert_eq!(rep.stats.fingerprint, dry.total.fingerprint, "{}", be.describe());
        let woken = aeiou::waits::WAKES.load(std::sync::atomic::Ordering::Relaxed) - before;
        assert!(woken <= 6 * w as u64, "{}: {woken} wakes for {} waiting lanes and {reads} ops", be.describe(), 2 * w + 1);
    }
}

/// RC4: the lines of `dry-run --gpu` go out as they are walked and none is held: a reader that
/// goes away after three of them ends the walk there.
#[test]
fn a_dry_runs_lines_go_out_as_they_are_walked() {
    use std::sync::{Arc, Mutex};
    struct Reader(Arc<Mutex<Vec<u8>>>, usize);
    impl std::io::Write for Reader {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            let mut got = self.0.lock().unwrap();
            if got.iter().filter(|c| **c == b'\n').count() == self.1 {
                return Err(std::io::Error::from_raw_os_error(libc::EPIPE));
            }
            got.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let d = tmpdir("lines");
    let (_, model) = leaked(&abstract_with(&d, FIXTURE, Some(3)), 1);
    let walk = |lines: usize| {
        let got = Arc::new(Mutex::new(Vec::new()));
        let f = dryrun::Filter { actor: 1, to: Some(dryrun::Lines::to(Reader(got.clone(), lines))), ..Default::default() };
        let r = dryrun::run(model, 4, Some(f));
        let text = String::from_utf8(got.lock().unwrap().clone()).unwrap();
        (r, text)
    };
    let (r, text) = walk(usize::MAX);
    let mut r = r.unwrap();
    assert_eq!((r.total.total.ops, r.threads, r.one, r.total.take_lines().len()), (21, 1, Some(1), 0));
    assert_eq!(text.lines().count(), 21);
    let (r, first) = walk(3);
    assert!(r.is_err_and(|e| format!("{e:#}").contains("Broken pipe")));
    assert_eq!(first.lines().collect::<Vec<_>>(), text.lines().take(3).collect::<Vec<_>>());
}

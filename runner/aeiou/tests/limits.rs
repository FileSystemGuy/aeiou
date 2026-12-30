//! The limit checks before the gate (`limits.rs`, `runner/REFERENCE.md` §11). A file of its own,
//! so a process of its own: the open-file peak is counted per process, and the checks raise
//! this process's soft limits.

mod common;
use std::path::PathBuf;

use aeiou::backend::BackendKind;
use aeiou::datagen::{datagen, DatagenOpts};
use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::limits::{self, Limits, Need};
use aeiou::run::{self, RunOpts};

fn tmpdir(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("test", tag)
}

fn config(gpus: i64, seed: u64, params: &[(&str, &str)]) -> Config {
    Config { seed, replicas: gpus, overrides: params.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), sets: vec![], st_blksize: Default::default(), hosts: 1 }
}

/// A run is the process: the model is leaked so the actor threads can borrow it.
fn leaked_model(name: &str, cfg: Config) -> (&'static aeiou::Loaded, &'static Config, &'static Model<'static>) {
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load(&common::workload_ast(name)).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    (loaded, cfg, model)
}

fn gen(loaded: &aeiou::Loaded, cfg: &Config, model: &Model<'_>, root: &PathBuf) {
    let params = Params::new(&loaded.ast, cfg).unwrap();
    let opts = DatagenOpts { root: root.clone(), endpoints: Default::default(), writers: 4, dedupe: 1, compress: 1, datasets: vec![], rank: 0, ranks: 1, progress: std::time::Duration::from_secs(30), resume: None, resize: None, settle: None, sigint: false, ignore_space: false, state: None };
    let mut log = Vec::new();
    datagen(loaded, cfg, &params, model, &opts, None, &mut log).unwrap();
}

fn opts(root: &PathBuf, backend: BackendKind) -> RunOpts {
    RunOpts {
        root: root.clone(),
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
        clean_namespaces: false,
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

/// Small-file training: a loader's workers each hold one file at a time, beside the trainer;
/// the run's counted peak is what the estimate said, and it runs on as many threads.
#[test]
fn the_estimate_matches_the_counted_peak() {
    let root = tmpdir("limits");
    let params = [("samples", "300"), ("batch", "4"), ("workers", "3"), ("prefetch", "2"), ("steps", "10")];
    let (loaded, cfg, model) = leaked_model("file_per_sample", config(3, 11, &crate::common::file_per_sample(&params)));
    gen(loaded, cfg, model, &root);
    run::check_datasets(loaded, cfg, &root).unwrap();
    run::prepare_namespaces(&loaded.ast, &root, false).unwrap();
    let o = opts(&root, BackendKind::Sync);
    let need = limits::estimate(model, &o).unwrap();
    assert_eq!(need, Need { open_files: 3 * 3, contexts: 3 * (1 + 3), truncated: false, ..Default::default() });
    let l = limits::check(model, &o, 0, false).unwrap();
    assert!(l.fds_needed > need.open_files && l.nofile_soft == l.nofile_hard, "{l:?}");
    assert_eq!(l.lines().len(), 2);

    let r = run::run(model, o).unwrap();
    assert!(r.counters.open_files_peak >= 1 && r.counters.open_files_peak <= need.open_files, "peak {} of {}", r.counters.open_files_peak, need.open_files);
    // the same under an event loop, where the threads are the loops
    let mut o = opts(&root, BackendKind::Uring);
    o.threads = 2;
    assert_eq!(run::loop_count(model, &o).unwrap(), 2);
    let r = run::run(model, o).unwrap();
    assert!(r.counters.open_files_peak >= 1 && r.counters.open_files_peak <= need.open_files, "io_uring peak {}", r.counters.open_files_peak);
}

/// DiskANN search at its default size: the budget ends inside the first search thread, the
/// estimate says so, and the fork structure still gives one open file per instance (the
/// search threads share the descriptor their process opened; since the 2026-10-02 trace)
/// and a context per beam slot (2 instances × 32 threads × beam 4).
#[test]
fn a_truncated_walk_scales_by_the_fork_width() {
    let (_, _, model) = leaked_model("diskann_search", config(2, 1, &crate::common::DISKANN_SEARCH));
    let need = limits::estimate(model, &opts(&PathBuf::from("/nonexistent"), BackendKind::Sync)).unwrap();
    assert_eq!(need, Need { open_files: 2, contexts: 2 * 32 * 4, truncated: true, ..Default::default() });
    // host 1 of 2 runs one of the two instances
    let mut o = opts(&PathBuf::from("/nonexistent"), BackendKind::Sync);
    (o.ranks, o.rank) = (2, 1);
    assert_eq!(limits::estimate(model, &o).unwrap().open_files, 1);
}

#[test]
fn what_does_not_fit_names_its_limit() {
    let fits = Limits { fds_needed: 100, nofile_soft: 1024, nofile_hard: 1024, threads_needed: 10, nproc_soft: u64::MAX, nproc_hard: u64::MAX, threads_max: Some(1000), maps_needed: 50, max_map_count: Some(65530), ..Default::default() };
    assert!(fits.problems().is_empty(), "{:?}", fits.problems());
    let l = Limits { fds_needed: 16_100, threads_needed: 16_010, maps_needed: 70_000, ..fits.clone() };
    let p = l.problems();
    assert!(p.iter().any(|s| s.contains("RLIMIT_NOFILE is 1024")), "{p:?}");
    assert!(p.iter().any(|s| s.contains("kernel.threads-max is 1000")), "{p:?}");
    assert!(p.iter().any(|s| s.contains("vm.max_map_count is 65530")), "{p:?}");
    // timeline lanes' buffers against memory, and a line of their own
    let l = Limits { need: Need { lane_buffers: 16 << 30, ..Default::default() }, memory: Some(8 << 30), ..fits.clone() };
    assert!(l.problems().iter().any(|s| s.contains("16.00 GiB of buffers") && s.contains("8.00 GiB of memory available")), "{:?}", l.problems());
    assert_eq!(l.lines().len(), 3);
    // the part buffers of objects written at once, alone and beside the lanes'
    let l = Limits { need: Need { object_parts: 13 << 30, ..Default::default() }, memory: Some(8 << 30), ..fits.clone() };
    assert!(l.problems().iter().any(|s| s.contains("13.00 GiB of part buffers") && s.contains("8.00 GiB of memory available: lower `--object-part-mib`")), "{:?}", l.problems());
    assert_eq!(l.lines().len(), 3);
    let l = Limits { need: Need { object_parts: 5 << 30, lane_buffers: 5 << 30, ..Default::default() }, memory: Some(8 << 30), ..fits.clone() };
    assert!(l.problems().iter().any(|s| s.contains("5.00 GiB of part buffers") && s.contains("(and 5.00 GiB for timeline lanes)")), "{:?}", l.problems());
}

/// A timeline's lanes are what the estimate counts: under a backend that gives each live lane a
/// thread, the most of them planned at once with the lead a thread is taken ahead (RC2 review:
/// the walk took a timeline for one context, so the line before the gate said 5 threads where
/// the run used 1,041), and their buffers, of the kinds of op the timeline has: a lane of a
/// timeline that neither reads nor writes holds none (16 MiB a lane, which ended a run of many
/// short lanes in the kernel's OOM killer). 48 lanes, one each 10 ms, each living 100 ms.
#[test]
fn a_timelines_lanes_and_their_buffers_are_estimated() {
    let body = |op: &str| format!(r#"[{{"timeline":{{"name":"tl","body":[{{"parallel":{{"index":"s","width":48,"body":[
        {{"compute":{{"ns":{{"mul":[{{"index":"s"}},10000000]}}}}}},{op},{{"compute":{{"ns":100000000}}}},{op}]}}}}]}}}}]"#);
    let file = r#"{"file":{"dataset":"d","id":0}}"#;
    let doc = |op: &str| format!(r#"{{"ast":"0.36","name":"lanes","datasets":{{"d":{{"pattern":"d/f{{id}}","layout":"whole","access":"indexed","count":1,"size":{{"const":4096}},"seed":7}}}},"actors":{{"gpu":{{"count":1,"body":{}}}}}}}"#, body(op));
    let dir = tmpdir("lanes");
    let stat = dir.join("stat.ast.json");
    std::fs::write(&stat, doc(&format!(r#"{{"stat":{{"file":{file}}}}}"#))).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let go = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let root = dir.join("root");
    let r = go(&["datagen", stat.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let res = common::results("limits", "lanes");
    let r = go(&["run", stat.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", "sync", "--buffer-mib", "8", "--results", res.prefix().to_str().unwrap()]);
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
    // the lead is 250 ms: the lanes due within it, those living, and the actor's own thread
    let need = doc["limits"]["checked"]["need"].clone();
    let est = need["contexts"].as_u64().unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&r.stderr)));
    assert_eq!(est, 36 + 1, "lanes whose first op is planned in [t, t + 250 ms] or that end no earlier than t: {need}");
    let used = doc["result"]["threads"].as_u64().unwrap();
    // a lane gives its thread back when it ends, and a late host's lanes live longer: at least
    // the lanes due in the lead before anything has ended
    assert!((26..=48 + 1).contains(&used), "{used} threads, {est} estimated");
    assert_eq!(need["lane_buffers"], 0, "{need}");
    // 26 threads of 2 × 8 MiB at the least, were they allocated
    let rss = doc["result"]["counters"]["maxrss_bytes"].as_u64().unwrap_or_else(|| panic!("{}", doc["result"]["counters"]));
    assert!(rss < 26 * 8 << 20, "{rss} bytes resident: a lane that neither reads nor writes holds buffers");
}

/// One call moves at most `MAX_RW_COUNT` (2 GiB less a page), so a read or write of more can never
/// be whole: refused before the run, naming the op, whatever `--ignore-limits` says (2026-12-29,
/// RC3: it ran, and the short write was called a quota). A read under `mmap` is no such call.
/// Nothing is issued here.
#[test]
fn an_op_over_what_one_call_moves_is_refused_before_the_run() {
    let doc = |op: &str, flags: &str, len: i64| format!(r#"{{"ast": "0.36", "name": "big",
        "datasets": {{"d": {{"pattern": "d/f{{id:04}}", "layout": "whole", "access": "indexed", "count": 1, "size": {{"const": 4294967296}}, "seed": 7}}}},
        "namespaces": {{"n": {{"pattern": "n/{{k}}", "fields": {{"k": "int"}}, "size": 4294967296, "seed": 1}}}},
        "actors": {{"gpu": {{"body": [{{"let": {{"name": "f", "value": {file}}}}}, {{"open": {{"file": {{"ref": "f"}}, "flags": [{flags}]}}}},
            {{"{op}": {{"file": {{"ref": "f"}}, "len": {len}}}}}, {{"close": {{"file": {{"ref": "f"}}}}}}]}}}}}}"#,
        file = if op == "read" { r#"{"file": {"dataset": "d", "id": 0}}"# } else { r#"{"object": {"namespace": "n", "fields": {"k": 1}}}"# });
    let most = (i32::MAX as i64) & !4095;
    let root = PathBuf::from("/nonexistent");
    for (op, flags) in [("write", r#""WRONLY","CREAT""#), ("read", r#""RDONLY""#)] {
        for (len, backend, fits) in [(most, BackendKind::Sync, true), (most + 1, BackendKind::Sync, false), (3 << 30, BackendKind::Uring, false), (3 << 30, BackendKind::Mmap, op == "read")] {
            let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc(op, flags, len)).unwrap()));
            let cfg: &'static Config = Box::leak(Box::new(config(1, 0, &[])));
            let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
            let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
            match limits::check(model, &opts(&root, backend), 0, true) {
                Ok(_) => assert!(fits, "{op} of {len} under {backend:?} was let through"),
                Err(e) => {
                    let e = format!("{e:#}");
                    assert!(!fits && e.contains(&format!("a {op} of {len} bytes")) && e.contains("at most 2147479552 bytes"), "{op} of {len} under {backend:?}: {e}");
                }
            }
        }
    }
}

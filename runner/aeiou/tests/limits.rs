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
    assert_eq!(need, Need { open_files: 3 * 3, contexts: 3 * (1 + 3), thread_buffers: 3 * 3 << 20, truncated: false, ..Default::default() });
    let l = limits::check(model, &o, 0, false).unwrap();
    assert!(l.fds_needed > need.open_files && l.nofile_soft == l.nofile_hard, "{l:?}");
    assert_eq!(l.lines().len(), 3);

    let r = run::run(model, o).unwrap();
    assert!(r.counters.open_files_peak >= 1 && r.counters.open_files_peak <= need.open_files, "peak {} of {}", r.counters.open_files_peak, need.open_files);
    // the same under an event loop, where the threads are the loops
    let mut o = opts(&root, BackendKind::Uring);
    o.threads = 2;
    assert_eq!(run::loop_count(model, &o).unwrap(), 2);
    let r = run::run(model, o).unwrap();
    assert!(r.counters.open_files_peak >= 1 && r.counters.open_files_peak <= need.open_files, "io_uring peak {}", r.counters.open_files_peak);
}

/// A loader declared again in each iteration of a loop replaces the last one, whose workers have
/// ended (RC5: each iteration's were added to the need, so 50 epochs of 3 workers counted 150).
#[test]
fn a_loader_in_a_loop_is_counted_once() {
    let doc = r#"{"ast": "0.36", "name": "epochs", "datasets": {"d": {"pattern": "d/{id}", "layout": "whole", "access": "indexed", "count": 1, "size": {"const": 4096}, "seed": 7}},
        "actors": {"gpu": {"body": [{"loop": {"index": "e", "to": 50, "body": [
            {"loader": {"name": "q", "index": "b", "workers": 3, "prefetch": 1, "batches": 6, "body": [
                {"let": {"name": "f", "value": {"file": {"dataset": "d", "id": 0}}}}, {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
                {"read": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]}},
            {"loop": {"index": "s", "to": 6, "body": [{"take": {"channel": "q"}}]}}]}}]}}}"#;
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(doc).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(config(2, 0, &[])));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    let need = limits::estimate(model, &opts(&PathBuf::from("/nonexistent"), BackendKind::Sync)).unwrap();
    assert_eq!((need.open_files, need.contexts), (2 * 3, 2 * (1 + 3)));
}

/// The threads a fork's budget did not reach are counted, not copied (RC5: 65,536 lanes of 65,536
/// each were as many copies, 2.6 GB asked for at once, where the run is refused in a line), and
/// what they hold joins what a wider and a narrower fork before them held, place by place.
#[test]
fn a_fork_too_wide_to_walk_is_estimated_in_little_memory() {
    use serde_json::{json, Value};
    let object = |k: i64| json!({"object": {"namespace": "o", "fields": {"k": k}}});
    let fork = |index: &str, width: i64, body: Value| json!({"parallel": {"index": index, "width": width, "body": body}});
    let write = |k: i64, len: i64| json!([{"open": {"file": object(k), "flags": ["RDWR", "CREAT"]}}, {"write": {"file": object(k), "len": len, "offset": 0}}, {"close": {"file": object(k)}}]);
    let need = |body: Value| {
        let doc = json!({"ast": "0.36", "name": "wide", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}}, "actors": {"a": {"body": body}}}).to_string();
        let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc).unwrap()));
        let cfg: &'static Config = Box::leak(Box::new(config(1, 0, &[])));
        let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
        let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
        limits::estimate(model, &RunOpts { buffer_bytes: 1 << 20, ..opts(&PathBuf::from("/nonexistent"), BackendKind::Sync) }).unwrap()
    };
    let peak = || std::fs::read_to_string("/proc/self/status").unwrap().lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap().trim().trim_end_matches(" kB").parse::<u64>().unwrap();
    let before = peak();
    // 4,096 lanes of 4,096 each, every one a write of a MiB; two forks of all walked before them
    let n = need(json!([fork("p", 5, write(1, 3 << 20)), fork("q", 9, write(2, 4096)), fork("r", 4096, json!([fork("s", 4096, write(3, 4096))]))]));
    assert!(n.truncated);
    assert_eq!(n.thread_buffers, (4096 * 4096 + 5 * 2) << 20, "{n:?}");
    assert!(peak() - before < 200 << 10, "{} KiB more", peak() - before);
}

/// Every thread's buffer rings are estimated as the run holds them (RC5: a `parallel` of 400 took
/// 6.3 GiB, and neither a line nor the check knew of it): here one fork of 24 threads, whose pool
/// a later one of 9 uses again, two of whose threads fork in turn, and 6 threads that only stat.
/// What does not fit is refused, to the byte; and where only the first of many instances writes,
/// it is counted once.
#[test]
fn the_threads_buffers_are_estimated_as_they_are_held() {
    use serde_json::{json, Value};
    let dir = tmpdir("rings");
    let object = |k: Value| json!({"object": {"namespace": "o", "fields": {"k": k}}});
    let fork = |index: &str, width: Value, body: Value| json!({"parallel": {"index": index, "width": width, "body": body}});
    let io = |k: Value, len: i64| vec![json!({"let": {"name": "f", "value": object(k)}}), json!({"open": {"file": {"ref": "f"}, "flags": ["RDWR", "CREAT"]}}),
        json!({"write": {"file": {"ref": "f"}, "len": len, "offset": 0}}), json!({"read": {"file": {"ref": "f"}, "len": len, "offset": 0}}), json!({"close": {"file": {"ref": "f"}}})];
    let doc = |body: Vec<Value>| json!({"ast": "0.36", "name": "rings", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}}, "actors": {"a": {"body": body}}}).to_string();
    let wide = io(json!({"index": "p"}), 4096);
    let mut deep = io(json!({"add": [100, {"index": "q"}]}), 3 << 20);
    deep[0]["let"]["name"] = json!("g");
    for op in deep.iter_mut().skip(1) {
        let op = op.as_object_mut().unwrap().values_mut().next().unwrap();
        op["file"] = json!({"ref": "g"});
    }
    deep.push(fork("r", json!({"cond": {"if": {"lt": [{"index": "q"}, 2]}, "then": 3, "else": 0}}), json!([{"let": {"name": "h", "value": object(json!({"add": [{"add": [200, {"index": "q"}]}, {"mul": [10, {"index": "r"}]}]}))}},
        {"open": {"file": {"ref": "h"}, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": {"ref": "h"}, "len": 10}}, {"close": {"file": {"ref": "h"}}}])));
    let stats = fork("s", json!(6), json!([{"stat": {"file": object(json!(0))}}]));
    let ast = dir.join("rings.ast.json");
    std::fs::write(&ast, doc(vec![fork("p", json!(24), json!(wide)), fork("q", json!(9), json!(deep)), stats])).unwrap();
    let res = common::results("limits", "rings");
    let r = std::process::Command::new(AEIOU).args(["run", ast.to_str().unwrap(), "--replicas", "1", "--posix", "sync", "--no-drop-caches", "--buffer-mib", "2", "--root"]).arg(dir.join("root"))
        .args(["--results", res.prefix().to_str().unwrap()]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let report = res.json();
    let mib = 1u64 << 20;
    // 24 threads of two rings, 9 of them grown to 3 MiB, and the four more that write under two
    let need = report["limits"]["checked"]["need"]["thread_buffers"].as_u64().unwrap();
    assert_eq!(need, 15 * 4 * mib + 9 * 6 * mib + 4 * 2 * mib, "{}", report["limits"]["checked"]["need"]);
    let rss = report["result"]["counters"]["maxrss_bytes"].as_u64().unwrap();
    assert!(rss > need && rss < need + 100 * mib, "{} MiB resident, {} estimated", rss / mib, need / mib);
    let has = |memory: u64| Limits { need: Need { thread_buffers: need, ..Default::default() }, memory: Some(memory), nofile_soft: 1, nproc_soft: u64::MAX, ..Default::default() }.problems();
    assert!(has(need).is_empty(), "{:?}", has(need));
    assert!(has(need - 1)[0].contains("122.00 MiB of buffers needed for the run's threads, a ring each for its reads and for its writes") && has(need - 1)[0].contains("lower `--buffer-mib`"), "{:?}", has(need - 1));

    // 4,096 instances, the first alone writing a 2 GiB block: no 8 TiB
    let most = (i32::MAX as i64) & !4095;
    let first = json!({"cond": {"if": {"eq": [{"actor": "id"}, 0]}, "then": io(json!(0), most)}});
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc(vec![first])).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(config(4096, 0, &[])));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    let need = |b: BackendKind| limits::estimate(model, &opts(&PathBuf::from("/nonexistent"), b)).unwrap().thread_buffers;
    assert_eq!((need(BackendKind::Sync), need(BackendKind::Uring)), (2 * most as u64, 0));
}

/// DiskANN search at its default size: the budget ends inside the first search thread, the
/// estimate says so, and the fork structure still gives one open file per instance (the
/// search threads share the descriptor their process opened; since the 2026-10-02 trace)
/// and a context per beam slot (2 instances × 32 threads × beam 4).
#[test]
fn a_truncated_walk_scales_by_the_fork_width() {
    let (_, _, model) = leaked_model("diskann_search", config(2, 1, &crate::common::DISKANN_SEARCH));
    let need = limits::estimate(model, &opts(&PathBuf::from("/nonexistent"), BackendKind::Sync)).unwrap();
    assert_eq!(need, Need { open_files: 2, contexts: 2 * 32 * 4, thread_buffers: 2 * (0x7fff_f000 + (31 * 4 + 3 << 20)), truncated: true, ..Default::default() });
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
    // an event loop's run is told of `--threads`, not of the backend it has (RC5)
    let of = |event_loop: bool| Limits { threads_needed: 16_010, event_loop, ..fits.clone() }.problems().join("\n");
    assert!(of(false).contains("use an event-loop backend") && !of(false).contains("--threads"), "{}", of(false));
    assert!(of(true).contains("lower `--threads`") && !of(true).contains("event-loop"), "{}", of(true));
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

const AEIOU: &str = env!("CARGO_BIN_EXE_aeiou");

/// The tasks of this user, which `RLIMIT_NPROC` counts.
fn tasks_of_user() -> u64 {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: no arguments, no side effects
    let me = unsafe { libc::geteuid() };
    let of = |e: std::fs::DirEntry| e.metadata().ok().filter(|m| m.uid() == me).and_then(|_| std::fs::read_dir(e.path().join("task")).ok()).map_or(0, |d| d.count() as u64);
    std::fs::read_dir("/proc").unwrap().flatten().filter(|e| e.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit())).map(of).sum()
}

/// `BIN ARGS`, what it says in `said`, the kernel refusing this user a task past `room`
/// more than there are now.
fn start_with_room(room: u64, bin: &str, args: &[&str], said: &std::path::Path) -> std::process::Child {
    use std::os::unix::process::CommandExt;
    let out = std::fs::File::create(said).unwrap();
    let mut c = std::process::Command::new(bin);
    c.args(args).env("AEIOU_DROP_CACHES", "false").stdout(out.try_clone().unwrap()).stderr(out);
    let mut had = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `had` outlives the call
    assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NPROC, &mut had) }, 0);
    let n = (tasks_of_user() + room).min(had.rlim_max);
    // SAFETY: setrlimit alone between fork and exec
    unsafe {
        c.pre_exec(move || {
            let l = libc::rlimit { rlim_cur: n, rlim_max: n };
            if libc::setrlimit(libc::RLIMIT_NPROC, &l) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })
    };
    c.spawn().unwrap()
}

/// Its exit code, `None` when it still ran after 20 s (it is killed), and what it said.
fn ended(mut child: std::process::Child, said: &std::path::Path) -> (Option<i32>, String) {
    let t = std::time::Instant::now();
    let code = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s.code();
        }
        if t.elapsed() > std::time::Duration::from_secs(20) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    (code, std::fs::read_to_string(said).unwrap())
}

/// A dry run walks on the threads it is given, and sums the drawn sizes of a dataset the same way
/// (RC5: refused one of a thread a core, it ended with no projection).
#[test]
fn a_dry_run_that_can_start_no_thread_projects_all_the_same() {
    let dir = tmpdir("projected");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "t", "datasets": {"d": {"pattern": "d/{id}", "count": 3000, "seed": 1, "size": {"uniform": {"lo": 1, "hi": 999}}, "access": "indexed", "layout": "whole"}},
        "actors": {"a": {"body": [{"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}]}}}"#).unwrap();
    let projected = |limit: &str| {
        let o = std::process::Command::new("bash").args(["-c", &format!("{limit} exec \"$@\""), "sh", AEIOU, "dry-run", ast.to_str().unwrap(), "--replicas", "1", "--threads", "4"]).env_remove("AEIOU_CONFIG").output().unwrap();
        let text = String::from_utf8_lossy(&o.stdout).into_owned();
        assert!(o.status.success(), "{limit}: {}", String::from_utf8_lossy(&o.stderr));
        text.lines().find(|l| l.starts_with("dataset d: ")).unwrap().to_string()
    };
    assert_eq!(projected("ulimit -u 1;"), projected(""));
}

/// A thread the kernel refuses is the run's error, which names the limits, wherever the run
/// starts one, and the threads already started end with it (RC4: a panic, and where the others
/// waited for what the missing one was to do, a barrier or an open, a run that never ended).
#[test]
fn a_thread_the_kernel_refuses_ends_the_run_and_names_the_limit() {
    use sha2::Digest;
    // SAFETY: no arguments, no side effects
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("RLIMIT_NPROC does not bind root: nothing to refuse");
        return;
    }
    let dir = tmpdir("refused");
    let object = |t: &str, i: serde_json::Value| serde_json::json!({"object": {"namespace": "o", "fields": {"t": t, "g": {"actor": "id"}, "i": i}}});
    let wr = |name: &str, o: serde_json::Value| {
        let f = serde_json::json!({"ref": name});
        vec![serde_json::json!({"let": {"name": name, "value": o}}), serde_json::json!({"open": {"file": f, "flags": ["CREAT", "WRONLY", "TRUNC"]}}), serde_json::json!({"write": {"file": f, "len": 4096}}), serde_json::json!({"close": {"file": f}})]
    };
    let doc = |name: &str, count: i64, body: Vec<serde_json::Value>| {
        let p = dir.join(format!("{name}.json"));
        let ns = serde_json::json!({"o": {"pattern": "o/{t}_{g}_{i}", "fields": {"t": "str", "g": "int", "i": "int"}, "size": 4096, "seed": 1}});
        std::fs::write(&p, serde_json::json!({"ast": "0.36", "name": name, "namespaces": ns, "actors": {"a": {"count": count, "body": body}}}).to_string()).unwrap();
        p.display().to_string()
    };
    // actors that wait for one another
    let mut body = wr("f", object("b", 0.into()));
    body.push(serde_json::json!({"compute": {"ns": 20000000}}));
    body.push(serde_json::json!({"barrier": {"scope": "s"}}));
    let barrier = doc("barrier", 24, body);
    // a loader's workers and a fork's sub-actors
    let mut body = vec![serde_json::json!({"loader": {"name": "q", "index": "b", "workers": 12, "prefetch": 1, "batches": 12, "body": wr("f", object("l", serde_json::json!({"index": "b"})))}}), serde_json::json!({"parallel": {"index": "p", "width": 12, "body": wr("h", object("p", serde_json::json!({"index": "p"})))}})];
    body.push(serde_json::json!({"loop": {"index": "s", "to": 12, "body": [{"take": {"channel": "q"}}]}}));
    let forks = doc("forks", 2, body);
    // a lane that waits for the open a wide `submit` comes before
    let reads: Vec<_> = (0..32).map(|i| serde_json::json!({"op": "read", "fd": 0, "offset": i * 512, "len": 512, "ret": 512})).collect();
    let lines = [
        serde_json::json!({"aeiou_trace": 1, "lanes": 2, "lines": 6, "opens": 2}),
        serde_json::json!({"lane": 0, "t": 0, "dur": 1, "op": "open", "fd": 0, "path": "a", "flags": ["RDONLY"]}),
        serde_json::json!({"lane": 0, "t": 2, "dur": 1, "op": "submit", "ops": reads}),
        serde_json::json!({"lane": 0, "t": 4, "dur": 1, "op": "open", "fd": 1, "path": "b", "flags": ["RDONLY"]}),
        serde_json::json!({"lane": 1, "t": 6, "dur": 1, "op": "read", "fd": 1, "offset": 0, "len": 512, "ret": 512}),
        serde_json::json!({"lane": 1, "t": 8, "dur": 1, "op": "close", "fd": 1}),
        serde_json::json!({"lane": 0, "t": 10, "dur": 1, "op": "close", "fd": 0}),
    ];
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(dir.join("t.jsonl"), &text).unwrap();
    let sha: String = sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let trace = doc("trace", 1, vec![serde_json::json!({"trace": {"file": "t.jsonl", "sha256": sha}})]);
    // members of one `submit` that wait for one another: writes of one path, in the file's order
    let writes: Vec<_> = (0..32).map(|i| serde_json::json!({"op": "write", "fd": 0, "offset": i * 512, "len": 512, "ret": 512})).collect();
    let lines = [
        serde_json::json!({"aeiou_trace": 1, "lanes": 1, "creates": ["g"]}),
        serde_json::json!({"lane": 0, "op": "open", "fd": 0, "path": "g", "flags": ["WRONLY", "CREAT"]}),
        serde_json::json!({"lane": 0, "op": "submit", "ops": writes}),
        serde_json::json!({"lane": 0, "op": "close", "fd": 0}),
    ];
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(dir.join("g.jsonl"), &text).unwrap();
    let sha: String = sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let group = doc("group", 1, vec![serde_json::json!({"trace": {"file": "g.jsonl", "sha256": sha}})]);
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a"), vec![0u8; 16384]).unwrap();
    std::fs::write(root.join("b"), vec![0u8; 512]).unwrap();
    let root = root.display().to_string();
    let mut wrong = Vec::new();
    let line = |said: &str| said.lines().filter(|l| l.starts_with("aeiou run:") || l.contains("panicked")).collect::<Vec<_>>().join(" / ");
    let said = dir.join("said");
    for (name, doc, posix) in [("libaio", &barrier, "libaio"), ("io_uring", &barrier, "io_uring"), ("actors", &barrier, "sync"), ("forks", &forks, "sync"), ("trace", &trace, "sync"), ("group", &group, "sync")] {
        let mut args = vec!["run", doc.as_str(), "--replicas", "1", "--root", &root, "--posix", posix, "--cache", "per-open", "--clean-namespaces"];
        if ["libaio", "io_uring"].contains(&name) {
            args.extend(["--threads", "24"]);
        }
        // the user's other tasks come and go: more room each time, and again, until it was
        // refused a thread of its own a few times
        let mut refused = 0;
        for room in (4..44).step_by(3).cycle().take(56) {
            let (code, text) = ended(start_with_room(room, AEIOU, &args, &said), &said);
            let end = line(&text);
            match code {
                None => wrong.push(format!("{name}, room {room}: still running after 20 s: {end}")),
                Some(0) => {}
                Some(1) if end.contains("pids.max") && !end.contains("panicked") => refused += 1,
                c => wrong.push(format!("{name}, room {room}: exit {c:?}: {end}")),
            }
            if refused >= 5 || wrong.len() >= 12 {
                break;
            }
        }
        if refused == 0 {
            wrong.push(format!("{name}: no run was refused a thread and said so"));
        }
    }
    // two hosts, the second refused: the first, whose actors wait for its at a barrier, is told
    let mut refused = 0;
    for room in (4..34).step_by(3).cycle().take(30) {
        let at = format!("127.0.0.1:{}", std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port());
        let args = |rank: &'static str| vec!["run", barrier.as_str(), "--replicas", "2", "--root", &root, "--posix", "sync", "--cache", "per-open", "--clean-namespaces", "--ranks", "2", "--coordinator", &at, "--rank", rank];
        let (s0, s1) = (dir.join("said0"), dir.join("said1"));
        let (p0, p1) = (start_with_room(1 << 20, AEIOU, &args("0"), &s0), start_with_room(room, AEIOU, &args("1"), &s1));
        let mut p0 = p0;
        let (c1, t1) = ended(p1, &s1);
        // one refused before it had connected is not the case here: rank 0 waits for its host
        if !t1.contains("start gate") {
            let _ = p0.kill();
            let _ = p0.wait();
            continue;
        }
        let (c0, t0) = ended(p0, &s0);
        let (e0, e1) = (line(&t0), line(&t1));
        match (c0, c1) {
            (Some(0), Some(0)) => {}
            (Some(1), Some(1)) if e0.contains("pids.max") && e0.contains("rank 1") && e1.contains("pids.max") && !e1.contains("panicked") => refused += 1,
            c => wrong.push(format!("two hosts, room {room}: exits {c:?}: {e0} | {e1}")),
        }
        if refused >= 3 || wrong.len() >= 12 {
            break;
        }
    }
    if refused == 0 {
        wrong.push("two hosts: the second was not refused a thread and said so".to_string());
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A `submit` of a trace starts a thread a member under a blocking backend: the threads line and
/// the check before the gate hold each lane's widest (RC4: "threads ~6" of a run of 600).
#[test]
fn the_estimate_holds_a_trace_s_submit_members() {
    use sha2::Digest;
    let dir = tmpdir("submit");
    let group = |n: i64| serde_json::json!((0..n).map(|i| serde_json::json!({"op": "read", "fd": 0, "offset": i * 512, "len": 512, "ret": 512})).collect::<Vec<_>>());
    let lines = [
        serde_json::json!({"aeiou_trace": 1, "lanes": 2, "lines": 5, "opens": 1}),
        serde_json::json!({"lane": 0, "t": 0, "dur": 1, "op": "open", "fd": 0, "path": "a", "flags": ["RDONLY"]}),
        serde_json::json!({"lane": 0, "t": 2, "dur": 1, "op": "submit", "ops": group(40)}),
        serde_json::json!({"lane": 0, "t": 4, "dur": 1, "op": "submit", "ops": group(7)}),
        serde_json::json!({"lane": 1, "t": 4, "dur": 1, "op": "submit", "ops": group(20)}),
        serde_json::json!({"lane": 0, "t": 6, "dur": 1, "op": "close", "fd": 0}),
    ];
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(dir.join("t.jsonl"), &text).unwrap();
    let sha: String = sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, serde_json::json!({"ast": "0.36", "name": "t", "actors": {"a": {"count": 1, "body": [{"trace": {"file": "t.jsonl", "sha256": sha}}]}}}).to_string()).unwrap();
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load(&ast).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(config(1, 0, &[])));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static mut Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    model.traces = loaded.traces.clone();
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a"), vec![0u8; 40 * 512]).unwrap();
    // the actor, its two lanes, and each lane's widest group
    assert_eq!(limits::estimate(model, &opts(&root, BackendKind::Sync)).unwrap().contexts, 1 + 2 + 40 + 20);
    let r = run::run(model, opts(&root, BackendKind::Sync)).unwrap();
    assert_eq!(r.stats.threads, 1 + 2 + 40 + 7 + 20, "every thread started");
    assert!(r.threads_peak > 1 + 2, "a member beside the actor and the lanes: {}", r.threads_peak);
}

/// A trace's lanes run beside one another at the pace the storage gives, so its open files are
/// each lane's most, summed (RC5: a trace whose lanes had each opened its file after the one
/// before had closed was "open files ~1", and its replay ended in EMFILE part-way).
#[test]
fn a_trace_s_open_files_are_every_lane_s_most() {
    use sha2::Digest;
    let dir = tmpdir("lane-files");
    let (open, close) = (|l: i64, fd: i64| serde_json::json!({"lane": l, "op": "open", "fd": fd, "path": "a", "flags": ["RDONLY"]}), |l: i64, fd: i64| serde_json::json!({"lane": l, "op": "close", "fd": fd}));
    let peak = |name: &str, lanes: i64, lines: Vec<serde_json::Value>| {
        let head = serde_json::json!({"aeiou_trace": 1, "lanes": lanes});
        let text: String = [vec![head], lines].concat().iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(dir.join(name), &text).unwrap();
        let sha: String = sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        let ast = dir.join(format!("{name}.ast.json"));
        std::fs::write(&ast, serde_json::json!({"ast": "0.36", "name": "t", "actors": {"a": {"count": 1, "body": [{"trace": {"file": name, "sha256": sha}}]}}}).to_string()).unwrap();
        aeiou::load(&ast).unwrap().traces[name].peak_open
    };
    // eight lanes, one after another in the file, two files each in turn
    assert_eq!(peak("turns", 8, (0..8).flat_map(|l| [open(l, 2 * l), close(l, 2 * l), open(l, 2 * l + 1), close(l, 2 * l + 1)]).collect()), 8);
    // opened by one lane and closed by the other, whenever that comes to it
    assert_eq!(peak("handed", 2, (0..5).flat_map(|k| [open(0, k), close(1, k)]).collect()), 5);
}

/// What `cmd` does at each room from none to `rooms`: an exit it may have, and never a panic nor
/// a wait (RC4). The rooms at which it was refused a thread and said so.
fn refusals(what: &str, rooms: u64, bin: &str, args: &[&str], may: impl Fn(i32, &str) -> bool) -> usize {
    let dir = tmpdir("rooms");
    let said = dir.join("said");
    let (mut wrong, mut refused) = (Vec::new(), 0);
    for room in 0..rooms {
        let (code, text) = ended(start_with_room(room, bin, args, &said), &said);
        // tokio's own words, where another process takes the slot the engine had just had: the
        // run's error is the limit all the same
        let tokios = text.contains("OS can't spawn worker thread") && text.matches("panicked").count() == 1;
        let last: Vec<&str> = text.lines().filter(|l| l.contains("panicked") || l.contains("can't spawn") || l.contains(": ")).collect();
        let last = last[last.len().saturating_sub(2)..].join(" / ");
        match code {
            Some(1) if text.contains("pids.max") && (tokios || !text.contains("panicked")) => refused += 1,
            Some(c) if may(c, &text) && !text.contains("panicked") => {}
            c => wrong.push(format!("{what}, room {room}: {c:?}: {last}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    refused
}

/// `refusals`, again while none is refused, 30 times at most: another test's task that ends between
/// the count of this user's tasks and the thread asked for leaves room for it (2027-01-02, in CI).
/// Root is never refused.
fn refused_once(what: &str, rooms: u64, bin: &str, args: &[&str], may: impl Fn(i32, &str) -> bool) {
    // SAFETY: no arguments, no side effects
    let root = unsafe { libc::geteuid() } == 0;
    assert!((0..30).any(|_| refusals(what, rooms, bin, args, &may) > 0 || root), "never refused");
}

/// A dry run walks on the threads it gets, its own at the least.
#[test]
fn a_dry_run_goes_on_with_the_threads_it_gets() {
    let dir = tmpdir("dryroom");
    let doc = dir.join("d.json");
    std::fs::write(&doc, r#"{"ast": "0.36", "name": "d", "actors": {"a": {"count": 8, "body": [{"compute": {"ns": 1}}]}}}"#).unwrap();
    refusals("dry-run", 6, AEIOU, &["dry-run", doc.to_str().unwrap(), "--replicas", "1"], |c, t| c == 0 && t.contains("dry-run took"));
}

/// A digest reads an strace's metrics beside its export, on a thread of their own.
#[test]
fn a_digest_refused_a_thread_names_the_limit() {
    let dir = tmpdir("exproom");
    let trace = dir.join("t.strace");
    std::fs::write(&trace, "1 1700000000.000001 openat(AT_FDCWD, \"/d/f\", O_RDONLY) = 3 <0.000010>\n1 1700000000.000100 read(3, \"\"..., 512) = 512 <0.000010>\n1 1700000000.000200 close(3) = 0 <0.000010>\n").unwrap();
    refused_once("digest", 3, env!("CARGO_BIN_EXE_aeiou-trace"), &["digest", trace.to_str().unwrap(), "--root", "/d"], |c, _| c == 0);
}

/// The object engine's threads: its workers, and one for what blocks (a name's lookup), which
/// tokio waits for without end where the kernel refuses it, or panics (RC4). The server here
/// refuses every request, so a run with all its threads ends too.
#[cfg(feature = "object")]
#[test]
fn an_object_engine_refused_a_thread_names_the_limit() {
    use std::io::{Read, Write};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    // by name, so that it is looked up
    std::env::set_var("AWS_ENDPOINT_URL", format!("http://localhost:{}", l.local_addr().unwrap().port()));
    for (k, v) in [("AWS_ACCESS_KEY_ID", "k"), ("AWS_SECRET_ACCESS_KEY", "s"), ("AWS_REGION", "us-east-1"), ("AWS_ALLOW_HTTP", "true")] {
        std::env::set_var(k, v);
    }
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let mut c = c;
            let _ = c.read(&mut [0u8; 65536]);
            let _ = c.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    });
    let dir = tmpdir("s3room");
    let doc = dir.join("d.json");
    std::fs::write(&doc, r#"{"ast": "0.36", "name": "d", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": 4096, "seed": 1, "protocol": "s3"}},
        "actors": {"a": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
        {"open": {"file": {"ref": "f"}, "flags": ["CREAT", "WRONLY", "TRUNC"]}}, {"write": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]}}}"#).unwrap();
    refused_once("run", 14, AEIOU, &["run", doc.to_str().unwrap(), "--replicas", "1", "--root", dir.to_str().unwrap(), "--endpoint", "o=s3://b/p", "--object-threads", "4", "--ignore-limits"], |c, t| c == 1 && t.contains("s3://b/p"));
}

/// A read that asks 2 GiB of a 625 KiB file, as DiskANN's do, takes the memory of what it returns
/// under every backend and is counted so (RC6: 2 GiB, all faulted in), its plan the same (under
/// `O_DIRECT` the whole buffer, here 32 MiB: the kernel takes every page of it in the call); and one
/// whose file has grown past the plan reads on into its own buffer and is refused as ever.
#[test]
fn a_read_that_asks_far_past_its_file_takes_what_it_returns() {
    use serde_json::json;
    let dir = tmpdir("asks");
    let f = json!({"file": {"dataset": "d", "id": {"mod": [{"index": "i"}, 2]}}});
    let ast = dir.join("asks.ast.json");
    let most = (i32::MAX as i64) & !4095;
    std::fs::write(&ast, json!({"ast": "0.36", "name": "asks", "params": {"ask": {"default": most}},
        "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 2, "size": {"const": 640_000}, "seed": 7}},
        "actors": {"a": {"count": 2, "body": [{"loop": {"index": "i", "to": 6, "body": [{"open": {"file": f, "flags": ["RDONLY"]}},
            {"read": {"file": f, "len": {"param": "ask"}, "offset": 0}}, {"read": {"file": f, "len": 5000, "offset": 100}}, {"read": {"file": f, "len": 1 << 20, "offset": 636_000}}, {"close": {"file": f}}]}}]}}}).to_string()).unwrap();
    let root = dir.join("root");
    let go = |args: &[&str]| std::process::Command::new(AEIOU).arg(args[0]).arg(&ast).args(&args[1..]).arg("--root").arg(&root).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(go(&["datagen"]).status.success());
    let mut prints = std::collections::BTreeSet::new();
    let kinds: [&[&str]; 9] = [&["sync"], &["sync", "--cache", "direct"], &["posix-aio"], &["libaio"], &["libaio", "--cache", "direct"], &["io_uring"], &["io_uring", "--cache", "direct"], &["mmap"], &["mmap", "--mmap-consume", "copy"]];
    let run = |i: usize, kind: &[&str]| {
        let res = common::results("limits", &format!("asks-{i}"));
        let prefix = res.prefix();
        let mut args = vec!["run", "--replicas", "1", "--no-drop-caches", "--buffer-mib", "1", "--results", prefix.to_str().unwrap(), "--posix"];
        args.extend(kind);
        if kind.contains(&"direct") {
            args.extend(["--param", "ask=33554432"]);
        }
        let o = go(&args);
        (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string(), res.json())
    };
    for (i, kind) in kinds.iter().enumerate() {
        let (ok, err, j) = run(i, kind);
        assert!(ok, "{kind:?}: {err}");
        let rss = j["result"]["counters"]["maxrss_bytes"].as_u64().unwrap() >> 20;
        let direct = kind.contains(&"direct");
        assert!(rss < 200, "{kind:?}: {rss} MiB resident");
        let rings = if kind[0] == "mmap" && kind.len() == 1 || kind[0].starts_with("io_") || kind[0] == "libaio" { 0 } else if direct { 64 << 20 } else { 2 << 20 };
        assert_eq!(j["limits"]["checked"]["need"]["thread_buffers"], rings, "{kind:?}");
        prints.insert((direct, j["result"]["fingerprint"].to_string(), j["result"]["ops"].to_string(), j["result"]["bytes_read"].to_string()));
    }
    assert_eq!(prints.len(), 2, "{prints:?}");
    // past the plan, and past every page faulted in for it
    std::fs::OpenOptions::new().write(true).open(root.join("d/f0")).unwrap().set_len(40 << 20).unwrap();
    for (i, kind) in kinds.iter().enumerate() {
        let (ok, err, _) = run(i + 20, kind);
        assert!(!ok && err.contains("640000"), "{kind:?}: {err}");
    }
}

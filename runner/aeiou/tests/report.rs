//! `aeiou run --results`'s JSON report (`report.rs`, `runner/REFERENCE.md` §12), through the binary: the
//! document of a passing run against its text report, of a failed verdict and of a run that
//! never started, and of two ranks (rank 0 holds the merged report and its own, rank 1 its
//! own with the run's fingerprint).

use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

fn tmpdir(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("report", tag)
}

fn aeiou(sub: &str, ast: &str, params: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.arg(sub).arg(crate::common::workload_ast(ast));
    if ast == "file_per_sample.ast.json" {
        c.args(crate::common::file_per_sample_args());      // its old defaults, required since 2026-10-22
    }
    if ast == "safetensors_load.ast.json" {
        c.args(crate::common::safetensors_args(params));    // its old defaults, required since 2026-10-23
    }
    for p in params {
        c.arg("--param").arg(p);
    }
    c
}

fn out(c: &mut Command) -> (bool, String, String) {
    let o = c.output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

/// Every file below `dir`.
fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() { out.extend(walk(&p)) } else { out.push(p) }
    }
    out
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

const SMALL: [&str; 6] = ["samples=600", "batch=4", "workers=2", "prefetch=2", "steps=12", "walk=true"];

#[test]
fn one_host_report_matches_the_text_and_failures_are_written() {
    let root = tmpdir("one");
    let res = crate::common::results("report", "r1");
    let (ok, _, err) = out(aeiou("datagen", "file_per_sample.ast.json", &SMALL).arg("--root").arg(&root).args(["--replicas", "2"]));
    assert!(ok, "{err}");
    let run = |extra: &[&str]| {
        let mut c = aeiou("run", "file_per_sample.ast.json", &SMALL);
        c.arg("--root").arg(&root).args(["--replicas", "2", "--seed", "7", "--time-scale", "0"]).arg("--results").arg(res.prefix()).args(extra);
        out(&mut c)
    };

    let (ok, text, err) = run(&["--report-takes"]);
    assert!(ok, "{text}\n{err}");
    let d = read(&res.last_report());
    assert_eq!(d["aeiou_report"], 1);
    assert_eq!(d["abstract"]["name"], "file_per_sample");
    assert!(text.contains(&format!("sha256 {}", d["abstract"]["sha256"].as_str().unwrap())));
    assert_eq!((d["seed"].as_u64(), d["gpus"].as_u64(), d["rank"].as_u64(), d["ranks"].as_u64()), (Some(7), Some(2), Some(0), Some(1)));
    assert_eq!(d["params"]["samples"], 600);
    assert_eq!((d["posix"].as_str(), d["cache"].as_str()), (Some("sync"), Some("per-open")));
    assert_eq!(d["datasets"][0]["files"], 600);
    // the host's facts, and the datasets' bytes beside its memory: the bytes on storage
    // (the manifest aside), the inventory's included
    let f = &d["facts"];
    assert!(f["memory"].as_u64().unwrap() > 0 && f["cpus"].as_u64().unwrap() > 0 && f["kernel"].is_string(), "{f}");
    let m = &d["memory"];
    let on_disk: u64 = walk(&root.join("train")).iter().filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with(".aeiou")).map(|p| p.metadata().unwrap().len()).sum();
    assert_eq!((m["hosts"].as_u64(), m["memory"].as_u64(), m["datasets_bytes"].as_u64()), (Some(1), f["memory"].as_u64(), Some(on_disk)), "{m}");
    assert_eq!((m["datasets"][0]["samples"].as_u64(), m["datasets"][0]["files"].as_u64()), (Some(600), Some(600)), "{m}");
    assert!(text.contains("datasets ") && text.contains(" against 1 host(s)' memory "), "{text}");
    // the dry run prints the same projection
    let (ok, dry, err) = out(aeiou("dry-run", "file_per_sample.ast.json", &SMALL).args(["--replicas", "2"]));
    assert!(ok, "{err}");
    let files_bytes = on_disk - m["datasets"][0]["inventory_bytes"].as_u64().unwrap();
    assert!(dry.contains(&format!("dataset train: samples 600  files 600  directories 1  mean file {}  total ", aeiou::dryrun::human_bytes(files_bytes / 600))), "{dry}");
    assert!(text.contains(&format!("id {}", d["datasets"][0]["id"].as_str().unwrap())));
    assert_eq!(d["scope"], "run");
    assert_eq!(d["verdict"]["ok"], true);
    assert_eq!(d["verdict"]["fingerprint_scope"], "run");
    let fp = d["verdict"]["fingerprint"].as_str().unwrap().to_string();
    assert!(text.contains(&format!("fingerprint {fp}")), "{text}");
    assert!(d["finished"].as_f64().unwrap() >= d["started"].as_f64().unwrap());

    let r = &d["result"];
    assert_eq!(r["fingerprint"], fp.as_str());
    let ops = r["ops"].as_u64().unwrap();
    assert!(text.contains(&format!("ops {ops}  read ")), "{text}");
    assert_eq!(r["by_kind"].as_object().unwrap().values().map(|v| v.as_u64().unwrap()).sum::<u64>(), ops);
    assert_eq!(r["bytes_written"], 0);
    assert_eq!(r["templates"]["gpu"], 2);
    // fix 3 of A4: a run keeps no record per created path, and counts no opens by writer host
    for f in ["objects_created", "warm_opens", "input_opens"] {
        assert!(r.get(f).is_none(), "{f}: {r}");
    }
    // a histogram's buckets hold every op of its kind, in increasing bounds, and the
    // quantiles are bucket bounds in order
    for (kind, n) in r["by_kind"].as_object().unwrap() {
        let h = &r["latency"][kind];
        assert_eq!(&h["count"], n, "{kind}");
        let buckets: Vec<(u64, u64)> = h["buckets"].as_array().unwrap().iter().map(|b| (b[0].as_u64().unwrap(), b[1].as_u64().unwrap())).collect();
        assert_eq!(buckets.iter().map(|b| b.1).sum::<u64>(), n.as_u64().unwrap(), "{kind}");
        assert!(buckets.windows(2).all(|w| w[0].0 < w[1].0), "{kind}");
        let q = |k: &str| h[k].as_u64().unwrap();
        assert!(q("p50_ns") <= q("p90_ns") && q("p90_ns") <= q("p99_ns") && q("p99_ns") <= q("p999_ns") && q("p999_ns") <= q("max_ns"), "{kind}");
        assert!(buckets.iter().any(|b| b.0 == q("p99_ns")), "{kind}");
    }
    assert_eq!(r["phases"]["walk"]["ops"], 10);   // 2 instances, 1 directory: stat, open, fstat, readdir, close
    // the takes: 12 per instance, the sums of the instances' records
    let t = &r["take_summary"];
    assert_eq!((t["per_instance"].as_u64(), t["instances"].as_u64(), t["takes"].as_u64()), (Some(12), Some(2), Some(24)));
    assert_eq!(t["steps"].as_array().unwrap().iter().map(|s| s["takes"].as_u64().unwrap()).sum::<u64>(), 24);
    let instances = r["instances"].as_array().unwrap();
    assert_eq!(instances.len(), 2);
    let mut stall = 0;
    for i in instances {
        let recs = i["take_records"].as_array().unwrap();
        assert_eq!(recs.len(), 12);
        assert_eq!(recs.iter().map(|t| t[0].as_u64().unwrap()).sum::<u64>(), i["stall_ns"].as_u64().unwrap());
        stall += i["stall_ns"].as_u64().unwrap();
    }
    assert_eq!(t["stall_ns"].as_u64().unwrap(), stall);

    // without --report-takes the records are left out
    let (ok, _, _) = run(&[]);
    assert!(ok);
    assert!(read(&res.last_report())["result"]["instances"][0].get("take_records").is_none());

    // a failed verdict: the results are there, with the error
    let (ok, _, err) = run(&["--expect-fingerprint", "0000000000001234"]);
    assert!(!ok);
    let d = read(&res.last_report());
    assert_eq!(d["verdict"]["ok"], false);
    assert!(err.contains(d["verdict"]["error"].as_str().unwrap()), "{err}");
    assert_eq!(d["verdict"]["expected_fingerprint"], "0000000000001234");
    assert_eq!(d["verdict"]["fingerprint"], fp.as_str());
    assert_eq!(d["result"]["ops"].as_u64(), Some(ops));

    // a run that never starts replaces the earlier report: identity and error, no result
    let mut c = aeiou("run", "file_per_sample.ast.json", &SMALL);
    let (ok, _, _) = out(c.arg("--root").arg(root.join("nowhere")).args(["--replicas", "2"]).arg("--results").arg(res.prefix()));
    assert!(!ok);
    let d = read(&res.last_report());
    assert_eq!(d["verdict"]["ok"], false);
    assert!(d["verdict"]["error"].as_str().unwrap().contains("aeiou datagen"), "{:?}: {}", res.runs(), d["verdict"]);
    assert_eq!(d["abstract"]["name"], "file_per_sample");
    assert!(d["result"].is_null() && d["scope"].is_null() && d["verdict"]["fingerprint"].is_null());
}

#[test]
fn two_ranks_merged_on_rank_0_and_own_on_rank_1() {
    let root = tmpdir("two");
    let res = crate::common::results("report", "two");
    let params = ["steps=4", "step_time=323000000", "ckpt_every=2", "items=4", "item_bytes=[1048576, 2097152, 1048576, 1048576]", "meta_bytes=65536"];
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut children = Vec::new();
    for rank in 0..2 {
        let mut c = aeiou("run", "dcp_save.ast.json", &params);
        c.arg("--root").arg(&root).args(["--replicas", "2", "--time-scale", "0", "--ranks", "2"]).arg("--rank").arg(rank.to_string());
        c.arg("--coordinator").arg(format!("127.0.0.1:{port}")).arg("--results").arg(res.prefix());
        children.push(c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap());
        if rank == 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    for c in children {
        let o = c.wait_with_output().unwrap();
        assert!(o.status.success(), "{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    }
    let (d0, d1) = (read(&res.report()), read(&res.run().join("rank-1.report.json")));
    assert_eq!((&d0["scope"], &d1["scope"]), (&Value::from("run"), &Value::from("host")));
    assert!(d1.get("this_host").is_none());
    let u = |v: &Value| v.as_u64().unwrap();
    // the merged report is the sum of the two hosts'
    let (run, h0, h1) = (&d0["result"], &d0["this_host"], &d1["result"]);
    assert_eq!(run["ranks"].as_array().unwrap().len(), 2);
    assert_eq!(h1["ranks"][0]["gpus"], serde_json::json!([1, 2]));
    assert_eq!(u(&run["ops"]), u(&h0["ops"]) + u(&h1["ops"]));
    assert_eq!(u(&run["bytes_written"]), u(&h0["bytes_written"]) + u(&h1["bytes_written"]));
    assert_eq!(u(&run["latency"]["write"]["count"]), u(&h0["latency"]["write"]["count"]) + u(&h1["latency"]["write"]["count"]));
    // fix 3 of A4: a run keeps no record per created path, and counts no opens by writer host
    for f in ["objects_created", "warm_opens", "input_opens"] {
        assert!(run.get(f).is_none(), "{f}: {run}");
    }
    assert_eq!(run["instances"].as_array().unwrap().len(), 2);
    assert_eq!(run["cold"].as_array().unwrap().len(), 2);
    let sum = u64::from_str_radix(h0["fingerprint"].as_str().unwrap(), 16).unwrap().wrapping_add(u64::from_str_radix(h1["fingerprint"].as_str().unwrap(), 16).unwrap());
    assert_eq!(run["fingerprint"], format!("{sum:016x}").as_str());
    // one verdict on every host: the run's fingerprint
    for d in [&d0, &d1] {
        assert_eq!(d["verdict"]["ok"], true);
        assert_eq!(d["verdict"]["fingerprint_scope"], "run");
        assert_eq!(d["verdict"]["fingerprint"], run["fingerprint"]);
    }
}

/// Contract 0.3: an abstract may declare the API its application uses; a run takes it as the
/// default backend, and a run under another one says so in the text and in the report.
#[test]
fn the_declared_backend_is_the_default_and_another_is_named() {
    let root = tmpdir("declared");
    let res = crate::common::results("report", "r2");
    let small = ["shard_bytes=4194304", "hdr_len=[4096, 4096]", "off=[4104, 1052680, 4104, 1052680, 2101256]", "bytes=[1048576, 1048576, 1048576, 1048576, 16384]", "rows=[1, 64, 1, 64, 1]", "row_bytes=[1048576, 16384, 1048576, 16384, 16384]"];
    let (ok, _, err) = out(aeiou("datagen", "safetensors_load.ast.json", &small).arg("--root").arg(&root).args(["--replicas", "2"]));
    assert!(ok, "{err}");
    let (_, dry, _) = out(aeiou("dry-run", "safetensors_load.ast.json", &small).args(["--replicas", "2"]));
    assert!(dry.contains("declared posix mmap  cache per-open"), "{dry}");
    let run = |extra: &[&str]| {
        let mut c = aeiou("run", "safetensors_load.ast.json", &small);
        c.arg("--root").arg(&root).args(["--replicas", "2", "--time-scale", "0"]).arg("--results").arg(res.prefix()).args(extra);
        out(&mut c)
    };
    let (ok, text, err) = run(&[]);
    assert!(ok, "{text}\n{err}");
    assert!(text.contains("posix mmap  cache per-open  root"), "{text}");
    assert!(!text.contains("not the abstract's"), "{text}");
    let d = read(&res.last_report());
    assert_eq!((d["posix"].as_str(), d["posix_declared"].as_str()), (Some("mmap"), Some("mmap")));
    let fp = d["fingerprint"].clone();

    let (ok, text, err) = run(&["--posix", "sync"]);
    assert!(ok, "{text}\n{err}");
    assert!(text.contains("posix sync  cache per-open is not the abstract's (posix mmap  cache per-open)"), "{text}");
    let d = read(&res.last_report());
    assert_eq!((d["posix"].as_str(), d["posix_declared"].as_str()), (Some("sync"), Some("mmap")));
    assert_eq!(d["fingerprint"], fp, "the backend never changes the op stream");

    // an abstract that declares none is `sync`, and buffered against direct is a difference too
    // (its dataset there, whose st_blksize the run reads before it prints its backend)
    let (ok, _, err) = out(aeiou("datagen", "file_per_sample.ast.json", &SMALL).arg("--root").arg(&root).args(["--replicas", "2"]));
    assert!(ok, "{err}");
    let (_, text, _) = out(aeiou("run", "file_per_sample.ast.json", &SMALL).arg("--root").arg(&root).args(["--replicas", "2", "--time-scale", "0", "--cache", "direct"]));
    assert!(text.contains("posix sync  cache direct is not the abstract's (posix sync  cache per-open)"), "{text}");
}

/// An event loop drops a sub-actor's state when it ends, as the blocking path's thread does:
/// a file a `parallel` read is closed when the abstract closes it, not when the run ends
/// (the children's views of the parent's files held it open until then). The peak
/// is the process's, so it is read from a run of the binary.
#[test]
fn a_parallel_s_file_closes_when_the_abstract_closes_it_under_every_engine() {
    let root = tmpdir("forkclose");
    let res = crate::common::results("report", "r3");
    let mut ast: Value = serde_json::from_str(&std::fs::read_to_string(crate::common::workload_ast("file_per_sample.ast.json")).unwrap()).unwrap();
    ast["actors"] = serde_json::json!({"gpu": {"body": [{"loop": {"index": "j", "to": 40, "body": [
        {"let": {"name": "f", "value": {"consume": "train"}}},
        {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
        {"parallel": {"index": "p", "width": 2, "body": [{"read": {"file": {"ref": "f"}, "len": 4096, "offset": 0}}]}},
        {"close": {"file": {"ref": "f"}}}]}}]}});
    let path = root.join("forkclose.ast.json");
    std::fs::write(&path, serde_json::to_string(&ast).unwrap()).unwrap();
    let cmd = |sub: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg(sub).arg(&path).args(crate::common::file_per_sample_args()).args(["--param", "samples=60", "--param", "walk=false", "--replicas", "1"]).arg("--root").arg(&root);
        c
    };
    let (ok, _, err) = out(&mut cmd("datagen"));
    assert!(ok, "{err}");
    let mut fp = None;
    for posix in ["sync", "io_uring", "libaio"] {
        let (ok, text, err) = out(cmd("run").args(["--posix", posix, "--time-scale", "0"]).arg("--results").arg(res.prefix()));
        assert!(ok, "{posix}: {text}\n{err}");
        let d = read(&res.last_report());
        assert_eq!(d["result"]["counters"]["open_files_peak"], 1, "{posix}: {text}");
        assert_eq!(d["result"]["by_kind"]["read"], 80, "{posix}");
        let f = d["fingerprint"].clone();
        assert_eq!(fp.get_or_insert(f.clone()), &f, "{posix}");
    }
}

/// The busy fraction sets the compute slept (recorded unscaled, slept `× --time-scale`)
/// against the wall-clock stall, in the document and the text alike: under `--time-scale 0`
/// nothing was slept and it is 0, under 0.5 half the recorded compute counts.
#[test]
fn busy_is_the_compute_slept_against_the_stall() {
    let root = tmpdir("busy");
    let res = crate::common::results("report", "r4");
    let params = ["samples=200", "batch=4", "workers=2", "prefetch=2", "steps=4"];
    let (ok, _, err) = out(aeiou("datagen", "file_per_sample.ast.json", &params).arg("--root").arg(&root).args(["--replicas", "1"]));
    assert!(ok, "{err}");
    for scale in [0.0, 0.5, 2.0] {
        let mut c = aeiou("run", "file_per_sample.ast.json", &params);
        c.arg("--root").arg(&root).args(["--replicas", "1", "--time-scale", &scale.to_string()]).arg("--results").arg(res.prefix());
        let (ok, text, err) = out(&mut c);
        assert!(ok, "{text}\n{err}");
        let t = &read(&res.last_report())["result"]["take_summary"];
        let (compute, stall) = (t["compute_ns"].as_u64().unwrap(), t["stall_ns"].as_u64().unwrap());
        assert!(compute > 0, "compute_ns is recorded unscaled, even at scale {scale}");
        let slept = compute as f64 * scale;
        let want = if slept + stall as f64 > 0.0 { slept / (slept + stall as f64) } else { 0.0 };
        let busy = t["busy"].as_f64().unwrap();
        assert!((busy - want).abs() < 1e-9, "scale {scale}: busy {busy}, slept {slept} ns against stall {stall} ns gives {want}");
        assert!(text.contains(&format!("; busy {want:.3} (")), "scale {scale}: {text}");
        if scale == 0.0 {
            assert_eq!(busy, 0.0, "nothing was slept");
        }
    }
}

/// The `fstat` calls the `mmap` backend issues itself, which the application does not make,
/// are in the report (text and document): one per open read before the abstract asked its
/// size, none where the abstract asks first (safetensors, which maps at the size its `fstat`
/// gave).
#[test]
fn the_mmap_backend_s_own_fstat_calls_are_reported() {
    let root = tmpdir("mmapfstat");
    let res = crate::common::results("report", "r5");
    let mut ast: Value = serde_json::from_str(&std::fs::read_to_string(crate::common::workload_ast("file_per_sample.ast.json")).unwrap()).unwrap();
    ast["actors"] = serde_json::json!({"gpu": {"body": [{"loop": {"index": "j", "to": 30, "body": [
        {"let": {"name": "f", "value": {"consume": "train"}}},
        {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
        {"read": {"file": {"ref": "f"}, "len": 4096, "offset": 0}},
        {"read": {"file": {"ref": "f"}, "len": 4096, "offset": 0}},
        {"close": {"file": {"ref": "f"}}}]}}]}});
    let path = root.join("nofstat.ast.json");
    std::fs::write(&path, serde_json::to_string(&ast).unwrap()).unwrap();
    let cmd = |sub: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg(sub).arg(&path).args(crate::common::file_per_sample_args()).args(["--param", "samples=60", "--param", "walk=false", "--replicas", "1"]).arg("--root").arg(&root);
        c
    };
    let (ok, _, err) = out(&mut cmd("datagen"));
    assert!(ok, "{err}");
    let (ok, text, err) = out(cmd("run").args(["--posix", "mmap", "--time-scale", "0"]).arg("--results").arg(res.prefix()));
    assert!(ok, "{text}\n{err}");
    let d = read(&res.last_report());
    assert_eq!(d["result"]["by_kind"]["read"], 60, "{text}");
    assert_eq!(d["result"]["mmap"]["fstat_calls"], 30, "one per open, not per read: {text}");
    assert!(text.contains("backend fstat 30"), "{text}");

    let root = tmpdir("mmapfstat-st");
    let small = ["shard_bytes=4194304", "hdr_len=[4096, 4096]", "off=[4104, 1052680, 4104, 1052680, 2101256]", "bytes=[1048576, 1048576, 1048576, 1048576, 16384]", "rows=[1, 64, 1, 64, 1]", "row_bytes=[1048576, 16384, 1048576, 16384, 16384]"];
    let (ok, _, err) = out(aeiou("datagen", "safetensors_load.ast.json", &small).arg("--root").arg(&root).args(["--replicas", "2"]));
    assert!(ok, "{err}");
    let res = crate::common::results("report", "st");
    let (ok, text, err) = out(aeiou("run", "safetensors_load.ast.json", &small).arg("--root").arg(&root).args(["--replicas", "2", "--time-scale", "0"]).arg("--results").arg(res.prefix()));
    assert!(ok, "{text}\n{err}");
    let d = read(&res.report());
    assert!(d["result"]["mmap"]["maps"].as_u64().unwrap() > 0, "{text}");
    assert_eq!(d["result"]["mmap"]["fstat_calls"], 0, "the abstract asks every size first: {text}");
    assert!(text.contains("backend fstat 0"), "{text}");
}

/// RC4 review: a percentile is its bucket's lower edge, which nothing a person is given said, and
/// that of a histogram of zeros was 1 ns beside a maximum of 0.
#[test]
fn a_percentile_is_never_over_the_maximum_and_says_what_it_is() {
    let hist = |v: &[u64]| {
        let mut h = aeiou::run::LatHist::default();
        v.iter().for_each(|x| h.add(*x));
        h
    };
    let zeros = hist(&[0; 50]);
    assert_eq!((zeros.quantile(0.5), zeros.quantile(0.99), zeros.max), (0, 0, 0));
    for x in [8u64, 9, 999, 1_000, 105_000_000, 134_217_727, 134_217_728, 4_000_000_000] {
        let q = hist(&[x; 3]).quantile(0.99);
        assert!(q <= x && 5 * q >= 4 * x, "{q} for {x}: at most a fifth under");
    }
    let dir = crate::common::tmpdir("report", "edge");
    let ast = dir.join("c.ast.json");
    let doc = serde_json::json!({"ast": "0.36", "name": "c", "namespaces": {"w": {"pattern": "w/{k}", "fields": {"k": "int"}, "size": 0, "seed": 1}},
        "actors": {"gpu": {"body": [{"stat": {"file": {"object": {"namespace": "w", "fields": {"k": 0}}}, "expect": ["ENOENT"]}}]}}});
    std::fs::write(&ast, doc.to_string()).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(dir.join("root")).output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && out.contains("its bucket's lower edge, at most a fifth under the true one):"), "{out}");
}

/// RC5 review: an array's sizes above its slot are cut to it, as the contract says, and no command
/// said so: an index of 300,000-byte lists was written and read at 262,144 a list.
#[test]
fn an_array_whose_sizes_pass_its_slot_is_told() {
    let dir = tmpdir("slot");
    let ast = dir.join("a.ast.json");
    let mix = |w: i64| serde_json::json!({"mixture": [{"weight": 1, "dist": {"const": 9}}, {"weight": w, "dist": {"const": 80}}]});
    for (n, (size, want)) in [
        (serde_json::json!({"const": 64}), ""),
        (serde_json::json!({"const": 65}), "may be 65 bytes"),
        (serde_json::json!({"uniform": {"lo": 1, "hi": 65}}), ""),
        (serde_json::json!({"uniform": {"lo": 1, "hi": 66}}), "may be 65 bytes"),
        (serde_json::json!({"lognormal": {"median": 20, "sigma": 0.5, "max": 64}}), ""),
        (serde_json::json!({"lognormal": {"median": 20, "sigma": 0.5, "max": 70}}), "may be 70 bytes"),
        (serde_json::json!({"normal": {"mean": 20, "sd": 1}}), "have no bound above"),
        (serde_json::json!({"normal": {"mean": 20, "sd": 0}}), ""),
        (serde_json::json!({"empirical": {"values": [3, 90], "weights": [1, 1]}}), "may be 90 bytes"),
        (mix(1), "may be 80 bytes"),
        (mix(0), ""),
    ]
    .into_iter()
    .enumerate()
    {
        let f = serde_json::json!({"file": {"dataset": "d", "id": 0}});
        let doc = serde_json::json!({"ast": "0.36", "name": "a", "params": {},
            "datasets": {"d": {"layout": "array", "access": "indexed", "pattern": "d/all", "count": 4, "slot": 64, "size": size, "seed": 1}},
            "actors": {"gpu": {"body": [{"open": {"file": f, "flags": ["RDONLY"]}}, {"read": {"file": f, "len": 1}}, {"close": {"file": f}}]}}});
        std::fs::write(&ast, doc.to_string()).unwrap();
        let root = dir.join(format!("r{n}"));
        for cmd in ["dry-run", "datagen", "run"] {
            let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.arg(cmd).arg(&ast);
            if cmd != "datagen" {
                c.args(["--replicas", "1"]);
            }
            if cmd != "dry-run" {
                c.arg("--root").arg(&root);
            }
            if cmd == "run" {
                c.arg("--no-drop-caches");
            }
            let (ok, text, err) = out(&mut c);
            assert!(ok, "{cmd} {size}: {err}");
            let text = text + &err;
            assert_eq!(text.contains(&format!("WARNING: dataset d: its sizes {want}")), !want.is_empty(), "{cmd} {size}: {text}");
            assert_eq!(text.contains("is cut to the slot"), !want.is_empty(), "{cmd} {size}: {text}");
        }
    }
}

/// RC4 review: a run whose parameters leave nothing to do (`batch=-3`, `steps=0`) ended, and its dry
/// run too, as any other, "read 0 B" the only sign. An abstract of metadata alone is no such case.
#[test]
fn a_workload_left_nothing_to_do_is_told() {
    let dir = tmpdir("nothing");
    let ast = dir.join("n.ast.json");
    let f = serde_json::json!({"object": {"namespace": "w", "fields": {"k": {"index": "i"}}}});
    let doc = |body: Value| serde_json::json!({"ast": "0.36", "name": "n", "params": {"steps": {"default": 2}, "batch": {"default": 1}},
        "namespaces": {"w": {"pattern": "w/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"body": [{"loop": {"index": "i", "to": {"param": "steps"}, "body": body}}]}}});
    let writes = doc(serde_json::json!([{"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"loop": {"index": "b", "to": {"param": "batch"}, "body": [{"write": {"file": f, "len": 10}}]}}, {"close": {"file": f}}]));
    let meta = doc(serde_json::json!([{"stat": {"file": f, "expect": ["ENOENT"]}}]));
    // one of compute alone has no op whatever its parameters are
    let compute = doc(serde_json::json!([{"compute": {"ns": 5}}]));
    for (d, p, want) in [(&compute, "batch=1", ""), (&writes, "steps=2", ""), (&writes, "steps=0", "no op was "), (&writes, "batch=-3", "no read and no write was "), (&meta, "batch=0", "")] {
        std::fs::write(&ast, d.to_string()).unwrap();
        for (cmd, how) in [("dry-run", "planned:"), ("run", "issued:")] {
            let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.arg(cmd).arg(&ast).args(["--replicas", "1", "--param", p]);
            let res = crate::common::results("report", "nothing");
            if cmd == "run" {
                c.args(["--no-drop-caches", "--clean-namespaces", "--results", res.prefix().to_str().unwrap(), "--root"]).arg(dir.join("root"));
            }
            let (ok, text, err) = out(&mut c);
            assert!(ok, "{err}");
            if cmd == "run" {
                // the report a tool reads says it too (RC5)
                let said = res.json()["result"]["warnings"].as_array().unwrap().iter().filter(|w| w.as_str().unwrap().starts_with(&format!("{want}issued:"))).count();
                assert_eq!(said, usize::from(!want.is_empty()), "{p}");
            }
            assert_eq!(text.contains(&format!("WARNING: {want}{how}")), !want.is_empty(), "{cmd} {p}: {text}");
            assert_eq!(text.contains("nothing to do"), !want.is_empty(), "{cmd} {p}: {text}");
        }
    }
}

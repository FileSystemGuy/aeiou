//! The committed abstracts and parameter files, under `workloads/` (DESIGN_REVIEW.md §3.66), and
//! the tests' scratch directories.
#![allow(dead_code)]

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn workloads() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workloads")
}

/// The committed AST `name` (or the file `name.ast.json`), wherever its mechanism lives.
pub fn workload_ast(name: &str) -> PathBuf {
    let file = if name.ends_with(".ast.json") { name.to_string() } else { format!("{name}.ast.json") };
    find(&workloads(), &file).unwrap_or_else(|| panic!("no {file} under workloads/"))
}

fn find(dir: &Path, file: &str) -> Option<PathBuf> {
    let mut entries: Vec<_> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).collect();
    entries.sort();
    entries.iter().find(|p| p.file_name().is_some_and(|n| n == file)).cloned()
        .or_else(|| entries.iter().filter(|p| p.is_dir()).find_map(|p| find(p, file)))
}

/// file_per_sample's job and GPU values and its corpus's sizes, required since 2026-10-22 (item 33,
/// part 5c; DESIGN_REVIEW.md §3.78): the defaults they held until then, which its unsettled case
/// `jpeg-50m` keeps, for the tests that ran on them.
pub const FILE_PER_SAMPLE: [(&str, &str); 7] = [("batch", "32"), ("workers", "8"), ("prefetch", "2"), ("steps", "500"),
    ("step_time", "105000000"), ("samples", "50000000"), ("sample_median", "112640")];

/// `params`, then file_per_sample's old defaults for every value `params` does not give.
pub fn file_per_sample<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(FILE_PER_SAMPLE.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The same as `--param NAME=VALUE` arguments, to go before a test's own (the last `--param` of a
/// name wins) and after any `--params-file` they would override.
pub fn file_per_sample_args() -> Vec<String> {
    FILE_PER_SAMPLE.iter().flat_map(|(k, v)| ["--param".to_string(), format!("{k}={v}")]).collect()
}

/// dcp_save's defaults until 2026-10-23, which a case now gives (its unsettled case four-items;
/// DESIGN_REVIEW §3.78, item 38): the tests that ran the abstract on them pass them.
pub const DCP_SAVE: [(&str, &str); 6] = [("steps", "500"), ("step_time", "323000000"), ("ckpt_every", "100"), ("items", "4"),
    ("item_bytes", "[16777216, 33554432, 16777216, 8388608]"), ("meta_bytes", "2097152")];

/// `params`, then dcp_save's old defaults for every value `params` does not give.
pub fn dcp_save<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(DCP_SAVE.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// dcp_load's defaults until 2026-10-23, which a case now gives (its unsettled case four-items,
/// the step 100 dcp_save's four-items writes; DESIGN_REVIEW §3.78, item 38): the tests that ran
/// the abstract on them pass them.
pub const DCP_LOAD: [(&str, &str); 7] = [("items", "4"), ("item_bytes", "[16777216, 33554432, 16777216, 8388608]"),
    ("item_off", "[0, 16778793, 50334802, 67113595]"), ("read_order", "[0, 1, 2, 3]"), ("shard_readers", "1"), ("meta_bytes", "2097152"),
    ("restore_step", "100")];

/// `params`, then dcp_load's old defaults for every value `params` does not give.
pub fn dcp_load<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(DCP_LOAD.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The LMCache abstracts' defaults until 2026-10-23, which a case now gives (their unsettled cases
/// chat-64-slots; DESIGN_REVIEW §3.78, item 38): the model's on its GPU, the deployment's, and the
/// load's, the same in lmcache_shared_fs and its reader (and lmcache_local_disk, retired 2026-11-14). The tests that ran
/// the abstracts on them pass them.
pub const LMCACHE: [(&str, &str); 16] = [
    ("chunk_bytes", "33554432"), ("context", "8192"), ("prefill_per_token", "40000"), ("decode_per_token", "12000000"),
    ("keep", r#"{"empirical": {"values": [0, 1000000], "weights": [91, 9]}}"#), ("prefill_step", "8192"), ("retain", "5000"),
    ("concurrency", "64"), ("requests", "20000"), ("warm", "2000"),
    ("reuse", r#"{"mixture": [{"weight": 0.15, "dist": null}, {"weight": 0.85, "dist": {"const": 40}}]}"#),
    ("turn_in", r#"{"empirical": {"values": [1, 4, 6, 7, 9, 10, 11, 13, 15, 17, 19, 22, 26, 31, 39, 50, 68, 107, 214, 944], "weights": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}}"#),
    ("turn_out", r#"{"empirical": {"values": [12, 34, 62, 92, 119, 148, 175, 201, 225, 248, 271, 294, 317, 342, 370, 407, 454, 519, 615, 785], "weights": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}}"#),
    ("sys_prompts", "50"), ("sys_tokens", "1500"), ("sys_pop", r#"{"zipf": {"s": 1.1}}"#),
];

/// `params`, then the LMCache abstracts' old defaults for every value `params` does not give.
pub fn lmcache<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(LMCACHE.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The same as `--param NAME=VALUE` arguments, for every old default `given` (NAME=VALUE) does not name.
pub fn lmcache_args(given: &[&str]) -> Vec<String> {
    LMCACHE.iter().filter(|(k, _)| !given.iter().any(|g| g.split_once('=').map(|(n, _)| n) == Some(*k)))
        .flat_map(|(k, v)| ["--param".to_string(), format!("{k}={v}")]).collect()
}

/// safetensors_load's defaults until 2026-10-23, which a case now gives (its unsettled case
/// five-tensors; DESIGN_REVIEW §3.78, item 38): the model's shards and tensor table and the
/// deployment's tp. The tests that ran the abstract on them pass them; `tp`, reserved since
/// contract 0.32 and set by a case's fragments alone, in a parameter file (`sets_for`,
/// `safetensors_args`), so a run of one replica is the eight GPUs of one TP group.
pub const SAFETENSORS: [(&str, &str); 9] = [
    ("shards", "2"), ("shard_bytes", "5368709120"), ("hdr_len", "[98304, 98304]"), ("shard", "[0, 0, 1, 1, 1]"),
    ("off", "[98312, 536969224, 98312, 67207176, 1140949000]"), ("bytes", "[536870912, 134217728, 67108864, 1073741824, 16384]"),
    ("split", r#"["column", "row", "column", "row", "full"]"#), ("rows", "[1, 4096, 1, 8192, 1]"),
    ("row_bytes", "[536870912, 32768, 67108864, 131072, 16384]"),
];

/// `params`, then safetensors_load's old defaults for every value `params` does not give.
pub fn safetensors<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(SAFETENSORS.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The text of safetensors_load's parameter file of its old `tp`, 8 (contract 0.32: a fragment's).
pub const SAFETENSORS_TP: &str = r#"{"params_version": 2, "abstract": "safetensors_load", "params": {"tp": {"default": 8}}}"#;

/// The parameter files a test of abstract `name` at its old defaults is given: safetensors_load's `tp`.
pub fn sets_for(name: &str) -> Vec<aeiou::eval::ParamSet> {
    if name == "safetensors_load" { vec![aeiou::eval::ParamSet::parse(SAFETENSORS_TP, "safetensors tp").unwrap()] } else { Vec::new() }
}

/// The same as `--param NAME=VALUE` arguments, for every old default `given` (NAME=VALUE) does not name,
/// and `--params-file` of the old `tp`.
pub fn safetensors_args(given: &[&str]) -> Vec<String> {
    static FILE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    let path = FILE.get_or_init(|| fixture("safetensors-tp.params.json", SAFETENSORS_TP.as_bytes()));
    SAFETENSORS.iter().filter(|(k, _)| !given.iter().any(|g| g.split_once('=').map(|(n, _)| n) == Some(*k)))
        .flat_map(|(k, v)| ["--param".to_string(), format!("{k}={v}")])
        .chain(["--params-file".to_string(), path.display().to_string()]).collect()
}

/// diskann_search's defaults until 2026-10-23, which no case holds (DESIGN_REVIEW §3.78, item 38):
/// the index (`n` at 999,999,995 points, whose derived sectors are the 200,000,000 `nodes` it gave),
/// the search's configuration, its load, and its CPU. The tests that ran the abstract on them pass them.
pub const DISKANN_SEARCH: [(&str, &str); 12] = [
    ("n", "999999995"), ("dim", "128"), ("degree", "64"), ("pq_code", "32"), ("beam", "4"),
    ("hops", r#"{"empirical": {"values": [24, 25, 26, 27, 28, 29, 30], "weights": [1, 135, 536, 269, 47, 9, 2]}}"#),
    ("entry", r#"{"hotset": {"fraction": 2e-7, "weight": 1.0}}"#), ("near", r#"{"hotset": {"fraction": 1e-5, "weight": 1.0}}"#),
    ("node_cache", "0"), ("rerank", "500000"), ("threads", "32"), ("queries", "100000"),
];

/// `params`, then diskann_search's old defaults for every value `params` does not give.
pub fn diskann_search<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(DISKANN_SEARCH.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The same as `--param NAME=VALUE` arguments, for every old default `given` (NAME=VALUE) does not name.
pub fn diskann_search_args(given: &[&str]) -> Vec<String> {
    DISKANN_SEARCH.iter().filter(|(k, _)| !given.iter().any(|g| g.split_once('=').map(|(n, _)| n) == Some(*k)))
        .flat_map(|(k, v)| ["--param".to_string(), format!("{k}={v}")]).collect()
}

/// faiss_ivf_ondisk's defaults until 2026-10-23, which no case holds (DESIGN_REVIEW §3.78, item 38):
/// the index (a million lists of 40 KiB, PQ32, its 528 MiB file and the reads `read_index` makes of
/// it), the search's configuration, its load, and its CPU. The tests that ran the abstract on them pass them.
pub const FAISS: [(&str, &str); 11] = [
    ("threads", "32"), ("calls", "100000"), ("batch", "1"), ("nprobe", "64"), ("list_pop", r#"{"zipf": {"s": 0.2}}"#),
    ("distance", "400000"), ("lists", "1000000"), ("list_bytes", r#"{"lognormal": {"median": 40960, "sigma": 0.4}}"#),
    ("code_size", "32"), ("index_bytes", "553779476"), ("index_reads", "[8192, 536862720, 8192, 122880, 8192, 16769024, 8192]"),
];

/// `params`, then faiss_ivf_ondisk's old defaults for every value `params` does not give.
pub fn faiss<'a>(params: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut all = params.to_vec();
    all.extend(FAISS.iter().filter(|(k, _)| !params.iter().any(|(p, _)| p == k)));
    all
}

/// The same as `--param NAME=VALUE` arguments, for every old default `given` (NAME=VALUE) does not name.
pub fn faiss_args(given: &[&str]) -> Vec<String> {
    FAISS.iter().filter(|(k, _)| !given.iter().any(|g| g.split_once('=').map(|(n, _)| n) == Some(*k)))
        .flat_map(|(k, v)| ["--param".to_string(), format!("{k}={v}")]).collect()
}

/// file_per_sample as it was until 2026-10-22: the committed abstract with its old defaults back
/// in place of the required values, and `hdr_read` and `inv_read` 1 MiB in place of the storage's
/// st_blksize, so that a run and a dry run of it read alike; for the tests (the coordinator's)
/// that start the binary in many ways and ran on those defaults.
pub fn file_per_sample_doc() -> serde_json::Value {
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(workload_ast("file_per_sample.ast.json")).unwrap()).unwrap();
    let params = doc["params"].as_object_mut().unwrap();
    let old = FILE_PER_SAMPLE.iter().map(|(k, v)| (*k, serde_json::json!(v.parse::<i64>().unwrap()))).chain([("hdr_read", 1 << 20), ("inv_read", 1 << 20)].map(|(k, v)| (k, serde_json::json!(v))));
    for (k, v) in old {
        let p = params[k].as_object_mut().unwrap();
        p.remove("kind");
        p.remove("scale");
        p.insert("default".into(), v);
    }
    doc
}

/// `file_per_sample_doc` written once per test process, its file named as the committed one's.
pub fn file_per_sample_as_it_was() -> PathBuf {
    static PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        fixture("file_per_sample.ast.json", &serde_json::to_vec(&file_per_sample_doc()).unwrap())
    })
    .clone()
}

/// The file `name` of `bytes` in the build's own directory, one for every test process: the same bytes
/// from each, put there whole by a rename, so none reads another's half-written (RC4: a copy a process
/// had been left there, 3400 of them, and in /tmp).
fn fixture(name: &str, bytes: &[u8]) -> PathBuf {
    let base = Path::new(env!("CARGO_TARGET_TMPDIR"));
    sweep(base, |n| n.strip_prefix("fixture-").is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())));
    let dir = base.join("fixtures");
    std::fs::create_dir_all(&dir).unwrap();
    let (path, part) = (dir.join(name), dir.join(format!("{name}.{}", std::process::id())));
    std::fs::write(&part, bytes).unwrap();
    std::fs::rename(&part, &path).unwrap();
    path
}

/// Remove this user's directories in `dir` that `ours` names and nothing has used for a day (their
/// modification time, which who uses one sets).
pub fn sweep(dir: &Path, ours: impl Fn(&str) -> bool) {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: no arguments, no side effects
    let me = unsafe { libc::geteuid() };
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.file_name().to_str().is_some_and(&ours)) {
        let old = |m: &std::fs::Metadata| m.is_dir() && m.uid() == me && m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t.as_secs() > 86_400);
        // (of the entry itself, never of what a link leads to)
        if std::fs::symlink_metadata(e.path()).is_ok_and(|m| old(&m)) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// Set `dir`'s modification time to now: `sweep` keeps it a day longer.
pub fn used(dir: &Path) {
    let _ = std::fs::File::open(dir).and_then(|d| d.set_modified(std::time::SystemTime::now()));
}

#[test]
fn a_sweep_takes_only_old_directories_of_the_name() {
    let t = tmpdir("common", "sweep");
    let day = std::time::Duration::from_secs(90_000);
    for name in ["ours-1", "ours-2", "ours-3", "other-1"] {
        std::fs::create_dir(t.join(name)).unwrap();
        std::fs::write(t.join(name).join("x"), "x").unwrap();
        std::fs::File::open(t.join(name)).unwrap().set_modified(std::time::SystemTime::now() - day).unwrap();
    }
    std::os::unix::fs::symlink(t.join("other-1"), t.join("ours-link")).unwrap();
    used(&t.join("ours-2"));
    std::fs::write(t.join("ours-3").join("y"), "y").unwrap();
    sweep(&t, |n| n.starts_with("ours-"));
    let mut left: Vec<String> = std::fs::read_dir(&*t).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    assert_eq!(left, ["other-1", "ours-2", "ours-3", "ours-link"]);
    assert!(t.join("other-1/x").exists());
}

#[test]
fn every_process_shares_one_fixture() {
    let p = file_per_sample_as_it_was();
    assert_eq!(p, Path::new(env!("CARGO_TARGET_TMPDIR")).join("fixtures/file_per_sample.ast.json"));
    let args = safetensors_args(&[]);
    assert_eq!(Path::new(args.last().unwrap()), Path::new(env!("CARGO_TARGET_TMPDIR")).join("fixtures/safetensors-tp.params.json"));
}

/// Set (to anything but empty or `0`) to keep every test's scratch directory and print where it
/// is, for debugging; a test-only hook, reserved in `options.rs` so the runner does not warn of it.
pub const KEEP_TEST_DIRS: &str = "AEIOU_KEEP_TEST_DIRS";

static N: AtomicUsize = AtomicUsize::new(0);

/// A test's scratch directory, `<temp>/aeiou-<module>-<pid>-<n>-<tag>`, created empty and removed
/// when dropped: at the end of the test and on a panic's unwind alike, so a failing test leaves
/// nothing behind (a failed coordinator test used to leave gigabytes and fill the disk).
pub struct TempDir(PathBuf);

pub fn tmpdir(module: &str, tag: &str) -> TempDir {
    let d = std::env::temp_dir().join(format!("aeiou-{module}-{}-{}-{tag}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    TempDir(d)
}

/// A `--results` prefix for a test's run, under `/dev/shm`: another file system than the
/// temporary directory's, where the tests put `--root`, as the gate requires (the run's
/// directory apart from the storage under test, `aeiou::results`). Removed when dropped.
pub struct Results(TempDir);

pub fn results(module: &str, tag: &str) -> Results {
    let d = PathBuf::from("/dev/shm").join(format!("aeiou-{module}-{}-{}-{tag}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Results(TempDir(d))
}

/// Every file under `dir` that holds `what`.
pub fn files_with(dir: &Path, what: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            found.extend(files_with(&p, what));
        } else if String::from_utf8_lossy(&std::fs::read(&p).unwrap()).contains(what) {
            found.push(p);
        }
    }
    found
}

impl Results {
    /// The prefix to give `--results`.
    pub fn prefix(&self) -> PathBuf {
        self.0.join("run")
    }
    /// The run directories made under the prefix, in name order (time order).
    pub fn runs(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&*self.0).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("run-")).collect();
        v.sort();
        v
    }
    /// The one run directory made.
    pub fn run(&self) -> PathBuf {
        let v = self.runs();
        assert_eq!(v.len(), 1, "one run directory under {}: {v:?}", self.0.display());
        v[0].clone()
    }
    /// The latest run's JSON report, rank 0's: a test that runs several times under one prefix.
    pub fn last_report(&self) -> PathBuf {
        self.runs().last().expect("a run directory").join("report.json")
    }
    /// The one run's JSON report, rank 0's.
    pub fn report(&self) -> PathBuf {
        self.run().join("report.json")
    }
    /// The one run's report, read.
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(self.report()).unwrap()).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if std::env::var_os(KEEP_TEST_DIRS).is_some_and(|v| !v.is_empty() && v != "0") {
            eprintln!("{KEEP_TEST_DIRS}: kept {}", self.0.display());
        } else {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

impl std::ops::Deref for TempDir {
    type Target = PathBuf;
    fn deref(&self) -> &PathBuf {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<std::ffi::OsStr> for TempDir {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.0.as_os_str()
    }
}

impl aeiou::endpoint::Place for TempDir {
    fn at(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

/// The key range (contract 0.23) of whole chunks of `per` blocks of the sequence `s`: from chunk
/// `from`, `count` of them or to its end, cut at the sequence's end, each one's `pos` its chunk
/// index, as the builder's `chunk_keys` writes it. The range's index is `j` and a number no range
/// made before it in this process has, as the builder numbers its own: a name is bound once in a
/// document (V38, contract 0.33).
pub fn chunk_keys(s: Value, per: Value, from: Value, count: Option<Value>) -> Value {
    let j = key_index();
    let n = json!({"div": [{"seq_len": s.clone()}, per.clone()]});
    let from = json!({"min": [from, n.clone()]});
    let left = json!({"sub": [n, from.clone()]});
    let count = match count {
        Some(c) => json!({"max": [0, {"min": [c, left]}]}),
        None => left,
    };
    json!({"index": j, "from": from, "count": count, "key": {"chunk_key": {"seq": s, "chunk": {"index": j}, "per": per}}})
}

/// A key range's index no other range of this process has (V38).
pub fn key_index() -> String {
    static K: AtomicUsize = AtomicUsize::new(0);
    format!("j{}", K.fetch_add(1, Ordering::Relaxed))
}

/// The key range of the chunks of `s` whose indices the array `array` holds, in its order, each
/// one's `pos` its index in the array.
pub fn chunk_keys_of(s: Value, per: Value, array: &str) -> Value {
    let j = key_index();
    json!({"index": j, "count": {"len": array}, "key": {"chunk_key": {"seq": s, "chunk": {"elem": {"array": array, "index": {"index": j}}}, "per": per}}})
}

/// What a probe of one cache is since contract 0.29, which has no `probe`: a `holds` of the key
/// range and a `let` of the leading run of what it bound, from the range's first index. Two
/// statements, given as one value that `flat` opens where it stands in a body.
#[allow(dead_code)]
pub fn probe(cache: &str, keys: Value, bind: &str) -> Value {
    let held = format!("{bind}_held");
    let from = keys.get("from").cloned().unwrap_or(serde_json::json!(0));
    serde_json::json!({"__seq": [
        {"holds": {"cache": cache, "keys": keys, "bind": held}},
        {"let": {"name": bind, "value": {"run": {"array": held, "from": from}}}}]})
}

/// `v` with every `{"__seq": [...]}` in an array replaced by its statements, at any depth.
#[allow(dead_code)]
pub fn flat(v: Value) -> Value {
    match v {
        Value::Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                match x {
                    Value::Object(mut o) if o.len() == 1 && o.contains_key("__seq") => match flat(o.remove("__seq").unwrap()) {
                        Value::Array(inner) => out.extend(inner),
                        other => out.push(other),
                    },
                    other => out.push(flat(other)),
                }
            }
            Value::Array(out)
        }
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, x)| (k, flat(x))).collect()),
        other => other,
    }
}

/// `doc` with every name it binds again renamed, and the reads of it with it, as an author must
/// since contract 0.33 (V38: a name is bound once in a document): the tests' documents were
/// written when a sibling body could bind `f` again or two statements share a key range `j`.
/// A later `let` is renamed in the statements after it, a later index in its body or its key,
/// in the order the checkers walk (actors by name, a timeline's eviction bodies first). What a
/// test asserts of the walk does not change: no name is hashed.
#[allow(dead_code)]
pub fn bound_once(mut doc: Value) -> Value {
    use std::collections::HashSet;
    fn rename(v: &mut Value, old: &str, new: &str, kinds: &[&str]) {
        match v {
            Value::Object(o) => {
                if o.len() == 1 {
                    let (k, x) = o.iter_mut().next().unwrap();
                    if kinds.contains(&k.as_str()) && x.as_str() == Some(old) {
                        *x = Value::String(new.into());
                        return;
                    }
                    if (k == "at" || k == "prev") && x.get("ref").and_then(Value::as_str) == Some(old) && kinds.contains(&"ref") {
                        x["ref"] = Value::String(new.into());
                    }
                }
                for x in o.values_mut() {
                    rename(x, old, new, kinds);
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| rename(x, old, new, kinds)),
            _ => {}
        }
    }
    fn fresh(name: &str, seen: &HashSet<String>) -> String {
        (2..).map(|n| format!("{name}{n}")).find(|c| !seen.contains(c)).unwrap()
    }
    fn walk(nodes: &mut Vec<Value>, seen: &mut HashSet<String>) {
        for i in 0..nodes.len() {
            let Some((kind, _)) = nodes[i].as_object().and_then(|o| o.iter().next()).map(|(k, v)| (k.clone(), v.clone())) else { continue };
            if !nodes[i][&kind].is_object() {
                continue;
            }
            let again = |seen: &mut HashSet<String>, name: &str| (seen.contains(name)).then(|| fresh(name, seen));
            match kind.as_str() {
                "let" => {
                    let name = nodes[i][&kind]["name"].as_str().unwrap().to_string();
                    if let Some(new) = again(seen, &name) {
                        nodes[i][&kind]["name"] = Value::String(new.clone());
                        for later in nodes[i + 1..].iter_mut() {
                            rename(later, &name, &new, &["ref"]);
                            // a third binding of the name reads this one in its value, and ends it
                            if later.get("let").and_then(|l| l.get("name")).and_then(Value::as_str) == Some(name.as_str()) {
                                break;
                            }
                        }
                        seen.insert(new);
                    } else {
                        seen.insert(name);
                    }
                }
                "loop" | "parallel" | "loader" | "array" => {
                    let name = nodes[i][&kind]["index"].as_str().unwrap().to_string();
                    let inner = if kind == "array" { "value" } else { "body" };
                    if let Some(new) = again(seen, &name) {
                        nodes[i][&kind]["index"] = Value::String(new.clone());
                        rename(&mut nodes[i][&kind][inner], &name, &new, &["index"]);
                        seen.insert(new);
                    } else {
                        seen.insert(name);
                    }
                    if kind == "array" {
                        seen.insert(nodes[i][&kind]["name"].as_str().unwrap().to_string());
                    }
                }
                _ => {}
            }
            if matches!(kind.as_str(), "holds" | "touch" | "store") {
                let name = nodes[i][&kind]["keys"]["index"].as_str().unwrap().to_string();
                if let Some(new) = again(seen, &name) {
                    nodes[i][&kind]["keys"]["index"] = Value::String(new.clone());
                    rename(&mut nodes[i][&kind]["keys"]["key"], &name, &new, &["index"]);
                    seen.insert(new);
                } else {
                    seen.insert(name);
                }
            }
            for k in ["bind", "found", "taken"] {
                if let Some(b) = nodes[i][&kind].get(k).and_then(Value::as_str) {
                    seen.insert(b.to_string());
                }
            }
            if kind == "timeline" {
                if let Some(Value::Array(caches)) = nodes[i][&kind].get_mut("caches") {
                    for c in caches.iter_mut() {
                        if let Some(Value::Array(b)) = c.get_mut("on_evict").and_then(|o| o.get_mut("body")) {
                            walk(b, seen);
                        }
                    }
                }
            }
            for k in ["body", "then", "else"] {
                if let Some(Value::Array(b)) = nodes[i][&kind].get_mut(k) {
                    walk(b, seen);
                }
            }
        }
    }
    let mut seen = HashSet::new();
    if let Some(Value::Object(actors)) = doc.get_mut("actors") {
        let mut names: Vec<String> = actors.keys().cloned().collect();
        names.sort();
        for n in names {
            if let Some(Value::Array(b)) = actors.get_mut(&n).and_then(|a| a.get_mut("body")) {
                walk(b, &mut seen);
            }
        }
    }
    doc
}

/// `bound_once` of a document's text (V38, contract 0.33).
#[allow(dead_code)]
pub fn bound_once_text(text: &str) -> String {
    bound_once(serde_json::from_str(text).unwrap()).to_string()
}

/// A name for a test's measured `group` (contract 0.36), unique in the process: a group's name
/// keys its draws and is used once in a document, while its `measure`, the result's name, may
/// repeat.
pub fn gname() -> String {
    static G: AtomicUsize = AtomicUsize::new(0);
    format!("m{}", G.fetch_add(1, Ordering::Relaxed))
}

/// Where a command held to a file size leaves what `dev.sh cov` measured of it (`LLVM_PROFILE_FILE`): a
/// profile cut short at the limit is corrupt, and one such stops the merge of all of them.
pub const NO_PROFILE: &str = "/dev/null";

/// No file `c` writes grows past 1 MiB: its writes there fail with `EFBIG` (`SIGXFSZ` ignored). For
/// a command that is to be refused for a size no disk holds: should the refusal be lost, the test
/// fails at the first file and the disk is not filled (it was, 2026-12-29: 26 GB).
pub fn capped(c: &mut std::process::Command) -> &mut std::process::Command {
    use std::os::unix::process::CommandExt;
    c.env("LLVM_PROFILE_FILE", NO_PROFILE);
    // SAFETY: both calls are async-signal-safe and touch nothing of the parent's
    unsafe {
        c.pre_exec(|| {
            let l = libc::rlimit { rlim_cur: 1 << 20, rlim_max: 1 << 20 };
            if libc::signal(libc::SIGXFSZ, libc::SIG_IGN) == libc::SIG_ERR || libc::setrlimit(libc::RLIMIT_FSIZE, &l) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })
    }
}

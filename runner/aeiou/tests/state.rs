//! Brief item 59's state (contract 0.38, V42; `DESIGN_REVIEW.md` §3.100, "Stage 5's points"): a
//! namespace declared `state`, made by `aeiou datagen` as the history the plan walks before time
//! zero leaves it, reset from a run, and moved from one plan's state to another's, on a toy
//! abstract: each instance's lanes write a file a step, its key stored in an LRU cache of three
//! whose victims are unlinked, from -H to W + M.

use std::collections::{BTreeMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::state::{self, Place, Table};
use serde_json::{json, Value};

const S: i64 = 1_000_000_000;

/// `two`, for `tests/space.rs`.
pub fn on_two_hosts(cmd: &str, args: &[&str], extra: &dyn Fn(i64) -> Vec<String>) -> Vec<(bool, String)> {
    two(cmd, args, extra)
}

/// The toy: parameters `width` (lanes an instance), `hist` and `meas` (seconds), one actor a
/// replica; a step every 100 s writes `kv/{1000 actor + 100 s + i mod 5}`, of 4 KiB times
/// `bias` + key mod 3 (`bias` 1 unless given), and stores its key.
pub fn doc() -> Value {
    let key = json!({"add": [{"mul": [{"actor": "id"}, 1000]}, {"add": [{"mul": [{"index": "s"}, 100]}, {"mod": [{"index": "i"}, 5]}]}]});
    let f = json!({"object": {"namespace": "kv", "fields": {"key": {"ref": "k"}}}});
    let len = json!({"mul": [4096, {"add": [{"param": "bias"}, {"mod": [{"ref": "k"}, 3]}]}]});
    let step = json!([
        {"compute": {"ns": {"mul": [100, {"param": "unit"}]}}},
        {"let": {"name": "k", "value": key}},
        {"let": {"name": "f", "value": f}},
        {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
        {"write": {"file": {"ref": "f"}, "len": len}},
        {"close": {"file": {"ref": "f"}}},
        {"store": {"cache": "c", "keys": {"index": "j", "count": 1, "key": {"ref": "k"}}}}]);
    let steps = json!({"div": [{"add": [{"param": "hist"}, {"param": "meas"}]}, 100]});
    let lanes = json!([{"parallel": {"index": "s", "width": {"param": "width"}, "body": [{"loop": {"index": "i", "to": steps, "body": step}}]}}]);
    let victim = json!({"object": {"namespace": "kv", "fields": {"key": {"victim": {}}}}});
    let cache = json!({"name": "c", "order": [{"cached": "touched"}], "capacity": 3, "on_evict": {"lanes": 1, "body": [{"unlink": {"file": victim}}]}});
    let window = json!({"history": {"mul": [{"param": "hist"}, {"param": "unit"}]}, "warmup": 0, "measured": {"mul": [{"param": "meas"}, {"param": "unit"}]}});
    let tl = json!({"name": "tl", "order": "run", "window": window, "caches": [cache], "body": lanes});
    let ns = json!({"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": "as_written", "seed": 7, "state": true}});
    json!({"ast": "0.38", "name": "toy", "params": {"width": {"default": 2}, "hist": {"default": 1000}, "meas": {"default": 1000}, "unit": {"default": S}, "bias": {"default": 1}},
        "namespaces": ns, "actors": {"gpu": {"body": [{"timeline": tl}]}}})
}

pub struct Plan {
    pub loaded: &'static aeiou::Loaded,
    pub cfg: &'static Config,
    pub model: &'static Model<'static>,
}

/// The toy at `replicas`, seed 1, with `params` given.
pub fn plan(replicas: i64, params: &[(&str, &str)]) -> Plan {
    plan_of(&doc(), replicas, params)
}

/// The toy whose steps first look up the key the next instance wrote at that step, whose file is in
/// that instance's table: the shape of a shared tier's lookups.
fn looking() -> Value {
    let mut d = doc();
    let step = d.pointer_mut("/actors/gpu/body/0/timeline/body/0/parallel/body/0/loop/body").unwrap().as_array_mut().unwrap();
    let key = json!({"add": [{"mul": [{"mod": [{"add": [{"actor": "id"}, 1]}, {"actor": "count"}]}, 1000]}, {"add": [{"mul": [{"index": "s"}, 100]}, {"mod": [{"index": "i"}, 5]}]}]});
    step.insert(1, json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": key}}}, "expect": ["ENOENT"]}}));
    d
}

/// The toy whose instances share their keys, instance `id` two steps ahead of the one before, and so
/// remove files the other made: each one's own files at time zero are not the state's.
fn sharing() -> Value {
    let s = doc().to_string();
    let own = r#"{"mul":[{"actor":"id"},1000]}"#;
    let (step, ahead) = (r#"{"mod":[{"index":"i"},5]}"#, r#"{"mod":[{"add":[{"index":"i"},{"mul":[{"actor":"id"},2]}]},5]}"#);
    assert!(s.contains(own) && s.contains(step) && s.contains(r#"{"unlink":{"file""#));
    serde_json::from_str(&s.replace(own, "0").replace(step, ahead).replace(r#"{"unlink":{"file""#, r#"{"unlink":{"expect":["ENOENT"],"file""#)).unwrap()
}

/// The makes and removals of names in the histories of all instances, by planned time.
#[derive(Default)]
struct Merged {
    now: i64,
    all: Vec<(i64, i64, usize, bool, String)>,
}

impl<'m, 'a> aeiou::vm::Sink<'m, 'a> for &mut Merged {
    fn op(&mut self, _: &aeiou::vm::Op, _: &aeiou::vm::OpCtx) -> anyhow::Result<()> {
        Ok(())
    }
    fn history(&mut self, op: &aeiou::vm::Op, plan: i64) -> anyhow::Result<()> {
        let n = self.all.len();
        match op.kind {
            aeiou::vm::OpKind::Open => self.all.push((plan, self.now, n, true, op.path.to_string())),
            aeiou::vm::OpKind::Unlink => self.all.push((plan, self.now, n, false, op.path.to_string())),
            _ => {}
        }
        Ok(())
    }
}

/// The state of instances that share names is what their histories leave merged by planned time, on
/// one host and on several of one root, whatever it held before; the run started from it is valid,
/// its gate taking the same files as made before it; and it is reset (RC2 review, coord 5: a fresh
/// state made the run invalid, "unlink kv/102 answered absent: it surely existed").
#[test]
fn instances_that_share_names_have_one_state() {
    let d = sharing();
    for n in [1, 2, 3, 5] {
        let p = plan_of(&d, n, &[]);
        let mut m = Merged::default();
        for a in 0..n {
            m.now = a;
            aeiou::vm::run_actor(p.model, "gpu", a, n, &mut m).unwrap();
        }
        // of two instances' ops on a name at one instant, the one that makes it is the last
        m.all.sort_by_key(|(plan, actor, n, made, _)| (*plan, *made, *actor, *n));
        let mut want = HashSet::new();
        for (.., made, path) in m.all {
            if made { want.insert(path); } else { want.remove(&path); }
        }
        let t = table(&p);
        assert_eq!(t.files.keys().cloned().collect::<HashSet<_>>(), want, "{n} instances");
        // the hosts of one root make the same state, moving it from the one they made before
        let root = common_tmp("sharing");
        for (ranks, other) in [(2, None), (3, Some(4)), (1, None), (2, Some(3))] {
            if let Some(o) = other {
                hosts(&plan_of(&d, o, &[("bias", "3")]), &root, ranks).unwrap();
            }
            hosts(&p, &root, ranks).unwrap();
            holds(&root, &t);
            assert_eq!(manifest(&root)["files"], want.len());
        }
        // one an earlier aeiou made is no run's to start from, and is written again whole
        let mut old = manifest(&root);
        old["aeiou_state"] = json!(1);
        std::fs::write(root.join("kv").join(state::MANIFEST), old.to_string()).unwrap();
        let endpoints = aeiou::endpoint::Endpoints::default();
        let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
        let checked = || state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().map(|e| format!("{e:#}"));
        assert_eq!(checked().is_some_and(|e| e.contains("made by an earlier aeiou")), n > 1, "{:?}", checked());
        let lines = make(&p, &root);
        assert!(lines[0].contains(&format!("{} written", if n > 1 { want.len() } else { 0 })), "{lines:?}");
        holds(&root, &t);
    }
    let dir = common_tmp("sharingrun");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000"];
    let t = table(&plan_of(&d, 2, &[("unit", "1000000")]));
    let res = crate::common::results("state", "sharing");
    let prefix = res.prefix();
    let run = [&args[..], &["--results", prefix.to_str().unwrap()]].concat();
    for _ in 0..2 {
        ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        holds(&root, &t);
        ok(&aeiou(&[&["run"], &run[..]].concat()));
        all_ok(&two("datagen", &args, &|_| vec![]));
        holds(&root, &t);
        all_ok(&two("run", &run, &|_| vec![]));
    }
}

fn plan_of(doc: &Value, replicas: i64, params: &[(&str, &str)]) -> Plan {
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc.to_string()).unwrap_or_else(|e| panic!("{e:#}"))));
    let cfg: &'static Config = Box::leak(Box::new(Config { seed: 1, replicas, overrides: params.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()));
    Plan { loaded, cfg, model }
}

pub fn make(p: &Plan, root: &Path) -> Vec<String> {
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root, endpoints: &endpoints, writers: 3, compress: 1 };
    state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut std::io::sink()).unwrap_or_else(|e| panic!("{e:#}")).lines
}

fn table(p: &Plan) -> Table {
    state::canonical(p.model, &["kv".to_string()], 1, 0, 0, None).unwrap()
}

/// What a root holds, every file under `kv/`: its size, a hash of its bytes, and its mtime and
/// atime in ns.
fn snapshot(root: &Path) -> BTreeMap<String, (u64, u64, i128, i128)> {
    let mut out = BTreeMap::new();
    let dir = root.join("kv");
    for e in std::fs::read_dir(&dir).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with(".aeiou") {
            continue;
        }
        let m = e.metadata().unwrap();
        let bytes = std::fs::read(e.path()).unwrap();
        let ns = |s: i64, n: i64| s as i128 * 1_000_000_000 + n as i128;
        out.insert(format!("kv/{name}"), (m.len(), xxhash_rust::xxh3::xxh3_64(&bytes), ns(m.mtime(), m.mtime_nsec()), ns(m.atime(), m.atime_nsec())));
    }
    out
}

/// The root holds exactly the plan's table: each file at its size, with the content a run writes,
/// and its times the fill's base plus its planned times, one base for all.
fn holds(root: &Path, t: &Table) {
    let snap = snapshot(root);
    let want: HashSet<&String> = t.files.keys().collect();
    let got: HashSet<&String> = snap.keys().collect();
    assert_eq!(got, want);
    let mut bases = HashSet::new();
    for (p, e) in &t.files {
        let (size, hash, mtime, atime) = snap[p];
        assert_eq!(size as i64, e.size, "{p}");
        let mut buf = vec![0u8; size as usize];
        let seed = aeiou::payload::object_seed(e.seed, p);
        aeiou::payload::Filler::new(1).fill_range(|b| aeiou::payload::block_seed(seed, 0, b), 0, &mut buf);
        assert_eq!(hash, xxhash_rust::xxh3::xxh3_64(&buf), "{p}: the content a run writes");
        bases.insert(mtime - e.mtime as i128);
        bases.insert(atime - e.atime as i128);
    }
    assert_eq!(bases.len(), 1, "one base for every file's times: {bases:?}");
}

fn manifest(root: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root.join("kv").join(state::MANIFEST)).unwrap()).unwrap()
}

/// Datagen writes the files the history leaves alive at zero, no more (the cache's victims are
/// gone), each with its size, content, and ages, and a manifest of the plan; the table is the
/// dry run's history applied.
#[test]
fn datagen_writes_what_the_history_leaves() {
    let p = plan(2, &[]);
    let t = table(&p);
    // two instances, two lanes each, three entries a cache: three files an instance alive
    assert_eq!(t.files.len(), 6, "{:?}", t.files.keys());
    assert!(t.files.values().all(|e| e.mtime < 0 && e.size >= 4096));
    let root = common_tmp("fill");
    let lines = make(&p, &root);
    assert!(lines[0].contains("6 files") && lines[0].contains("6 written"), "{lines:?}");
    holds(&root, &t);
    let m = manifest(&root);
    assert_eq!((m["status"].as_str(), m["files"].as_u64(), m["plan"]["replicas"].as_i64()), (Some("complete"), Some(6), Some(2)));
    assert!(root.join("kv").join(state::DIRTY).metadata().is_err());
    // again, the same plan: nothing written, every file given its times
    let lines = make(&p, &root);
    assert!(lines[0].contains("0 written") && lines[0].contains("6 given their times only"), "{lines:?}");
    holds(&root, &t);
}

/// While a datagen is at work on a root another is refused and changes nothing, from before the first
/// has looked at it to its end (RC5 review: both succeeded, and the manifest said `complete` over
/// the files the other had removed); one whose datagen was killed is taken over.
#[test]
fn of_two_datagens_of_one_state_one_is_refused() {
    let (a, b) = (plan(2, &[]), plan(1, &[("hist", "700")]));
    let root = common_tmp("two");
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let other = || state::make(b.loaded, b.cfg, b.model, &place, 1, 0, 0, &mut std::io::sink()).err().map(|e| format!("{e:#}")).unwrap_or_default();
    let refused = |e: &str| assert!(e.contains("kv: in use by `aeiou datagen` on ") && e.contains(&format!("pid {}, begun ", std::process::id())), "{e}");
    let watch = state::Watch::default();
    let planned = state::plan(a.loaded, a.cfg, a.model, &place, 1, 0, 0, &state::Alone, &watch, &mut std::io::sink()).unwrap().unwrap();
    refused(&other());
    let part = planned.make(&place, &state::Alone, &watch).unwrap();
    refused(&other());
    state::finish(a.loaded, a.cfg, &place, 1, 0, &BTreeMap::from([(0, part)]), &watch).unwrap();
    drop(watch);
    holds(&root, &table(&a));
    assert_eq!(manifest(&root)["status"], "complete");
    let claim = root.join("kv").join(aeiou::claim::CLAIM);
    assert!(!claim.exists());
    // a killed one's, on this host: its process is gone
    let mut kid = std::process::Command::new("true").spawn().unwrap();
    let mut o = aeiou::claim::owner("x", "aeiou datagen");
    o["pid"] = json!(kid.id());
    kid.wait().unwrap();
    std::fs::write(&claim, json!({"owner": o}).to_string()).unwrap();
    assert_eq!(other(), "");
    holds(&root, &table(&b));
    assert!(!claim.exists());
}

/// A root with entries and no manifest is refused: what it holds cannot be known.
#[test]
fn datagen_refuses_a_root_it_cannot_know() {
    let p = plan(1, &[]);
    let root = common_tmp("unknown");
    std::fs::create_dir_all(root.join("kv")).unwrap();
    std::fs::write(root.join("kv/stray"), b"x").unwrap();
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let e = format!("{:#}", state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut std::io::sink()).err().unwrap());
    assert!(e.contains("cannot be known"), "{e}");
}

/// `ranks` hosts' shares of a state planned and made at once in this process, their rounds in it,
/// and rank 0's end of it: each rank's error, or the lines rank 0 gives.
fn hosts(p: &Plan, root: &Path, ranks: i64) -> Result<Vec<String>, Vec<String>> {
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root, endpoints: &endpoints, writers: 2, compress: 1 };
    let talk = Together { ranks, m: Default::default(), cv: Default::default() };
    let (parts, errors) = (std::sync::Mutex::new(BTreeMap::new()), std::sync::Mutex::new(Vec::new()));
    let watches: Vec<state::Watch> = (0..ranks).map(|_| state::Watch::default()).collect();
    std::thread::scope(|sc| {
        for (rank, watch) in (0..ranks).zip(&watches) {
            let (talk, parts, errors, place) = (&talk, &parts, &errors, &place);
            sc.spawn(move || {
                let at = At { talk, rank };
                let part = state::plan(p.loaded, p.cfg, p.model, place, ranks, rank, 0, &at, watch, &mut std::io::sink()).and_then(|x| x.unwrap().make(place, &at, watch));
                match part {
                    Ok(v) => drop(parts.lock().unwrap().insert(rank, v)),
                    Err(e) => {
                        errors.lock().unwrap().push(format!("{e:#}"));
                        talk.m.lock().unwrap().2 = true;
                        talk.cv.notify_all();
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(state::finish(p.loaded, p.cfg, &place, ranks, 0, &parts.into_inner().unwrap(), &watches[0]).unwrap())
}

/// The rounds of hosts that are threads: the documents of the round being filled, those of the
/// last one with its number, and whether a host failed.
struct Together {
    ranks: i64,
    m: std::sync::Mutex<(BTreeMap<i64, Value>, (u64, BTreeMap<i64, Value>), bool)>,
    cv: std::sync::Condvar,
}

struct At<'a> {
    talk: &'a Together,
    rank: i64,
}

impl state::Talk for At<'_> {
    fn round(&self, mine: Value) -> anyhow::Result<BTreeMap<i64, Value>> {
        let t = self.talk;
        let mut g = t.m.lock().unwrap();
        let n = g.1 .0;
        g.0.insert(self.rank, mine);
        if g.0.len() as i64 == t.ranks {
            let all = std::mem::take(&mut g.0);
            g.1 = (n + 1, all.clone());
            t.cv.notify_all();
            return Ok(all);
        }
        while g.1 .0 == n && !g.2 {
            g = t.cv.wait(g).unwrap();
        }
        if g.1 .0 == n {
            anyhow::bail!("another host failed");
        }
        Ok(g.1 .1.clone())
    }
}

/// Two hosts over one root: each looks at it before the start gate, and its share is written by
/// what it saw then, so a host that comes to the root once the other has begun writing (its
/// files there and no manifest yet) is not refused. Found by CI 2026-12-04, where rank 1 looked
/// only after the gate and once refused rank 0's half-written root.
#[test]
fn a_shared_root_is_judged_as_it_was_before_the_gate() {
    let p = plan(2, &[]);
    let root = common_tmp("before-gate");
    let lines = hosts(&p, &root, 2).unwrap();
    assert!(lines[0].contains("shared by all 2 hosts"), "{lines:?}");
    assert_eq!(manifest(&root)["shared"], true);
    holds(&root, &table(&p));
}

/// A move to another plan that fails leaves a manifest no run accepts and no datagen believes: the
/// run of the plan the root was complete for is refused, and a datagen of that plan (or of a third)
/// makes every file again (RC2 review: the old plan's manifest stayed `complete` over files of the
/// new one, and both took it).
#[test]
fn a_move_that_failed_is_not_the_plan_it_left() {
    let endpoints = aeiou::endpoint::Endpoints::default();
    let a = plan(1, &[("width", "1")]);
    let b = plan(1, &[("width", "2"), ("bias", "3")]);
    // `b` has a lane more: its last file cannot be written where a directory stands
    let block = table(&b).files.into_iter().filter(|(p, _)| !table(&a).files.contains_key(p)).max_by_key(|(_, e)| e.mtime).unwrap().0;
    for next in [&a, &b, &plan(1, &[("width", "1"), ("bias", "2")])] {
        let root = common_tmp("moved");
        make(&a, &root);
        std::fs::create_dir(root.join(&block)).unwrap();
        let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
        let e = state::make(b.loaded, b.cfg, b.model, &place, 1, 0, 0, &mut std::io::sink()).err().map(|e| format!("{e:#}")).unwrap();
        assert!(e.contains(&block), "{e}");
        assert_ne!(snapshot_sizes(&root), sizes(&table(&a)), "the move had begun");
        let m = manifest(&root);
        assert_eq!((&m["held"][0]["plan"]["params"]["width"], &m["plan"]["params"]["width"]), (&json!(1), &json!(2)), "{m}");
        for p in [&a, &b] {
            let e = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().map(|e| format!("{e:#}")).unwrap_or_default();
            assert!(e.contains("did not finish"), "a half-moved root was accepted: {e:?}");
        }
        std::fs::remove_dir(root.join(&block)).unwrap();
        make(next, &root);
        holds(&root, &table(next));
        state::check(next.loaded, next.cfg, next.model, &place, 1, 0, 0).unwrap();
    }
}

fn sizes(t: &Table) -> BTreeMap<String, i64> {
    t.files.iter().map(|(p, e)| (p.clone(), e.size)).collect()
}

/// The sizes of the files under `kv/` (a directory among them aside).
fn snapshot_sizes(root: &Path) -> BTreeMap<String, i64> {
    std::fs::read_dir(root.join("kv")).unwrap().flatten().filter(|e| e.path().is_file() && !e.file_name().to_string_lossy().starts_with(".aeiou"))
        .map(|e| (format!("kv/{}", e.file_name().to_string_lossy()), e.metadata().unwrap().len() as i64)).collect()
}

/// A datagen killed, in a first fill and in a move, leaves a root the next one finishes, of the
/// same plan or of another (RC2 review: a first fill killed was refused as unknown for good).
#[test]
fn a_killed_datagen_is_finished_by_the_next() {
    let dir = common_tmp("killed");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    // of 40 MiB a file at bias 10000, one writer
    let args = |bias: &str| ["datagen", a, "--root", r, "--replicas", "1", "--param", "width=1", "--writers", "1", "--param"].iter().map(|s| s.to_string()).chain([format!("bias={bias}")]).collect::<Vec<_>>();
    let p = |bias| plan(1, &[("width", "1"), ("bias", bias)]);
    let names: Vec<String> = table(&p("1")).files.into_keys().collect();
    for first in [true, false] {
        let mut kid = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args("10000")).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::null()).spawn().unwrap();
        while !names.iter().any(|n| root.join(n).metadata().is_ok_and(|m| m.len() > 20_000)) {
            assert!(kid.try_wait().unwrap().is_none(), "the datagen ended before it was killed");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        kid.kill().unwrap();
        kid.wait().unwrap();
        let m = manifest(&root);
        assert_eq!((m["status"].as_str(), m["held"].as_array().map(Vec::len)), (Some("writing"), Some(if first { 0 } else { 1 })), "{m}");
        let bias = if first { "1" } else { "2" };
        let out = ok(&aeiou(&args(bias).iter().map(String::as_str).collect::<Vec<_>>()));
        assert!(out.contains("did not finish"), "{out}");
        holds(&root, &table(&p(bias)));
    }
}

/// SIGTERM stops a state's fill at the file in hand, saying how it is finished, and the same command
/// finishes it (RC2 review: all of it was written first, and then left with no manifest).
#[test]
fn a_stopped_datagen_leaves_the_state_for_the_next() {
    let dir = common_tmp("stopped");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    // three files of 40 MiB and more, one writer
    let args = ["datagen", a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "width=1", "--param", "bias=10000", "--writers", "1"];
    let p = plan(1, &[("width", "1"), ("bias", "10000")]);
    let mut kid = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
    while !table(&p).files.keys().any(|n| root.join(n).metadata().is_ok_and(|m| m.len() > 0)) {
        assert!(kid.try_wait().unwrap().is_none(), "the datagen ended before it was stopped");
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
    assert_eq!(unsafe { libc::kill(kid.id() as i32, libc::SIGTERM) }, 0);
    let o = kid.wait_with_output().unwrap();
    let out = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert_eq!(o.status.code(), Some(143), "{out}");
    assert!(snapshot_sizes(&root).len() < 3, "every file was written after the signal: {:?}", snapshot_sizes(&root));
    assert!(out.contains("the same `aeiou datagen` again makes it") && !out.contains("--resume"), "{out}");
    ok(&aeiou(&args));
    holds(&root, &table(&p));
}

/// What a state's manifest says is on stable storage when it says it: `writing` before the first
/// file, then the files, flushed, before `complete`; and a run's marker before its first op (RC2
/// review: nothing of a state was flushed). Seen in the order of the calls.
#[test]
fn a_state_is_flushed_before_its_manifest_says_so() {
    if !std::process::Command::new("strace").args(["-o", "/dev/null", "true"]).status().is_ok_and(|s| s.success()) {
        eprintln!("skipped: no working strace");
        return;
    }
    let dir = common_tmp("flushed");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root, trace) = (ast.to_str().unwrap(), dir.join("root"), dir.join("trace"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "unit=1000000"];
    let strace = |cmd: &str, more: &[&str]| -> Vec<String> {
        let o = std::process::Command::new("strace").args(["-f", "-y", "-e", "trace=openat,rename,unlink,fsync,syncfs,utimensat", "-o"]).arg(&trace)
            .arg(env!("CARGO_BIN_EXE_aeiou")).arg(cmd).args(args).args(more).env_remove("AEIOU_CONFIG").output().unwrap();
        ok(&o);
        std::fs::read_to_string(&trace).unwrap().lines().map(String::from).collect()
    };
    let at = |t: &[String], what: &dyn Fn(&str) -> bool| t.iter().enumerate().filter(|(_, l)| what(l)).map(|(i, _)| i).collect::<Vec<_>>();
    let t = strace("datagen", &["--writers", "1"]);
    let renames = at(&t, &|l| l.contains(" rename(") && l.contains(state::MANIFEST));
    let writes = at(&t, &|l| l.contains(" utimensat("));
    let syncs = at(&t, &|l| l.contains(" syncfs(") && l.contains("/kv>"));
    let fsyncs = at(&t, &|l| l.contains(" fsync(") && l.contains(".aeiou-state.tmp"));
    let dirs = at(&t, &|l| l.contains(" fsync(") && l.contains("/kv>"));
    assert_eq!((renames.len(), fsyncs.len()), (2, 2), "{t:#?}");
    assert!(fsyncs[0] < renames[0] && dirs[0] > renames[0] && dirs[0] < writes[0], "{t:#?}");
    assert!(syncs.iter().any(|s| *s > *writes.last().unwrap() && *s < renames[1]) && fsyncs[1] < renames[1], "{t:#?}");
    let res = crate::common::results("state", "flushed");
    let t = strace("run", &["--results", res.prefix().to_str().unwrap()]);
    let marked = at(&t, &|l| l.contains(" rename(") && l.contains(state::DIRTY));
    let first = at(&t, &|l| l.contains(" openat(") && l.contains("/kv/") && !l.contains(".aeiou"));
    let flushed = at(&t, &|l| l.contains(" fsync(") && l.contains("/kv>"));
    assert!(marked.len() == 1 && flushed.iter().any(|f| marked[0] < *f && *f < first[0]), "{t:#?}");
}

/// `aeiou datagen` flushes the places it wrote, not one an output namespace or a state is to have
/// and that does not exist yet (RC2 review: the whole corpus was written, and then it failed with
/// `opening newout: No such file or directory`).
#[test]
fn datagen_does_not_open_a_place_it_wrote_nothing_in() {
    let dir = common_tmp("places");
    let mut d = doc();
    d["datasets"] = json!({"d": {"pattern": "ds/{id}.bin", "count": 4, "layout": "whole", "access": "map", "size": 8192, "seed": 5}});
    d["namespaces"]["out"] = json!({"pattern": "out/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1});
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let place = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let (out, kv) = (format!("out={}", place("newout")), format!("kv={}", place("newkv/a")));
    ok(&aeiou(&["datagen", ast.to_str().unwrap(), "--root", &place("root"), "--replicas", "1", "--endpoint", &out, "--endpoint", &kv, "--progress-secs", "0.001"]));
    let m: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("root/ds/.aeiou-dataset.json")).unwrap()).unwrap();
    assert_eq!(m["state"], "complete");
    assert!(!dir.join("newout").exists() && dir.join("newkv/a").join(state::MANIFEST).exists());
}

/// A marker the root's manifest says was dealt with is void: the datagen that reset the state ended
/// between its manifest and the marker's removal (RC2 review).
#[test]
fn a_marker_already_reset_is_void() {
    let p = plan(1, &[]);
    let root = common_tmp("void");
    make(&p, &root);
    let marker = root.join("kv").join(state::DIRTY);
    std::fs::write(&marker, json!({"run": "/nowhere", "at": 1.5}).to_string()).unwrap();
    let old = std::fs::read(&marker).unwrap();
    make(&p, &root);
    assert!(!marker.exists());
    std::fs::write(&marker, &old).unwrap();
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let ok = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap();
    let lines = make(&p, &root);
    assert!(lines[0].contains("0 written"), "{lines:?}");
    // another run's is not
    let ok2 = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap();
    assert_eq!(ok.len(), ok2.len());
    state::mark(&ok2, 0, None).unwrap().started();
    assert!(state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).is_err());
}

/// A dirty root whose run left no order log is reset by every path the plan names and every
/// canonical one, with a warning: a canonical file removed comes back, one rewritten is made
/// again, a file the plan names that is not canonical goes.
#[test]
fn a_reset_without_the_log_restores_the_state() {
    let p = plan(1, &[]);
    let t = table(&p);
    let root = common_tmp("reset");
    make(&p, &root);
    let kv = root.join("kv");
    let mut names: Vec<&String> = t.files.keys().collect();
    names.sort();
    std::fs::remove_file(root.join(names[0])).unwrap();
    std::fs::write(root.join(names[1]), b"changed").unwrap();
    // a file of the plan from zero on that the history did not leave
    let extra = (0..5).map(|i| format!("kv/{i}")).find(|n| !t.files.contains_key(n)).unwrap();
    std::fs::write(root.join(&extra), b"run").unwrap();
    std::fs::write(kv.join(state::DIRTY), json!({"run": root.join("no-such-run").display().to_string()}).to_string()).unwrap();
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 2, compress: 1 };
    let mut log = Vec::new();
    state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut log).unwrap_or_else(|e| panic!("{e:#}"));
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("which is not there"), "{log}");
    holds(&root, &t);
    assert!(kv.join(state::DIRTY).metadata().is_err());
}

/// A run's marker is refused by the run's check until a reset; another plan's state is refused
/// with what differs; an empty root is accepted only when the plan has no history.
#[test]
fn the_run_checks_the_state_at_the_gate() {
    let p = plan(1, &[]);
    let root = common_tmp("check");
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let e = format!("{:#}", state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("run `aeiou datagen`"), "{e}");
    let none = plan(1, &[("hist", "0")]);
    assert_eq!(state::check(none.loaded, none.cfg, none.model, &place, 1, 0, 0).unwrap().len(), 1);
    make(&p, &root);
    let ok = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap();
    assert_eq!(ok.len(), 1);
    let other = plan(1, &[("meas", "2000")]);
    let e = format!("{:#}", state::check(other.loaded, other.cfg, other.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("another plan") && e.contains("meas"), "{e}");
    state::mark(&ok, 0, Some(Path::new("/results/run-x"))).unwrap().started();
    let e = format!("{:#}", state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("not reset since") && e.contains("/results/run-x"), "{e}");
}

/// From one plan's state to another's, several options changed at once (the user's point, stage
/// 5): each move leaves the root as a fresh datagen of the target leaves its own, file by file.
#[test]
fn a_difference_reaches_the_target_plan_however_many_options_change() {
    let start = plan(1, &[]);
    for (replicas, params) in [
        (2, vec![]),                                         // more engines
        (2, vec![("meas", "1500")]),                         // engines and M
        (3, vec![("hist", "1500"), ("meas", "500")]),        // engines, H, and M
        (1, vec![("width", "3"), ("hist", "700")]),          // lanes and H
    ] {
        let target = plan(replicas, &params);
        let root = common_tmp("diff");
        make(&start, &root);
        let lines = make(&target, &root);
        holds(&root, &table(&target));
        assert_eq!(manifest(&root)["plan"]["replicas"].as_i64(), Some(replicas), "{lines:?}");
    }
    // a different seed moves every file's content
    let root = common_tmp("seed");
    make(&start, &root);
    let mut other = plan(1, &[]);
    other.cfg = Box::leak(Box::new(Config { seed: 2, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&other.loaded.ast, other.cfg).unwrap()));
    other.model = Box::leak(Box::new(build_model(&other.loaded.ast, other.cfg, params).unwrap()));
    make(&other, &root);
    holds(&root, &table(&other));
}

fn common_tmp(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("state", tag)
}

fn aeiou(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).env_remove("AEIOU_CONFIG").output().unwrap()
}

fn ok(o: &std::process::Output) -> String {
    let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success(), "{out}\n{err}");
    format!("{out}{err}")
}

/// The whole cycle through the binaries: `aeiou datagen` makes the state, `aeiou run` at H > 0
/// checks it, marks it dirty, and changes it; a second run is refused; `aeiou datagen` resets it
/// from the run's order log to exactly what a fresh datagen makes, and the run goes again.
#[test]
fn datagen_run_and_reset_through_the_binaries() {
    let dir = common_tmp("cycle");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let res = crate::common::results("state", "cycle");
    let prefix = res.prefix();
    // a unit of 1 ms: the measured window a second
    let run = || aeiou(&["run", a, "--root", r, "--replicas", "1", "--param", "unit=1000000", "--results", prefix.to_str().unwrap()]);
    // no state yet: refused
    let o = run();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("run `aeiou datagen`"), "{}", String::from_utf8_lossy(&o.stderr));
    let out = ok(&aeiou(&["datagen", a, "--root", r, "--replicas", "1", "--param", "unit=1000000"]));
    assert!(out.contains("state ") && out.contains("3 files"), "{out}");
    let p = plan(1, &[("unit", "1000000")]);
    holds(&root, &table(&p));
    let out = ok(&run());
    assert!(out.contains("marked dirty") && out.contains("before this run"), "{out}");
    // the report gives the fill and the time since it (WGRulesToDo 42)
    let j: Value = serde_json::from_str(&std::fs::read_to_string(res.last_report()).unwrap()).unwrap();
    assert!(j["state"][0]["gap_s"].as_f64().is_some_and(|g| g >= 0.0) && j["state"][0]["fill"]["id"].is_string(), "{}", j["state"]);
    // and the state's identity, its manifest's hash, among the run's (P7 (g))
    let sha = aeiou::canon::sha256_hex(&manifest(&root));
    assert_eq!((&j["state"][0]["manifest_sha256"], &j["identity"]["state"][0]["manifest_sha256"]), (&json!(sha), &json!(sha)), "{}", j["identity"]);
    assert!(root.join("kv").join(state::DIRTY).exists());
    // the run changed it: files of the plan from zero on are there that the history did not leave
    assert_ne!(snapshot(&root).keys().collect::<Vec<_>>(), table(&p).files.keys().collect::<Vec<_>>());
    let o = run();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("not reset since"), "{}", String::from_utf8_lossy(&o.stderr));
    let out = ok(&aeiou(&["datagen", a, "--root", r, "--replicas", "1", "--param", "unit=1000000"]));
    assert!(!out.contains("which is not there"), "the log was found: {out}");
    holds(&root, &table(&p));
    ok(&run());
}

/// RC4 review: a run may start from an empty root when its plan has no history, and says that
/// `aeiou datagen` resets what it leaves; with no manifest there datagen and the next run refused
/// the root for ever. On one host, on two that share the root, and on two that each have their own.
#[test]
fn a_run_from_an_empty_root_is_reset() {
    let dir = common_tmp("empty");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let a = ast.to_str().unwrap().to_string();
    let res = crate::common::results("state", "empty");
    let results = vec!["--results".to_string(), res.prefix().to_str().unwrap().to_string()];
    for (tag, hosts) in [("one", 1), ("shared", 2), ("own", 2)] {
        let root = dir.join(tag);
        std::fs::create_dir_all(&root).unwrap();
        let base: Vec<String> = [&a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000", "--param", "hist=0"].iter().map(|s| s.to_string()).collect();
        let kv = |rank: i64| if tag == "own" { root.join(format!("local{rank}")) } else { root.join("kv") };
        let go = |cmd: &str, more: &[String]| -> Vec<(bool, String)> {
            let args = [&base[..], more].concat();
            if hosts == 1 {
                let o = aeiou(&[&[cmd][..], &s(&args)].concat());
                return vec![(o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))];
            }
            let ep = |rank: i64| if tag == "own" { vec!["--endpoint".to_string(), format!("kv={}", kv(rank).display())] } else { vec![] };
            two(cmd, &s(&args), &ep)
        };
        for pass in 0..2 {
            let got = go("run", &results);
            all_ok(&got);
            assert!(got[0].1.contains("marked dirty until"), "{tag} {pass}: {}", got[0].1);
            for rank in 0..hosts {
                let m: Value = serde_json::from_str(&std::fs::read_to_string(kv(rank).join(state::MANIFEST)).unwrap()).unwrap();
                let shared = (hosts > 1).then_some(tag == "shared");
                assert_eq!((m["shared"].as_bool(), m["status"].as_str(), m["files"].as_u64()), (shared, Some("complete"), Some(0)), "{tag}: {m}");
                assert!(kv(rank).join(state::DIRTY).exists());
                assert!(std::fs::read_dir(kv(rank)).unwrap().count() > 2, "{tag}: the run wrote");
            }
            // (rank 0 alone: a shared root's marker is its to judge, and rank 1 would wait for it)
            let mut args = [&base[..], &results].concat();
            if hosts > 1 {
                args.extend(["--ranks", "2", "--rank", "0", "--coordinator", "127.0.0.1:9"].map(String::from));
                if tag == "own" {
                    args.extend(["--endpoint".to_string(), format!("kv={}", kv(0).display())]);
                }
            }
            let o = aeiou(&[&["run"][..], &s(&args)].concat());
            let err = String::from_utf8_lossy(&o.stderr);
            assert!(!o.status.success() && err.contains("not reset since"), "{tag} {pass}: {err}");
            all_ok(&go("datagen", &[]));
            for rank in 0..hosts {
                let left: Vec<_> = std::fs::read_dir(kv(rank)).unwrap().map(|e| e.unwrap().file_name()).collect();
                assert_eq!(left, [state::MANIFEST], "{tag} {pass}");
            }
            // the second pass from a truly empty root again
            std::fs::remove_file(kv(0).join(state::MANIFEST)).unwrap();
            if tag == "own" {
                std::fs::remove_file(kv(1).join(state::MANIFEST)).unwrap();
            }
        }
    }
}

/// A state whose plan writes an equal number another way is that plan's (`payload::same`): one made
/// with an integer for a float parameter before the two were one (RC4), run and reset.
#[test]
fn a_state_s_plan_is_compared_by_value() {
    let dir = common_tmp("by-value");
    let mut d = doc();
    d["params"]["f"] = json!({"default": 0.5});
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let res = crate::common::results("state", "by-value");
    let prefix = res.prefix();
    let common = [a, "--root", r, "--replicas", "1", "--param", "unit=1000000", "--param", "f=100"];
    let run = || aeiou(&[&["run"], &common[..], &["--no-drop-caches", "--results", prefix.to_str().unwrap()]].concat());
    ok(&aeiou(&[&["datagen"], &common[..]].concat()));
    let at = root.join("kv").join(state::MANIFEST);
    let mut m = manifest(&root);
    assert_eq!(m["plan"]["params"]["f"].to_string(), "100.0");
    m["plan"]["params"]["f"] = json!(100);
    std::fs::write(&at, m.to_string()).unwrap();
    ok(&run());
    ok(&aeiou(&[&["datagen"], &common[..]].concat()));
    ok(&run());
}

/// The state is the seed's (it is in the plan's identity), so `aeiou datagen` takes `--seed` as
/// `aeiou run` does: a run at a seed other than the state's is refused, and one at the state's
/// goes (found 2026-12-29: `QUICKSTART.md`'s datagen and `run --seed 1` could not follow each other).
#[test]
fn datagen_makes_the_state_of_the_run_s_seed() {
    let dir = common_tmp("seed");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let res = crate::common::results("state", "seed");
    let prefix = res.prefix();
    let run = |seed: &str| aeiou(&["run", a, "--root", r, "--replicas", "1", "--seed", seed, "--param", "unit=1000000", "--results", prefix.to_str().unwrap()]);
    let datagen = |seed: &[&str]| {
        let mut v = vec!["datagen", a, "--root", r, "--replicas", "1", "--param", "unit=1000000"];
        v.extend(seed);
        ok(&aeiou(&v))
    };
    datagen(&["--seed", "1"]);
    assert_eq!(manifest(&root)["plan"]["seed"], json!(1), "{}", manifest(&root));
    let o = run("0");
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("made for another plan"), "{}", String::from_utf8_lossy(&o.stderr));
    ok(&run("1"));
    // seed 0 when none is given, as for the run
    datagen(&[]);
    assert_eq!(manifest(&root)["plan"]["seed"], json!(0));
    ok(&run("0"));
}

/// A directory the run made (the KV abstract's `mkdir` of its G3 directory, before its timeline) is
/// removed by the reset with the files in it, not taken for a file (found 2026-12-29: the second
/// `aeiou datagen` of the Scout case ended with EISDIR).
#[test]
fn a_reset_removes_the_directory_the_run_made() {
    let dir = common_tmp("madedir");
    let ast = dir.join("toy.ast.json");
    let mut d = doc();
    // the toy's actor makes a directory in the state's root before its timeline
    let actor = d["actors"].as_object_mut().unwrap().values_mut().next().unwrap();
    actor["body"].as_array_mut().unwrap().insert(0, json!({"mkdir": {"dir": {"object": {"namespace": "kv", "fields": {"key": 5000}}}, "expect": ["EEXIST"]}}));
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let res = crate::common::results("state", "madedir");
    let prefix = res.prefix();
    let common = ["--root", r, "--replicas", "1", "--param", "unit=1000000"];
    for _ in 0..2 {
        ok(&aeiou(&[&["datagen", a], &common[..]].concat()));
        assert!(!root.join("kv/5000").exists(), "the reset removed what the run made");
        ok(&aeiou(&[&["run", a], &common[..], &["--results", prefix.to_str().unwrap()]].concat()));
        assert!(root.join("kv/5000").is_dir());
    }
}

/// The dry run reports the state at time zero `aeiou datagen` would make, when the plan has a
/// history (stage 5, point 7: what a fill writes, before it is written).
#[test]
fn the_dry_run_reports_the_state_at_time_zero() {
    let dir = common_tmp("dry");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let out = ok(&aeiou(&["dry-run", ast.to_str().unwrap(), "--replicas", "2"]));
    assert!(out.contains("state kv/ at time zero: 6 files, 44.00 KiB") && out.contains("state walk took"), "{out}");
    let out = ok(&aeiou(&["dry-run", ast.to_str().unwrap(), "--replicas", "2", "--param", "hist=0"]));
    assert!(!out.contains("state kv/"), "{out}");
}

fn op<'c>(kind: aeiou::vm::OpKind, path: &'c str, path2: Option<&'c str>, offset: i64, len: i64, aux: u64) -> aeiou::vm::Op<'c> {
    aeiou::vm::Op { kind, path, path2, offset, len, bytes: len, aux, expect: &[], positioned: true, seed: 9, capped: false, content: None }
}

/// The table applies every kind of op the history may hold to the files of the roots alone.
#[test]
fn the_table_applies_each_kind_of_op() {
    use aeiou::ast::OpenFlag::*;
    use aeiou::vm::{flag_bits, OpKind::*};
    let roots = vec!["s".to_string()];
    let mut t = Table::default();
    let creat = flag_bits(&[WRONLY, CREAT]);
    t.apply(&op(Mkdir, "s/d", None, 0, 0, 0), -100, &roots);
    t.apply(&op(Open, "s/d/a", None, 0, 0, creat), -90, &roots);
    t.apply(&op(Write, "s/d/a", None, 0, 4096, 0), -80, &roots);
    t.apply(&op(Fallocate, "s/d/a", None, 4096, 4096, 0), -70, &roots);
    t.apply(&op(Fallocate, "s/d/a", None, 0, 1 << 20, 1), -69, &roots); // KEEP_SIZE: no change
    t.apply(&op(Read, "s/d/a", None, 0, 10, 0), -60, &roots);
    assert_eq!(t.files["s/d/a"], state::Ent { size: 8192, mtime: -70, atime: -60, seed: 9, at: -90 });
    t.apply(&op(Ftruncate, "s/d/a", None, 0, 100, 0), -50, &roots);
    t.apply(&op(Rename, "s/d/a", Some("s/d/b"), 0, 0, 0), -40, &roots);
    assert!(!t.files.contains_key("s/d/a") && t.files["s/d/b"].size == 100);
    t.apply(&op(Open, "s/d/b", None, 0, 0, flag_bits(&[WRONLY, TRUNC])), -30, &roots);
    assert_eq!((t.files["s/d/b"].size, t.files["s/d/b"].mtime), (0, -30));
    t.apply(&op(Truncate, "s/d/b", None, 0, 7, 0), -25, &roots);
    assert_eq!(t.files["s/d/b"].size, 7);
    // outside the roots: nothing
    t.apply(&op(Open, "o/x", None, 0, 0, creat), -20, &roots);
    t.apply(&op(Rename, "s/d/b", Some("o/y"), 0, 0, 0), -15, &roots);
    assert!(t.files.is_empty());
    t.apply(&op(Mkdir, "s/e", None, 0, 0, 0), -12, &roots);
    t.apply(&op(Rmdir, "s/e", None, 0, 0, 0), -10, &roots);
    t.apply(&op(Unlink, "s/none", None, 0, 0, 0), -5, &roots);
    assert!(!t.dirs.contains_key("s/e") && t.dirs["s"] == -10 && t.dirs["s/d"] == -15);
    // a root of "" holds every path
    let all = vec![String::new()];
    let mut u = Table::default();
    u.apply(&op(Open, "x/y", None, 0, 0, creat), -1, &all);
    assert_eq!(u.count(&all, ""), (1, 0));
}

/// The two-namespace toy: `ks` a second state root that no op writes.
fn two_roots() -> (Plan, crate::common::TempDir) {
    let mut d = doc();
    d["namespaces"]["ks"] = json!({"pattern": "ks/{key}", "fields": {"key": "int"}, "size": "as_written", "seed": 8, "state": true});
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&d.to_string()).unwrap()));
    let p = plan(1, &[]);
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, p.cfg, Box::leak(Box::new(Params::new(&loaded.ast, p.cfg).unwrap()))).unwrap()));
    (Plan { loaded, cfg: p.cfg, model }, common_tmp("two"))
}

/// The run's refusals: entries with no manifest, an unfinished datagen, two fill ids; and datagen
/// redoing an unfinished one, and refusing a manifest of another abstract.
#[test]
fn the_refusals_of_the_run_and_of_datagen() {
    let (p, root) = two_roots();
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    std::fs::create_dir_all(root.join("ks")).unwrap();
    std::fs::write(root.join("ks/stray"), b"x").unwrap();
    let e = format!("{:#}", state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("cannot be known"), "{e}");
    std::fs::remove_file(root.join("ks/stray")).unwrap();
    make(&p, &root);
    assert_eq!(state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap().len(), 2);
    let edit = |rel: &str, f: &dyn Fn(&mut Value)| {
        let path = root.join(rel).join(state::MANIFEST);
        let mut m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        f(&mut m);
        std::fs::write(&path, m.to_string()).unwrap();
    };
    edit("ks", &|m| m["fill"]["id"] = json!("other"));
    let e = format!("{:#}", state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("made by 2 datagens"), "{e}");
    edit("kv", &|m| m["status"] = json!("writing"));
    let e = format!("{:#}", state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().unwrap());
    assert!(e.contains("did not finish"), "{e}");
    // datagen redoes an unfinished one whole
    let mut log = Vec::new();
    state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut log).unwrap();
    assert!(String::from_utf8(log).unwrap().contains("did not finish"));
    holds(&root, &table(&p));
    // a manifest of another abstract cannot be moved from
    edit("kv", &|m| m["plan"]["ast_sha256"] = json!("0000"));
    let e = format!("{:#}", state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut std::io::sink()).err().unwrap());
    assert!(e.contains("made for another abstract"), "{e}");
}

/// A reset whose run's order log ended early (a run stopped) walks the run as far as it went.
#[test]
fn a_reset_from_a_log_that_ends_early() {
    let dir = common_tmp("short");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let res = crate::common::results("state", "short");
    ok(&aeiou(&["datagen", a, "--root", r, "--replicas", "1", "--param", "unit=1000000"]));
    ok(&aeiou(&["run", a, "--root", r, "--replicas", "1", "--param", "unit=1000000", "--results", res.prefix().to_str().unwrap()]));
    let order = res.run().join("order");
    for e in std::fs::read_dir(&order).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "order") {
            let text = std::fs::read_to_string(&p).unwrap();
            let keep: Vec<&str> = text.lines().take(5).collect();
            std::fs::write(&p, keep.join("\n") + "\n").unwrap();
        }
    }
    let out = ok(&aeiou(&["datagen", a, "--root", r, "--replicas", "1", "--param", "unit=1000000"]));
    assert!(!out.contains("which is not there"), "{out}");
    // the paths the short log names are made canonical; the rest of what the run did stays, so the
    // root is a fresh datagen's on those paths: every canonical file is there, whole
    let p = plan(1, &[("unit", "1000000")]);
    let snap = snapshot(&root);
    for (path, e) in &table(&p).files {
        assert_eq!(snap.get(path).map(|s| s.0 as i64), Some(e.size), "{path}");
    }
}

/// An abstract whose timeline follows the plan needs no log: a run's paths are the plan's.
#[test]
fn a_reset_of_a_planned_timeline_needs_no_log() {
    let mut d = doc();
    d["actors"]["gpu"]["body"][0]["timeline"]["order"] = json!("plan");
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&d.to_string()).unwrap()));
    let p0 = plan(1, &[]);
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, p0.cfg, Box::leak(Box::new(Params::new(&loaded.ast, p0.cfg).unwrap()))).unwrap()));
    let p = Plan { loaded, cfg: p0.cfg, model };
    let root = common_tmp("planned");
    make(&p, &root);
    std::fs::write(root.join("kv").join(state::DIRTY), json!({"run": "/nowhere"}).to_string()).unwrap();
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let mut log = Vec::new();
    state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut log).unwrap();
    assert!(!String::from_utf8(log).unwrap().contains("which is not there"));
    holds(&root, &table(&p));
}

/// A dirty root moved to another plan loses what the run of the old plan made: its names are that
/// plan's, not the one datagen is going to, with the order following the plan or, the log gone, the
/// run (RC2 review: a file the old run made was left, the manifest `complete`).
#[test]
fn a_dirty_state_moved_to_another_plan_is_rid_of_the_old_run() {
    for order in ["plan", "run"] {
        let mut d = doc();
        d["actors"]["gpu"]["body"][0]["timeline"]["order"] = json!(order);
        // a value `--param` may not give is the manifest's to give all the same
        d["params"]["fixed"] = json!({"default": 1, "cli": false});
        let (old, new) = (plan_of(&d, 1, &[("bias", "2")]), plan_of(&d, 1, &[("width", "1"), ("bias", "2")]));
        let root = common_tmp("dirtymove");
        make(&old, &root);
        // what a run of the old plan does: every file its walk from zero on names, made or rewritten
        let mut names = HashSet::new();
        state::canonical(old.model, &["kv".to_string()], 1, 0, 0, Some(&mut names)).unwrap();
        assert!(names.iter().any(|n| !table(&old).files.contains_key(n) && !table(&new).files.contains_key(n)));
        for n in &names {
            std::fs::write(root.join(n), b"the run's").unwrap();
        }
        std::fs::write(root.join("kv").join(state::DIRTY), json!({"run": "/nowhere"}).to_string()).unwrap();
        make(&new, &root);
        holds(&root, &table(&new));
    }
}

/// What datagen and the run's check say when the storage refuses them: a marker or a manifest that
/// cannot be read, a root that is a file, a file it cannot write or remove; and nothing to do for an
/// abstract with no state.
#[test]
fn the_storage_s_refusals_are_named() {
    let p = plan(1, &[]);
    let endpoints = aeiou::endpoint::Endpoints::default();
    let check = |root: &Path| format!("{:#}", state::check(p.loaded, p.cfg, p.model, &Place { root, endpoints: &endpoints, writers: 1, compress: 1 }, 1, 0, 0).err().unwrap());
    let mk = |root: &Path| state::make(p.loaded, p.cfg, p.model, &Place { root, endpoints: &endpoints, writers: 1, compress: 1 }, 1, 0, 0, &mut std::io::sink()).map(|_| ()).map_err(|e| format!("{e:#}"));
    let root = common_tmp("refuse");
    std::fs::create_dir_all(root.join("kv").join(state::DIRTY)).unwrap();
    assert!(check(&root).contains(state::DIRTY));
    std::fs::remove_dir(root.join("kv").join(state::DIRTY)).unwrap();
    std::fs::create_dir_all(root.join("kv").join(state::MANIFEST)).unwrap();
    assert!(check(&root).contains(state::MANIFEST));
    std::fs::remove_dir_all(root.join("kv")).unwrap();
    std::fs::write(root.join("kv"), b"a file").unwrap();
    assert!(check(&root).contains("kv"));
    std::fs::remove_file(root.join("kv")).unwrap();
    // a file of the plan's own name that is a directory: neither written nor removed
    make(&p, &root);
    let t = table(&p);
    let first = t.files.keys().min().unwrap().clone();
    std::fs::remove_file(root.join(&first)).unwrap();
    std::fs::create_dir(root.join(&first)).unwrap();
    std::fs::write(root.join(&first).join("x"), b"x").unwrap();
    std::fs::write(root.join("kv").join(state::DIRTY), json!({"run": "/nowhere"}).to_string()).unwrap();
    let e = mk(&root).err().unwrap();
    assert!(e.contains(&first), "{e}");
    // a file of another plan's to remove that is a directory
    let other = plan(1, &[("hist", "700")]);
    let root2 = common_tmp("refuse2");
    make(&p, &root2);
    let gone = t.files.keys().find(|k| !table(&other).files.contains_key(*k)).unwrap().clone();
    std::fs::remove_file(root2.join(&gone)).unwrap();
    std::fs::create_dir(root2.join(&gone)).unwrap();
    let e = state::make(other.loaded, other.cfg, other.model, &Place { root: &root2, endpoints: &endpoints, writers: 1, compress: 1 }, 1, 0, 0, &mut std::io::sink()).err().map(|e| format!("{e:#}")).unwrap();
    assert!(e.contains("unlinking") && e.contains(&gone), "{e}");
    // no state namespace: nothing made, nothing checked
    let mut d = doc();
    d["namespaces"]["kv"].as_object_mut().unwrap().remove("state");
    d["ast"] = json!("0.37");
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&d.to_string()).unwrap_or_else(|e| panic!("{e:#}"))));
    let model: &'static Model<'static> = Box::leak(Box::new(build_model(&loaded.ast, p.cfg, Box::leak(Box::new(Params::new(&loaded.ast, p.cfg).unwrap()))).unwrap()));
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    assert!(state::make(loaded, p.cfg, model, &place, 1, 0, 0, &mut std::io::sink()).unwrap().lines.is_empty());
    assert!(state::check(loaded, p.cfg, model, &place, 1, 0, 0).unwrap().is_empty());
}

/// `aeiou CMD` on two ranks of this machine at once, rank r given `extra(r)` too; each rank's
/// status and output.
fn two(cmd: &str, args: &[&str], extra: &dyn Fn(i64) -> Vec<String>) -> Vec<(bool, String)> {
    two_after(150, cmd, args, extra)
}

/// `two`, rank 1 started `ms` milliseconds after rank 0.
fn two_after(ms: u64, cmd: &str, args: &[&str], extra: &dyn Fn(i64) -> Vec<String>) -> Vec<(bool, String)> {
    ranks_after(2, ms, cmd, args, extra)
}

/// `n` ranks, all but the first started `ms` milliseconds after it.
fn ranks_after(n: i64, ms: u64, cmd: &str, args: &[&str], extra: &dyn Fn(i64) -> Vec<String>) -> Vec<(bool, String)> {
    ranks_with(n, ms, cmd, args, extra, &|c| c)
}

/// `ranks_after`, each rank's command first given to `with`.
fn ranks_with(n: i64, ms: u64, cmd: &str, args: &[&str], extra: &dyn Fn(i64) -> Vec<String>, with: &dyn Fn(&mut std::process::Command) -> &mut std::process::Command) -> Vec<(bool, String)> {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut kids = Vec::new();
    for rank in 0..n {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.arg(cmd).args(args).args(extra(rank)).args(["--ranks", &n.to_string(), "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")]).env_remove("AEIOU_CONFIG");
        kids.push(with(&mut c).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap());
        if rank == 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
    kids.into_iter().map(|k| {
        let o = k.wait_with_output().unwrap();
        (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    }).collect()
}

fn s(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn all_ok(v: &[(bool, String)]) {
    let tail = |o: &str| o.lines().filter(|l| !l.contains("  [")).collect::<Vec<_>>().join("\n");
    assert!(v.iter().all(|(ok, _)| *ok), "{}", v.iter().enumerate().map(|(r, (_, o))| format!("rank {r}:\n{}", tail(o))).collect::<Vec<_>>().join("\n"));
}

/// Two hosts over one root every host sees (the shared tier, G4's kind): each makes its own
/// instances' files, rank 0 writes one manifest of both, and the run on both checks it, rank 0
/// marking it; a reset on both from the run's log.
#[test]
fn two_hosts_share_a_root() {
    let dir = common_tmp("shared");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap().to_string(), dir.join("root"));
    let r = root.to_str().unwrap().to_string();
    let res = crate::common::results("state", "shared");
    let prefix = res.prefix().to_str().unwrap().to_string();
    let base = |cmd: &str| -> Vec<String> {
        let mut v = vec![a.clone(), "--root".into(), r.clone(), "--replicas".into(), "2".into(), "--param".into(), "unit=1000000".into()];
        if cmd == "run" {
            v.extend(["--results".into(), prefix.clone()]);
        }
        v
    };
    let args = |cmd: &str| base(cmd);
    let dg = args("datagen");
    let got = two("datagen", &dg.iter().map(String::as_str).collect::<Vec<_>>(), &|_| vec![]);
    all_ok(&got);
    assert!(got[0].1.contains("shared by all 2 hosts") && got[0].1.contains("6 files"), "{}", got[0].1);
    let p = plan(2, &[("unit", "1000000")]);
    holds(&root, &table(&p));
    let m = manifest(&root);
    assert_eq!((m["shared"].as_bool(), m["hosts"].as_array().map(Vec::len)), (Some(true), Some(2)), "{m}");
    assert!(std::fs::read_dir(root.join("kv")).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(state::PROBE)), "the probe is gone");
    let run = args("run");
    let got = two("run", &run.iter().map(String::as_str).collect::<Vec<_>>(), &|_| vec![]);
    all_ok(&got);
    assert!(got[0].1.contains("marked dirty") && !got[1].1.contains("marked dirty"), "rank 0 marks the shared root:\n{}\n{}", got[0].1, got[1].1);
    let got = two("datagen", &dg.iter().map(String::as_str).collect::<Vec<_>>(), &|_| vec![]);
    all_ok(&got);
    holds(&root, &table(&p));
}

/// Two hosts reset a shared root whose files each other's run looked up: no host unlinks what is in
/// the other's table (RC2 review: a reset left 9 to 11 of 12 files, exit 0, manifest `complete`).
#[test]
fn a_shared_root_s_reset_keeps_the_other_host_s_files() {
    let dir = common_tmp("look");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, looking().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let res = crate::common::results("state", "look");
    let prefix = res.prefix();
    let dg = [a, "--root", root.to_str().unwrap(), "--replicas", "4", "--param", "unit=1000000"];
    let run = [&dg[..], &["--results", prefix.to_str().unwrap()]].concat();
    let t = table(&plan_of(&looking(), 4, &[("unit", "1000000")]));
    all_ok(&two("datagen", &dg, &|_| vec![]));
    for _ in 0..4 {
        holds(&root, &t);
        all_ok(&two("run", &run, &|_| vec![]));
        all_ok(&two("datagen", &dg, &|_| vec![]));
    }
    holds(&root, &t);
}

/// Two hosts move a shared root to a plan of other `--replicas`, where instances change hosts: the
/// old host does not unlink what the new one makes (RC2 review: 9 of 12 moves lost files).
#[test]
fn a_shared_root_moves_to_other_replicas() {
    let root = common_tmp("rereplicated");
    for n in [6, 3, 5, 2, 6, 3, 6, 3, 6, 3] {
        let p = plan(n, &[]);
        hosts(&p, &root, 2).unwrap();
        holds(&root, &table(&p));
        assert_eq!(manifest(&root)["files"], 3 * n);
    }
}

/// A run refused before its first op leaves the state as it was, on the host that refuses and on the
/// others, whose gate does not open: no marker, and a datagen writes nothing (RC2 review: the marker
/// came before the last checks, and the state was then written whole again).
#[test]
fn a_run_refused_before_the_gate_leaves_the_state_clean() {
    let dir = common_tmp("refused");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000"];
    let marker = root.join("kv").join(state::DIRTY);
    ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    // the run's directory on the storage under test
    std::fs::create_dir_all(root.join("res")).unwrap();
    let o = aeiou(&[&["run"], &args[..], &["--results", root.join("res/run").to_str().unwrap()]].concat());
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("apart from the storage under test"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!marker.exists());
    let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(out.contains("0 written (0 B)"), "{out}");
    // two hosts, the second refusing after it connected: not given --results, which a timeline of
    // planned order may be run without (one of run order is refused before it connects)
    let mut d = doc();
    d["actors"]["gpu"]["body"][0]["timeline"]["order"] = json!("plan");
    std::fs::write(&ast, d.to_string()).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    all_ok(&two("datagen", &args, &|_| vec![]));
    let res = crate::common::results("state", "refused");
    let prefix = res.prefix().to_str().unwrap().to_string();
    let got = two("run", &args, &|rank| if rank == 0 { vec!["--results".into(), prefix.clone()] } else { vec![] });
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("this host was not")), "{got:?}");
    assert!(!marker.exists());
    let again = two("datagen", &args, &|_| vec![]);
    all_ok(&again);
    assert!(again[0].1.contains("0 written (0 B)"), "{again:?}");
}

/// A plan with no history starts from an empty root, and a host that comes to the root well after
/// rank 0 finds it so: rank 0 marks it only once every host has checked (RC2 review: the late host
/// was refused by the marker of its own run, "0 entries and no .aeiou-state.json").
#[test]
fn a_late_host_is_not_refused_by_its_own_run_s_marker() {
    let dir = common_tmp("late");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let res = crate::common::results("state", "late");
    let run = [ast.to_str().unwrap(), "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000", "--param", "hist=0", "--results", res.prefix().to_str().unwrap()].map(String::from);
    let got = two_after(1500, "run", &s(&run), &|_| vec![]);
    all_ok(&got);
    assert!(root.join("kv").join(state::DIRTY).exists());
}

/// The space a state needs is checked with the datasets', before anything is written, and a refusal
/// leaves nothing (RC2 review: a fill ran into `No space left on device`, its files left).
#[test]
fn a_state_that_does_not_fit_is_refused_before_a_byte() {
    let dir = common_tmp("space");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    // three files of 4 PB each, `capped` should they be written
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "bias=1000000000000"];
    let o = crate::common::capped(std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("datagen").args(args).env_remove("AEIOU_CONFIG")).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let wrote: u64 = if root.exists() { snapshot_sizes(&root).values().map(|n| *n as u64).sum() } else { 0 };
    assert_eq!(wrote, 0, "bytes written: {err}");
    assert!(!o.status.success() && err.contains("space: state(s) `kv/`: ") && err.contains("the state does not fit (--ignore-space"), "{err}");
    assert!(!root.exists());
    // two hosts of one root (every rank refused, no probe left), and one with a root of its own there
    let own = format!("kv={}", dir.join("own/kv").display());
    for extra in [vec![], vec!["--endpoint".to_string(), own]] {
        let got = ranks_with(2, 150, "datagen", &args, &|rank| if rank == 1 { extra.clone() } else { vec![] }, &|c| crate::common::capped(c));
        assert!(got.iter().all(|(ok, out)| !ok && out.contains("space: state(s)")), "{got:?}");
        assert!(!root.exists() && !dir.join("own").exists());
    }
    // what is there is not asked for again: nothing for a reset, the rest for an unfinished fill
    let (p, root) = (plan(1, &[("width", "1")]), common_tmp("needs"));
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let need = || state::plan(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &state::Alone, &state::Watch::default(), &mut std::io::sink()).unwrap().unwrap().needs[0].2;
    let sizes: Vec<u64> = table(&p).files.values().map(|e| e.size as u64).collect();
    assert_eq!(need(), sizes.iter().sum::<u64>());
    make(&p, &root);
    assert_eq!(need(), 0);
    let mut m = manifest(&root);
    m["status"] = json!("writing");
    std::fs::write(root.join("kv").join(state::MANIFEST), m.to_string()).unwrap();
    let (first, e) = table(&p).files.into_iter().next().unwrap();
    std::fs::remove_file(root.join(first)).unwrap();
    assert_eq!(need(), e.size as u64);
}

/// An abstract with a dataset and a state: datagen after a run resets the state and keeps the
/// dataset it finds whole, on one host and on two; another dataset there is refused (RC2 review:
/// the reset the run advises was refused, "ds is not empty").
#[test]
fn a_state_is_reset_beside_a_dataset() {
    let dir = common_tmp("beside");
    let mut d = doc();
    d["params"]["files"] = json!({"default": 4});
    d["datasets"] = json!({"d": {"pattern": "ds/{id}.bin", "count": {"param": "files"}, "layout": "whole", "access": "map", "size": 8192, "seed": 5}});
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000"];
    let t = table(&plan_of(&d, 2, &[("unit", "1000000")]));
    let ds = root.join("ds/.aeiou-dataset.json");
    ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    let (made, at) = (std::fs::read_to_string(&ds).unwrap(), ds.metadata().unwrap().modified().unwrap());
    let res = crate::common::results("state", "beside");
    let run = |hosts: bool| {
        let prefix = res.prefix();
        let args = [&args[..], &["--results", prefix.to_str().unwrap()]].concat();
        if hosts { all_ok(&two("run", &args, &|_| vec![])) } else { drop(ok(&aeiou(&[&["run"], &args[..]].concat()))) }
    };
    run(false);
    let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(out.contains("dataset d: already there at ") && !out.contains("space: dataset"), "{out}");
    holds(&root, &t);
    for _ in 0..2 {
        all_ok(&two("datagen", &args, &|_| vec![]));
        holds(&root, &t);
        run(true);
    }
    assert_eq!((std::fs::read_to_string(&ds).unwrap(), ds.metadata().unwrap().modified().unwrap()), (made, at));
    // one whose manifest an earlier aeiou wrote, the size as it was given, is of the same data (RC5)
    let was = std::fs::read_to_string(&ds).unwrap();
    let old = was.replace("8192", "8192.0");
    assert_ne!(old, was);
    std::fs::write(&ds, old).unwrap();
    let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(out.contains("dataset d: already there at "), "{out}");
    run(false);
    // and a corpus of more, which `--subset` reads the first of (RC5: refused, "not empty", so a state
    // its run left dirty could not be reset)
    ok(&aeiou(&["datagen", "--grow", "9", ds.parent().unwrap().to_str().unwrap()]));
    let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(out.contains(": kept (a corpus of 9, 4 asked for: `aeiou run --subset`)"), "{out}");
    holds(&root, &t);
    ok(&aeiou(&[&["run"], &args[..], &["--subset", "--results", res.prefix().to_str().unwrap()]].concat()));
    // other bytes there: refused, the state not touched
    let o = aeiou(&[&["datagen"], &args[..], &["--compress", "2"]].concat());
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("is not empty"), "{o:?}");
    assert!(root.join("kv").join(state::DIRTY).exists());
}

/// A directory the history made and put nothing in is there at time zero (RC2 review: datagen made
/// none, and the run's first file in it failed, `ENOENT`).
#[test]
fn a_directory_the_history_left_empty_is_made() {
    let mut d = doc();
    d["namespaces"]["kv"]["pattern"] = json!("kv/{dir}/{key}");
    d["namespaces"]["kv"]["fields"] = json!({"dir": "int", "key": "int"});
    d["namespaces"]["kvd"] = json!({"pattern": "kv/{dir}", "fields": {"dir": "int"}, "size": 0, "seed": 9, "state": true});
    // the files' steps begin past zero, the `mkdir` before it
    let step = d.pointer_mut("/actors/gpu/body/0/timeline/body/0/parallel/body/0/loop/body").unwrap();
    let mut files = step.as_array().unwrap().clone();
    let compute = files.remove(0);
    let mkdir = json!({"mkdir": {"dir": {"object": {"namespace": "kvd", "fields": {"dir": 7}}}, "expect": ["EEXIST"]}});
    *step = json!([compute,
        {"cond": {"if": {"eq": [{"index": "i"}, 0]}, "then": [mkdir], "else": []}},
        {"cond": {"if": {"gt": [{"index": "i"}, {"div": [{"param": "hist"}, 100]}]}, "then": files, "else": []}}]);
    let text = d.to_string().replace("{\"namespace\":\"kv\",\"fields\":{", "{\"namespace\":\"kv\",\"fields\":{\"dir\":7,").replace("\"fields\":{\"key\":", "\"fields\":{\"dir\":7,\"key\":");
    let d: Value = serde_json::from_str(&text).unwrap();
    let dir = common_tmp("emptydir");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "width=1", "--param", "unit=1000000"];
    ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(root.join("kv/7").is_dir());
    assert_eq!(std::fs::read_dir(root.join("kv/7")).unwrap().count(), 0);
    let res = crate::common::results("state", "emptydir");
    ok(&aeiou(&[&["run"], &args[..], &["--results", res.prefix().to_str().unwrap()]].concat()));
    assert!(std::fs::read_dir(root.join("kv/7")).unwrap().count() > 0);
}

/// Three hosts of which two share a root are refused, all of them, with nothing written and no probe
/// left; and so are two whose dataset is refused (RC2 review: rank 0 alone failed, once every file
/// was written).
#[test]
fn a_root_only_some_hosts_share_is_refused_on_every_host() {
    let dir = common_tmp("somehosts");
    let mut d = doc();
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "3"];
    let own = format!("kv={}", dir.join("own/kv").display());
    let got = ranks_after(3, 150, "datagen", &args, &|rank| if rank == 2 { vec!["--endpoint".into(), own.clone()] } else { vec![] });
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("1 of the 2 other hosts see it")), "{got:?}");
    assert!(!root.exists() && !dir.join("own").exists(), "{:?}", snapshot(&root));
    d["datasets"] = json!({"d": {"pattern": "ds/{id}.bin", "count": 4, "layout": "whole", "access": "map", "size": 8192, "seed": 5}});
    std::fs::write(&ast, d.to_string()).unwrap();
    std::fs::create_dir_all(root.join("ds")).unwrap();
    std::fs::write(root.join("ds/stray"), b"x").unwrap();
    let got = two("datagen", &args, &|_| vec![]);
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("is not empty")), "{got:?}");
    assert!(!root.join("kv").exists());
}

/// The progress of a state's fill: its files and bytes in the lines, on one host and of all, and
/// what its writers note (RC2 review: `0/0 files, 0 B written` to the end).
#[test]
fn a_state_s_progress_is_told() {
    let dir = common_tmp("progress");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let place = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let args = |root: &str| ["datagen", ast.to_str().unwrap(), "--root", root, "--replicas", "2", "--param", "bias=2000", "--writers", "1", "--progress-secs", "0.005"].map(String::from);
    let n = table(&plan(2, &[("bias", "2000")])).files.len();
    let bytes: u64 = table(&plan(2, &[("bias", "2000")])).files.values().map(|e| e.size as u64).sum();
    let one = ok(&aeiou(&s(&args(&place("one")))));
    let several = two("datagen", &s(&args(&place("two")))[1..], &|_| vec![]);
    all_ok(&several);
    for out in [&one, &several[0].1] {
        let lines: Vec<&str> = out.lines().filter(|l| l.starts_with("progress ")).collect();
        assert!(lines.iter().any(|l| l.contains(&format!("/{n} files")) && !l.contains(" 0 B written") && !l.ends_with("done")), "{out}");
        assert!(lines.last().unwrap().contains(&format!(": {n}/{n} files, {} written, ", aeiou::dryrun::human_bytes(bytes))), "{out}");
    }
    // tmpfs takes O_DIRECT or not by its kernel: the note is there where it does not
    let held = crate::common::results("state", "notes");
    let shm = held.prefix();
    std::fs::create_dir_all(&shm).unwrap();
    use std::os::unix::fs::OpenOptionsExt;
    let direct = std::fs::OpenOptions::new().write(true).create(true).truncate(true).custom_flags(libc::O_DIRECT).open(shm.join("probe")).is_ok();
    let _ = std::fs::remove_file(shm.join("probe"));
    let o = aeiou(&s(&args(shm.join("root").to_str().unwrap())));
    std::fs::remove_dir_all(&shm).unwrap();
    assert_eq!(ok(&o).contains("O_DIRECT"), !direct);
}

/// Hosts given different `--seed`s would make the shares of two plans: refused at the coordinator
/// (RC2 review: the state was written, and complete under rank 0's seed).
#[test]
fn hosts_of_two_seeds_make_no_state() {
    let dir = common_tmp("seeds");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let got = two("datagen", &[a, "--root", root.to_str().unwrap(), "--replicas", "2"], &|rank| vec!["--seed".into(), (rank + 1).to_string()]);
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("seed")), "{got:?}");
    assert!(!root.exists());
}

/// A run that is killed leaves its order log empty, cut, or short, and datagen resets the state from
/// what it can know, saying so (RC2 review: `not the order log of gpu instance 0: its first line is
/// `` `, and the state could not be reset by any command).
#[test]
fn a_reset_after_a_killed_run() {
    let dir = common_tmp("killedrun");
    let ast = dir.join("toy.ast.json");
    let mut d = doc();
    d["actors"]["gpu"]["body"][0]["timeline"]["order"] = json!("run");
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000", "--param", "meas=2000"];
    let t = table(&plan_of(&d, 2, &[("unit", "1000000"), ("meas", "2000")]));
    let res = crate::common::results("state", "killedrun");
    let prefix = res.prefix();
    ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    // killed once it has issued an op past zero
    let run = [&["run"], &args[..], &["--results", prefix.to_str().unwrap()]].concat();
    let mut kid = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&run).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn().unwrap();
    while snapshot_sizes(&root) == sizes(&t) && kid.try_wait().unwrap().is_none() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    kid.kill().unwrap();
    assert!(!kid.wait().unwrap().success());
    let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
    assert!(out.contains("does not tell all it did"), "{out}");
    holds(&root, &t);
    // whole runs whose logs are then cut as a kill cuts them: nothing, no header, a line's part, and
    // at a line's end, which only the missing report tells
    for cut in ["", "aeiou-ord", "partial", "line"] {
        ok(&aeiou(&run));
        let last = res.runs().pop().unwrap();
        for e in std::fs::read_dir(last.join("order")).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "order") {
                let text = std::fs::read_to_string(&p).unwrap();
                let head: String = text.lines().take(6).map(|l| format!("{l}\n")).collect();
                std::fs::write(&p, match cut { "partial" => format!("{head}12 E"), "line" => head, c => c.to_string() }).unwrap();
            }
        }
        if cut == "line" {
            std::fs::remove_file(last.join("report.json")).unwrap();
        }
        let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        assert!(out.contains("does not tell all it did"), "{cut}: {out}");
        holds(&root, &t);
    }
}

/// A run stopped with an op of one lane still in flight: its order log ends there, and what the other
/// lanes did past it is reset all the same (RC4 review: their files stayed as the run left them, under
/// a manifest that said `complete`, with no word).
#[test]
fn a_reset_after_a_run_stopped_with_an_op_in_flight() {
    use std::os::unix::fs::OpenOptionsExt;
    for posix in ["sync", "io_uring"] {
        let dir = common_tmp("inflight");
        let ast = dir.join("toy.ast.json");
        std::fs::write(&ast, doc().to_string()).unwrap();
        let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
        let args = [a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "unit=1000000"];
        let t = table(&plan(1, &[("unit", "1000000")]));
        let res = crate::common::results("state", "inflight");
        let prefix = res.prefix();
        ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        // lane 0's first file past time zero is a pipe with no reader: its open waits
        let fifo = root.join("kv/0");
        assert!(!t.files.contains_key("kv/0"));
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o644) }, 0);
        let run = [&["run"], &args[..], &["--results", prefix.to_str().unwrap(), "--posix", posix]].concat();
        let mut kid = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&run).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn().unwrap();
        // until lane 1 has made files the state has not, past that open in planned order
        while !root.join("kv/101").exists() {
            assert!(kid.try_wait().unwrap().is_none(), "the run ended before it was stopped");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(unsafe { libc::kill(kid.id() as i32, libc::SIGTERM) }, 0);
        std::thread::sleep(std::time::Duration::from_millis(200));
        // the open's reader, for the run to end
        let reader = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();
        assert_eq!(kid.wait().unwrap().code(), Some(143), "{posix}");
        drop(reader);
        std::fs::remove_file(&fifo).unwrap();
        let out = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        assert!(!out.contains("does not tell all it did"), "{posix}: {out}");
        holds(&root, &t);
    }
}

/// Private roots that changed hands, by a swap of the hosts' ranks, by a rotation, or made whole by
/// one host before, hold after a datagen what their new rank's instances have, and no more (RC2
/// review: each kept the other rank's files too).
#[test]
fn a_private_root_that_changes_rank_is_rid_of_the_old_one_s() {
    let dir = common_tmp("swapped");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let a = ast.to_str().unwrap();
    let at = |i: i64| dir.join(format!("own{i}/kv"));
    let p = plan(2, &[]);
    let args = [a, "--root", dir.to_str().unwrap(), "--replicas", "2"];
    let ep = |i: i64| vec!["--endpoint".to_string(), format!("kv={}", at(i).display())];
    let held = |i: i64, instance: i64| {
        let want: HashSet<String> = table(&p).files.into_keys().filter(|f| f["kv/".len()..].parse::<i64>().unwrap() / 1000 == instance).collect();
        let got: HashSet<String> = snapshot(at(i).parent().unwrap()).into_keys().collect();
        assert_eq!(got, want, "root {i} for instance {instance}");
    };
    // one host's datagen makes every instance's files at root 0, then two hosts have one each
    ok(&aeiou(&[&["datagen"], &args[..], &["--endpoint", &ep(0)[1]]].concat()));
    all_ok(&two("datagen", &args, &ep));
    (held(0, 0), held(1, 1));
    all_ok(&two("datagen", &args, &|rank| ep(1 - rank)));
    (held(1, 0), held(0, 1));
    all_ok(&two("datagen", &args, &ep));
    (held(0, 0), held(1, 1));
}

/// Two hosts each with a root of its own at the same name (G3 on node-local flash): each host
/// writes its root's manifest; the run on the same hosts and ranks checks them; a run that would
/// read another host's root is refused, and so is one over roots of two fills.
#[test]
fn two_hosts_each_own_a_root() {
    let dir = common_tmp("private");
    let ast = dir.join("toy.ast.json");
    std::fs::write(&ast, doc().to_string()).unwrap();
    let a = ast.to_str().unwrap().to_string();
    let r = dir.join("root").to_str().unwrap().to_string();
    let own = |rank: i64| dir.join(format!("local{rank}"));
    let ep = move |rank: i64| vec!["--endpoint".to_string(), format!("kv={}", own(rank).display())];
    let res = crate::common::results("state", "private");
    let prefix = res.prefix().to_str().unwrap().to_string();
    let dg: Vec<String> = vec![a.clone(), "--root".into(), r.clone(), "--replicas".into(), "2".into(), "--param".into(), "unit=1000000".into()];
    let mut run = dg.clone();
    run.extend(["--results".into(), prefix.clone()]);
    for rank in 0..2 {
        std::fs::create_dir_all(own(rank)).unwrap();
    }
    let got = two("datagen", &s(&dg), &ep);
    all_ok(&got);
    assert!(got[0].1.contains("rank 0's own"), "{}", got[0].1);
    for rank in 0..2 {
        let m: Value = serde_json::from_str(&std::fs::read_to_string(own(rank).join(state::MANIFEST)).unwrap()).unwrap();
        assert_eq!((m["shared"].as_bool(), m["rank"].as_i64(), m["files"].as_u64()), (Some(false), Some(rank), Some(3)), "{m}");
    }
    // the other host's root: refused
    let swapped = move |rank: i64| vec!["--endpoint".to_string(), format!("kv={}", own(1 - rank).display())];
    let got = two("run", &s(&run), &swapped);
    assert!(got.iter().any(|(ok, out)| !ok && out.contains("not this host's")), "{got:?}");
    let got = two("run", &s(&run), &ep);
    all_ok(&got);
    assert!(got[0].1.contains("marked dirty") && got[1].1.contains("marked dirty"), "each host marks its own");
    // reset on both; then rank 1's root alone made again by another datagen: two fills
    all_ok(&two("datagen", &s(&dg), &ep));
    let other = common_tmp("private2");
    std::fs::create_dir_all(other.join("x")).unwrap();
    let ep2 = |rank: i64| vec!["--endpoint".to_string(), format!("kv={}", if rank == 0 { other.join("x") } else { dir.join("local1") }.display())];
    // rank 0's root made again by another datagen alone, beside rank 1's of the first
    all_ok(&two("datagen", &s(&dg), &ep2));
    let got = two("run", &s(&run), &ep);
    assert!(got.iter().any(|(ok, out)| !ok && out.contains("state_fills")), "{got:?}");
}

/// A state moved to another `--compress` is written again: its files' bytes are the ratio's, not
/// only its manifest (RC3 review: every file at one size and seed was given its times only, and a
/// run at the new ratio took it).
#[test]
fn a_state_moved_to_another_compression_is_written_again() {
    let p = plan(1, &[]);
    let make = |root: &Path, compress: u64| {
        let endpoints = aeiou::endpoint::Endpoints::default();
        let place = Place { root, endpoints: &endpoints, writers: 2, compress };
        state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut std::io::sink()).unwrap_or_else(|e| panic!("{e:#}")).lines
    };
    let bytes = |root: &Path| snapshot(root).into_iter().map(|(p, s)| (p, (s.0, s.1))).collect::<BTreeMap<_, _>>();
    let (moved, fresh) = (common_tmp("ratio"), common_tmp("ratiofresh"));
    make(&moved, 1);
    make(&fresh, 4);
    let lines = make(&moved, 4);
    assert_eq!(bytes(&moved), bytes(&fresh), "{lines:?}");
    assert_eq!(manifest(&moved)["plan"]["compress"], 4);
    // at one ratio nothing is written, and back at the first the bytes are its own
    assert!(make(&moved, 4)[0].contains("0 written"));
    make(&moved, 1);
    holds(&moved, &table(&p));
}

/// A dirty state an earlier aeiou made of instances that share names is reset, the run's order log
/// gone or cut (RC3 review: "no entry found for key").
#[test]
fn a_dirty_state_of_an_earlier_aeiou_is_reset() {
    let p = plan_of(&sharing(), 2, &[]);
    let root = common_tmp("earlierdirty");
    let run = common_tmp("earlierrun");
    std::fs::create_dir_all(run.join("order")).unwrap();
    for a in 0..2 {
        std::fs::write(aeiou::order::path(&run.join("order"), "gpu", a), format!("aeiou-order 2 gpu {a}\n0")).unwrap();
    }
    for dir in ["/nowhere", run.to_str().unwrap()] {
        make(&p, &root);
        let mut old = manifest(&root);
        old["aeiou_state"] = json!(1);
        std::fs::write(root.join("kv").join(state::MANIFEST), old.to_string()).unwrap();
        std::fs::write(root.join("kv").join(state::DIRTY), json!({ "run": dir }).to_string()).unwrap();
        make(&p, &root);
        holds(&root, &table(&p));
        assert!(!root.join("kv").join(state::DIRTY).exists());
    }
}

/// An instance that issues no op leaves no order log: the run's replay walks it as it was, and its
/// reset reads the run whole (RC3 review: the one was refused, "No such file or directory", and the
/// other took the log for a cut one). A log that is lost is still no idle instance's.
#[test]
fn a_run_with_an_idle_instance_is_replayed_and_reset() {
    let fp = |out: &str| out.lines().find(|l| l.starts_with("fingerprint ")).and_then(|l| l.split(' ').nth(1)).unwrap_or_else(|| panic!("{out}")).to_string();
    // of two instances, one works, then none does
    for busy in [0, 9] {
        let dir = common_tmp("idle");
        let ast = dir.join("toy.ast.json");
        let mut d = doc();
        let body = d.pointer_mut("/actors/gpu/body/0/timeline/body").unwrap();
        *body = json!([{"cond": {"if": {"eq": [{"actor": "id"}, busy]}, "then": body.clone()}}]);
        std::fs::write(&ast, d.to_string()).unwrap();
        let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
        let args = [a, "--root", root.to_str().unwrap(), "--replicas", "2", "--param", "unit=1000000"];
        let res = crate::common::results("state", "idle");
        ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        let ran = ok(&aeiou(&[&["run"], &args[..], &["--results", res.prefix().to_str().unwrap()]].concat()));
        let run = res.run();
        let replay = || aeiou(&["dry-run", a, "--replicas", "2", "--param", "unit=1000000", "--order", run.to_str().unwrap()]);
        let again = ok(&replay());
        assert_eq!(fp(&again), fp(&ran), "{again}\n{ran}");
        let reset = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        assert!(!reset.contains("does not tell") && !reset.contains("which is not there"), "{reset}");
        if busy == 0 {
            holds(&root, &table(&plan_of(&d, 2, &[("unit", "1000000")])));
            let log = aeiou::order::path(&run.join("order"), "gpu", 0);
            std::fs::remove_file(&log).unwrap();
            let lost = replay();
            assert!(!lost.status.success() && String::from_utf8_lossy(&lost.stderr).contains("gpu.0.order"), "{}", String::from_utf8_lossy(&lost.stderr));
            std::fs::write(root.join("kv").join(state::DIRTY), json!({ "run": run }).to_string()).unwrap();
            let reset = ok(&aeiou(&[&["datagen"], &args[..]].concat()));
            assert!(reset.contains("does not tell all it did") && reset.contains("gpu.0.order"), "{reset}");
        }
    }
}

/// Of two runs that both found a state clean one is refused, and the marker of the other stays (RC5
/// review: the one that failed removed it, and the state the other changed passed as clean); one
/// that comes to mark a state changed since its check is refused too.
#[test]
fn of_two_runs_of_one_state_one_marks_it() {
    let p = plan(1, &[]);
    let root = common_tmp("tworuns");
    make(&p, &root);
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let check = || state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap();
    let (first, second) = (check(), check());
    let dirty = root.join("kv").join(state::DIRTY);
    let mut marked = state::mark(&first, 0, Some(Path::new("/results/first"))).unwrap();
    let was = std::fs::read(&dirty).unwrap();
    let refused = || state::mark(&second, 0, Some(Path::new("/results/second"))).err().map(|e| format!("{e:#}")).unwrap();
    let e = refused();
    assert!(e.contains("kv: in use by `aeiou run` on "), "{e}");
    assert_eq!(std::fs::read(&dirty).unwrap(), was, "the first run's marker stays");
    marked.started();
    // while it runs no datagen resets it, and a third run's check says who is at work there
    let e = state::make(p.loaded, p.cfg, p.model, &place, 1, 0, 0, &mut std::io::sink()).err().map(|e| format!("{e:#}")).unwrap_or_default();
    assert!(e.contains("kv: in use by `aeiou run` on "), "{e}");
    let e = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).err().map(|e| format!("{e:#}")).unwrap_or_default();
    assert!(e.contains("kv: in use by `aeiou run` on "), "{e}");
    marked.still_held().unwrap();
    drop(marked);
    let e = refused();
    assert!(e.contains("changed by another command since this run checked it"), "{e}");
    assert_eq!(std::fs::read(&dirty).unwrap(), was);
    assert!(!root.join("kv").join(aeiou::claim::CLAIM).exists());
}

/// A datagen beside a run of the state is refused, the run's end unlike (RC5 review: it reset the
/// state under the run, whose changes after it stayed under a `complete` manifest with no marker).
/// Taken over by hand all the same, the run is invalid and the state is dirty at its end.
#[test]
fn a_state_is_not_reset_under_a_live_run() {
    let dir = common_tmp("livereset");
    let ast = dir.join("toy.ast.json");
    let mut d = doc();
    // the run does not end before a file this test makes is there
    let go = dir.join("go");
    d["ast"] = json!("0.41");
    d["actors"]["held"] = json!({"count": 1, "body": [{"hook": {"name": "sync", "scope": "run"}}]});
    std::fs::write(&ast, d.to_string()).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let args = [a, "--root", root.to_str().unwrap(), "--replicas", "1", "--param", "unit=1000000"];
    let kv = root.join("kv");
    let res = crate::common::results("state", "livereset");
    for by_hand in [false, true] {
        let _ = std::fs::remove_file(&go);
        ok(&aeiou(&[&["datagen"], &args[..]].concat()));
        let hook = format!("sync=touch {0}.at; while [ ! -e {0} ]; do sleep 0.01; done", go.display());
        let at = dir.join("go.at");
        let _ = std::fs::remove_file(&at);
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").args(args).args(["--hook", &hook, "--results", res.prefix().to_str().unwrap()]).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        let t = std::time::Instant::now();
        while !at.exists() {
            assert!(t.elapsed() < std::time::Duration::from_secs(60));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let o = aeiou(&[&["datagen"], &args[..]].concat());
        let e = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success() && e.contains("kv: in use by `aeiou run` on ") && e.contains(&format!("pid {}, begun ", run.id())), "{e}");
        assert!(kv.join(state::DIRTY).exists());
        if by_hand {
            // what a datagen begun after the refusal's command leaves
            std::fs::remove_file(kv.join(aeiou::claim::CLAIM)).unwrap();
            std::fs::remove_file(kv.join(state::DIRTY)).unwrap();
        }
        std::fs::write(&go, "").unwrap();
        let o = run.wait_with_output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert_eq!((o.status.success(), e.contains("was taken over while this run was at work")), (!by_hand, by_hand), "{e}");
        assert!(kv.join(state::DIRTY).exists() && !kv.join(aeiou::claim::CLAIM).exists());
    }
}

/// A root that cannot be marked leaves none marked: no op was issued (RC3 review: the first of two
/// stayed dirty, and the next run was refused until a datagen).
#[test]
fn a_marking_that_fails_is_taken_back() {
    let (p, root) = two_roots();
    make(&p, &root);
    let endpoints = aeiou::endpoint::Endpoints::default();
    let place = Place { root: &root, endpoints: &endpoints, writers: 1, compress: 1 };
    let roots = state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0).unwrap();
    // the marker's temporary name, taken by a directory
    let taken = root.join("kv/.aeiou-state.tmp");
    std::fs::create_dir(&taken).unwrap();
    assert!(state::mark(&roots, 0, None).is_err());
    std::fs::remove_dir(&taken).unwrap();
    assert!(!root.join("ks").join(state::DIRTY).exists());
    let checked = || state::check(p.loaded, p.cfg, p.model, &place, 1, 0, 0);
    assert_eq!(checked().unwrap().len(), 2);
    // nor does a failure between the marking and the gate; from the gate on the markers stay
    let marked = state::mark(&roots, 0, None).unwrap();
    assert!(checked().is_err() && marked.roots.len() == 2);
    drop(marked);
    assert_eq!(checked().unwrap().len(), 2);
    state::mark(&roots, 0, None).unwrap().started();
    assert!(checked().is_err());
}
/// A timeline of run order that has no op, or none at all in it, leaves no order log, and the run is
/// replayed as it was, with the ops its actor has around the timeline (RC3 review: `--order` was
/// refused, "No such file or directory").
#[test]
fn a_run_whose_timeline_is_empty_is_replayed() {
    let fp = |out: &str| out.lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string).unwrap_or_else(|| panic!("{out}"));
    let f = json!({"ref": "f"});
    let write = [json!({"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"actor": "id"}}}}}}), json!({"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}), json!({"close": {"file": f}}), json!({"stat": {"file": f}})];
    for (what, around, body) in [("empty", &write[..0], json!([])), ("empty, with ops before it", &write[..], json!([])), ("only computing", &write[..], json!([{"compute": {"ns": 5}}]))] {
        let dir = common_tmp("empty");
        let ast = dir.join("t.ast.json");
        let mut all = around.to_vec();
        all.push(json!({"timeline": {"name": "tl", "order": "run", "body": body}}));
        let d = json!({"ast": "0.36", "name": "t", "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 2}}, "actors": {"a": {"body": all}}});
        std::fs::write(&ast, d.to_string()).unwrap();
        let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
        for posix in ["sync", "io_uring"] {
            let res = crate::common::results("state", "empty");
            let ran = ok(&aeiou(&["run", a, "--root", root.to_str().unwrap(), "--replicas", "2", "--posix", posix, "--clean-namespaces", "--results", res.prefix().to_str().unwrap()]));
            assert!(!aeiou::order::path(&res.run().join("order"), "a", 0).exists(), "{what}: an op was fed");
            let again = ok(&aeiou(&["dry-run", a, "--replicas", "2", "--order", res.run().to_str().unwrap()]));
            assert_eq!(fp(&again), fp(&ran), "{what}, {posix}: {again}\n{ran}");
        }
    }
}


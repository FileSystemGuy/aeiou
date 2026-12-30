//! A timeline whose order follows the run (contract 0.30, `order: "run"`; `DESIGN_REVIEW.md`
//! §3.100, the note "The planner fed by the run: designed and approved"; brief item 83 (i)),
//! under a simulated clock and storage: a lane's clock after an op is the op's completion, so
//! what a cache holds when a lane asks follows the storage's latency; the log of the fed
//! clocks, replayed, makes the same walk; a walk nobody feeds is the planned walk.

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::exec::{simulate, simulate_fed, simulate_fed_answering, Simulated, TimelineOpts};
use aeiou::plan::{Plan, Planned, Record};
use serde_json::{json, Value};

fn model_of(doc: String) -> &'static Model<'static> {
    let cfg = Box::leak(Box::new(Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let loaded = aeiou::load_str(&crate::common::bound_once_text(&doc)).unwrap_or_else(|e| panic!("{e:#}"));
    let ast = Box::leak(Box::new(loaded.ast));
    let params = Box::leak(Box::new(Params::new(ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(ast, cfg, params).unwrap()))
}

fn doc(order: Option<&str>, body: Value) -> String {
    let mut tl = crate::common::bound_once(json!({"name": "tl",
        "caches": [{"name": "t", "order": [{"cached": "stored"}], "capacity": 8, "full": "skip"}],
        "workers": [{"name": "w", "lanes": 1, "staging": 8192}], "body": body}));
    if let Some(o) = order {
        tl["order"] = json!(o);
    }
    json!({"ast": if order == Some("run") { "0.36" } else { "0.36" }, "name": "t",
           "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 1000, "size": {"const": 1}, "seed": 1}},
           "actors": {"gpu": {"count": 1, "body": [{"timeline": tl}]}}}).to_string()
}

fn stat(id: Value) -> Value {
    json!({"stat": {"file": {"file": {"dataset": "d", "id": id}}}})
}

fn compute(ns: Value) -> Value {
    json!({"compute": {"ns": ns}})
}

/// A store of three keys in cache `t`, binding how many it found there.
fn lk(bind: &str) -> Value {
    json!({"store": {"cache": "t", "present": "touch", "found": bind,
        "keys": {"index": "j", "from": 0, "count": 3, "key": {"chunk_key": {"seq": {"shared": {"id": 1, "n": 3}}, "chunk": {"index": "j"}, "per": 1}}}}})
}

/// Two lanes, the second starting 10 ns after the first: each issues a `stat` of its index,
/// stores the same three keys, and issues a `stat` of 100 times its index, plus 100, plus what
/// its store found: `d/100` and `d/203` when lane 0 stores first, `d/103` and `d/200` when lane
/// 1 does.
fn two_lanes() -> Value {
    json!([{"parallel": {"index": "w", "width": 2, "body": [
        compute(json!({"mul": [{"index": "w"}, 10]})),
        stat(json!({"index": "w"})),
        lk("h"),
        stat(json!({"add": [{"add": [100, {"mul": [{"index": "w"}, 100]}]}, {"ref": "h"}]})),
    ]}}])
}

/// A `stat` of `d/0` takes 100 ns, every other op 1.
fn slow_first(r: &Record, _now: i64) -> i64 {
    if &*r.path == "d/0" { 100 } else { 1 }
}

fn paths(ops: &[Simulated]) -> Vec<String> {
    let mut v: Vec<String> = ops.iter().map(|o| o.record.path.to_string()).collect();
    v.sort();
    v
}

fn fed(body: Value, latency: impl FnMut(&Record, i64) -> i64) -> (Vec<Simulated>, Vec<i64>) {
    let mut p = Plan::new(model_of(doc(Some("run"), body)), "gpu", 0, 1);
    let (ops, _, log) = simulate_fed(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, latency).unwrap_or_else(|e| panic!("{e:#}"));
    (ops, log)
}

/// The ops of the walk given the log, in planned order: (path, planned time).
fn replay(body: Value, log: &[i64]) -> Vec<(String, i64)> {
    let mut p = Plan::new(model_of(doc(Some("run"), body)), "gpu", 0, 1);
    let mut it = log.to_vec().into_iter();
    p.order_from_log(Box::new(move || it.next().map(Into::into).ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    let mut out = Vec::new();
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            out.push((r.path.to_string(), r.plan));
        }
    }
    out
}

/// Planned order keeps the plan's cache state whatever the storage's latency: lane 0 stores
/// first, at its planned instant, though its `stat` has not completed.
#[test]
fn a_planned_timeline_ignores_the_runs_latency() {
    for order in [None, Some("plan")] {
        let mut p = Plan::new(model_of(doc(order, two_lanes())), "gpu", 0, 1);
        let (ops, _) = simulate(&mut p, 1_000_000_000, slow_first).unwrap();
        assert_eq!(paths(&ops), ["d/0", "d/1", "d/100", "d/203"], "{order:?}");
    }
}

/// A timeline of run order nobody feeds is walked as the plan: the dry run of today.
#[test]
fn an_unfed_walk_of_a_run_ordered_timeline_is_the_planned_walk() {
    let mut p = Plan::new(model_of(doc(Some("run"), two_lanes())), "gpu", 0, 1);
    let (ops, _) = simulate(&mut p, 1_000_000_000, slow_first).unwrap();
    assert_eq!(paths(&ops), ["d/0", "d/1", "d/100", "d/203"]);
}

/// Fed by the run, lane 0's store waits for its slow `stat`, so lane 1 stores first and lane 0
/// finds the keys there; the demand, each lane's first `stat`, is the same.
#[test]
fn a_fed_lane_steps_at_its_ops_completion() {
    let (ops, _) = fed(two_lanes(), slow_first);
    assert_eq!(paths(&ops), ["d/0", "d/1", "d/103", "d/200"]);
    let at = |p: &str| ops.iter().find(|o| &*o.record.path == p).map(|o| (o.record.plan, o.issued, o.completed)).unwrap();
    assert_eq!(at("d/0"), (0, 0, 100));
    assert_eq!(at("d/1"), (10, 10, 11));
    assert_eq!(at("d/200"), (11, 11, 12));
    // lane 0's next op is planned at its `stat`'s completion and issued then: no lag is added
    assert_eq!(at("d/103"), (100, 100, 101));
}

/// On storage that answers at once the fed walk is the planned walk.
#[test]
fn a_fed_walk_on_storage_of_no_latency_is_the_planned_walk() {
    let (ops, log) = fed(two_lanes(), |_, _| 0);
    assert_eq!(paths(&ops), ["d/0", "d/1", "d/100", "d/203"]);
    assert_eq!(log, [0, 0, 0, 0]);
}

/// The log is one number an op in planned order, the fed clock less the op's planned time;
/// a walk given it plans the same ops at the same times as the run it came from.
#[test]
fn the_log_replays_the_run() {
    let (ops, log) = fed(two_lanes(), slow_first);
    assert_eq!(log.len(), 4);
    let mut ran: Vec<(u64, String, i64)> = ops.iter().map(|o| (o.record.seq, o.record.path.to_string(), o.record.plan)).collect();
    ran.sort();
    let ran: Vec<(String, i64)> = ran.into_iter().map(|(_, p, t)| (p, t)).collect();
    assert_eq!(replay(two_lanes(), &log), ran);
    assert_eq!(ran, [("d/0".to_string(), 0), ("d/1".to_string(), 10), ("d/200".to_string(), 11), ("d/103".to_string(), 100)]);
}

/// A log shorter than the walk is refused, not padded.
#[test]
fn a_log_shorter_than_the_walk_is_refused() {
    let (_, log) = fed(two_lanes(), slow_first);
    let mut p = Plan::new(model_of(doc(Some("run"), two_lanes())), "gpu", 0, 1);
    let mut it = log[..2].to_vec().into_iter();
    p.order_from_log(Box::new(move || it.next().map(Into::into).ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    let e = loop {
        match p.next() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("walked"),
            Err(e) => break format!("{e:#}"),
        }
    };
    assert!(e.contains("the order log ended before the walk"), "{e}");
}

/// Two completions fed at one instant keep the order they were fed in on replay: the planner
/// never feeds a clock at or below one the walk has stepped at.
#[test]
fn equal_completions_replay_in_the_order_they_ran() {
    // both lanes start at 0 (no compute apart), every op takes 5: completions tie throughout
    let body = json!([{"parallel": {"index": "w", "width": 3, "body": [
        stat(json!({"index": "w"})), lk("h"), stat(json!({"add": [{"add": [100, {"mul": [{"index": "w"}, 100]}]}, {"ref": "h"}]})),
        lk("g"), stat(json!({"add": [{"add": [500, {"mul": [{"index": "w"}, 100]}]}, {"ref": "g"}]}))]}}]);
    let (ops, log) = fed(body.clone(), |_, _| 5);
    let mut ran: Vec<(u64, String, i64)> = ops.iter().map(|o| (o.record.seq, o.record.path.to_string(), o.record.plan)).collect();
    ran.sort();
    let ran: Vec<(String, i64)> = ran.into_iter().map(|(_, p, t)| (p, t)).collect();
    assert_eq!(replay(body, &log), ran);
}

/// Bodies submitted to one worker lane are walked one after another under run order, each
/// from the later of its submission and the end of the one before, as the executor issues
/// them: the second body is planned when the first, which a slow op holds back, has ended.
#[test]
fn a_worker_lanes_bodies_are_walked_one_after_another() {
    let body = json!([{"parallel": {"index": "w", "width": 2, "join": false, "body": [
        compute(json!({"mul": [{"index": "w"}, 10]})),
        {"submit": {"workers": "w", "body": [
            stat(json!({"index": "w"})), stat(json!({"add": [100, {"mul": [{"index": "w"}, 100]}]}))]}},
    ]}}]);
    let (ops, log) = fed(body.clone(), slow_first);
    assert_eq!(paths(&ops), ["d/0", "d/1", "d/100", "d/200"]);
    let at = |p: &str| ops.iter().find(|o| &*o.record.path == p).map(|o| (o.record.plan, o.issued)).unwrap();
    assert_eq!(at("d/100"), (100, 100));
    // lane 0's body holds the one worker lane until 101; lane 1's starts then, not at 10
    assert_eq!(at("d/1"), (101, 101));
    assert_eq!(at("d/200"), (102, 102));
    assert_eq!(replay(body, &log), [("d/0".to_string(), 0), ("d/100".to_string(), 100), ("d/1".to_string(), 101), ("d/200".to_string(), 102)]);
}

/// The validator knows the key: a timeline's `order` is `plan` or `run`; a document below the
/// floor (contract 0.32 since item 85, where `order` was 0.30's) is refused whatever it holds.
#[test]
fn the_order_key_is_checked() {
    let bad = doc(Some("run"), json!([])).replace("\"run\"", "\"clock\"");
    assert!(aeiou::load_str(&bad).is_err());
    let low = doc(Some("run"), json!([])).replace("\"0.36\"", "\"0.31\"");
    let e = format!("{:#}", aeiou::load_str(&low).err().expect("refused"));
    assert!(e.contains("0.36"), "{e}");
    // `order: "plan"` is the default spelled out, which the floor's documents may carry
    let plan = doc(Some("plan"), json!([]));
    aeiou::load_str(&plan).unwrap_or_else(|e| panic!("{e:#}"));
}

/// A completion the planner sees late is fed past the clock the walk has reached, so the walk
/// that follows is the one a replay of the fed clocks makes.
#[test]
fn a_completion_seen_late_is_fed_past_the_walks_clock() {
    let body = json!([{"parallel": {"index": "w", "width": 3, "body": [
        compute(json!({"mul": [{"index": "w"}, 10]})), stat(json!({"index": "w"})), lk("h"),
        stat(json!({"add": [{"add": [100, {"mul": [{"index": "w"}, 100]}]}, {"ref": "h"}]}))]}}]);
    let mut p = Plan::new(model_of(doc(Some("run"), body)), "gpu", 0, 1);
    p.order_from_run();
    p.set_bound(50);
    let mut seqs = Vec::new();
    while let Some(x) = p.next().unwrap() {
        if let Planned::Op(r) = x {
            seqs.push((r.seq, r.plan));
        }
    }
    // the three lanes' first ops are out, at 0, 10, and 20; the walk waits on them
    assert_eq!(seqs, [(0, 0), (1, 10), (2, 20)]);
    assert_eq!(p.waiting(), Some(None));
    // lane 1's completed at 15 and lane 0's at 12, both seen after the walk stepped at 20
    assert_eq!(p.feed(1, 15, None).unwrap(), 21);
    assert_eq!(p.feed(0, 12, None).unwrap(), 21);
    let mut next = Vec::new();
    while let Some(x) = p.next().unwrap() {
        if let Planned::Op(r) = x {
            next.push((r.path.to_string(), r.plan));
        }
    }
    // at one clock the lanes go by their keys, lane 0 first, whichever was fed first
    assert_eq!(next, [("d/100".to_string(), 21), ("d/203".to_string(), 21)]);
    // a lane is not stepped before the wall clock reaches its clock
    assert_eq!(p.feed(2, 60, None).unwrap(), 60);
    assert!(p.next().unwrap().is_none());
    assert_eq!(p.waiting(), Some(Some(60)));
}

/// The two-adapter KV abstract's case with its timeline's order set to `run`, at
/// `AEIOU_TEST_SESSIONS` sessions (2 unless set), its tiers made small.
fn kv_model(order_run: bool) -> &'static Model<'static> {
    kv_model_of("lmcache_local_disk_tiered_g4", "agentx-tiered-g4", order_run)
}

fn kv_model_of(name: &str, case: &str, order_run: bool) -> &'static Model<'static> {
    // tiers small enough that two sessions load and evict: 8, 12, and 16 GiB
    kv_model_tiers(name, case, order_run, 8 << 30, 16 << 30)
}

fn kv_model_tiers(name: &str, case: &str, order_run: bool, g2: i64, g3: i64) -> &'static Model<'static> {
    fn set(v: &mut Value) {
        match v {
            Value::Object(m) => {
                if let Some(t) = m.get_mut("timeline").filter(|t| t.get("body").is_some()) {
                    t["order"] = json!("run");
                }
                m.values_mut().for_each(set);
            }
            Value::Array(a) => a.iter_mut().for_each(set),
            _ => {}
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workloads/kvcache/lmcache-local-disk");
    let lock: Value = serde_json::from_str(&std::fs::read_to_string(root.join(format!("cases/{case}/case.lock.json"))).unwrap()).unwrap();
    let sessions = std::env::var("AEIOU_TEST_SESSIONS").unwrap_or_else(|_| "2".into());
    let mut overrides: Vec<(String, String)> = lock["runs"][0]["params"].as_object().unwrap().iter()
        .filter(|(k, _)| !aeiou::validate::RESERVED.contains(&k.as_str())) // the scale is the runner's, never a --param (contract 0.32)
        .map(|(k, v)| (k.clone(), v.as_object().unwrap().values().next().unwrap().to_string())).collect();
    overrides.push(("sessions_copy".into(), sessions));
    for (k, v) in [("g1_bytes", 64i64 << 30), ("g2_bytes", g2), ("g3_bytes", g3)] {
        overrides.retain(|(n, _)| n != k);
        overrides.push((k.into(), v.to_string()));
    }
    // the seed: these small tiers' G1, about 524K tokens, cannot hold the longest prompt the
    // generator may draw (989,824 tokens), and at some seeds a session's lookup is refused as one
    // that can never fit (2026-12-01, DESIGN_REVIEW.md §3.100, "Stage 1 built"); seed 0 is one of
    // them since item 84 moved the abstract's sites, and this test is of run order, not of that;
    // seed 1 too since item 83 (e) (2026-12-05) moved the sessions, so seed 3
    let cfg = Box::leak(Box::new(Config { seed: 3, replicas: 1, overrides, sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(root.join(format!("{name}.ast.json"))).unwrap()).unwrap();
    if order_run {
        set(&mut doc);                  // its version the abstract's own: 0.34 since its answers (V39)
    }
    let loaded = aeiou::load_str(&doc.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    let ast = Box::leak(Box::new(loaded.ast));
    let params = Box::leak(Box::new(Params::new(ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(ast, cfg, params).unwrap()))
}

/// Storage that answers as a file system does (contract 0.34, the storage's answers): it holds
/// what was created or renamed into place and not unlinked since, empty at the start; a `stat`,
/// an `open` that expects `ENOENT`, or an `unlink` of a name it lacks answers `ENOENT`; an `open`
/// that does not expect it creates the name. Answered at completion, in completion order.
fn file_system() -> impl FnMut(&Record) -> Option<&'static str> {
    use aeiou::vm::OpKind;
    let mut held = std::collections::HashSet::<std::sync::Arc<str>>::new();
    move |r: &Record| {
        let absent = !held.contains(&r.path);
        let enoent = r.expect.iter().any(|e| e == "ENOENT");
        match r.kind {
            OpKind::Stat if absent && enoent => return Some("ENOENT"),
            OpKind::Open if absent && enoent => return Some("ENOENT"),
            OpKind::Open => {
                held.insert(r.path.clone());
            }
            OpKind::Unlink if absent && enoent => return Some("ENOENT"),
            OpKind::Unlink => {
                held.remove(&r.path);
            }
            OpKind::Rename => {
                held.remove(&r.path);
                held.insert(r.path2.clone().expect("a rename names its target"));
            }
            _ => {}
        }
        None
    }
}

/// How many ops of each (kind, path, offset, length).
fn multiset<'x>(ops: impl Iterator<Item = &'x Record>) -> std::collections::BTreeMap<(String, String, i64, i64), usize> {
    let mut m = std::collections::BTreeMap::new();
    for r in ops {
        *m.entry((r.kind.name().to_string(), r.path.to_string(), r.offset, r.len)).or_default() += 1;
    }
    m
}

fn by_kind(m: &std::collections::BTreeMap<(String, String, i64, i64), usize>) -> std::collections::BTreeMap<String, usize> {
    let mut k = std::collections::BTreeMap::new();
    for ((kind, ..), n) in m {
        *k.entry(kind.clone()).or_default() += n;
    }
    k
}

/// The KV abstract under run order. On storage that answers at once it is asked the ops of
/// the plan. On storage with latency its loads, stores, and unlinks differ, and a walk given
/// the run's log plans the ops the run issued, each at the time the run planned it. Since
/// contract 0.34 the G4 adapter's ops are steered by the storage's answers, so the storage is
/// a file system's (`file_system`), whose answers at no latency are the ones the plan assumed.
#[test]
fn the_kv_abstract_under_run_order() {
    let mut planned = Vec::new();
    let mut p = Plan::new(kv_model(false), "node", 0, 1);
    while let Some(x) = p.next().unwrap() {
        if let Planned::Op(r) = x {
            planned.push(r);
        }
    }
    let planned = multiset(planned.iter());
    let opts = TimelineOpts { keep_going: true, ..Default::default() };

    let mut p = Plan::new(kv_model(true), "node", 0, 1);
    let (ops, _, log) = simulate_fed_answering(&mut p, &opts, |_, _| 0, file_system()).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(log.iter().all(|d| d.delta == 0));
    assert_eq!(by_kind(&multiset(ops.iter().map(|o| &o.record))), by_kind(&planned));
    assert!(multiset(ops.iter().map(|o| &o.record)) == planned, "storage of no latency is asked the plan's ops");

    // a read of a chunk takes 500 ms, every other op 100 µs
    let slow = |r: &Record, _: i64| if r.kind == aeiou::vm::OpKind::Read { 500_000_000 } else { 100_000 };
    let t0 = std::time::Instant::now();
    let mut p = Plan::new(kv_model(true), "node", 0, 1);
    let (ops, st, log) = simulate_fed_answering(&mut p, &opts, slow, file_system()).unwrap_or_else(|e| panic!("{e:#}"));
    let ran = multiset(ops.iter().map(|o| &o.record));
    eprintln!("{} ops fed in {:.1} s; planned {:?}; run {:?}; lateness max {} ns", ops.len(), t0.elapsed().as_secs_f64(), by_kind(&planned), by_kind(&ran), st.late_max_ns);
    // no lane carries a lag from one request to the next: its plan holds what the run did
    let d: Vec<i64> = st.spans["ttft"].iter().map(|x| x.1).collect();
    eprintln!("ttft: {} of them, D sum {} ms, max {} ms", d.len(), d.iter().sum::<i64>() / 1_000_000, d.iter().max().unwrap() / 1_000_000);
    assert_eq!(st.lag.iter().max(), Some(&0));
    // so none is reported of its lanes, which are counted apart (2026-12-29, RC3)
    assert!(st.body_lag.is_empty() && st.unlagged > 0, "{:?} {}", st.body_lag, st.unlagged);
    // the log holds the timeline's ops: all but the node's `mkdir` of its G3 directory, before it
    let outside = ops.iter().filter(|o| o.record.kind == aeiou::vm::OpKind::Mkdir).count();
    assert_eq!(outside, 1);
    assert_eq!(log.len(), ops.len() - outside);
    assert!(ops.iter().all(|o| o.completed >= o.issued && o.issued >= o.record.plan));
    assert!(ran != planned, "with latency the cache-dependent ops differ from the plan's");

    let mut p = Plan::new(kv_model(true), "node", 0, 1);
    let mut it = log.clone().into_iter();
    p.order_from_log(Box::new(move || it.next().map(Into::into).ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    let mut again = Vec::new();
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            again.push(r);
        }
    }
    let mut by_seq: Vec<&Record> = ops.iter().map(|o| &o.record).collect();
    by_seq.sort_by_key(|r| r.seq);
    assert_eq!(again.len(), by_seq.len());
    for (a, b) in again.iter().zip(&by_seq) {
        assert_eq!((a.seq, a.kind, &a.path, a.offset, a.len, a.plan), (b.seq, b.kind, &b.path, b.offset, b.len, b.plan));
    }
}

/// A G3 chunk an eviction unlinked between a request's lookup and its load answers the load's
/// `open` ENOENT, and the hit ends at the first such chunk, as LMCache's `fs_native` adapter has it
/// (GitHub issue 4: the run ended there): in both KV abstracts every load of G3 expects it, the
/// run goes on, and a walk given its log plans what it issued.
#[test]
fn a_g3_chunk_gone_before_its_load_shortens_the_hit() {
    use aeiou::vm::OpKind;
    let opts = TimelineOpts { keep_going: true, ..Default::default() };
    for (name, case) in [("lmcache_local_disk_tiered", "agentx-tiered"), ("lmcache_local_disk_tiered_g4", "agentx-tiered-g4")] {
        let g3_load = |r: &Record| r.kind == OpKind::Open && r.path.starts_with("kv/") && r.path.ends_with(".data");
        let slow = |r: &Record, _: i64| if r.kind == OpKind::Read { 500_000_000 } else { 100_000 };
        let run = |lose: bool| {
            let mut p = Plan::new(kv_model_of(name, case, true), "node", 0, 1);
            let mut fs = file_system();
            let mut lost = false;
            simulate_fed_answering(&mut p, &opts, slow, |r| {
                if lose && !lost && g3_load(r) {
                    lost = true;
                    return Some("ENOENT");
                }
                fs(r)
            }).unwrap_or_else(|e| panic!("{name}: {e:#}"))
        };
        let (whole, ..) = run(false);
        assert!(whole.iter().any(|o| g3_load(&o.record)), "{name}: G3 is loaded from");
        for o in whole.iter().filter(|o| g3_load(&o.record)) {
            assert_eq!(o.record.expect, ["ENOENT"], "{name}: {}", o.record.path);
        }
        let (ops, _, log) = run(true);
        // the chunk lost is not read by that load, and its request goes on past it
        let gone = ops.iter().filter(|o| g3_load(&o.record)).min_by_key(|o| (o.completed, o.record.seq)).unwrap();
        let next = ops.iter().filter(|o| o.record.path == gone.record.path && o.record.seq > gone.record.seq).min_by_key(|o| o.record.seq);
        assert!(next.is_none_or(|o| o.record.kind != OpKind::Read), "{name}: a chunk that is gone is not read");
        assert!(ops.iter().any(|o| o.issued > gone.completed && o.record.kind == OpKind::Rename), "{name}: the run goes on");
        let mut p = Plan::new(kv_model_of(name, case, true), "node", 0, 1);
        let mut it = log.into_iter();
        p.order_from_log(Box::new(move || it.next().map(Into::into).ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
        let mut n = 0;
        while let Some(x) = p.next().unwrap_or_else(|e| panic!("{name}: {e:#}")) {
            n += matches!(x, Planned::Op(_)) as usize;
        }
        assert_eq!(n, ops.len(), "{name}");
    }
}

/// `file_system`, and what no file system could do: each op that found its name absent and does
/// not expect it, which ends a run.
fn strict_file_system(lost: std::rc::Rc<std::cell::RefCell<Vec<String>>>) -> impl FnMut(&Record) -> Option<&'static str> {
    use aeiou::vm::OpKind;
    let mut held = std::collections::HashSet::<std::sync::Arc<str>>::new();
    let mut fs = file_system();
    move |r: &Record| {
        let creates = r.kind == OpKind::Open && r.aux & (1 << 3) != 0;
        let asks = matches!(r.kind, OpKind::Stat | OpKind::Open | OpKind::Unlink | OpKind::Rename) && !creates;
        if asks && !held.contains(&r.path) && !r.expect.iter().any(|e| e == "ENOENT") {
            lost.borrow_mut().push(format!("{} {}", r.kind.name(), r.path));
        }
        match r.kind {
            OpKind::Open if creates => drop(held.insert(r.path.clone())),
            OpKind::Unlink => drop(held.remove(&r.path)),
            OpKind::Rename => {
                held.remove(&r.path);
                held.insert(r.path2.clone().unwrap());
            }
            _ => {}
        }
        fs(r)
    }
}

/// A run of `model` whose writes take `write` ns and every other op 10: its ops in planned
/// order, held to a strict file system, and to a walk given its log.
fn run_strictly(model: &'static Model<'static>, template: &'static str, write: i64) -> Vec<Simulated> {
    run_strictly_at(model, template, |r| if r.kind == aeiou::vm::OpKind::Write { write } else { 10 })
}

fn run_strictly_at(model: &'static Model<'static>, template: &'static str, slow: impl Fn(&Record) -> i64) -> Vec<Simulated> {
    let lost = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut p = Plan::new(model, template, 0, 1);
    let (mut ops, _, log) = simulate_fed_answering(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, |r, _| slow(r), strict_file_system(lost.clone())).unwrap_or_else(|e| panic!("{e:#}"));
    let lost = lost.borrow();
    assert!(lost.is_empty(), "{} ops found no file, the first `{}`", lost.len(), lost[0]);
    ops.sort_by_key(|o| o.record.seq);
    let mut p = Plan::new(model, template, 0, 1);
    let mut it = log.into_iter();
    p.order_from_log(Box::new(move || it.next().map(Into::into).ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    let mut n = 0;
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            let o = &ops[n].record;
            assert_eq!((r.seq, r.kind, &r.path, r.plan), (o.seq, o.kind, &o.path, o.plan));
            n += 1;
        }
    }
    assert_eq!(n, ops.len());
    ops
}

/// Files a submitted body writes (`NAME` + 5000, then a `rename`) and cache `t` counts, one a
/// chunk; with `evict`, its keys, an eviction lane unlinks a victim's: `body` in its timeline of
/// run order.
fn files_doc(evict: Value, body: Value) -> String {
    let mut cache = json!({"name": "t", "order": [{"cached": "stored"}], "capacity": 8});
    if evict.is_null() {
        cache["full"] = json!("skip");
    } else {
        for (k, v) in evict.as_object().unwrap() {
            cache[k] = v.clone();
        }
        let file = json!({"object": {"namespace": "kv", "fields": {"key": {"mod": [{"victim": {}}, 1000]}}}});
        cache["on_evict"] = json!({"lanes": 1, "body": [{"unlink": {"file": file}}]});
    }
    crate::common::bound_once(json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "order": "run", "caches": [cache],
            "workers": [{"name": "w", "lanes": 3, "staging": 8192}], "body": body}}]}}})).to_string()
}

fn chunk(j: Value) -> Value {
    json!({"chunk_key": {"seq": {"shared": {"id": 1, "n": 2}}, "chunk": j, "per": 1}})
}

fn chunk_file(j: i64, plus: i64) -> Value {
    json!({"object": {"namespace": "kv", "fields": {"key": {"add": [{"mod": [chunk(json!(j)), 1000]}, plus]}}}})
}

/// Chunk `j` stored: in the cache at once, its file by a body on a worker lane.
fn store_file(j: i64) -> Vec<Value> {
    let tmp = || chunk_file(j, 5000);
    vec![
        json!({"store": {"cache": "t", "keys": {"index": "j", "from": j, "count": 1, "key": chunk(json!({"index": "j"}))}}}),
        json!({"submit": {"workers": "w", "body": [
            {"open": {"file": tmp(), "flags": ["WRONLY", "CREAT", "TRUNC"], "mode": 420}},
            {"write": {"file": tmp(), "len": 1}},
            {"close": {"file": tmp()}},
            {"rename": {"from": tmp(), "to": chunk_file(j, 0)}}]}}),
    ]
}

/// (issued, completed) of each op of `kind` on chunk `j`'s file (a write's, `NAME` + 5000).
fn times(ops: &[Simulated], kind: aeiou::vm::OpKind, file: &str) -> Vec<(i64, i64)> {
    ops.iter().filter(|o| o.record.kind == kind && *o.record.path == *file).map(|o| (o.issued, o.completed)).collect()
}

/// A timed eviction passes over a chunk the body of whose store has not ended, as LMCache's LRU,
/// which a key enters when its store completes: it takes the next in order, and the one passed
/// over at the first tick its file is there (RC3: the run ended on ENOENT).
#[test]
fn a_timed_eviction_passes_over_a_file_still_to_be_made() {
    use aeiou::vm::OpKind;
    let mut body = store_file(0);
    body.push(compute(json!(1)));
    body.extend(store_file(1));
    body.push(compute(json!(1500)));
    let evict = json!({"evict": {"every": 100, "when": {"ge": [{"entries": "t"}, 1]}, "count": 1}});
    let model = model_of(files_doc(evict, json!(body)));
    // the first write of the plan, chunk 0's, takes 1000 ns, and chunk 1's 20
    let first = std::cell::Cell::new(None);
    let ops = run_strictly_at(model, "gpu", |r| match r.kind {
        OpKind::Write if first.get().is_none_or(|s| s == r.seq) => {
            first.set(Some(r.seq));
            1000
        }
        OpKind::Write => 20,
        _ => 10,
    });
    let unlinks: Vec<(String, i64)> = ops.iter().filter(|o| o.record.kind == OpKind::Unlink).map(|o| (o.record.path.to_string(), o.issued)).collect();
    let made: Vec<String> = ops.iter().filter(|o| o.record.kind == OpKind::Rename).map(|o| o.record.path2.as_ref().unwrap().to_string()).collect();
    // chunk 1's file, made by 51, goes at 100; chunk 0's, made at 1030, at 1100
    assert_eq!(made.len(), 2);
    assert_eq!(unlinks.iter().map(|u| u.1).collect::<Vec<_>>(), [100, 1100], "{unlinks:?}");
    assert_ne!(unlinks[0].0, unlinks[1].0);
}

/// An eviction made by a store, which must have the room, waits to unlink a file until the body
/// that makes it has ended; and that chunk stored again meanwhile, on another worker lane, is
/// written once the unlink is done, not under it.
#[test]
fn an_eviction_waits_for_the_file_it_unlinks() {
    use aeiou::vm::OpKind;
    let mut body = store_file(0);
    body.push(compute(json!(50)));
    body.extend(store_file(1));                      // evicts chunk 0, whose write runs until past 1000
    body.push(compute(json!(50)));
    body.extend(store_file(0));                      // evicts chunk 1, and stores chunk 0 again
    let ops = run_strictly(model_of(files_doc(json!({"capacity": 1}), json!(body))), "gpu", 1000);
    let file = ops.iter().find(|o| o.record.kind == OpKind::Write).unwrap().record.path.to_string();
    let renames = times(&ops, OpKind::Rename, &file);
    let name = ops.iter().find(|o| o.record.kind == OpKind::Rename && *o.record.path == *file).unwrap().record.path2.clone().unwrap();
    let (writes, unlinks) = (times(&ops, OpKind::Write, &file), times(&ops, OpKind::Unlink, &name));
    assert_eq!((renames.len(), unlinks.len(), writes.len()), (2, 1, 2));
    assert!(renames[0].1 <= unlinks[0].0 && unlinks[0].1 <= writes[1].0, "{renames:?} {unlinks:?} {writes:?}");
    assert_eq!(ops.iter().filter(|o| o.record.kind == OpKind::Unlink).count(), 2);
}

/// A load of a chunk whose file a body is still to make waits for the body when its `open`
/// expects the file to be there; one that expects ENOENT has its answer, and does not wait.
#[test]
fn a_load_waits_for_the_file_it_opens_unless_it_expects_enoent() {
    for expects in [false, true] {
        let mut open = json!({"open": {"file": chunk_file(0, 0), "flags": ["RDONLY"]}});
        if expects {
            open["open"]["expect"] = json!(["ENOENT"]);
        }
        let mut body = store_file(0);
        body.extend([compute(json!(50)), open, json!({"read": {"file": chunk_file(0, 0), "len": 1}}), json!({"close": {"file": chunk_file(0, 0)}})]);
        let ops = run_strictly(model_of(files_doc(Value::Null, json!(body))), "gpu", 1000);
        let made = ops.iter().find(|o| o.record.kind == aeiou::vm::OpKind::Rename).unwrap().completed;
        let load = ops.iter().find(|o| o.record.kind == aeiou::vm::OpKind::Open && o.record.aux & (1 << 3) == 0).unwrap();
        assert_eq!(load.issued, if expects { 50 } else { made });
        assert_eq!(ops.iter().any(|o| o.record.kind == aeiou::vm::OpKind::Read), !expects);
    }
}

/// A lane that waits for a name waits for a submitted body, which only issues ops: it takes no
/// resource, and its turn on its worker lane comes from bodies submitted before it. So a lane may
/// hold the one unit of a resource, with others waiting for it, and the maker behind another
/// lane's slow body on the one worker lane, and the run goes on; what could close the circle, a
/// maker that acquires or takes, no checker accepts.
#[test]
fn a_lane_that_waits_for_a_name_may_hold_what_others_wait_for() {
    use aeiou::vm::OpKind;
    let sub = |body: Vec<Value>| json!({"parallel": {"index": format!("p{}", crate::common::gname()), "width": 1, "join": false, "body": body}});
    let acquire = json!({"acquire": {"resource": "slot", "n": 1, "hold": "s"}});
    let release = json!({"release": {"hold": "s"}});
    let load = |j: i64| vec![json!({"open": {"file": chunk_file(j, 0), "flags": ["RDONLY"]}}), json!({"read": {"file": chunk_file(j, 0), "len": 1}}), json!({"close": {"file": chunk_file(j, 0)}})];
    // lane 1's body has the worker lane first; lane 2 holds the slot, its own body behind that one,
    // and loads what the body is to make; lane 1 wants the slot, then lane 2's chunk
    let one = [vec![compute(json!(1))], store_file(1), vec![compute(json!(9)), acquire.clone()], load(0), vec![release.clone()]].concat();
    let two = [vec![acquire.clone(), compute(json!(5))], store_file(0), load(0), vec![release.clone()]].concat();
    let text = files_doc(Value::Null, json!([sub(one), sub(two)])).replace("\"lanes\":3", "\"lanes\":1");
    let mut v: Value = serde_json::from_str(&text).unwrap();
    v["actors"]["gpu"]["body"][0]["timeline"]["resources"] = json!([{"name": "slot", "capacity": 1}]);
    let ops = run_strictly(model_of(v.to_string()), "gpu", 1000);
    let made: Vec<i64> = ops.iter().filter(|o| o.record.kind == OpKind::Rename).map(|o| o.completed).collect();
    let loads: Vec<i64> = ops.iter().filter(|o| o.record.kind == OpKind::Open && o.record.aux & (1 << 3) == 0).map(|o| o.issued).collect();
    assert_eq!((made.len(), loads.len()), (2, 2));
    // lane 2 loads once the second body has made its file, lane 1 once lane 2 has given the slot back
    assert_eq!(loads[0], made[1]);
    assert!(loads[1] > loads[0], "{loads:?}");
    // and a real run ends on every backend, with the ops of a dry run given its log
    let dir = crate::common::tmpdir("fed", "holds");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, v.to_string()).unwrap();
    let out = |args: &[&str]| std::process::Command::new("timeout").arg("60").arg(env!("CARGO_BIN_EXE_aeiou")).args(args).output().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        let res = crate::common::results("fed-holds", posix);
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()]);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        let again = out(&["dry-run", ast.to_str().unwrap(), "--replicas", "1", "--order", res.run().to_str().unwrap()]);
        assert!(fp(&r).is_some() && fp(&again) == fp(&r), "{posix}: {}", String::from_utf8_lossy(&again.stderr));
    }
    // a maker that would wait is refused
    for (what, rule) in [(acquire, "a `acquire` in a `submit` body"), (json!({"take": {"channel": "c"}}), "a `take` inside a timeline")] {
        let mut v = v.clone();
        v["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["parallel"]["body"][2]["submit"]["body"].as_array_mut().unwrap().insert(0, what);
        let e = format!("{:#}", aeiou::load_str(&v.to_string()).err().expect("refused"));
        assert!(e.contains(rule), "{e}");
    }
}

/// Random timelines of lanes that hold a resource, store chunks, and load them, over few worker
/// and eviction lanes, small caches, timed eviction and eviction at a store, each op's latency
/// drawn: every run ends, no op finds its file missing, and its log replays it.
#[test]
fn runs_that_wait_for_names_all_end() {
    use aeiou::vm::OpKind;
    let mut waited = 0;                             // loads issued as the body that makes their file ends
    for seed in 0..300u64 {
        let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed + 1);
        let mut r = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let (kind, cap) = (r(3), 1 + r(3));
        let mut lanes = Vec::new();
        for l in 0..2 + r(3) {
            let mut b = vec![compute(json!(r(60)))];
            for s in 0..2 + r(5) {
                let (id, j) = (format!("{l}_{s}"), r(4) as i64);
                let held = r(2) == 0;
                if held {
                    b.push(json!({"acquire": {"resource": "slot", "n": 1, "hold": format!("h{id}")}}));
                }
                b.push(json!({"store": {"cache": "t", "taken": format!("t{id}"), "keys": {"index": format!("j{id}"), "from": j, "count": 1, "key": chunk(json!({"index": format!("j{id}")}))}}}));
                b.push(json!({"loop": {"index": format!("i{id}"), "to": {"len": format!("t{id}")}, "body": [store_file(j)[1].clone()]}}));
                if r(2) == 0 {
                    b.push(compute(json!(r(200))));
                }
                // evicted since, a chunk's file may be gone; with no eviction it is there or on its way
                let mut open = json!({"open": {"file": chunk_file(j, 0), "flags": ["RDONLY"]}});
                if kind != 0 {
                    open["open"]["expect"] = json!(["ENOENT"]);
                }
                b.extend([open, json!({"read": {"file": chunk_file(j, 0), "len": 1}}), json!({"close": {"file": chunk_file(j, 0)}})]);
                if held {
                    b.push(json!({"release": {"hold": format!("h{id}")}}));
                }
            }
            lanes.push(json!({"parallel": {"index": format!("w{l}"), "width": 1, "join": r(2) == 0, "body": b}}));
        }
        let evict = match kind {
            0 => Value::Null,
            1 => json!({"capacity": cap}),
            _ => json!({"evict": {"every": 20 + r(100), "when": {"ge": [{"entries": "t"}, 1]}, "count": cap}}),
        };
        let mut v: Value = serde_json::from_str(&files_doc(evict, json!(lanes))).unwrap();
        let tl = &mut v["actors"]["gpu"]["body"][0]["timeline"];
        tl["resources"] = json!([{"name": "slot", "capacity": 1}]);
        tl["workers"][0]["lanes"] = json!(1 + r(3));
        let text = v.to_string().replace("\"n\":2}", "\"n\":4}");
        let ops = run_strictly_at(model_of(text), "gpu", |o| {
            let h = (o.seq + 1).wrapping_mul(seed.wrapping_mul(2) + 0x9e37_79b9_7f4a_7c15) >> 40;
            (h % if o.kind == OpKind::Write { 900 } else { 30 }) as i64
        });
        waited += ops.iter().filter(|o| o.record.kind == OpKind::Open && o.record.expect.is_empty())
            .filter(|o| ops.iter().any(|m| m.record.kind == OpKind::Rename && m.record.path2.as_ref() == Some(&o.record.path) && m.completed == o.issued)).count();
    }
    assert!(waited > 100, "{waited}");
}

/// The KV abstracts on storage whose writes are slower than G3's turnover, G2 larger than G3 so
/// its staging does not stop the run first: G3's evictions come with stores still queued, and
/// no unlink of either adapter finds its file missing.
#[test]
fn no_g3_chunk_is_unlinked_before_its_store_has_run() {
    use aeiou::vm::OpKind;
    for (name, case) in [("lmcache_local_disk_tiered", "agentx-tiered"), ("lmcache_local_disk_tiered_g4", "agentx-tiered-g4")] {
        let ops = run_strictly(kv_model_tiers(name, case, true, 64 << 30, 4 << 30), "node", 100_000_000);
        let n = ops.iter().filter(|o| o.record.kind == aeiou::vm::OpKind::Unlink && o.record.path.starts_with("kv/")).count();
        assert!(n > 100, "{name}: {n} chunks unlinked");
        // G4's unlinks expect ENOENT, another server's having come first: with one server none does
        let mut there = std::collections::HashSet::new();
        let mut by: Vec<_> = ops.iter().filter(|o| matches!(o.record.kind, OpKind::Rename | OpKind::Unlink)).collect();
        by.sort_by_key(|o| (o.completed, o.record.seq));
        for o in by {
            match &o.record.path2 {
                Some(p) => drop(there.insert(p.clone())),
                None => assert!(there.remove(&o.record.path), "{name}: {} unlinked, not there", o.record.path),
            }
        }
    }
}

/// Under run order a lane leaving a span goes on when the bodies the span joined have ended:
/// a request whose own lane issues nothing still learns when its loads completed.
#[test]
fn a_lane_waits_for_the_bodies_its_span_joined() {
    let body = json!([{"parallel": {"index": "w", "width": 2, "join": false, "body": [
        compute(json!({"mul": [{"index": "w"}, 10]})),
        {"group": {"name": crate::common::gname(), "measure": "load", "body": [{"submit": {"workers": "w", "join": true, "body": [stat(json!({"index": "w"}))]}}]}},
        lk("h"),
        stat(json!({"add": [{"add": [100, {"mul": [{"index": "w"}, 100]}]}, {"ref": "h"}]})),
    ]}}]);
    // lane 0's body takes 100 ns, so lane 1, whose body follows it on the one worker lane and
    // ends at 101, stores at 101 and lane 0 at 100: lane 0 first, as planned, but at the run's times
    let (ops, log) = fed(body.clone(), slow_first);
    assert_eq!(paths(&ops), ["d/0", "d/1", "d/100", "d/203"]);
    let at = |p: &str| ops.iter().find(|o| &*o.record.path == p).map(|o| o.record.plan).unwrap();
    assert_eq!((at("d/100"), at("d/203")), (100, 101));
    assert_eq!(replay(body.clone(), &log).len(), 4);
    // and with lane 1's body the slow one, lane 0 has stored long before lane 1 goes on
    let (ops, _) = fed(body, |r, _| if &*r.path == "d/1" { 100 } else { 1 });
    let at = |p: &str| ops.iter().find(|o| &*o.record.path == p).map(|o| o.record.plan).unwrap();
    assert_eq!((at("d/100"), at("d/203")), (1, 110));
}

// ---------------------------------------------------------------- the run side

/// Three sessions 100 ms apart, each storing a chunk through a worker lane its span waits for
/// and reading it back on its own lane: 18 ops, none depending on what a cache holds.
fn sessions_doc(order: Option<&str>) -> String {
    let rf = |n: &str| json!({"ref": n});
    let write = json!([{"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let session = json!([
        {"compute": {"ns": {"mul": [{"index": "k"}, 100_000_000]}}},
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
        {"group": {"name": crate::common::gname(), "measure": "store", "body": [{"submit": {"workers": "w", "join": true, "body": write}}]}},
        {"open": {"file": rf("f"), "flags": ["RDONLY"]}}, {"read": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let mut tl = json!({"name": "tl", "workers": [{"name": "w", "lanes": 2, "staging": 1 << 20}],
        "body": [{"parallel": {"index": "k", "width": 3, "body": session}}]});
    if let Some(o) = order {
        tl["order"] = json!(o);
    }
    json!({"ast": if order == Some("run") { "0.36" } else { "0.36" }, "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": tl}]}}}).to_string()
}

/// Planned order too: a lane goes past a span only when the bodies the span joined have been
/// walked, so a read planned after a joined write is planned after it and the executor's
/// path-order edge has something to wait for (found 2026-11-29, fixed the same day; until
/// then the walk went past the span, the read was planned before the write, and the executor
/// stopped).
#[test]
fn a_planned_lane_reads_what_a_joined_body_wrote() {
    for order in [None, Some("run")] {
        let mut p = Plan::new(model_of(sessions_doc(order)), "gpu", 0, 1);
        let (ops, _) = simulate(&mut p, 1_000_000_000, |_, _| 1000).unwrap_or_else(|e| panic!("{order:?}: {e:#}"));
        assert_eq!(ops.len(), 18, "{order:?}");
        for k in 0..3 {
            let path = format!("kv/{k}");
            let at = |kind: &str| ops.iter().position(|o| *o.record.path == *path && format!("{:?}", o.record.kind).to_lowercase() == kind).unwrap_or_else(|| panic!("{kind} {path}"));
            assert!(at("write") < at("read"), "{order:?}: {path} read before it was written");
        }
    }
}

/// `aeiou run` feeds a timeline of run order with each op's completion and writes the clocks
/// it fed to `order/` in the run's directory (`--results`), a file an actor instance: on every backend the run's ops are
/// the plan's here (nothing in this abstract depends on a cache), issued no sooner than the
/// sessions' arrivals, and the log holds a number an op.
#[test]
fn run_feeds_a_timeline_of_run_order_on_every_backend() {
    let dir = crate::common::tmpdir("fed", "run");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, sessions_doc(Some("run"))).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    assert!(fp(&dry).is_some());
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        let res = crate::common::results("fed", posix);
        std::fs::create_dir_all(&root).unwrap();
        let t0 = std::time::Instant::now();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()]);
        let log = res.run().join("order");
        let took = t0.elapsed();
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(fp(&r), fp(&dry), "{posix}: the run's ops are the plan's");
        assert!(String::from_utf8_lossy(&r.stdout).contains("by kind: open=6 close=6 read=3 write=3"), "{posix}");
        assert!(took >= std::time::Duration::from_millis(200), "{posix}: {took:?}");
        let text = std::fs::read_to_string(log.join("gpu.0.order")).unwrap_or_else(|e| panic!("{posix}: {e}"));
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("aeiou-order 2 gpu 0"), "{posix}");
        let fed: Vec<i64> = lines.map(|l| l.parse().unwrap_or_else(|_| panic!("{posix}: `{l}`"))).collect();
        assert_eq!(fed.len(), 18, "{posix}: {fed:?}");
        assert!(fed.iter().all(|d| *d > 0), "{posix}: a real op takes time: {fed:?}");
        // the dry run given the run's directory walks what the run issued
        let again = out(&["dry-run", a, "--replicas", "1", "--order", res.run().to_str().unwrap()]);
        assert!(again.status.success(), "{posix}: {}", String::from_utf8_lossy(&again.stderr));
        assert_eq!(fp(&again), fp(&r), "{posix}");
    }
}

/// A run of a timeline of run order writes its log to the run's directory or does not start;
/// a directory that cannot be made is found before the run; an abstract with no such timeline
/// writes no log there.
#[test]
fn a_run_of_run_order_needs_its_log() {
    let dir = crate::common::tmpdir("fed", "needs");
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, sessions_doc(Some("run"))).unwrap();
    let r = out(&["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{err}");
    assert!(err.contains("--results PREFIX") && err.contains("order follows the run"), "{err}");
    // a place the run's directory cannot be made is found before the run
    let file = dir.join("a-file");
    std::fs::write(&file, "x").unwrap();
    let r = out(&["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--results", file.join("under").to_str().unwrap()]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{err}");
    assert!(err.contains("--results") && err.contains("is not a directory"), "{err}");
    assert!(std::fs::read_dir(&root).unwrap().next().is_none(), "nothing was issued");
    let plain = dir.join("p.ast.json");
    std::fs::write(&plain, sessions_doc(None)).unwrap();
    let res = crate::common::results("fed", "plain");
    let r = out(&["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--results", res.prefix().to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(res.report().exists() && !res.run().join("order").exists());
}

/// `aeiou dry-run --order DIR` walks a timeline of run order as the run that wrote the log
/// did: its ops and fingerprint are the run's, not the plan's. A log that ends before the walk
/// or goes on past it is not this workload's run, and neither is one of another instance.
#[test]
fn a_dry_run_given_a_log_walks_the_run() {
    let dir = crate::common::tmpdir("fed", "dry");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, doc(Some("run"), two_lanes())).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let plan = out(&["dry-run", a, "--replicas", "1"]);
    assert!(plan.status.success(), "{}", String::from_utf8_lossy(&plan.stderr));
    // the log of `the_log_replays_the_run`: lane 0's `stat` completed 100 ns after it was planned
    let run_dir = dir.join("run");
    let log = run_dir.join("order");
    std::fs::create_dir_all(&log).unwrap();
    let write = |lines: &str| std::fs::write(log.join("gpu.0.order"), format!("aeiou-order 2 gpu 0\n{lines}")).unwrap();
    let with = || out(&["dry-run", a, "--replicas", "1", "--order", run_dir.to_str().unwrap()]);
    write("100\n1\n1\n1\n");
    let run = with();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert!(fp(&run).is_some() && fp(&run) != fp(&plan), "the run stored in another order, and issued other ops");
    // a log of no latency is the plan
    write("0\n0\n0\n0\n");
    assert_eq!(fp(&with()), fp(&plan));
    for (lines, needle) in [("100\n1\n", "the log ends after 2 ops, before the walk does"), ("100\n1\n1\n1\n7\n", "the log goes on past the walk's 4 ops")] {
        write(lines);
        let r = with();
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(!r.status.success() && err.contains(needle), "{needle}: {err}");
    }
    std::fs::remove_file(log.join("gpu.0.order")).unwrap();
    let r = with();
    assert!(!r.status.success() && String::from_utf8_lossy(&r.stderr).contains("gpu.0.order"));
    // on an abstract with no such timeline the option is refused
    let plain = dir.join("p.ast.json");
    std::fs::write(&plain, doc(None, two_lanes())).unwrap();
    let r = out(&["dry-run", plain.to_str().unwrap(), "--replicas", "1", "--order", run_dir.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{err}");
    assert!(err.contains("--order") && err.contains("no timeline whose order follows the run"), "{err}");
    // a directory with no order/ in it is not a run's
    let r = out(&["dry-run", a, "--replicas", "1", "--order", dir.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{err}");
    assert!(err.contains("not a run's directory"), "{err}");
}

// ---------------------------------------------------------------- the demand

/// `two_lanes` with each lane's demand stated before its store: its lane and a length.
fn two_lanes_demanding(len: i64) -> Value {
    json!([{"parallel": {"index": "w", "width": 2, "body": [
        compute(json!({"mul": [{"index": "w"}, 10]})),
        {"demand": {"values": {"lane": {"index": "w"}, "len": len}}},
        stat(json!({"index": "w"})),
        lk("h"),
        stat(json!({"add": [{"add": [100, {"mul": [{"index": "w"}, 100]}]}, {"ref": "h"}]})),
    ]}}])
}

/// The demand's fingerprint is the sum of its statements' hashes, each of the actor, the loop
/// indices it stands at, and its values: the same whatever the run does to the order, and
/// another when a value is.
#[test]
fn the_demand_is_the_same_whatever_the_run_does() {
    let walk = |body: Value, latency: Option<fn(&Record, i64) -> i64>| {
        let mut p = Plan::new(model_of(doc(Some("run"), body)), "gpu", 0, 1);
        let ops = match latency {
            Some(l) => paths(&simulate_fed(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, l).unwrap_or_else(|e| panic!("{e:#}")).0),
            None => paths(&simulate(&mut p, 1_000_000_000, |_, _| 0).unwrap().0),
        };
        (ops, p.demand())
    };
    let (plan_ops, plan) = walk(two_lanes_demanding(7), None);
    let (run_ops, run) = walk(two_lanes_demanding(7), Some(slow_first));
    assert_ne!(plan_ops, run_ops, "the run's ops are not the plan's");
    assert_eq!(plan, run, "its demand is");
    assert_eq!(plan.1, 2, "two statements");
    assert_ne!(plan.0, 0);
    assert_ne!(walk(two_lanes_demanding(8), None).1, plan);
    // a walk with no `demand` has none
    assert_eq!(walk(two_lanes(), None).1, (0, 0));
}

/// The dry run and the run print the demand's fingerprint, one line, equal; the dry run given
/// the run's log prints it again.
#[test]
fn the_dry_run_and_the_run_state_the_demand() {
    let dir = crate::common::tmpdir("fed", "demand");
    let ast = dir.join("t.ast.json");
    let mut d: Value = serde_json::from_str(&sessions_doc(Some("run"))).unwrap();
    let body = d["actors"]["gpu"]["body"][0]["timeline"]["body"][0]["parallel"]["body"].as_array_mut().unwrap();
    body.insert(1, json!({"demand": {"values": {"session": {"index": "k"}, "bytes": 4096}}}));
    std::fs::write(&ast, d.to_string()).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let line = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("demand ")).map(str::to_string);
    let mj = dir.join("m.json");
    let dry = out(&["dry-run", a, "--replicas", "1", "--metrics-json", mj.to_str().unwrap()]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let want = line(&dry).expect("the dry run states the demand");
    assert!(want.ends_with(" (3 statements)"), "{want}");
    // and its metrics JSON, beside the plan's fingerprint (brief item 91 (d): the catalog's shapes record both)
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&mj).unwrap()).unwrap();
    assert_eq!(j["demand"], json!(want.split(' ').nth(1).unwrap()), "{j}");
    for posix in ["io_uring", "sync"] {
        let (root, res) = (dir.join(posix), crate::common::results("fed", posix));
        let log = res.prefix();
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", log.to_str().unwrap()]);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(line(&r).as_deref(), Some(want.as_str()), "{posix}");
        let again = out(&["dry-run", a, "--replicas", "1", "--order", res.run().to_str().unwrap()]);
        assert_eq!(line(&again).as_deref(), Some(want.as_str()), "{posix}");
        // a run told the demand it is to carry checks it
        let hex = want.split(' ').nth(1).unwrap();
        let root2 = dir.join(format!("{posix}-2"));
        std::fs::create_dir_all(&root2).unwrap();
        let ok = out(&["run", a, "--replicas", "1", "--root", root2.to_str().unwrap(), "--posix", posix, "--results", log.to_str().unwrap(), "--expect-demand", hex]);
        assert!(ok.status.success() && String::from_utf8_lossy(&ok.stdout).contains("demand matches"), "{posix}: {}", String::from_utf8_lossy(&ok.stderr));
        let root3 = dir.join(format!("{posix}-3"));
        std::fs::create_dir_all(&root3).unwrap();
        let bad = out(&["run", a, "--replicas", "1", "--root", root3.to_str().unwrap(), "--posix", posix, "--results", log.to_str().unwrap(), "--expect-demand", "0123456789abcdef"]);
        assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("does not match the expected 0123456789abcdef"), "{posix}: {}", String::from_utf8_lossy(&bad.stderr));
    }
    // an abstract with no `demand` prints no such line
    let plain = dir.join("p.ast.json");
    std::fs::write(&plain, sessions_doc(Some("run"))).unwrap();
    assert!(line(&out(&["dry-run", plain.to_str().unwrap(), "--replicas", "1"])).is_none());
}

/// A document with a `demand` is read at the floor, contract 0.32 (0.30 added it, and item 85
/// raised the floor past it); one below the floor is refused.
#[test]
fn a_demand_is_read_at_the_floor() {
    let with = json!({"ast": "0.36", "name": "t",
        "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 1000, "size": {"const": 1}, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"demand": {"values": {"n": 1}}}]}}]}}});
    aeiou::load_str(&with.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    let mut low = with.clone();
    low["ast"] = json!("0.31");
    let e = format!("{:#}", aeiou::load_str(&low.to_string()).err().expect("refused"));
    assert!(e.contains(&format!("ast version `0.31` is not one this runner reads, `0.36` to `{}`", aeiou::ast::AST_VERSION)), "{e}");
}

/// RC2 review: `dry-run --order` counted a measured group's D up to its last statement and not to
/// the end of the bodies it joined, as the run does, so a group of joined bodies alone had a D of 0
/// in every instance; and it called the D of a run's own clocks a floor. The plan's numbers, where
/// a body takes no time, stay.
#[test]
fn a_groups_d_by_the_runs_log_ends_with_its_joined_bodies() {
    let body = json!([{"loop": {"index": "i", "to": 3, "body": [
        compute(json!(1000)),
        {"group": {"name": "g", "measure": "load", "body": [
            {"submit": {"workers": "w", "join": true, "body": [stat(json!({"index": "i"}))]}},
            {"submit": {"workers": "w", "join": true, "body": [stat(json!(7))]}}]}},
        {"group": {"name": "s", "measure": "own", "body": [stat(json!(8))]}}]}}]);
    let model = model_of(doc(Some("run"), body));
    let dir = crate::common::tmpdir("fed", "joined-d");
    let mut log = aeiou::order::Writer::create(&dir, "gpu", 0).unwrap();
    // an iteration's ops in planned order: the first body's `stat` 100 ns, the second's, behind
    // it on the one worker lane, 30, and the lane's own 5
    for (ord, delta) in [100, 30, 5].into_iter().cycle().take(9).enumerate() {
        log.put(ord as u64, aeiou::order::Fed::from(delta)).unwrap();
    }
    log.finish(9).unwrap();
    let text = |r: &aeiou::dryrun::Report| {
        let mut t = Vec::new();
        aeiou::dryrun::write_report(&mut t, r, None).unwrap();
        String::from_utf8(t).unwrap()
    };
    let r = aeiou::dryrun::run_ordered(model, 1, None, None, Some(&dir)).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(r.total.groups["load"], [(130, 0); 3]);
    assert_eq!(r.total.groups["own"], [(5, 0); 3]);
    let t = text(&r);
    assert!(t.contains("group load: n=3  D by the run's log p50") && !t.contains("floor") && !t.contains("ideal storage"), "{t}");
    let r = aeiou::dryrun::run(model, 1, None).unwrap();
    assert_eq!((&r.total.groups["load"], &r.total.groups["own"]), (&vec![(0, 0); 3], &vec![(0, 0); 3]));
    assert!(text(&r).contains("group load: n=3  floor (planned D) p50 0.000 s"), "{}", text(&r));
}

/// The walk of a timeline of run order ends a nested measured group once the bodies it joined
/// itself have, as the executor does (`exec.rs`, the same case), not once the outer group's have
/// too (RC2 review: the op after the inner group waited for the outer's body, 100 ns, where the
/// inner's took 10).
#[test]
fn a_nested_groups_end_waits_in_the_walk_for_its_own_joined_bodies() {
    let joined = |id: i64| json!({"submit": {"workers": "w", "join": true, "body": [stat(json!(id))]}});
    let group = |name: &str, body: Value| json!({"group": {"name": crate::common::gname(), "measure": name, "body": body}});
    for (a, b, after_inner, after_outer) in [(100, 10, 10, 100), (10, 100, 100, 101)] {
        let body = json!([group("outer", json!([joined(1), group("inner", json!([joined(2)])), stat(json!(4))])), stat(json!(3))]);
        let text = doc(Some("run"), body).replace("\"lanes\":1", "\"lanes\":2");
        let mut p = Plan::new(model_of(text), "gpu", 0, 1);
        let lat = |r: &Record, _: i64| match &*r.path { "d/1" => a, "d/2" => b, _ => 1 };
        let (ops, ..) = simulate_fed(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, lat).unwrap_or_else(|e| panic!("{e:#}"));
        let at = |path: &str| ops.iter().find(|o| &*o.record.path == path).map(|o| (o.record.plan, o.issued)).unwrap();
        assert_eq!((at("d/4"), at("d/3")), ((after_inner, after_inner), (after_outer, after_outer)), "bodies of {a} and {b} ns");
    }
}

/// A lane of run order carries no lag: its plan holds what the run did before, so one group's
/// wait for its bodies does not count again in the next group's launch, end, or wait.
#[test]
fn a_fed_lanes_wait_is_not_counted_twice() {
    let joined = |id: i64| json!({"submit": {"workers": "w", "join": true, "body": [stat(json!(id))]}});
    let group = |name: &str, body: Value| json!({"group": {"name": crate::common::gname(), "measure": name, "body": body}});
    let body = json!([group("a", json!([joined(1)])), stat(json!(4)), group("b", json!([joined(2)])), group("c", json!([stat(json!(5))])), stat(json!(3))]);
    let mut p = Plan::new(model_of(doc(Some("run"), body)), "gpu", 0, 1);
    let lat = |r: &Record, _: i64| match &*r.path { "d/1" => 100, "d/2" => 10, _ => 1 };
    let (ops, st, _) = simulate_fed(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, lat).unwrap_or_else(|e| panic!("{e:#}"));
    let at = |path: &str| ops.iter().find(|o| &*o.record.path == path).map(|o| (o.record.plan, o.issued)).unwrap();
    assert_eq!((at("d/4"), at("d/2"), at("d/5"), at("d/3")), ((100, 100), (101, 101), (111, 111), (112, 112)));
    assert_eq!((st.spans["a"][0].1, st.spans["b"][0].1, st.spans["c"][0].1), (100, 10, 1));
}

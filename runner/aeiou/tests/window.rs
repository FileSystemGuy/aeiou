//! Contract 0.37 (brief item 83 (i)'s stage 3; `DESIGN_REVIEW.md` §3.100, the note "Load points
//! and the SLA, under debate", P3, P4, P1 (b), P7 (b) and (d) (3) to (5), and "Stage 3, built"):
//! a lane's demand clock, the clock ideal storage gives it, every op and every wait taking no
//! time and a `compute`'s `recompute` none; `demand_now`, that clock read; a timeline's
//! `window`, the measured groups judged when their demand-clock start lies in [W, W + M], and
//! its lanes started at -H, an op planned before zero never issued; and each judged group's
//! host lateness, `result.group.MEASURE.late_pPP_s`.

use aeiou::eval::{build_model, Config, Model, Params};
use serde_json::{json, Value};

fn model_of(doc: Value) -> &'static Model<'static> {
    let cfg = Box::leak(Box::new(Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default() }));
    let loaded = aeiou::load_str(&doc.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    let ast = Box::leak(Box::new(loaded.ast));
    let params = Box::leak(Box::new(Params::new(ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(ast, cfg, params).unwrap()))
}

/// A timeline with one slot (a resource of capacity 1), `window` when given, and `lanes`
/// parallel lanes of `body`, index `s`; a namespace `kv` of 1-byte objects.
fn doc(window: Option<Value>, lanes: i64, body: Value) -> Value {
    let mut tl = json!({"name": "tl", "resources": [{"name": "slot", "capacity": 1}],
        "body": [{"parallel": {"index": "s", "width": lanes, "body": body}}]});
    if let Some(w) = window {
        tl["window"] = w;
    }
    // the lowest version that holds what it uses (brief item 80)
    let t = tl.to_string();
    let v = if ["recompute", "demand_now", "window"].iter().any(|k| t.contains(&format!("\"{k}\""))) { "0.37" } else { "0.36" };
    json!({"ast": v, "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": tl}]}}})
}

fn stat(k: Value) -> Value {
    json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": k}}}}})
}

/// A measured group `measure` holding the slot for a compute of `ns` and `recompute`.
fn step(measure: &str, ns: i64, recompute: i64) -> Value {
    json!({"group": {"name": crate::common::gname(), "measure": measure, "body": [
        {"acquire": {"resource": "slot", "n": 1, "hold": "h"}},
        {"compute": {"ns": ns, "recompute": recompute}},
        {"release": {"hold": "h"}}]}})
}

fn dry(doc: Value) -> aeiou::dryrun::Report {
    aeiou::dryrun::run(model_of(doc), 1, None).unwrap_or_else(|e| panic!("{e:#}"))
}

fn groups(r: &aeiou::dryrun::Report, m: &str) -> Vec<(i64, i64)> {
    let mut g = r.total.groups.get(m).cloned().unwrap_or_default();
    g.sort_unstable();
    g
}

/// The demand clock leaves out a `recompute` and a wait for a resource: two lanes share one
/// slot, each holding it for 10 ns of demand and 5 of recompute; the second waits 15 for it.
/// As planned, D is 15 and 30, the floor with the slot's wait; on the demand clock, 10 each.
#[test]
fn the_demand_clock_leaves_out_recompute_and_waits() {
    let r = dry(doc(None, 2, json!([step("ttft", 10, 5)])));
    assert_eq!(groups(&r, "ttft"), [(15, 10), (30, 10)]);
    let mut text = Vec::new();
    aeiou::dryrun::write_report(&mut text, &r, None, 1).unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(text.contains("group ttft: n=2  floor (planned D) p50 0.000 s"), "{text}");
}

/// A window judges the groups whose demand-clock start lies in [W, W + M]: four lanes arrive
/// 5 ns apart and queue for the slot, so their planned starts drift from their demand starts;
/// W = 5 and M = 5 judge the second and third, whatever their waits.
#[test]
fn a_window_judges_by_the_demand_clock() {
    let arrive = json!({"compute": {"ns": {"mul": [{"index": "s"}, 5]}}});
    let r = dry(doc(Some(json!({"warmup": 5, "measured": 5})), 4, json!([arrive, step("r", 10, 0)])));
    // lane 1 waits 5 for lane 0's slot, lane 2 waits 10 for lane 1's
    assert_eq!(groups(&r, "r"), [(15, 10), (20, 10)]);
}

/// The cut is the abstract's, a `cond` on `demand_now`: each lane's steps whose demand-clock
/// start is under 30 are issued, however long the slot keeps them waiting (the planned clock
/// of lane 3 passes 30 at its first step).
#[test]
fn demand_now_cuts_at_the_demand_clock() {
    let arrive = json!({"compute": {"ns": {"mul": [{"index": "s"}, 5]}}});
    let steps = json!({"loop": {"index": "i", "to": 3, "body": [
        {"cond": {"if": {"lt": [{"demand_now": {}}, 30]}, "then": [step("s", 10, 7), stat(json!({"index": "s"}))]}}]}});
    let r = dry(doc(None, 4, json!([arrive, steps])));
    // lanes at 0 and 5: three steps each; at 10 and 15: two
    assert_eq!(r.total.total.ops, 10);
    assert_eq!(r.total.groups["s"].len(), 10);
    assert!(r.total.groups["s"].iter().all(|&(_, d)| d == 10));
}

/// A joined `parallel` takes the latest of its members' demand clocks, and a `demand` reads
/// it: a demand of the clock after a fork of 10 and 30 ns is the same as one stated at 30.
#[test]
fn a_join_takes_the_latest_demand_clock() {
    let fork = |a: i64, b: i64| json!([
        {"parallel": {"index": "k", "width": 2, "body": [{"compute": {"ns": {"cond": {"if": {"eq": [{"index": "k"}, 0]}, "then": a, "else": b}}}}]}},
        {"demand": {"values": {"t": {"demand_now": {}}}}}]);
    let plain = json!([{"compute": {"ns": 30}}, {"demand": {"values": {"t": {"demand_now": {}}}}}]);
    let other = json!([{"compute": {"ns": 31}}, {"demand": {"values": {"t": {"demand_now": {}}}}}]);
    let d = |b: Value| dry(doc(None, 1, b)).total.demand;
    assert_eq!(d(fork(10, 30)), d(plain));
    assert_ne!(d(fork(10, 30)), d(other));
}

/// The lanes start at -H: an op planned before time zero is counted apart and is not in the
/// fingerprint, which is that of the ops from zero on alone.
#[test]
fn a_history_is_walked_and_never_issued() {
    let body = |first: i64| json!([{"loop": {"index": "i", "from": first, "to": 3, "body": [{"compute": {"ns": 50}}, stat(json!({"index": "i"}))]}}]);
    let r = dry(doc(Some(json!({"history": 100, "warmup": 0, "measured": 100})), 1, body(0)));
    assert_eq!((r.total.history.ops, r.total.total.ops), (1, 2));
    // the same ops from zero on, with no history: the same fingerprint
    let shifted = json!([{"compute": {"ns": 50}}, {"loop": {"index": "i", "from": 1, "to": 3, "body": [stat(json!({"index": "i"})), {"compute": {"ns": 50}}]}}]);
    let r0 = dry(doc(None, 1, shifted));
    assert_eq!(r.total.fingerprint, r0.total.fingerprint);
    let mut text = Vec::new();
    aeiou::dryrun::write_report(&mut text, &r, None, 1).unwrap();
    assert!(String::from_utf8(text).unwrap().contains("history: ops 1  read 0 B  written 0 B, planned before time zero and never issued"));
}

/// A lane that waits for its joined bodies in the history stays in the history: the lane went on
/// at the later of its clock and its bodies' end, the end once counted from 0, so a lookup joined
/// before time zero threw its session to zero (found in stage 5, the KV generator at H > 0).
#[test]
fn a_joined_body_in_the_history_keeps_its_lane_there() {
    let body = json!([
        {"compute": {"ns": 100}},
        {"group": {"name": crate::common::gname(), "measure": "g", "body": [
            {"submit": {"workers": "w", "join": true, "body": [stat(json!(1))]}}]}},
        stat(json!(2)),
        {"compute": {"ns": 2000}},
        stat(json!(3))]);
    let mut d = doc(Some(json!({"history": 1000, "warmup": 0, "measured": 1000})), 1, body);
    d["actors"]["gpu"]["body"][0]["timeline"]["workers"] = json!([{"name": "w", "lanes": 1, "staging": 1000}]);
    let r = dry(d);
    assert_eq!((r.total.history.ops, r.total.total.ops), (2, 1), "the joined stat and the one after it at -900 ns, the last at 1100 ns");
}

/// A timeline of run order with a history, its lanes storing into an LRU cache of two entries
/// whose victims' files are unlinked: each of two lanes writes `kv/{100 s + i mod 4}` every
/// 100 ns from -H, so the history has creates, writes, evictions, and unlinks.
fn state_doc(history: i64) -> Value {
    let key = json!({"add": [{"mul": [{"index": "s"}, 100]}, {"mod": [{"index": "i"}, 4]}]});
    let f = json!({"object": {"namespace": "kv", "fields": {"key": {"ref": "k"}}}});
    json!({"ast": "0.38", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": "as_written", "seed": 1, "state": true}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "order": "run",
            "window": {"history": history, "warmup": 0, "measured": 1000},
            "caches": [{"name": "c", "order": [{"cached": "touched"}], "capacity": 2,
                "on_evict": {"lanes": 1, "body": [{"unlink": {"file": {"object": {"namespace": "kv", "fields": {"key": {"victim": {}}}}}}}]}}],
            "body": [{"parallel": {"index": "s", "width": 2, "body": [
                {"loop": {"index": "i", "to": {"add": [10, {"div": [history, 100]}]}, "body": [
                    {"compute": {"ns": 100}},
                    {"let": {"name": "k", "value": key}},
                    {"let": {"name": "f", "value": f}},
                    {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
                    {"write": {"file": {"ref": "f"}, "len": 4096}},
                    {"close": {"file": {"ref": "f"}}},
                    {"store": {"cache": "c", "keys": {"index": "j", "count": 1, "key": {"ref": "k"}}}}]}}]}}]}}]}}})
}

fn issued(ops: &[aeiou::exec::Simulated]) -> Vec<String> {
    ops.iter().map(|o| format!("{} {} {}", o.record.plan, o.record.op().kind.name(), o.record.path)).collect()
}

/// A run walks a history in memory at its start (stage 5, point 6): each op planned before
/// zero done at its planned time and none issued, so on storage that answers at once the run
/// issues the dry run's ops from zero on, its log holds those alone, and the walk that log
/// feeds gives them again; the same as the plan walked unfed.
#[test]
fn a_run_walks_the_history_and_issues_the_plan_from_zero() {
    let m = model_of(state_doc(1000));
    let dry = aeiou::dryrun::run(m, 1, None).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(dry.total.history.ops > 0, "the history has ops");
    let mut plan = aeiou::plan::Plan::new(m, "gpu", 0, 1);
    let (ops, _, log) = aeiou::exec::simulate_fed(&mut plan, &Default::default(), |_, _| 0).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(ops.iter().all(|o| o.record.plan >= 0 && o.issued == o.record.plan), "{:?}", issued(&ops));
    assert_eq!(ops.len() as u64, dry.total.total.ops);
    assert_eq!(log.len(), ops.len(), "the log holds the issued ops alone");
    // unfed, the plan's own walk
    let mut unfed = aeiou::plan::Plan::new(m, "gpu", 0, 1);
    let (planned, _) = aeiou::exec::simulate(&mut unfed, 1_000_000, |_, _| 0).unwrap_or_else(|e| panic!("{e:#}"));
    let (mut a, mut b) = (issued(&ops), issued(&planned));
    a.sort();
    b.sort();
    assert_eq!(a, b);
    // the run's log fed back, as `dry-run --order` feeds it
    let mut replay = aeiou::plan::Plan::new(m, "gpu", 0, 1);
    let mut it = log.clone().into_iter();
    replay.order_from_log(Box::new(move || Ok(it.next().map_or(0.into(), aeiou::order::Fed::from))));
    let mut again = Vec::new();
    while let Some(p) = replay.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let aeiou::plan::Planned::Op(r) = p {
            again.push(format!("{} {} {}", r.plan, r.op().kind.name(), r.path));
        }
    }
    again.sort();
    assert_eq!(again, a);
}

/// The executor counts a judged group alone, with its host lateness summed over its lane's
/// ops: of four lanes 5 ns apart, W = 5 and M = 5 judge two; the simulated host is on time.
#[test]
fn the_executor_judges_the_window_and_sums_lateness() {
    let arrive = json!({"compute": {"ns": {"mul": [{"index": "s"}, 5]}}});
    let m = model_of(doc(Some(json!({"warmup": 5, "measured": 5})), 4,
        json!([arrive, {"group": {"name": crate::common::gname(), "measure": "r", "body": [stat(json!({"index": "s"}))]}}])));
    let mut plan = aeiou::plan::Plan::new(m, "gpu", 0, 1);
    let (_, stats) = aeiou::exec::simulate(&mut plan, 1_000_000, |_, _| 1).unwrap();
    let r = &stats.spans["r"];
    assert_eq!(r.len(), 2);
    assert!(r.iter().all(|&(_, d, late, _)| d == 1 && late == 0), "{r:?}");
}

/// `dry-run --metrics-json` carries each measured group's judged count and its D as planned and
/// on the demand clock (stage 4, point (9)): the catalog's floor and α check read it.
#[test]
fn the_metrics_json_carries_the_groups() {
    let r = dry(doc(None, 2, json!([step("ttft", 10, 5)])));
    let j = aeiou::dryrun::groups_json(&r.total);
    assert_eq!(j["ttft"]["n"], 2);
    assert_eq!(j["ttft"]["planned_ns"]["p50"], 15);
    assert_eq!(j["ttft"]["planned_ns"]["p99"], 30);
    assert_eq!(j["ttft"]["planned_ns"]["max"], 30);
    assert_eq!(j["ttft"]["demand_ns"]["mean"], 10);
    assert_eq!(j["ttft"]["demand_ns"]["p90"], 10);
    let h = aeiou::dryrun::history_json(&r.total);
    assert_eq!(h["ops"], 0);
}

/// What a run reports of a timeline beyond its groups (stage 6 of brief item 83 (i), P7 (h)):
/// the recompute part of its computes from time zero on, and each cache's fill as the walk
/// first issues an op planned at or past W and at its end. Two lanes store a key a step after
/// its op, four keys each, a compute of 100 and a recompute of 7 a step: when the first op at
/// 300 is issued each lane has stored two.
#[test]
fn a_run_tallies_recompute_and_the_caches_fill() {
    let key = json!({"add": [{"mul": [{"index": "s"}, 100]}, {"mod": [{"index": "i"}, 4]}]});
    let doc = json!({"ast": "0.37", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl",
            "window": {"warmup": 300, "measured": 1000},
            "caches": [{"name": "c", "order": [{"cached": "touched"}], "capacity": 8}],
            "body": [{"parallel": {"index": "s", "width": 2, "body": [
                {"loop": {"index": "i", "to": 10, "body": [
                    {"compute": {"ns": 100, "recompute": 7}},
                    {"let": {"name": "k", "value": key}},
                    stat(json!({"ref": "k"})),
                    {"store": {"cache": "c", "keys": {"index": "j", "count": 1, "key": {"ref": "k"}}}}]}}]}}]}}]}}});
    let m = model_of(doc);
    let mut plan = aeiou::plan::Plan::new(m, "gpu", 0, 1);
    aeiou::exec::simulate(&mut plan, 1_000_000, |_, _| 0).unwrap_or_else(|e| panic!("{e:#}"));
    let t = plan.take_tally();
    assert_eq!((t.recomputes, t.recompute_ns), (20, 140));
    let fill = |used, entries| aeiou::vm::CacheFill { used, entries, capacity: Some(8), bytes: false };
    assert_eq!(t.at_w["c"], fill(4, 4));
    assert_eq!(t.at_end["c"], fill(8, 8));
    // two copies' added: summed
    let mut two = t.clone();
    two.add(&t);
    assert_eq!((two.recompute_ns, two.at_end["c"]), (280, aeiou::vm::CacheFill { used: 16, entries: 16, capacity: Some(16), bytes: false }));
}

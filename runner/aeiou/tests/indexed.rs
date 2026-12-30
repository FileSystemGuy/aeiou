//! Contract 0.31 (`DESIGN_REVIEW.md` §3.100, the note "Item 84's contract: designed and
//! approved", D1 and D2; brief item 84): a timeline's caches and resources declared `count`
//! times, each member its own, named with `index`; a `parallel` over `from + step × k`; and a
//! timeline whose lanes' draws are keyed with the actor instance left out (`keyed: "lanes"`).

use aeiou::eval::{build_model, Config, Params};
use aeiou::vm::{actor_counts, run_actor, Control, Op, OpCtx, Sink};
use serde_json::{json, Value};

#[derive(Default)]
struct Rec(Vec<String>);

impl<'m, 'a> Sink<'m, 'a> for Rec {
    fn op(&mut self, op: &Op, _ctx: &OpCtx) -> anyhow::Result<()> {
        self.0.push(op.path.to_string());
        Ok(())
    }
    fn control(&mut self, _c: Control<'a>, _ctx: &OpCtx) -> anyhow::Result<()> {
        Ok(())
    }
}

fn doc_n(body: Value, actors: i64) -> String {
    json!({"ast": "0.36", "name": "t", "params": {"n": {"default": 2}},
           "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 1000000, "size": {"const": 1}, "seed": 1}},
           "actors": {"gpu": {"count": actors, "body": body}}}).to_string()
}

/// Each actor instance's ops, in walk order.
fn walk_n(text: &str, check: bool) -> Result<Vec<Vec<String>>, String> {
    let cfg = Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let ast = if check {
        aeiou::load_str(text).map_err(|e| format!("{e:#}"))?.ast
    } else {
        let ast = aeiou::ast::parse(text).map_err(|e| format!("{e:#}"))?;
        aeiou::sites::annotate(&ast);
        ast
    };
    let params = Params::new(&ast, &cfg).map_err(|e| format!("{e:#}"))?;
    let model = build_model(&ast, &cfg, &params).map_err(|e| format!("{e:#}"))?;
    let mut out = Vec::new();
    for (name, count) in actor_counts(&model).map_err(|e| format!("{e:#}"))? {
        for a in 0..count {
            out.push(run_actor(&model, name, a, count, Rec::default()).map_err(|e| format!("{e:#}"))?.0);
        }
    }
    Ok(out)
}

fn walk(body: Value) -> Vec<String> {
    walk_n(&doc_n(body, 1), true).unwrap_or_else(|e| panic!("{e}")).remove(0)
}

fn walk_fails(body: Value, needle: &str) {
    match walk_n(&doc_n(body, 1), false) {
        Ok(ops) => panic!("walked, wanted `{needle}`: {ops:?}"),
        Err(e) => assert!(e.contains(needle), "wanted `{needle}` in:\n{e}"),
    }
}

fn refused(body: Value) -> Vec<String> {
    let ast = aeiou::ast::parse(&doc_n(body, 1)).expect("parses");
    aeiou::validate::check(&ast)
}

fn stat(id: Value) -> Value {
    json!({"stat": {"file": {"file": {"dataset": "d", "id": id}}}})
}

fn r(name: &str) -> Value {
    json!({"ref": name})
}

fn let_(name: &str, value: Value) -> Value {
    json!({"let": {"name": name, "value": value}})
}

fn compute(ns: Value) -> Value {
    json!({"compute": {"ns": ns}})
}

fn shared(id: i64, n: i64) -> Value {
    json!({"shared": {"id": id, "n": n}})
}

fn keys(s: Value) -> Value {
    crate::common::chunk_keys(s, json!(1), json!(0), None)
}

/// A lookup of `s` in member `index` of cache `t`, the leading run held bound to `bind`.
fn lk(index: i64, s: Value, bind: &str) -> Value {
    json!({"store": {"cache": "t", "index": index, "keys": keys(s), "present": "touch", "found": bind}})
}

fn tl(caches: Value, resources: Value, body: Value) -> Value {
    json!({"timeline": {"name": "tl", "caches": caches, "resources": resources, "body": body}})
}

fn lru(capacity: i64, count: Value) -> Value {
    json!([{"name": "t", "order": [{"cached": "touched"}], "capacity": capacity, "count": count}])
}

// ---------------------------------------------------------------- D1: members

/// Each member of a cache declared `count` times is a cache of its own: what one holds the
/// other does not, and each has its own capacity.
#[test]
fn each_member_of_a_cache_is_a_cache_of_its_own() {
    let body = json!([tl(lru(1, json!({"param": "n"})), json!([]), json!([
        lk(0, shared(1, 1), "a0"),       // member 0 stores A
        lk(1, shared(1, 1), "a1"),       // member 1 does not hold it: a miss
        lk(1, shared(2, 1), "b1"),       // member 1 evicts its A for B; member 0 keeps its A
        lk(0, shared(1, 1), "a0b"),      // found in member 0
        lk(1, shared(1, 1), "a1b"),      // gone from member 1
        stat(r("a0")), stat(r("a1")), stat(r("a0b")), stat(r("a1b"))]))]);
    assert_eq!(walk(body), ["d/0", "d/0", "d/1", "d/0"]);
}

/// `holds`, `touch`, and the fill (`used`, `entries`) name a member by `index`; a name with no
/// index is member 0, as a cache with no `count` has.
#[test]
fn holds_touch_and_the_fill_name_a_member() {
    let body = json!([tl(lru(4, json!(2)), json!([]), json!([
        lk(1, shared(1, 2), "a"),
        {"holds": {"cache": "t", "index": 1, "keys": keys(shared(1, 2)), "bind": "h1"}},
        {"holds": {"cache": "t", "keys": keys(shared(1, 2)), "bind": "h0"}},
        {"touch": {"cache": "t", "index": 1, "keys": keys(shared(1, 2))}},
        stat(json!({"len": "h1"})), stat(json!({"len": "h0"})),
        stat(json!({"used": {"cache": "t", "index": 1}})),
        stat(json!({"entries": {"cache": "t", "index": 0}})),
        stat(json!({"used": "t"}))]))]);
    assert_eq!(walk(body), ["d/2", "d/0", "d/2", "d/0", "d/0"]);
}

/// An index outside `0..count` is the walk's refusal, as an index past an array's end is.
#[test]
fn an_index_outside_the_members_is_refused() {
    walk_fails(json!([tl(lru(1, json!(2)), json!([]), json!([lk(2, shared(1, 1), "a")]))]),
        "cache `t`: index 2, outside its 2 members");
    walk_fails(json!([tl(lru(1, json!(2)), json!([]), json!([lk(-1, shared(1, 1), "a")]))]),
        "cache `t`: index -1, outside its 2 members");
    walk_fails(json!([tl(json!([]), json!([{"name": "s", "capacity": 1, "count": 2}]), json!([
        {"acquire": {"resource": "s", "index": 3, "n": 1, "hold": "h"}}]))]),
        "resource `s`: index 3, outside its 2 members");
    walk_fails(json!([tl(lru(1, json!(-1)), json!([]), json!([]))]), "cache `t`: count -1");
}

/// A resource's members are queues of their own: lanes on one member wait for each other, lanes
/// on two do not.
#[test]
fn each_member_of_a_resource_is_a_queue_of_its_own() {
    // four lanes at instants 0..4, each holding a unit for 10 ns; lane w on member w mod m
    let run = |m: i64| {
        walk(json!([tl(json!([]), json!([{"name": "s", "capacity": 1, "count": m}]), json!([
            {"parallel": {"index": "w", "width": 4, "join": false, "body": [
                compute(json!({"index": "w"})),
                {"acquire": {"resource": "s", "index": {"mod": [{"index": "w"}, m]}, "n": 1, "hold": "h"}},
                stat(json!({"now": {}})),
                compute(json!(10)),
                {"release": {"hold": "h"}}]}}]))]))
    };
    // one member: each lane waits for the one before
    assert_eq!(run(1), ["d/0", "d/10", "d/20", "d/30"]);
    // two: lanes 0 and 1 at once, 2 behind 0, 3 behind 1
    assert_eq!(run(2), ["d/0", "d/1", "d/10", "d/11"]);
}

/// A timed eviction ticks every member, each by its own fill, and runs its `on_evict` body for
/// each victim with `member` the member it was evicted from.
#[test]
fn a_timed_cache_ticks_every_member_by_its_own_fill() {
    let caches = json!([{"name": "t", "order": [{"cached": "touched"}], "capacity": 2, "count": 2,
        "evict": {"every": 100, "when": {"ge": [{"used": "t"}, 2]}, "count": 1},
        "on_evict": {"lanes": 1, "body": [stat(json!({"add": [{"member": {}}, 7]}))]}}]);
    // member 1 fills to 2 (A, B), member 0 holds one (C): at the tick only member 1 evicts, A
    let body = json!([tl(caches, json!([]), json!([
        lk(1, shared(1, 1), "a"), lk(1, shared(2, 1), "b"), lk(0, shared(3, 1), "c"),
        compute(json!(150)),
        lk(1, shared(1, 1), "a2"), lk(0, shared(3, 1), "c2"),
        stat(r("a2")), stat(r("c2"))]))]);
    // the victim's body at the tick, reading the member it was evicted from, then A missed in
    // member 1 and C found in member 0
    assert_eq!(walk(body), ["d/8", "d/0", "d/1"]);
}

// ---------------------------------------------------------------- D2: global ids and keys

/// A `parallel` with `from` and `step` takes `from + step × k`: its sub-actors' index, and the
/// value a draw is keyed by.
#[test]
fn a_parallel_runs_over_from_and_step() {
    let body = json!([{"parallel": {"index": "s", "width": 3, "from": 5, "step": {"param": "n"}, "body": [stat(json!({"index": "s"}))]}}]);
    assert_eq!(walk(body), ["d/5", "d/7", "d/9"]);
    // inside a timeline, as lanes
    let body = json!([tl(json!([]), json!([]), json!([
        {"parallel": {"index": "s", "width": 3, "from": 1, "step": 4, "join": false, "body": [compute(json!({"index": "s"})), stat(json!({"index": "s"}))]}}]))]);
    assert_eq!(walk(body), ["d/1", "d/5", "d/9"]);
    walk_fails(json!([{"parallel": {"index": "s", "width": 2, "step": 0, "body": []}}]), "parallel `s`: step 0, not positive");
}

/// In a timeline keyed by its lanes, a draw is the same on every actor instance at the same
/// indices; in one keyed by the actor (the default), it is not.
#[test]
fn a_timeline_keyed_by_lanes_draws_the_same_on_every_instance() {
    let draw = json!({"draw": {"uniform": {"lo": 0, "hi": 1000000}}});
    let body = |keyed: Option<&str>| {
        let mut t = json!({"name": "tl", "body": [
            {"parallel": {"index": "s", "width": 2, "from": {"actor": "id"}, "step": 2, "join": false, "body": [
                let_("x", draw.clone()), stat(r("x"))]}}]});
        if let Some(k) = keyed {
            t["keyed"] = json!(k);
        }
        json!([{"timeline": t}])
    };
    // actor 0 serves sessions 0 and 2, actor 1 sessions 1 and 3; keyed by lanes, session 2's
    // draw on actor 0 is what a walk of one actor over sessions 0..4 draws for it
    let lanes = walk_n(&doc_n(body(Some("lanes")), 2), true).unwrap();
    let one = walk_n(&doc_n(json!([{"timeline": {"name": "tl", "keyed": "lanes", "body": [
        {"parallel": {"index": "s", "width": 4, "join": false, "body": [let_("x", draw.clone()), stat(r("x"))]}}]}}]), 1), true).unwrap();
    assert_eq!(lanes[0], [one[0][0].clone(), one[0][2].clone()]);
    assert_eq!(lanes[1], [one[0][1].clone(), one[0][3].clone()]);
    // keyed by the actor, the instances draw apart from the single walk
    let actor = walk_n(&doc_n(body(None), 2), true).unwrap();
    assert_ne!(actor[1], lanes[1]);
}

/// RC2 review: on a lane of a timeline keyed by its lanes, `x @ i` of a drawing `let` around the
/// timeline was drawn with the lanes' key, not the actor's its `let` was drawn with: on every
/// instance but the first it was not `x`. A definition of the timeline's own keeps the lanes' key.
#[test]
fn an_at_of_a_binding_around_a_timeline_keyed_by_lanes_is_the_bindings_value() {
    let draw = json!({"draw": {"uniform": {"lo": 0, "hi": 1000000}}});
    let at = |n: &str, i: &str| json!({"at": {"ref": n, "index": {"index": i}}});
    let body = |keyed: &str| json!([{"loop": {"index": "i", "to": 2, "body": [
        let_("x", draw.clone()),
        let_("w", json!({"mod": [{"add": [r("x"), draw]}, 1000000]})),     // through a sibling
        stat(r("x")), stat(r("w")),
        {"timeline": {"name": "tl", "keyed": keyed, "body": [
            {"parallel": {"index": "s", "width": 2, "body": [
                stat(r("x")), stat(at("x", "i")), stat(at("w", "i")), stat(json!({"at": {"ref": "x", "index": 0}})),
                {"loop": {"index": "k", "to": 1, "body": [
                    let_("z", draw.clone()),
                    {"parallel": {"index": "q", "width": 1, "body": [stat(r("z")), stat(at("z", "k"))]}}]}}]}}]}}]}}]);
    let actor = walk_n(&doc_n(body("actor"), 2), true).unwrap();
    let lanes = walk_n(&doc_n(body("lanes"), 2), true).unwrap();
    let mut own = Vec::new();
    for (a, (ops, by_actor)) in lanes.iter().zip(&actor).enumerate() {
        for (i, it) in ops.chunks(14).enumerate() {
            let around = |o: &[String]| [&o[..6], &o[8..12]].concat();
            let (x, w, x0) = (&it[0], &it[1], &ops[0]);
            assert_eq!(it.len(), 14);
            for lane in [&it[2..8], &it[8..14]] {
                assert_eq!(lane[..4], [x.clone(), x.clone(), w.clone(), x0.clone()], "instance {a}, i {i}");
                assert_eq!(lane[4], lane[5], "instance {a}, i {i}: a binding of the lane's own");
            }
            assert_eq!(around(it), around(&by_actor[14 * i..14 * (i + 1)]), "instance {a}, i {i}");
        }
        own.push([&ops[6], &ops[12], &ops[20], &ops[26]]);
    }
    assert_ne!(lanes[0][0], lanes[1][0], "the instances draw apart around the timeline");
    assert_eq!(own[0], own[1], "and the same on its lanes");
}

// ---------------------------------------------------------------- the validator

#[test]
fn the_validator_holds_counts_indices_and_keys_to_their_forms() {
    let errs = refused(json!([tl(json!([{"name": "t", "order": [{"cached": "touched"}], "capacity": 1, "count": {"now": {}}}]), json!([]), json!([]))]));
    assert!(errs.iter().any(|e| e.contains("cache `t`: its `count` reads `now`; a count reads only parameters and literals (V33)")), "{errs:?}");
    let errs = refused(json!([tl(json!([]), json!([{"name": "s", "capacity": 1, "count": {"ref": "x"}}]), json!([]))]));
    assert!(errs.iter().any(|e| e.contains("resource `s`: its `count` reads `ref`; a count reads only parameters and literals (V34)")), "{errs:?}");
    // a key other than the actor's or the lanes' is no document
    let e = aeiou::ast::parse(&doc_n(json!([{"timeline": {"name": "tl", "keyed": "host", "body": []}}]), 1)).unwrap_err().to_string();
    assert!(e.contains("unknown variant `host`, expected `actor` or `lanes`"), "{e}");
    // the version: 0.31 added each of these; the floor is 0.32 since item 85, which reads them all,
    // and a document below it is refused whatever it holds
    for body in [
        json!([tl(lru(1, json!(2)), json!([]), json!([]))]),
        json!([{"parallel": {"index": "s", "width": 1, "from": 1, "body": []}}]),
        json!([{"timeline": {"name": "tl", "keyed": "lanes", "body": []}}]),
        json!([tl(lru(1, json!(1)), json!([]), json!([lk(0, shared(1, 1), "a")]))]),
    ] {
        let text = doc_n(body, 1);
        let ast = aeiou::ast::parse(&text).expect("parses");
        let errs = aeiou::validate::check(&ast);
        assert!(!errs.iter().any(|e| e.contains("contract")), "{errs:?}");
        let e = format!("{:#}", aeiou::load_str(&text.replace("\"0.36\"", "\"0.31\"")).err().expect("refused"));
        assert!(e.contains("ast version `0.31` is not one this runner reads"), "{e}");
    }
}

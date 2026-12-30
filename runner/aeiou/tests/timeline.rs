//! Contract 0.15 (`DESIGN_REVIEW.md` §3.99, brief items 71 and 72): the `timeline` and its lanes
//! taken in planned order, `publish`, `published`, and `entry`, a `parallel` not joined, `prev`,
//! and `array`, as the dry run walks them.

use aeiou::eval::{build_model, Config, Params};
use aeiou::vm::{actor_counts, run_actor, Control, Op, OpCtx, Sink};
use serde_json::{json, Value};

/// The ops (by path) and the computes (`+ns`) in the order the walk gave them.
#[derive(Default)]
struct Rec(Vec<String>);

impl<'m, 'a> Sink<'m, 'a> for Rec {
    fn op(&mut self, op: &Op, _ctx: &OpCtx) -> anyhow::Result<()> {
        self.0.push(op.path.to_string());
        Ok(())
    }
    fn control(&mut self, c: Control<'a>, _ctx: &OpCtx) -> anyhow::Result<()> {
        if let Control::Compute { ns } = c {
            self.0.push(format!("+{ns}"));
        }
        Ok(())
    }
}

fn doc(params: Value, body: Value) -> String {
    crate::common::bound_once(json!({"ast": "0.36", "name": "t", "params": params,
           "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 1000, "size": {"const": 1}, "seed": 1}},
           "actors": {"gpu": {"body": body}}})).to_string()
}

fn walk_with(text: &str, seed: u64) -> Result<Vec<String>, String> {
    let loaded = aeiou::load_str(text).map_err(|e| format!("{e:#}"))?;
    let cfg = Config { seed, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let params = Params::new(&loaded.ast, &cfg).map_err(|e| format!("{e:#}"))?;
    let model = build_model(&loaded.ast, &cfg, &params).map_err(|e| format!("{e:#}"))?;
    let mut out = Vec::new();
    for (name, count) in actor_counts(&model).map_err(|e| format!("{e:#}"))? {
        for a in 0..count {
            out.extend(run_actor(&model, name, a, count, Rec::default()).map_err(|e| format!("{e:#}"))?.0);
        }
    }
    Ok(out)
}

fn walk(body: Value) -> Vec<String> {
    walk_with(&doc(json!({}), body), 1).unwrap_or_else(|e| panic!("{e}"))
}

fn fails(body: Value, needle: &str) {
    match walk_with(&doc(json!({}), body), 1) {
        Ok(ops) => panic!("walked, wanted `{needle}`: {ops:?}"),
        Err(e) => assert!(e.contains(needle), "wanted `{needle}` in:\n{e}"),
    }
}

/// The messages `aeiou check` gives a document.
fn refused(body: Value) -> Vec<String> {
    let ast = aeiou::ast::parse(&doc(json!({}), body)).expect("parses");
    aeiou::validate::check(&ast)
}

fn stat(id: Value) -> Value {
    json!({"stat": {"file": {"file": {"dataset": "d", "id": id}}}})
}

fn compute(ns: Value) -> Value {
    json!({"compute": {"ns": ns}})
}

fn tl(body: Value) -> Value {
    json!({"timeline": {"name": "tl", "body": body}})
}

// ---------------------------------------------------------------- planned order

/// A lane runs until its next `compute`, which moves its planned clock; the lane planned
/// soonest goes next. A `parallel` not joined lets its parent go on at once.
#[test]
fn lanes_take_their_steps_in_planned_order() {
    let body = json!([tl(json!([
        {"parallel": {"index": "k", "width": 2, "join": false, "body": [
            compute(json!({"add": [{"mul": [{"index": "k"}, 10]}, 5]})), stat(json!({"add": [50, {"index": "k"}]}))]}},
        {"loop": {"index": "i", "to": 3, "body": [stat(json!({"index": "i"})), compute(json!(10))]}}]))]);
    // main at 0, 10, 20; sub-agent 0 at 5, sub-agent 1 at 15
    assert_eq!(walk(body), ["d/0", "+10", "+5", "+15", "d/50", "d/1", "+10", "d/51", "d/2", "+10"]);
}

/// A joined `parallel` holds its parent until the last of its sub-actors has ended, and the
/// parent goes on at that sub-actor's planned end, beside a lane that was not joined.
#[test]
fn a_joined_parallel_holds_its_parent_until_its_last_sub_actor_ends() {
    let body = json!([tl(json!([
        {"parallel": {"index": "w", "width": 1, "join": false, "body": [compute(json!(12)), stat(json!(90)), compute(json!(10)), stat(json!(91))]}},
        {"parallel": {"index": "k", "width": 2, "body": [
            compute(json!({"add": [{"mul": [{"index": "k"}, 10]}, 5]})), stat(json!({"add": [50, {"index": "k"}]}))]}},
        stat(json!(0))]))]);
    assert_eq!(walk(body), ["+12", "+5", "+15", "d/50", "d/90", "+10", "d/51", "d/0", "d/91"]);
}

/// Two lanes planned for the same time go in the order of their lane keys (the parent before
/// its sub-actors, a fork's sub-actors by index, an earlier fork's before a later one's),
/// never in the order they were put back.
#[test]
fn a_tie_is_broken_by_the_lane_key_not_by_insertion() {
    let body = json!([tl(json!([
        {"parallel": {"index": "c", "width": 1, "join": false, "body": [compute(json!(5)), stat(json!(2))]}},
        compute(json!(2)), compute(json!(3)), stat(json!(1))]))]);
    // the sub-actor was put back for 5 before main was; main's key is the smaller
    assert_eq!(walk(body), ["+2", "+5", "+3", "d/1", "d/2"]);
}

/// A lane's draws are keyed on its position as anywhere else, so another lane beside it
/// changes none of them.
#[test]
fn a_lanes_draws_do_not_depend_on_the_lanes_beside_it() {
    let main = json!({"loop": {"index": "i", "to": 20, "body": [
        {"let": {"name": "x", "value": {"draw": {"uniform": {"lo": 0, "hi": 500}}}}},
        stat(json!({"ref": "x"})), compute(json!(7))]}});
    // a draw's site is its node's path, so the lane beside stays where it is, of width 0 or 3
    let beside = |w: i64| json!({"parallel": {"index": "o", "width": w, "join": false, "body": [
        {"loop": {"index": "j", "to": 5, "body": [
            {"let": {"name": "y", "value": {"draw": {"uniform": {"lo": 500, "hi": 1000}}}}},
            stat(json!({"ref": "y"})), compute(json!(11))]}}]}});
    let alone: Vec<String> = walk(json!([tl(json!([beside(0), main.clone()]))])).into_iter().filter(|s| s.starts_with("d/")).collect();
    let with: Vec<String> = walk(json!([tl(json!([beside(3), main]))])).into_iter().filter(|s| s.starts_with("d/") && s[2..].parse::<i64>().unwrap() < 500).collect();
    assert_eq!(alone.len(), 20);
    assert_eq!(alone, with);
}

// ---------------------------------------------------------------- publish, published, entry

/// `published` counts the entries planned before the reading lane's step; `entry` reads one
/// of them by its place in planned order.
#[test]
fn a_lane_reads_what_the_others_published_before_its_planned_time() {
    let body = json!([tl(json!([
        {"parallel": {"index": "k", "width": 1, "join": false, "body": [
            compute(json!(15)),
            stat(json!({"published": "tl"})),
            stat(json!({"entry": {"timeline": "tl", "index": 1, "key": "v"}}))]}},
        {"loop": {"index": "i", "to": 3, "body": [
            {"publish": {"timeline": "tl", "values": {"v": {"mul": [{"index": "i"}, 7]}}}},
            compute(json!(10))]}}]))]);
    assert_eq!(walk(body), ["+10", "+15", "+10", "d/2", "d/7", "+10"]);
}

#[test]
fn an_entry_not_yet_published_or_a_key_it_lacks_is_refused_when_walked() {
    fails(json!([tl(json!([stat(json!({"entry": {"timeline": "tl", "index": 0, "key": "v"}})), {"publish": {"timeline": "tl", "values": {"v": 1}}}]))]),
          "entry 0 of timeline `tl`: 0 published");
    fails(json!([tl(json!([{"publish": {"timeline": "tl", "values": {"v": 1}}},
                           stat(json!({"entry": {"timeline": "tl", "index": 0, "key": "w"}})), {"publish": {"timeline": "tl", "values": {"w": 2}}}]))]),
          "entry 0 of timeline `tl` has no `w`");
}

/// Entries in groups (contract 0.17): `publish` puts an entry in its `group` (0 when none is
/// given), and `published` and `entry` count and index within one group, so a session's pool
/// is its own in a timeline every session of an engine shares.
#[test]
fn entries_in_groups_are_counted_and_indexed_within_their_group() {
    let put = |g: Option<i64>, v: i64| match g {
        Some(g) => json!({"publish": {"timeline": "tl", "group": g, "values": {"v": v}}}),
        None => json!({"publish": {"timeline": "tl", "values": {"v": v}}}),
    };
    let body = json!([tl(json!([
        put(None, 1), put(Some(1), 2), put(Some(1), 3), put(Some(0), 4),
        stat(json!({"published": "tl"})),
        stat(json!({"published": {"timeline": "tl", "group": 1}})),
        stat(json!({"published": {"timeline": "tl", "group": {"add": [6, 1]}}})),
        stat(json!({"entry": {"timeline": "tl", "group": 1, "index": 1, "key": "v"}})),
        stat(json!({"entry": {"timeline": "tl", "index": 1, "key": "v"}})),
        stat(json!({"entry": {"timeline": "tl", "group": 0, "index": 0, "key": "v"}}))]))]);
    assert_eq!(walk(body), ["d/2", "d/2", "d/0", "d/3", "d/4", "d/1"]);
    fails(json!([tl(json!([put(Some(1), 2), stat(json!({"entry": {"timeline": "tl", "group": 1, "index": 1, "key": "v"}})), put(Some(1), 3)]))]),
          "entry 1 of group 1 of timeline `tl`: 1 published");
    // a group is an integer
    let e = refused(json!([tl(json!([{"publish": {"timeline": "tl", "group": "s", "values": {"v": 1}}}]))]));
    assert!(e.iter().any(|m| m.contains("expected an integer, got a string (V27)")), "{e:#?}");
}

/// The timeline ends when its last lane does, and the actor goes on after it; a second timeline, which
/// a run could not walk (RC3), is refused, and so is one a loop would walk again.
#[test]
fn a_timeline_ends_with_its_last_lane_and_is_its_actors_only_one() {
    let pub_one = json!({"publish": {"timeline": "tl", "values": {"v": 3}}});
    let one = tl(json!([pub_one, {"parallel": {"index": "k", "width": 1, "join": false, "body": [compute(json!(9)), stat(json!(9))]}}]));
    assert_eq!(walk(json!([one, stat(json!(100))])), ["+9", "d/9", "d/100"]);
    let e = refused(json!([one, stat(json!(100)), tl(json!([stat(json!(1))]))]));
    assert!(e.iter().any(|m| m.contains("body/2/timeline: a second timeline in one actor")), "{e:#?}");
    let e = refused(json!([{"loop": {"index": "l", "to": 2, "body": [one]}}]));
    assert!(e.iter().any(|m| m.contains("a timeline in a `loop`")), "{e:#?}");
}

#[test]
fn what_a_timeline_may_not_hold_is_refused_when_walked() {
    fails(json!([tl(json!([{"barrier": {"scope": "global"}}]))]), "inside a timeline");
    fails(json!([tl(json!([{"loader": {"name": "q", "index": "b", "workers": 1, "prefetch": 1, "batches": 1, "body": []}}]))]), "inside a timeline");
}

// ---------------------------------------------------------------- prev

/// `prev(x, init)`: the value `x` took in the previous iteration of its loop, `init` in the
/// first; the same as `x @ (i - 1)` for a positional `x`, read rather than recomputed.
#[test]
fn prev_is_the_value_of_the_previous_iteration() {
    let prev = |r: &str, init: Value| json!({"prev": {"ref": r, "init": init}});
    let body = json!([{"loop": {"index": "o", "to": 2, "body": [{"loop": {"index": "i", "to": 4, "body": [
        {"let": {"name": "y", "value": {"mul": [{"index": "i"}, 2]}}},
        {"let": {"name": "z", "value": prev("y", json!(50))}},
        {"let": {"name": "x", "value": {"add": [prev("x", json!({"mul": [{"index": "o"}, 100]})), {"index": "i"}]}}},
        {"let": {"name": "a", "value": {"cond": {"if": {"gt": [{"index": "i"}, 0]}, "then": {"at": {"ref": "y", "index": {"sub": [{"index": "i"}, 1]}}}, "else": 50}}}},
        stat(json!({"ref": "x"})), stat(json!({"ref": "z"})), stat(json!({"ref": "a"}))]}}]}}]);
    let ops = walk(body);
    let (x, z, a): (Vec<_>, Vec<_>, Vec<_>) = (ops.iter().step_by(3).cloned().collect(), ops.iter().skip(1).step_by(3).cloned().collect(), ops.iter().skip(2).step_by(3).cloned().collect());
    assert_eq!(x, ["d/0", "d/1", "d/3", "d/6", "d/100", "d/101", "d/103", "d/106"]);
    assert_eq!(z, a, "prev(y) is y @ (i - 1) for a positional y");
    assert_eq!(&z[..4], ["d/50", "d/0", "d/2", "d/4"]);
}

/// `prev` carries a lane's state that depends on what others published, which `@` could
/// not: `@` reaching a timeline read or a `prev` is refused when walked.
#[test]
fn prev_carries_state_from_the_timeline_and_at_may_not_reach_it() {
    let body = json!([tl(json!([
        {"parallel": {"index": "k", "width": 1, "join": false, "body": [
            {"loop": {"index": "j", "to": 3, "body": [{"publish": {"timeline": "tl", "values": {"v": 1}}}, compute(json!(10))]}}]}},
        {"loop": {"index": "i", "to": 3, "body": [
            compute(json!(5)),
            {"let": {"name": "n", "value": {"published": "tl"}}},
            {"let": {"name": "s", "value": {"add": [{"prev": {"ref": "s", "init": 0}}, {"ref": "n"}]}}},
            stat(json!({"ref": "s"}))]}}]))]);
    // the sub-agent publishes at 0, 10, 20; main reads at 5, 10, 15: 1, 1 (a tie: main's key first), 2
    assert_eq!(walk(body).into_iter().filter(|s| s.starts_with("d/")).collect::<Vec<_>>(), ["d/1", "d/2", "d/4"]);
    fails(json!([{"loop": {"index": "i", "to": 3, "body": [
        {"let": {"name": "a", "value": {"add": [{"prev": {"ref": "a", "init": 0}}, 1]}}},
        {"let": {"name": "b", "value": {"add": [{"ref": "a"}, 1]}}},
        {"let": {"name": "c", "value": {"cond": {"if": {"gt": [{"index": "i"}, 0]}, "then": {"at": {"ref": "b", "index": {"sub": [{"index": "i"}, 1]}}}, "else": 0}}}},
        stat(json!({"ref": "c"}))]}}]), "`prev` under `@`");
}

// ---------------------------------------------------------------- array

/// An `array`'s values are computed once, each with its index bound as a loop's, so its
/// draws are positional; `elem` and `len` read it as they read a parameter array.
#[test]
fn an_array_is_drawn_once_by_position_and_read_by_elem_and_len() {
    let body = json!([{"array": {"name": "bs", "count": 4, "index": "b", "value": {"draw": {"uniform": {"lo": 0, "hi": 1000}}}}},
        {"loop": {"index": "k", "to": {"len": "bs"}, "body": [stat(json!({"elem": {"array": "bs", "index": {"index": "k"}}}))]}},
        stat(json!({"elem": {"array": "bs", "index": 2}}))]);
    let text = doc(json!({}), body);
    let a = walk_with(&text, 1).unwrap();
    assert_eq!(a.len(), 5);
    assert_eq!(a[4], a[2], "computed once");
    assert_eq!(walk_with(&text, 1).unwrap(), a, "the same seed");
    assert_ne!(walk_with(&text, 2).unwrap(), a, "another seed");
    let distinct: std::collections::HashSet<_> = a[..4].iter().collect();
    assert_eq!(distinct.len(), 4, "each element at its own position: {a:?}");
    fails(json!([{"array": {"name": "bs", "count": 4, "index": "b", "value": 1}}, stat(json!({"elem": {"array": "bs", "index": 4}}))]),
          "elem: index 4 outside array `bs` of 4");
}

// ---------------------------------------------------------------- the checkers (V30 to V32)

#[test]
fn the_validator_holds_timelines_prev_and_arrays_to_their_rules() {
    let has = |body: Value, needle: &str| {
        let e = refused(body.clone());
        assert!(e.iter().any(|m| m.contains(needle)), "wanted `{needle}` for {body}:\n{e:#?}");
    };
    has(json!([{"publish": {"timeline": "tl", "values": {"v": 1}}}]), "(V30)");
    has(json!([stat(json!({"published": "tl"}))]), "(V30)");
    has(json!([tl(json!([tl(json!([]))]))]), "(V30)");
    has(json!([{"parallel": {"index": "k", "width": 1, "join": false, "body": []}}]), "(V30)");
    has(json!([tl(json!([{"channel": {"name": "q", "capacity": 1}}]))]), "(V30)");
    has(json!([tl(json!([{"publish": {"timeline": "tl", "values": {"v": 1}}}, stat(json!({"entry": {"timeline": "tl", "index": 0, "key": "w"}}))]))]), "(V30)");
    // `@` naming a definition that reads the timeline or `prev`
    has(json!([tl(json!([{"loop": {"index": "i", "to": 2, "body": [
        {"let": {"name": "n", "value": {"published": "tl"}}},
        {"let": {"name": "m", "value": {"cond": {"if": {"gt": [{"index": "i"}, 0]}, "then": {"at": {"ref": "n", "index": {"sub": [{"index": "i"}, 1]}}}, "else": 0}}}}]}}]))]), "(V30)");
    // prev outside a loop, of an unknown name, of a let not directly in its loop's body
    has(json!([{"let": {"name": "x", "value": {"prev": {"ref": "x", "init": 0}}}}]), "(V31)");
    has(json!([{"loop": {"index": "i", "to": 2, "body": [{"let": {"name": "x", "value": {"prev": {"ref": "q", "init": 0}}}}]}}]), "(V31)");
    has(json!([{"loop": {"index": "i", "to": 2, "body": [{"cond": {"if": true, "then": [{"let": {"name": "x", "value": {"prev": {"ref": "x", "init": 0}}}}]}}]}}]), "(V31)");
    // an array inside a loop, named as a parameter, or reading an unknown array
    has(json!([{"loop": {"index": "i", "to": 2, "body": [{"array": {"name": "bs", "count": 1, "index": "b", "value": 1}}]}}]), "(V32)");
    has(json!([stat(json!({"elem": {"array": "nope", "index": 0}}))]), "nope");
    let ok = json!([tl(json!([
        {"array": {"name": "bs", "count": 2, "index": "b", "value": {"index": "b"}}},
        {"parallel": {"index": "k", "width": 2, "join": false, "body": [{"publish": {"timeline": "tl", "values": {"v": {"elem": {"array": "bs", "index": {"index": "k"}}}}}}]}},
        {"loop": {"index": "i", "to": 2, "body": [
            {"let": {"name": "x", "value": {"add": [{"prev": {"ref": "x", "init": 0}}, {"published": "tl"}]}}},
            stat(json!({"entry": {"timeline": "tl", "index": 0, "key": "v"}}))]}}]))]);
    assert_eq!(refused(ok), Vec::<String>::new());
}

// ---------------------------------------------------------------- the run side

/// `aeiou run` issues a timeline's ops at their planned times (brief item 72 (7), `exec.rs`), on
/// the event loops (step 3) and on a thread a live lane under the blocking backends (step 4):
/// the op multiset dry-run walks (its fingerprint), no sooner than the plan; a `--time-scale`
/// is refused.
#[test]
fn run_issues_a_timeline_on_every_backend() {
    let rf = |n: &str| json!({"ref": n});
    let write = json!([{"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let read = json!([{"open": {"file": rf("f"), "flags": ["RDONLY"]}}, {"read": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let mut session = vec![json!({"compute": {"ns": {"mul": [{"index": "k"}, 100_000_000]}}}),
        json!({"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}}),
        json!({"submit": {"workers": "w", "body": write}}), json!({"compute": {"ns": 50_000_000}})];
    session.extend(read.as_array().unwrap().iter().cloned());
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "workers": [{"name": "w", "lanes": 2, "staging": 1 << 20}],
            "body": [{"parallel": {"index": "k", "width": 3, "body": session}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "run");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success());
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let t0 = std::time::Instant::now();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix]);
        let took = t0.elapsed();
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(fp(&r), fp(&dry), "{posix}: the run's ops are the plan's");
        assert!(String::from_utf8_lossy(&r.stdout).contains("by kind: open=6 close=6 read=3 write=3"), "{posix}");
        // session 2 reads at 250 ms of planned time
        assert!(took >= std::time::Duration::from_millis(250), "{posix}: {took:?}");
        for k in 0..3 {
            assert_eq!(std::fs::metadata(root.join(format!("kv/{k}"))).unwrap().len(), 4096);
        }
    }
    let root = dir.join("scaled");
    std::fs::create_dir_all(&root).unwrap();
    let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", "io_uring", "--time-scale", "2"]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{err}");
    assert!(err.contains("a timeline's planned clock is the workload"), "{err}");
}

/// An actor's ops around its timeline are issued (GitHub issue 1: the KV abstract makes its G3
/// directory before its timeline, and the run was refused): those before it in order, each done
/// before time zero, and those after it once every lane has ended. A failure there is the run's.
#[test]
fn ops_around_a_timeline_are_issued_in_order() {
    let rf = |n: &str| json!({"ref": n});
    let object = |name: &str, key: Value| json!({"let": {"name": name, "value": {"object": {"namespace": "kv", "fields": {"key": key}}}}});
    let doc = |before: Value| {
        let mut body = vec![object("g", json!(9)), object("late", json!(8))];
        body.extend(before.as_array().unwrap().iter().cloned());
        body.push(json!({"timeline": {"name": "tl", "body": [{"parallel": {"index": "k", "width": 2, "body": [
            object("f", json!({"index": "k"})), {"compute": {"ns": 100_000_000}},
            // the file made before time zero is there for every lane
            {"stat": {"file": rf("g")}},
            {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]}}]}}));
        // the lanes' files are there once the timeline has ended
        body.push(json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": 1}}}}}));
        body.push(json!({"rename": {"from": rf("g"), "to": rf("late")}}));
        json!({"ast": "0.36", "name": "t",
            "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
            "actors": {"gpu": {"count": 1, "body": body}}}).to_string()
    };
    let make = json!([{"open": {"file": rf("g"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("g"), "len": 4096}}, {"close": {"file": rf("g")}}]);
    let dir = crate::common::tmpdir("timeline", "around");
    let ast = dir.join("t.ast.json");
    let a = ast.to_str().unwrap();
    let out = |args: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).output().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    std::fs::write(&ast, crate::common::bound_once_text(&doc(make))).unwrap();
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix]);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert!(fp(&r).is_some() && fp(&r) == fp(&dry), "{posix}: the run's ops are the plan's");
        assert!(root.join("kv/8").exists() && !root.join("kv/9").exists(), "{posix}: the rename after the timeline");
    }
    // an op before the timeline that fails ends the run, named
    std::fs::write(&ast, crate::common::bound_once_text(&doc(json!([{"open": {"file": rf("g"), "flags": ["RDONLY"]}}, {"close": {"file": rf("g")}}])))).unwrap();
    for posix in ["io_uring", "sync"] {
        let root = dir.join(format!("{posix}-fails"));
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix]);
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(!r.status.success() && err.contains("open") && err.contains("kv/9") && err.contains("ENOENT"), "{posix}: {err}");
        assert!(!root.join("kv/0").exists(), "{posix}: the timeline never started");
    }
}

/// The dry run says when a timeline's last lane ends (GitHub issue 3: a run that would sit for
/// days after its window said nothing of it beforehand).
#[test]
fn the_dry_run_says_when_the_last_lane_ends() {
    let text = json!({"ast": "0.36", "name": "t", "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl",
        "body": [{"parallel": {"index": "k", "width": 3, "body": [{"compute": {"ns": {"mul": [{"index": "k"}, 45_000_000_000i64]}}}]}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "ends");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", ast.to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(stdout.lines().any(|l| l == "timeline: the last lane ends 90.0 s after time zero, on ideal storage"), "{stdout}");
}

/// Under a blocking backend a timeline's executor lanes take a thread while they live (brief
/// item 72 (7) step 4): a lane gives its thread back when it ends, so sub-lanes one after
/// another share one, and the run's threads are the actor's and the most lanes live at once
/// (a lane takes its thread 250 ms before its first op, so they are 300 ms apart).
#[test]
fn blocking_timeline_lanes_reuse_their_threads() {
    let rf = |n: &str| json!({"ref": n});
    let session = json!([
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}},
        {"compute": {"ns": 300_000_000}}]);
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl",
            "body": [{"loop": {"index": "k", "to": 5, "body": [{"parallel": {"index": "j", "width": 1, "body": session}}]}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "reuse");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let a = ast.to_str().unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", a, "--replicas", "1", "--root", dir.to_str().unwrap(), "--posix", "sync"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(stdout.contains("by kind: open=5 close=5 write=5"), "{stdout}");
    let threads = stdout.lines().filter(|l| l.starts_with("elapsed ")).find_map(|l| l.split("threads ").nth(1)).and_then(|t| t.split_whitespace().next()).unwrap();
    assert_eq!(threads, "2", "the actor's thread and one lane thread: {stdout}");
}

/// A lane's op that fails under a blocking backend ends the run with the op's error, naming the
/// op and its lane, and the driver's other lanes stop (brief item 72 (7) step 4).
#[test]
fn a_failing_op_on_a_blocking_timeline_lane_ends_the_run() {
    let rf = |n: &str| json!({"ref": n});
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"parallel": {"index": "k", "width": 2, "body": [
            {"compute": {"ns": {"mul": [{"index": "k"}, 50_000_000]}}},
            {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
            {"open": {"file": rf("f"), "flags": ["RDONLY"]}}, {"close": {"file": rf("f")}}]}}]}}]},
            // another actor's timeline, still waiting on its plan, stops on the abort
            "host": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"compute": {"ns": 400_000_000}},
                {"let": {"name": "g", "value": {"object": {"namespace": "kv", "fields": {"key": 7}}}}},
                {"open": {"file": rf("g"), "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": rf("g")}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "fail");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.to_str().unwrap(), "--posix", "sync"]).output().unwrap();
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(!r.status.success(), "{err}");
    assert!(err.contains("open kv/0 on timeline lane"), "{err}");
    assert!(!dir.join("kv/7").exists(), "the other actor stopped before its op");
}

/// A blocking timeline over more paths than the planner holds before it first retires them
/// (`exec::RETIRE_FLOOR`) issues every op, the planner forgetting the paths completed.
#[test]
fn a_blocking_timeline_over_many_paths_retires_them() {
    let rf = |n: &str| json!({"ref": n});
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 0, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"loop": {"index": "k", "to": 1500, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
            {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": rf("f")}}]}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "many");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.to_str().unwrap(), "--posix", "sync"]).output().unwrap();
    let stdout = String::from_utf8_lossy(&r.stdout);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(stdout.contains("by kind: open=1500 close=1500"), "{stdout}");
    assert_eq!(std::fs::read_dir(dir.join("kv")).unwrap().filter(|e| !e.as_ref().unwrap().file_name().to_string_lossy().starts_with(".aeiou")).count(), 1500);
}

/// A run reports each span's D and the body lanes' lag, in the text report and under
/// The JSON report (brief item 72 (7) step 5): three sessions each read in a span `load`, on the
/// event loop and under a blocking backend alike.
#[test]
fn a_run_reports_its_spans_and_lag() {
    let rf = |n: &str| json!({"ref": n});
    let session = json!([
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}},
        {"compute": {"ns": 20_000_000}},
        {"group": {"name": crate::common::gname(), "measure": "load", "body": [{"open": {"file": rf("f"), "flags": ["RDONLY"]}}, {"read": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]}}]);
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"parallel": {"index": "k", "width": 3, "body": session}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "spans");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    for posix in ["io_uring", "sync"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("timeline", posix);
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        let stdout = String::from_utf8_lossy(&r.stdout);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert!(stdout.contains("measured groups (D:"), "{posix}: {stdout}");
        assert!(stdout.lines().any(|l| l.trim_start().starts_with("load ") && l.contains("n=3")), "{posix}: {stdout}");
        assert!(stdout.contains("timeline lag (final L of 3 lanes)"), "{posix}: {stdout}");
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        let tl = &doc["result"]["timeline"];
        assert_eq!(tl["groups"]["load"]["count"], 3, "{posix}: {tl}");
        let p99 = tl["groups"]["load"]["p99_ns"].as_i64().unwrap();
        assert!(p99 > 0 && p99 <= tl["groups"]["load"]["max_ns"].as_i64().unwrap(), "{posix}: {tl}");
        assert_eq!(tl["groups"]["load"]["windows"][0]["window"], 0, "{posix}: {tl}");
        assert_eq!(tl["groups"]["load"]["windows"][0]["count"], 3, "{posix}: {tl}");
        assert_eq!(tl["lag"]["lanes"], 3, "{posix}: {tl}");
        // stage 6 of brief item 83 (i), P7 (g) and (h): p90, the p99's bound (none of 3), the
        // host's lateness share, what each took past its D on the demand clock (no compute in
        // the group: all of it), the recompute, and the run's identity in one object
        let g = &tl["groups"]["load"];
        assert!(g["p90_ns"].as_i64().unwrap() <= p99 && g["p99_c95_ns"].is_null(), "{posix}: {g}");
        assert!(g["late_share"].as_f64().is_some_and(|x| (0.0..=1.0).contains(&x)), "{posix}: {g}");
        assert_eq!(g["added"]["max_ns"], g["max_ns"], "{posix}: {g}");
        assert_eq!(tl["recompute"], json!({"computes": 0, "sum_ns": 0}), "{posix}: {tl}");
        assert_eq!(tl["caches"], json!({"at_w": {}, "at_end": {}}), "{posix}: {tl}");
        assert!(stdout.lines().any(|l| l.trim_start().starts_with("load ") && l.contains("added p50")), "{posix}: {stdout}");
        let id = &doc["identity"];
        assert_eq!((&id["seed"], &id["replicas"], &id["ranks"], &id["state"]), (&json!(0), &json!(1), &json!(1), &json!([])), "{posix}: {id}");
        assert_eq!(id["abstract_sha256"], doc["abstract"]["sha256"], "{posix}: {id}");
        assert!(id["workload_id"].is_null() && id["demand"].is_null(), "{posix}: {id}");
    }
}

/// A run waits in a span for the bodies it submitted with `join` (contract 0.26): three sessions
/// each write two files and then load them in a span, each load a joined body on the workers'
/// two lanes, and go on to a stat after it; under every backend the run's ops are the plan's,
/// every span is reported with a D that holds its loads, and the files are read whole.
#[test]
fn a_run_waits_in_a_span_for_the_bodies_it_joined_on_every_backend() {
    let rf = |n: &str| json!({"ref": n});
    let key = |j: i64| json!({"add": [{"mul": [{"index": "k"}, 10]}, j]});
    let file = |n: &str, j: i64| json!({"let": {"name": n, "value": {"object": {"namespace": "kv", "fields": {"key": key(j)}}}}});
    let write = |n: &str| json!([{"open": {"file": rf(n), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf(n), "len": 4096}}, {"close": {"file": rf(n)}}]);
    let load = |n: &str| json!({"submit": {"workers": "w", "join": true, "body": [{"open": {"file": rf(n), "flags": ["RDONLY"]}}, {"read": {"file": rf(n), "len": 4096}}, {"close": {"file": rf(n)}}]}});
    let mut session = vec![file("f", 0), file("g", 1)];
    session.extend(write("f").as_array().unwrap().iter().cloned());
    session.extend(write("g").as_array().unwrap().iter().cloned());
    session.push(json!({"compute": {"ns": 20_000_000}}));
    session.push(json!({"group": {"name": crate::common::gname(), "measure": "load", "staging": "w", "body": [load("f"), load("g")]}}));
    session.push(json!({"stat": {"file": rf("f")}}));
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "workers": [{"name": "w", "lanes": 2, "staging": 1 << 20}],
            "body": [{"parallel": {"index": "k", "width": 3, "body": session}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "joined");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint")).map(str::to_string).unwrap();
    let dry = std::process::Command::new(aeiou).args(["dry-run", ast.to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    for posix in ["sync", "io_uring", "libaio", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("timeline", posix);
        let r = std::process::Command::new(aeiou)
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(fp(&r), fp(&dry), "{posix}: the run's ops are the plan's");
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        let s = &doc["result"]["timeline"]["groups"]["load"];
        assert_eq!(s["count"], 3, "{posix}: {}", doc["result"]["timeline"]);
        // a span with no op of its own: its D is its joined loads' alone, and is not nothing
        assert!(s["p50_ns"].as_i64().unwrap() > 0, "{posix}: {s}");
        assert_eq!(std::fs::read_dir(root.join("kv")).unwrap().filter(|e| !e.as_ref().unwrap().file_name().to_string_lossy().starts_with(".aeiou")).count(), 6, "{posix}");
    }
}

/// The spans an abstract declares, wherever its timelines' lanes hold them: in a loop, a branch of
/// a `cond`, a `parallel`, or a `phase` (what a constraint's `result.group.SPAN.` is
/// checked against when the lock is read).
#[test]
fn an_abstracts_span_names_are_found_anywhere_in_its_timelines() {
    let st = json!({"stat": {"file": {"file": {"dataset": "d", "id": 1}}}});
    let sp = |n: &str| json!({"group": {"name": crate::common::gname(), "measure": n, "body": [st.clone()]}});
    let text = json!({"ast": "0.36", "name": "t",
        "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/{id}", "count": 10, "size": {"const": 1}, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [
            {"loop": {"index": "i", "to": 2, "body": [sp("a")]}},
            {"cond": {"if": {"eq": [1, 1]}, "then": [sp("b")], "else": [sp("c")]}},
            {"cond": {"if": {"eq": [1, 1]}, "then": [st.clone()]}},
            {"cond": {"if": {"eq": [1, 2]}, "then": [], "else": [{"cond": {"if": {"eq": [1, 1]}, "then": [sp("d")]}}]}},
            {"parallel": {"index": "k", "width": 1, "body": [{"phase": {"name": "p", "body": [sp("e")]}}]}}]}}]}}}).to_string();
    let loaded = aeiou::load_str(&text).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(loaded.ast.span_names().into_iter().collect::<Vec<_>>(), ["a", "b", "c", "d", "e"]);
}

/// A would-be drop, a timeline's staging past its size, makes the run invalid (brief item 72 (7)
/// step 5, `DESIGN_REVIEW.md` §3.99: the plan assumes every store lands, so a drop ends its
/// validity): exit 1, the verdict's error naming the workers, the bytes, and when; on the event
/// loop and under a blocking backend.
#[test]
fn a_would_be_drop_makes_the_run_invalid() {
    let rf = |n: &str| json!({"ref": n});
    let store = |k: i64| json!([{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}},
        {"submit": {"workers": "store", "body": [{"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]}}]);
    let mut body: Vec<Value> = store(1).as_array().unwrap().clone();
    body.extend(store(2).as_array().unwrap().iter().cloned());
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "workers": [{"name": "store", "lanes": 2, "staging": 4096}], "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "drop");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    for posix in ["io_uring", "sync"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("timeline", posix);
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{posix}: {err}");
        assert!(err.contains("staging of workers `store` held 8192 bytes, past its 4096, at 0.000 s into the timeline: a store would have been dropped"), "{posix}: {err}");
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        assert_eq!(doc["verdict"]["ok"], false, "{posix}");
        assert!(doc["verdict"]["error"].as_str().unwrap().contains("a store would have been dropped"), "{posix}");
        assert_eq!(doc["result"]["timeline"]["staging"]["store"]["drops"], 1, "{posix}: {}", doc["result"]["timeline"]);
        assert_eq!(doc["result"]["timeline"]["staging"]["store"]["peak_bytes"], 8192, "{posix}");
    }
}

/// `--lag-ceiling` (brief item 72 (7) step 5): a lane whose lag passes it has certainly failed;
/// the run stops there by default and did not pass (exit 3), saying when and how much; under
/// `--on-certain-failure continue` it runs to its end and still did not pass. A bad value is a
/// usage error, and an abstract with no timeline passes the ceiling over.
#[test]
fn the_lag_ceiling_stops_a_run_that_then_did_not_pass() {
    let rf = |n: &str| json!({"ref": n});
    // one lane: 40 files written back to back at planned 0, so its lag grows with each
    let mut body = vec![];
    for k in 0..40 {
        body.push(json!({"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}}));
        body.extend([json!({"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}), json!({"write": {"file": rf("f"), "len": 4096}}), json!({"close": {"file": rf("f")}})]);
    }
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "ceiling");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let run = |root: &str, extra: &[&str]| {
        let root = dir.join(root);
        std::fs::create_dir_all(&root).unwrap();
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", "sync"]).args(extra).output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string())
    };
    let (code, out, err) = run("stop", &["--lag-ceiling", "0.000001"]);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(err.contains("past --lag-ceiling 0.000 s"), "{err}");
    assert!(out.contains("certain failure: lane 0's lag reached") && out.contains("; the run stopped there"), "{out}");
    let ops: u64 = out.lines().find_map(|l| l.strip_prefix("ops ")).and_then(|l| l.split_whitespace().next()).unwrap().parse().unwrap();
    assert!(ops < 120, "stopped before the end: {ops} ops of 120\n{out}");
    // what it wrote is not the namespace, so no manifest says it is, and a reader of it is refused
    // at its start (RC5 review: it passed the check and died of the first file not there)
    let kv = dir.join("stop/kv");
    assert!(!kv.join(".aeiou-namespace.json").exists() && kv.join(".aeiou-namespace.started").exists(), "{out}");
    assert!(out.contains("kv: no manifest, the run stopped before its plan's end"), "{out}");
    let reader = dir.join("r.ast.json");
    std::fs::write(&reader, json!({"ast": "0.36", "name": "r", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1, "input": true}},
        "actors": {"gpu": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": 39}}}}}, {"stat": {"file": rf("f")}}]}}}).to_string()).unwrap();
    let read = |root: &str| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", reader.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--root", dir.join(root).to_str().unwrap()]).output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stderr).to_string())
    };
    let (ok, err) = read("stop");
    assert!(!ok && err.contains("did not come to its end"), "{err}");
    let (code, out, err) = run("continue", &["--lag-ceiling", "0.000001", "--on-certain-failure", "continue"]);
    assert_eq!(code, Some(3), "{out}{err}");
    assert!(out.contains("by kind: open=40 close=40 write=40"), "{out}");
    assert!(!out.contains("the run stopped there"), "{out}");
    let (ok, err) = read("continue");
    assert!(ok, "{err}");
    let (code, _, err) = run("bad", &["--on-certain-failure", "maybe"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("--on-certain-failure maybe: stop or continue"), "{err}");
    let (code, _, err) = run("bad2", &["--lag-ceiling", "0"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("--lag-ceiling 0: a number of seconds above 0"), "{err}");
    // no timeline: passed over
    let plain = json!({"ast": "0.36", "name": "t", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": 1}}}}},
            {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": rf("f")}}]}}}).to_string();
    std::fs::write(&ast, plain).unwrap();
    // no timeline: refused from the command line, passed over from a lower layer
    let (code, out, err) = run("plain", &["--lag-ceiling", "5"]);
    assert_eq!(code, Some(2), "{out}{err}");
    assert!(err.contains("--lag-ceiling bounds a timeline's lanes' lag; the abstract has no timeline"), "{err}");
    let root = dir.join("plain-env");
    std::fs::create_dir_all(&root).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", "sync"])
        .env("AEIOU_LAG_CEILING", "5").output().unwrap();
    let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "{out}{err}");
    assert!(format!("{out}{err}").contains("--lag-ceiling from env AEIOU_LAG_CEILING is not used: the abstract has no timeline"), "{out}{err}");
}

/// `--series` (brief item 72 (7) step 5, the user's choice of 2026-11-14): a JSON line a
/// second of each clock for each instance, every op in one line of each; the reports carry its
/// summary; refused for an abstract with no timeline, and a place it cannot be written is a usage
/// error before the run.
#[test]
fn a_run_writes_its_series() {
    let rf = |n: &str| json!({"ref": n});
    let session = json!([
        {"compute": {"ns": {"mul": [{"index": "k"}, 400_000_000]}}},
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"index": "k"}}}}}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": [{"parallel": {"index": "k", "width": 4, "body": session}}]}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "series");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    for posix in ["io_uring", "sync"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
                let res = crate::common::results("timeline", posix);
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--series", "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        let out = String::from_utf8_lossy(&r.stdout);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        let rows: Vec<Value> = std::fs::read_to_string(res.run().join("rank-0.series.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let ops = |clock: &str| -> u64 { rows.iter().filter(|r| r["clock"] == clock).map(|r| r["ops"].as_object().unwrap().values().map(|v| v.as_u64().unwrap()).sum::<u64>()).sum() };
        assert_eq!((ops("run"), ops("planned")), (12, 12), "{posix}: {rows:?}");
        assert!(rows.iter().all(|r| r["actor"] == "gpu#0"), "{posix}");
        // sessions planned at 0, 0.4, 0.8, 1.2 s: two planned seconds
        let planned: Vec<i64> = rows.iter().filter(|r| r["clock"] == "planned").map(|r| r["s"].as_i64().unwrap()).collect();
        assert_eq!(planned, [0, 1], "{posix}");
        assert!(out.contains("timeline series: ") && out.contains("peaks: read"), "{posix}: {out}");
        assert!(out.contains("timeline edge waits"), "{posix}: {out}");
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        assert_eq!(doc["result"]["timeline"]["series"]["peak_write_bytes"]["bytes"].as_i64().unwrap() >= 4096, true, "{posix}");
    }
    // --series writes into the run's directory, so it needs one
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("x").to_str().unwrap(), "--series"]).output().unwrap();
    assert_eq!(r.status.code(), Some(2), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stderr).contains("--results <PREFIX>") && String::from_utf8_lossy(&r.stderr).contains("needed by --series"), "{}", String::from_utf8_lossy(&r.stderr));
    let plain = json!({"ast": "0.36", "name": "t", "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": 1}}}}},
            {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": rf("f")}}]}}}).to_string();
    std::fs::write(&ast, plain).unwrap();
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("y").to_str().unwrap(), "--series", "--results", crate::common::results("timeline", "plain").prefix().to_str().unwrap()]).output().unwrap();
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("--series writes a timeline's seconds; the abstract has no timeline"));
}

/// A timeline whose session lane issues nothing itself (brief item 72 (7), the smoke run of
/// 2026-11-14): its stores on worker lanes and its evictions on eviction lanes are live and
/// counted as backlog in the series, each eviction batch's duration and overage reported, and
/// the lag line printed with no lane.
#[test]
fn a_run_reports_its_worker_and_eviction_lanes() {
    let rf = |n: &str| json!({"ref": n});
    let store = |k: i64| json!([{"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}},
        {"submit": {"workers": "store", "body": [{"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]}}]);
    let victim = json!([{"let": {"name": "v", "value": {"object": {"namespace": "kv", "fields": {"key": {"add": [1000, {"mod": [{"victim": {}}, 1000]}]}}}}}},
        {"open": {"file": rf("v"), "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": rf("v")}}]);
    let tiers = json!([{"name": "t", "order": [{"cached": "touched"}, {"neg": {"cached": "pos"}}], "capacity": 100,
        "on_evict": {"lanes": 1, "body": victim}, "evict": {"every": 200_000_000, "when": {"gt": [{"entries": "t"}, 0]}, "count": 1}}]);
    let mut body: Vec<Value> = vec![json!({"let": {"name": "a", "value": {"shared": {"id": 1, "n": 2}}}}),
        json!({"store": {"cache": "t", "keys": crate::common::chunk_keys(rf("a"), json!(1), json!(0), Some(json!(2)))}})];
    body.extend(store(1).as_array().unwrap().iter().cloned());
    body.extend(store(2).as_array().unwrap().iter().cloned());
    body.push(json!({"compute": {"ns": 1_000_000_000}}));
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "caches": tiers,
            "workers": [{"name": "store", "lanes": 1, "staging": 1 << 20}], "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "workers");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    for posix in ["io_uring", "sync"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
                let res = crate::common::results("timeline", posix);
        let r = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--series", "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        let out = String::from_utf8_lossy(&r.stdout);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert!(out.contains("timeline lag (final L of 0 lanes): no session lane issued an op"), "{posix}: {out}");
        assert!(out.contains("timeline staging `store`: peak 8.00 KiB of 1.00 MiB, backlog peak 2 writes (8.00 KiB), 0 would-be drop(s)"), "{posix}: {out}");
        assert!(out.contains("timeline evictions: 2 batch(es), duration p50 "), "{posix}: {out}");
        assert!(out.contains("0 past the next batch's planned start"), "{posix}: {out}");
        assert!(out.contains(" live lanes at ") && out.contains("eviction backlog "), "{posix}: {out}");
        let rows: Vec<Value> = std::fs::read_to_string(res.run().join("rank-0.series.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let run = |k: &str| -> i64 { rows.iter().filter(|r| r["clock"] == "run").map(|r| r[k].as_i64().unwrap()).max().unwrap() };
        assert!(run("live_lanes") >= 1, "{posix}: {rows:?}");
        assert!(run("evict_queued") >= 1, "{posix}: {rows:?}");
        let backlog = rows.iter().filter(|r| r["clock"] == "run").map(|r| r["backlog"]["store"]["writes"].as_i64().unwrap_or(0)).max().unwrap();
        assert_eq!(backlog, 2, "{posix}: {rows:?}");
        assert!(rows.iter().filter(|r| r["clock"] == "planned").any(|r| r["eviction_max_ns"].as_i64().unwrap_or(0) > 0), "{posix}: {rows:?}");
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        let t = &doc["result"]["timeline"];
        assert_eq!(t["lag"]["lanes"], 0, "{posix}");
        assert_eq!((t["staging"]["store"]["backlog_peak_writes"].as_i64(), t["staging"]["store"]["backlog_peak_bytes"].as_i64()), (Some(2), Some(8192)), "{posix}: {t}");
        assert_eq!(t["evictions"]["batches"], 2, "{posix}: {t}");
        assert_eq!(t["evictions"]["overage"]["batches"], 0, "{posix}: {t}");
        assert!(t["evictions"]["duration"]["max_ns"].as_i64().unwrap() > 0, "{posix}: {t}");
        assert_eq!(t["series"]["peak_backlog"]["writes"], 2, "{posix}: {t}");
        assert!(t["series"]["peak_evict_queued"]["ops"].as_i64().unwrap() >= 1, "{posix}: {t}");
    }
}

/// Two caches through a run (brief item 78; two tiers of one cache and a `probe` over both
/// under contract 0.25, sets since 0.28, a cache a layer since 0.29): each with a namespace of
/// its own, the second placed by `--endpoint`; what each holds, the run of their union, and the
/// second less the first give the chunks to read and which cache's file each is read from, and
/// the run issues exactly the plan's ops, each on the storage its cache is on.
#[test]
fn run_reads_each_tiers_hits_from_its_own_namespace() {
    let rf = |n: &str| json!({"ref": n});
    let obj = |ns: &str, key: Value| json!({"object": {"namespace": ns, "fields": {"key": key}}});
    let keys = |from: i64, count: i64| json!({"index": "j", "from": from, "count": count, "key": {"index": "j"}});
    let write = |ns: &str, key: Value| json!([{"let": {"name": "f", "value": obj(ns, key)}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]);
    let read = |ns: &str, arr: &str| json!({"loop": {"index": "i", "to": {"below": {"array": arr, "bound": rf("h")}}, "body": [
        {"let": {"name": "f", "value": obj(ns, json!({"elem": {"array": arr, "index": {"index": "i"}}}))}},
        {"open": {"file": rf("f"), "flags": ["RDONLY"]}}, {"read": {"file": rf("f"), "len": 4096}}, {"close": {"file": rf("f")}}]}});
    let tier = |n: &str| json!({"name": n, "order": [{"cached": "touched"}], "capacity": 8});
    // G4 takes chunks 0, 1, 2 and G3 chunk 1; no tier holds 3: the hit is three chunks, 1 from G3
    let body = json!([
        {"store": {"cache": "g4", "keys": keys(0, 3)}},
        {"loop": {"index": "k", "to": 3, "body": write("kv4", json!({"index": "k"}))}},
        {"store": {"cache": "g3", "keys": keys(1, 1)}},
        {"loop": {"index": "k", "to": 1, "body": write("kv", json!(1))}},
        {"compute": {"ns": 20_000_000}},
        {"holds": {"cache": "g3", "keys": keys(0, 4), "bind": "a3"}}, {"holds": {"cache": "g4", "keys": keys(0, 4), "bind": "s4"}},
        {"set": {"bind": "any", "op": "union", "of": ["a3", "s4"]}}, {"let": {"name": "h", "value": {"run": {"array": "any", "from": 0}}}},
        {"set": {"bind": "a4", "op": "minus", "of": ["s4", "a3"]}},
        read("kv", "a3"), read("kv4", "a4")]);
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1},
                       "kv4": {"pattern": "kv4/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 2}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "caches": [tier("g3"), tier("g4")], "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "tiers");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    assert!(fp(&dry).is_some());
    for posix in ["sync", "io_uring"] {
        let (root, shared) = (dir.join(posix), dir.join(format!("{posix}-shared")));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&shared).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--endpoint", &format!("kv4={}", shared.display()), "--posix", posix]);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(fp(&r), fp(&dry), "{posix}: the run's ops are the plan's");
        assert!(String::from_utf8_lossy(&r.stdout).contains("by kind: open=7 close=7 read=3 write=4"), "{posix}: {}", String::from_utf8_lossy(&r.stdout));
        let names = |d: &std::path::Path| {
            let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| !n.starts_with('.')).collect();
            v.sort();
            v
        };
        assert_eq!(names(&root.join("kv")), ["1"], "{posix}: G3's file under the root");
        assert_eq!(names(&shared), ["0", "1", "2"], "{posix}: G4's files where its endpoint is");
        assert!(!root.join("kv4").exists(), "{posix}");
    }
}

/// RC2 review: a sub-actor has not walked its parent's loop, so it has no previous iteration of it.
/// Both checkers and a dry run outside a timeline passed a `prev` of one, which a run refused at
/// the loop's second iteration, once the first's ops were issued. Now both checkers refuse it
/// (`refusals.json`), and the dry run's walk, given it unchecked, refuses it too, in the first.
#[test]
fn a_prev_of_a_loop_around_the_fork_is_refused_before_any_op() {
    let prev = json!({"prev": {"ref": "x", "init": 0}});
    let forked = |id: Value| json!([{"loop": {"index": "i", "to": 3, "body": [
        {"let": {"name": "x", "value": {"add": [prev, 10]}}},
        {"let": {"name": "y", "value": prev}},
        {"parallel": {"index": "j", "width": 2, "body": [stat(json!({"add": [id, {"index": "j"}]}))]}}]}}]);
    let e = refused(forked(prev.clone()));
    assert!(e.len() == 1 && e[0].contains("prev: `x` is bound in a loop outside the `parallel`") && e[0].contains("(V31)"), "{e:#?}");
    let parsed = |id: Value| {
        let ast = aeiou::ast::parse(&doc(json!({}), forked(id))).unwrap();
        aeiou::sites::annotate(&ast);
        ast
    };
    let ast = parsed(prev.clone());
    let cfg = Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    // `Params::new` judges the document by the rules; one with the same parameters, none, passes
    let params = Params::new(&parsed(json!(0)), &cfg).unwrap();
    let model = build_model(&ast, &cfg, &params).unwrap();
    let e = format!("{:#}", run_actor(&model, "gpu", 0, 1, Rec::default()).err().expect("refused"));
    assert!(e.contains("at [i=0, j=0]") && e.contains("prev: `x` is bound in a loop outside"), "{e}");
    // bound before the fork, it is read as any value is
    assert_eq!(walk(forked(json!({"ref": "y"}))), ["d/0", "d/1", "d/10", "d/11", "d/20", "d/21"]);
}

/// The time aeiou takes to make a write's bytes inside a measured group is the host's lateness,
/// not the storage's time: a group that is one write has a D of the write's own latency and its
/// lateness, to the nanosecond, on every backend (RC2 review: the op was taken as issued when it
/// was handed over, before its bytes were made, so a quarter of the D of a 128 MiB write was the
/// host's, in no number of the report). The lateness and D are parts of one interval, so the sum
/// holds whatever the host's load.
#[test]
fn a_groups_d_is_its_ops_latency_and_its_lateness() {
    let rf = |n: &str| json!({"ref": n});
    let body = json!([{"parallel": {"index": "k", "width": 2, "body": [{"loop": {"index": "q", "to": 4, "body": [
        {"compute": {"ns": 20_000_000}},
        {"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": {"add": [{"mul": [{"index": "k"}, 10]}, {"index": "q"}]}}}}}},
        {"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}},
        {"group": {"name": crate::common::gname(), "measure": "store", "body": [{"write": {"file": rf("f"), "len": 4 << 20}}]}},
        {"close": {"file": rf("f")}}]}}]}}]);
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4 << 20, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "partition");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    for posix in ["sync", "posix-aio", "mmap", "io_uring", "libaio"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("timeline", posix);
        // validity is not the matter: a loaded host is late, and says so
        std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"))
            .args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()])
            .output().unwrap();
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
        let g = &doc["result"]["timeline"]["groups"]["store"];
        let w = &doc["result"]["latency"]["write"];
        assert_eq!((&g["count"], &w["count"]), (&json!(8), &json!(8)), "{posix}: {g} {w}");
        let ns = |v: &Value| v.as_i64().unwrap_or_else(|| panic!("{posix}: {v} of {g} {w}"));
        assert_eq!(ns(&g["sum_ns"]), ns(&w["sum_ns"]) + ns(&g["late_sum_ns"]), "{posix}: D is the write's latency and the lateness: {g} {w}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}

/// A timeline of run order has no lag to bound: its plan holds the run's waits (2026-12-29, RC3).
/// `--lag-ceiling` there, which could never be crossed, is refused from the command line and passed
/// over from a lower layer, and the report says no lag was measured rather than give 0.
#[test]
fn a_timeline_of_run_order_reports_no_lag_and_takes_no_ceiling() {
    let rf = |n: &str| json!({"ref": n});
    let mut body = vec![];
    for k in 0..4 {
        body.push(json!({"let": {"name": "f", "value": {"object": {"namespace": "kv", "fields": {"key": k}}}}}));
        body.extend([json!({"open": {"file": rf("f"), "flags": ["WRONLY", "CREAT"]}}), json!({"write": {"file": rf("f"), "len": 4096}}), json!({"close": {"file": rf("f")}})]);
    }
    let text = json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 4096, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "order": "run", "body": body}}]}}}).to_string();
    let dir = crate::common::tmpdir("timeline", "fedlag");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&text)).unwrap();
    let run = |tag: &str, posix: &str, extra: &[&str], env: Option<&str>| {
        let root = dir.join(tag);
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("timeline", tag);
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--no-drop-caches", "--results", res.prefix().to_str().unwrap()]).args(extra);
        if let Some(v) = env {
            c.env("AEIOU_LAG_CEILING", v);
        }
        let o = c.output().unwrap();
        (o.status.code(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)), res)
    };
    let (code, out, _) = run("flag", "sync", &["--lag-ceiling", "0.000001"], None);
    assert_eq!(code, Some(2), "{out}");
    assert!(out.contains("--lag-ceiling") && out.contains("order: \"run\""), "{out}");
    for posix in ["sync", "io_uring"] {
        let (code, out, res) = run(posix, posix, &[], Some("0.000001"));
        assert_eq!(code, Some(0), "{posix}: {out}");
        assert!(out.contains("--lag-ceiling from env AEIOU_LAG_CEILING is not used: "), "{posix}: {out}");
        assert!(out.contains("timeline lag: not measured for 1 lane(s) of `order: \"run\"`"), "{posix}: {out}");
        assert!(!out.contains("timeline lag (final L"), "{posix}: {out}");
        let lag = res.json()["result"]["timeline"]["lag"].clone();
        assert_eq!(lag, json!({"lanes": 0, "p50_ns": null, "p99_ns": null, "max_ns": null, "run_order_lanes": 1}), "{posix}");
    }
}

/// A timeline's lanes read and write the files their actor opened before it, under every backend
/// (2026-12-30, RC5): the dry run took such an abstract and the run ended in `EBADF`. The actor's
/// `close` after it closes the file: none is open then. What another lane opened, or a `close` in
/// a lane of the actor's file, is refused by the walk, and an op at the inherited file's position
/// by the check (V24).
#[test]
fn lanes_have_the_files_the_actor_opened_before_the_timeline() {
    let f = json!({"object": {"namespace": "kv", "fields": {"key": 1}}});
    let g = json!({"object": {"namespace": "kv", "fields": {"key": 2}}});
    let io = |k: &str, f: &Value, at: Value| json!({k: {"file": f, "offset": at, "len": 4096}});
    let k = json!({"mul": [{"index": "k"}, 4096]});
    let make = |lanes: Value| json!({"ast": "0.36", "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 8192, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [
            {"open": {"file": f, "flags": ["RDWR", "CREAT"]}}, io("write", &f, json!(0)), io("write", &f, json!(4096)),
            {"timeline": {"name": "tl", "workers": [{"name": "w", "lanes": 1, "staging": 1 << 20}], "body": lanes}},
            io("read", &f, json!(0)), {"close": {"file": f}}]}}}).to_string();
    let good = make(json!([io("read", &f, json!(0)),
        {"parallel": {"index": "k", "width": 2, "body": [{"compute": {"ns": 1_000_000}}, io("read", &f, k.clone()), io("write", &f, k)]}},
        {"submit": {"workers": "w", "body": [io("read", &f, json!(4096))]}}]));
    let dir = crate::common::tmpdir("timeline", "before");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, crate::common::bound_once_text(&good)).unwrap();
    let a = ast.to_str().unwrap();
    let out = |args: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).output().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--no-drop-caches"]);
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(fp(&r), fp(&dry), "{posix}");
        assert!(String::from_utf8_lossy(&r.stdout).contains("by kind: open=1 close=1 read=5 write=4"), "{posix}");
    }
    let open = |f: &Value| json!({"open": {"file": f, "flags": ["RDWR", "CREAT"]}});
    let close = |f: &Value| json!({"close": {"file": f}});
    for (lanes, what) in [
        (json!([open(&g), {"parallel": {"index": "k", "width": 2, "body": [io("write", &g, json!(0))]}}, close(&g)]), "write on `kv/2`, which another lane of the timeline opened"),
        (json!([open(&g), {"submit": {"workers": "w", "body": [io("write", &g, json!(0))]}}, close(&g)]), "write on `kv/2`, which another lane of the timeline opened"),
        (json!([close(&f)]), "close on `kv/1`, which the actor opened before the timeline"),
    ] {
        std::fs::write(&ast, crate::common::bound_once_text(&make(lanes))).unwrap();
        let o = out(&["dry-run", a, "--replicas", "1"]);
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && e.contains(what), "{what}: {e}");
    }
    let e = format!("{:#}", aeiou::load_str(&make(json!([{"read": {"file": f, "len": 4096}}]))).err().expect("refused"));
    assert!(e.contains("timeline/body/0/read/file") && e.contains("(V24)"), "{e}");
}

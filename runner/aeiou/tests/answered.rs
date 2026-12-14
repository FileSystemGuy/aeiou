//! Contract 0.34 (brief item 84's stage 2; `DESIGN_REVIEW.md` §3.100, the notes "Item 84's
//! contract: designed and approved", D3 to D5, and "Item 84's stage 2: D3 and D4 over a file a
//! KV rank, decided"): the storage's answers steer a timeline whose order follows the run.
//! `answered {index, from, count, workers, plan, bind, body}` runs `body` once a key on the
//! timeline's workers and binds the keys whose every answering op (one that declares `expect`)
//! succeeded; a failed `open` skips the ops on its handle; a walk nobody feeds takes the answers
//! from `plan`. `answer {op, match, plan, then, else}` issues one op and walks the body its answer
//! chooses. A `keep` in an `on_evict` body keeps the victim. The order log holds each fed op's
//! answer, and a walk given it makes the run's.

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::exec::{simulate_fed_answering, Simulated, TimelineOpts};
use aeiou::plan::{Plan, Planned, Record};
use serde_json::{json, Value};

fn model_of(doc: String) -> &'static Model<'static> {
    let cfg = Box::leak(Box::new(Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let loaded = aeiou::load_str(&doc).unwrap_or_else(|e| panic!("{e:#}"));
    let ast = Box::leak(Box::new(loaded.ast));
    let params = Box::leak(Box::new(Params::new(ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(ast, cfg, params).unwrap()))
}

fn obj(key: Value) -> Value {
    json!({"object": {"namespace": "kv", "fields": {"key": key}}})
}

fn ix(n: &str) -> Value {
    json!({"index": n})
}

fn add(a: Value, b: Value) -> Value {
    json!({"add": [a, b]})
}

fn stat_enoent(f: Value) -> Value {
    json!({"stat": {"file": f, "expect": ["ENOENT"]}})
}

/// A timeline of run order with cache `t` (capacity 8), two worker lanes, and `extra` keys, and
/// a namespace `kv` of 1-byte objects named by their key.
fn doc(params: Value, caches: Value, body: Value) -> String {
    json!({"ast": "0.36", "name": "t", "params": params,
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"timeline": {"name": "tl", "order": "run", "caches": caches,
            "workers": [{"name": "w", "lanes": 2, "staging": 8192}], "body": body}}]}}})
    .to_string()
}

fn cache() -> Value {
    json!([{"name": "t", "order": [{"cached": "stored"}], "capacity": 8, "full": "skip"}])
}

fn key(j: Value) -> Value {
    json!({"chunk_key": {"seq": {"shared": {"id": 1, "n": 4}}, "chunk": j, "per": 1}})
}

/// The cache holds chunks 1 and 3 of four (`own`, the plan's answers). The lookup: for each of
/// the four, a `stat` of `kv/10+q` and a load, `open`, `read`, `close` of `kv/20+q`, both
/// answering; then a `stat` of `kv/300+k` for each key `k` bound present.
fn lookup() -> Value {
    let f = obj(add(json!(20), ix("q")));
    json!([
        {"store": {"cache": "t", "keys": {"index": "a", "from": 1, "count": 1, "key": key(ix("a"))}}},
        {"store": {"cache": "t", "keys": {"index": "b", "from": 3, "count": 1, "key": key(ix("b"))}}},
        {"holds": {"cache": "t", "keys": {"index": "k", "from": 0, "count": 4, "key": key(ix("k"))}, "bind": "own"}},
        {"group": {"name": crate::common::gname(), "measure": "lookup", "body": [{"answered": {"index": "q", "count": 4, "workers": "w", "plan": "own", "bind": "got", "body": [
            stat_enoent(obj(add(json!(10), ix("q")))),
            {"let": {"name": "f", "value": f}},
            {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"], "expect": ["ENOENT"]}},
            {"read": {"file": {"ref": "f"}, "len": 1}},
            {"close": {"file": {"ref": "f"}}}]}}]}},
        {"loop": {"index": "i", "to": {"len": "got"}, "body": [
            json!({"stat": {"file": obj(add(json!(300), json!({"elem": {"array": "got", "index": ix("i")}})))}})]}}])
}

fn ops_of(p: &mut Plan) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            out.push(format!("{:?} {}", r.kind, r.path).to_lowercase());
        }
    }
    out.sort();
    out
}

fn sorted(ops: &[Simulated]) -> Vec<String> {
    let mut v: Vec<String> = ops.iter().map(|o| format!("{:?} {}", o.record.kind, o.record.path).to_lowercase()).collect();
    v.sort();
    v
}

fn want(v: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = v.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

/// A walk nobody feeds takes each key's answers from `plan`: a key in it answers present, the
/// others `ENOENT` at every answering op, and a failed `open` issues no read and no close.
#[test]
fn a_walk_nobody_feeds_answers_from_the_plan() {
    let mut p = Plan::new(model_of(doc(json!({}), cache(), lookup())), "gpu", 0, 1);
    assert_eq!(ops_of(&mut p), want(&[
        "stat kv/10", "stat kv/11", "stat kv/12", "stat kv/13",
        "open kv/20", "open kv/21", "open kv/22", "open kv/23",
        "read kv/21", "close kv/21", "read kv/23", "close kv/23",
        "stat kv/301", "stat kv/303"]));
}

/// The storage's answers, not the plan's: key 2, absent from the books, answers present, so it
/// is loaded and bound; key 3, in them, answers present at its `stat` and `ENOENT` at its `open`
/// (gone between), so it is not loaded and not bound; key 1 as planned. The log holds each
/// answer, and the walk given it is the run's.
#[test]
fn the_storages_answers_steer_a_fed_walk_and_the_log_replays_them() {
    let gone = ["kv/10", "kv/13" /* present */, "kv/20", "kv/23"];
    let answer = |r: &Record| -> Option<&'static str> { (gone.contains(&&*r.path) && &*r.path != "kv/13").then_some("ENOENT") };
    let mut p = Plan::new(model_of(doc(json!({}), cache(), lookup())), "gpu", 0, 1);
    let (ops, _, log) = simulate_fed_answering(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, |_, _| 1, answer).unwrap_or_else(|e| panic!("{e:#}"));
    let ran = want(&[
        "stat kv/10", "stat kv/11", "stat kv/12", "stat kv/13",
        "open kv/20", "open kv/21", "open kv/22", "open kv/23",
        "read kv/21", "close kv/21", "read kv/22", "close kv/22",
        "stat kv/301", "stat kv/302"]);
    assert_eq!(sorted(&ops), ran);
    // an answer a line: the failed ones by name, every other op's empty
    let failed: Vec<&str> = log.iter().filter_map(|e| e.answer.as_deref()).collect();
    assert_eq!(failed, ["ENOENT"; 3], "{log:?}");
    let mut p = Plan::new(model_of(doc(json!({}), cache(), lookup())), "gpu", 0, 1);
    let mut it = log.into_iter();
    p.order_from_log(Box::new(move || it.next().ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    assert_eq!(ops_of(&mut p), ran);
}

/// An answer the op does not declare is not one the run can give: the executor stops.
#[test]
fn an_answer_no_op_expects_stops_the_walk() {
    let mut p = Plan::new(model_of(doc(json!({}), cache(), lookup())), "gpu", 0, 1);
    let e = simulate_fed_answering(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, |_, _| 1, |r| (&*r.path == "kv/21" && format!("{:?}", r.kind) == "Read").then_some("ENOENT")).err().expect("refused");
    assert!(format!("{e:#}").contains("ENOENT, which it does not expect"), "{e:#}");
}

/// A timed cache evicting its one entry every 100 ns while the lane lives (350 ns), its victim's
/// object unlinked, and kept when the unlink answers ENOENT and the parameter `retry` is set.
fn evicting(retry: i64) -> String {
    let caches = json!([{"name": "t", "order": [{"cached": "stored"}], "capacity": 8,
        "evict": {"every": 100, "when": {"ge": [{"entries": "t"}, 1]}, "count": 1},
        "on_evict": {"lanes": 1, "body": [{"answer": {
            "op": {"unlink": {"file": obj(json!({"mod": [{"victim": {}}, 1000]})), "expect": ["ENOENT"]}},
            "match": {"errno": ["ENOENT"]}, "plan": false,
            "then": [{"cond": {"if": {"ne": [{"param": "retry"}, 0]}, "then": [{"keep": {}}]}}]}}]}}]);
    doc(json!({"retry": {"default": retry}}), caches, json!([
        {"store": {"cache": "t", "keys": {"index": "a", "from": 0, "count": 1, "key": key(ix("a"))}}},
        {"compute": {"ns": 350}}]))
}

fn unlinks(ops: &[Simulated]) -> usize {
    ops.iter().filter(|o| format!("{:?}", o.record.kind) == "Unlink").count()
}

/// A victim whose unlink answers `ENOENT` stays in the cache in its place and is taken again at
/// the next pass (LMCache 0.5.5 on a shared directory, captured 2026-11-29): unlinked at 100,
/// 200, and 300 ns. The parameter off, or an unlink that succeeds, takes it off once; a walk
/// nobody feeds takes the `answer`'s plan, no match.
#[test]
fn a_victim_whose_unlink_failed_stays_and_is_taken_again() {
    let opts = TimelineOpts { keep_going: true, ..Default::default() };
    let run = |retry: i64, fail: bool| {
        let mut p = Plan::new(model_of(evicting(retry)), "gpu", 0, 1);
        let (ops, ..) = simulate_fed_answering(&mut p, &opts, |_, _| 1, |_| fail.then_some("ENOENT")).unwrap_or_else(|e| panic!("{e:#}"));
        unlinks(&ops)
    };
    assert_eq!(run(1, true), 3);
    assert_eq!(run(0, true), 1);
    assert_eq!(run(1, false), 1);
    let mut p = Plan::new(model_of(evicting(1)), "gpu", 0, 1);
    assert_eq!(ops_of(&mut p).iter().filter(|o| o.starts_with("unlink")).count(), 1);
}

/// The validator's rules (V39): `answered` in a `span` of a timeline whose order follows the run,
/// on workers it declares, `plan` an array a `holds`, a `set`, or an `answered` bound; `keep` in
/// an `on_evict` body of a cache with timed eviction.
#[test]
fn answered_and_keep_are_refused_where_they_mean_nothing() {
    let refused = |text: String| aeiou::validate::check(&aeiou::ast::parse(&text).expect("parses"));
    let has = |errs: &[String], needle: &str| assert!(errs.iter().any(|e| e.contains(needle)), "wanted `{needle}` in {errs:#?}");
    let base = lookup();
    // outside a span
    let mut b = base.clone();
    let ans = b[3]["group"]["body"][0].clone();
    b[3] = ans.clone();
    has(&refused(doc(json!({}), cache(), b)), "answered: outside a measured group, which is what waits for its bodies (V39)");
    // workers not declared
    let mut b = base.clone();
    b[3]["group"]["body"][0]["answered"]["workers"] = json!("nope");
    has(&refused(doc(json!({}), cache(), b)), "answered: timeline `tl` declares no workers `nope` (V39)");
    // plan not an array of keys
    let mut b = base.clone();
    b[3]["group"]["body"][0]["answered"]["plan"] = json!("nope");
    has(&refused(doc(json!({}), cache(), b)), "answered: `plan` `nope` is no array a `holds`, a `set`, or an `answered` bound before it (V39)");
    // no answering op
    let mut b = base.clone();
    b[3]["group"]["body"][0]["answered"]["body"] = json!([{"stat": {"file": obj(ix("q"))}}]);
    has(&refused(doc(json!({}), cache(), b)), "answered: its body declares no answering op, one with `expect` (V39)");
    // a timeline whose order is the plan's
    let planned = doc(json!({}), cache(), base).replace("\"order\":\"run\"", "\"order\":\"plan\"");
    has(&refused(planned), "answered: in timeline `tl`, whose order is the plan's: no run answers it (V39)");
    // keep: in an `on_evict` body of a timed cache
    let untimed = evicting(1).replace("\"evict\":{\"count\":1,\"every\":100,\"when\":{\"ge\":[{\"entries\":\"t\"},1]}},", "");
    has(&refused(untimed), "cache `t`: a `keep` in its `on_evict` body, and no timed `evict` to take the victim again (V39)");
    let mut b = lookup();
    b[3]["group"]["body"][0]["answered"]["body"] = json!([stat_enoent(obj(ix("q"))), {"keep": {}}]);
    has(&refused(doc(json!({}), cache(), b)), "keep: outside a cache's `on_evict` body, where there is no victim to keep (V39)");
}

/// `aeiou run` feeds each op's answer to the walk and writes it to the order log: the namespace
/// holds keys 1 and 2, the books none, so the plan's walk and the run's differ, and the dry run
/// given the run's log walks the run.
#[test]
fn a_run_answers_and_its_log_replays_on_every_backend() {
    let dir = crate::common::tmpdir("answered", "run");
    let write = |k: i64| -> Vec<Value> {
        let f = format!("w{k}");
        vec![json!({"let": {"name": f, "value": obj(json!(k))}}),
             json!({"open": {"file": {"ref": f}, "flags": ["WRONLY", "CREAT"]}}),
             json!({"write": {"file": {"ref": f}, "len": 1}}),
             json!({"close": {"file": {"ref": f}}})]
    };
    let mut body: Vec<Value> = write(1).into_iter().chain(write(2)).collect();
    body.extend([
        json!({"holds": {"cache": "t", "keys": {"index": "k", "from": 0, "count": 4, "key": key(ix("k"))}, "bind": "own"}}),
        json!({"group": {"name": crate::common::gname(), "measure": "lookup", "body": [{"answered": {"index": "q", "count": 4, "workers": "w", "plan": "own", "bind": "got", "body": [stat_enoent(obj(ix("q")))]}}]}}),
        json!({"loop": {"index": "i", "to": {"len": "got"}, "body": write(300).into_iter().map(|v| {
            let s = v.to_string().replace("\"key\":300", "\"key\":{\"add\":[300,{\"elem\":{\"array\":\"got\",\"index\":{\"index\":\"i\"}}}]}");
            serde_json::from_str::<Value>(&s).unwrap()
        }).collect::<Vec<_>>()}}),
    ]);
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, doc(json!({}), cache(), Value::Array(body))).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let out = |args: &[&str]| std::process::Command::new(aeiou).args(args).output().unwrap();
    let a = ast.to_str().unwrap();
    let fp = |o: &std::process::Output| String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("fingerprint ")).map(str::to_string);
    let dry = out(&["dry-run", a, "--replicas", "1"]);
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    assert!(String::from_utf8_lossy(&dry.stdout).contains("by kind: open=2 close=2 write=2 stat=4"), "the plan binds no key");
    for posix in ["io_uring", "libaio", "sync", "posix-aio", "mmap"] {
        let root = dir.join(posix);
        let res = crate::common::results("answered", posix);
        std::fs::create_dir_all(&root).unwrap();
        let r = out(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--posix", posix, "--results", res.prefix().to_str().unwrap()]);
        let log = res.run().join("order");
        assert!(r.status.success(), "{posix}: {}", String::from_utf8_lossy(&r.stderr));
        assert!(String::from_utf8_lossy(&r.stdout).contains("by kind: open=4 close=4 write=4 stat=4"), "{posix}: the run binds keys 1 and 2: {}", String::from_utf8_lossy(&r.stdout));
        assert!(root.join("kv/301").exists() && root.join("kv/302").exists(), "{posix}");
        let text = std::fs::read_to_string(log.join("gpu.0.order")).unwrap_or_else(|e| panic!("{posix}: {e}"));
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("aeiou-order 2 gpu 0"), "{posix}");
        assert_eq!(lines.filter(|l| l.ends_with(" ENOENT")).count(), 2, "{posix}: {text}");
        let again = out(&["dry-run", a, "--replicas", "1", "--order", res.run().to_str().unwrap()]);
        assert!(again.status.success(), "{posix}: {}", String::from_utf8_lossy(&again.stderr));
        assert_eq!(fp(&again), fp(&r), "{posix}");
        assert_ne!(fp(&again), fp(&dry), "{posix}");
    }
}

/// A store's check on a worker (LMCache's `stat` before a store, the note "an op that branches on
/// its answer"): for each of three keys, a `stat` of `kv/K`, and when it answers `ENOENT` the
/// object written (`then`), otherwise a `stat` of `kv/50+K` (`else`). The plan has key 1 alone
/// absent.
fn store_check() -> Value {
    let f = json!({"ref": "wf"});
    json!([{"loop": {"index": "k", "to": 3, "body": [{"submit": {"workers": "w", "body": [
        {"answer": {"op": stat_enoent(obj(ix("k"))), "match": {"errno": ["ENOENT"]}, "plan": {"eq": [ix("k"), 1]},
            "then": [{"let": {"name": "wf", "value": obj(ix("k"))}},
                     {"open": {"file": f, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": f, "len": 1}}, {"close": {"file": f}}],
            "else": [{"stat": {"file": obj(add(json!(50), ix("k")))}}]}}]}}]}}])
}

/// `answer` walks `then` when its op's answer matches and `else` otherwise: by `plan` in a walk
/// nobody feeds, by the storage's answer in a fed one, and by the log in its replay.
#[test]
fn an_answer_branches_on_its_ops_answer() {
    let mut p = Plan::new(model_of(doc(json!({}), cache(), store_check())), "gpu", 0, 1);
    assert_eq!(ops_of(&mut p), want(&["stat kv/0", "stat kv/1", "stat kv/2", "open kv/1", "write kv/1", "close kv/1", "stat kv/50", "stat kv/52"]));
    let mut p = Plan::new(model_of(doc(json!({}), cache(), store_check())), "gpu", 0, 1);
    let absent = |r: &Record| -> Option<&'static str> { (matches!(&*r.path, "kv/0" | "kv/2") && format!("{:?}", r.kind) == "Stat").then_some("ENOENT") };
    let (ops, _, log) = simulate_fed_answering(&mut p, &TimelineOpts { keep_going: true, ..Default::default() }, |_, _| 1, absent).unwrap_or_else(|e| panic!("{e:#}"));
    let ran = want(&["stat kv/0", "stat kv/1", "stat kv/2", "open kv/0", "write kv/0", "close kv/0", "open kv/2", "write kv/2", "close kv/2", "stat kv/51"]);
    assert_eq!(sorted(&ops), ran);
    let mut p = Plan::new(model_of(doc(json!({}), cache(), store_check())), "gpu", 0, 1);
    let mut it = log.into_iter();
    p.order_from_log(Box::new(move || it.next().ok_or_else(|| anyhow::anyhow!("the order log ended before the walk"))));
    assert_eq!(ops_of(&mut p), ran);
}

/// An `answered` with no `plan`: a walk nobody feeds answers every key present (a load the plan
/// always finds).
#[test]
fn an_answered_with_no_plan_plans_every_key_present() {
    let mut body = lookup();
    body[3]["group"]["body"][0]["answered"].as_object_mut().unwrap().remove("plan");
    let mut p = Plan::new(model_of(doc(json!({}), cache(), body)), "gpu", 0, 1);
    let ops = ops_of(&mut p);
    assert_eq!(ops.iter().filter(|o| o.starts_with("read ")).count(), 4, "{ops:?}");
    assert_eq!(ops.iter().filter(|o| o.starts_with("stat kv/30")).count(), 4, "{ops:?}");
}

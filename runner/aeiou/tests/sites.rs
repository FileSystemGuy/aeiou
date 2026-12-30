//! Contract 0.40 (brief item 91; `DESIGN_REVIEW.md` §3.100, "Draw sites named by their binding"):
//! a document's `sites: "binding"` keys a draw, `pick`, or `fresh` in a body by the name of the
//! `let` or `array` whose value holds it and its place within that value, not by its place in
//! the document, so a statement added, removed, or wrapped before it moves no value; one outside
//! a binding's value is refused there (rule V45). Without `sites`, or with `sites: "path"`, a
//! site is its JSON pointer as before.

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::plan::{Plan, Planned};
use serde_json::{json, Value};

fn model_of(doc: String) -> &'static Model<'static> {
    let cfg = Box::leak(Box::new(Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let loaded = aeiou::load_str(&doc).unwrap_or_else(|e| panic!("{e:#}"));
    let ast = Box::leak(Box::new(loaded.ast));
    let params = Box::leak(Box::new(Params::new(ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(ast, cfg, params).unwrap()))
}

/// A document whose one actor runs `body`, with a namespace `kv` of 1-byte objects named by key;
/// `sites` its rule, none for the pointer's.
fn doc(sites: Option<&str>, body: Value) -> String {
    let mut d = json!({"ast": if sites.is_some() { "0.40" } else { "0.36" }, "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": body}}});
    if let Some(s) = sites {
        d["sites"] = json!(s);
    }
    d.to_string()
}

fn ops_of(sites: Option<&str>, body: Value) -> Vec<String> {
    let mut p = Plan::new(model_of(doc(sites, body)), "gpu", 0, 1);
    let mut out = Vec::new();
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            out.push(r.path.to_string());
        }
    }
    out
}

fn ops(body: Value) -> Vec<String> {
    ops_of(Some("binding"), body)
}

fn stat_of(name: &str) -> Value {
    json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": {"ref": name}}}}}})
}

fn u() -> Value {
    json!({"draw": {"uniform": {"lo": 0, "hi": 1_000_000_000}}})
}

fn drawn(name: &str) -> Value {
    json!({"let": {"name": name, "value": u()}})
}

fn pad(name: &str) -> Value {
    json!({"let": {"name": name, "value": 1}})
}

/// A statement added before, after, or around a bound draw moves no value under `sites:
/// "binding"`; under the pointer's rule the one added before does.
#[test]
fn a_statement_added_around_a_bound_draw_moves_no_value() {
    let base = ops(json!([drawn("x"), stat_of("x")]));
    assert_eq!(base.len(), 1);
    assert_eq!(ops(json!([pad("a"), pad("b"), drawn("x"), stat_of("x")])), base, "added before");
    assert_eq!(ops(json!([drawn("x"), pad("a"), stat_of("x")])), base, "added after");
    assert_eq!(ops(json!([{"cond": {"if": true, "then": [drawn("x"), stat_of("x")]}}])), base, "wrapped in a `cond`");
    assert_eq!(ops(json!([{"group": {"name": "g", "body": [pad("a"), drawn("x")]}}, stat_of("x")])), base, "wrapped in a group");
    let path = ops_of(None, json!([drawn("x"), stat_of("x")]));
    assert_ne!(ops_of(None, json!([pad("a"), drawn("x"), stat_of("x")])), path, "by the pointer, the draw moves");
}

/// Another binding's name draws another value; the loop's index keys a bound draw as every
/// draw's, so a binding in a loop draws anew each iteration.
#[test]
fn a_binding_names_its_draw_and_each_iteration_draws_anew() {
    let x = ops(json!([drawn("x"), stat_of("x")]));
    let y = ops(json!([drawn("y"), stat_of("y")]));
    assert_ne!(x, y);
    let looped = ops(json!([{"loop": {"index": "i", "to": 2, "body": [drawn("x"), stat_of("x")]}}]));
    assert_ne!(looped[0], looped[1]);
}

/// Two draws of one binding are told apart by their place in its value; an `array`'s value is a
/// binding's as a `let`'s is.
#[test]
fn two_draws_of_one_binding_draw_apart() {
    let both = ops(json!([{"let": {"name": "x", "value": {"sub": [u(), u()]}}}, stat_of("x")]));
    assert_ne!(both[0], "kv/0");
    let arr = |before: Vec<Value>| {
        let mut b = before;
        b.push(json!({"array": {"name": "a", "count": 2, "index": "k", "value": u()}}));
        b.push(json!({"let": {"name": "z", "value": {"elem": {"array": "a", "index": 1}}}}));
        b.push(stat_of("z"));
        ops(json!(b))
    };
    assert_eq!(arr(vec![]), arr(vec![pad("p")]));
    // `fresh` in a binding is keyed by it too
    let fresh = |before: Vec<Value>| {
        let mut b = before;
        b.push(json!({"let": {"name": "s", "value": {"fresh": 2}}}));
        b.push(json!({"let": {"name": "h", "value": {"chunk_key": {"seq": {"ref": "s"}, "chunk": 0, "per": 1}}}}));
        b.push(stat_of("h"));
        ops(json!(b))
    };
    assert_eq!(fresh(vec![]), fresh(vec![pad("p")]));
}

fn refused(text: String) -> Vec<String> {
    aeiou::validate::check(&aeiou::ast::parse(&text).expect("parses"))
}

/// V45: under `sites: "binding"`, a draw, `pick`, or `fresh` in a body outside a binding's value
/// is refused, named by the document's path; outside a body (a parameter's default, a
/// dataset's size, an actor's count) a site is already named and stays its pointer.
#[test]
fn a_draw_outside_a_binding_is_refused_under_the_bindings_rule() {
    let why = |what: &str| format!("a `{what}` outside a binding's value: under `sites: \"binding\"` a draw's site is the name of the `let` or `array` whose value holds it, so bind it and read the name (V45)");
    assert_eq!(refused(doc(Some("binding"), json!([{"compute": {"ns": u()}}]))),
        [format!("t: actors/gpu/body/0/compute/ns: {}", why("draw"))]);
    assert_eq!(refused(doc(Some("binding"), json!([pad("a"), {"group": {"name": "g", "body": [{"loop": {"index": "i", "to": u(), "body": []}}]}}]))),
        [format!("t: actors/gpu/body/1/group/body/0/loop/to: {}", why("draw"))]);
    let fresh_op = json!([{"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": {"chunk_key": {"seq": {"fresh": 1}, "chunk": 0, "per": 1}}}}}}}]);
    assert_eq!(refused(doc(Some("binding"), fresh_op.clone())),
        [format!("t: actors/gpu/body/0/stat/file/object/fields/key/chunk_key/seq: {}", why("fresh"))]);
    // the pointer's rule takes the same document
    assert_eq!(refused(doc(Some("path"), fresh_op.clone())), Vec::<String>::new());
    assert_eq!(refused(doc(None, fresh_op)), Vec::<String>::new());
    // a pick in an op
    let mut d: Value = serde_json::from_str(&doc(Some("binding"), json!([{"stat": {"file": {"pick": {"dataset": "d"}}}}]))).unwrap();
    d["datasets"] = json!({"d": {"layout": "whole", "access": "indexed", "pattern": "d/{id}", "count": 4, "size": {"const": 1}, "seed": 2}});
    assert_eq!(refused(d.to_string()), [format!("t: actors/gpu/body/0/stat/file: {}", why("pick"))]);
    // bound, the same pick is taken, and a parameter's drawn default and an actor's count are
    let mut ok: Value = serde_json::from_str(&doc(Some("binding"), json!([{"let": {"name": "h", "value": {"pick": {"dataset": "d"}}}}, {"stat": {"file": {"ref": "h"}}}]))).unwrap();
    ok["datasets"] = d["datasets"].clone();
    ok["params"] = json!({"n": {"default": {"uniform": {"lo": 1, "hi": 3}}}});
    ok["actors"]["gpu"]["count"] = json!({"add": [{"draw": {"const": 0}}, 1]});
    assert_eq!(refused(ok.to_string()), Vec::<String>::new());
}

/// `sites` is contract 0.40's: a document that names it carries 0.40, and its value is `path` or
/// `binding` (the schema's refusal too).
#[test]
fn sites_is_contract_0_40s() {
    let mut d: Value = serde_json::from_str(&doc(Some("binding"), json!([drawn("x")]))).unwrap();
    d["ast"] = json!("0.39");
    assert_eq!(refused(d.to_string()), ["t: ast: version `0.39`, but the document holds a document's `sites`, which contract `0.40` added: it carries `0.40`"]);
    d["ast"] = json!("0.40");
    d["sites"] = json!("place");
    assert_eq!(refused(d.to_string()), ["t: sites: `place` is not one of path, binding"]);
}

/// A measured group's `key` and `close` are walked for their sites as its body is (RC2): two
/// draws there are two, keyed by the group's name and their place, and a `prev` there keeps the
/// values of the binding it reads. Neither was seen, so every such draw had one site and a
/// `prev` failed the walk at the loop's second iteration. The rule V45 refusals are
/// `refusals.json`'s.
#[test]
fn a_measured_groups_key_and_close_are_walked_for_their_sites() {
    let group = |key: Value, close: Value| {
        json!([{"timeline": {"name": "tl", "body": [{"loop": {"index": "i", "to": 3, "body": [
            {"let": {"name": "a", "value": {"index": "i"}}},
            {"group": {"name": "g", "measure": "m", "key": key, "close": close, "body": [stat_of("a")]}}]}}]}}])
    };
    let prev = json!({"prev": {"ref": "a", "init": 0}});
    let doc39 = |body: Value| doc(None, body).replace("0.36", "0.39");
    let walked = |body: Value| {
        let mut p = Plan::new(model_of(doc39(body)), "gpu", 0, 1);
        let mut n = 0;
        while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
            n += matches!(x, Planned::Op(_)) as usize;
        }
        n
    };
    assert_eq!(walked(group(prev.clone(), json!(true))), 3, "a `prev` in `key`");
    assert_eq!(walked(group(json!(1), json!({"eq": [prev, 1]}))), 3, "a `prev` in `close`");

    let ast = aeiou::ast::parse(&doc39(group(u(), json!({"eq": [u(), u()]})))).unwrap();
    let mut sites = Vec::new();
    fn find(nodes: &[aeiou::ast::Node], sites: &mut Vec<u64>) {
        use aeiou::ast::{ExprNode, Node};
        for n in nodes {
            match n {
                Node::Timeline { body, .. } | Node::Loop { body, .. } => find(body, sites),
                Node::Span { key, close, .. } => {
                    for e in key.iter().chain(close.iter()) {
                        aeiou::ast::any_expr_node(e, &|n| {
                            if let ExprNode::Draw(d) = n {
                                SITES.with(|s| s.borrow_mut().push(d.site.get()));
                            }
                            false
                        });
                    }
                }
                _ => {}
            }
        }
        SITES.with(|s| sites.append(&mut s.borrow_mut()));
    }
    thread_local!(static SITES: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) });
    find(&ast.actors["gpu"].body, &mut sites);
    let want: Vec<u64> = ["/group/g/key", "/group/g/close/eq/0", "/group/g/close/eq/1"].iter().map(|p| aeiou::rng::site_hash(p)).collect();
    assert_eq!(sites, want);
}

/// A dataset's container framing is walked too: two of its fields that draw are two sites, and
/// not one value (RC2 review: both were left without one, so they came out equal).
#[test]
fn a_datasets_framing_is_walked_for_its_sites() {
    let d = json!({"draw": {"uniform": {"lo": 0, "hi": 1000000}}});
    let doc = json!({"ast": "0.36", "name": "t",
        "datasets": {"d": {"layout": "compound", "access": "map", "pattern": "d/{id}", "count": 4, "samples_per_file": 2, "size": {"const": 64}, "seed": 1,
            "format": {"class": "c", "framing": {"file_header": d, "file_footer": d, "columns": [{"weight": 1.0, "header": d, "row_header": d}]}}}},
        "actors": {"a": {"body": [{"stat": {"file": {"file": {"dataset": "d", "id": 0}}}}]}}});
    let loaded = aeiou::load_str(&doc.to_string()).unwrap();
    let cfg = aeiou::eval::Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let params = aeiou::eval::Params::new(&loaded.ast, &cfg).unwrap();
    let model = aeiou::eval::build_model(&loaded.ast, &cfg, &params).unwrap();
    let f = model.datasets[0].framing().unwrap();
    let got = std::collections::HashSet::from([f.file_header, f.file_footer, f.columns[0].header, f.columns[0].row_header]);
    assert_eq!(got.len(), 4, "{f:?}");
}

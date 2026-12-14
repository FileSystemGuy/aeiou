//! Contract 0.35 (brief item 87; `DESIGN_REVIEW.md` §3.100, the note "Item 87: the group
//! statement"): `group {name, body}` is one statement in its parent whatever it holds, so the
//! statements after it keep their sites when its contents change, and a draw in it is keyed by
//! the group's name and its path within the group, wherever the group stands. It is transparent
//! to scope: what it binds is read after it, as inline statements' bindings are. The runner
//! splices it into its parent once the sites are annotated; errors name the document's own
//! paths.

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

/// A document whose one actor runs `body`, with a namespace `kv` of 1-byte objects named by key.
fn doc(version: &str, body: Value) -> String {
    json!({"ast": version, "name": "t",
        "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": body}}})
    .to_string()
}

fn ops(body: Value) -> Vec<String> {
    // the lowest version that holds it: a group needs 0.35
    let version = if body.to_string().contains("\"group\"") { "0.36" } else { "0.36" };
    let mut p = Plan::new(model_of(doc(version, body)), "gpu", 0, 1);
    let mut out = Vec::new();
    while let Some(x) = p.next().unwrap_or_else(|e| panic!("{e:#}")) {
        if let Planned::Op(r) = x {
            out.push(format!("{:?} {}", r.kind, r.path).to_lowercase());
        }
    }
    out
}

fn stat_of(name: &str) -> Value {
    json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": {"ref": name}}}}}})
}

fn drawn(name: &str) -> Value {
    json!({"let": {"name": name, "value": {"draw": {"uniform": {"lo": 0, "hi": 1_000_000_000}}}}})
}

fn pad(name: &str) -> Value {
    json!({"let": {"name": name, "value": 1}})
}

/// The statements after a group keep their sites whatever it holds: three statements in it or
/// one, the draw after it is the same; written inline, the same change moves it.
#[test]
fn statements_after_a_group_keep_their_sites() {
    let short = ops(json!([{"group": {"name": "g", "body": [pad("a")]}}, drawn("x"), stat_of("x")]));
    let long = ops(json!([{"group": {"name": "g", "body": [pad("a"), pad("b"), pad("c")]}}, drawn("x"), stat_of("x")]));
    assert_eq!(short, long);
    let inline_short = ops(json!([pad("a"), drawn("x"), stat_of("x")]));
    let inline_long = ops(json!([pad("a"), pad("b"), pad("c"), drawn("x"), stat_of("x")]));
    assert_ne!(inline_short, inline_long, "inline, the draw moves with the statements before it");
}

/// A draw in a group is keyed by the group's name and its path within it, wherever the group
/// stands; another name draws another value.
#[test]
fn a_groups_draws_are_keyed_by_its_name() {
    let inner = json!([drawn("x"), stat_of("x")]);
    let first = ops(json!([{"group": {"name": "g", "body": inner}}]));
    let later = ops(json!([pad("a"), pad("b"), {"loop": {"index": "i", "to": 1, "body": [{"group": {"name": "g", "body": inner}}]}}]));
    let other = ops(json!([{"group": {"name": "h", "body": inner}}]));
    assert_eq!(first.len(), 1);
    // the loop's index is part of the key, as for every draw, so the same name in a loop
    // differs only by it; outside one, the place makes no difference
    let moved = ops(json!([pad("a"), pad("b"), {"group": {"name": "g", "body": inner}}]));
    assert_eq!(first, moved);
    assert_ne!(first, later);
    assert_ne!(first, other);
}

/// A group in a group is keyed by its own name: the outer group's contents may change around it.
#[test]
fn a_nested_group_is_keyed_by_its_own_name() {
    let inner = json!({"group": {"name": "h", "body": [drawn("x"), stat_of("x")]}});
    let a = ops(json!([{"group": {"name": "g", "body": [inner]}}]));
    let b = ops(json!([{"group": {"name": "g", "body": [pad("a"), pad("b"), inner]}}]));
    let c = ops(json!([inner]));
    assert_eq!(a, b);
    assert_eq!(a, c);
}

/// What a group binds is read after it, as inline statements' bindings are.
#[test]
fn a_group_binds_where_it_stands() {
    let got = ops(json!([{"group": {"name": "g", "body": [{"let": {"name": "x", "value": 5}}]}}, stat_of("x")]));
    assert_eq!(got, ["stat kv/5"]);
}

/// `x @ i` reads a binding of a group in its loop's body as one of the body itself.
#[test]
fn at_reads_a_binding_in_a_group_of_its_loop() {
    let body = json!([{"loop": {"index": "i", "to": 3, "body": [
        {"group": {"name": "g", "body": [{"let": {"name": "x", "value": {"cond": {"if": {"eq": [{"index": "i"}, 0]}, "then": 10,
            "else": {"add": [{"at": {"ref": "x", "index": {"sub": [{"index": "i"}, 1]}}}, 1]}}}}}]}},
        stat_of("x")]}}]);
    assert_eq!(ops(body), ["stat kv/10", "stat kv/11", "stat kv/12"]);
}

fn refused(text: String) -> Vec<String> {
    aeiou::validate::check(&aeiou::ast::parse(&text).expect("parses"))
}

/// The rule, V40: a group's name is an identifier, used once in the document; and a group is
/// no op, so it is not an `answer`'s. An error in a group names the document's path.
#[test]
fn the_rule_and_the_paths_of_errors_in_a_group() {
    assert_eq!(refused(doc("0.36", json!([{"group": {"name": "G-1", "body": []}}]))), ["t: actors/gpu/body/0/group/name: not an identifier"]);
    let twice = json!([{"group": {"name": "g", "body": [pad("a")]}}, {"loop": {"index": "i", "to": 1, "body": [{"group": {"name": "g", "body": [pad("b")]}}]}}]);
    assert_eq!(refused(doc("0.36", twice)), [
        "t: actors/gpu/body/1/loop/body/0/group/name: group `g` is named twice in the document (also actors/gpu/body/0/group); a group's name keys the draws in it (V40)"]);
    let deep = json!([pad("a"), {"group": {"name": "g", "body": [pad("b"), {"group": {"name": "h", "body": [{"let": {"name": "Bad", "value": 1}}]}}]}}]);
    assert_eq!(refused(doc("0.36", deep)), ["t: actors/gpu/body/1/group/body/1/group/body/0/let/name: not an identifier"]);
    // after a group the parent's paths are the document's, not the spliced body's
    let after = json!([{"group": {"name": "g", "body": [pad("a"), pad("b")]}}, {"let": {"name": "Bad", "value": 1}}]);
    assert_eq!(refused(doc("0.36", after)), ["t: actors/gpu/body/1/let/name: not an identifier"]);
    // one namespace (V38) across a group
    let rebound = json!([{"group": {"name": "g", "body": [pad("a")]}}, pad("a")]);
    let errs = refused(doc("0.36", rebound));
    assert!(errs.iter().any(|e| e.contains("actors/gpu/body/1/let") && e.contains("V38")), "{errs:?}");
    // contract 0.36: `staging` is a measured group's alone, and `measure` an identifier
    assert_eq!(refused(doc("0.36", json!([{"group": {"name": "g", "staging": "w", "body": []}}]))),
        ["t: actors/gpu/body/0/group/staging: a group with no `measure` draws on no staging; `staging` is a measured part's (V36)"]);
}

/// Contract 0.36: a measured group stays one statement, the run's measured part, its body spliced
/// in turn; an error in it, or in a plain group inside it, is named by the document's path, and it
/// keys its draws as any group does.
#[test]
fn a_measured_group_keeps_its_place_and_the_documents_paths() {
    let inner = json!([{"group": {"name": "g2", "body": [{"let": {"name": "Bad", "value": 1}}]}}]);
    let body = json!([{"group": {"name": "g1", "body": [pad("a"), {"group": {"name": "m", "measure": "load", "body": inner}}]}}, pad("b")]);
    assert_eq!(refused(doc("0.36", body)), ["t: actors/gpu/body/0/group/body/1/group/body/0/group/body/0/let/name: not an identifier"]);
    let ok = json!([{"group": {"name": "g1", "body": [{"group": {"name": "m", "measure": "load", "body": [pad("a")]}}]}}, pad("b")]);
    let ast = aeiou::ast::parse(&doc("0.36", ok)).expect("parses");
    assert!(aeiou::validate::check(&ast).is_empty());
    assert_eq!(ast.groups.named.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["g1", "m"]);
    assert_eq!(ast.span_names().into_iter().collect::<Vec<_>>(), ["load"]);
    // a name not an identifier, at the document's `measure`
    let bad = json!([{"group": {"name": "m", "measure": "a b", "body": []}}]);
    assert_eq!(refused(doc("0.36", bad)), ["t: actors/gpu/body/0/group/measure: not an identifier"]);
}

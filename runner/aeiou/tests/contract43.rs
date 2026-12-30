//! Contract 0.43 (brief item 88, G33; `DESIGN_REVIEW.md` §3.100, "String operations and the
//! contract's complex operations", decided 2026-12-17): `name_matches`, a glob tested on an
//! object's name (V51), and `table`, a lookup of a value by the band or the key that holds it
//! (V52).

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn aeiou() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.env_remove("AEIOU_CONFIG");
    c
}

fn out(o: &std::process::Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn write(dir: &Path, d: &Value) -> PathBuf {
    let p = dir.join(format!("{}.ast.json", d["name"].as_str().unwrap()));
    std::fs::write(&p, serde_json::to_string_pretty(d).unwrap()).unwrap();
    p
}

/// `n` objects `d/item.K`, each written `len` bytes (an expression of `k`) and stated when
/// `test` holds of it.
fn doc(version: &str, n: i64, len: Value, test: Value, params: Value) -> Value {
    json!({"ast": version, "name": "c43", "params": params,
        "namespaces": {"w": {"pattern": "d/item.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3}},
        "actors": {"gpu": {"body": [{"loop": {"index": "k", "to": n, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "w", "fields": {"k": {"index": "k"}}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
            {"write": {"file": {"ref": "f"}, "len": len}},
            {"close": {"file": {"ref": "f"}}},
            {"cond": {"if": test, "then": [{"stat": {"file": {"ref": "f"}}}]}}]}}]}}})
}

fn matches(glob: &str) -> Value {
    json!({"name_matches": {"of": {"object": {"namespace": "w", "fields": {"k": {"index": "k"}}}}, "glob": glob}})
}

/// The dry run's op stream of instance 0: (stats, bytes written).
fn dry(t: &Path, d: &Value) -> (i64, i64) {
    let o = aeiou().args(["dry-run", write(t, d).to_str().unwrap(), "--replicas", "1", "--gpu", "0"]).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    let s = String::from_utf8_lossy(&o.stdout).into_owned();
    let stats = s.lines().filter(|l| l.split_whitespace().nth(2) == Some("stat")).count() as i64;
    let written = s.lines().filter(|l| l.split_whitespace().nth(2) == Some("write"))
        .map(|l| l.rsplit("len=").next().unwrap().trim().parse::<i64>().unwrap()).sum();
    (stats, written)
}

fn check(t: &Path, d: &Value) -> (bool, String) {
    let o = aeiou().args(["check", write(t, d).to_str().unwrap()]).output().unwrap();
    (o.status.success(), out(&o))
}

/// The names `item.0` to `item.29`: which a glob matches, counted by the stats it gives.
#[test]
fn name_matches_tests_the_name_as_a_glob() {
    let t = crate::common::tmpdir("contract43", "glob");
    for (glob, want) in [
        ("*1*", 12),         // item.1, item.10 to item.19, item.21: pfind's `-name 1`, unanchored
        ("item.1", 1),       // anchored: the whole name
        ("1", 0),            // the name is the last component, never the path
        ("item.?", 10),      // one character
        ("item.??", 20),
        ("item.[12]?", 20),  // a class
        ("item.[!12]?", 0),  // a class negated
        ("item.[0-1]*", 12), // a range: item.0, item.1, item.10 to item.19
        ("*", 30),
        ("item.[*]", 0),     // a special character as a class: a literal `*`
        ("d/item.1", 0),     // a `/` never in a name
    ] {
        assert_eq!(dry(&t, &doc("0.43", 30, json!(1), matches(glob), json!({}))).0, want, "{glob}");
    }
    // the runner's test, under a real backend, the same
    let ast = write(&t, &doc("0.43", 30, json!(1), matches("*1*"), json!({})));
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let res = crate::common::results("contract43", "glob");
    let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches"])
        .arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    assert_eq!(res.json()["result"]["by_kind"]["stat"], json!(12));
}

#[test]
fn name_matches_needs_contract_0_43_and_a_glob_that_parses() {
    let t = crate::common::tmpdir("contract43", "glob-check");
    let (ok, o) = check(&t, &doc("0.42", 3, json!(1), matches("*1*"), json!({})));
    assert!(!ok && o.contains("0.43") && o.contains("name_matches"), "{o}");
    for (glob, why) in [("item.[12", "an unterminated class"), ("", "an empty glob"), ("item.[]", "an unterminated class")] {
        let (ok, o) = check(&t, &doc("0.43", 3, json!(1), matches(glob), json!({})));
        assert!(!ok && o.contains("V51") && o.contains(why), "{glob}: {o}");
    }
    // a handle that is no object or file
    let mut d = doc("0.43", 3, json!(1), matches("*"), json!({}));
    d["actors"]["gpu"]["body"][0]["loop"]["body"][4]["cond"]["if"]["name_matches"]["of"] = json!({"dir": {"dataset": "x", "id": 0}});
    let (ok, o) = check(&t, &d);
    assert!(!ok && o.contains("V51"), "{o}");
}

fn table(at: Value, bounds: (&str, Value), values: Option<Value>, otherwise: Option<Value>) -> Value {
    let mut t = json!({"at": at});
    t[bounds.0] = bounds.1;
    if let Some(v) = values {
        t["values"] = v;
    }
    if let Some(e) = otherwise {
        t["else"] = e;
    }
    json!({"table": t})
}

fn k() -> Value {
    json!({"index": "k"})
}

/// Each object written as many bytes as the table gives its `k`: the sum tells the lookups.
#[test]
fn table_looks_a_value_up_by_band_or_by_key() {
    let t = crate::common::tmpdir("contract43", "table");
    let yes = json!(false);
    // ranged with values: 0–4 below the first band (else), 5–9, 10–19, 20–29
    let ranged = table(k(), ("from", json!([5, 10, 20])), Some(json!([100, 200, 300])), Some(json!(1)));
    assert_eq!(dry(&t, &doc("0.43", 30, ranged, yes.clone(), json!({}))).1, 5 + 500 + 2000 + 3000);
    // ranged without values: the bounds at or below k, 0 to 3, never a miss
    let count = table(k(), ("from", json!([5, 10, 20])), None, None);
    assert_eq!(dry(&t, &doc("0.43", 30, count, yes.clone(), json!({}))).1, 5 + 20 + 3 * 10);
    // bounds from a parameter array, and bounds that repeat (an empty band, never chosen)
    let p = json!({"edges": {"default": [5, 10, 10, 20], "unit": "count"}});
    let from_param = table(k(), ("from", json!("edges")), Some(json!([100, 7, 200, 300])), Some(json!(1)));
    assert_eq!(dry(&t, &doc("0.43", 30, from_param, yes.clone(), p)).1, 5 + 500 + 2000 + 3000);
    // a list of parameters and literals
    let p = json!({"mid": {"default": 10}});
    let mixed = table(k(), ("from", json!([5, {"param": "mid"}, 20])), Some(json!([100, 200, 300])), Some(json!(1)));
    assert_eq!(dry(&t, &doc("0.43", 30, mixed, yes.clone(), p)).1, 5 + 500 + 2000 + 3000);
    // exact with values: 1, 3, 7 found, the rest a miss
    let exact = table(k(), ("keys", json!([1, 3, 7])), Some(json!([10, 20, 30])), Some(json!(0)));
    assert_eq!(dry(&t, &doc("0.43", 8, exact, yes.clone(), json!({}))).1, 60);
    // exact without values: the key's index, a miss else
    let index = table(k(), ("keys", json!([2, 4, 6])), None, Some(json!(0)));
    assert_eq!(dry(&t, &doc("0.43", 8, index, yes.clone(), json!({}))).1, 1 + 2);
    // a value is evaluated only when chosen: an `elem` past its array's end in an arm never taken
    let p = json!({"a": {"default": [9], "unit": "count"}});
    let lazy = table(k(), ("keys", json!([0])), Some(json!([{"elem": {"array": "a", "index": 0}}])), Some(json!({"elem": {"array": "a", "index": 0}})));
    let lazy_bad = table(k(), ("keys", json!([5])), Some(json!([{"elem": {"array": "a", "index": 4}}])), Some(json!(1)));
    assert_eq!(dry(&t, &doc("0.43", 3, lazy, yes.clone(), p.clone())).1, 27);
    assert_eq!(dry(&t, &doc("0.43", 3, lazy_bad, yes.clone(), p)).1, 3);
}

/// A table of distributions chooses which to draw from, as a `cond` of them does.
#[test]
fn a_table_chooses_the_distribution_a_draw_is_made_from() {
    let t = crate::common::tmpdir("contract43", "table-dist");
    let p = json!({"d0": {"default": {"const": 3}}, "d1": {"default": {"uniform": {"lo": 7, "hi": 8}}}});
    let pick = table(json!({"mod": [k(), 2]}), ("keys", json!([0, 1])), Some(json!([{"param": "d0"}, {"param": "d1"}])), Some(json!({"param": "d0"})));
    let len = json!({"draw": pick});
    let mut d = doc("0.43", 4, len, json!(false), p);
    d["sites"] = json!("binding");
    // a draw under `sites: binding` lives in a binding's value
    let body = d["actors"]["gpu"]["body"][0]["loop"]["body"].as_array_mut().unwrap();
    let w = body[2]["write"]["len"].take();
    body.insert(2, json!({"let": {"name": "n", "value": w}}));
    body[3]["write"]["len"] = json!({"ref": "n"});
    assert_eq!(dry(&t, &d).1, 3 + 7 + 3 + 7);
}

#[test]
fn a_table_is_refused_where_its_lookup_is_not_one() {
    let t = crate::common::tmpdir("contract43", "table-check");
    let no = json!(false);
    let refused = |len: Value, params: Value, why: &str| {
        let (ok, o) = check(&t, &doc("0.43", 3, len, json!(false), params));
        assert!(!ok && o.contains("V52") && o.contains(why), "{why}: {o}");
    };
    let _ = no;
    // the version
    let (ok, o) = check(&t, &doc("0.42", 3, table(k(), ("from", json!([1])), None, None), json!(false), json!({})));
    assert!(!ok && o.contains("0.43") && o.contains("table"), "{o}");
    refused(json!({"table": {"at": k()}}), json!({}), "one of `from` and `keys`");
    refused(json!({"table": {"at": k(), "from": [1], "keys": [1]}}), json!({}), "one of `from` and `keys`");
    refused(table(k(), ("from", json!([5, 3])), None, None), json!({}), "not in order");
    refused(table(k(), ("keys", json!([3, 3])), None, Some(json!(0))), json!({}), "not in order");
    refused(table(k(), ("from", json!([1, 2])), Some(json!([1])), Some(json!(0))), json!({}), "a value a bound");
    refused(table(k(), ("from", json!([1, 2])), Some(json!([1, 2])), None), json!({}), "`else`");
    refused(table(k(), ("keys", json!([1, 2])), None, None), json!({}), "`else`");
    // a parameter array's length is judged as a list's (RC2): a longer one had panicked the walk
    refused(table(k(), ("from", json!("edges")), Some(json!([1, 2])), Some(json!(0))), json!({"edges": {"default": [1, 3, 5]}}), "`values` holds 2 for 3 bounds");
    refused(table(k(), ("keys", json!("edges")), Some(json!([1, 2, 3, 4])), Some(json!(0))), json!({"edges": {"default": [1, 3, 5]}}), "`values` holds 4 for 3 keys");
    refused(table(k(), ("from", json!([1, 2])), None, Some(json!(0))), json!({}), "never misses");
    refused(table(k(), ("from", json!([{"index": "k"}])), None, None), json!({}), "literal or a parameter");
    refused(table(k(), ("from", json!("nope")), None, None), json!({}), "parameter array");
    refused(table(k(), ("from", json!([1, 2])), Some(json!([1, true])), Some(json!(0))), json!({}), "one kind");
    // a parameter array out of order: refused at the run, its value the run's
    let p = json!({"edges": {"default": [5, 3], "unit": "count"}});
    let o = aeiou().args(["dry-run", write(&t, &doc("0.43", 3, table(k(), ("from", json!("edges")), None, None), json!(false), p)).to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("not in order"), "{}", out(&o));
    // and one of another length than `values`, given on the command line
    let p = json!({"edges": {"default": [1, 3], "unit": "count"}});
    let f = write(&t, &doc("0.43", 3, table(k(), ("from", json!("edges")), Some(json!([1, 2])), Some(json!(0))), json!(false), p));
    for (given, ok) in [("edges=[1,2]", true), ("edges=[1,3,5]", false), ("edges=[1]", false)] {
        let o = aeiou().args(["dry-run", f.to_str().unwrap(), "--replicas", "1", "--param", given]).output().unwrap();
        assert_eq!(o.status.success(), ok, "{given}: {}", out(&o));
        assert!(ok || (o.status.code() == Some(1) && out(&o).contains("a value a bound (V52)")), "{given}: {}", out(&o));
    }
}

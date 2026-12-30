//! Contract 0.11 (`DESIGN_REVIEW.md` §3.78): a required parameter, which has no value until a
//! later layer gives one and declares its kind; the `scale` tag; and a value the storage
//! reports, `{"from": "st_blksize"}`, read by `stat` under `aeiou run` and given with
//! `--st-blksize` to `aeiou dry-run`.

use std::process::Command;

use aeiou::eval::{Config, Params};
use serde_json::{json, Value};

fn tmpdir(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("cases", tag)
}

/// An abstract over dataset `d` of four 8 KiB files whose one actor opens file 0 and reads it
/// in requests of `b` bytes, with `params` declared.
fn doc(params: Value) -> String {
    json!({
        "ast": "0.36", "name": "t", "params": params,
        "datasets": {"d": {"layout": "whole", "access": "indexed", "pattern": "d/f{id:04}", "count": 4, "size": {"const": 8192}, "seed": 1}},
        "actors": {"gpu": {"body": [
            {"let": {"name": "f", "value": {"file": {"dataset": "d", "id": 0}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
            {"read": {"file": {"ref": "f"}, "len": {"param": "b"}, "repeat": "until_eof"}},
            {"close": {"file": {"ref": "f"}}}]}}
    })
    .to_string()
}

fn params(text: &str, overrides: &[(&str, &str)]) -> Result<Params, String> {
    let loaded = aeiou::load_str(text).map_err(|e| format!("{e:#}"))?;
    let cfg = Config { seed: 1, replicas: 1, overrides: overrides.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), sets: vec![], st_blksize: Default::default(), hosts: 1 };
    Params::new(&loaded.ast, &cfg).map_err(|e| format!("{e:#}"))
}

#[test]
fn a_required_parameter_is_given_a_value_of_its_kind_or_the_run_is_refused() {
    let text = doc(json!({"b": {"kind": "int", "unit": "bytes"}, "d": {"kind": "dist"}, "xs": {"kind": "array", "items": "int"}, "k": {"default": 2, "scale": true}}));
    assert_eq!(params(&text, &[]).err().unwrap(), "required parameters with no value: b, d, xs (give each in a parameter file or with --param NAME=VALUE)");
    let all = [("b", "4096"), ("d", r#"{"const": 1}"#), ("xs", "[1, 2]")];
    let with = |k: &str, v: &str| -> Vec<(&str, String)> { all.iter().map(|(n, x)| (*n, if *n == k { v.to_string() } else { x.to_string() })).collect() };
    let run = |k: &str, v: &str| {
        let o = with(k, v);
        params(&text, &o.iter().map(|(n, x)| (*n, x.as_str())).collect::<Vec<_>>())
    };
    assert_eq!(run("b", "2.5").err().unwrap(), "--param b: the kind is an integer, the value 2.5 is not");
    assert_eq!(run("b", r#"{"const": 4}"#).err().unwrap(), "--param b: the kind is a scalar, the value is a distribution");
    assert_eq!(run("d", "3").err().unwrap(), "--param d: the kind is a distribution, the value is a scalar");
    assert_eq!(run("xs", r#"[1, {"const": 2}]"#).err().unwrap(), "--param xs[1]: the kind's elements are a scalar, this one is a distribution");
    assert_eq!(run("xs", "[1, 2.5]").err().unwrap(), "--param xs[1]: the kind is an integer, the value 2.5 is not");
    assert_eq!(run("b", "32K").err().unwrap(), "--param b: the kind is an integer, the value \"32K\" is not: give digits alone, with no unit or suffix");
    assert_eq!(run("b", "true").err().unwrap(), "--param b: the kind is an integer, the value true is not");
    assert_eq!(run("xs", r#"[1, "2"]"#).err().unwrap(), "--param xs[1]: the kind is an integer, the value \"2\" is not: give digits alone, with no unit or suffix");
    // an integral float is that integer, as for a default's kind
    let p = run("b", "4e3").unwrap();
    assert!(matches!(p.values["b"], aeiou::ast::PValue::Scalar(aeiou::ast::Literal::Int(4000))));
    let loaded = aeiou::load_str(&text).unwrap();
    assert!(loaded.ast.params["k"].scale && !loaded.ast.params["b"].scale);
    assert!(loaded.ast.params["b"].required() && !loaded.ast.params["k"].required());
}

#[test]
fn a_parameter_has_a_default_or_a_kind_never_both_nor_neither() {
    for (p, want) in [
        (json!({"b": {"default": 4, "kind": "int"}}), "a parameter with a default takes its kind from it"),
        (json!({"b": {"unit": "bytes"}}), "a parameter needs a `default` or, required, a `kind`"),
        (json!({"b": {"kind": "array"}}), "`items`, the element kind, goes with `kind: array`"),
        (json!({"b": {"kind": "int", "items": "int"}}), "`items`, the element kind, goes with `kind: array`"),
        (json!({"b": {"default": [1], "items": "int"}}), "`items` goes with `kind: array` on a required parameter"),
    ] {
        let e = aeiou::load_str(&doc(p.clone())).err().map(|e| format!("{e:#}")).unwrap_or_default();
        assert!(e.contains(want), "{p}: {e}");
    }
    // `"default": null` is a default, the `none` outcome, not a missing one
    assert!(aeiou::load_str(&doc(json!({"b": {"default": 4}, "z": {"default": null}}))).is_ok());
}

/// A storage-reported value is a default: replaced by a later layer like any other, its
/// fallback where nothing is reported, and the number `--st-blksize` gives in a dry run.
#[test]
fn a_storage_reported_value_is_the_number_given_else_its_fallback() {
    let text = doc(json!({"b": {"default": {"from": "st_blksize", "of": "d", "fallback": 4096}}}));
    let loaded = aeiou::load_str(&text).unwrap();
    assert_eq!(loaded.ast.params["b"].kind, aeiou::ast::Kind::Int);
    let value = |st: &[(&str, i64)], o: &[(&str, &str)]| {
        let cfg = Config {
            seed: 1,
            replicas: 1,
            overrides: o.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            sets: vec![],
            st_blksize: st.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            hosts: 1,
        };
        match Params::new(&loaded.ast, &cfg).unwrap().values["b"] {
            aeiou::ast::PValue::Scalar(aeiou::ast::Literal::Int(n)) => n,
            ref v => panic!("{v:?}"),
        }
    };
    assert_eq!(value(&[], &[]), 4096);
    assert_eq!(value(&[("d", 1 << 20)], &[]), 1 << 20);
    assert_eq!(value(&[("d", 1 << 20)], &[("b", "512")]), 512, "a value given replaces it, as any default");
}

fn aeiou(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).env_remove("AEIOU_CONFIG").output().unwrap();
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn line<'a>(out: &'a str, start: &str) -> &'a str {
    out.lines().find(|l| l.starts_with(start)).unwrap_or_else(|| panic!("no `{start}` line in:\n{out}"))
}

/// `aeiou dry-run --st-blksize` stands in for the storage, the header saying where the number
/// came from; `aeiou run` reads it by `stat` of the dataset's first file and reports it.
#[test]
fn the_storage_reports_st_blksize_to_a_run_and_a_dry_run_is_told_it() {
    let dir = tmpdir("st-blksize");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, doc(json!({"b": {"default": {"from": "st_blksize", "of": "d", "fallback": 4096}}}))).unwrap();
    let a = ast.to_str().unwrap();
    let (code, fallback, err) = aeiou(&["dry-run", a, "--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&fallback, "storage-reported"), "storage-reported: b=4096 (st_blksize of `d`: the fallback, none reported)");
    let (_, big, _) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", "8192"]);
    assert_eq!(line(&big, "storage-reported"), "storage-reported: b=8192 (st_blksize of `d`, --st-blksize)");
    assert_ne!(line(&fallback, "fingerprint"), line(&big, "fingerprint"), "two requests of 4 KiB, or one of 8 KiB");
    let (_, named, _) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", "d=8192"]);
    assert_eq!(line(&named, "fingerprint"), line(&big, "fingerprint"));
    for (bad, want) in [("e=8192", "--st-blksize e=8192: no storage-reported parameter reads `e`"), ("0", "--st-blksize 0: expected a positive byte count, or NAME=BYTES")] {
        let (code, _, err) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", bad]);
        assert_eq!(code, 2);
        assert!(err.contains(want), "{err}");
    }

    let root = dir.join("root");
    let r = root.to_str().unwrap();
    let (code, _, err) = aeiou(&["datagen", a, "--root", r]);
    assert_eq!(code, 0, "{err}");
    use std::os::unix::fs::MetadataExt;
    let st = std::fs::metadata(root.join("d/f0000")).unwrap().blksize();
    let res = crate::common::results("cases", "r1");
    let (code, out, err) = aeiou(&["run", a, "--replicas", "1", "--root", r, "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "storage-reported"), format!("storage-reported: b={st} (st_blksize of `d`, stat of its first file)"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
    assert_eq!(doc["storage_reported"]["b"], json!({"from": "st_blksize", "of": "d", "value": st, "reported": true}));
    assert_eq!(doc["params"]["b"], json!(st), "the parameters in effect hold the number");
    // a dry run told the run's number has the run's fingerprint
    let (_, told, _) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", &st.to_string()]);
    assert_eq!(line(&told, "fingerprint").split_whitespace().nth(1), doc["verdict"]["fingerprint"].as_str());
}

// ---------------------------------------------------------------- a namespace's st_blksize

/// An abstract over namespace `o` (`out/o{n}`) whose one actor writes object 0 in two writes
/// of `b` bytes (`input`: reads it, 8 KiB, in requests of `b` instead), with `params` declared and
/// `more` merged into the document (a dataset, to make a name ambiguous).
fn ns_doc(params: Value, input: bool, more: Value) -> String {
    let mut ns = json!({"pattern": "out/o{n}", "fields": {"n": "int"}, "size": "as_written", "seed": 7});
    let body = if input {
        // the writer's two writes of 4096 bytes: a size the reader can read to its end
        ns["input"] = json!(true);
        ns["size"] = json!(8192);
        json!([{"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"n": 0}}}}},
               {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
               {"read": {"file": {"ref": "f"}, "len": {"param": "b"}, "repeat": "until_eof"}},
               {"close": {"file": {"ref": "f"}}}])
    } else {
        json!([{"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"n": 0}}}}},
               {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
               {"write": {"file": {"ref": "f"}, "len": {"param": "b"}}},
               {"write": {"file": {"ref": "f"}, "len": {"param": "b"}}},
               {"close": {"file": {"ref": "f"}}}])
    };
    let mut d = json!({"ast": "0.36", "name": if input { "r" } else { "w" }, "params": params, "namespaces": {"o": ns}, "actors": {"gpu": {"body": body}}});
    for (k, v) in more.as_object().unwrap() {
        d[k] = v.clone();
    }
    d.to_string()
}

fn from_o() -> Value {
    json!({"b": {"default": {"from": "st_blksize", "of": "o", "fallback": 4096}}})
}

/// Contract 0.12: the `of` of a storage-reported value may name a namespace; a name declared
/// as both a dataset and a namespace says neither, and one declared as neither is refused.
#[test]
fn a_storage_reported_value_may_name_a_namespace_never_an_ambiguous_name() {
    assert!(aeiou::load_str(&ns_doc(from_o(), false, json!({}))).is_ok());
    let both = json!({"datasets": {"o": {"layout": "whole", "access": "indexed", "pattern": "d/f{id}", "count": 1, "size": {"const": 1}, "seed": 1}}});
    let e = aeiou::load_str(&ns_doc(from_o(), false, both)).err().unwrap();
    assert!(format!("{e:#}").contains("params/b/default/of: `o` is both a dataset and a namespace (V28)"), "{e:#}");
    let e = aeiou::load_str(&doc(json!({"b": {"default": {"from": "st_blksize", "of": "nope", "fallback": 4096}}}))).err().unwrap();
    assert_eq!(format!("{e:#}"), "invalid abstract:\n  t: params/b/default/of: `nope` is not a declared dataset or namespace (V28)");
}

/// An output namespace is empty at the start, so `aeiou run` reads its `st_blksize` from a
/// probe file it creates under the namespace's root and removes before the gate (one per
/// host, named apart); another host's probe there does not make the root not empty, and is
/// left alone. A dry run is told the number by the namespace's name.
#[test]
fn an_output_namespace_reports_st_blksize_by_a_probe_file_it_removes() {
    let dir = tmpdir("ns-st-blksize");
    let ast = dir.join("w.ast.json");
    std::fs::write(&ast, ns_doc(from_o(), false, json!({}))).unwrap();
    let a = ast.to_str().unwrap();
    let (code, out, err) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", "o=8192"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "storage-reported"), "storage-reported: b=8192 (st_blksize of `o`, --st-blksize)");
    for (bad, want) in [("e=8192", "--st-blksize e=8192: no storage-reported parameter reads `e`"), ("x", "--st-blksize x: expected a positive byte count, or NAME=BYTES")] {
        let (code, _, err) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", bad]);
        assert_eq!(code, 2);
        assert!(err.contains(want), "{err}");
    }

    use std::os::unix::fs::MetadataExt;
    let root = dir.join("root");
    std::fs::create_dir_all(root.join("out")).unwrap();
    let other = root.join("out/.aeiou-blksize-otherhost-1");
    std::fs::write(&other, b"").unwrap();
    let st = std::fs::metadata(&other).unwrap().blksize();
    let res = crate::common::results("cases", "r2");
    let (code, out, err) = aeiou(&["run", a, "--replicas", "1", "--root", root.to_str().unwrap(), "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "storage-reported"), format!("storage-reported: b={st} (st_blksize of `o`, stat of a probe file in its root)"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
    assert_eq!(doc["storage_reported"]["b"], json!({"from": "st_blksize", "of": "o", "value": st, "reported": true}));
    let mut names: Vec<String> = std::fs::read_dir(root.join("out")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names, [".aeiou-blksize-otherhost-1", ".aeiou-namespace.json", "o0"], "our probe is gone, the other host's left");
    assert_eq!(std::fs::metadata(root.join("out/o0")).unwrap().len(), 2 * st as u64);

    // a fresh root, which the run creates: the probe goes where the namespace will be
    let fresh = dir.join("fresh");
    let (code, out, err) = aeiou(&["run", a, "--replicas", "1", "--root", fresh.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "storage-reported"), format!("storage-reported: b={st} (st_blksize of `o`, stat of a probe file in its root)"));
}

/// An input namespace is read-only (V14), so it is never probed: its `st_blksize` is that of
/// its manifest, which lists no objects (A4's fix 3).
#[test]
fn an_input_namespace_reports_the_st_blksize_of_its_manifest() {
    let dir = tmpdir("in-st-blksize");
    let (w, r) = (dir.join("w.ast.json"), dir.join("r.ast.json"));
    std::fs::write(&w, ns_doc(json!({"b": {"default": 4096}}), false, json!({}))).unwrap();
    std::fs::write(&r, ns_doc(from_o(), true, json!({}))).unwrap();
    let root = dir.join("root");
    let rt = root.to_str().unwrap();
    let (code, _, err) = aeiou(&["run", w.to_str().unwrap(), "--replicas", "1", "--root", rt]);
    assert_eq!(code, 0, "{err}");
    use std::os::unix::fs::MetadataExt;
    let st = std::fs::metadata(root.join("out/.aeiou-namespace.json")).unwrap().blksize();
    let (code, out, err) = aeiou(&["run", r.to_str().unwrap(), "--replicas", "1", "--root", rt]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "storage-reported"), format!("storage-reported: b={st} (st_blksize of `o`, stat of its manifest)"));
    let names: Vec<String> = std::fs::read_dir(root.join("out")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert!(!names.iter().any(|n| n.starts_with(".aeiou-blksize")), "an input root is never written: {names:?}");
}

// ---------------------------------------------------------------- the lock

/// An abstract whose op stream reads `k` files of dataset `d` (four of 8 KiB) in requests of
/// `b` bytes, one take of 1 ms compute after, and a lock of it in a `workloads/` tree.
struct Tree {
    _dir: crate::common::TempDir,
    workloads: std::path::PathBuf,
    lock: std::path::PathBuf,
    root: std::path::PathBuf,
}

fn toy() -> String {
    json!({
        "ast": "0.36", "name": "t",
        "params": {"b": {"default": 4096, "unit": "bytes"}, "k": {"kind": "int", "unit": "count"}, "samples": {"default": 4, "scale": true}},
        "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/f{id:04}", "count": {"param": "samples"}, "size": {"const": 8192}, "seed": 1}},
        "actors": {"gpu": {"body": [
            {"loader": {"name": "c", "index": "i", "workers": 1, "prefetch": 1, "batches": {"param": "k"}, "body": [
                {"let": {"name": "f", "value": {"file": {"dataset": "d", "id": {"mod": [{"index": "i"}, 4]}}}}},
                {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
                {"read": {"file": {"ref": "f"}, "len": {"param": "b"}, "repeat": "until_eof"}},
                {"close": {"file": {"ref": "f"}}}]}},
            {"loop": {"index": "s", "to": {"param": "k"}, "body": [{"take": {"channel": "c"}}, {"compute": {"ns": 1000000}}]}}]}}
    })
    .to_string()
}

fn tree(params: Value, top: Value) -> Tree {
    let dir = tmpdir("lock");
    let workloads = dir.join("workloads");
    let mech = workloads.join("cat/toy");
    std::fs::create_dir_all(mech.join("cases/job")).unwrap();
    let text = toy();
    std::fs::write(mech.join("t.ast.json"), &text).unwrap();
    let sha = aeiou::load_str(&text).unwrap().sha256;
    let sources: serde_json::Map<String, Value> = params.as_object().unwrap().keys().map(|k| (k.clone(), json!("cat/toy/cases/job/job.params.json"))).collect();
    let mut lock = json!({"lock_version": 1, "name": "toy/job",
        "runs": [{"name": "t", "abstract": "cat/toy/t.ast.json", "ast_sha256": sha, "params": params, "sources": sources}],
        "provenance": {"tool": "tests/cases.rs"}});
    for (k, v) in top.as_object().unwrap() {
        if k == "run" {
            lock["runs"][0]["run"] = v.clone();
        } else {
            lock[k.as_str()] = v.clone();
        }
    }
    let path = mech.join("cases/job/case.lock.json");
    std::fs::write(&path, serde_json::to_string_pretty(&lock).unwrap()).unwrap();
    let root = dir.join("root");
    Tree { _dir: dir, workloads, lock: path, root }
}

impl Tree {
    fn args<'a>(&'a self, sub: &'a str, more: &[&'a str]) -> Vec<String> {
        let mut v = vec![sub.to_string(), "--case-file".into(), self.lock.display().to_string(), "--workloads".into(), self.workloads.display().to_string()];
        v.extend(more.iter().map(|s| s.to_string()));
        v
    }

    fn aeiou(&self, sub: &str, more: &[&str]) -> (i32, String, String) {
        let a = self.args(sub, more);
        aeiou(&a.iter().map(String::as_str).collect::<Vec<_>>())
    }
}

fn id_of(out: &str) -> String {
    line(out, "workload id ").trim_start_matches("workload id ").to_string()
}

#[test]
fn a_lock_is_run_by_its_values_states_and_sources_and_has_a_workload_id() {
    let t = tree(json!({"b": {"locked": 2048}, "k": {"default": 3}, "samples": {"required": true}}), json!({}));
    // the submission's required value: given, and the id leaves it out
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case toy/job  run t  lock ").ends_with(&format!("sha256 {}", aeiou::case::Lock::load(&t.lock).unwrap().sha256)));
    assert_eq!(line(&out, "  b = "), "  b = 2048  locked  cat/toy/cases/job/job.params.json");
    assert_eq!(line(&out, "  k = "), "  k = 3  default  cat/toy/cases/job/job.params.json");
    assert_eq!(line(&out, "  samples = "), "  samples = 8  given  --param");
    let id = id_of(&out);
    let (_, other, _) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=16"]);
    assert_eq!(id_of(&other), id, "a required value is the submission's: not in the id");
    let (_, more, _) = t.aeiou("dry-run", &["--replicas", "4", "--param", "samples=8", "--seed", "3"]);
    assert_ne!(id_of(&more), id, "the seed is an identity option");
    // a default replaced is another workload; a locked value is final; a required one missing is refused
    let (_, k4, _) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8", "--param", "k=4"]);
    assert_ne!(id_of(&k4), id);
    assert!(line(&k4, "  k = ").ends_with("given  --param"));
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8", "--param", "b=4096"]);
    assert!(code == 1 && err.contains("--param b: locked by lock toy/job"), "{err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: samples"), "{err}");
    // the checks before anything else
    let (code, _, _) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8", "--expect-workload-id", &id]);
    assert_eq!(code, 0);
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8", "--expect-workload-id", &"0".repeat(64)]);
    assert!(code == 1 && err.contains(&format!("workload id {id} does not match the expected")), "{err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8", "--expect-case-sha", &"0".repeat(64)]);
    assert!(code == 1 && err.contains("its file SHA-256 is"), "{err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--expect-case-sha", "xyz"]);
    assert!(code == 2 && err.contains("--expect-case-sha xyz: not a SHA-256"), "{err}");
    // the abstract the lock pins, and no other
    std::fs::write(t.workloads.join("cat/toy/t.ast.json"), toy().replace("\"seed\":1", "\"seed\":2")).unwrap();
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "samples=8"]);
    assert!(code == 1 && err.contains("pins cat/toy/t.ast.json at") && err.contains("the abstract changed since the lock was made"), "{err}");
}

#[test]
fn a_lock_is_found_by_its_name_and_one_run_of_several_is_named() {
    let t = tree(json!({"k": {"default": 1}}), json!({}));
    let w = t.workloads.display().to_string();
    for name in ["toy/job", "job"] {
        let (code, out, err) = aeiou(&["dry-run", "--case", name, "--workloads", &w, "--replicas", "1"]);
        assert_eq!(code, 0, "{name}: {err}");
        assert!(line(&out, "case ").starts_with("case toy/job  run t"));
    }
    let (code, _, err) = aeiou(&["dry-run", "--case", "nope", "--workloads", &w, "--replicas", "1"]);
    assert!(code == 2 && err.contains("--case nope: no lock of that name under"), "{err}");
    // a second mechanism with a case of the same name: the short name matches both
    let other = t.workloads.join("cat/other/cases/job");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("case.lock.json"), std::fs::read_to_string(&t.lock).unwrap().replace("toy/job", "other/job")).unwrap();
    let (code, _, err) = aeiou(&["dry-run", "--case", "job", "--workloads", &w, "--replicas", "1"]);
    assert!(code == 2 && err.contains("--case job: 2 locks match (other/job at") && err.contains("name it as mechanism/case"), "{err}");
    // the options of a lock without a lock; a lock and an abstract
    let (code, _, err) = aeiou(&["dry-run", "--case-run", "t", "--replicas", "1", t.workloads.join("cat/toy/t.ast.json").to_str().unwrap()]);
    assert!(code == 2 && err.contains("--case-run: options of a use case's lock, and no --case or --case-file names one"), "{err}");
    let (code, _, _) = aeiou(&["dry-run", "--case", "toy/job", t.workloads.join("cat/toy/t.ast.json").to_str().unwrap(), "--replicas", "1"]);
    assert_eq!(code, 2);
    // --case-run: for a lock of several runs only
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--case-run", "t"]);
    assert!(code == 2 && err.contains("--case-run t: lock toy/job has one run (t)"), "{err}");
    let mut two: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    let mut second = two["runs"][0].clone();
    second["name"] = json!("u");
    two["runs"].as_array_mut().unwrap().push(second);
    std::fs::write(&t.lock, two.to_string()).unwrap();
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert!(code == 2 && err.contains("lock toy/job has 2 runs (t, u): name one with --case-run"), "{err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--case-run", "v"]);
    assert!(code == 2 && err.contains("--case-run v: lock toy/job has no run of that name (t, u)"), "{err}");
}

#[test]
fn a_lock_sets_and_locks_the_identity_options() {
    let t = tree(json!({"k": {"default": 2}}), json!({"run": {"seed": {"default": 7}, "posix": {"locked": "sync"}}}));
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("seed 7  replicas 1"), "the lock's seed where none is given: {out}");
    let (_, s3, _) = t.aeiou("dry-run", &["--replicas", "1", "--seed", "3"]);
    assert!(s3.contains("seed 3  replicas 1"), "a default the command line replaces");
    let r = t.root.display().to_string();
    let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--posix", "io_uring"]);
    assert!(code == 2 && err.contains("--posix io_uring: the lock toy/job locks posix at sync"), "{err}");
    // the rules' freeze: every identity option at the lock's value, else its default
    let t = tree(json!({"k": {"default": 2}}), json!({"freeze": {"identity_options": "locked"}, "run": {"seed": {"locked": 7}}}));
    let r = t.root.display().to_string();
    for (flag, v, want) in [("--seed", "3", "--seed 3: the lock toy/job locks seed at 7"), ("--time-scale", "2", "--time-scale 2: the lock toy/job locks time_scale at 1 (its rules freeze every identity option at its default)"), ("--rank-rotate", "1", "locks rank_rotate at 0"), ("--stale-window", "5", "--stale-window 5: the lock toy/job locks stale_window at 60 (its rules freeze every identity option at its default)")] {
        let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, flag, v]);
        assert!(code == 2 && err.contains(want), "{flag}: {err}");
    }
    let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--posix", "io_uring"]);
    assert!(code == 2 && err.contains("--posix io_uring: the lock toy/job freezes every identity option, posix at the abstract's sync"), "{err}");
}

/// The options block and the report's `layers` say an identity option's value is the lock's
/// when it is, and the command line's when typed, the default's value included (RC2 review, C14).
#[test]
fn a_locks_identity_options_are_shown_as_its_own() {
    let t = tree(json!({"k": {"default": 2}}), json!({"run": {"seed": {"default": 7}, "time_scale": {"default": 0}, "posix": {"locked": "sync"}}}));
    std::fs::create_dir_all(&t.root).unwrap();
    let r = t.root.display().to_string();
    let (code, out, err) = t.aeiou("datagen", &["--root", &r]);
    assert_eq!(code, 0, "{err}");
    let source = |out: &str, name: &str| line(out, &format!("  {name} = ")).rsplit_once("  [").unwrap().1.trim_end_matches(']').to_string();
    assert_eq!(source(&out, "seed"), "case toy/job");
    let res = crate::common::results("cases", "sources");
    let (code, out, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    for (name, want) in [("seed", "case toy/job"), ("posix", "case toy/job"), ("time-scale", "case toy/job"), ("cache", "default"), ("write-compress", "default"), ("replicas", "cli")] {
        assert_eq!(source(&out, name), want, "{name}: {out}");
    }
    assert!(line(&out, "  time-scale = ").starts_with("  time-scale = 0 ") && line(&out, "  seed = ").starts_with("  seed = 7 "), "{out}");
    let report: Value = serde_json::from_str(&std::fs::read_to_string(res.run().join("report.json")).unwrap()).unwrap();
    assert_eq!(report["layers"]["options"]["seed"], json!({"value": 7, "source": "case toy/job"}));
    let (_, out, _) = t.aeiou("dry-run", &["--replicas", "1", "--seed", "0"]);
    assert_eq!((source(&out, "seed").as_str(), out.contains("seed 0  replicas 1")), ("cli", true), "{out}");
}

/// An identity option a lock marks required is asked for by its flag, all at once, and is not
/// in the workload id, as a required parameter is (RC2 review, C3).
#[test]
fn an_identity_option_a_lock_requires_is_asked_for() {
    let t = tree(json!({"k": {"default": 2}}), json!({"run": {"seed": {"required": true}, "time_scale": {"required": true}, "posix": {"required": true}}}));
    std::fs::create_dir_all(&t.root).unwrap();
    let r = t.root.display().to_string();
    let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r]);
    assert_eq!(code, 2, "{err}");
    for flag in ["--seed <SEED>", "--time-scale <TIME_SCALE>", "--posix <POSIX>"] {
        assert!(err.lines().any(|l| l.trim_start().starts_with(flag) && l.contains("an identity option the lock toy/job requires of the submission")), "{flag}: {err}");
    }
    for (sub, args) in [("dry-run", ["--replicas", "1"]), ("datagen", ["--root", &r])] {
        let (code, _, err) = t.aeiou(sub, &args);
        assert!(code == 2 && err.contains("--seed <SEED>") && !err.contains("--time-scale"), "{sub}: {err}");
    }
    let (code, _, err) = t.aeiou("datagen", &["--root", &r, "--seed", "3"]);
    assert_eq!(code, 0, "{err}");
    let (code, a, err) = t.aeiou("dry-run", &["--replicas", "1", "--seed", "3"]);
    assert_eq!(code, 0, "{err}");
    let (_, b, _) = t.aeiou("dry-run", &["--replicas", "1", "--seed", "0"]);
    let (code, ran, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--seed", "3", "--time-scale", "0", "--posix", "io_uring"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!((id_of(&a), id_of(&a)), (id_of(&b), id_of(&ran)));
}

/// Rules that freeze the identity options lock those the lock gives and those it does not name; one
/// it leaves `required` is the submission's to give, whatever it gives (RC4: `--seed 7` was refused
/// as locked at 0, the default).
#[test]
fn a_required_identity_option_is_not_frozen_at_its_default() {
    let t = tree(json!({"k": {"default": 2}}), json!({"freeze": {"identity_options": "locked"},
        "run": {"seed": {"required": true}, "time_scale": {"required": true}, "write_compress": {"locked": 1}}}));
    let r = t.root.display().to_string();
    let (code, _, err) = t.aeiou("datagen", &["--root", &r, "--seed", "7"]);
    assert_eq!(code, 0, "{err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--seed", "7"]);
    assert_eq!(code, 0, "{err}");
    let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--seed", "7", "--time-scale", "0"]);
    assert_eq!(code, 0, "{err}");
    let (code, _, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--seed", "7", "--time-scale", "0", "--rank-rotate", "1"]);
    assert!(code == 2 && err.contains("locks rank_rotate at 0 (its rules freeze every identity option at its default)"), "{err}");
}

/// The floor is of the values the shape was made at: a run whose command line changes one is told
/// that it has none (RC4: it was printed the committed values' floor as its own).
#[test]
fn a_run_of_other_values_has_no_floor() {
    let t = tree(json!({"k": {"default": 2}}), json!({}));
    let lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    let shape = json!({"runs": [{"ast_sha256": lock["runs"][0]["ast_sha256"], "replicas": 1, "seeds": [1], "groups": {"g": {"n": 5, "planned_ns": {"p99": 1.5e9}}}}]});
    std::fs::write(t.lock.with_file_name("shape.json"), shape.to_string()).unwrap();
    let r = t.root.display().to_string();
    assert_eq!(t.aeiou("datagen", &["--root", &r]).0, 0);
    let run = |tag: &str, more: &[&str]| {
        let res = crate::common::results("cases", tag);
        let p = res.prefix().display().to_string();
        let mut a = vec!["--replicas", "1", "--root", &r, "--results", &p];
        a.extend(more);
        let (code, out, err) = t.aeiou("run", &a);
        assert_eq!(code, 0, "{err}");
        (out, res.json()["floor"].clone())
    };
    let (_, f) = run("floor", &[]);
    assert_eq!(f["groups"]["g"]["n"], 5);
    // the same value spelled out is the same run
    assert_eq!(run("floor-same", &["--param", "k=2"]).1, f);
    let (out, f) = run("floor-other", &["--param", "k=3", "--param", "b=4096"]);
    assert_eq!(f, Value::Null);
    assert!(out.contains("floor: none: shape.json's is at the lock's values, and this run's k differs"), "{out}");
}

/// Two runs of one abstract would have one name, and `--case-run` could reach the first alone: the
/// lock is refused (RC4).
#[test]
fn a_lock_names_an_abstract_once() {
    let t = tree(json!({"k": {"default": 2}}), json!({}));
    let mut lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    let again = lock["runs"][0].clone();
    lock["runs"].as_array_mut().unwrap().push(again);
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--case-run", "t"]);
    assert!(code == 1 && err.contains("runs/1: a second run of `t`"), "{code} {err}");
}

/// Where a parameter's default is a float, an integer given for it is that float: `1` and `1.0`
/// are one value, and one workload id (RC4).
#[test]
fn an_integer_given_for_a_float_is_that_float() {
    let text = doc(json!({"b": {"default": 4}, "d": {"default": {"const": 1}}, "xs": {"default": [0.5, 1]}, "k": {"default": 2}, "x": {"default": 0.5}, "r": {"kind": "float"}}));
    let loaded = aeiou::load_str(&text).unwrap();
    let values = |given: &[(&str, &str)]| {
        let cfg = aeiou::eval::Config { replicas: 1, overrides: given.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), ..Default::default() };
        let p = aeiou::eval::Params::new(&loaded.ast, &cfg).unwrap();
        assert!(matches!(p.values["x"], aeiou::ast::PValue::Scalar(aeiou::ast::Literal::Float(_))));
        serde_json::to_string(&aeiou::payload::param_values(&loaded.doc, &cfg).unwrap()).unwrap()
    };
    let floats = values(&[("x", "1.0"), ("xs", "[0.5, 1.0]"), ("r", "2.0")]);
    assert_eq!(values(&[("x", "1"), ("xs", "[0.5, 1]"), ("r", "2")]), floats);
    assert_eq!(values(&[("x", "1"), ("r", "2")]), floats, "the array's default as written");
    assert_ne!(values(&[("x", "1.5"), ("r", "2")]), floats);
}

/// So is one inside a distribution, where the field takes a fraction (RC5: `weight: 1` and
/// `weight: 1.0` gave one plan two workload ids).
#[test]
fn a_distributions_numbers_are_one_however_they_are_written() {
    let loaded = aeiou::load_str(&doc(json!({"b": {"default": 4}, "d": {"default": {"const": 1}}}))).unwrap();
    let value = |d: &str| {
        let cfg = aeiou::eval::Config { replicas: 1, overrides: vec![("d".into(), d.into())], ..Default::default() };
        aeiou::eval::Params::new(&loaded.ast, &cfg).unwrap();
        aeiou::payload::param_values(&loaded.doc, &cfg).unwrap()["d"].to_string()
    };
    for (a, b, as_) in [
        (r#"{"hotset":{"fraction":1,"weight":1}}"#, r#"{"hotset":{"fraction":1.0,"weight":1.0}}"#, r#"{"hotset":{"fraction":1.0,"weight":1.0}}"#),
        (r#"{"zipf":{"s":2}}"#, r#"{"zipf":{"s":2.0}}"#, r#"{"zipf":{"s":2.0}}"#),
        (r#"{"empirical":{"values":[1,2],"weights":[1.0,3.0]}}"#, r#"{"empirical":{"values":[1,2],"weights":[1,3]}}"#, r#"{"empirical":{"values":[1,2],"weights":[1,3]}}"#),
        (r#"{"empirical":{"values":[1,2],"weights":[1,0.5]}}"#, r#"{"empirical":{"values":[1,2],"weights":[1.0,0.5]}}"#, r#"{"empirical":{"values":[1,2],"weights":[1.0,0.5]}}"#),
        (r#"{"mixture":[{"weight":1,"dist":{"lognormal":{"median":5,"sigma":1}}}]}"#, r#"{"mixture":[{"weight":1.0,"dist":{"lognormal":{"median":5,"sigma":1.0}}}]}"#,
         r#"{"mixture":[{"dist":{"lognormal":{"median":5,"sigma":1.0}},"weight":1.0}]}"#),
    ] {
        assert_eq!((value(a).as_str(), value(b).as_str()), (as_, as_));
    }
}

/// An array's default that holds a fraction is an array of floats, wherever the fraction stands
/// (RC4: its elements' kind was its first one's, so `run` and `datagen` refused `[1, 2.5]`, the
/// abstract's own, which `check` and `dry-run` had taken).
#[test]
fn an_array_default_with_a_fraction_is_of_floats() {
    let text = doc(json!({"b": {"default": 4}, "w": {"default": [1, 2.5]}}));
    let loaded = aeiou::load_str(&text).unwrap();
    let values = |w: Option<&str>| {
        let cfg = Config { replicas: 1, overrides: w.iter().map(|v| ("w".to_string(), v.to_string())).collect(), ..Default::default() };
        let p = Params::new(&loaded.ast, &cfg).map_err(|e| format!("{e:#}"))?;
        let aeiou::ast::PValue::Array(a) = &p.values["w"] else { panic!() };
        assert!(a.iter().all(|x| matches!(x, aeiou::ast::PValue::Scalar(aeiou::ast::Literal::Float(_)))), "{a:?}");
        Ok::<_, String>(aeiou::payload::param_values(&loaded.doc, &cfg).map_err(|e| format!("{e:#}"))?["w"].to_string())
    };
    assert_eq!(values(None).unwrap(), "[1.0,2.5]");
    assert_eq!(values(Some("[1, 2.5]")).unwrap(), "[1.0,2.5]");
    assert_eq!(values(Some("[1.5, 2]")).unwrap(), "[1.5,2.0]");
    // one of integers alone is of integers
    let ints = aeiou::load_str(&doc(json!({"b": {"default": 4}, "w": {"default": [1, 2]}}))).unwrap();
    let cfg = Config { replicas: 1, overrides: vec![("w".into(), "[1, 2.5]".into())], ..Default::default() };
    assert!(Params::new(&ints.ast, &cfg).err().unwrap().to_string().contains("w[1]: the default is an integer, the value 2.5 is not"));
}

/// A manifest that differs from the definition only in how an equal number is written is of the same
/// data (RC4: since an integer given for a float parameter is that float, a corpus made before with
/// `s=100` was refused, `100.0 vs 100`).
#[test]
fn a_manifest_s_numbers_are_compared_by_value() {
    use aeiou::payload::diff;
    let differs = |a: &str, b: &str| {
        let mut out = vec![];
        diff(&serde_json::from_str(a).unwrap(), &serde_json::from_str(b).unwrap(), "", &mut out);
        !out.is_empty()
    };
    for (a, b, want) in [
        (r#"{"x": [100, {"y": 0}]}"#, r#"{"x": [100.0, {"y": -0.0}]}"#, false),
        ("9007199254740992", "9007199254740992.0", false),
        // the float nearest an integer past 2^53 is another number
        ("9007199254740993", "9007199254740992.0", true),
        ("9223372036854775807", "9223372036854775808.0", true),
        ("18446744073709551615", "18446744073709551616.0", true),
        ("-9223372036854775808", "-9223372036854775808.0", false),
        ("100", "100.5", true),
        ("1", "true", true),
        ("1", "\"1\"", true),
    ] {
        assert_eq!((differs(a, b), differs(b, a)), (want, want), "{a} {b}");
    }

    let dir = tmpdir("by-value");
    let root = dir.join("root");
    let params = json!({"s": {"default": 90.5}, "n": {"default": 8}});
    let ds = json!({"d": {"layout": "whole", "access": "map", "pattern": "d/f{id:04}", "count": {"param": "n"}, "size": {"normal": {"mean": 5000, "sd": {"param": "s"}, "min": 1}}, "seed": 1}});
    let read = json!([{"let": {"name": "f", "value": {"file": {"dataset": "d", "id": 0}}}}, {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "f"}, "len": 100}}, {"close": {"file": {"ref": "f"}}}]);
    let object = |ns: &str| json!({"object": {"namespace": ns, "fields": {"i": {"actor": "id"}}}});
    let ns = |more: Value| {
        let mut o = json!({"pattern": "o/{i}", "fields": {"i": "int"}, "size": "as_written", "seed": 1});
        o.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!({"o": o})
    };
    let file = |name: &str, d: Value| {
        std::fs::write(dir.join(name), d.to_string()).unwrap();
        dir.join(name)
    };
    let reader = file("r.ast.json", json!({"ast": "0.36", "name": "r", "params": params, "datasets": ds, "actors": {"gpu": {"body": read}}}));
    let writes = file("w.ast.json", json!({"ast": "0.36", "name": "w", "params": params, "namespaces": ns(json!({})),
        "actors": {"gpu": {"body": [{"open": {"file": object("o"), "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": object("o"), "len": 10}}, {"close": {"file": object("o")}}]}}}));
    let same_run = file("s.ast.json", json!({"ast": "0.36", "name": "s", "params": params, "namespaces": ns(json!({"input": true, "same_run": true})),
        "actors": {"gpu": {"body": [{"open": {"file": object("o"), "flags": ["RDONLY"]}}, {"read": {"file": object("o"), "len": 10}}, {"close": {"file": object("o")}}]}}}));
    let aeiou = |args: &[&str]| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let ok = |args: &[&str]| {
        let (ok, out, err) = aeiou(args);
        assert!(ok, "{args:?}: {err}");
        out
    };
    let (r, w, s, at) = (reader.to_str().unwrap(), writes.to_str().unwrap(), same_run.to_str().unwrap(), root.to_str().unwrap());
    // what the runner wrote before the two were one
    let earlier = |manifest: &str| {
        let p = root.join(manifest);
        let t = std::fs::read_to_string(&p).unwrap();
        assert!(t.contains("100.0"), "{t}");
        std::fs::write(&p, t.replace("100.0", "100")).unwrap();
    };
    let run = |ast: &str, more: &[&str]| aeiou(&[&["run", ast, "--root", at, "--replicas", "1", "--no-drop-caches", "--param", "s=100"], more].concat());
    ok(&["datagen", r, "--root", at, "--param", "s=100"]);
    earlier("d/.aeiou-dataset.json");
    let (good, _, err) = run(r, &[]);
    assert!(good, "{err}");
    let (good, _, err) = run(r, &["--param", "n=4", "--subset"]);
    assert!(good, "{err}");
    let (_, _, err) = run(r, &["--param", "n=4"]);
    assert!(err.contains("only the count differs, and it is smaller") && !err.contains("size.normal.sd"), "{err}");
    let (good, _, err) = aeiou(&["datagen", r, "--root", at, "--param", "s=100"]);
    assert!(!good && err.contains("it holds this dataset, complete"), "{err}");
    let d = root.join("d");
    for (op, n) in [("--grow", "12"), ("--shrink", "6")] {
        ok(&["datagen", op, n, d.to_str().unwrap()]);
        let (good, _, err) = run(r, &["--param", &format!("n={n}")]);
        assert!(good, "{op}: {err}");
    }
    // another value is another dataset
    let o = aeiou(&["run", r, "--root", at, "--replicas", "1", "--no-drop-caches", "--param", "n=6", "--param", "s=100.5"]);
    assert!(!o.0 && o.2.contains("size.normal.sd: 100.5 vs 100"), "{}", o.2);

    let (good, _, err) = run(w, &[]);
    assert!(good, "{err}");
    earlier("o/.aeiou-namespace.json");
    let (good, _, err) = run(s, &[]);
    assert!(good, "{err}");
}

/// A dry run's workload id is the run's, whatever kind of number the lock spells an identity
/// option in, and what the run refuses of a lock's option the dry run refuses (RC2 review, C2).
#[test]
fn a_dry_run_and_its_run_have_one_workload_id() {
    let run_id = |run: Value| -> (String, String) {
        let t = tree(json!({"k": {"default": 2}}), json!({"run": run}));
        std::fs::create_dir_all(&t.root).unwrap();
        let r = t.root.display().to_string();
        let (code, _, err) = t.aeiou("datagen", &["--root", &r]);
        assert_eq!(code, 0, "{err}");
        let (code, dry, err) = t.aeiou("dry-run", &["--replicas", "1"]);
        assert_eq!(code, 0, "{run}: {err}");
        let (code, out, err) = t.aeiou("run", &["--replicas", "1", "--root", &r, "--expect-workload-id", &id_of(&dry)]);
        assert_eq!(code, 0, "{run}: {err}");
        (id_of(&dry), id_of(&out))
    };
    let none = run_id(json!({}));
    assert_eq!(none.0, none.1);
    // (values, whether they are the defaults, spelled out)
    for (run, default) in [
        (json!({"time_scale": {"locked": 1}}), true),
        (json!({"time_scale": {"locked": 1.0}, "write_compress": {"default": 1}, "rank_rotate": {"default": 0}, "posix": {"locked": "sync"}}), true),
        (json!({"time_scale": {"locked": 0}}), false),
        (json!({"time_scale": {"locked": 0.5}, "seed": {"default": 7}}), false),
    ] {
        let (dry, ran) = run_id(run.clone());
        assert_eq!(dry, ran, "{run}");
        assert_eq!(dry == none.0, default, "{run}");
    }
    for (run, want) in [
        (json!({"posix": {"locked": "bogus"}}), "--posix bogus: not one of"),
        (json!({"write_compress": {"locked": 0}}), "--write-compress 0: the compression ratio is at least 1"),
        (json!({"time_scale": {"locked": -1}}), "--time-scale -1: a factor of 0 or more"),
        (json!({"write_compress": {"locked": 2.5}}), "lock toy/job: run.write_compress"),
    ] {
        let t = tree(json!({"k": {"default": 2}}), json!({"run": run}));
        let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
        assert!(code != 0 && err.contains(want), "{run}: {code} {err}");
    }
}

/// `--ranks` adds the most a host runs and reads: a template's instances are split by its own
/// count, not by the replicas, and a host's are every template's (RC2 review, C6: 4 replicas of 8
/// GPUs on 2 hosts were "2 actors").
#[test]
fn a_dry_runs_bytes_per_host_are_a_hosts() {
    let dir = tmpdir("per-host");
    let mut d: Value = serde_json::from_str(&doc(json!({"b": {"default": 4096}, "tp": {"default": 1, "cli": false}}))).unwrap();
    let body: Value = serde_json::from_str(&d["actors"]["gpu"]["body"].to_string().replace("\"f\"", "\"h\"")).unwrap();
    let shape = dir.join("tp.params.json");
    std::fs::write(&shape, r#"{"params_version": 2, "abstract": "t", "params": {"tp": {"default": 8}}}"#).unwrap();
    d["actors"]["gpu"]["count"] = json!({"param": "gpus"});
    // three more beside them: two on the first host
    d["actors"]["aux"] = json!({"count": 3, "body": body});
    let p = dir.join("a.ast.json");
    std::fs::write(&p, d.to_string()).unwrap();
    for (ranks, want) in [("2", "per host: up to 18 actors, up to 144.00 KiB read"), ("1", "per host: up to 35 actors, up to 280.00 KiB read"), ("40", "per host: up to 2 actors, up to 16.00 KiB read")] {
        let (code, out, err) = aeiou(&["dry-run", p.to_str().unwrap(), "--replicas", "4", "--params-file", shape.to_str().unwrap(), "--ranks", ranks]);
        assert_eq!(code, 0, "{err}");
        assert!(line(&out, "per host: ").starts_with(want), "{ranks}: {}", line(&out, "per host: "));
    }
}

/// The expected workload id is judged before the walk, which here would fail (RC2 review, C15).
#[test]
fn an_unexpected_workload_id_is_refused_before_the_walk() {
    let t = tree(json!({"k": {"default": 2}, "b": {"default": 0}}), json!({}));
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert!(code == 1 && !err.contains("workload id"), "the walk of requests of 0 bytes fails: {err}");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--expect-workload-id", &"0".repeat(64)]);
    assert!(code == 1 && err.contains("does not match the expected"), "{err}");
}

#[test]
fn a_locks_constraints_are_judged_when_their_names_are_known() {
    // the AST form aeiou-params lock writes; the runner reads the expression only
    let constraints = json!([
        {"text": "fact.min_samples_per_replica >= 2", "expr": {"ge": [{"fact": "min_samples_per_replica"}, 2]}, "names": ["fact.min_samples_per_replica"], "doc": "a floor per replica"},
        {"text": "fact.dataset_bytes <= 10 * fact.sum_host_mem", "expr": {"le": [{"fact": "dataset_bytes"}, {"mul": [10, {"fact": "sum_host_mem"}]}]}, "names": ["fact.dataset_bytes", "fact.sum_host_mem"]},
        {"text": "result.busy_fraction > 2", "expr": {"gt": [{"result": "busy_fraction"}, 2]}, "names": ["result.busy_fraction"]}]);
    let t = tree(json!({"k": {"default": 3}, "samples": {"default": 4}}), json!({"constraints": constraints}));
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "2"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "constraint at resolve"), "constraint at resolve: pass fact.min_samples_per_replica >= 2  [a floor per replica]  (fact.min_samples_per_replica = 2)");
    assert_eq!(line(&out, "constraint checked at the gate"), "constraint checked at the gate: fact.dataset_bytes <= 10 * fact.sum_host_mem");
    assert!(out.contains("constraint checked at after the run: result.busy_fraction > 2"), "{out}");
    // one that fails at resolve: an invalid run, refused before anything
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "4"]);
    assert!(code == 1 && err.contains("constraint(s) not met at resolve, an invalid run, refused before any I/O: fact.min_samples_per_replica >= 2"), "{err}");
    // the run: the gate passes on this host's memory, the run completes, the result does not pass
    let r = t.root.display().to_string();
    let (code, _, err) = t.aeiou("datagen", &["--root", &r]);
    assert_eq!(code, 0, "{err}");
    let res = crate::common::results("cases", "r3");
    let (code, out, err) = t.aeiou("run", &["--replicas", "2", "--root", &r, "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 3, "{out}\n{err}");
    assert!(line(&out, "constraint at the gate").starts_with("constraint at the gate: pass fact.dataset_bytes <= 10 * fact.sum_host_mem  (fact.dataset_bytes = 32768, fact.sum_host_mem = "), "{out}");
    assert!(line(&out, "constraint at after the run").starts_with("constraint at after the run: FAIL result.busy_fraction > 2  (result.busy_fraction = "), "{out}");
    assert!(err.contains("did not pass: result.busy_fraction > 2"), "{err}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
    assert_eq!(doc["verdict"]["error"], Value::Null, "a valid run that did not pass: no error");
    let verdicts = doc["constraints"].as_array().unwrap();
    assert_eq!(verdicts.iter().map(|v| (v["when"].as_str().unwrap(), v["passed"].as_bool().unwrap())).collect::<Vec<_>>(), [("resolve", true), ("the gate", true), ("after the run", false)]);
    // the step times (DESIGN_REVIEW §3.78 point 15): 2 GPUs × 3 steps of compute, 2 × 2 delays
    // (an instance's last step has none), the slowest first, each with its instance and step
    let steps = &doc["result"]["steps"];
    assert_eq!((steps["compute"]["count"].as_u64(), steps["delay"]["count"].as_u64()), (Some(6), Some(4)), "{steps}");
    assert!(steps["compute"]["p50_ns"].as_u64().unwrap() >= 500_000, "1 ms of compute slept, a bucket's lower bound: {steps}");
    let slow = steps["slowest_delays"].as_array().unwrap();
    assert_eq!(slow.len(), 4);
    assert!(slow.windows(2).all(|w| w[0]["delay_ns"].as_u64() >= w[1]["delay_ns"].as_u64()));
    assert!(slow.iter().all(|d| d["template"] == "gpu" && d["step"].as_u64().unwrap() < 2 && d["instance"].as_u64().unwrap() < 2));
    assert!(out.contains("step compute (6 steps): p50 ") && out.contains("  slowest delays: "), "{out}");
    assert_eq!(doc["case"]["name"], "toy/job");
    assert_eq!(doc["case"]["lock"]["name"], "toy/job", "the lock embedded");
    assert_eq!(doc["case"]["params"]["k"], json!({"value": 3, "state": "default", "source": "cat/toy/cases/job/job.params.json"}));
    // a gate constraint that fails: refused before any I/O, nothing read
    let mut lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    lock["constraints"] = json!([{"text": "fact.sum_host_mem >= 1000000000000000000", "expr": {"ge": [{"fact": "sum_host_mem"}, 1_000_000_000_000_000_000i64]}, "names": ["fact.sum_host_mem"]}]);
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (code, out, err) = t.aeiou("run", &["--replicas", "2", "--root", &r]);
    assert!(code == 1 && err.contains("constraint(s) not met at the gate, an invalid run, refused before any I/O: fact.sum_host_mem >= 1000000000000000000"), "{err}");
    assert!(!out.contains("\nfingerprint ") && !out.contains("start gate"), "no op was issued: {out}");
    // a name the runner does not define fails at resolve, never after a long run
    lock["constraints"] = json!([{"text": "result.min_gpu_busyness > 0.9", "expr": {"gt": [{"result": "min_gpu_busyness"}, 0.9]}, "names": ["result.min_gpu_busyness"]}]);
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "2"]);
    assert!(code == 1 && err.contains("constraint `result.min_gpu_busyness > 0.9`: `result.min_gpu_busyness` is not a name of the runner"), "{err}");
}

/// A case's own constraint over its parameters (brief item 85, E6, 2026-12-01: vLLM's startup
/// check, a case constraint judged at resolve): `param.NAME` is the declared parameter's number
/// in effect, known at resolve; one the abstract does not declare, one that is not a number, and
/// the run's scale (`fact.` names) are refused when the lock is read.
#[test]
fn a_cases_constraint_reads_its_parameters_at_resolve() {
    let constraints = json!([{"text": "param.k * 2 >= param.b div 1024", "expr": {"ge": [{"mul": [{"param": "k"}, 2]}, {"div": [{"param": "b"}, 1024]}]},
        "names": ["param.k", "param.b"], "doc": "a startup check"}]);
    let t = tree(json!({"k": {"default": 2}}), json!({"constraints": constraints}));
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(line(&out, "constraint at resolve"), "constraint at resolve: pass param.k * 2 >= param.b div 1024  [a startup check]  (param.b = 4096, param.k = 2)");
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1", "--param", "b=8192"]);
    assert!(code == 1 && err.contains("constraint(s) not met at resolve, an invalid run, refused before any I/O: param.k * 2 >= param.b div 1024"), "{err}");
    let mut lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    for (name, want) in [("nope", "constraint `param.nope >= 1`: the abstract declares no parameter `nope`"),
                         ("replicas", "constraint `param.replicas >= 1`: `param.replicas` is the run's scale, read as fact.replicas"),
                         ("gpus", "constraint `param.gpus >= 1`: `param.gpus` is the run's scale, read as fact.gpus")] {
        lock["constraints"] = json!([{"text": format!("param.{name} >= 1"), "expr": {"ge": [{"param": name}, 1]}, "names": [format!("param.{name}")]}]);
        std::fs::write(&t.lock, lock.to_string()).unwrap();
        let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
        assert!(code == 1 && err.contains(want), "{name}: {err}");
    }
}

#[test]
fn datagen_writes_the_corpus_of_a_locks_values() {
    let t = tree(json!({"k": {"default": 1}, "samples": {"locked": 6}}), json!({}));
    let r = t.root.display().to_string();
    let (code, out, err) = t.aeiou("datagen", &["--root", &r]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case toy/job  run t").contains(" sha256 "), "{out}");
    assert_eq!(std::fs::read_dir(t.root.join("d")).unwrap().filter(|e| !e.as_ref().unwrap().file_name().to_string_lossy().starts_with('.')).count(), 6);
    let (code, _, err) = t.aeiou("datagen", &["--root", &r, "--expect-workload-id", &"0".repeat(64)]);
    assert!(code == 2 && err.contains("--expect-workload-id: a run's check"), "{err}");
}

/// A gate constraint on several hosts: rank 0 judges every host's facts before the gate opens,
/// and every host is refused.
#[test]
fn a_gate_constraint_is_judged_by_rank_0_on_every_host_and_refuses_them_all() {
    let constraints = json!([{"text": "fact.hosts >= 3", "expr": {"ge": [{"fact": "hosts"}, 3]}, "names": ["fact.hosts"]}]);
    let t = tree(json!({"k": {"default": 2}}), json!({"constraints": constraints}));
    let r = t.root.display().to_string();
    let (code, _, err) = t.aeiou("datagen", &["--root", &r]);
    assert_eq!(code, 0, "{err}");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let spawn = |rank: &str| {
        let a = t.args("run", &["--replicas", "2", "--root", &r, "--ranks", "2", "--rank", rank, "--coordinator", &format!("127.0.0.1:{port}")]);
        Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&a).env_remove("AEIOU_CONFIG").stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap()
    };
    let c0 = spawn("0");
    std::thread::sleep(std::time::Duration::from_millis(100));
    let c1 = spawn("1");
    for c in [c0, c1] {
        let o = c.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{err}");
        assert!(err.contains("fact.hosts >= 3"), "{err}");
        assert!(!String::from_utf8_lossy(&o.stdout).contains("start gate:"), "the gate never opened");
    }
}

/// Bug A: a comparison of two integers is exact. A byte count passes 2^53 at 9 PB, where an
/// f64 no longer holds every integer, and a capacity constraint compares two such counts.
#[test]
fn a_constraint_compares_integers_as_integers() {
    use aeiou::case::{eval, Num};
    let e = |v: Value| eval(&v, &|_| None).map_err(|e| format!("{e:#}"));
    let big = 1i64 << 53;
    assert_eq!(e(json!({"eq": [big + 1, big]})), Ok(Num::I(0)));
    assert_eq!(e(json!({"ne": [big + 1, big]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"gt": [big + 1, big]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"ge": [big, big + 1]})), Ok(Num::I(0)));
    assert_eq!(e(json!({"lt": [big, big + 1]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"le": [big + 1, big]})), Ok(Num::I(0)));
    // an integer and a float compare as floats
    assert_eq!(e(json!({"lt": [1, 1.5]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"eq": [2, 2.0]})), Ok(Num::I(1)));
}

/// Bug B: a division by zero is refused, never an infinity or a NaN that passes or fails a
/// constraint silently, and the refusal says so.
#[test]
fn a_constraint_refuses_a_division_by_zero() {
    use aeiou::case::eval;
    for op in ["div", "mod"] {
        for (x, y) in [(json!(7), json!(0)), (json!(7.5), json!(0.0)), (json!(7), json!(0.0))] {
            let mut m = serde_json::Map::new();
            m.insert(op.into(), json!([x, y]));
            let err = eval(&Value::Object(m), &|_| None).map(|n| n.show()).map_err(|e| format!("{e:#}"));
            assert_eq!(err, Err(format!("`{op}` by zero")), "{op} {x} {y}");
        }
    }
}

/// Every operator of a constraint's expression, and what is not one.
#[test]
fn a_constraints_expression_takes_its_operators_and_refuses_others() {
    use aeiou::case::{eval, Num};
    let get = |n: &str| (n == "fact.x").then_some(Num::I(3));
    let e = |v: Value| eval(&v, &get).map_err(|e| format!("{e:#}"));
    assert_eq!(e(json!({"and": [1, {"not": 0}]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"and": [1, false]})), Ok(Num::I(0)));
    assert_eq!(e(json!({"or": [0, 0.5]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"or": [false, 0]})), Ok(Num::I(0)));
    assert_eq!(e(json!({"not": true})), Ok(Num::I(0)));
    assert_eq!(e(json!({"neg": {"fact": "x"}})), Ok(Num::I(-3)));
    assert_eq!(e(json!({"neg": 2.5})), Ok(Num::F(-2.5)));
    assert_eq!(e(json!({"div": [-7, 2]})), Ok(Num::I(-4)), "Euclidean, as the abstract's");
    assert_eq!(e(json!({"mod": [-7, 2]})), Ok(Num::I(1)));
    assert_eq!(e(json!({"div": [7.0, 2]})), Ok(Num::F(3.0)));
    assert_eq!(e(json!({"sub": [1, 0.5]})), Ok(Num::F(0.5)));
    assert_eq!(e(json!({"min": [{"fact": "x"}, 2]})), Ok(Num::I(2)));
    assert_eq!(e(json!({"max": [1.5, 2]})), Ok(Num::F(2.0)));
    assert_eq!(e(json!({"neg": i64::MIN})), Err(format!("`neg` of {}", i64::MIN)));
    assert_eq!(e(json!({"add": [i64::MAX, 1]})), Err(format!("`add` of {} and 1 is not an integer of 64 bits", i64::MAX)));
    assert_eq!(e(json!({"add": [1]})), Err("`add` takes 2 operands".into()));
    assert_eq!(e(json!({"pow": [1, 2]})), Err("`pow` is not an operator of a constraint".into()));
    assert_eq!(e(json!({"fact": "y"})), Err("`fact.y` is not known here".into()));
    assert_eq!(e(json!("x")), Err("\"x\": not an expression of a constraint".into()));
    assert_eq!(e(json!({"add": [1, 2], "sub": [1, 2]})), Err("{\"add\":[1,2],\"sub\":[1,2]}: not an expression of a constraint".into()));
}

/// Bug C: `--case NAME` names the locks it could not read, so a broken lock of that case is
/// reported as broken rather than as missing.
#[test]
fn a_lock_that_cannot_be_read_is_named_when_none_matches() {
    let t = tree(json!({"k": {"default": 1}}), json!({}));
    let w = t.workloads.display().to_string();
    std::fs::write(&t.lock, r#"{"lock_version": 9, "name": "toy/job"}"#).unwrap();
    let (code, _, err) = aeiou(&["dry-run", "--case", "job", "--workloads", &w, "--replicas", "1"]);
    assert!(code == 2 && err.contains("--case job: no lock of that name under"), "{err}");
    assert!(err.contains(&format!("1 lock could not be read:\n  lock {}: lock_version 9 (this runner reads 1)", t.lock.display())), "{err}");
}

/// What a lock file may hold, each refusal naming the lock.
/// Brief item 85, E3 (2026-12-01): every result prints the accelerator and the model's
/// architecture beside the GPU shape, from the lock's `attributes`, and the JSON report holds them.
#[test]
fn a_result_prints_the_locks_accelerator_and_architecture_beside_the_scale() {
    let t = tree(json!({"k": {"default": 2}}), json!({"attributes": {"accelerator": "h100", "model-architecture": "moe"}}));
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "seed ").contains("replicas 1  tp 1  pp 1  gpus 1  accelerator h100  model-architecture moe  params: "), "{out}");
    let id = id_of(&out);
    let plain = tree(json!({"k": {"default": 2}}), json!({}));
    let (code, out, err) = plain.aeiou("dry-run", &["--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "seed ").contains("gpus 1  params: "), "{out}");
    assert_eq!(id_of(&out), id, "an attribute is not a parameter: the workload id is unmoved");
    let (code, _, err) = t.aeiou("datagen", &["--replicas", "1", "--root", t.root.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    let res = crate::common::results("cases", "r4");
    let (code, out, err) = t.aeiou("run", &["--replicas", "1", "--root", t.root.to_str().unwrap(), "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "seed ").contains("gpus 1  accelerator h100  model-architecture moe  params: "), "{out}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(res.report()).unwrap()).unwrap();
    assert_eq!(doc["attributes"], json!({"accelerator": "h100", "model-architecture": "moe"}));
}

#[test]
fn a_lock_with_an_unknown_key_or_value_is_refused() {
    let t = tree(json!({"k": {"default": 1}}), json!({}));
    let good: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    let refused = |edit: &dyn Fn(&mut Value), text: Option<String>, want: &str| {
        let mut l = good.clone();
        edit(&mut l);
        std::fs::write(&t.lock, text.unwrap_or_else(|| l.to_string())).unwrap();
        let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
        assert!(code != 0 && err.contains(&format!("lock {}: {want}", t.lock.display())), "{want}: {err}");
    };
    refused(&|l| l["extra"] = json!(1), None, "unknown key `extra`");
    refused(&|l| l["runs"][0]["run"] = json!({"gpus": {"locked": 2}}), None, "runs/0/run: `gpus` is not an identity option (");
    refused(&|_| {}, Some(good.to_string().replace("\"default\":1", "\"default\":18446744073709551616")), "");
    refused(&|l| l["lock_version"] = json!(2), None, "lock_version 2 (this runner reads 1)");
    refused(&|l| l["attributes"] = json!({"accelerator": 1}), None, "attributes: `accelerator` is not a string");
    refused(&|l| l["attributes"] = json!(["h100"]), None, "attributes: not an object");
    // --workloads names a directory
    std::fs::write(&t.lock, good.to_string()).unwrap();
    let (code, _, err) = aeiou(&["dry-run", "--case-file", t.lock.to_str().unwrap(), "--replicas", "1", "--workloads", "/nonexistent/aeiou"]);
    assert!(code == 2 && err.contains("--workloads /nonexistent/aeiou: not a directory"), "{err}");
}

/// Without --workloads, aeiou's `workloads/` is the one beside its `bin/`, as a release lays
/// them out; none there is a usage error naming the option.
#[test]
fn a_lock_is_found_in_the_workloads_beside_the_executable() {
    let t = tree(json!({"k": {"default": 1}}), json!({}));
    let place = |dir: &std::path::Path| {
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        let exe = dir.join("bin/aeiou");
        if std::fs::hard_link(env!("CARGO_BIN_EXE_aeiou"), &exe).is_err() {
            std::fs::copy(env!("CARGO_BIN_EXE_aeiou"), &exe).unwrap();
        }
        exe
    };
    let exe = place(t.workloads.parent().unwrap());
    let run = |exe: &std::path::Path| {
        let o = Command::new(exe).args(["dry-run", "--case", "job", "--replicas", "1"]).env_remove("AEIOU_CONFIG").output().unwrap();
        (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let (code, out, err) = run(&exe);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").starts_with("case toy/job  run t"), "{out}");
    let lone = tmpdir("lone");
    let exe = place(&lone);
    let (code, _, err) = run(&exe);
    assert!(code == 2 && err.contains(&format!("aeiou's workloads/ is not beside {}", exe.display())) && err.contains("name it with --workloads DIR"), "{err}");
}

/// A lock's storage-reported entry keeps the abstract's rule: the number the storage gives is
/// the run's, and the workload id holds the rule, not the number.
#[test]
fn a_storage_reported_value_in_a_lock_is_the_storages() {
    let t = tree(json!({"k": {"default": 1}, "b": {"default": {"from": "st_blksize", "of": "d", "fallback": 4096}}}), json!({}));
    let text = toy().replace("\"b\":{\"default\":4096", "\"b\":{\"default\":{\"fallback\":4096,\"from\":\"st_blksize\",\"of\":\"d\"}");
    assert_ne!(text, toy());
    std::fs::write(t.workloads.join("cat/toy/t.ast.json"), &text).unwrap();
    let mut lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    lock["runs"][0]["ast_sha256"] = json!(aeiou::load_str(&text).unwrap().sha256);
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (code, a, err) = t.aeiou("dry-run", &["--replicas", "1", "--st-blksize", "d=8192"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&a, "  b = ").starts_with("  b = 8192 "), "{a}");
    let (_, b, _) = t.aeiou("dry-run", &["--replicas", "1", "--st-blksize", "d=65536"]);
    assert!(line(&b, "  b = ").starts_with("  b = 65536 "), "{b}");
    assert_eq!(id_of(&a), id_of(&b), "the rule is in the id, not the storage's number");
    let (_, c, _) = t.aeiou("dry-run", &["--replicas", "1", "--param", "b=8192"]);
    assert_ne!(id_of(&c), id_of(&a), "a number given in its place is another workload");
}

/// The workload id holds the lock's other runs by their entries, a required one included.
#[test]
fn the_workload_id_holds_the_locks_other_runs() {
    let t = tree(json!({"k": {"default": 1}}), json!({}));
    let mut lock: Value = serde_json::from_str(&std::fs::read_to_string(&t.lock).unwrap()).unwrap();
    let mut second = lock["runs"][0].clone();
    second["name"] = json!("u");
    second["params"] = json!({"k": {"required": true}});
    lock["runs"].as_array_mut().unwrap().push(second);
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (code, out, err) = t.aeiou("dry-run", &["--replicas", "1", "--case-run", "t"]);
    assert_eq!(code, 0, "{err}");
    lock["runs"][1]["params"] = json!({"k": {"default": 2}});
    std::fs::write(&t.lock, lock.to_string()).unwrap();
    let (_, other, _) = t.aeiou("dry-run", &["--replicas", "1", "--case-run", "t"]);
    assert_ne!(id_of(&other), id_of(&out), "another run of the lock changed: another workload");
}

/// The Unet3D job is a use case per accelerator (item 39, DESIGN_REVIEW §3.81): one job fragment
/// and an accelerator's batch and step time. The step time is compute, which the fingerprint does
/// not cover, so A100, H100, and B200 issue the same ops and are three workloads by their ids; the
/// abstract alone, whose job and GPU values are required, is refused.
#[test]
fn the_unet3d_use_cases_differ_by_accelerator_in_compute_alone() {
    let w = crate::common::workloads().display().to_string();
    let mut ids = Vec::new();
    for (acc, step) in [("a100", "step_time = 636000000"), ("h100", "step_time = 323000000"), ("b200", "step_time = 162000000")] {
        let case = format!("unet3d-{acc}");
        let (code, out, err) = aeiou(&["dry-run", "--case", &case, "--workloads", &w, "--replicas", "2", "--seed", "1", "--param", "steps=5"]);
        assert_eq!(code, 0, "{case}: {err}");
        assert!(line(&out, "case ").starts_with(&format!("case npy-per-sample/{case}  run npy_per_sample")), "{out}");
        assert_eq!(line(&out, "fingerprint "), "fingerprint 958ae6fd74afc74b", "{case}");
        assert!(line(&out, "  ops ").starts_with("  ops 51143 "), "{case}: {out}");
        assert!(out.contains(step), "{case}: {out}");
        ids.push(id_of(&out));
    }
    ids.dedup();
    assert_eq!(ids.len(), 3, "another accelerator is another workload: {ids:?}");
    let ast = crate::common::workload_ast("npy_per_sample.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &ast, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: batch, prefetch, sample_mean, sample_sd, samples, step_time, steps, workers"), "{err}");
}

/// The untraced containers' cases (item 33, part 5b; DESIGN_REVIEW §3.78 points 1 and 4): each
/// lock runs exactly what its abstract's defaults ran until 2026-10-22 (the fingerprints taken at
/// cb978da, 2 GPUs, seed 1, 8 steps), and the abstract alone is refused, naming every value it
/// now requires.
#[test]
fn the_untraced_containers_cases_are_the_runs_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    let stream = "batch, cycle, decode, prefetch, sample_median, samples, samples_per_file, step_time, steps";
    for (case, ast, fingerprint, ops, required) in [
        ("rgb256-rows", "hdf5_map", "32456fa46e566c10", 6144, "batch, prefetch, samples, samples_per_file, step_time, steps, workers"),
        ("imagenet-rows", "parquet_stream", "627b8aaa7cdc75ae", 56, stream),
        ("imagenet-records", "tfrecord_stream", "aa31f120e5b4cd9c", 1941, stream),
    ] {
        let (code, out, err) = aeiou(&["dry-run", "--case", case, "--workloads", &w, "--replicas", "2", "--seed", "1", "--param", "steps=8"]);
        assert_eq!(code, 0, "{case}: {err}");
        assert!(line(&out, "case ").contains(&format!("/{case}  run {ast}")), "{out}");
        assert_eq!(line(&out, "fingerprint "), format!("fingerprint {fingerprint}"), "{case}");
        assert!(line(&out, "  ops ").starts_with(&format!("  ops {ops} ")), "{case}: {out}");
        let file = crate::common::workload_ast(&format!("{ast}.ast.json")).display().to_string();
        let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
        assert!(code == 1 && err.contains(&format!("required parameters with no value: {required}")), "{ast}: {err}");
    }
}

/// dcp_save's unsettled case (item 38; DESIGN_REVIEW §3.78 points 1 and 4): its lock runs exactly
/// what the abstract's defaults ran until 2026-10-23 (tests/golden.rs's fingerprint, 2 GPUs,
/// seed 1, 200 steps), the shard's `buf` the namespace's st_blksize, its fallback in a dry run;
/// the abstract alone is refused, naming every value it now requires.
#[test]
fn the_dcp_save_case_is_the_run_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    let (code, out, err) = aeiou(&["dry-run", "--case", "dcp-save/four-items", "--workloads", &w, "--replicas", "2", "--seed", "1", "--param", "steps=200"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").contains("/four-items  run dcp_save"), "{out}");
    assert_eq!(line(&out, "fingerprint "), "fingerprint 850e8c9019b3bda8");
    assert!(line(&out, "  ops ").starts_with("  ops 130 "), "{out}");
    assert_eq!(line(&out, "storage-reported"), "storage-reported: buf=1048576 (st_blksize of `ckpt`: the fallback, none reported)  xfer=1048576 (st_blksize of `ckpt`: the fallback, none reported)");
    let file = crate::common::workload_ast("dcp_save.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: ckpt_every, item_bytes, items, meta_bytes, step_time, steps"), "{err}");
}

/// dcp_load's unsettled case (item 38; DESIGN_REVIEW §3.78 points 1 and 4): its lock runs exactly
/// what the abstract's defaults ran until 2026-10-23 (tests/golden.rs's fingerprint, 2 GPUs,
/// seed 1), the step 100 dcp_save's four-items writes; the shard's `buf` and the `.metadata`'s
/// `meta_buf` are each its own input namespace's st_blksize, their fallbacks in a dry run; the
/// abstract alone is refused, naming every value it now requires.
#[test]
fn the_dcp_load_case_is_the_run_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    // the pair's names agree, so the case's name alone is ambiguous
    let (code, _, err) = aeiou(&["dry-run", "--case", "four-items", "--workloads", &w, "--replicas", "2"]);
    assert!(code == 2 && err.contains("--case four-items: 2 locks match (dcp-load/four-items at ") && err.contains("name it as mechanism/case"), "{err}");
    let (code, out2, err) = aeiou(&["dry-run", "--case", "dcp-load/four-items", "--workloads", &w, "--replicas", "2", "--seed", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out2, "case ").contains("/four-items  run dcp_load"), "{out2}");
    assert_eq!(line(&out2, "fingerprint "), "fingerprint 22990a88db4e6d4f");
    assert!(line(&out2, "  ops ").starts_with("  ops 368 "), "{out2}");
    assert_eq!(line(&out2, "storage-reported"), "storage-reported: buf=1048576 (st_blksize of `ckpt`: the fallback, none reported)  meta_buf=1048576 (st_blksize of `ckpt_meta`: the fallback, none reported)");
    let file = crate::common::workload_ast("dcp_load.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: item_bytes, item_off, items, meta_bytes, read_order, restore_step, shard_readers"), "{err}");
}

/// safetensors_load's unsettled case (item 38; DESIGN_REVIEW §3.78 points 1 and 4): its lock runs
/// the abstract's old defaults (tests/golden.rs's fingerprint, seed 1), the five-tensor stand-in at
/// tp 8, since contract 0.32 one replica of 8 GPUs where it was 2 GPUs of the group; the abstract alone is refused, naming every
/// value it now requires: the model's shards and tensor table (`tp` is reserved, given by a fragment).
#[test]
fn the_safetensors_case_is_the_run_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    let (code, out, err) = aeiou(&["dry-run", "--case", "five-tensors", "--workloads", &w, "--replicas", "1", "--seed", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").contains("/five-tensors  run safetensors_load"), "{out}");
    assert_eq!(line(&out, "fingerprint "), "fingerprint bdf90abfc4404713");
    assert!(line(&out, "  ops ").starts_with("  ops 98728 "), "{out}");
    let file = crate::common::workload_ast("safetensors_load.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: bytes, hdr_len, off, row_bytes, rows, shard, shard_bytes, shards, split"), "{err}");
}

/// diskann_build's job values (item 38; DESIGN_REVIEW §3.78): the traced example sift1m-13-shards
/// runs the op multiset it ran on the abstract with defaults (its sectors now derived from the
/// graph's degree, 200,001 either way); the abstract alone is refused, naming every value it now
/// requires: the base's shape, the build's configuration, the graphs it makes, and its compute.
/// The old defaults, a billion points, are no case: their metrics exceed the dry run's limit.
#[test]
fn the_diskann_build_case_is_the_run_its_trace_fitted() {
    let w = crate::common::workloads().display().to_string();
    let (code, out, err) = aeiou(&["dry-run", "--case", "sift1m-13-shards", "--workloads", &w, "--replicas", "1", "--seed", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").contains("/sift1m-13-shards  run diskann_build"), "{out}");
    assert_eq!(line(&out, "fingerprint "), "fingerprint 17a7cb1242f291bd");
    assert!(line(&out, "  ops ").starts_with("  ops 1293972 "), "{out}");
    let file = crate::common::workload_ast("diskann_build.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: build_time, degree, dim, index_bytes, n, partition_time, pq_code, pq_train, sample_rows, shard_index_bytes, shards"), "{err}");
}

/// diskann_search's job values (item 38; DESIGN_REVIEW §3.78): the traced examples sift1m-nocache
/// and sift1m-cache run the op multisets they ran before (the index now the build's `n`, `dim`,
/// and `degree`, its sectors derived, 200,001 either way); the abstract alone is refused, naming
/// every value it now requires: the index, the search's configuration, its load, and its CPU.
#[test]
fn the_diskann_search_cases_are_the_runs_their_traces_fitted() {
    // fingerprints drawn anew 2026-12-04, when contract 0.40 named the draws by their bindings (brief item 91)
    // sift1m-cache's again 2026-12-29: the last submit of its node cache's load, 5 reads, had been left out
    let w = crate::common::workloads().display().to_string();
    for (case, fp, ops) in [("sift1m-nocache", "1ba55b89b5338ee6", "109980"), ("sift1m-cache", "1772e2d52a5cd159", "115481")] {
        let (code, out, err) = aeiou(&["dry-run", "--case", case, "--workloads", &w, "--replicas", "1", "--seed", "1"]);
        assert_eq!(code, 0, "{err}");
        assert!(line(&out, "case ").contains(&format!("/{case}  run diskann_search")), "{out}");
        assert_eq!(line(&out, "fingerprint "), format!("fingerprint {fp}"), "{case}");
        assert!(line(&out, "  ops ").starts_with(&format!("  ops {ops} ")), "{out}");
    }
    let file = crate::common::workload_ast("diskann_search.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: beam, degree, dim, entry, hops, n, near, node_cache, pq_code, queries, rerank, threads"), "{err}");
}

/// faiss_ivf_ondisk's job values (item 38; DESIGN_REVIEW §3.78): the traced example
/// sift1m-ivf1024-pq32 runs the op multiset it ran before (its prefetch threads now derived,
/// min(prefetch_nthread, batch * nprobe), 32 either way); the abstract alone is refused, naming
/// every value it now requires: the index, the search's configuration, its load, and its CPU.
#[test]
fn the_faiss_case_is_the_run_its_trace_fitted() {
    let w = crate::common::workloads().display().to_string();
    let (code, out, err) = aeiou(&["dry-run", "--case", "sift1m-ivf1024-pq32", "--workloads", &w, "--replicas", "1", "--seed", "1"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").contains("/sift1m-ivf1024-pq32  run faiss_ivf_ondisk"), "{out}");
    assert_eq!(line(&out, "fingerprint "), "fingerprint 8a081d29b69dd411");
    assert!(line(&out, "  ops ").starts_with("  ops 2572 "), "{out}");
    let file = crate::common::workload_ast("faiss_ivf_ondisk.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: batch, calls, code_size, distance, index_bytes, index_reads, list_bytes, list_pop, lists, nprobe, threads"), "{err}");
}

/// faiss_ivf_ondisk's prefetch threads are derived (2026-10-23): min(prefetch_nthread, batch *
/// nprobe), so a slice probing fewer lists than FAISS's 32 threads starts one thread a list and
/// reads every list it probes (two reads each, the ids and the codes); a fixed 32 read none. A
/// remainder over the threads is dropped, as the abstract has always modeled it.
#[test]
fn faiss_prefetch_threads_are_derived_from_the_lists_a_slice_probes() {
    let file = crate::common::workload_ast("faiss_ivf_ondisk.ast.json").display().to_string();
    // every list is read, whether or not the threads divide them (48 on 32 threads read 32 until 2026-12-29)
    for (nprobe, batch, prefetch_nthread, reads) in [("16", "1", None, 16), ("64", "1", None, 64), ("16", "2", None, 32), ("16", "3", None, 48), ("64", "1", Some("8"), 64), ("12", "1", Some("8"), 12)] {
        let mut given = vec![format!("nprobe={nprobe}"), format!("batch={batch}"), "calls=3".to_string(), "threads=2".to_string()];
        if let Some(n) = prefetch_nthread {
            given.push(format!("prefetch_nthread={n}"));
        }
        let given: Vec<&str> = given.iter().map(String::as_str).collect();
        let mut args = vec!["dry-run".to_string(), file.clone(), "--replicas".into(), "1".into()];
        for g in &given {
            args.extend(["--param".to_string(), g.to_string()]);
        }
        args.extend(crate::common::faiss_args(&given));
        let (code, out, err) = aeiou(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(code, 0, "{err}");
        // the index file's 7 reads, then per call and slice two reads of each list prefetched
        assert!(out.contains(&format!(" read={} ", 7 + 3 * 2 * 2 * reads)), "nprobe {nprobe} batch {batch}: {out}");
    }
}

/// The LMCache shared store's unsettled case (item 38; DESIGN_REVIEW §3.78 points 1 and 4): its
/// lock runs exactly what its abstracts' defaults ran until 2026-10-23 (tests/golden.rs's
/// fingerprints, 1 GPU, seed 1, 2 slots, 50 requests after 50 warm), the writer and its reader as
/// the two runs of one case, whose `buf` is the namespace's st_blksize, its
/// fallback in a dry run; each abstract alone is refused, naming every value it now requires.
#[test]
fn the_lmcache_cases_are_the_runs_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    let small = ["--param", "concurrency=2", "--param", "warm=50", "--param", "requests=50"];
    let required = "chunk_bytes, concurrency, context, decode_per_token, keep, prefill_per_token, prefill_step, requests, retain, reuse, sys_pop, sys_prompts, sys_tokens, turn_in, turn_out, warm";
    // (lmcache-local-disk/chat-64-slots, 9f7017e7011639d5 and 1,590 ops, until its abstract was retired 2026-11-14, §3.99)
    for (ast, fingerprint, ops) in [("lmcache_shared_fs", "6cb0af3ccdfbee21", 3455), ("lmcache_shared_fs_reader", "6dcec02a03d1b7c0", 3101)] {
        let mut a = vec!["dry-run", "--case", "lmcache-shared-fs/chat-64-slots", "--workloads", &w, "--replicas", "1", "--seed", "1", "--case-run", ast];
        a.extend(small);
        let (code, out, err) = aeiou(&a);
        assert_eq!(code, 0, "{ast}: {err}");
        assert!(line(&out, "case ").contains(&format!("/chat-64-slots  run {ast}")), "{out}");
        assert_eq!(line(&out, "fingerprint "), format!("fingerprint {fingerprint}"), "{ast}");
        assert!(line(&out, "  ops ").starts_with(&format!("  ops {ops} ")), "{ast}: {out}");
        assert_eq!(line(&out, "storage-reported"), "storage-reported: buf=1048576 (st_blksize of `kv`: the fallback, none reported)");
        let file = crate::common::workload_ast(&format!("{ast}.ast.json")).display().to_string();
        let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
        assert!(code == 1 && err.contains(&format!("required parameters with no value: {required}")), "{ast}: {err}");
    }
}

/// file_per_sample's unsettled case (item 33, part 5c; DESIGN_REVIEW §3.78 points 1 and 4): its
/// lock runs exactly what the abstract's defaults ran until 2026-10-22 (the fingerprint taken at
/// 1663e7e, 2 GPUs, seed 1, 8 steps), and the abstract alone is refused, naming every value it
/// now requires.
#[test]
fn the_file_per_sample_case_is_the_run_the_old_defaults_made() {
    let w = crate::common::workloads().display().to_string();
    let (code, out, err) = aeiou(&["dry-run", "--case", "jpeg-50m", "--workloads", &w, "--replicas", "2", "--seed", "1", "--param", "steps=8"]);
    assert_eq!(code, 0, "{err}");
    assert!(line(&out, "case ").contains("/jpeg-50m  run file_per_sample"), "{out}");
    assert_eq!(line(&out, "fingerprint "), "fingerprint b7ed35ea7708d600");
    assert!(line(&out, "  ops ").starts_with("  ops 388716 "), "{out}");
    let file = crate::common::workload_ast("file_per_sample.ast.json").display().to_string();
    let (code, _, err) = aeiou(&["dry-run", &file, "--replicas", "1"]);
    assert!(code == 1 && err.contains("required parameters with no value: batch, prefetch, sample_median, samples, step_time, steps, workers"), "{err}");
}

/// RC3 review: a constraint's name that no run of the abstract can produce was found after the
/// whole run; `dry-run` and `run` refuse the lock, before the walk and before the root is touched.
#[test]
fn a_locks_constraint_over_a_name_the_abstract_cannot_give_is_refused_at_resolve() {
    let c = |name: &str| json!({"constraints": [{"text": format!("result.{name} <= 100"), "expr": {"le": [{"result": name}, 100]}, "names": [format!("result.{name}")]}]});
    for (name, why) in [("emit.nosuch", "the abstract emits no `nosuch` (its emits: none)"), ("phase.a-b.wall_s", "the abstract has no phase `a-b` (its phases: none)"), ("lag.p99_s", "the abstract has no timeline")] {
        let t = tree(json!({"k": {"default": 2}}), c(name));
        for (sub, more) in [("dry-run", vec![]), ("run", vec!["--root", "/nonexistent"])] {
            let (code, _, err) = t.aeiou(sub, &[&["--replicas", "1"], &more[..]].concat());
            assert!(code == 1 && err.contains(&format!("constraint `result.{name} <= 100`: ")) && err.contains(why), "{sub} {name}: {err}");
        }
    }
    let t = tree(json!({"k": {"default": 2}}), c("elapsed_s"));
    let (code, _, err) = t.aeiou("dry-run", &["--replicas", "1"]);
    assert_eq!(code, 0, "{err}");
}

/// RC3 review: a run whose storage reports another `st_blksize` than a dry run's fallback failed
/// at its end over the fingerprint, with no word of it. The message names the parameter and the
/// dry run's option, whose fingerprint is the run's.
#[test]
fn a_fingerprint_that_differs_by_what_the_storage_reported_says_so() {
    let dir = tmpdir("fp-blksize");
    let ast = dir.join("t.ast.json");
    std::fs::write(&ast, doc(json!({"b": {"default": {"from": "st_blksize", "of": "d", "fallback": 512}}}))).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    let (code, _, err) = aeiou(&["datagen", a, "--root", r]);
    assert_eq!(code, 0, "{err}");
    let print = |out: &str| line(out, "fingerprint").split_whitespace().nth(1).unwrap().to_string();
    let (_, dry, _) = aeiou(&["dry-run", a, "--replicas", "1"]);
    let run = |fp: &str, more: &[&str]| aeiou(&[&["run", a, "--replicas", "1", "--root", r, "--no-drop-caches", "--expect-fingerprint", fp], more].concat());
    let (code, _, err) = run(&print(&dry), &[]);
    let st = std::os::unix::fs::MetadataExt::blksize(&std::fs::metadata(root.join("d/f0000")).unwrap());
    let told = format!("this run's storage reported `b` = {st}, the st_blksize of `d`, where a dry run takes 512; for this run's fingerprint: aeiou dry-run --st-blksize d={st}");
    assert!(code == 1 && err.contains(&told), "{err}");
    let (_, dry, _) = aeiou(&["dry-run", a, "--replicas", "1", "--st-blksize", &format!("d={st}")]);
    let (code, _, err) = run(&print(&dry), &[]);
    assert_eq!(code, 0, "{err}");
    // one that has nothing to do with it does not blame it
    let (code, _, err) = run(&"0".repeat(16), &["--param", "b=1024"]);
    assert!(code == 1 && err.contains("does not match the expected") && !err.contains("storage reported"), "{err}");
}

/// RC5: a lock refused a value of the environment or the configuration file as if it had been typed,
/// and refused one the run passes over: a cluster's file could not serve a case it does not matter to.
#[test]
fn a_lock_judges_a_lower_layers_value_only_where_the_run_uses_it_and_names_the_layer() {
    let t = tree(json!({"k": {"default": 2}}), json!({"freeze": {"identity_options": "locked"}}));
    let r = t.root.display().to_string();
    assert_eq!(t.aeiou("datagen", &["--root", &r]).0, 0);
    let run = |env: (&str, &str), more: &[&str]| {
        let a = t.args("run", &[&["--replicas", "1", "--root", &r, "--no-drop-caches"], more].concat());
        let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(&a).env_remove("AEIOU_CONFIG").env(env.0, env.1).output().unwrap();
        (o.status.code().unwrap(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let own = run(("AEIOU_TIME_SCALE", "1"), &[]);
    assert_eq!(own.0, 0, "{}", own.2);
    // of no use to a reader with no timeline: passed over, the same workload
    for name in ["WRITE_COMPRESS", "STALE_WINDOW"] {
        let env = format!("AEIOU_{name}");
        let (code, out, err) = run((&env, "4"), &[]);
        assert!(code == 0 && out.contains(&format!("from env {env} is not used")), "{name}: {out}{err}");
        assert_eq!(id_of(&out), id_of(&own.1));
    }
    // of use: refused, and the layer named; typed, there is none to name
    let (code, _, err) = run(("AEIOU_TIME_SCALE", "0.5"), &[]);
    assert!(code == 2 && err.contains("--time-scale 0.5: the lock toy/job locks time_scale at 1 (its rules freeze every identity option at its default) (--time-scale from env AEIOU_TIME_SCALE)"), "{err}");
    let (code, _, err) = run(("AEIOU_THREADS", "1"), &["--time-scale", "0.5"]);
    assert!(code == 2 && err.contains("locks time_scale at 1") && !err.contains("from env"), "{err}");
}

/// RC5: `--rank-rotate 1` of one host, and `--rank-rotate 2` of two, gave the run another workload id.
/// (`--time-scale` of an abstract with no compute: `tests/options.rs`.)
#[test]
fn a_rotation_that_rotates_nothing_is_the_same_workload() {
    let t = tree(json!({"k": {"default": 2}}), json!({}));
    let r = t.root.display().to_string();
    assert_eq!(t.aeiou("datagen", &["--root", &r]).0, 0);
    let run = |more: &[&str]| {
        let (code, out, err) = t.aeiou("run", &[&["--replicas", "1", "--root", &r, "--no-drop-caches"], more].concat());
        assert_eq!(code, 0, "{more:?}: {err}");
        out
    };
    let own = id_of(&run(&[]));
    for k in ["1", "2", "-1"] {
        let out = run(&["--rank-rotate", k]);
        assert_eq!(id_of(&out), own, "{k}");
        assert!(out.contains(&format!("WARNING: --rank-rotate {k} changes nothing: one host has no other's range to run")), "{out}");
    }
    // a scale of compute there is stays another workload
    assert_ne!(id_of(&run(&["--time-scale", "0"])), own);
}

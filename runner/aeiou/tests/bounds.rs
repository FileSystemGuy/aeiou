//! What a document's own numbers may ask of the walk (RC4 review): a count or a width no walk could
//! hold is refused by name, at the check when the document shows it and in the walk when it is
//! computed, never a panic or an abort of the process.

use serde_json::{json, Value};
use std::process::{Command, Output};

fn doc(body: Value) -> Value {
    json!({"ast": "0.36", "name": "b", "params": {"n": {"default": 1}},
        "namespaces": {"o": {"pattern": "o/{a}", "fields": {"a": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"body": body}}})
}

/// `aeiou` under an address space of 6 GB, so that a walk that takes memory without end dies here.
fn aeiou(args: &[&str]) -> Output {
    Command::new("sh").args(["-c", "ulimit -v 6000000; exec \"$0\" \"$@\"", env!("CARGO_BIN_EXE_aeiou")]).args(args).env_remove("AEIOU_CONFIG").output().unwrap()
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// The walk of `d` by a dry run, with its flags.
fn dry(name: &str, d: &Value, args: &[&str]) -> Output {
    let t = crate::common::tmpdir("bounds", name);
    let f = t.join("b.ast.json");
    std::fs::write(&f, d.to_string()).unwrap();
    aeiou(&[&["dry-run", f.to_str().unwrap(), "--replicas", "1", "--threads", "1"], args].concat())
}

fn refused(name: &str, d: &Value, args: &[&str], want: &str) {
    let o = dry(name, d, args);
    assert!(o.status.code() == Some(1) && text(&o).contains(want), "{name}: wanted `{want}`, exit {:?}:\n{}", o.status, text(&o));
}

fn stat(a: Value) -> Value {
    json!({"stat": {"file": {"object": {"namespace": "o", "fields": {"a": a}}}}})
}

fn tl(caches: Value, resources: Value, body: Value) -> Value {
    json!([{"timeline": {"name": "tl", "caches": caches, "resources": resources, "body": body}}])
}

/// Each count as a literal, refused at the check, and as arithmetic the check does not read, by
/// the walk that computes it.
#[test]
fn a_count_no_walk_could_hold_is_refused_by_name() {
    let cache = json!([{"name": "t"}]);
    let cases: Vec<(&str, Box<dyn Fn(Value) -> Value>, &str)> = vec![
        ("array", Box::new(|n| json!([{"array": {"name": "x", "index": "i", "count": n, "value": 1}}])), "array `x`: count 4611686018427387904, past the 16777216 an array may have"),
        ("store", Box::new(|n| tl(json!([{"name": "t"}]), json!([]), json!([{"store": {"cache": "t", "keys": {"index": "k", "count": n, "key": {"index": "k"}}}}]))),
            "store: count 4611686018427387904, past the 16777216 a key range may have"),
        ("holds", Box::new(move |n| tl(cache.clone(), json!([]), json!([{"holds": {"cache": "t", "bind": "h", "keys": {"index": "k", "count": n, "key": {"index": "k"}}}}]))),
            "holds: count 4611686018427387904, past the 16777216 a key range may have"),
        ("cache", Box::new(|n| tl(json!([{"name": "t", "count": n}]), json!([]), json!([]))), "cache `t`: count 4611686018427387904, past the 1048576 a timeline may have"),
        ("resource", Box::new(|n| tl(json!([]), json!([{"name": "r", "capacity": 1, "count": n}]), json!([]))), "resource `r`: count 4611686018427387904, past the 1048576 a timeline may have"),
        ("parallel", Box::new(|n| tl(json!([]), json!([]), json!([{"parallel": {"index": "w", "width": n, "body": []}}]))), "parallel `w`: width 4611686018427387904, past the 1048576 lanes a timeline may start at once"),
    ];
    for (name, d, want) in &cases {
        refused(name, &doc(d(json!(1i64 << 62))), &[], &format!("invalid abstract:\n  b: actors/gpu/body/0/"));
        refused(name, &doc(d(json!(1i64 << 62))), &[], want);
        refused(name, &doc(d(json!({"param": "n"}))), &["--param", "n=4611686018427387904"], want);
        refused(name, &doc(d(json!({"mul": [{"param": "n"}, 1i64 << 62]}))), &[], &format!("actor `gpu` instance 0: actor gpu#0 at []: {want}"));
    }
}

#[test]
fn the_keys_of_a_sequence_no_walk_could_hash_are_refused() {
    let key = |n: i64, per: i64| doc(json!([stat(json!({"chunk_key": {"seq": {"shared": {"id": 1, "n": n}}, "chunk": 0, "per": per}}))]));
    refused("per", &key(4, 1 << 40), &[], "chunk_key: chunk 0 of a sequence of 0 whole chunks of 1099511627776");
    refused("many", &key(i64::MAX, 1), &[], "chunk_key: a sequence of 9223372036854775807 whole chunks of 1, past the 16777216 a walk may hash");
    refused("long", &key(i64::MAX, 1 << 40), &[], "chunk_key: a sequence of 8388607 whole chunks of 1099511627776, a chunk past the 16777216 blocks a walk may hash");
}

/// A file name is 255 bytes at most (`NAME_MAX`), so no field of one is wider.
#[test]
fn a_pattern_field_wider_than_a_name_is_refused() {
    for spec in ["a:256", "a:070000", "a:70000x", "a mod 7:070000x", "a:4294967296"] {
        let mut d = doc(json!([stat(json!(1))]));
        d["namespaces"]["o"]["pattern"] = json!(format!("o/{{{spec}}}"));
        let width = spec.split_once(':').unwrap().1.trim_start_matches('0').trim_end_matches('x');
        refused("width", &d, &[], &format!("width {width} in `{{{spec}}}`, past the 255 bytes of a file name"));
    }
    let mut d = doc(json!([stat(json!(1))]));
    d["namespaces"]["o"]["pattern"] = json!("o/{a:0255}");
    assert!(dry("width", &d, &[]).status.success());
}

/// An actor of more instances than memory could list is walked an instance at a time.
#[test]
fn a_dry_run_of_many_instances_takes_no_memory_for_the_ones_to_come() {
    let d = doc(json!([{"let": {"name": "x", "value": {"div": [1, {"sub": [{"actor": "id"}, 9]}]}}}]));
    let t = crate::common::tmpdir("bounds", "instances");
    let f = t.join("b.ast.json");
    std::fs::write(&f, d.to_string()).unwrap();
    let o = aeiou(&["dry-run", f.to_str().unwrap(), "--replicas", "4611686018427387904", "--threads", "1"]);
    assert!(o.status.code() == Some(1) && text(&o).contains("actor `gpu` instance 9: "), "{}", text(&o));
}

/// JSON writes one key many ways: `"cl\u006fck"` is `clock`. The rules a document's text gates
/// (V46, and the version each word needs) had passed one escaped.
#[test]
fn an_escaped_key_is_the_key_it_spells() {
    let cases = [
        ("clock", "0.41", json!([{"let": {"name": "c", "value": {"clock": {}}}}, stat(json!({"ref": "c"}))])),
        ("clock", "0.36", json!([{"let": {"name": "c", "value": {"clock": {}}}}])),
        ("hosts", "0.36", json!([stat(json!({"param": "hosts"}))])),
        ("host_ranks", "0.36", json!([stat(json!({"param": "host_ranks"}))])),
        ("permute", "0.36", json!([stat(json!({"permute": {"gen": "ior_lfsr", "n": 8, "seed": 1, "at": 0}}))])),
        ("name_matches", "0.36", json!([{"cond": {"if": {"name_matches": {"of": {"object": {"namespace": "o", "fields": {"a": 1}}}, "glob": "*"}}, "then": []}}])),
        ("table", "0.36", json!([stat(json!({"table": {"at": 1, "from": [0, 2], "values": [3, 4]}}))])),
    ];
    for (word, version, body) in cases {
        let mut d = doc(body);
        d["ast"] = json!(version);
        let plain = d.to_string();
        let (first, rest) = word.split_at(1);
        let escaped = plain.replace(&format!("\"{word}\""), &format!("\"\\u{:04x}{rest}\"", first.as_bytes()[0]));
        assert_ne!(plain, escaped);
        let says = |t: &str| aeiou::load_str(t).map(|_| ()).map_err(|e| format!("{e:#}"));
        let want = says(&plain);
        assert!(want.is_err(), "{word}");
        assert_eq!(says(&escaped), want, "{word}");
    }
}

/// A `repeat` or a count of `answered` keys below 0 is refused, as an array's and a key range's
/// are: it had walked none, silently. A repeat of 0 is no op.
#[test]
fn a_negative_repeat_is_refused_and_one_of_0_is_none() {
    let f = json!({"object": {"namespace": "o", "fields": {"a": 1}}});
    let rw = |op: &str, n: i64| {
        let mut io = json!({"file": f, "len": 4});
        io["repeat"] = json!({"add": [{"param": "n"}, n - 1]});
        let mut d = doc(json!([{"open": {"file": f, "flags": ["RDWR", "CREAT"]}}, {op: io}, {"close": {"file": f}}]));
        d["namespaces"]["o"]["size"] = json!(64);
        d
    };
    for op in ["read", "write"] {
        refused(op, &rw(op, -3), &[], &format!("{op}: repeat -3"));
        let o = dry(op, &rw(op, 0), &["--gpu", "0"]);
        assert!(o.status.success() && !text(&o).lines().any(|l| l.starts_with("gpu#0") && l.split_whitespace().nth(2) == Some(op)), "{}", text(&o));
    }
    let answered = |n: i64| doc(json!([{"timeline": {"name": "tl", "order": "run", "workers": [{"name": "w", "lanes": 1, "staging": 1}], "body": [
        {"group": {"name": "g", "measure": "g", "body": [{"answered": {"index": "q", "count": {"add": [{"param": "n"}, n - 1]}, "workers": "w", "bind": "got", "body": [
            {"stat": {"file": f, "expect": ["ENOENT"]}}]}}]}}]}}]));
    refused("answered", &answered(-2), &[], "answered: count -2");
    assert!(dry("answered", &answered(0), &[]).status.success(), "{}", text(&dry("answered", &answered(0), &[])));
}

/// `ceil_div` is `ceil(x / y)` over the whole range: it had refused -2^63, whose quotient fits.
#[test]
fn ceil_div_of_the_least_integer() {
    let ops = |x: i64, y: i64| dry("ceil", &doc(json!([stat(json!({"ceil_div": [{"sub": [x + 1, {"param": "n"}]}, y]}))])), &["--gpu", "0"]);
    for (x, y, want) in [(i64::MIN, 25, "-368934881474191032"), (i64::MIN, 1, "-9223372036854775808"), (i64::MIN, -25, "368934881474191033"),
                         (7, 2, "4"), (-7, 2, "-3"), (7, -2, "-3"), (-7, -2, "4"), (6, -2, "-3"), (0, 5, "0"), (i64::MAX - 1, 2, "4611686018427387903")] {
        let o = ops(x, y);
        assert!(text(&o).lines().any(|l| l.split_whitespace().nth(2) == Some("stat") && l.split_whitespace().any(|w| w.ends_with(&format!("o/{want}")))), "{x} / {y}, wanted {want}: {}", text(&o));
    }
    for (x, y) in [(i64::MIN, -1), (5, 0)] {
        assert!(text(&ops(x, y)).contains("ceil_div"), "{}", text(&ops(x, y)));
    }
}

fn projection(d: &Value) -> aeiou::project::Projection {
    let l = aeiou::load_str(&d.to_string()).unwrap_or_else(|e| panic!("{e:#}"));
    let cfg = aeiou::eval::Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let params = aeiou::eval::Params::new(&l.ast, &cfg).unwrap();
    let model = aeiou::eval::build_model(&l.ast, &cfg, &params).unwrap();
    aeiou::project::project(&model.datasets[0], 2).unwrap()
}

/// The projection of files of one size is a product, whatever the count (a walk of them all was
/// ten seconds for 3e8, under a line that said the ops were still walked), and the same as the
/// walk of the same sizes drawn: a mixture of the one constant.
#[test]
fn a_projection_of_one_size_is_a_product() {
    let one = |d: Value, size: Value| {
        let mut x = doc(json!([stat(json!(1))]));
        x["datasets"] = json!({"d": d});
        x["datasets"]["d"]["size"] = size;
        x["datasets"]["d"]["seed"] = json!(1);
        x
    };
    let of = |v: Value| json!({"mixture": [{"weight": 1, "dist": {"const": v}}]});
    let framing = json!({"class": "x", "framing": {"unit": 3, "file_header": 8, "file_header_per_sample": 2, "file_footer_per_unit": 5, "file_align": 64, "columns": [{"weight": 1, "row_header": 4}]}});
    for (shape, count) in [
        (json!({"pattern": "d/{id}", "layout": "whole", "access": "map"}), 1001),
        (json!({"pattern": "d/{id}/{k}", "layout": "chunked", "access": "map", "chunk": 100}), 57),
        (json!({"pattern": "d/{id}", "layout": "compound", "access": "stream", "samples_per_file": 10}), 103),
        (json!({"pattern": "d/{id}", "layout": "compound", "access": "stream", "samples_per_file": 10, "format": framing}), 103),
        (json!({"pattern": "d/{id}", "layout": "compound", "access": "stream", "samples_per_file": 10, "format": framing}), 7),
        (json!({"pattern": "a/v.bin", "layout": "array", "access": "indexed", "slot": 300}), 41),
        (json!({"pattern": "a/v.bin", "layout": "array", "access": "indexed", "slot": 200}), 41),
        (json!({"pattern": "d/{id}", "layout": "whole", "access": "map"}), 0),
    ] {
        let mut d = shape.clone();
        d["count"] = json!(count);
        assert_eq!(projection(&one(d.clone(), json!({"const": 257}))), projection(&one(d.clone(), of(json!(257)))), "{shape} {count}");
        d["count"] = json!(1i64 << 40);
        if d["layout"] != "array" {
            let t = std::time::Instant::now();
            let p = projection(&one(d, json!({"const": 257})));
            assert!(p.files >= (1 << 40) / 10 && t.elapsed().as_secs() < 5, "{p:?} in {:?}", t.elapsed());
        }
    }
}

/// A model's projections are summed once: a run states after it what a constraint read before.
#[test]
fn a_models_projections_are_summed_once() {
    let mut d = doc(json!([stat(json!(1))]));
    d["datasets"] = json!({"d": {"pattern": "d/{id}", "layout": "whole", "access": "map", "count": 9, "seed": 1, "size": {"uniform": {"lo": 1, "hi": 99}}}});
    let l = aeiou::load_str(&d.to_string()).unwrap();
    let cfg = aeiou::eval::Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let params = aeiou::eval::Params::new(&l.ast, &cfg).unwrap();
    let model = aeiou::eval::build_model(&l.ast, &cfg, &params).unwrap();
    let all = aeiou::project::project_all(&model, 2).unwrap();
    assert_eq!(all, [aeiou::project::project(&model.datasets[0], 1).unwrap()]);
    assert!(std::ptr::eq(all, aeiou::project::project_all(&model, 2).unwrap()));
}

/// A run's threads are counted before the gate; a width no host could start was listed for it, and
/// a loader's workers reserved, before anything refused it.
#[test]
fn a_run_of_more_sub_actors_than_a_host_starts_is_refused_before_the_gate() {
    let big = 1i64 << 40;
    let loader = |workers: i64, prefetch: i64, batches: i64| json!([{"loader": {"name": "q", "index": "b", "workers": workers, "prefetch": prefetch, "batches": batches, "body": []}}]);
    for (body, want) in [
        (loader(big, 1, 1), "loader `q`: workers 1099511627776, past the 1048576 a run may start at once"),
        (loader(big, 1, big), "loader `q`: workers 1099511627776, past the 1048576 a run may start at once"),
        (loader(4, i64::MAX, 4), "loader `q`: workers 4 × prefetch 9223372036854775807 passes 2^63-1"),
        (json!([{"parallel": {"index": "w", "width": big, "body": []}}]), "parallel `w`: width 1099511627776, past the 1048576 a run may start at once"),
    ] {
        let t = crate::common::tmpdir("bounds", "at-once");
        let f = t.join("b.ast.json");
        std::fs::write(&f, doc(body).to_string()).unwrap();
        for posix in ["sync", "io_uring"] {
            let o = aeiou(&["run", f.to_str().unwrap(), "--replicas", "1", "--root", t.to_str().unwrap(), "--no-drop-caches", "--posix", posix]);
            assert!(!o.status.success() && text(&o).contains(want), "{posix}: wanted `{want}`, {}:\n{}", o.status, text(&o));
        }
    }
}

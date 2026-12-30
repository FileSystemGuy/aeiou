//! Contract 0.42 (brief item 88, stage A5 step 3; `DESIGN_REVIEW.md` §3.100, "Contract 0.42
//! proposed", decided 2026-12-15): the `access` op (G10), `permute` (G11), and a content that
//! reads the written object's name fields (G13).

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

/// Each instance asks for its file before making it (`ENOENT` expected), makes it, and asks
/// again, for existence and for reading and writing: IOR's `access(F_OK)` before its create.
fn access_doc(expect_missing: bool) -> Value {
    let first = if expect_missing {
        json!({"access": {"file": {"ref": "f"}, "mode": ["F_OK"], "expect": ["ENOENT"]}})
    } else {
        json!({"access": {"file": {"ref": "f"}, "mode": ["F_OK"]}})
    };
    json!({"ast": "0.42", "name": "access_toy",
        "namespaces": {"w": {"pattern": "f.{k}", "fields": {"k": "int"}, "size": 0, "seed": 3}},
        "actors": {"gpu": {"count": {"param": "replicas"}, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "w", "fields": {"k": {"actor": "id"}}}}}},
            first,
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
            {"close": {"file": {"ref": "f"}}},
            {"access": {"file": {"ref": "f"}, "mode": ["F_OK"]}},
            {"access": {"file": {"ref": "f"}, "mode": ["R_OK", "W_OK"]}}]}}})
}

#[test]
fn access_asks_the_path_under_every_posix_backend() {
    let t = crate::common::tmpdir("contract42", "access");
    let ast = write(&t, &access_doc(true));
    let o = aeiou().args(["dry-run", ast.to_str().unwrap(), "--replicas", "2"]).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    assert!(out(&o).contains("access=6"), "{}", out(&o));
    for posix in ["sync", "posix-aio", "libaio", "io_uring", "mmap"] {
        let root = t.join(format!("root-{posix}"));
        std::fs::create_dir_all(&root).unwrap();
        let res = crate::common::results("contract42", posix);
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches", "--posix", posix])
            .arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
        assert!(o.status.success(), "{posix}: {}", out(&o));
        let r = res.json();
        assert_eq!(r["result"]["by_kind"]["access"], json!(6), "{posix}: {}", r["result"]);
        assert!(root.join("f.0").exists() && root.join("f.1").exists(), "{posix}");
    }
    // a missing file the abstract does not expect fails the run, as any op's error does
    let ast = write(&t, &access_doc(false));
    let root = t.join("root-fail");
    std::fs::create_dir_all(&root).unwrap();
    let res = crate::common::results("contract42", "fail");
    let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches"])
        .arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("access"), "{}", out(&o));
}

#[test]
fn access_needs_contract_0_42_and_a_known_mode() {
    let t = crate::common::tmpdir("contract42", "access-check");
    let mut d = access_doc(true);
    d["ast"] = json!("0.41");
    let o = aeiou().args(["check", write(&t, &d).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("0.42"), "{}", out(&o));
    let mut d = access_doc(true);
    d["actors"]["gpu"]["body"][1]["access"]["mode"] = json!(["F_OK", "R_OK"]);
    let o = aeiou().args(["check", write(&t, &d).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("F_OK"), "{}", out(&o));
}

/// `ior_lfsr` is IOR's `u_lfsr_range` (`utilities-rand.c` at e4e4578), held to the goldens its own
/// code printed (`tests/permute/`): every value, or a long run's head, samples, and sums, a new
/// permutation after every n among them; asked in order, out of order, and again.
#[test]
fn ior_lfsr_is_ior_s_own_sequence() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/permute/ior_lfsr.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    assert_eq!(cases.len(), 18);
    for c in &cases {
        let (n, seed) = (c["n"].as_i64().unwrap(), c["seed"].as_i64().unwrap());
        let at = |k: i64| aeiou::permute::ior_lfsr(n, seed, k).unwrap() as u64;
        if let Some(v) = c["values"].as_array() {
            let got: Vec<u64> = (0..v.len() as i64).map(at).collect();
            let want: Vec<u64> = v.iter().map(|x| x.as_u64().unwrap()).collect();
            assert_eq!(got, want, "n {n} seed {seed}");
            // backwards: each a replay from the start
            for k in (0..v.len()).rev().step_by(7) {
                assert_eq!(at(k as i64), want[k], "n {n} seed {seed} at {k}, asked again");
            }
        } else {
            let count = c["count"].as_i64().unwrap();
            let (mut sum, mut weighted) = (0u128, 0u128);
            for k in 0..count {
                let x = at(k) as u128;
                sum += x;
                weighted = (weighted + (k as u128 + 1) * x) % (1u128 << 61);
            }
            assert_eq!(sum, c["sum"].as_u64().unwrap() as u128, "n {n} seed {seed}");
            assert_eq!(weighted, c["weighted"].as_u64().unwrap() as u128, "n {n} seed {seed}");
            for (k, x) in c["head"].as_array().unwrap().iter().enumerate() {
                assert_eq!(at(k as i64), x.as_u64().unwrap(), "n {n} seed {seed} head {k}");
            }
            for kv in c["at"].as_array().unwrap() {
                assert_eq!(at(kv[0].as_i64().unwrap()), kv[1].as_u64().unwrap(), "n {n} seed {seed} at {kv}");
            }
        }
    }
    // V49 at the run: n at least 1, at at least 0
    assert!(aeiou::permute::ior_lfsr(0, 1, 0).unwrap_err().to_string().contains("V49"));
    assert!(aeiou::permute::ior_lfsr(5, 1, -1).unwrap_err().to_string().contains("V49"));
}

/// IOR's ior-rnd4K read in miniature: each instance reads `reads` blocks of its file at
/// `permute(ior_lfsr, n = blocks, seed = id + 1, at = k)` × the block, and the dry run's trace of
/// it has IOR's offsets; the document needs 0.42, and V49 refuses a literal `n` below 1.
#[test]
fn permute_places_reads_at_ior_s_offsets() {
    let t = crate::common::tmpdir("contract42", "permute");
    let doc = |n: i64, ver: &str| json!({"ast": ver, "name": "rnd_toy",
        "params": {"blocks": {"default": n}, "reads": {"default": 10}},
        "namespaces": {"w": {"pattern": "f.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3}},
        "actors": {"gpu": {"count": {"param": "replicas"}, "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "w", "fields": {"k": {"actor": "id"}}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["RDWR", "CREAT"]}},
            {"write": {"file": {"ref": "f"}, "len": {"mul": [{"param": "blocks"}, 4096]}}},
            {"loop": {"index": "k", "to": {"param": "reads"}, "body": [
                {"read": {"file": {"ref": "f"}, "len": 4096, "offset": {"mul": [4096,
                    {"permute": {"gen": "ior_lfsr", "n": {"param": "blocks"}, "seed": {"add": [{"actor": "id"}, 1]}, "at": {"index": "k"}}}]}}}]}},
            {"close": {"file": {"ref": "f"}}}]}}});
    let ast = write(&t, &doc(13, "0.42"));
    let trace = t.join("t.jsonl");
    let o = aeiou().args(["dry-run", ast.to_str().unwrap(), "--replicas", "2", "--emit-trace"]).arg(&trace).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&trace).unwrap().lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
    for id in 0..2i64 {
        let got: Vec<i64> = lines.iter().filter(|l| l["op"] == "read" && l["lane"] == json!(id)).map(|l| l["offset"].as_i64().unwrap()).collect();
        let want: Vec<i64> = (0..10).map(|k| 4096 * aeiou::permute::ior_lfsr(13, id + 1, k).unwrap()).collect();
        assert_eq!(got, want, "instance {id}");
    }
    let o = aeiou().args(["check", write(&t, &doc(13, "0.41")).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("0.42"), "{}", out(&o));
    // a literal n below 1 is refused by the checker, a parameter's at the run
    let mut lit = doc(13, "0.42");
    lit["actors"]["gpu"]["body"][3]["loop"]["body"][0]["read"]["offset"]["mul"][1]["permute"]["n"] = json!(0);
    let o = aeiou().args(["check", write(&t, &lit).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("V49"), "{}", out(&o));
    let o = aeiou().args(["dry-run", write(&t, &doc(0, "0.42")).to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("V49"), "{}", out(&o));
}

/// md-workbench's files in miniature (G13): each instance writes the files of two other ranks'
/// names, `f.{r}.{i}`, and each file carries the words of the rank its name holds, not the
/// writer's: a content reading `field r` is made for the write. Under buffered and direct I/O,
/// with a tail past the last whole word; the same content's affine and general paths.
#[test]
fn a_content_reads_the_written_object_s_fields() {
    let object = json!({"object": {"namespace": "w", "fields": {
        "r": {"mod": [{"add": [{"add": [{"actor": "id"}, {"index": "d"}]}, 1]}, 3]}, "i": {"add": [{"mul": [{"actor": "id"}, 2]}, {"index": "i"}]}}}});
    let inner = json!([
        {"let": {"name": "f", "value": object}},
        {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
        {"write": {"file": {"ref": "f"}, "len": {"param": "xfer"}}},
        {"write": {"file": {"ref": "f"}, "len": {"param": "xfer"}}},
        {"close": {"file": {"ref": "f"}}}]);
    let body = json!([{"loop": {"index": "d", "to": 2, "body": [{"loop": {"index": "i", "to": 2, "body": inner}}]}}]);
    let doc = |word: Value, xfer: i64, ver: &str| json!({"ast": ver, "name": "fields_toy",
        "params": {"xfer": {"default": xfer}},
        "namespaces": {"w": {"pattern": "f.{r}.{i}", "fields": {"r": "int", "i": "int"}, "size": "as_written", "seed": 3,
                             "content": {"word": word}}},
        "actors": {"gpu": {"count": {"param": "replicas"}, "body": body.clone()}}});
    let affine = json!({"add": [{"add": [{"mul": [{"field": "r"}, 4294967296_i64]}, 7]}, {"word": {}}]});
    let general = json!({"add": [{"add": [{"mod": [{"word": {}}, 5]}, {"mul": [{"field": "r"}, 1000]}]}, {"field": "i"}]});
    let cases: [(&str, Value, fn(u64, u64, u64) -> u64); 2] =
        [("affine", affine, |r, _f, w| (r << 32) + 7 + w), ("general", general, |r, f, w| w % 5 + 1000 * r + f)];
    for (name, word, f) in cases {
        for (cache, xfer) in [("per-open", 4096), ("per-open", 1001), ("direct", 4096)] {
            let t = crate::common::tmpdir("contract42", &format!("fields-{name}-{cache}-{xfer}"));
            let root = t.join("root");
            std::fs::create_dir_all(&root).unwrap();
            let ast = write(&t, &doc(word.clone(), xfer, "0.42"));
            let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "3", "--no-drop-caches", "--posix", "sync", "--cache", cache]).arg("--root").arg(&root).output().unwrap();
            assert!(o.status.success(), "{name} {cache} {xfer}: {}", out(&o));
            for id in 0..3u64 {
                for d in 0..2u64 {
                    for i in 0..2u64 {
                        let (r, fi) = ((id + d + 1) % 3, id * 2 + i);
                        let mut one: Vec<u8> = (0..xfer as u64 / 8).flat_map(|w| f(r, fi, w).to_le_bytes()).collect();
                        one.extend((xfer / 8 * 8..xfer).map(|b| b as u8));
                        let got = std::fs::read(root.join(format!("f.{r}.{fi}"))).unwrap();
                        assert_eq!(got, one.repeat(2), "{name} {cache} {xfer}: f.{r}.{fi}");
                    }
                }
            }
        }
    }
    // a write no call makes whole is refused before its bytes are made (RC5: the tool aborted on
    // the memory for them, a dry run too)
    let t = crate::common::tmpdir("contract42", "fields-large");
    let o = aeiou().args(["dry-run", write(&t, &doc(json!({"word": {}}), 1 << 40, "0.41")).to_str().unwrap(), "--replicas", "1"]).output().unwrap();
    assert!(o.status.code() == Some(1) && out(&o).contains("a write of 1099511627776 bytes, and one call moves at most"), "{}", out(&o));
    let t = crate::common::tmpdir("contract42", "fields-refused");
    let o = aeiou().args(["check", write(&t, &doc(json!({"field": "r"}), 8, "0.41")).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("`field`") && out(&o).contains("0.42"), "{}", out(&o));
    let o = aeiou().args(["check", write(&t, &doc(json!({"field": "nope"}), 8, "0.42")).to_str().unwrap()]).output().unwrap();
    assert!(!o.status.success() && out(&o).contains("V48"), "{}", out(&o));
}

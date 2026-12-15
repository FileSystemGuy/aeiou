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

//! What a run will write, stated and checked against the free space before its start gate, and a
//! full file system named as one (RC2 review, C1: a run wrote 67 GB with no word of it, filled the
//! disk, and called the short write a corpus that did not match).

use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use aeiou::eval::{build_model, Config, Model, Params};
use aeiou::space::{self, Extent, Need, Root, Walk};
use serde_json::{json, Value};

/// An abstract each of whose instances does `body` to its own file `f` of the namespace `out`,
/// open to write.
fn doc(body: Value, size: Value) -> Value {
    let mut nodes = vec![
        json!({"let": {"name": "f", "value": {"object": {"namespace": "out", "fields": {"g": {"actor": "id"}}}}}}),
        json!({"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}),
    ];
    nodes.extend(body.as_array().unwrap().iter().cloned());
    nodes.push(json!({"close": {"file": {"ref": "f"}}}));
    json!({"ast": "0.36", "name": "w", "params": {"n": {"default": 4}, "len": {"default": 1048576}},
        "namespaces": {"out": {"pattern": "out/f{g}", "fields": {"g": "int"}, "size": size, "seed": 3}},
        "actors": {"gpu": {"body": nodes}}})
}

/// `n` writes of `len` bytes, one after the other.
fn writes() -> Value {
    json!([{"loop": {"index": "i", "to": {"param": "n"}, "body": [{"write": {"file": {"ref": "f"}, "len": {"param": "len"}}}]}}])
}

fn model(doc: &Value, replicas: i64) -> &'static Model<'static> {
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load_str(&doc.to_string()).unwrap_or_else(|e| panic!("{e:#}"))));
    let cfg: &'static Config = Box::leak(Box::new(Config { seed: 1, replicas, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()))
}

/// The walk of host `rank` of `ranks`, its budget spent when `spent` says so: never by the clock.
fn walk(m: &Model<'_>, ranks: i64, rank: i64, spent: &(dyn Fn() -> bool + Sync)) -> Walk {
    let roots: Vec<String> = space::roots(m.ast).unwrap().into_keys().collect();
    space::needs(m, &roots, ranks, rank, 0, &AtomicBool::new(false), spent).unwrap()
}

/// The need of a walk with no budget.
fn needs(m: &Model<'_>, ranks: i64, rank: i64) -> Need {
    let w = walk(m, ranks, rank, &|| false);
    assert!(w.extent.all() && w.extent.to.is_none(), "{w:?}");
    w.needs[0]
}

fn aeiou(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(args).env_remove("AEIOU_CONFIG").output().unwrap();
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn put(dir: &Path, doc: &Value) -> String {
    let p = dir.join("w.ast.json");
    std::fs::write(&p, doc.to_string()).unwrap();
    p.to_str().unwrap().to_string()
}

const MIB: u64 = 1 << 20;

/// A run that cannot fit is refused before the gate, with nothing written, saying what it would
/// write, what is free, how the number was made, and the way past; one that fits says the same and
/// has it in the report. `--ignore-space` is the command line's alone, as datagen's is.
#[test]
fn a_run_that_does_not_fit_is_refused_before_a_byte() {
    let dir = crate::common::tmpdir("space", "refused");
    let a = put(&dir, &doc(writes(), json!("as_written")));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let r = root.to_str().unwrap();
    // 2 instances of 4 writes of 1 PiB
    let big = format!("len={}", 1u64 << 50);
    let (code, _, err) = aeiou(&["run", &a, "--replicas", "2", "--root", r, "--param", &big]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("space: namespace `out`: 8.00 PiB to write, ") && err.contains(" free: the run does not fit (every write counted") && err.contains("--ignore-space runs anyway"), "{err}");
    assert!(!root.join("out").join("f0").exists());
    let res = crate::common::results("space", "fits");
    let (code, out, err) = aeiou(&["run", &a, "--replicas", "2", "--root", r, "--results", res.prefix().to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert!(out.lines().any(|l| l.starts_with("space: namespace `out`: 8.00 MiB to write, ")), "{out}");
    let report: Value = serde_json::from_str(&std::fs::read_to_string(res.run().join("report.json")).unwrap()).unwrap();
    assert_eq!((report["space"][0]["written"].as_u64(), report["space"][0]["need"].as_u64()), (Some(8 * MIB), Some(8 * MIB)), "{}", report["space"]);
}

/// Every host's share of a root they share is in the one sum, rank 0's to check.
#[test]
fn the_hosts_shares_are_summed() {
    let dir = crate::common::tmpdir("space", "hosts");
    let a = put(&dir, &doc(writes(), json!("as_written")));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let args = [a.as_str(), "--replicas", "3", "--root", root.to_str().unwrap()];
    let got = crate::state::on_two_hosts("run", &args, &|_| vec![]);
    assert!(got.iter().all(|(ok, _)| *ok), "{got:?}");
    assert!(got[0].1.contains("space: namespace `out`: 12.00 MiB to write") && got[0].1.contains("this host's instances write 8.00 MiB"), "{}", got[0].1);
    assert!(!got[1].1.contains("to write,") && got[1].1.contains("this host's instances write 4.00 MiB"), "{}", got[1].1);
    // the refusal reaches both; --clean-namespaces empties what the first run left
    let big = format!("len={}", 1u64 << 50);
    let got = crate::state::on_two_hosts("run", &[&args[..], &["--clean-namespaces", "--param", &big]].concat(), &|_| vec![]);
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("the run does not fit")), "{got:?}");
}

/// How the number is made: every write, one over another too; a `fallocate`'s range once, whatever
/// is written into it; a write past it besides; an unlink outside a timeline frees nothing.
#[test]
fn the_need_is_never_too_small() {
    let w = |off: u64, len: u64| json!({"write": {"file": {"ref": "f"}, "offset": off * MIB, "len": len * MIB}});
    let f = |len: u64| json!({"fallocate": {"file": {"ref": "f"}, "len": len * MIB}});
    let of = |body: Value| needs(model(&doc(body, json!("as_written")), 1), 1, 0);
    assert_eq!(of(json!([w(0, 1), w(0, 1)])), Need { written: 2 * MIB, held: 2 * MIB });
    assert_eq!(of(json!([f(8), w(0, 1), w(4, 4)])), Need { written: 5 * MIB, held: 8 * MIB });
    assert_eq!(of(json!([f(2), w(0, 1), w(2, 1)])), Need { written: 2 * MIB, held: 3 * MIB });
    assert_eq!(of(json!([w(0, 1), {"unlink": {"file": {"ref": "f"}}}])), Need { written: MIB, held: MIB });
    // an abstract that writes nothing has no root to check
    let d = doc(json!([]), json!("as_written"));
    assert!(space::roots(&aeiou::load_str(&d.to_string()).unwrap().ast).unwrap().is_empty());
}

/// In a timeline a victim's bytes come back, so the need is the most held at once, above what was
/// there at time zero; where the namespace's size is not one number nothing is taken off.
#[test]
fn a_timeline_s_evictions_come_back() {
    let sized = |size: Value, hist: i64| {
        let mut d = crate::state::doc();
        d["namespaces"]["kv"]["size"] = size;
        d["params"]["hist"]["default"] = json!(hist);
        d["params"]["width"]["default"] = json!(1);
        needs(model(&d, 1), 1, 0)
    };
    let n = sized(json!("as_written"), 0);
    assert!(n.written > 0 && n.held == n.written, "{n:?}");
    let m = sized(json!(4096), 0);
    assert!(m.held < m.written && m.written == n.written, "{m:?}");
    // with a history the cache is full at zero: what a store adds an eviction gives back, near enough
    let h = sized(json!(4096), 1000);
    assert!(h.held < m.held, "{h:?} {m:?}");
}

/// The lines: a plan that follows the run says so, and two roots of one file system are one sum.
#[test]
fn the_lines_say_how_the_number_was_made() {
    let dir = crate::common::tmpdir("space", "lines");
    let root = |rel: &str, written: u64, held: u64, extent: Extent| Root { names: vec![format!("namespace `{rel}`")], rel: rel.into(), need: Need { written, held }, extent };
    let whole = Extent { whole: 2, of: 2, to: None };
    let (lines, rows) = space::check(&[root("a", 3 * MIB, 3 * MIB, whole), root("b", 9 * MIB, MIB, whole)], &*dir, true).unwrap();
    assert_eq!((lines.len(), rows.len()), (1, 1), "{lines:?}");
    for want in ["namespace `a`, namespace `b`: 4.00 MiB to write, ", "at once of the 12.00 MiB it writes", "follows the storage (`order: run`)"] {
        assert!(lines[0].contains(want), "{lines:?}");
    }
    assert_eq!((&rows[0]["counted"], &rows[0]["need"]), (&json!("whole"), &json!(4 * MIB)));
    let e = space::check(&[root("a", 1 << 60, 1 << 60, whole)], &*dir, false).err().unwrap();
    assert!(format!("{e:#}").contains("1024.00 PiB to write, ") && format!("{e:#}").contains("the run does not fit"), "{e:#}");
    // cut: a lower bound, said to be one, in the lines and in the report; nothing counted too
    for (cut, within) in [
        (Extent { whole: 0, of: 2, to: Some(312_900_000_000) }, "in the first 312 s of the plan, the rest not counted, "),
        (Extent { whole: 0, of: 2, to: Some(-5) }, "before the plan's time zero (its history, which is not written), the rest not counted, "),
        (Extent { whole: 1, of: 2, to: None }, "in the part of the plan walked, 1 of 2 instance(s) to the end, the rest not counted, "),
    ] {
        let (lines, rows) = space::check(&[root("a", 9 * MIB, 3 * MIB, cut), root("b", 0, 0, cut)], &*dir, false).unwrap();
        assert!(lines.len() == 1 && lines[0].starts_with(&format!("space: WARNING: namespace `a`, namespace `b`: at least 3.00 MiB to write {within}")) && lines[0].contains("the space was checked only so far") && lines[0].contains("of the 9.00 MiB written there"), "{lines:?}");
        assert_eq!((&rows[0]["counted"], &rows[0]["need_at_least"], rows[0].get("need"), rows[0].get("written")), (&json!("part"), &json!(3 * MIB), None, None), "{rows:?}");
        let e = space::check(&[root("a", 1 << 60, 1 << 60, cut)], &*dir, false).err().unwrap();
        assert!(format!("{e:#}").contains(&format!("at least 1024.00 PiB to write {within}")) && format!("{e:#}").contains("the run does not fit"), "{e:#}");
    }
}

/// A walk whose budget is spent counts what it reached, never more than the whole walk and never
/// less for going on longer; one spent before it begins counts nothing, and says so.
#[test]
fn a_walk_cut_short_is_a_lower_bound() {
    let m = model(&crate::state::doc(), 2);
    let full = walk(m, 1, 0, &|| false);
    assert!(full.extent.all() && full.needs[0].written > 0, "{full:?}");
    let none = walk(m, 1, 0, &|| true);
    assert_eq!((none.needs[0], none.extent), (Need::default(), Extent { whole: 0, of: 2, to: None }));
    let after = |asks: usize| {
        let n = AtomicUsize::new(0);
        walk(model(&crate::state::doc(), 1), 1, 0, &|| n.fetch_add(1, Ordering::Relaxed) >= asks)
    };
    let whole = after(usize::MAX);
    let (mut last, mut partial, mut reached) = (Need::default(), 0, i64::MIN);
    for asks in 1.. {
        let w = after(asks);
        assert!(w.needs[0].written >= last.written && w.needs[0].held >= last.held && w.needs[0].written <= whole.needs[0].written, "{asks}: {w:?} {last:?}");
        last = w.needs[0];
        if w.extent.all() {
            assert_eq!(w, whole);
            break;
        }
        partial += i32::from(last.written > 0);
        // it says how far it came: a planned time that only grows
        assert!(w.extent.of == 1 && w.extent.to.is_none_or(|t| t >= reached), "{asks}: {w:?}");
        reached = w.extent.to.unwrap_or(reached);
    }
    assert!(partial > 0 && reached >= 0);
}

/// The hosts' walks are one: whole when every host's is, else a lower bound with the least any
/// of them reached, whichever host is asked first; a host that has no instance changes nothing.
#[test]
fn hosts_cut_and_not_are_one_verdict() {
    let w = |n: u64, whole: i64, of: i64, to: Option<i64>| Walk { needs: vec![Need { written: n, held: n }], extent: Extent { whole, of, to } };
    let (full, cut, sooner, unknown, idle) = (w(5, 2, 2, None), w(3, 1, 2, Some(90)), w(1, 0, 1, Some(40)), w(0, 0, 2, None), w(0, 0, 0, None));
    let both = |a: &Walk, b: &Walk| {
        let (x, y) = (space::over(&[a.clone(), b.clone()], 0), space::over(&[b.clone(), a.clone()], 0));
        assert_eq!(x, y);
        (x.0.held, x.1)
    };
    assert_eq!(both(&full, &full), (10, Extent { whole: 4, of: 4, to: None }));
    assert_eq!(both(&full, &cut), (8, Extent { whole: 3, of: 4, to: Some(90) }));
    assert_eq!(both(&sooner, &cut), (4, Extent { whole: 1, of: 3, to: Some(40) }));
    assert_eq!(both(&unknown, &cut), (3, Extent { whole: 1, of: 4, to: None }));
    assert_eq!(both(&idle, &cut), (3, cut.extent));
    assert!(both(&idle, &full).1.all());
}

/// `--ignore-space` walks nothing and says so, on one host of two as on one: the round the
/// hosts make is the same, and what a host was told to ignore the other knows is not counted.
#[test]
fn ignore_space_counts_nothing_and_says_so() {
    let dir = crate::common::tmpdir("space", "ignored");
    let a = put(&dir, &doc(writes(), json!("as_written")));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let args = [a.as_str(), "--replicas", "2", "--root", root.to_str().unwrap(), "--clean-namespaces"];
    let res = crate::common::results("space", "ignored");
    let (code, out, err) = aeiou(&[&["run"], &args[..], &["--ignore-space", "--results", res.prefix().to_str().unwrap()]].concat());
    assert_eq!(code, 0, "{err}");
    let lines: Vec<&str> = out.lines().filter(|l| l.starts_with("space: ")).collect();
    assert_eq!(lines, ["space: IGNORED: what the run writes was not counted nor checked (--ignore-space)"]);
    let report: Value = serde_json::from_str(&std::fs::read_to_string(res.run().join("report.json")).unwrap()).unwrap();
    assert_eq!(report["space"], json!([{"names": ["namespace `out`"], "counted": "none"}]));
    for ignoring in [0, 1] {
        let got = crate::state::on_two_hosts("run", &args, &|r| if r == ignoring { vec!["--ignore-space".into()] } else { vec![] });
        assert!(got.iter().all(|(ok, _)| *ok), "{ignoring}: {got:?}");
        assert!(got[ignoring as usize].1.contains("space: IGNORED"), "{got:?}");
        assert_eq!(got[0].1.contains("at least 4.00 MiB to write in the part of the plan walked, 1 of 2 instance(s) to the end"), ignoring == 1, "{got:?}");
    }
    // the part rank 0 counted does not fit: refused on both, the one that ignores it too
    let big = format!("len={}", 1u64 << 50);
    let got = crate::state::on_two_hosts("run", &[&args[..], &["--param", &big]].concat(), &|r| if r == 1 { vec!["--ignore-space".into()] } else { vec![] });
    assert!(got.iter().all(|(ok, out)| !ok && out.contains("at least 4.00 PiB to write") && out.contains("the run does not fit")), "{got:?}");
}

/// A write the storage took part of is a short write, never a corpus that does not match, and the
/// report says what is free.
#[test]
fn a_short_write_is_called_one() {
    let dir = crate::common::tmpdir("space", "short");
    let a = put(&dir, &doc(writes(), json!("as_written")));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let limited = "import os, resource, signal, sys\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\nresource.setrlimit(resource.RLIMIT_FSIZE, (1572864, 1572864))\nos.execv(sys.argv[1], sys.argv[1:])";
    let run = ["run", &a, "--replicas", "1", "--root", root.to_str().unwrap()];
    let o = Command::new("python3").args(["-c", limited, env!("CARGO_BIN_EXE_aeiou")]).args(run).env("LLVM_PROFILE_FILE", crate::common::NO_PROFILE).env_remove("AEIOU_CONFIG").output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("a short write, 524288 of 1048576 bytes taken") && err.contains("namespace `out` at ") && err.contains(" free") && !err.contains("dataset definition"), "{err}");
}

/// A full file system is called full.
#[test]
fn no_space_left_is_a_full_file_system() {
    let dir = crate::common::tmpdir("space", "full");
    let ast = aeiou::load_str(&doc(writes(), json!("as_written")).to_string()).unwrap().ast;
    let e = space::explain(anyhow::anyhow!("gpu#0 [0] write out/f0: No space left on device (os error 28) (ENOSPC)"), &ast, &*dir);
    let text = format!("{e:#}");
    assert!(text.contains("namespace `out` at ") && text.ends_with("(ENOSPC)"), "{text}");
    // any other failure is as it was
    let e = space::explain(anyhow::anyhow!("gpu#0 open out/f0: (ENOENT)"), &ast, &*dir);
    assert_eq!(format!("{e:#}"), "gpu#0 open out/f0: (ENOENT)");
}

//! `aeiou-trace compare` over two digests (`DESIGN_REVIEW.md` §3.89, stage 4): the structure by
//! equality (templates paired by text, by `--pair`, by shape; each pair's fields, sites and
//! verdicts, op kinds, motifs, and peak of lanes), the runner's own I/O set aside on B, the
//! numbers of the digests' `metrics` sections as a metrics document's, and `--json`. The rows
//! and the judgement are `compare_corpus.rs`'s; these are what digests add.
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{json, Value};

fn tool(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_aeiou-trace")).args(args).output().unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// An strace of reads of whole 4 KiB files under `/d`: per `(pid, path, seek)`, an open, an
/// fstat, a read (with an lseek and a second read when `seek`), and a close, a millisecond
/// apart.
fn strace(calls: &[(u32, &str, bool)]) -> String {
    let mut out = String::new();
    let mut t = 0u64;
    let mut line = |pid: u32, call: String| {
        t += 1000;
        out.push_str(&format!("{pid} 1700000000.{t:06} {call} <0.000005>\n"));
    };
    for (pid, path, seek) in calls {
        let p = format!("/d/{path}");
        line(*pid, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY|O_CLOEXEC) = 3<{p}>"));
        line(*pid, format!("fstat(3<{p}>, {{st_mode=S_IFREG|0644, st_size=4096, ...}}) = 0"));
        line(*pid, format!("read(3<{p}>, \"x\"..., 4096) = 4096"));
        if *seek {
            line(*pid, format!("lseek(3<{p}>, 0, SEEK_SET) = 0"));
            line(*pid, format!("read(3<{p}>, \"x\"..., 4096) = 4096"));
        }
        line(*pid, format!("close(3<{p}>) = 0"));
    }
    out
}

/// The digest of `calls`, written under `dir` as `name.digest.json`.
fn digest(dir: &Path, name: &str, calls: &[(u32, &str, bool)], extra: &[&str]) -> String {
    let trace = dir.join(format!("{name}.strace"));
    std::fs::write(&trace, strace(calls)).unwrap();
    let out = dir.join(format!("{name}.digest.json"));
    let mut args = vec!["digest", s(&trace), "--root", "/d", "--no-questions", "-o", s(&out)];
    args.extend_from_slice(extra);
    let o = tool(&args);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    s(&out).to_string()
}

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}/{i:03}.npz")).collect()
}

/// `paths` read once each by `pid`, in the order given.
fn reads<'a>(pid: u32, paths: &'a [String], seek: bool) -> Vec<(u32, &'a str, bool)> {
    paths.iter().map(|p| (pid, p.as_str(), seek)).collect()
}

/// A fixed shuffle (by a multiplicative hash of the index): an order the digest calls permuted.
fn shuffled(paths: &[String]) -> Vec<String> {
    let mut v = paths.to_vec();
    let mut x = 88172645463325252u64;
    for i in (1..v.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.swap(i, (x >> 16) as usize % (i + 1));
    }
    v
}

fn compare(a: &str, b: &str, extra: &[&str]) -> (i32, String, String) {
    let mut args = vec!["compare", a, b];
    args.extend_from_slice(extra);
    let o = tool(&args);
    let (out, err) = text(&o);
    (o.status.code().unwrap(), out, err)
}

fn json_of(a: &str, b: &str, extra: &[&str]) -> (i32, Value) {
    let mut args = vec!["compare", a, b, "--json"];
    args.extend_from_slice(extra);
    let o = tool(&args);
    (o.status.code().unwrap(), serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", text(&o).0)))
}

fn aspect<'d>(doc: &'d Value, pair: usize, name: &str) -> &'d Value {
    doc["structure"]["pairs"][pair]["aspects"].as_array().unwrap().iter().find(|x| x["name"] == name).unwrap_or_else(|| panic!("no aspect {name}: {doc}"))
}

#[test]
fn a_digest_against_itself_is_the_same_structure_and_numbers() {
    let d = crate::common::tmpdir("compare-tool", "same");
    let p = names("s", 28);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &[]);
    let (code, out, err) = compare(&a, &a, &["--judge"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.starts_with(&format!("A: {a}: digest of ")), "{out}");
    assert!(out.contains("template s/{a:03}.npz (identical)\n"), "{out}");
    assert!(out.contains("structure: same\n"), "{out}");
    assert!(out.ends_with("not judged\n") && out.lines().last().unwrap().starts_with("accepted: "), "{out}");
    let (code, doc) = json_of(&a, &a, &[]);
    assert_eq!(code, 0);
    assert_eq!(doc["aeiou_compare"], 1);
    assert_eq!(doc["verdict"], "same");
    assert_eq!(doc["structure"]["differences"], 0);
    assert_eq!(aspect(&doc, 0, "site")["a"], "set");
    assert_eq!(aspect(&doc, 0, "order")["verdict"], "same");
    assert_eq!(aspect(&doc, 0, "ops")["a"], "close fstat open read");
    assert_eq!(aspect(&doc, 0, "motifs")["a"], "open fstat read close");
    assert_eq!(aspect(&doc, 0, "peak lanes")["a"], "1");
    assert_eq!(aspect(&doc, 0, "lanes")["verdict"], "shown");
    assert!(doc["rows"].as_array().unwrap().iter().all(|r| r["distance"].as_f64().is_none_or(|x| x == 0.0)), "{doc}");
}

#[test]
fn a_verdict_or_motif_that_differs_is_a_difference() {
    let d = crate::common::tmpdir("compare-tool", "differs");
    let p = names("s", 28);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &[]);
    // in order, so the order verdict is sequential where A's is permuted
    let b = digest(&d, "b", &reads(100, &p, false), &[]);
    let (code, out, err) = compare(&a, &b, &[]);
    assert_eq!(code, 1, "{out}{err}");
    assert!(out.contains("permuted") && out.contains("sequential") && out.contains("DIFFERENT"), "{out}");
    assert!(out.contains("structure: 1 difference(s)\n"), "{out}");
    assert_eq!(err, "aeiou-trace compare: the structure differs (1 difference(s))\n");
    // an lseek and a second read per file: another motif and another op kind
    let c = digest(&d, "c", &reads(100, &shuffled(&p), true), &[]);
    let (code, doc) = json_of(&a, &c, &[]);
    assert_eq!(code, 1);
    assert_eq!(aspect(&doc, 0, "motifs")["verdict"], "different");
    assert_eq!(aspect(&doc, 0, "ops")["b"], "close fstat lseek open read");
    assert_eq!(doc["verdict"], "different");
    // two processes at once on the template where A had one
    let sh = shuffled(&p);
    let mut two = Vec::new();
    for (i, path) in sh.iter().enumerate() {
        two.push((if i % 2 == 0 { 100 } else { 200 }, path.as_str(), false));
    }
    let e = digest(&d, "e", &two, &[]);
    let (_, doc) = json_of(&a, &e, &[]);
    assert_eq!((aspect(&doc, 0, "peak lanes")["a"].as_str(), aspect(&doc, 0, "peak lanes")["b"].as_str()), (Some("1"), Some("2")));
    // how many at once is the run's timing (G27, 2026-12-17): shown, never a difference
    assert_eq!((aspect(&doc, 0, "peak lanes")["verdict"].as_str(), aspect(&doc, 0, "peak lanes")["note"].as_str()), (Some("shown"), Some("the run's timing")));
    assert_eq!((aspect(&doc, 0, "lanes")["b"].as_str(), aspect(&doc, 0, "lanes")["verdict"].as_str()), (Some("2"), Some("shown")));
    // under --judge, the structure decides the verdict even where every row is within
    let (code, out, _) = compare(&a, &b, &["--judge"]);
    assert_eq!(code, 1);
    assert!(out.lines().last().unwrap().starts_with("not accepted: the structure differs (1 difference(s)); "), "{out}");
}

/// What the run sets is shown, never a difference (G26, G27, stage B, 2026-12-17): two captures
/// of one workload differ in how its lanes split the work and, under another stonewall or load,
/// in its counts. A split of one total among the lanes is `split by the run`; a count that
/// differs where the structure holds is `set by the run`, a parameter, not a fact to fit.
#[test]
fn what_the_run_sets_is_shown_and_never_a_difference() {
    let d = crate::common::tmpdir("compare-tool", "run-sets");
    let p = names("s", 24);
    // two lanes, each scanning its own half, interleaved
    let mut even = vec![];
    for i in 0..12 {
        even.push((100, p[i].as_str(), false));
        even.push((200, p[12 + i].as_str(), false));
    }
    let a = digest(&d, "a", &even, &[]);
    // the same paths split 16 and 8, one lane after the other
    let mut uneven = reads(100, &p[..16], false);
    uneven.extend(reads(200, &p[16..], false));
    let b = digest(&d, "b", &uneven, &[]);
    let (code, doc) = json_of(&a, &b, &[]);
    assert_eq!(code, 0, "{doc}");
    assert_eq!(doc["structure"]["differences"], 0);
    assert_eq!(aspect(&doc, 0, "order")["verdict"], "same", "each lane's, a scan on both");
    assert_eq!(aspect(&doc, 0, "shares")["verdict"], "same", "disjoint on both");
    let u = aspect(&doc, 0, "units a lane");
    assert_eq!((u["a"].as_str(), u["b"].as_str(), u["verdict"].as_str()), (Some("12, 12"), Some("16, 8"), Some("split by the run")));
    assert_eq!(aspect(&doc, 0, "paths")["verdict"], "same");
    assert_eq!(doc["structure"]["split_by_the_run"], 1);
    // more paths, the structure the same: counts set by the run
    let q = names("s", 40);
    let mut more = vec![];
    for i in 0..20 {
        more.push((100, q[i].as_str(), false));
        more.push((200, q[20 + i].as_str(), false));
    }
    let c = digest(&d, "c", &more, &[]);
    let (code, out, _) = compare(&a, &c, &[]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("set by the run (a parameter, not a fact to fit)"), "{out}");
    let (_, doc) = json_of(&a, &c, &[]);
    let n = aspect(&doc, 0, "paths");
    assert_eq!((n["a"].as_str(), n["b"].as_str()), (Some("24"), Some("40")), "{n}");
    assert_eq!(n["verdict"], "set by the run");
    assert_eq!(aspect(&doc, 0, "units a lane")["verdict"], "set by the run");
    assert!(doc["structure"]["set_by_the_run"].as_u64().unwrap() >= 3, "{}", doc["structure"]);
    assert!(out.contains("structure: same; set by the run: "), "{out}");
    // one lane on one side: how many lanes share the set is the run's, not judged
    let e = digest(&d, "e", &reads(100, &p, false), &[]);
    let (code, doc) = json_of(&a, &e, &[]);
    assert_eq!(code, 0, "{doc}");
    let sh = aspect(&doc, 0, "shares");
    assert_eq!((sh["a"].as_str(), sh["b"].as_str(), sh["verdict"].as_str(), sh["note"].as_str()), (Some("disjoint"), Some("one_lane"), Some("shown"), Some("one lane on one side")));
}

#[test]
fn templates_pair_by_text_then_by_hand_then_by_shape() {
    let d = crate::common::tmpdir("compare-tool", "pairing");
    let (sn, t) = (names("s", 28), names("t", 28));
    let a = digest(&d, "a", &reads(100, &shuffled(&sn), false), &[]);
    let b = digest(&d, "b", &reads(100, &shuffled(&t), false), &[]);
    let (code, doc) = json_of(&a, &b, &[]);
    assert_eq!(code, 0, "{doc}");
    assert_eq!(doc["structure"]["pairs"][0]["by"], "shape");
    assert_eq!((doc["structure"]["pairs"][0]["a"].as_str(), doc["structure"]["pairs"][0]["b"].as_str()), (Some("s/{a:03}.npz"), Some("t/{a:03}.npz")));
    // two templates of one shape on each side: no shape decides, so each of A's is a difference
    // and each of B's is listed, until --pair names them
    let (u, v) = (names("u", 28), names("v", 28));
    let (ss, us, ts, vs) = (shuffled(&sn), shuffled(&u), shuffled(&t), shuffled(&v));
    let mut both = reads(100, &ss, false);
    both.extend(reads(100, &us, false));
    let mut theirs = reads(100, &ts, false);
    theirs.extend(reads(100, &vs, false));
    let a2 = digest(&d, "a2", &both, &[]);
    let b2 = digest(&d, "b2", &theirs, &[]);
    let (code, out, _) = compare(&a2, &b2, &[]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("template s/{a:03}.npz: A only, DIFFERENT") && out.contains("template v/{a:03}.npz: B only (listed)"), "{out}");
    let (code, doc) = json_of(&a2, &b2, &["--pair", "s/{a:03}.npz=t/{a:03}.npz"]);
    assert_eq!(code, 0, "{doc}");
    let by: Vec<(&str, &str)> = doc["structure"]["pairs"].as_array().unwrap().iter().map(|p| (p["a"].as_str().unwrap(), p["by"].as_str().unwrap())).collect();
    assert_eq!(by, [("s/{a:03}.npz", "--pair"), ("u/{a:03}.npz", "shape")]);
    // a template B has and A does not is listed, never a difference
    let (code, doc) = json_of(&a, &b2, &["--pair", "s/{a:03}.npz=t/{a:03}.npz"]);
    assert_eq!(code, 0);
    assert_eq!(doc["structure"]["unpaired_b"], json!(["v/{a:03}.npz"]));
    // --pair names templates the digests have, of two digests, written A=B
    let (code, _, err) = compare(&a2, &b2, &["--pair", "x=t/{a:03}.npz"]);
    assert_eq!((code, err.as_str()), (1, "aeiou-trace compare: --pair x=t/{a:03}.npz: A has no template `x`\n"));
    let (code, _, err) = compare(&a2, &b2, &["--pair", "s/{a:03}.npz"]);
    assert_eq!(code, 2);
    assert!(err.starts_with("aeiou-trace compare: --pair s/{a:03}.npz: give A's template and B's as A=B\n\nUsage: aeiou-trace compare "), "{err}");
    let m = d.join("m.json");
    std::fs::write(&m, serde_json::to_string(&serde_json::from_str::<Value>(&std::fs::read_to_string(&a).unwrap()).unwrap()["metrics"]).unwrap()).unwrap();
    let (code, _, err) = compare(&a, s(&m), &["--pair", "s/{a:03}.npz=t/{a:03}.npz"]);
    assert_eq!((code, err.as_str()), (1, "aeiou-trace compare: --pair pairs the templates of two digests, and B is a metrics document\n"));
}

/// A template of A given two of B's is refused, as one of B's given twice is: the second was
/// dropped without a word.
#[test]
fn a_template_paired_by_hand_twice_is_refused() {
    let d = crate::common::tmpdir("compare-tool", "pair-twice");
    let (sn, t, v) = (names("s", 28), names("t", 28), names("v", 28));
    let a = digest(&d, "a", &reads(100, &sn, false), &[]);
    let mut theirs = reads(100, &t, false);
    theirs.extend(reads(100, &v, false));
    let b = digest(&d, "b", &theirs, &[]);
    let (st, sv) = ("s/{a:03}.npz=t/{a:03}.npz", "s/{a:03}.npz=v/{a:03}.npz");
    let (code, out, err) = compare(&a, &b, &["--pair", st, "--pair", sv]);
    assert_eq!((code, err.as_str()), (1, "aeiou-trace compare: --pair s/{a:03}.npz=v/{a:03}.npz: A's `s/{a:03}.npz` is paired twice\n"), "{out}");
    // the same pair said twice is one
    assert_eq!(compare(&a, &b, &["--pair", st, "--pair", st]).0, 0);
}

/// A template's own `=` (`year=2020/`, a partition's directory) is part of its name: the pair is
/// cut where both sides are templates the digests have.
#[test]
fn a_template_with_an_equals_sign_can_be_paired() {
    let d = crate::common::tmpdir("compare-tool", "pair-equals");
    let (x, y) = (names("part=x", 28), names("part=y", 28));
    let (a, b) = (digest(&d, "a", &reads(100, &x, false), &[]), digest(&d, "b", &reads(100, &y, false), &[]));
    let (code, doc) = json_of(&a, &b, &["--pair", "part=x/{a:03}.npz=part=y/{a:03}.npz"]);
    assert_eq!((code, &doc["structure"]["pairs"][0]["by"]), (0, &json!("--pair")), "{doc}");
}

/// A reader of standard error that goes away (`2>&1 | head`) is no failure either (stage B,
/// 2026-12-17: `compare`'s closing line to a closed pipe panicked, status 101): the tool says
/// what it can, keeps its own status, and with standard output gone too exits a quiet 141.
#[test]
fn a_closed_standard_error_keeps_the_tools_own_status() {
    use std::process::Stdio;
    let d = crate::common::tmpdir("compare-tool", "stderr-gone");
    let p = names("s", 28);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &[]);
    let b = digest(&d, "b", &reads(100, &p, false), &[]);
    let run = |stdout_gone: bool| -> Option<i32> {
        let (err_r, err_w) = std::io::pipe().unwrap();
        drop(err_r);
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou-trace"));
        c.args(["compare", &a, &b]).stderr(Stdio::from(err_w));
        if stdout_gone {
            let (out_r, out_w) = std::io::pipe().unwrap();
            drop(out_r);
            c.stdout(Stdio::from(out_w));
        } else {
            c.stdout(Stdio::null());
        }
        c.status().unwrap().code()
    };
    assert_eq!(run(false), Some(1), "the structure differs: its status, not a panic's");
    assert_eq!(run(true), Some(141));
}

#[test]
fn a_digest_against_a_metrics_document_is_judged_on_numbers_alone() {
    let d = crate::common::tmpdir("compare-tool", "numbers");
    let p = names("s", 28);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &[]);
    let m = d.join("m.json");
    std::fs::write(&m, serde_json::to_string(&serde_json::from_str::<Value>(&std::fs::read_to_string(&a).unwrap()).unwrap()["metrics"]).unwrap()).unwrap();
    let (code, out, err) = compare(&a, s(&m), &[]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("structure: not compared, B is a metrics document (numbers only)\n"), "{out}");
    assert!(out.contains(&format!("B: {}: strace of /d (order: completion; 1 instance(s), 1 thread(s))\n", s(&m))), "{out}");
    let (_, out, _) = compare(s(&m), &a, &[]);
    assert!(out.contains("structure: not compared, A is a metrics document (numbers only)\n"), "{out}");
    let (_, doc) = json_of(s(&m), s(&m), &[]);
    assert_eq!(doc["structure"], Value::Null);
}

#[test]
fn an_owners_answer_is_compared_as_an_assertion() {
    let d = crate::common::tmpdir("compare-tool", "assertion");
    let p = names("s", 28);
    // one pass: the selection is undecided on A until its owner answers it
    let answers = d.join("a.answers.json");
    std::fs::write(&answers, json!({"aeiou_answers": 1, "answers": [{"template": "s/{a:03}.npz", "question": "selection", "answer": "consume", "by": "owner", "at": "2026-11-01T00:00:00+00:00"}]}).to_string()).unwrap();
    // a corpus far larger than the trace: one pass decides nothing of the selection
    let plain = digest(&d, "plain", &reads(100, &shuffled(&p), false), &["--candidates", "2000"]);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &["--candidates", "2000", "--answers", s(&answers)]);
    // two passes: B's decides consume from the trace
    let sh = shuffled(&p);
    let mut twice = reads(100, &sh, false);
    twice.extend(reads(100, &sh, false));
    let b = digest(&d, "b", &twice, &[]);
    let (_, doc) = json_of(&plain, &b, &[]);
    let x = aspect(&doc, 0, "selection");
    assert_eq!((x["a"].as_str(), x["b"].as_str(), x["verdict"].as_str(), x["note"].as_str()), (Some("undecided"), Some("consume"), Some("not compared"), Some("A undecided")));
    let (_, doc) = json_of(&a, &b, &[]);
    let x = aspect(&doc, 0, "selection");
    assert_eq!((x["a"].as_str(), x["verdict"].as_str(), x["note"].as_str()), (Some("consume (asserted)"), Some("same"), Some("assertion")));
}

#[test]
fn the_runners_own_io_on_b_is_set_aside() {
    let d = crate::common::tmpdir("compare-tool", "own");
    let p = names("s", 28);
    let a = digest(&d, "a", &reads(100, &shuffled(&p), false), &[]);
    let sh = shuffled(&p);
    let mut run = vec![(100, ".aeiou-dataset.json", false)];
    run.extend(reads(100, &sh, false));
    let b = digest(&d, "b", &run, &[]);
    let (code, out, _) = compare(&a, &b, &[]);
    assert!(out.contains("set aside from B, the runner's own I/O: .aeiou-dataset.json\n"), "{out}");
    assert_eq!(code, 0, "{out}");
    // A's own is the application's: never set aside
    let (code, out, _) = compare(&b, &a, &[]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("template .aeiou-dataset.json: A only, DIFFERENT"), "{out}");
}

/// The root's stat is B's own only where A has none (RC6): set aside from B always, it left the
/// stat an application makes of its root with no partner, and a digest differed from itself.
#[test]
fn a_digest_with_the_roots_stat_is_the_same_as_itself() {
    let d = crate::common::tmpdir("compare-tool", "root-stat");
    let p = names("s", 28);
    let calls = strace(&reads(100, &shuffled(&p), false));
    let of = |name: &str, calls: String| {
        let (trace, out) = (d.join(format!("{name}.strace")), d.join(format!("{name}.digest.json")));
        std::fs::write(&trace, calls).unwrap();
        let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "-o", s(&out)]);
        assert_eq!(o.status.code(), Some(0), "{}", self::text(&o).1);
        s(&out).to_string()
    };
    let stat = "100 1700000000.000001 stat(\"/d\", {st_mode=S_IFDIR|0755, st_size=4096, ...}) = 0 <0.000005>\n";
    let (with, without) = (of("with", format!("{stat}{calls}")), of("without", calls.clone()));
    let (code, out, _) = compare(&with, &with, &[]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("structure: same") && !out.contains("set aside"), "{out}");
    // B's alone, a run's check of its root: still set aside; A's alone: still a difference
    let (code, out, _) = compare(&without, &with, &[]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("set aside from B, the runner's own I/O: the root's stat\n"), "{out}");
    let (code, out, _) = compare(&with, &without, &[]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("template .: A only, DIFFERENT"), "{out}");
    // every golden digest against itself, but one of a run's own files
    let mut n = 0;
    for e in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/digest")).unwrap() {
        let path = e.unwrap().path();
        if !path.file_name().unwrap().to_str().unwrap().starts_with("digest-") {
            continue;
        }
        let case: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if case["want"].is_object() && !case["want"]["templates"].to_string().contains(".aeiou") {
            let same = aeiou::compare::structure(&case["want"], &case["want"], &[]).unwrap();
            assert_eq!((same.differences(), same.set_aside.len()), (0, 0), "{}", path.display());
            n += 1;
        }
    }
    assert!(n >= 80, "{n}");
}

/// The depth is judged where both sides can have one (RC2, 2026-12-29): an strace read with
/// `--chain-gap-us` against its own export, which holds no chains, was `OUTSIDE` on `depth`.
/// A dry run's metrics, which always count it, are judged even when they have none.
#[test]
fn depth_is_not_judged_against_a_document_that_cannot_have_it() {
    let d = crate::common::tmpdir("compare-tool", "compare-depth");
    let mut t = 1_700_000_000.0f64;
    let mut text_of = String::new();
    let mut line = |c: String| {
        t += 1e-5;
        text_of.push_str(&format!("1 {t:.6} {c} <0.000001>\n"));
    };
    line("openat(AT_FDCWD</d>, \"/d/idx\", O_RDONLY) = 3</d/idx>".into());
    for j in 0..40i64 {
        line(format!("io_submit(0x7f, 1, [{{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/idx>, aio_buf=0x1, aio_nbytes=4096, aio_offset={}}}]) = 1", j * 8192));
        line("io_getevents(0x7f, 1, 1, [{data=0x1, obj=0x5, res=4096, res2=0}], NULL) = 1".into());
    }
    let (trace, file) = (d.join("t.strace"), d.join("t.jsonl"));
    std::fs::write(&trace, &text_of).unwrap();
    let (a, b) = (d.join("a.json"), d.join("b.json"));
    for args in [
        vec!["digest", s(&trace), "--root", "/d", "--no-questions", "--chain-gap-us", "1000", "-o", s(&a)],
        vec!["export", s(&trace), "--root", "/d", "-o", s(&file)],
        vec!["digest", s(&file), "--no-questions", "-o", s(&b)],
    ] {
        let o = tool(&args);
        assert_eq!(o.status.code(), Some(0), "{args:?}: {}", text(&o).1);
    }
    for (x, y) in [(&a, &b), (&b, &a)] {
        let (code, out, err) = compare(s(x), s(y), &["--judge"]);
        let row = out.lines().find(|l| l.starts_with("depth ")).unwrap_or_else(|| panic!("no depth row: {out}"));
        assert!(row.contains("not judged") && row.contains("an exported trace file has no depth"), "{row}");
        assert_eq!(code, 0, "{out}{err}");
    }
    // a dry run's own metrics with no depth where the trace has one: outside
    let mut dry = serde_json::from_str::<Value>(&std::fs::read_to_string(&a).unwrap()).unwrap()["metrics"].clone();
    dry["source"] = json!("dry-run");
    dry["total"]["depth"] = json!({});
    dry.as_object_mut().unwrap().remove("chain_gap_us");
    let dry_run = d.join("dry.json");
    std::fs::write(&dry_run, dry.to_string()).unwrap();
    let (code, out, _) = compare(s(&a), s(&dry_run), &["--judge"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.lines().any(|l| l.starts_with("depth ") && l.contains("OUTSIDE")), "{out}");
    // and the digest of a dry run's emitted trace, a file as any other
    dry["chain_gap_us"] = Value::Null;
    std::fs::write(&dry_run, dry.to_string()).unwrap();
    let (code, out, _) = compare(s(&a), s(&dry_run), &["--judge"]);
    assert_eq!(code, 0, "{out}");
}

/// An `--only` that names no row is refused with the names there are (RC2, 2026-12-29):
/// `request-size` for `request size` compared nothing and passed.
#[test]
fn an_only_that_names_no_row_is_refused() {
    let d = crate::common::tmpdir("compare-tool", "compare-only");
    let (p, q) = (names("s", 12), names("s", 12));
    let a = digest(&d, "a", &reads(100, &p, false), &[]);
    let b = digest(&d, "b", &reads(100, &q, true), &[]);
    for extra in [vec!["--max-distance", "0.05"], vec!["--judge"], vec!["--json"]] {
        let (code, _, err) = compare(&a, &b, &[&extra[..], &["--only", "ops", "--only", "request-size"]].concat());
        assert_eq!(code, 1, "{extra:?}: {err}");
        assert!(err.starts_with("aeiou-trace compare: --only request-size: no such metric in these documents; they have: ") && err.contains("request size, read (p50 / p90 / p99)"), "{err}");
    }
    let (_, out, _) = compare(&a, &b, &["--only", "request size"]);
    assert!(out.contains("request size, read") && !out.contains("mix:"), "{out}");
}

/// The digest of a writer: per path, an open (`O_TRUNC` when `trunc`), a 64 KiB write, `extra`
/// calls on it, and a close, then the same again, a millisecond apart.
fn writer_digest(dir: &Path, name: &str, trunc: bool, extra: &[&str]) -> String {
    let mut out = String::new();
    let mut t = 0u64;
    let mut line = |call: String| {
        t += 1000;
        out.push_str(&format!("100 1700000000.{t:06} {call} <0.000005>\n"));
    };
    let flags = if trunc { "O_WRONLY|O_CREAT|O_TRUNC" } else { "O_WRONLY|O_CREAT" };
    for _ in 0..2 {
        for i in 0..3 {
            let p = format!("/d/ck/s{i}.bin");
            line(format!("openat(AT_FDCWD</d>, \"{p}\", {flags}, 0644) = 3<{p}>"));
            line(format!("write(3<{p}>, \"x\"..., 65536) = 65536"));
            for call in extra {
                line(call.replace("FD", &format!("3<{p}>")));
            }
            line(format!("close(3<{p}>) = 0"));
        }
    }
    let trace = dir.join(format!("{name}.strace"));
    std::fs::write(&trace, out).unwrap();
    let doc = dir.join(format!("{name}.digest.json"));
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "-o", s(&doc)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    s(&doc).to_string()
}

/// What a template's calls did to the space its files hold (the digests' `space`, §3.92) is
/// part of its structure: the kinds of it, never the counts, which grow with the scale; an
/// abstract that writes where the application truncated is another workload. A pair that did
/// none of it on either side has no such aspect.
#[test]
fn what_frees_or_moves_space_is_part_of_the_structure() {
    let d = crate::common::tmpdir("compare-tool", "space");
    let a = writer_digest(&d, "a", true, &[]);
    let (code, doc) = json_of(&a, &a, &[]);
    assert_eq!(code, 0);
    assert_eq!(aspect(&doc, 0, "space")["a"], "truncating opens, of a path written before");
    assert_eq!(aspect(&doc, 0, "space")["verdict"], "same");
    // the same opens without O_TRUNC: the same ops and motifs, another workload
    let b = writer_digest(&d, "b", false, &[]);
    let (code, out, _) = compare(&a, &b, &[]);
    assert_eq!(code, 1, "{out}");
    let (_, doc) = json_of(&a, &b, &[]);
    assert_eq!((aspect(&doc, 0, "ops")["verdict"].as_str(), aspect(&doc, 0, "motifs")["verdict"].as_str()), (Some("same"), Some("same")));
    assert_eq!((aspect(&doc, 0, "space")["b"].as_str(), aspect(&doc, 0, "space")["verdict"].as_str()), (Some("none"), Some("different")));
    // a hole punched in each is a kind of its own
    let c = writer_digest(&d, "c", true, &["fallocate(FD, FALLOC_FL_KEEP_SIZE|FALLOC_FL_PUNCH_HOLE, 0, 4096) = 0"]);
    let (_, doc) = json_of(&a, &c, &[]);
    assert_eq!(aspect(&doc, 0, "space")["b"], "truncating opens, of a path written before, fallocate KEEP_SIZE|PUNCH_HOLE");
    assert_eq!(aspect(&doc, 0, "space")["verdict"], "different");
    // readers on both sides: no space aspect
    let p = names("s", 28);
    let r = digest(&d, "r", &reads(100, &p, false), &[]);
    let (_, doc) = json_of(&r, &r, &[]);
    assert!(doc["structure"]["pairs"][0]["aspects"].as_array().unwrap().iter().all(|x| x["name"] != "space"), "{doc}");
}

/// A trace an eBPF capture lost events of (its `--- aeiou: ... lost` line) is said to be
/// incomplete before its numbers, in the text and the JSON.
#[test]
fn an_incomplete_trace_is_said_to_be_one() {
    let d = crate::common::tmpdir("compare-tool", "incomplete");
    let p = names("s", 8);
    let a = digest(&d, "a", &reads(100, &p, false), &[]);
    let lossy = d.join("b.strace");
    std::fs::write(&lossy, format!("0 1700000000.000500 --- aeiou: 12 event(s) lost on cpu 1 from 1700000000.000500 to 1700000000.000600: the ring buffer was full ---\n{}", strace(&reads(100, &p, false)))).unwrap();
    let b = d.join("b.digest.json");
    let o = tool(&["digest", s(&lossy), "--root", "/d", "--no-questions", "-o", s(&b)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let (_, out, _) = compare(&a, s(&b), &[]);
    assert!(out.contains("WARNING: B is an incomplete trace: its capture lost 12 event(s)"), "{out}");
    assert!(!out.contains("WARNING: A"), "{out}");
    let (_, doc) = json_of(&a, s(&b), &[]);
    assert_eq!(doc["incomplete"]["b"], 12, "{doc}");
}

/// A file each of four ranks, written, read whole, and, when `within`, read again at 16 positions
/// (a set and a `within` site in one phase, as IO500's ior-easy and its rnd4K reads).
fn set_within_digest(dir: &Path, name: &str, within: bool) -> String {
    let mut out = String::new();
    let mut t = 0u64;
    let mut line = |pid: u32, call: String| {
        t += 1000;
        out.push_str(&format!("{pid} 1700000000.{t:06} {call} <0.000005>\n"));
    };
    let f = |r: u32| format!("/d/e/f.{r}");
    for r in 0..4u32 {
        line(100 + r, format!("openat(AT_FDCWD</d>, \"{}\", O_WRONLY|O_CREAT, 0644) = 3<{}>", f(r), f(r)));
        line(100 + r, format!("write(3<{}>, \"x\"..., 65536) = 65536", f(r)));
        line(100 + r, format!("close(3<{}>) = 0", f(r)));
    }
    for r in 0..4u32 {
        line(100 + r, format!("openat(AT_FDCWD</d>, \"{}\", O_RDONLY) = 3<{}>", f(r), f(r)));
        line(100 + r, format!("read(3<{}>, \"x\"..., 65536) = 65536", f(r)));
        line(100 + r, format!("close(3<{}>) = 0", f(r)));
    }
    for r in (0..4u32).filter(|_| within) {
        line(100 + r, format!("openat(AT_FDCWD</d>, \"{}\", O_RDONLY) = 3<{}>", f(r), f(r)));
        for i in 0..16u64 {
            line(100 + r, format!("pread64(3<{}>, \"x\"..., 4096, {}) = 4096", f(r), (i * 7 + r as u64) % 16 * 4096));
        }
        line(100 + r, format!("close(3<{}>) = 0", f(r)));
    }
    let trace = dir.join(format!("{name}.strace"));
    std::fs::write(&trace, out).unwrap();
    let doc = dir.join(format!("{name}.digest.json"));
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "-o", s(&doc)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    s(&doc).to_string()
}

/// A phase that holds two sites (a set and a `within`, G20) is compared site by site: the
/// `within` one is its own row, never left out (found 2026-12-17: compare took the first site
/// of a phase, so IO500's rnd4K reads were never compared).
#[test]
fn a_phase_of_two_sites_is_compared_site_by_site() {
    let d = crate::common::tmpdir("compare-tool", "two-sites");
    let (a, b) = (set_within_digest(&d, "a", true), set_within_digest(&d, "b", false));
    let (code, doc) = json_of(&a, &a, &[]);
    assert_eq!(code, 0, "{doc}");
    assert_eq!(aspect(&doc, 0, "site (read)")["a"], "set");
    let w = aspect(&doc, 0, "site (read, within)");
    assert_eq!((w["a"].as_str(), w["b"].as_str(), w["verdict"].as_str()), (Some("within"), Some("within"), Some("same")));
    assert_eq!(aspect(&doc, 0, "skew (read, within)")["verdict"], "same");
    let (_, doc) = json_of(&a, &b, &[]);
    let w = aspect(&doc, 0, "site (read, within)");
    assert_eq!((w["a"].as_str(), w["b"].as_str(), w["verdict"].as_str()), (Some("within"), Some("none"), Some("different")));
    assert_eq!(aspect(&doc, 0, "site (read)")["verdict"], "same");
    assert!(doc["structure"]["differences"].as_u64().unwrap() >= 1, "{}", doc["structure"]);
}

/// A digest from before RC12, whose `within` site over several files had no set's verdicts, differs
/// in nothing from one of today of the same trace; and where one side reads the files as a set and the
/// other as a search, the site differs and the verdicts both have are compared.
#[test]
fn a_within_site_with_a_sets_verdicts_is_compared_with_one_without_and_with_a_set() {
    let d = crate::common::tmpdir("compare-tool", "within-set");
    let now = set_within_digest(&d, "now", true);
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&now).unwrap()).unwrap();
    let sites = doc["sites"].as_array_mut().unwrap();
    let w = sites.iter_mut().find(|s| s["kind"] == "within").unwrap().as_object_mut().unwrap();
    for k in ["epochs", "selection", "order", "shares", "size"] {
        assert!(w.remove(k).is_some(), "{k}");
    }
    w.insert("note".into(), json!("another"));
    let before = d.join("before.json");
    std::fs::write(&before, doc.to_string()).unwrap();
    for (a, b) in [(s(&before), now.as_str()), (now.as_str(), s(&before))] {
        let (code, doc) = json_of(a, b, &[]);
        assert_eq!((code, &doc["structure"]["differences"]), (0, &json!(0)), "{doc}");
    }
    // the set alone against the `within` alone
    let only = |name: &str, kind: &str| {
        let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&now).unwrap()).unwrap();
        doc["sites"].as_array_mut().unwrap().retain(|s| s["phase"] == "write" || s["kind"] == kind);
        let p = d.join(name);
        std::fs::write(&p, doc.to_string()).unwrap();
        s(&p).to_string()
    };
    let (_, doc) = json_of(&only("set.json", "set"), &only("within.json", "within"), &[]);
    assert_eq!(aspect(&doc, 0, "site (read)")["verdict"], "different");
    assert_eq!((aspect(&doc, 0, "size (read)")["verdict"].as_str(), aspect(&doc, 0, "shares (read)")["verdict"].as_str()), (Some("same"), Some("same")));
    assert_eq!(doc["structure"]["differences"], 1, "{doc}");
    assert!(!doc.to_string().contains("skew (read)"), "{doc}");
}

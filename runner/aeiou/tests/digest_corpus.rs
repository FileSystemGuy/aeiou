//! The digest of `aeiou-trace` (`DESIGN_REVIEW.md` §3.89, stages 2 and 3) against the golden corpus in
//! `tests/digest/`: every trace the Python digest's tests fed it on 2026-10-31
//! (`builder/tests/test_digest.py`, `test_objectlog.py`, `test_applications.py`,
//! `test_trace.py`), with every set of answers and options its document was made with and what
//! it made, and every document its text report was rendered from with the text. A
//! `digest-<hash>.json` names its input, a `trace-<hash>.in` (an strace, an exported trace
//! file, or an object-store log), and holds the arguments and the document or the refusal; a
//! `render-<hash>.json` holds a document and its report; an `interview-<hash>.json` (stage 3)
//! holds the lines typed, the records asked with (an `apps-<hash>.json`, the tree's files), and
//! what the interview said, asked, and made. The Python digest was the specification until the
//! port; these files keep it.
//!
//! What the port adds is not in the goldens and is set aside before the comparison: the
//! version (`aeiou_digest: 2`), the `metrics` section, each site's `facts`, and each template's
//! `space` (2026-11-02). One golden is regenerated for a decision since: `digest-6ec72e2c`, whose
//! object log has an upload never completed, closed at the log's end and not at 0, and its parts
//! positioned (`FS_API_SWEEP.md` S-32, S-29: a phase's `last` and the note
//! `shared_positions_resolved` the only difference), and its listing without a delimiter noted
//! `list_recursive` (S-33, the note the only difference). And every document whose trace prints
//! its calls' bytes or an `execve`'s lists, as strace does without the capture's
//! `-e verbose=!execve,execveat -s 0`, has the notes `buffer_contents_printed` and
//! `execve_arguments_printed` (2026-11-04, brief item 62, `DESIGN_REVIEW.md` §3.97), each
//! regenerated and checked by script to differ by those notes alone. And four for G24
//! (2026-12-17, `IO500_REGISTER.md`), a set's order a lane's over the paths' natural order,
//! each changed in one site's `order` alone: `digest-079a10b1` (one lane reading `s/0.npz` to
//! `s/11.npz` in order, `other` as text sorts them, now `sequential`), `digest-2897ac13`
//! (`idx/7.lst` then `12`, ascending now), `digest-27c0168b` and `digest-4b81fde5` (two lanes,
//! no pair across them), the last three `undecided` as before. And `digest-6ec72e2c` again
//! (2026-12-29): its request the store refused, an open that failed, is no longer an open left
//! open (the note `opens_not_closed` gone, its template's `opens` 4, not 5); and (2027-01-01, RC13) two of a
//! host's requests in flight at once noted (`requests_overlapping`, `requests_in_flight_most`, the only difference),
//! and `digest-612a4162`'s refusal names the buckets its log has.
//! And for RC5 (2026-12-30), a verdict decided only where chance would not give the like 5 % of the
//! time: `digest-d7c0e334` (two files read twice, `consume`, now undecided).
//! For an order that is a shuffle's or not: `digest-95d1d6f8` (the note's words) and `digest-e5755746`
//! (nineteen reads in a shuffled order, `other` for four steps of one, now `permuted`).
//! For a skew against the offsets there are, `uniform_share` alone (and the `settles` that says it) in
//! `digest-0f7d539c`, `1b1bc8db`, `36423885`, `48787559`, `7b409e4f`, `7ca4e344`, `8fef82b3`, `9e209ca2`,
//! `e7755973`, and `interview-5a9c32aa`.
//! For a size agreeing by chance, one or two repeats now undecided: `digest-064f4475`, `783ead1b`,
//! `d7c0e334` again, and `f2d33b97`.
//! For keys read before they were written in the same open: `digest-73c7d213` (`traced`, now undecided).
//! One thing the
//! port does differently: a template's ops with equal counts are listed by name in the report,
//! where the Python listed them in the order they first appeared, which a JSON object read back
//! does not keep; the comparison sorts both reports' op lists so.
use std::io::BufRead;
use std::path::PathBuf;

use aeiou::{applications, digest, interview};
use serde_json::{json, Value};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/digest")
}

fn cases(kind: &str) -> Vec<(String, Value)> {
    let mut names: Vec<String> = std::fs::read_dir(dir())
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".json").map(str::to_string))
        .filter(|n| n.starts_with(&format!("{kind}-")))
        .collect();
    names.sort();
    names.into_iter().map(|n| {
        let v = serde_json::from_str(&std::fs::read_to_string(dir().join(format!("{n}.json"))).unwrap()).unwrap();
        (n, v)
    }).collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn first_difference(g: &Value, w: &Value) -> String {
    first_line_differing(&serde_json::to_string_pretty(g).unwrap(), &serde_json::to_string_pretty(w).unwrap())
}

/// Where two texts first differ, for a failure's message.
fn first_line_differing(g: &str, w: &str) -> String {
    let at = g.lines().zip(w.lines()).position(|(a, b)| a != b).unwrap_or(0);
    format!("at line {at}:\n  got  {}\n  want {}", g.lines().nth(at).unwrap_or(""), w.lines().nth(at).unwrap_or(""))
}

/// The port's answer against the golden's: `Ok(Some(value))` when both made one, `Ok(None)`
/// when both refused alike (the JSON decoders word their messages differently, so for theirs
/// the line number is the contract), and `Err` with what differs otherwise.
fn against_golden<T>(name: &str, got: anyhow::Result<T>, refused: Option<&str>) -> Result<Option<T>, String> {
    match (got, refused) {
        (Ok(v), None) => Ok(Some(v)),
        (Err(e), Some(w)) => {
            let g = format!("{e:#}");
            let same = if w.contains("Expecting") { g.split(':').next() == w.split(':').next() } else { g == w };
            if same { Ok(None) } else { Err(format!("{name}: refused with {g:?}, the golden with {w:?}")) }
        }
        (Ok(_), Some(w)) => Err(format!("{name}: the golden refused it ({w}), the port did not")),
        (Err(e), None) => Err(format!("{name}: {e:#}")),
    }
}

#[test]
fn the_harness_says_where_and_how_the_port_differs_from_a_golden() {
    let refused = || -> anyhow::Result<i32> { Err(anyhow::anyhow!("line 3: bad")) };
    assert_eq!(against_golden("n", Ok(1), None), Ok(Some(1)));
    assert_eq!(against_golden("n", refused(), Some("line 3: bad")), Ok(None));
    assert_eq!(against_golden("n", refused(), Some("line 3: Expecting value")), Ok(None));
    assert_eq!(against_golden("n", refused(), Some("line 4: bad")), Err("n: refused with \"line 3: bad\", the golden with \"line 4: bad\"".into()));
    assert_eq!(against_golden("n", Ok(1), Some("no")), Err("n: the golden refused it (no), the port did not".into()));
    assert_eq!(against_golden("n", refused(), None), Err("n: line 3: bad".into()));
    assert_eq!(first_difference(&json!({"a": 1, "b": 2}), &json!({"a": 1, "b": 3})), "at line 2:\n  got    \"b\": 2\n  want   \"b\": 3");
    assert_eq!(first_line_differing("x\n", "x\n"), "at line 0:\n  got  x\n  want x");
}

/// A set's lanes set aside (G24, 2026-12-17): its order a lane's, with its step, its lanes, and
/// the merged order beside it, and how the lanes share it. A verdict that moved is the golden's.
fn without_lanes_of_sets(doc: &mut Value) {
    for s in doc["sites"].as_array_mut().unwrap() {
        // and a bulk write's writers of one path (G19, 2026-12-17); its verdict is the golden's
        if let Some(r) = s.get_mut("rewrite").and_then(Value::as_object_mut) {
            r.remove("writers");
        }
        if s["kind"] == "set" {
            assert!(s["shares"].is_object() && s["order"]["merged"].is_object(), "a set's shares and merged order");
            s.as_object_mut().unwrap().remove("shares");
            for k in ["step", "lanes", "merged"] {
                s["order"].as_object_mut().unwrap().remove(k);
            }
        }
    }
}

/// The document without what version 2 adds.
fn as_version_1(mut doc: Value) -> Value {
    assert_eq!(doc["aeiou_digest"], json!(2));
    assert!(doc["metrics"].is_object(), "a metrics section");
    doc["aeiou_digest"] = json!(1);
    doc.as_object_mut().unwrap().remove("metrics");
    for s in doc["sites"].as_array_mut().unwrap() {
        assert!(s["facts"].is_array(), "a site's facts");
        s.as_object_mut().unwrap().remove("facts");
    }
    without_lanes_of_sets(&mut doc);
    // a template's `space`, what its calls did to the space its files hold (2026-11-02,
    // `DESIGN_REVIEW.md` §3.92; `trace_tool.rs` holds it)
    for t in doc["templates"].as_array_mut().unwrap() {
        t.as_object_mut().unwrap().remove("space");
    }
    doc
}

#[test]
fn every_golden_digest_is_reproduced() {
    let cases = cases("digest");
    assert!(cases.len() >= 100, "the corpus is there");
    for (name, want) in &cases {
        let text = std::fs::read_to_string(dir().join(want["input"].as_str().unwrap())).unwrap();
        let args = &want["args"];
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let got = digest::analyze(&opener, &first, args["root"].as_str(), &strs(&args["exclude"]), args["cwd"].as_str(), &Default::default());
        let Some(an) = against_golden(name, got, want.get("error").and_then(Value::as_str)).unwrap() else { continue };
        let d = &want["document"];
        let o = digest::Opts {
            epochs: d.get("epochs").and_then(Value::as_i64).unwrap_or(1),
            candidates: d.get("candidates").and_then(Value::as_i64),
            paths: d.get("paths").and_then(Value::as_bool).unwrap_or(false),
        };
        let answers = d.get("answers").and_then(Value::as_array).cloned().unwrap_or_default();
        let doc = an.document(&o, &answers, d.get("by").and_then(Value::as_str), d.get("at").and_then(Value::as_str), d.get("application").unwrap_or(&Value::Null));
        let got = as_version_1(doc);
        assert!(got == want["want"], "{name}: differs from the golden {}", first_difference(&got, &want["want"]));
    }
}

/// A report with each template's ops listed by count and then by name.
fn ops_by_name(text: &str) -> String {
    text.lines()
        .map(|l| {
            let Some(at) = l.find("; ops ") else { return l.to_string() };
            let rest = &l[at + 6..];
            let end = rest.find(';').unwrap_or(rest.len());
            let mut ops: Vec<(i64, &str)> = rest[..end].split(", ").map(|kv| {
                let (k, v) = kv.rsplit_once(' ').unwrap();
                (-v.parse::<i64>().unwrap(), k)
            }).collect();
            ops.sort();
            let list: Vec<String> = ops.iter().map(|(n, k)| format!("{k} {}", -n)).collect();
            format!("{}; ops {}{}", &l[..at], list.join(", "), &rest[end..])
        })
        .map(|l| l + "\n")
        .collect()
}

#[test]
fn every_golden_report_is_reproduced() {
    let cases = cases("render");
    assert!(cases.len() >= 10, "the corpus is there");
    for (name, want) in &cases {
        let got = digest::render(&want["doc"]);
        let (g, w) = (ops_by_name(&got), ops_by_name(want["want"].as_str().unwrap()));
        assert!(g == w, "{name}: the report differs {}", first_line_differing(&g, &w));
    }
}

/// A console with the answers scripted, end of input once they run out.
struct Scripted {
    lines: std::collections::VecDeque<String>,
    said: Vec<String>,
    asked: Vec<String>,
}

impl interview::Console for Scripted {
    fn say(&mut self, text: &str) {
        self.said.push(text.to_string());
    }
    fn ask(&mut self, prompt: &str) -> Option<String> {
        self.asked.push(prompt.to_string());
        self.lines.pop_front()
    }
}

/// The application records a golden was asked with, written out as the tree they were.
fn records_of(name: &str, tag: &str) -> (crate::common::TempDir, applications::Records) {
    let files: std::collections::BTreeMap<String, String> = serde_json::from_str(&std::fs::read_to_string(dir().join(name)).unwrap()).unwrap();
    let d = crate::common::tmpdir("interview", tag);
    for (rel, text) in &files {
        let p = d.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    let r = applications::load(&d).unwrap();
    (d, r)
}

/// Every interview the Python's tests held (`builder/tests/test_digest.py`, recorded 2026-10-31
/// before the Python interview was cut): the lines typed, the records and the stated
/// application, and what it said, what it asked, the answers, and the document.
#[test]
fn every_golden_interview_is_reproduced() {
    let cases = cases("interview");
    assert!(cases.len() >= 25, "the corpus is there");
    for (name, want) in &cases {
        let text = std::fs::read_to_string(dir().join(want["input"].as_str().unwrap())).unwrap();
        let args = &want["args"];
        let first = text.lines().next().map(|l| format!("{l}\n")).unwrap_or_default();
        let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
        let an = digest::analyze(&opener, &first, args["root"].as_str(), &strs(&args["exclude"]), args["cwd"].as_str(), &Default::default()).unwrap();
        let held = want["apps"].as_str().map(|f| records_of(f, name));
        let o = &want["options"];
        let o = digest::Opts { epochs: o["epochs"].as_i64().unwrap(), candidates: o["candidates"].as_i64(), paths: o["paths"].as_bool().unwrap() };
        let mut io = Scripted { lines: strs(&want["lines"]).into(), said: vec![], asked: vec![] };
        let application = Some(want["application"].clone()).filter(|a| !a.is_null());
        let (mut doc, answers) = interview::interview(&an, &mut io, &o, want["by"].as_str().unwrap(), want["at"].as_str().unwrap(), held.as_ref().map(|(_, r)| r), application);
        without_lanes_of_sets(&mut doc);
        let w = &want["want"];
        assert_eq!(io.said, strs(&w["said"]), "{name}: said");
        assert_eq!(io.asked, strs(&w["asked"]), "{name}: asked");
        assert_eq!(Value::Array(answers), w["answers"], "{name}: answers");
        assert!(doc == w["document"], "{name}: the document differs from the golden {}", first_difference(&doc, &w["document"]));
    }
}

/// A set and a `within` site over the same files in one phase (RC12): the interview says the
/// `within` site's note before it asks anything of it, asks each site what it has, and writes the
/// `kind` where both have it, so that the answers file replayed makes the same document.
#[test]
fn an_interview_of_two_sites_of_a_phase_says_which_is_asked() {
    let (mut text, mut t) = (String::new(), 1_700_000_000.0f64);
    let mut call = |c: String| {
        text += &format!("100 {t:.6} {c} <0.000010>\n");
        t += 0.001;
    };
    for reads in [1, 16] {
        for i in 0..4 {
            let p = format!("/d/s/{i:04}.bin");
            call(format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>"));
            for k in 0..reads {
                call(format!("pread64(3<{p}>, \"x\"..., {n}, {}) = {n}", k * 7 % 16 * 4096, n = 65536 / reads));
            }
            call(format!("close(3<{p}>) = 0"));
        }
    }
    let first = format!("{}\n", text.lines().next().unwrap());
    let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
    let an = digest::analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
    let o = digest::Opts { epochs: 1, candidates: None, paths: false };
    // the set's two facts, the within site's four, and then every question's first answer
    let facts = ["100", "3", "", "50", "200", "4"];
    let lines = facts.iter().copied().chain(["1", ""].into_iter().cycle().take(40)).map(String::from).collect();
    let mut io = Scripted { lines, said: vec![], asked: vec![] };
    let (doc, answers) = interview::interview(&an, &mut io, &o, "tester", "2027-01-01", None, None);
    assert_eq!(doc["sites"].as_array().unwrap().iter().map(|s| s["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["set", "within"]);
    let at = |what: &str| io.said.iter().position(|l| l.contains(what)).unwrap_or_else(|| panic!("{what}: {:?}", io.said));
    assert!(at("note: 4 files, each opened 1 time(s), asked both as a search") < at("How many queries will the benchmark run, where"), "{:?}", io.said);
    assert!(io.said.iter().any(|l| l.contains("site 0 (within)") && l.ends_with("; selection undecided")), "{:?}", io.said);
    let projected = |i: usize| (doc["sites"][i]["projection"]["candidates"].as_i64(), doc["sites"][i]["projection"]["passes"].as_i64());
    assert_eq!((projected(0), projected(1)), ((Some(100), Some(3)), (Some(200), Some(4))));
    let kinds = |name: &str| answers.iter().filter(|a| a["fact"] == name || a["question"] == name).map(|a| a["kind"].as_str().unwrap_or("-")).collect::<Vec<_>>();
    assert_eq!((kinds("candidates"), kinds("selection"), kinds("requests"), kinds("memory")), (vec!["set", "within"], vec!["set", "within"], vec!["-"], vec!["-"]), "{answers:?}");
    assert_eq!((&doc["open"], &doc["rejected"]), (&json!([]), &json!([])));
    assert_eq!(an.document(&o, &answers, Some("tester"), Some("2027-01-01"), &Value::Null), doc);
}

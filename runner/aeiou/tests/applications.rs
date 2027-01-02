//! The application records (`applications/`, `DESIGN_REVIEW.md` §3.88, in Rust since §3.89
//! stage 3): what `aeiou-trace digest` knows about the applications whose traces it reads. Every
//! committed record is walked; the loader's refusals, the signature matching, the version
//! resolution, and the assertions a record makes are held to constructed trees (the Python
//! loader's tests, `builder/tests/test_applications.py`, ported).
use std::path::{Path, PathBuf};

use aeiou::applications::{self, Records};
use serde_json::{json, Map, Value};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../applications")
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            copy_tree(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

/// A copy of the committed records to break.
fn tree(tag: &str) -> (crate::common::TempDir, PathBuf) {
    let d = crate::common::tmpdir("applications", tag);
    let t = d.join("applications");
    copy_tree(&repo(), &t);
    (d, t)
}

fn edit(p: &Path, old: &str, new: &str) {
    let text = std::fs::read_to_string(p).unwrap();
    assert!(text.contains(old), "{old}");
    std::fs::write(p, text.replacen(old, new, 1)).unwrap();
}

fn names(r: &Records, found: Vec<(&applications::Application, &str)>) -> Vec<String> {
    let _ = r;
    found.into_iter().map(|(a, _)| a.name.clone()).collect()
}

/// Each path a template of its own, as identification takes them.
fn each(paths: &[&str]) -> Vec<(String, Vec<String>)> {
    paths.iter().map(|p| (p.to_string(), vec![p.to_string()])).collect()
}

/// The templates of IO500's toy run (`IO500_REGISTER.md`), each with two of its paths.
fn io500_templates() -> Vec<(String, Vec<String>)> {
    [
        ("ior-easy/ior_file_easy.{a:08}", ["ior-easy/ior_file_easy.00000000", "ior-easy/ior_file_easy.00000001"]),
        ("ior-hard/file", ["ior-hard/file", "ior-hard/file"]),
        ("mdtest-easy/test-dir.{a}-{b}", ["mdtest-easy/test-dir.0-0", "mdtest-easy/test-dir.0-0"]),
        ("mdtest-easy/test-dir.{a}-{b}/mdtest_tree.{c}.{d}", ["mdtest-easy/test-dir.0-0/mdtest_tree.0.0", "mdtest-easy/test-dir.0-0/mdtest_tree.1.0"]),
        ("mdtest-easy/test-dir.{a}-{b}/mdtest_tree.{c}.{d}/file.mdtest.{e}.{f}", ["mdtest-easy/test-dir.0-0/mdtest_tree.1.0/file.mdtest.0.0", "mdtest-easy/test-dir.0-0/mdtest_tree.1.0/file.mdtest.0.1"]),
        ("mdtest-hard/test-dir.{a}-{b}/mdtest_tree.{c}/file.mdtest.{d}.{e}", ["mdtest-hard/test-dir.0-0/mdtest_tree.0/file.mdtest.0.0", "mdtest-hard/test-dir.0-0/mdtest_tree.0/file.mdtest.1.0"]),
        ("mdworkbench/{a}_{b}/file-{c}", ["mdworkbench/0_0/file-0", "mdworkbench/1_0/file-0"]),
    ]
    .into_iter()
    .map(|(t, ps)| (t.to_string(), ps.iter().map(|p| p.to_string()).collect()))
    .collect()
}

#[test]
fn the_shipped_records_are_the_checkouts() {
    let shipped = applications::shipped();
    let checkout = applications::load(&repo()).unwrap();
    assert_eq!(shipped.apps.keys().collect::<Vec<_>>(), checkout.apps.keys().collect::<Vec<_>>());
    for (name, a) in &checkout.apps {
        let b = &shipped.apps[name];
        assert_eq!(a.records.iter().map(|r| &r.version).collect::<Vec<_>>(), b.records.iter().map(|r| &r.version).collect::<Vec<_>>(), "{name}");
        assert_eq!(a.signatures, b.signatures, "{name}");
    }
}

#[test]
fn every_committed_record_loads() {
    let r = applications::load(&repo()).unwrap();
    for name in ["milvus", "qdrant", "pytorch-dcp", "lmcache", "safetensors", "diskann", "faiss", "io500", "ior", "mdtest", "md-workbench", "pfind"] {
        assert!(r.apps.contains_key(name), "{name}");
    }
    for (name, a) in &r.apps {
        assert!(&a.name == name && ["library", "service", "managed", "program"].contains(&a.kind.as_str()) && !a.records.is_empty(), "{name}");
        for rec in &a.records {
            assert!(!rec.read.is_empty() && !rec.sources.is_empty(), "{name} {}", rec.version);
            for o in &rec.options {
                assert!(!o.choices.is_empty() && o.default.as_ref().is_none_or(|d| o.choices.contains(d)));
            }
        }
    }
    assert!(r.apps["faiss"].signatures.is_empty());
    assert_eq!(r.apps["pytorch-dcp"].mechanisms, ["checkpointing/dcp-save", "checkpointing/dcp-load"]);
    // IO500's four tools and its harness (brief item 88, addition 6): pfind makes no path and
    // md-workbench's are too plain to tell, so they are chosen from the list or stated
    assert!(r.apps["pfind"].signatures.is_empty() && r.apps["md-workbench"].signatures.is_empty());
    assert_eq!(r.apps["io500"].version_form.as_deref(), Some("IO500 names a release io500-scYY_vN; answer YY.N, 26.4 for io500-sc26_v4"));
    assert_eq!(r.apps["pytorch-dcp"].version_form, None);
    let v = |app: &str, x: &str| {
        let (rec, exact) = r.apps[app].resolve(Some(x));
        (rec.map(|r| r.version.clone()), exact)
    };
    assert_eq!(v("io500", "26.4"), (Some("26.4".into()), true));
    assert_eq!(v("ior", "4.1.0+dev"), (Some("4.1".into()), true));
    assert_eq!(v("pfind", "2026.6.11"), (Some("2026.6.11".into()), true));
}

#[test]
fn identification_by_path_signatures() {
    let r = applications::load(&repo()).unwrap();
    let found = r.identify(&each(&["ckpt/step_000001/__0_0.distcp", "ckpt/step_000001/.metadata"]));
    assert_eq!(found.iter().map(|(a, s)| (a.name.as_str(), *s)).collect::<Vec<_>>(), [("pytorch-dcp", "__*_*.distcp")]);
    assert_eq!(names(&r, r.identify(&each(&[".metadata"]))), ["pytorch-dcp"]); // a signature matches at the root too
    assert_eq!(names(&r, r.identify(&each(&["kv/meta-llama-Llama-3.1-8B-Instruct@1@0@3f2a9c0e1b7d4e6f@torch.bfloat16.pt"]))), ["lmcache"]);
    assert_eq!(names(&r, r.identify(&each(&["files/insert_log/1/2/3/4/5", "a/b/sift_disk.index"]))), ["diskann", "milvus"]);
    assert!(r.identify(&each(&["ivf/merged_index.ivfdata", "train/00000/sample_000000001.npz"])).is_empty());
    assert_eq!(names(&r, r.identify(&each(&["storage/collections/c/0/segments/u/vector_storage/0.dat"]))), ["qdrant"]);
    // the application that explains the most templates first, ties by name: IO500's run holds
    // mdtest's names, and IO500 explains all of them
    assert_eq!(names(&r, r.identify(&io500_templates())), ["io500", "mdtest"]);
    assert_eq!(names(&r, r.identify(&each(&["files/insert_log/1/2/3/4/5", "a/b/sift_disk.index", "c/d/sift_disk.index"]))), ["diskann", "milvus"]);
    assert_eq!(names(&r, r.identify(&each(&["files/insert_log/1/2/3/4/5", "files/insert_log/1/2/3/4/6", "a/b/sift_disk.index"]))), ["milvus", "diskann"]);
    // a template counts once however many of its paths match
    assert_eq!(names(&r, r.identify(&[("files/insert_log/{a}".into(), vec!["files/insert_log/1".into(), "files/insert_log/2".into()]), ("a/b/sift_disk.index".into(), vec!["a/b/sift_disk.index".into()])])), ["diskann", "milvus"]);
    // IOR and mdtest run on their own
    assert_eq!(names(&r, r.identify(&each(&["testFile.00000003"]))), ["ior"]);
    assert_eq!(names(&r, r.identify(&each(&["out/testFile"]))), ["ior"]);
    assert_eq!(names(&r, r.identify(&each(&["out/test-dir.0-0/mdtest_tree.0/file.mdtest.0.1"]))), ["mdtest"]);
}

/// What the IO500 record answers on IO500's templates: what the trace leaves open on the
/// laptop's captures (`IO500_REGISTER.md`, addition 6), each read in IO500's and IOR's source.
#[test]
fn the_io500_record_answers_what_its_trace_leaves_open() {
    let r = applications::load(&repo()).unwrap();
    let rec = &r.apps["io500"].records[0];
    let got: Vec<(String, String, String)> = rec
        .assertions(&Map::new(), &io500_templates())
        .iter()
        .map(|a| (a["template"].as_str().unwrap().to_string(), a["question"].as_str().unwrap().to_string(), a["answer"].as_str().unwrap().to_string()))
        .collect();
    let want = [
        ("ior-easy/ior_file_easy.{a:08}", "selection", "consume"),
        ("ior-easy/ior_file_easy.{a:08}", "order", "sequential"),
        ("ior-easy/ior_file_easy.{a:08}", "dependency", "independent"),
        ("ior-hard/file", "dependency", "independent"),
        ("mdtest-hard/test-dir.{a}-{b}/mdtest_tree.{c}/file.mdtest.{d}.{e}", "selection", "consume"),
        ("mdtest-hard/test-dir.{a}-{b}/mdtest_tree.{c}/file.mdtest.{d}.{e}", "order", "sequential"),
    ];
    assert_eq!(got, want.map(|(t, q, a)| (t.to_string(), q.to_string(), a.to_string())));
    // a backend the trace does not show: IO500's api option
    let mmap: Map<String, Value> = [("api".to_string(), json!("MMAP"))].into_iter().collect();
    assert_eq!(r.blind_spots(rec, &mmap).iter().map(|s| s["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["mmap"]);
    let s3: Map<String, Value> = [("api".to_string(), json!("an S3 backend"))].into_iter().collect();
    assert_eq!(r.blind_spots(rec, &s3).iter().map(|s| s["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["object"]);
    // mdtest on its own: its order follows -R
    let md = &r.apps["mdtest"].records[0];
    let t = each(&["out/test-dir.0-0/mdtest_tree.0/file.mdtest.0.1"]);
    let order = |choice: &str| {
        let o: Map<String, Value> = [("random".to_string(), json!(choice))].into_iter().collect();
        md.assertions(&o, &t).iter().filter(|a| a["question"] == "order").map(|a| a["answer"].as_str().unwrap().to_string()).collect::<Vec<_>>()
    };
    assert_eq!(order("in item order"), ["sequential"]);
    assert_eq!(order("shuffled (-R)"), ["permuted"]);
}

struct Scripted {
    lines: std::collections::VecDeque<String>,
    said: Vec<String>,
    asked: Vec<String>,
}

impl aeiou::interview::Console for Scripted {
    fn say(&mut self, text: &str) {
        self.said.push(text.to_string());
    }
    fn ask(&mut self, prompt: &str) -> Option<String> {
        self.asked.push(prompt.to_string());
        self.lines.pop_front()
    }
}

/// An IO500 trace is offered as IO500, its version asked in the form the record states, and the
/// record's answers given.
#[test]
fn an_io500_trace_is_identified_and_its_version_asked_in_its_form() {
    let mut text = String::new();
    let mut t = 0;
    for rank in 0..2 {
        for (path, flags) in [(format!("/d/ior-easy/ior_file_easy.{rank:08}"), "O_WRONLY|O_CREAT"), (format!("/d/mdtest-hard/test-dir.0-0/mdtest_tree.0/file.mdtest.{rank}.0"), "O_WRONLY|O_CREAT")] {
            let pid = 100 + rank;
            t += 1;
            text += &format!("{pid} 1700000000.{t:06} openat(AT_FDCWD</d>, \"{path}\", {flags}, 0664) = 3<{path}> <0.000010>\n");
            t += 1;
            text += &format!("{pid} 1700000000.{t:06} pwrite64(3<{path}>, \"x\"..., 4096, 0) = 4096 <0.000010>\n");
            t += 1;
            text += &format!("{pid} 1700000000.{t:06} close(3<{path}>) = 0 <0.000005>\n");
        }
    }
    let first = format!("{}\n", text.lines().next().unwrap());
    let opener = || -> std::io::Result<Box<dyn std::io::BufRead + '_>> { Ok(Box::new(text.as_bytes())) };
    let an = aeiou::digest::analyze(&opener, &first, Some("/d"), &[], None, &Default::default()).unwrap();
    let r = applications::load(&repo()).unwrap();
    let mut io = Scripted { lines: ["1", "26.4", "1"].map(String::from).into(), said: vec![], asked: vec![] };
    let o = aeiou::digest::Opts { epochs: 1, candidates: None, paths: false };
    let (doc, answers) = aeiou::interview::interview(&an, &mut io, &o, "tester", "2026-12-17", Some(&r), None);
    assert!(io.said.iter().any(|l| l.starts_with("This trace looks like IO500 (a path matched ")), "{:?}", io.said);
    assert_eq!(io.asked[1], "which version of IO500? (IO500 names a release io500-scYY_vN; answer YY.N, 26.4 for io500-sc26_v4; Enter for don't know): ");
    assert_eq!(doc["application"]["name"], "io500");
    assert_eq!(doc["application"]["exact"], true);
    assert_eq!(doc["application"]["options"]["api"], "POSIX");
    assert!(answers.iter().all(|a| a["by"].as_str().unwrap().starts_with("IO500 26.4 record")), "{answers:?}");
}

#[test]
fn version_resolution() {
    let r = applications::load(&repo()).unwrap();
    let dcp = &r.apps["pytorch-dcp"];
    let v = |x: Option<&str>| {
        let (rec, exact) = dcp.resolve(x);
        (rec.map(|r| r.version.clone()), exact)
    };
    assert_eq!(v(Some("2.14.1")), (Some("2.14".into()), true));
    assert_eq!(v(Some("2.15.0")), (Some("2.14".into()), true)); // no `until`: the record claims every later version until one says otherwise
    assert_eq!(v(Some("2.9")), (None, false)); // below the lowest record: nothing claims it
    assert_eq!(v(None), (Some("2.14".into()), false)); // unknown: the newest record, as a suggestion
    assert_eq!(v(Some("two")), (Some("2.14".into()), false));
    assert_eq!(applications::version_key("3.0.3"), Some(vec![3, 0, 3]));
    assert_eq!(applications::version_key("v1.20.0"), Some(vec![1, 20, 0]));
    assert_eq!(applications::version_key("1.20rc1"), Some(vec![1, 20]));
    assert_eq!(applications::version_key(" 2.1. "), Some(vec![2, 1]));
    assert_eq!(applications::version_key("latest"), None);
    assert_eq!(applications::version_key(""), None);
}

#[test]
fn a_range_with_an_end_and_the_nearest_lower_record() {
    let (_d, t) = tree("range");
    edit(&t.join("pytorch-dcp/2.14.toml"), "from = \"2.14\"\n", "from = \"2.14\"\nuntil = \"2.15\"\n");
    std::fs::write(t.join("pytorch-dcp/2.16.toml"), "from = \"2.16\"\nread = \"2026-10-29\"\nsources = [\"x\"]\n").unwrap();
    let r = applications::load(&t).unwrap();
    let dcp = &r.apps["pytorch-dcp"];
    assert_eq!(dcp.records.iter().map(|r| r.version.as_str()).collect::<Vec<_>>(), ["2.14", "2.16"]);
    let v = |x: Option<&str>| {
        let (rec, exact) = dcp.resolve(x);
        (rec.map(|r| r.version.clone()), exact)
    };
    assert_eq!(v(Some("2.14.9")), (Some("2.14".into()), true));
    assert_eq!(v(Some("2.15.2")), (Some("2.14".into()), false)); // between the ranges: the nearest lower, downgraded
    assert_eq!(v(Some("2.16")), (Some("2.16".into()), true));
    assert_eq!(v(None), (Some("2.16".into()), false));
}

/// A version is the same with its trailing zeros as without (RC5, 2026-12-30): `milvus@3` had
/// no record, 3.0 being "above" it, and a record's `until` of 4.0 held version 4.
#[test]
fn a_version_is_the_same_without_its_trailing_zeros() {
    let r = applications::load(&repo()).unwrap();
    let v = |app: &str, x: &str| {
        let (rec, exact) = r.apps[app].resolve(Some(x));
        (rec.map(|r| r.version.clone()), exact)
    };
    for x in ["3", "3.0", "3.0.0", "v3"] {
        assert_eq!(v("milvus", x), (Some("3.0".into()), true), "{x}");
    }
    assert_eq!(v("milvus", "2"), (None, false));
    let (_d, root) = tree("zeros");
    let p = root.join("pytorch-dcp/2.14.toml");
    let text = std::fs::read_to_string(&p).unwrap();
    std::fs::write(&p, text.replacen("from = \"2.14\"", "from = \"2.14\"\nuntil = \"3.0\"", 1)).unwrap();
    let r = applications::load(&root).unwrap();
    let dcp = &r.apps["pytorch-dcp"];
    assert_eq!((dcp.resolve(Some("2.99")).1, dcp.resolve(Some("3")).1, dcp.resolve(Some("3.0.0")).1), (true, false, false));
}

#[test]
fn records_are_refused_with_every_problem_named() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("milvus/application.toml", "kind = \"service\"", "kind = \"cloud\"", "kind must be one of library, service, managed, program"),
        ("milvus/application.toml", "name = \"milvus\"", "name = \"milvus\"\nversion_form = 3", "version_form must be a string"),
        ("milvus/application.toml", "name = \"milvus\"", "name = \"milvos\"", "name must be the directory's, milvus"),
        ("milvus/application.toml", "display = \"Milvus\"\n", "", "display is required"),
        ("milvus/application.toml", "signatures = [", "signatures = \"x\"\nold = [", "signatures must be a list of strings"),
        ("milvus/3.0.toml", "from = \"3.0\"", "from = \"3.1\"", "from must be the file's stem, 3.0"),
        ("milvus/3.0.toml", "from = \"3.0\"\n", "from = \"3.0\"\nuntil = \"2.9\"\n", "until must be above from"),
        ("milvus/3.0.toml", "default = \"in-memory index\"", "default = \"GPU index\"", "option index: default must be one of its choices"),
        ("milvus/3.0.toml", "\"memory-mapped\" = \"mmap\"", "\"memory-mapped\" = \"swap\"", "option mmap_vector_field: blind spot swap is not in applications/attributes.toml"),
        ("milvus/3.0.toml", "\"memory-mapped\" = \"mmap\"", "\"mapped\" = \"mmap\"", "option mmap_vector_field: blind spot for a choice it does not have, mapped"),
        ("milvus/3.0.toml", "confidence = \"medium\"", "confidence = \"guess\"", "confidence must be high or medium"),
        ("milvus/3.0.toml", "kind = \"object\"", "kind = \"network\"", "blind spot network is not in applications/attributes.toml"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"", "question = \"colour\"", "assert 1: question must be one of selection, size, order"),
        ("pytorch-dcp/2.14.toml", "answer = \"per-path\"", "answer = \"huge\"", "assert 1: answer must be one of per-path, drawn"),
        ("pytorch-dcp/2.14.toml", "template = \"__*_*.distcp\"\n", "template = \"__*_*.distcp\"\nwhen = { option = \"sync\", choice = \"fsync on\" }\n", "assert 1: when names no option of the record, sync"),
        ("pytorch-dcp/2.14.toml", "template = \"__*_*.distcp\"\n", "template = \"__*_*.distcp\"\nwhen = { option = \"sync_files\", choice = \"maybe\" }\n", "assert 1: when names no choice of option sync_files, maybe"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"\nanswer = \"per-path\"", "fact = \"passes\"\nvalue = \"four\"", "assert 1: value must be a whole number of at least 1"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"\nanswer = \"per-path\"", "fact = \"passes\"\nvalue = 0", "assert 1: value must be a whole number of at least 1"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"\nanswer = \"per-path\"", "fact = \"sizes\"\nvalue = 4", "assert 1: fact must be one of candidates, passes"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"\nanswer = \"per-path\"", "extra = \"nothing\"", "assert 1: either fact and value or question and answer"),
        ("pytorch-dcp/2.14.toml", "question = \"size\"", "kind = \"keyed\"\nquestion = \"size\"", "assert 1: kind must be one of set, within"),
        ("pytorch-dcp/2.14.toml", "read = \"2026-10-29\"\n", "", "read is required"),
        ("pytorch-dcp/2.14.toml", "sources = [", "sources = \"x\"\nold = [", "sources must be a non-empty list of strings"),
        ("pytorch-dcp/2.14.toml", "name = \"sync_files\"\n", "", "option 2: name and question are required"),
        ("pytorch-dcp/2.14.toml", "choices = [\"fsync on\", \"fsync off\"]", "choices = [\"fsync on\"]", "option sync_files: choices must be a list of at least two strings"),
        ("safetensors/0.8.toml", "confidence = \"high\"", "confidence = \"sure\"", "blind spot 1: confidence must be high or medium"),
        ("pytorch-dcp/2.14.toml", "template = \"__*_*.distcp\"\n", "", "assert 1: template is required"),
        (
            "pytorch-dcp/2.14.toml",
            "source = \"workloads/checkpointing/dcp-load/kit/params.py (the plan read from .metadata)\"\nconfidence = \"high\"\n",
            "source = \"x\"\n",
            "assert 1: confidence must be high or medium",
        ),
        ("milvus/application.toml", "name = \"milvus\"", "name = = \"milvus\"", "TOML"),
        ("pytorch-dcp/2.14.toml", "sources = [", "sources = [[", "TOML"),
    ];
    for (i, (file, old, new, message)) in cases.iter().enumerate() {
        let (_d, t) = tree(&format!("refused-{i}"));
        edit(&t.join(file), old, new);
        let e = format!("{:#}", applications::load(&t).err().unwrap_or_else(|| panic!("{file}: {new} was accepted")));
        assert!(e.contains(message), "{file}: want {message}, got {e}");
        assert!(e.lines().any(|l| l.starts_with(&format!("{file}: "))), "{file} named: {e}");
    }
    // every problem at once, one a line
    let (_d, t) = tree("several");
    edit(&t.join("milvus/application.toml"), "kind = \"service\"", "kind = \"cloud\"");
    edit(&t.join("pytorch-dcp/2.14.toml"), "read = \"2026-10-29\"\n", "");
    let e = format!("{:#}", applications::load(&t).err().unwrap());
    // the record refused leaves its application none, which is said too
    assert_eq!(e.lines().collect::<Vec<_>>(), ["milvus/application.toml: kind must be one of library, service, managed, program", "pytorch-dcp/2.14.toml: read is required", "pytorch-dcp: no <version>.toml"]);
}

#[test]
fn a_directory_without_a_record_or_a_stray_file_is_refused() {
    let (_d, t) = tree("stray");
    std::fs::create_dir(t.join("nothing")).unwrap();
    assert!(format!("{:#}", applications::load(&t).err().unwrap()).contains("nothing: no application.toml"));
    std::fs::remove_dir(t.join("nothing")).unwrap();
    std::fs::write(t.join("milvus/notes.txt"), "x").unwrap();
    assert!(format!("{:#}", applications::load(&t).err().unwrap()).contains("milvus/notes.txt: not application.toml or a <version>.toml"));
    std::fs::remove_file(t.join("milvus/notes.txt")).unwrap();
    std::fs::create_dir(t.join("empty")).unwrap();
    std::fs::write(t.join("empty/application.toml"), "name = \"empty\"\ndisplay = \"E\"\nkind = \"library\"\nsummary = \"s\"\n").unwrap();
    assert!(format!("{:#}", applications::load(&t).err().unwrap()).contains("empty: no <version>.toml"));
    std::fs::remove_dir_all(t.join("empty")).unwrap();
    std::fs::remove_file(t.join("attributes.toml")).unwrap();
    assert!(format!("{:#}", applications::load(&t).err().unwrap()).contains("attributes.toml"));
    let absent = t.parent().unwrap().join("absent");
    assert_eq!(format!("{:#}", applications::load(&absent).err().unwrap()), format!("{}: no such directory of application records", absent.display()));
}

#[test]
fn assertions_and_blind_spots_of_a_record() {
    let (_d, t) = tree("assert");
    let p = t.join("pytorch-dcp/2.14.toml");
    let text = std::fs::read_to_string(&p).unwrap();
    std::fs::write(
        &p,
        text + "\n[[assert]]\ntemplate = \"__*_*.distcp\"\nfact = \"passes\"\nvalue = 3\nnote = \"only when fsync is off\"\nsource = \"made up for the test\"\nconfidence = \"medium\"\nwhen = { option = \"sync_files\", choice = \"fsync off\" }\n",
    )
    .unwrap();
    let r = applications::load(&t).unwrap();
    let rec = &r.apps["pytorch-dcp"].records[0];
    let templates = vec![
        ("ckpt/step_{a:06}/__{b}_0.distcp".to_string(), vec!["ckpt/step_000001/__0_0.distcp".to_string(), "ckpt/step_000001/__1_0.distcp".to_string()]),
        ("ckpt/step_{a:06}/.metadata".to_string(), vec!["ckpt/step_000001/.metadata".to_string()]),
    ];
    let got = rec.assertions(&Map::new(), &templates);
    assert_eq!(
        Value::Array(got),
        json!([
            {"template": "ckpt/step_{a:06}/__{b}_0.distcp", "question": "size", "answer": "per-path",
             "note": "a rank's shard holds the bytes of its plan's items; the bytes are a property of the file, the same at every load",
             "by": "PyTorch Distributed Checkpoint 2.14 record, read 2026-10-29 (high confidence)", "source": "workloads/checkpointing/dcp-load/kit/params.py (the plan read from .metadata)"},
            {"template": "ckpt/step_{a:06}/__{b}_0.distcp", "question": "label", "answer": "checkpoint",
             "note": "the shards are a training job's state, saved to survive a failure and loaded to resume",
             "by": "PyTorch Distributed Checkpoint 2.14 record, read 2026-10-29 (high confidence)", "source": "https://docs.pytorch.org/docs/stable/distributed.checkpoint.html"},
        ])
    );
    let off: Map<String, Value> = [("sync_files".to_string(), json!("fsync off"))].into_iter().collect();
    let got = rec.assertions(&off, &templates);
    assert_eq!(got.iter().map(|a| a.get("fact").or(a.get("question")).unwrap().as_str().unwrap()).collect::<Vec<_>>(), ["size", "label", "passes"]);
    assert_eq!(got[2]["value"], json!(3));
    assert!(got[2]["by"].as_str().unwrap().contains("medium confidence"));
    assert!(rec.assertions(&Map::new(), &[("other/{a}.bin".into(), vec!["other/1.bin".into()])]).is_empty());
    let milvus = &r.apps["milvus"].records[0];
    let chosen: Map<String, Value> = [("mmap_vector_field".to_string(), json!("memory-mapped")), ("mmap_vector_index".to_string(), json!("loaded into memory"))].into_iter().collect();
    let spots = r.blind_spots(milvus, &chosen);
    assert_eq!(spots.iter().map(|s| (s["kind"].as_str().unwrap(), s.get("option").and_then(Value::as_str))).collect::<Vec<_>>(), [("object", None), ("mmap", Some("mmap_vector_field"))]);
    assert!(spots[1]["note"].as_str().unwrap().starts_with("the application maps its files"));
    assert_eq!(milvus.provenance(), "Milvus 3.0 record, read 2026-10-29");
}

/// An assertion may name the kind of the site it is of (RC12), where a template's reads are two.
#[test]
fn an_assertion_names_the_kind_of_its_site() {
    let (_d, t) = tree("kind");
    edit(&t.join("pytorch-dcp/2.14.toml"), "question = \"size\"", "kind = \"within\"\nquestion = \"size\"");
    let r = applications::load(&t).unwrap();
    let got = r.apps["pytorch-dcp"].records[0].assertions(&Map::new(), &each(&["ckpt/__0_0.distcp"]));
    assert_eq!(got.iter().map(|a| a.get("kind").cloned()).collect::<Vec<_>>()[0], Some(json!("within")), "{got:?}");
    assert!(got[1..].iter().all(|a| a.get("kind").is_none()), "{got:?}");
}

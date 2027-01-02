//! The `aeiou-trace` binary (`DESIGN_REVIEW.md` §3.89): its usage errors in the suite's frame
//! (`runner/REFERENCE.md` §15), what `metrics` and `export` print and write, standard input, the
//! failures that name the file, and `compare`'s command line. What the
//! calls become is `strace_corpus.rs`'s; these are the command line's.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_aeiou-trace")
}

fn tool(args: &[&str]) -> Output {
    Command::new(bin()).args(args).env_remove("AEIOU_PYTHON").output().unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/strace").join(name)
}

fn golden(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(&format!("{name}.json"))).unwrap()).unwrap()
}

fn tmp(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("trace-tool", tag)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn usage_errors_list_every_missing_argument_in_the_frame() {
    let o = tool(&[]);
    assert_eq!(o.status.code(), Some(2));
    let (_, err) = text(&o);
    assert!(err.starts_with("aeiou-trace: the following required arguments were not provided:\n  <COMMAND>  one of metrics, export, compare, digest, capture\n"), "{err}");
    assert!(err.contains("\n\nUsage: aeiou-trace <COMMAND> [ARGS]...\n\nFor more information, try 'aeiou-trace --help'.\n"), "{err}");

    let (_, err) = text(&tool(&["export"]));
    assert!(err.starts_with("aeiou-trace export: the following required arguments were not provided:"), "{err}");
    for want in ["<TRACE>", "--root <DIR>", "-o <FILE>"] {
        assert!(err.contains(want), "{want}: {err}");
    }
    let (_, err) = text(&tool(&["metrics"]));
    assert!(err.contains("<TRACE>") && err.contains("Usage: aeiou-trace metrics [OPTIONS] <TRACE>"), "{err}");

    // the parser's own errors, reframed
    let o = tool(&["metrics", "x", "--frob"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.starts_with("aeiou-trace metrics: unexpected argument '--frob'"), "{}", text(&o).1);
    let o = tool(&["metrics", "x", "--chain-gap-us", "nan"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("Usage: aeiou-trace metrics"), "{}", text(&o).1);
    let f = fixture("export-0070bb6a.in");
    let o = tool(&["metrics", s(&f), "--root", "/d", "--metrics-block", "0"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.starts_with("aeiou-trace metrics: --metrics-block must be at least 1"), "{}", text(&o).1);
    // an strace needs a root; an exported file does not
    let o = tool(&["metrics", s(&f)]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--root <DIR>") && text(&o).1.contains("needed for an strace"), "{}", text(&o).1);

    let (out, _) = text(&tool(&["--version"]));
    assert_eq!(out.trim(), format!("aeiou-trace {}", env!("CARGO_PKG_VERSION")));
    let (out, _) = text(&tool(&["export", "--help"]));
    assert!(out.contains("--exclude <GLOB>") && out.contains("Usage: aeiou-trace export [OPTIONS] --root <DIR> -o <FILE> <TRACE>"), "{out}");
}

#[test]
fn metrics_print_the_document_or_write_it_and_say_so() {
    let f = fixture("export-0070bb6a.in");
    let want = golden("export-0070bb6a");
    let o = tool(&["metrics", s(&f), "--root", "/d"]);
    assert!(o.status.success(), "{:?}", text(&o));
    let mut got: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(got["trace"], s(&f));
    got.as_object_mut().unwrap().remove("trace");
    assert_eq!(got, want["metrics"]);

    let d = tmp("metrics-o");
    let out = d.join("m.json");
    let o = tool(&["metrics", s(&f), "--root", "/d/", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let (said, _) = text(&o);
    let t = &want["metrics"]["total"];
    assert!(said.starts_with(&format!("{} ops under /d: read {} bytes, wrote {} bytes; 1 thread(s); {}", t["ops"], t["bytes_read"], t["bytes_written"], out.display())), "{said}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(doc["total"], want["metrics"]["total"]);

    // standard input, an strace
    let mut child = Command::new(bin()).args(["metrics", "-", "--root", "/d"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&std::fs::read(&f).unwrap()).unwrap();
    let o = child.wait_with_output().unwrap();
    assert!(o.status.success());
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["total"], want["metrics"]["total"]);
    assert_eq!(doc["trace"], "-");
}

/// Standard input is kept in a file with no name, so nothing is left of it however the tool
/// ends (RC2, 2026-12-29): a reader that went away ended it by an exit that ran no destructor,
/// and a copy of the whole trace stayed in the temporary directory.
#[test]
fn nothing_of_a_piped_trace_is_left_when_its_reader_goes() {
    let d = tmp("spool");
    let mut child = Command::new(bin()).args(["metrics", "-", "--root", "/d"]).env("TMPDIR", d.join("")).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    drop(child.stdout.take());
    child.stdin.take().unwrap().write_all(npz_strace(&["a.bin", "b.bin"]).as_bytes()).unwrap();
    let o = child.wait_with_output().unwrap();
    assert_eq!(o.status.code(), Some(141), "{}", text(&o).1);
    let left: Vec<_> = std::fs::read_dir(&*d).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn export_writes_the_file_and_its_sha256_and_reads_back_as_the_strace() {
    let f = fixture("export-0070bb6a.in");
    let want = golden("export-0070bb6a");
    let d = tmp("export");
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&f), "--root", "/d", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let (said, _) = text(&o);
    let h = &want["export"]["header"];
    assert!(said.starts_with(&format!("{} line(s) on {} lane(s), {} open(s), 3 path(s) created under /d; {}\nsha256 ", h["lines"], h["lanes"], h["opens"], out.display())), "{said}");
    let bytes = std::fs::read(&out).unwrap();
    use sha2::{Digest, Sha256};
    let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    assert!(said.contains(&format!("sha256 {sha}")), "{said}");
    let lines: Vec<Value> = bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()).map(|l| serde_json::from_slice(l).unwrap()).collect();
    assert_eq!(lines[0], *h);
    assert_eq!(lines[1..], want["export"]["events"].as_array().unwrap()[..]);
    assert_eq!(std::fs::read_dir(&*d).unwrap().count(), 1, "nothing left beside the file");

    // the file's metrics are the strace's, read as a trace file
    let o = tool(&["metrics", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["source"], "trace");
    assert_eq!(doc["total"]["request_size"], want["metrics"]["total"]["request_size"]);
}

#[test]
fn nothing_counted_is_a_failure_naming_why_and_writes_nothing() {
    let f = fixture("export-0070bb6a.in");
    let d = tmp("nothing");
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&f), "--root", "/elsewhere", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(1));
    let (_, err) = text(&o);
    assert!(err.starts_with(&format!("aeiou-trace export: {}: no call under --root /elsewhere (", s(&f))), "{err}");
    assert!(err.contains("check --root against the paths the trace shows") && err.contains(&format!("{} not written", out.display())), "{err}");
    assert!(!out.exists());
    assert_eq!(std::fs::read_dir(&*d).unwrap().count(), 0);
    // what else left the calls out is named, where --root is right (RC4 review)
    for (more, want) in [(&["--exclude", "*"][..], "--root, with --exclude, against"), (&["--instance-root", "999999999"], "--root, with --instance-root, against")] {
        let o = tool(&[&["metrics", s(&f), "--root", "/"][..], more].concat());
        assert!(o.status.code() == Some(1) && text(&o).1.contains(want), "{:?}", text(&o));
    }

    let o = tool(&["metrics", s(&f), "--root", "/elsewhere"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("no call under --root /elsewhere"), "{}", text(&o).1);

    // not an strace at all
    let junk = d.join("junk.txt");
    std::fs::write(&junk, "hello\nworld\n").unwrap();
    let o = tool(&["metrics", s(&junk), "--root", "/d"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("(2 line(s) read, 0 parsed as strace calls): not an strace"), "{}", text(&o).1);

    // a trace file with no line, and one that is not JSON
    let empty = d.join("e.jsonl");
    std::fs::write(&empty, "{\"aeiou_trace\":1,\"root\":\"/d\"}\n").unwrap();
    let o = tool(&["metrics", s(&empty)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.ends_with("a trace file with no call in it\n"), "{}", text(&o).1);
    std::fs::write(&empty, "{\"aeiou_trace\":1,\"root\":\"/d\"}\nnot json\n").unwrap();
    let o = tool(&["metrics", s(&empty)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains(": line 2: "), "{}", text(&o).1);

    // a file that is not there, and an output that cannot be written
    let o = tool(&["metrics", "/no/such/trace", "--root", "/d"]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(text(&o).1, "aeiou-trace metrics: /no/such/trace: No such file or directory (os error 2)\n");
    let o = tool(&["metrics", s(&f), "--root", "/d", "-o", "/no/such/dir/m.json"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.starts_with("aeiou-trace metrics: /no/such/dir/m.json: No such file or directory"), "{}", text(&o).1);
    let o = tool(&["export", s(&f), "--root", "/d", "-o", "/no/such/dir/t.jsonl"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("/no/such/dir/t.jsonl: No such file or directory"), "{}", text(&o).1);
}

#[test]
fn object_logs_take_one_bucket_root() {
    let f = fixture("objectlog-2e5ae1d9.in");
    let want = golden("objectlog-2e5ae1d9");
    let o = tool(&["metrics", s(&f)]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--root <BUCKET[/PREFIX]>") && text(&o).1.contains("needed for an object log (minio-audit)"), "{}", text(&o).1);
    let o = tool(&["metrics", s(&f), "--root", "a", "--root", "b"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("an object log takes one --root BUCKET[/PREFIX], not 2"), "{}", text(&o).1);
    let o = tool(&["metrics", s(&f), "--root", "a-bucket/files"]);
    assert!(o.status.success(), "{:?}", text(&o));
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["total"], want["metrics"]["total"]);
    let o = tool(&["metrics", s(&f), "--root", "no-such-bucket"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("no request under --root no-such-bucket ("), "{}", text(&o).1);
    // the endpoint's URL, as the capture took it, is no bucket's name (RC5: "no request under" it, and no more)
    for sub in ["metrics", "digest"] {
        let o = tool(&[sub, s(&f), "--root", "s3://a-bucket/files", "-o", "/dev/null"]);
        assert_eq!(o.status.code(), Some(1));
        assert!(text(&o).1.contains("--root s3://a-bucket/files: an object log's root is BUCKET[/PREFIX], not the endpoint's URL: --root a-bucket/files"), "{sub}: {}", text(&o).1);
    }

    let d = tmp("objectlog");
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&f), "--root", "/a-bucket/files/", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let first: Value = serde_json::from_str(std::fs::read_to_string(&out).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(first, want["export"]["header"]);
    let o = tool(&["export", s(&f), "--root", "no-such-bucket", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("no request under --root no-such-bucket"), "{}", text(&o).1);
}

/// `--exclude` keeps a path out whatever the input is (RC2, 2026-12-29): on an exported file and
/// an object log it was read and ignored, the names it was to keep back in the output. And
/// `metrics` refuses for a file what `digest` does: another root, the options of an strace alone.
#[test]
fn exclude_and_the_refusals_hold_for_every_input() {
    let d = tmp("exclude");
    let entry = |ms: u32, api: &str, object: &str| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "incoming", "api": {{"name": "{api}", "bucket": "b", "object": "{object}", "statusCode": 200, "rx": 0, "tx": 100, "timeToResponseInNS": "1000000"}}, "remotehost": "10.0.0.5:1"}}"#
        )
    };
    let log = d.join("audit.log");
    std::fs::write(&log, [entry(10, "GetObject", "p/x"), entry(20, "GetObject", "p/secret/a"), entry(30, "NewMultipartUpload", "p/secret/m"), entry(40, "CompleteMultipartUpload", "p/secret/m"), entry(50, "HeadObject", "p/x")].join("\n") + "\n").unwrap();
    let (all, some) = (d.join("all.jsonl"), d.join("some.jsonl"));
    let exclude = ["--exclude", "p/secret/*"];
    let run = |args: &[&str]| {
        let o = tool(args);
        assert_eq!(o.status.code(), Some(0), "{args:?}: {}", text(&o).1);
        text(&o).0
    };
    run(&["export", s(&log), "--root", "b", "-o", s(&all)]);
    run(&["export", s(&log), "--root", "b", exclude[0], exclude[1], "-o", s(&some)]);
    assert!(std::fs::read_to_string(&all).unwrap().contains("p/secret/m"));
    let kept = std::fs::read_to_string(&some).unwrap();
    assert!(!kept.contains("secret") && kept.lines().count() == 5, "{kept}");
    // the log and the exported file, digested and measured under the option: the same calls
    let no_trace = |t: &str| {
        let mut v: Value = serde_json::from_str(t).unwrap();
        for k in ["trace", "trace_sha256", "source", "notes", "metrics"] {
            v.as_object_mut().unwrap().remove(k);
        }
        v
    };
    let want = run(&["digest", s(&some), "--no-questions"]);
    for input in [vec!["digest", s(&log), "--root", "b", "--no-questions"], vec!["digest", s(&all), "--root", "b", "--no-questions"]] {
        let got = run(&[&input[..], &exclude[..]].concat());
        assert!(!got.contains("secret"), "{got}");
        assert_eq!(no_trace(&got), no_trace(&want), "{input:?}");
    }
    let total = |t: &str| serde_json::from_str::<Value>(t).unwrap()["total"].clone();
    let want = total(&run(&["metrics", s(&some)]));
    for input in [vec!["metrics", s(&log), "--root", "b"], vec!["metrics", s(&all)]] {
        assert_eq!(total(&run(&[&input[..], &exclude[..]].concat())), want, "{input:?}");
    }
    for cmd in ["metrics", "digest"] {
        let o = tool(&[cmd, s(&all), "--exclude", "*"]);
        assert_eq!((o.status.code(), text(&o).1), (Some(1), format!("aeiou-trace {cmd}: {}: a trace file with no call in it that --exclude leaves\n", s(&all))));
    }

    // an exported file is of one root, and the process tree and the rounds' ends an strace's
    let o = tool(&["metrics", s(&all), "--root", "b", "--root", "/nowhere"]);
    assert_eq!((o.status.code(), text(&o).1), (Some(1), format!("aeiou-trace metrics: {}: an exported trace file carries its root (b); --root /nowhere is not it\n", s(&all))));
    for (input, root) in [(&all, None), (&log, Some("b"))] {
        for opt in [["--instance-root", "7"], ["--chain-gap-us", "10"]] {
            let mut args = vec!["metrics", s(input), opt[0], opt[1]];
            args.extend(root.iter().flat_map(|r| ["--root", r]));
            let o = tool(&args);
            assert_eq!(o.status.code(), Some(2), "{args:?}");
            assert!(text(&o).1.starts_with(&format!("aeiou-trace metrics: {}: only an strace", opt[0])), "{}", text(&o).1);
        }
    }
}

/// What an object request answered is what its export says (`FS_API_SWEEP.md` S-16): a GET
/// answered 304 Not Modified looked at the object and read none of it, a `stat` that succeeded,
/// not EIO; a CompleteMultipartUpload or AbortMultipartUpload that failed is a close that
/// failed, and a failed abort removes nothing.
#[test]
fn an_object_request_s_answer_is_its_export_s() {
    let entry = |ms: u32, api: &str, object: &str, code: u32| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "incoming", "api": {{"name": "{api}", "bucket": "b", "object": "{object}", "statusCode": {code}, "rx": 0, "tx": 0, "timeToResponseInNS": "1000000"}}, "remotehost": "10.0.0.5:1"}}"#
        )
    };
    let log = [
        entry(10, "PutObject", "r/a", 200),
        entry(20, "GetObject", "r/a", 304),
        entry(30, "NewMultipartUpload", "r/m", 200),
        entry(40, "CompleteMultipartUpload", "r/m", 500),
        entry(50, "NewMultipartUpload", "r/n", 200),
        entry(60, "AbortMultipartUpload", "r/n", 503),
    ]
    .join("\n");
    let d = tmp("answers");
    let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
    std::fs::write(&input, log + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let events: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().skip(1).map(|l| serde_json::from_str(l).unwrap()).collect();
    let brief: Vec<(String, Value)> = events.iter().map(|e| (e["op"].as_str().unwrap().to_string(), e["ret"].clone())).collect();
    let want: Vec<(String, Value)> = [
        ("open", Value::Null),
        ("write", Value::Null),
        ("close", Value::Null),
        ("stat", Value::Null),
        ("open", Value::Null),
        ("close", json!("EIO")),
        ("open", Value::Null),
        ("close", json!("EIO")),
    ]
    .into_iter()
    .map(|(o, r)| (o.to_string(), r))
    .collect();
    assert_eq!(brief, want, "{events:#?}");
    assert_eq!(events[3]["path"], "a");
}

/// A multipart upload is exported as the object it makes (`FS_API_SWEEP.md` S-29, S-31, S-32):
/// each part written at its time and at its place in the object, the sizes of the parts below
/// it, whatever the order they came in; a part refused and sent again is there once; two
/// uploads to one key told apart by their upload ids; an abort closes the upload with a note
/// and removes nothing (S3 keeps the object there); an upload never completed is closed at
/// the log's end on its own lane.
#[test]
fn a_multipart_upload_is_exported_as_the_object_it_makes() {
    let entry = |ms: u32, host: &str, api: &str, object: &str, code: u32, rx: u32, query: &str| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "incoming", "api": {{"name": "{api}", "bucket": "b", "object": "{object}", "statusCode": {code}, "rx": {rx}, "tx": 0, "timeToResponseInNS": "1000000"}}, "requestQuery": {{{query}}}, "remotehost": "{host}:1"}}"#
        )
    };
    let part = |id: &str, n: u32| format!(r#""uploadId": "{id}", "partNumber": "{n}""#);
    let id = |id: &str| format!(r#""uploadId": "{id}""#);
    let log = [
        entry(10, "10.0.0.1", "NewMultipartUpload", "r/m", 200, 0, ""),
        entry(20, "10.0.0.1", "PutObjectPart", "r/m", 200, 5, &part("u0", 2)),
        entry(30, "10.0.0.1", "PutObjectPart", "r/m", 500, 10, &part("u0", 1)),
        entry(40, "10.0.0.1", "PutObjectPart", "r/m", 200, 10, &part("u0", 1)),
        entry(50, "10.0.0.1", "CompleteMultipartUpload", "r/m", 200, 0, &id("u0")),
        entry(60, "10.0.0.1", "NewMultipartUpload", "r/k", 200, 0, ""),
        entry(70, "10.0.0.1", "NewMultipartUpload", "r/k", 200, 0, ""),
        entry(80, "10.0.0.1", "PutObjectPart", "r/k", 200, 3, &part("u1", 1)),
        entry(90, "10.0.0.1", "PutObjectPart", "r/k", 200, 4, &part("u2", 1)),
        entry(100, "10.0.0.1", "CompleteMultipartUpload", "r/k", 200, 0, &id("u2")),
        entry(110, "10.0.0.1", "CompleteMultipartUpload", "r/k", 200, 0, &id("u1")),
        entry(120, "10.0.0.1", "NewMultipartUpload", "r/n", 200, 0, ""),
        entry(130, "10.0.0.1", "AbortMultipartUpload", "r/n", 204, 0, &id("u3")),
        entry(140, "10.0.0.2", "NewMultipartUpload", "r/z", 200, 0, ""),
        entry(150, "10.0.0.1", "PutObject", "r/last", 200, 1, ""),
    ]
    .join("\n");
    let d = tmp("multipart");
    let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
    std::fs::write(&input, log + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let brief: Vec<String> = lines[1..]
        .iter()
        .map(|e| {
            let mut s = format!("{} {}", e["lane"], e["op"].as_str().unwrap());
            for k in ["fd", "path", "offset", "len", "ret"] {
                if !e[k].is_null() {
                    s += &format!(" {k}={}", e[k]);
                }
            }
            s
        })
        .collect();
    assert_eq!(
        brief,
        [
            r#"0 open fd=0 path="m""#,
            "0 write fd=0 offset=10 len=5 ret=5",
            "0 write fd=0 offset=0 len=10 ret=10",
            "0 close fd=0",
            r#"0 open fd=1 path="k""#,
            r#"0 open fd=2 path="k""#,
            "0 write fd=1 offset=0 len=3 ret=3",
            "0 write fd=2 offset=0 len=4 ret=4",
            "0 close fd=2",
            "0 close fd=1",
            r#"0 open fd=3 path="n""#,
            "0 close fd=3",
            r#"1 open fd=4 path="z""#,
            r#"0 open fd=5 path="last""#,
            "0 write fd=5 len=1 ret=1",
            "0 close fd=5",
            "1 close fd=4",
        ],
        "{lines:#?}"
    );
    // the close of the upload never completed is at the log's end: the last response's
    assert!(lines.last().unwrap()["t"].as_i64() > lines[lines.len() - 2]["t"].as_i64(), "{lines:#?}");
    let notes = &lines[0]["notes"];
    for (k, n) in [("multipart_aborted", 1), ("multipart_not_completed", 1), ("multipart_parts_out_of_order", 1)] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
    assert!(notes.get("multipart_without_start").is_none(), "{notes}");
}

/// A part the store refused is left out of a replay's export (RC12), whether the upload got it through or not: the
/// replay's store takes what it is sent, and what came next was then out of order. One taken twice is written twice,
/// which an object's replay refuses. `metrics` counts every one.
#[test]
fn a_part_refused_is_left_out_of_a_replay() {
    let entry = |i: usize, (api, code, id, n): (&str, u32, &str, u32)| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{i:03}000000Z", "trigger": "incoming", "api": {{"name": "{api}", "bucket": "b", "object": "r/m", "statusCode": {code}, "rx": 10, "tx": 0, "timeToResponseInNS": "1000"}}, "requestQuery": {{"uploadId": "{id}", "partNumber": "{n}"}}, "remotehost": "h"}}"#
        ) + "\n"
    };
    let (new, part, done, abort) = ("NewMultipartUpload", "PutObjectPart", "CompleteMultipartUpload", "AbortMultipartUpload");
    let (again, unordered) = ("multipart_parts_refused", "multipart_parts_out_of_order");
    for (tag, log, want, notes) in [
        ("never taken", vec![(new, 200, "", 0), (part, 200, "u", 1), (part, 503, "u", 2), (part, 503, "u", 2), (abort, 204, "u", 0)], vec![json!(10)], [Some(2), None]),
        ("taken by another upload", vec![(new, 200, "", 0), (part, 503, "u", 1), (abort, 204, "u", 0), (new, 200, "", 0), (part, 200, "v", 1), (done, 200, "v", 0)], vec![json!(10)], [Some(1), None]),
        ("taken twice", vec![(new, 200, "", 0), (part, 200, "u", 1), (part, 200, "u", 1), (done, 200, "u", 0)], vec![json!(10), json!(10)], [None, Some(1)]),
        ("refused, then taken twice", vec![(new, 200, "", 0), (part, 503, "u", 1), (part, 200, "u", 1), (part, 200, "u", 1), (done, 200, "u", 0)], vec![json!(10), json!(10)], [Some(1), Some(1)]),
        ("taken, then refused", vec![(new, 200, "", 0), (part, 200, "u", 1), (part, 503, "u", 1), (part, 200, "u", 2), (done, 200, "u", 0)], vec![json!(10), json!(10)], [Some(1), None]),
        ("one of two", vec![(new, 200, "", 0), (part, 503, "u", 1), (part, 200, "u", 1), (part, 403, "u", 2), (abort, 204, "u", 0)], vec![json!(10)], [Some(2), None]),
    ] {
        let sent = log.iter().filter(|e| e.0 == part).count();
        let d = tmp(&format!("part {tag}").replace([' ', ','], "-"));
        let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
        std::fs::write(&input, log.into_iter().enumerate().map(|(i, e)| entry(i + 1, e)).collect::<String>()).unwrap();
        let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
        assert!(o.status.success(), "{tag}: {:?}", text(&o));
        let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let writes: Vec<Value> = lines[1..].iter().filter(|e| e["op"] == "write").map(|e| e["ret"].clone()).collect();
        let n = |k: &str| lines[0]["notes"].get(k).and_then(Value::as_u64);
        assert_eq!((writes, [n(again), n(unordered)]), (want, notes), "{tag}: {lines:#?}");
        assert_eq!(lines[0]["lines"], lines.len() - 1, "{tag}");
        assert_eq!(text(&o).1.contains("multipart part(s) refused"), notes[0].is_some(), "{tag}: {}", text(&o).1);
        let doc: Value = serde_json::from_str(&text(&tool(&["metrics", s(&input), "--root", "b/r"])).0).unwrap();
        assert_eq!((&doc["total"]["counts"]["write"], doc["notes"].get(again)), (&json!(sent), None), "{tag}: {doc}");
    }
}

/// The requests under one bucket's name that went to several hosts, or to several MinIO deployments, are read as
/// one store's, and the hosts are named, since the log cannot tell whose they are (RC13: a job that copied from one
/// store to another under one bucket's name read and wrote the same objects, by the digest). One store by two host
/// styles, by its regions' names, or through a proxy is one.
#[test]
fn a_bucket_of_several_hosts_is_said() {
    let lib = |i: usize, host: &str, target: &str, status: u32| json!({"start": 1.8e9 + i as f64, "end": 1.8e9 + i as f64 + 0.1, "pid": 7, "tid": 7, "peer": "10.0.0.9:3128", "method": "GET", "target": target, "status": status, "request": {"host": host}, "response": {"content-length": "9"}}).to_string();
    let minio = |i: usize, id: &str, key: &str| json!({"deploymentid": id, "time": format!("2026-10-29T12:00:{i:02}Z"), "api": {"name": "GetObject", "bucket": "train", "object": key, "statusCode": 200, "rx": 0, "tx": 9, "timeToResponseInNS": "1000"}, "remotehost": "h"}).to_string();
    let first = json!({"aeiou_requests": 1}).to_string();
    for (tag, log, want) in [
        ("two stores", vec![first.clone(), lib(1, "10.0.0.1:9000", "/train/r/a", 200), lib(2, "10.0.0.2:9000", "/train/r/a", 200), lib(3, "10.0.0.3:9000", "/other/r/a", 200)], Some("2 hosts (10.0.0.1:9000, 10.0.0.2:9000)")),
        ("one store", vec![first.clone(), lib(1, "train.s3.lab:9000", "/r/a", 200), lib(2, "S3.lab:9000", "/train/r/a", 200), lib(3, "proxy:3128", "http://s3.lab:9000/train/r/a", 200)], None),
        ("one port", vec![first.clone(), lib(1, "s3.lab:80", "/train/r/a", 200), lib(2, "s3.lab", "/train/r/a", 200)], None),
        ("amazon", vec![first.clone(), lib(1, "s3.amazonaws.com", "/train/r/a", 200), lib(2, "train.s3.us-west-2.amazonaws.com", "/r/a", 200), lib(3, "train.s3.dualstack.us-west-2.amazonaws.com:443", "/r/a", 200)], None),
        ("sent on", vec![first.clone(), lib(1, "front:9000", "/train/r/a", 307), lib(2, "node2:9000", "/train/r/a", 200)], None),
        ("two deployments", vec![minio(1, "aa-1", "r/a"), minio(2, "bb-2", "r/a")], Some("2 MinIO deployments (aa-1, bb-2)")),
        ("one deployment", vec![minio(1, "aa-1", "r/a"), minio(2, "aa-1", "r/a"), minio(3, "bb-2", "q/a")], None),
    ] {
        let d = tmp(&format!("hosts {tag}").replace(' ', "-"));
        let (input, out) = (d.join("log"), d.join("t.jsonl"));
        std::fs::write(&input, log.join("\n") + "\n").unwrap();
        for args in [&["export", s(&input), "--root", "train/r", "-o", s(&out)][..], &["metrics", s(&input), "--root", "train/r"], &["digest", s(&input), "--root", "train/r", "--no-questions"]] {
            let o = tool(args);
            assert!(o.status.success(), "{tag}: {:?}", text(&o));
            let (made, said) = text(&o);
            match want {
                Some(w) => assert!(said.contains(&format!("aeiou-trace {}: WARNING: the requests under --root went to {w}", args[0])), "{tag} {}: {said}", args[0]),
                None => assert!(!said.contains("went to"), "{tag} {}: {said}", args[0]),
            }
            if args[0] != "export" {
                let doc: Value = serde_json::from_str(&made).unwrap();
                assert_eq!(doc["notes"].get("stores_or_their_hosts").and_then(Value::as_u64), want.map(|_| 2), "{tag}: {doc}");
                assert!(!made.contains("10.0.0.1"), "{tag}: a document to share names a host");
            }
        }
    }
}

/// A bucket of S3 Express One Zone is its host's first label, as botocore's endpoint rules have it (RC13: the key's
/// first directory was taken for the bucket, and the bucket refused); and where no request is under the root the
/// refusal names the buckets the log has, with their hosts.
#[test]
fn an_express_bucket_is_read_and_a_wrong_root_is_told_the_buckets() {
    let lib = |i: usize, method: &str, host: &str, target: &str| json!({"start": 1.8e9 + i as f64, "end": 1.8e9 + i as f64 + 0.1, "pid": 7, "tid": 7, "method": method, "target": target, "status": 200, "request": {"host": host}, "response": {"content-length": "9"}}).to_string();
    let express = "ck--use1-az4--x-s3.s3express-use1-az4.us-east-1.amazonaws.com";
    let d = tmp("express");
    let (input, out) = (d.join("log"), d.join("t.jsonl"));
    let log = [
        json!({"aeiou_requests": 1}).to_string(),
        lib(1, "GET", "ck--use1-az4--x-s3.s3express-fips-use1-az4.dualstack.us-east-1.amazonaws.com", "/?session"),
        lib(2, "GET", express, "/run/a"),
        lib(3, "GET", express, "/?list-type=2&prefix=run/&delimiter=/"),
        lib(4, "PUT", express, "/run/b?renameObject"),
        // the zone's own host has the bucket in the path
        lib(5, "GET", "s3express-control.us-east-1.amazonaws.com", "/ck--use1-az4--x-s3/run/c"),
        lib(6, "GET", "data.minio.lab:9000", "/k/0"),
    ];
    std::fs::write(&input, log.join("\n") + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "ck--use1-az4--x-s3", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[1..].iter().filter(|e| e["op"] == "open").map(|e| e["path"].as_str().unwrap()).collect::<Vec<_>>(), ["run/a", "run", "run/c"], "{lines:#?}");
    assert_eq!((&lines[0]["notes"]["requests_not_exported:PUT?renameObject"], lines[0].get("creates")), (&json!(1), Some(&json!([]))), "{}", lines[0]);
    for args in [&["export", s(&input), "--root", "data", "-o", s(&out)][..], &["metrics", s(&input), "--root", "data"], &["digest", s(&input), "--root", "data", "--no-questions"]] {
        let o = tool(args);
        assert_eq!(o.status.code(), Some(1));
        let said = text(&o).1;
        assert!(said.contains("no request under --root data (6 request(s) read): they are of `ck--use1-az4--x-s3` at Amazon S3 (5), `k` at data.minio.lab:9000 (1)"), "{said}");
    }
    let minio = json!({"time": "2026-10-29T12:00:01Z", "api": {"name": "GetObject", "bucket": "train", "object": "a", "statusCode": 200, "rx": 0, "tx": 9}, "remotehost": "h"}).to_string();
    std::fs::write(&input, minio + "\n").unwrap();
    let said = text(&tool(&["metrics", s(&input), "--root", "tain"])).1;
    assert!(said.contains("no request under --root tain (1 request(s) read): they are of `train` (1)"), "{said}");
}

/// Requests in flight at once on one lane are made one after another by a replay and read so by a digest: both
/// say so, with how many and the most at once (RC13: an aiohttp client's sixteen at a time were one at a time, and
/// nothing said it). Said only where the log shows it: never of a client whose times touch, nor of whole seconds.
#[test]
fn requests_in_flight_at_once_on_one_lane_are_said() {
    let owner = "a".repeat(64);
    let lib = |tid: u32, key: &str, start: f64, end: f64| json!({"start": 1.8e9 + start, "end": 1.8e9 + end, "pid": 7, "tid": tid, "method": "GET", "target": format!("/b/{key}"), "status": 200, "request": {}, "response": {"content-length": "9"}}).to_string();
    let minio = |key: &str, start_us: u64, end_us: u64| json!({"time": format!("2026-10-29T12:00:{:02}.{:06}Z", end_us / 1_000_000, end_us % 1_000_000), "api": {"name": "GetObject", "bucket": "b", "object": key, "statusCode": 200, "rx": 0, "tx": 9, "timeToResponseInNS": ((end_us - start_us) * 1000).to_string()}, "remotehost": "h"}).to_string();
    let aws = |key: &str, ms: u32| format!(r#"{owner} b [29/Oct/2026:12:00:00 +0000] 192.0.2.3 - R1 REST.GET.OBJECT {key} "GET /b/{key} HTTP/1.1" 200 - 9 9 {ms} 28 "-" "x" - h SigV4 - AuthHeader h TLSv1.2 - - us-east-1"#);
    let first = json!({"aeiou_requests": 1}).to_string();
    let mut unanswered = serde_json::from_str::<Value>(&lib(7, "r/gone", 0.0, 9.0)).unwrap();
    (unanswered["status"], unanswered["end"]) = (Value::Null, Value::Null);
    for (tag, log, want, lane) in [
        ("async", vec![first.clone(), lib(7, "r/a", 0.0, 1.0), lib(7, "r/b", 0.1, 0.5), lib(7, "r/c", 0.2, 0.3), lib(7, "r/d", 0.6, 0.7), lib(7, "r/e", 2.0, 2.1), lib(8, "r/f", 0.0, 1.0)], Some((3, 3)), "client thread"),
        ("async, by their ends", vec![minio("r/c", 2000, 2400), minio("r/b", 1000, 2500), minio("r/a", 0, 3000), minio("r/d", 4000, 5000)], Some((2, 3)), "client host"),
        ("in turn", vec![first.clone(), lib(7, "r/a", 0.0, 0.1), lib(7, "r/b", 0.1, 0.2), lib(7, "r/c", 0.2 - 4e-7, 0.3), lib(8, "r/d", 0.0, 1.0), lib(7, "other/a", 0.0, 9.0), unanswered.to_string()], None, ""),
        ("in turn, by a store's clock", vec![minio("r/a", 0, 2000), minio("r/b", 1950, 3000), minio("r/c", 3000, 3010), minio("r/d", 3005, 4000)], None, ""),
        ("whole seconds", vec![aws("r/a", 900), aws("r/b", 2500), aws("r/c", 10)], None, ""),
    ] {
        let d = tmp(&format!("flight {tag}").replace([' ', ',', '\''], "-"));
        let (input, out) = (d.join("log"), d.join("t.jsonl"));
        std::fs::write(&input, log.join("\n") + "\n").unwrap();
        let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
        assert!(o.status.success(), "{tag}: {:?}", text(&o));
        let head: Value = serde_json::from_str(std::fs::read_to_string(&out).unwrap().lines().next().unwrap()).unwrap();
        let of = |n: &Value| n.get("requests_overlapping").map(|k| (k.as_u64().unwrap(), n["requests_in_flight_most"].as_u64().unwrap()));
        assert_eq!(of(&head["notes"]), want, "{tag}: {head}");
        let warned = |sub: &str, said: &str| match want {
            Some((n, most)) => assert!(said.contains(&format!("aeiou-trace {sub}: WARNING: {n} request(s) began before an earlier one of their {lane} had ended, up to {most} at once")), "{tag} {sub}: {said}"),
            None => assert!(!said.contains("at once"), "{tag} {sub}: {said}"),
        };
        warned("export", &text(&o).1);
        for (input, root) in [(&input, Some("b/r")), (&out, None)] {
            let o = tool(&[&["digest", s(input), "--no-questions"][..], &root.map_or(vec![], |r| vec!["--root", r])].concat());
            assert!(o.status.success(), "{tag}: {:?}", text(&o));
            warned("digest", &text(&o).1);
            let doc: Value = serde_json::from_str(&text(&o).0).unwrap();
            assert_eq!(of(&doc["notes"]), want, "{tag}: {doc}");
        }
        let doc: Value = serde_json::from_str(&text(&tool(&["metrics", s(&input), "--root", "b/r"])).0).unwrap();
        assert_eq!(of(&doc["notes"]), want, "{tag}: {doc}");
    }
}

/// An upload whose parts the store copied itself (UploadPartCopy) is left out of a replay whole, its open and
/// close too, counted and named, in each log's form (RC13: writes of 0 bytes, or an object made empty); what
/// the program asked stays in `metrics`, which count no write for a copied part.
#[test]
fn an_upload_of_copied_parts_is_left_out_of_a_replay() {
    let owner = "a".repeat(64);
    let aws = |i: usize, op: &str, key: &str, uri: &str| format!(r#"{owner} b [29/Oct/2026:12:00:{i:02} +0000] 192.0.2.3 - R1 {op} {key} "PUT {uri} HTTP/1.1" 200 - - {} 41 28 "-" "x" - h SigV4 - AuthHeader h TLSv1.2 - - us-east-1"#, if op == "REST.PUT.PART" { "10" } else { "-" });
    // MinIO's audit log names what a copy read, its bucket too, and what it made in the path alone
    let minio = |i: usize, api: &str, key: &str, query: Value| json!({"time": format!("2026-10-29T12:00:{i:02}Z"), "requestPath": format!("/b/{key}"), "requestHost": "127.0.0.1:9000", "api": {"name": api, "bucket": if api == "CopyObjectPart" { "other" } else { "b" }, "object": if api == "CopyObjectPart" { "from" } else { key }, "statusCode": 200, "rx": if api == "PutObjectPart" { 10 } else { 0 }, "tx": 0, "timeToResponseInNS": "1000"}, "requestQuery": query, "remotehost": "h"}).to_string();
    let lib = |i: usize, method: &str, target: &str, n: u32, copy: bool| json!({"start": 1.8e9 + i as f64, "end": 1.8e9 + i as f64 + 0.1, "pid": 7, "tid": 7, "method": method, "target": target, "status": 200, "request": if copy { json!({"content-length": "0", "x-amz-copy-source": "b/r/from"}) } else { json!({"content-length": n.to_string()}) }, "response": {}}).to_string();
    // two uploads of one key: of copied parts, and of its own; one of both kinds of part; and one never completed
    for (tag, part, log) in [
        ("library", "requests_not_exported:CopyObjectPart", vec![
            json!({"aeiou_requests": 1}).to_string(),
            lib(1, "POST", "/b/r/m?uploads", 0, false), lib(2, "PUT", "/b/r/m?partNumber=1&uploadId=u", 0, true), lib(3, "PUT", "/b/r/m?partNumber=2&uploadId=u", 0, true), lib(4, "POST", "/b/r/m?uploadId=u", 0, false),
            lib(5, "POST", "/b/r/m?uploads", 0, false), lib(6, "PUT", "/b/r/m?partNumber=1&uploadId=v", 10, false), lib(7, "POST", "/b/r/m?uploadId=v", 0, false),
            lib(8, "POST", "/b/r/n?uploads", 0, false), lib(9, "PUT", "/b/r/n?partNumber=1&uploadId=w", 10, false), lib(10, "PUT", "/b/r/n?partNumber=2&uploadId=w", 0, true), lib(11, "POST", "/b/r/n?uploadId=w", 0, false),
            lib(12, "POST", "/b/r/o?uploads", 0, false), lib(13, "PUT", "/b/r/o?partNumber=1&uploadId=x", 0, true),
        ]),
        ("minio", "requests_not_exported:CopyObjectPart", vec![
            minio(1, "NewMultipartUpload", "r/m", json!({"uploads": ""})), minio(2, "CopyObjectPart", "r/m", json!({"uploadId": "u", "partNumber": "1"})), minio(3, "CopyObjectPart", "r/m", json!({"uploadId": "u", "partNumber": "2"})), minio(4, "CompleteMultipartUpload", "r/m", json!({"uploadId": "u"})),
            minio(5, "NewMultipartUpload", "r/m", json!({"uploads": ""})), minio(6, "PutObjectPart", "r/m", json!({"uploadId": "v", "partNumber": "1"})), minio(7, "CompleteMultipartUpload", "r/m", json!({"uploadId": "v"})),
            minio(8, "NewMultipartUpload", "r/n", json!({"uploads": ""})), minio(9, "PutObjectPart", "r/n", json!({"uploadId": "w", "partNumber": "1"})), minio(10, "CopyObjectPart", "r/n", json!({"uploadId": "w", "partNumber": "2"})), minio(11, "CompleteMultipartUpload", "r/n", json!({"uploadId": "w"})),
            minio(12, "NewMultipartUpload", "r/o", json!({"uploads": ""})), minio(13, "CopyObjectPart", "r/o", json!({"uploadId": "x", "partNumber": "1"})),
        ]),
        // the record of a copy's GET side is of what it read, which may be elsewhere; and one that names what it read
        ("aws", "requests_not_exported:REST.COPY.PART", vec![
            aws(1, "REST.POST.UPLOADS", "r/m", "/b/r/m?uploads"), aws(2, "REST.COPY.PART", "r/m", "/b/r/m?partNumber=1&uploadId=u"), aws(2, "REST.COPY.PART_GET", "r/from", "/b/r/m?partNumber=1&uploadId=u"), aws(3, "REST.COPY.PART", "r/from", "/r/m?partNumber=2&uploadId=u"), aws(4, "REST.POST.UPLOAD", "r/m", "/b/r/m?uploadId=u"),
            aws(5, "REST.POST.UPLOADS", "r/m", "/b/r/m?uploads"), aws(6, "REST.PUT.PART", "r/m", "/b/r/m?partNumber=1&uploadId=v"), aws(7, "REST.POST.UPLOAD", "r/m", "/b/r/m?uploadId=v"),
            aws(8, "REST.POST.UPLOADS", "r/n", "/b/r/n?uploads"), aws(9, "REST.PUT.PART", "r/n", "/b/r/n?partNumber=1&uploadId=w"), aws(10, "REST.COPY.PART", "r/from", "/b/r/from?partNumber=2&uploadId=w"), aws(11, "REST.POST.UPLOAD", "r/n", "/b/r/n?uploadId=w"),
            aws(12, "REST.POST.UPLOADS", "r/o", "/b/r/o?uploads"), aws(13, "REST.COPY.PART", "r/from", "/b/r/o?partNumber=1&uploadId=x"),
        ]),
    ] {
        let d = tmp(&format!("copied-{tag}"));
        let (input, only, out) = (d.join("log"), d.join("only"), d.join("t.jsonl"));
        std::fs::write(&input, log.join("\n") + "\n").unwrap();
        let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
        assert!(o.status.success(), "{tag}: {:?}", text(&o));
        let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let ops: Vec<(&str, &Value)> = lines[1..].iter().map(|e| (e["op"].as_str().unwrap(), &e["ret"])).collect();
        assert_eq!(ops.iter().map(|o| o.0).collect::<Vec<_>>(), ["open", "write", "close"], "{tag}: {lines:#?}");
        assert_eq!((ops[1].1, &lines[1]["path"], &lines[0]["creates"]), (&json!(10), &json!("m"), &json!(["m"])), "{tag}: {lines:#?}");
        let n = &lines[0]["notes"];
        assert_eq!((&n["multipart_copies_left_out"], &n[part], n.get("multipart_without_start"), &lines[0]["lines"], &lines[0]["opens"]), (&json!(3), &json!(4), None, &json!(3), &json!(1)), "{tag}: {}", lines[0]);
        let said = text(&o).1;
        assert!(said.contains("WARNING: 3 multipart upload(s)") && said.contains("`m`"), "{tag}: {said}");
        let doc: Value = serde_json::from_str(&text(&tool(&["metrics", s(&input), "--root", "b/r"])).0).unwrap();
        let c = &doc["total"]["counts"];
        assert_eq!((&c["open"], &c["write"], doc["notes"].get("multipart_copies_left_out")), (&json!(4), &json!(2), None), "{tag}: {doc}");
        // a log of nothing else says why it exports nothing
        std::fs::write(&only, log[..log.len().min(if tag == "minio" { 4 } else { 5 })].join("\n") + "\n").unwrap();
        let o = tool(&["export", s(&only), "--root", "b/r", "-o", s(&d.join("none"))]);
        assert!(!o.status.success() && text(&o).1.contains("nothing to replay under --root b/r: 1 multipart upload(s)"), "{tag}: {:?}", text(&o));
    }
}

/// A key that ends in `/` is a directory's marker until a request shows it with bytes (RC12): an object is not
/// left out as one, and the log of each kind says which it is, a copy's as before.
#[test]
fn a_key_that_ends_in_a_slash_is_a_marker_only_where_it_is_empty() {
    let owner = "a".repeat(64);
    let aws = |op: &str, key: &str, code: u32, sent: &str, size: &str| format!(r#"{owner} b [29/Oct/2026:12:00:00 +0000] 192.0.2.3 - R1 {op} {key} "GET /b/{key} HTTP/1.1" {code} - {sent} {size} 41 28 "-" "x" - h SigV4 - AuthHeader h TLSv1.2 - - us-east-1"#);
    let minio = |api: &str, key: &str, code: u32, rx: u32, tx: u32, length: u32| json!({"time": "2026-10-29T12:00:00Z", "api": {"name": api, "bucket": "b", "object": key, "statusCode": code, "rx": rx, "tx": tx, "timeToResponseInNS": "1000"}, "remotehost": "h", "responseHeader": {"Content-Length": length.to_string()}}).to_string();
    let (gone, kept) = ("directory_markers_left_out", "keys_end_in_slash");
    for (tag, log, ops, notes) in [
        (
            "aws",
            vec![
                aws("REST.PUT.OBJECT", "r/d/", 200, "-", "-"),
                aws("REST.HEAD.OBJECT", "r/d/", 200, "-", "0"),
                aws("REST.GET.OBJECT", "r/d/", 404, "300", "-"),
                aws("REST.DELETE.OBJECT", "r/d/", 204, "-", "-"),
                aws("REST.COPY.OBJECT", "r/d/", 200, "-", "-"),
                aws("REST.PUT.OBJECT", "r/real/", 200, "-", "7"),
                aws("REST.DELETE.OBJECT", "r/real/", 204, "-", "-"),
                aws("REST.PUT.OBJECT", "other/d/", 200, "-", "-"),
            ],
            vec!["open", "write", "close", "unlink"],
            [Some(4), Some(2)],
        ),
        (
            "minio",
            vec![
                minio("PutObject", "r/d/", 200, 0, 0, 0),
                minio("GetObject", "r/d/", 404, 0, 300, 300),
                minio("GetObject", "r/d/", 304, 0, 0, 0),
                minio("DeleteObject", "r/d/", 204, 0, 0, 0),
                minio("CopyObject", "r/d/", 200, 0, 200, 200),
                minio("HeadObject", "r/real/", 200, 0, 0, 7),
                minio("GetObject", "r/real/", 200, 0, 7, 7),
                minio("PutObject", "other/d/", 200, 0, 0, 0),
            ],
            vec!["stat", "open", "read", "close"],
            [Some(4), Some(2)],
        ),
        ("none", vec![minio("PutObject", "r/a", 200, 7, 0, 0)], vec!["open", "write", "close"], [None, None]),
    ] {
        let d = tmp(&format!("slash-{tag}"));
        let (input, out) = (d.join("log"), d.join("t.jsonl"));
        std::fs::write(&input, log.join("\n") + "\n").unwrap();
        let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
        assert!(o.status.success(), "{tag}: {:?}", text(&o));
        let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let n = &lines[0]["notes"];
        assert_eq!(lines[1..].iter().map(|e| e["op"].as_str().unwrap()).collect::<Vec<_>>(), ops, "{tag}: {lines:#?}");
        assert_eq!([gone, kept].map(|k| n.get(k).and_then(Value::as_u64)), notes, "{tag}: {n}");
        let copies = ["requests_not_exported:CopyObject", "requests_not_exported:REST.COPY.OBJECT"].iter().any(|k| n.get(*k) == Some(&json!(1)));
        assert_eq!((copies, n.get("requests_outside_root").is_some()), (tag != "none", tag != "none"), "{tag}: {n}");
        let said = text(&o).1;
        assert_eq!([said.contains("request(s) on directory markers"), said.contains("whose keys end in `/`: a replay names them")], notes.map(|n: Option<u64>| n.is_some()), "{tag}: {said}");
    }
}

/// The requests only a replay's export leaves out, on directory markers, are in the numbers of `metrics` and
/// `digest`, for the program made them (RC12); and a log of nothing else says why it exports nothing.
#[test]
fn a_directory_marker_is_counted_where_nothing_is_replayed() {
    let entry = |i: usize, api: &str, key: &str, rx: u32| json!({"time": format!("2026-10-29T12:00:0{i}Z"), "api": {"name": api, "bucket": "b", "object": key, "statusCode": 200, "rx": rx, "tx": 0, "timeToResponseInNS": "1000"}, "remotehost": "h"}).to_string() + "\n";
    let d = tmp("markers-counted");
    let (log, only, out) = (d.join("log"), d.join("only"), d.join("t.jsonl"));
    let markers = entry(1, "PutObject", "r/d/", 0) + &entry(2, "HeadObject", "r/d/", 0);
    std::fs::write(&only, &markers).unwrap();
    std::fs::write(&log, markers + &entry(3, "PutObject", "r/d/a", 7)).unwrap();
    let o = tool(&["metrics", s(&log), "--root", "b/r"]);
    let doc: Value = serde_json::from_str(&text(&o).0).unwrap_or_else(|e| panic!("{e}: {:?}", text(&o)));
    assert_eq!((&doc["total"]["counts"]["open"], &doc["total"]["counts"]["stat"], doc["notes"].get("directory_markers_left_out")), (&json!(2), &json!(1), None), "{doc}");
    let o = tool(&["digest", s(&log), "--root", "b/r"]);
    let doc: Value = serde_json::from_str(&text(&o).0).unwrap_or_else(|e| panic!("{e}: {:?}", text(&o)));
    assert_eq!((&doc["metrics"]["total"]["counts"]["open"], &doc["metrics"]["total"]["counts"]["stat"]), (&json!(2), &json!(1)), "{doc}");
    let o = tool(&["export", s(&only), "--root", "b/r", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("nothing to replay under --root b/r: 2 request(s) are on directory markers"), "{:?}", text(&o));
    assert!(!out.exists());
}

/// A GET's bytes are where the answer says they are (`FS_API_SWEEP.md` S-30): the response's
/// `Content-Range` places a suffix range (a Parquet footer), an open range, and a part GET; with
/// none, the request's `Range` places a range from a start, and a suffix range, a part GET, or a
/// request for several ranges is read from the start with a note.
#[test]
fn a_get_s_bytes_are_where_the_answer_says() {
    let entry = |ms: u32, query: &str, range: &str, content: &str, tx: u32| {
        let request = if range.is_empty() { String::new() } else { format!(r#""Range": "{range}""#) };
        let response = if content.is_empty() { String::new() } else { format!(r#""Content-Range": "{content}""#) };
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "incoming", "api": {{"name": "GetObject", "bucket": "b", "object": "r/a", "statusCode": 206, "rx": 0, "tx": {tx}, "timeToResponseInNS": "1000000"}}, "requestQuery": {{{query}}}, "requestHeader": {{{request}}}, "responseHeader": {{{response}}}, "remotehost": "10.0.0.5:1"}}"#
        )
    };
    let log = [
        entry(10, "", "bytes=-10", "bytes 990-999/1000", 10),
        entry(20, r#""partNumber": "2""#, "", "bytes 600-999/1000", 400),
        entry(30, "", "bytes=100-", "bytes 100-999/1000", 900),
        entry(40, "", "bytes=100-199", "", 100),
        entry(50, "", "bytes=-10", "", 10),
        entry(60, r#""partNumber": "1""#, "", "", 600),
        entry(70, "", "bytes=0-9,20-29", "", 220),
    ]
    .join("\n");
    let d = tmp("ranges");
    let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
    std::fs::write(&input, log + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let reads: Vec<String> = lines[1..]
        .iter()
        .filter(|e| e["op"] == "read")
        .map(|e| format!("offset={} len={}", e["offset"], e["len"]))
        .collect();
    assert_eq!(
        reads,
        [
            "offset=990 len=10",
            "offset=600 len=400",
            "offset=100 len=900",
            "offset=100 len=100",
            "offset=null len=10",
            "offset=null len=600",
            "offset=null len=220",
        ],
        "{lines:#?}"
    );
    let notes = &lines[0]["notes"];
    for (k, n) in [("ranges_suffix_unknown", 1), ("ranges_part_unknown", 1), ("ranges_multiple", 1)] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
    assert!(notes.get("ranges_unknown").is_none(), "{notes}");
}

/// What a MinIO audit entry says of its request is read as it means it (`FS_API_SWEEP.md` S-35):
/// an aws-chunked body's object bytes are its `X-Amz-Decoded-Content-Length`, not `rx`, which
/// counts the chunks' framing; a duration only in `timeToResponse` (a Go duration) is read
/// from it, and one in neither field is noted; a request a replication target took from its
/// source, or one MinIO made itself, is exported and noted; and entries whose times go back
/// are counted, with the largest step back.
#[test]
fn a_minio_entry_is_read_as_it_means() {
    let entry = |ms: u32, api: &str, object: &str, rx: u32, timing: &str, query: &str, headers: &str, trigger: &str| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "{trigger}", "api": {{"name": "{api}", "bucket": "b", "object": "{object}", "statusCode": 200, "rx": {rx}, "tx": 0{timing}}}, "requestQuery": {{{query}}}, "requestHeader": {{{headers}}}, "remotehost": "10.0.0.5:1"}}"#
        )
    };
    let ns = r#", "timeToResponseInNS": "1000000""#;
    let chunked = r#""Content-Encoding": "aws-chunked", "X-Amz-Decoded-Content-Length": "100000""#;
    let log = [
        entry(10, "PutObject", "r/a", 100053, ns, "", chunked, "incoming"),
        entry(20, "NewMultipartUpload", "r/m", 0, ns, "", "", "incoming"),
        entry(30, "PutObjectPart", "r/m", 70, ns, r#""uploadId": "u", "partNumber": "1""#, r#""X-Amz-Decoded-Content-Length": "50""#, "incoming"),
        entry(40, "CompleteMultipartUpload", "r/m", 0, ns, r#""uploadId": "u""#, "", "incoming"),
        entry(50, "HeadObject", "r/a", 0, r#", "timeToResponse": "1.5ms""#, "", "", "incoming"),
        entry(60, "HeadObject", "r/a", 0, "", "", "", "incoming"),
        entry(70, "PutObject", "r/c", 9, ns, "", r#""X-Minio-Source-Replication-Request": "true""#, "incoming"),
        entry(80, "DeleteObject", "r/c", 0, ns, "", "", "internal-scanner"),
        entry(55, "HeadObject", "r/a", 0, ns, "", "", "incoming"),
        entry(90, "HeadObject", "r/a", 0, ns, "", "", ""),
    ]
    .join("\n");
    let d = tmp("minio-entries");
    let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
    std::fs::write(&input, log + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let writes: Vec<i64> = lines[1..].iter().filter(|e| e["op"] == "write").map(|e| e["len"].as_i64().unwrap()).collect();
    assert_eq!(writes, [100000, 50, 9], "{lines:#?}");
    let stats: Vec<&Value> = lines[1..].iter().filter(|e| e["op"] == "stat").collect();
    assert_eq!(stats.len(), 4, "{lines:#?}");
    assert!((stats[0]["dur"].as_i64().unwrap() - 1_500_000).abs() < 1000, "{:?}", stats[0]);
    assert!(lines[1..].iter().any(|e| e["op"] == "unlink" && e["path"] == "c"), "{lines:#?}");
    let notes = &lines[0]["notes"];
    for (k, n) in [
        ("durations_unknown", 1),
        ("requests_replicated", 1),
        ("requests_internal:internal-scanner", 1),
        ("records_out_of_order", 1),
        ("records_out_of_order_max_back_us", 25000),
    ] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
}

/// A listing is one readdir however many pages it took (`FS_API_SWEEP.md` S-33): the object
/// engine's readdir lists every page, so a page that continues one (a continuation token, a
/// marker) is counted and exports nothing; a listing without a delimiter, which S3 answers with
/// every key below the prefix, is a readdir of the prefix with a note; a prefix that is not a
/// directory (a name filter) lists the directory it filters, with a note.
#[test]
fn a_listing_is_one_readdir_however_many_pages() {
    let entry = |ms: u32, api: &str, query: &str| {
        format!(
            r#"{{"version": "1", "time": "2026-10-29T12:00:00.{ms:03}000000Z", "trigger": "incoming", "api": {{"name": "{api}", "bucket": "b", "statusCode": 200, "rx": 0, "tx": 0, "timeToResponseInNS": "1000000"}}, "requestQuery": {{{query}}}, "remotehost": "10.0.0.5:1"}}"#
        )
    };
    let log = [
        entry(10, "ListObjectsV2", r#""prefix": "r/d/", "delimiter": "/", "list-type": "2""#),
        entry(20, "ListObjectsV2", r#""prefix": "r/d/", "delimiter": "/", "list-type": "2", "continuation-token": "t1""#),
        entry(30, "ListObjectsV2", r#""prefix": "r/d/", "delimiter": "/", "list-type": "2", "continuation-token": "t2""#),
        entry(40, "ListObjectsV1", r#""prefix": "r/e/", "delimiter": "/", "marker": "r/e/k9""#),
        entry(50, "ListObjectsV2", r#""prefix": "r/d/", "list-type": "2""#),
        entry(60, "ListObjectsV2", r#""prefix": "r/d/img_0", "delimiter": "/", "list-type": "2""#),
    ]
    .join("\n");
    let d = tmp("listing");
    let (input, out) = (d.join("audit.log"), d.join("t.jsonl"));
    std::fs::write(&input, log + "\n").unwrap();
    let o = tool(&["export", s(&input), "--root", "b/r", "-o", s(&out)]);
    assert!(o.status.success(), "{:?}", text(&o));
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let brief: Vec<String> = lines[1..].iter().map(|e| format!("{} {}", e["op"].as_str().unwrap(), e["path"])).collect();
    assert_eq!(
        brief,
        [
            r#"open "d""#,
            "readdir null",
            "close null",
            r#"open "d""#,
            "readdir null",
            "close null",
            r#"open "d""#,
            "readdir null",
            "close null",
        ],
        "{lines:#?}"
    );
    let notes = &lines[0]["notes"];
    for (k, n) in [("list_pages_folded", 3), ("list_recursive", 1), ("list_prefix_partial", 1)] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
}

#[test]
fn a_trace_printing_arguments_or_bytes_is_warned_of_by_metrics_and_digest() {
    let d = tmp("secrets");
    let trace = d.join("s.txt");
    let lines = [
        r#"100 1700000000.000100 execve("/bin/app", ["app", "--password=p"], ["TOKEN=t"]) = 0 <0.000100>"#,
        r#"100 1700000000.000200 openat(AT_FDCWD</d>, "/d/x", O_RDONLY) = 3</d/x> <0.000010>"#,
        r#"100 1700000000.000300 read(3</d/x>, "x"..., 4096) = 4096 <0.000010>"#,
        r#"100 1700000000.000400 close(3</d/x>) = 0 <0.000010>"#,
        "",
    ];
    std::fs::write(&trace, lines.join("\n")).unwrap();
    for cmd in [vec!["metrics", s(&trace), "--root", "/d"], vec!["digest", s(&trace), "--root", "/d", "--no-questions"]] {
        let o = tool(&cmd);
        let (out, err) = text(&o);
        assert_eq!(o.status.code(), Some(0), "{cmd:?}: {err}");
        assert!(err.contains(&format!("aeiou-trace {}: WARNING: this trace may hold secrets: 1 execve(s) with their arguments and environment, 1 call(s) with their bytes;", cmd[0])), "{cmd:?}: {err}");
        assert!(err.contains("keep it to yourself"), "{err}");
        if cmd[0] == "metrics" {
            let m: Value = serde_json::from_str(&out).unwrap();
            assert_eq!((&m["notes"]["execve_arguments_printed"], &m["notes"]["buffer_contents_printed"]), (&serde_json::json!(1), &serde_json::json!(1)));
        }
    }
    // the capture's line prints neither: no warning
    std::fs::write(&trace, lines.join("\n").replace(r#"["app", "--password=p"], ["TOKEN=t"]"#, "0x7ffe, 0x7fff").replace(r#""x"..."#, r#"""..."#)).unwrap();
    let o = tool(&["metrics", s(&trace), "--root", "/d"]);
    assert!(o.status.success() && !text(&o).1.contains("secrets"), "{}", text(&o).1);
}

#[test]
fn compare_needs_no_python_and_lists_what_it_lacks() {
    // ported (DESIGN_REVIEW.md §3.89, stage 4): no interpreter is asked for
    let o = Command::new(bin()).args(["compare"]).env("AEIOU_PYTHON", "/no/such/python").output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    let err = text(&o).1;
    assert!(err.starts_with("aeiou-trace compare: the following required arguments were not provided:\n  <A>  the application's document: a digest, or a metrics document\n  <B>  the document A is compared with, the abstract's\n\nUsage: aeiou-trace compare [OPTIONS] <A> <B>"), "{err}");
    let o = tool(&["compare", "a.json", "b.json", "--max-distance", "x"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.starts_with("aeiou-trace compare: invalid value 'x' for '--max-distance <X>': not a finite number at least 0\n\nUsage: aeiou-trace compare "), "{}", text(&o).1);
    let o = tool(&["compare", "/no/such/a.json", "b.json"]);
    assert_eq!(text(&o).1, "aeiou-trace compare: /no/such/a.json: No such file or directory (os error 2)\n");
}

/// An strace of `np.load`-shaped opens, one line per call, 1 ms apart.
fn npz_strace(paths: &[&str]) -> String {
    let (mut out, mut t) = (String::new(), 1700000000.0f64);
    for p in paths {
        for line in [
            format!("100 {t:.6} openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY|O_CLOEXEC) = 3</d/{p}> <0.000010>"),
            format!("100 {:.6} read(3</d/{p}>, \"x\"..., 4096) = 4096 <0.000100>", t + 0.001),
            format!("100 {:.6} close(3</d/{p}>) = 0 <0.000005>", t + 0.002),
        ] {
            out.push_str(&line);
            out.push('\n');
        }
        t += 0.01;
    }
    out
}

fn sha256_of(p: &Path) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(std::fs::read(p).unwrap()).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn digest_prints_the_document_the_report_or_writes_the_file() {
    let d = tmp("digest");
    let trace = d.join("t.strace");
    let paths: Vec<String> = (0..12).map(|i| format!("train/s_{i:03}.npz")).collect();
    let mut order: Vec<&str> = paths.iter().map(String::as_str).collect();
    let again = order.clone();
    order.extend(again);
    std::fs::write(&trace, npz_strace(&order)).unwrap();
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["aeiou_digest"], 2);
    // the document leaves the trace's owner: the trace's name, never where it was (RC2, 2026-12-29)
    assert_eq!(doc["trace"], "t.strace");
    assert!(!text(&o).0.contains(s(&d)), "{}", text(&o).0);
    assert_eq!(doc["trace_sha256"], sha256_of(&trace));
    assert_eq!(doc["sites"][0]["selection"]["verdict"], "consume");
    assert_eq!(doc["metrics"]["aeiou_metrics"], 2);
    assert_eq!(doc["metrics"]["total"]["ops"], 72);
    assert_eq!(doc["sites"][0]["facts"][0], serde_json::json!({"name": "candidates", "ask": "How many files of this kind does the application have at the scale it runs?", "least": 12, "why": "the trace touched 12 distinct paths of this template"}));
    assert_eq!(doc["sites"][0]["facts"][1]["least"], 2);

    let (out, _) = text(&tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "--text"]));
    assert!(out.starts_with("digest of t.strace: 72 ops on 1 lane(s) under /d; 1 path template(s), 1 site(s), 0 open question(s)\n"), "{out}");
    assert!(out.contains("    selection: consume; choose refuted: 2 full passes of equal length 12"), "{out}");

    let file = d.join("t.digest.json");
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "-o", s(&file), "--epochs", "3", "--candidates", "40", "--paths"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let (out, _) = text(&o);
    assert!(out.starts_with("digest of "), "{out}");
    assert!(out.contains(&format!("\nwritten: {}\n", s(&file))), "{out}");
    // the trace's fixture prints its reads' bytes, as strace does without -s 0
    let notes: Vec<&str> = out.lines().filter(|l| l.starts_with("note: ") && !l.starts_with("note: buffer_contents_printed:") && !l.starts_with("note: trace_may_hold_secrets:")).collect();
    assert!(out.contains("note: candidates: --candidates 40") || notes.is_empty(), "{out}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(doc["projection"], serde_json::json!({"epochs": 3, "candidates": 40}));
    assert_eq!(doc["templates"][0]["raw_paths"].as_array().unwrap().len(), 12);
    assert_eq!(doc["trace"], s(&trace), "with --paths, as it was given");

    // an exported trace file carries its root, and digests as its strace
    let exported = d.join("t.jsonl");
    assert_eq!(tool(&["export", s(&trace), "--root", "/d", "-o", s(&exported)]).status.code(), Some(0));
    let o = tool(&["digest", s(&exported), "--no-questions"]);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["source"], "trace");
    assert_eq!(doc["sites"][0]["selection"]["verdict"], "consume");
}

/// A trace in a capture directory takes its source from the capture's record, when the record
/// is the trace's (its file and sha256): the eBPF source writes strace's text, and its digest
/// said `strace` (stage B, G25, 2026-12-17). The capture's waivers go with it, in the notes.
#[test]
fn a_captures_trace_is_its_sources_and_carries_its_waivers() {
    let d = tmp("digest-capture");
    let cap = d.join("cap");
    std::fs::create_dir(&cap).unwrap();
    let trace = cap.join("trace.txt");
    let paths: Vec<String> = (0..12).map(|i| format!("train/s_{i:03}.npz")).collect();
    std::fs::write(&trace, npz_strace(&paths.iter().map(String::as_str).collect::<Vec<_>>())).unwrap();
    let record = |sha: &str| {
        let rec = serde_json::json!({"aeiou_capture": 1, "source": {"name": "ebpf", "privilege": "cap_bpf,cap_perfmon"}, "waivers": ["fault-around"],
                                     "trace": {"file": "trace.txt", "sha256": sha}, "command": {"cwd": "/"}, "conversion": {"links_changed_since_opened": 3}});
        std::fs::write(cap.join("capture.json"), rec.to_string()).unwrap();
    };
    record(&sha256_of(&trace));
    for given in [s(&cap), s(&trace)] {
        let o = tool(&["digest", given, "--root", "/d", "--no-questions"]);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!((doc["source"].as_str(), doc["metrics"]["source"].as_str()), (Some("ebpf"), Some("ebpf")), "{given}");
        assert_eq!(doc["notes"]["capture"], serde_json::json!({"source": "ebpf", "waived": ["fault-around"]}), "{given}");
        // RC13: opens that go by a link's name are said
        let links = |doc: &Value, o: &Output| assert!(doc["notes"]["opens_through_links_changed_since"] == 3 && text(o).1.contains("note: 3 open(s) or chdir(s) through a symbolic link"), "{given}: {}", text(o).1);
        links(&doc, &o);
        let o = tool(&["metrics", given, "--root", "/d"]);
        let m: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(m["source"], "ebpf", "{given}");
        links(&m, &o);
    }
    let out = d.join("e.json");
    assert_eq!(tool(&["digest", s(&cap), "--root", "/d", "--no-questions", "-o", s(&out)]).status.code(), Some(0));
    let (line, _) = text(&tool(&["compare", s(&out), s(&out)]));
    assert!(line.lines().next().unwrap().contains("; ebpf capture of /d (order: completion;"), "{line}");
    // a record that is not this trace's (another sha256) says nothing of it
    record("0000");
    let doc: Value = serde_json::from_slice(&tool(&["digest", s(&trace), "--root", "/d", "--no-questions"]).stdout).unwrap();
    assert_eq!((doc["source"].as_str(), doc["notes"].get("capture")), (Some("strace"), None));
}

/// A node's capture directory: `trace` its trace.txt, its record naming it.
fn node_capture(dir: &Path, trace: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("trace.txt"), trace).unwrap();
    let rec = serde_json::json!({"aeiou_capture": 1, "source": {"name": "strace"}, "waivers": [],
                                 "trace": {"file": "trace.txt", "sha256": sha256_of(&dir.join("trace.txt"))}, "command": {"cwd": "/"}});
    std::fs::write(dir.join("capture.json"), rec.to_string()).unwrap();
}

/// RC8: a trace of whole seconds, and an export of it, digested with a warning; one of
/// microseconds, all its calls within a second, without.
#[test]
fn a_trace_of_whole_seconds_is_warned_of_by_digest() {
    let d = tmp("whole-seconds");
    let fine = saves_through("/mnt/real");
    let whole: String = fine
        .lines()
        .map(|l| {
            let (head, call) = l.split_once(' ').and_then(|(_, r)| r.split_once(' ')).unwrap();
            format!("7 10:00:0{} {call}\n", if head > "1700000000.030000" { 1 } else { 0 })
        })
        .collect();
    let (a, b, x) = (d.join("fine.txt"), d.join("whole.txt"), d.join("whole.jsonl"));
    std::fs::write(&a, &fine).unwrap();
    std::fs::write(&b, &whole).unwrap();
    let o = tool(&["export", s(&b), "--root", "/mnt/real", "-o", s(&x)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let warns = |t: &Path| {
        let o = tool(&["digest", s(t), "--root", "/mnt/real", "--no-questions"]);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        let doc: Value = serde_json::from_str(&text(&o).0).unwrap();
        let v = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap()["saves"]["verdict"].clone();
        (text(&o).1.contains("aeiou-trace digest: WARNING: the trace's times are whole seconds (strace -t)"), v == "undecided")
    };
    assert_eq!((warns(&a), warns(&b), warns(&x)), ((false, false), (true, true), (true, true)));
}

/// A checkpoint of two shards a save under `/mnt/real`, its calls by path under `named`: each
/// shard written under a temporary name and renamed, the save before removed; and one read of a
/// neighbor of the root, `/mnt/real2`, and one through `/data2`, no spelling of it.
fn saves_through(named: &str) -> String {
    let (mut out, mut t) = (String::new(), 0u64);
    let mut line = |c: String| {
        t += 1000;
        out += &format!("7 1700000000.{t:06} {c} <0.000005>\n");
    };
    line(format!("stat(\"{named}\", {{st_mode=S_IFDIR|0755, st_size=4096, ...}}) = 0"));
    for other in ["/mnt/real2/x", "/data2/x"] {
        line(format!("openat(AT_FDCWD</w>, \"{other}\", O_RDONLY) = 9<{other}>"));
        line(format!("read(9<{other}>, \"\"..., 4096) = 4096"));
        line(format!("close(9<{other}>) = 0"));
    }
    for step in 0..4 {
        line(format!("mkdir(\"{named}/s_{step}\", 0777) = 0"));
        for r in 0..2 {
            let (p, real) = (format!("{named}/s_{step}/r{r}.pt"), format!("/mnt/real/s_{step}/r{r}.pt"));
            line(format!("openat(AT_FDCWD</w>, \"{p}.tmp\", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3<{real}.tmp>"));
            line(format!("write(3<{real}.tmp>, \"\"..., 1048576) = 1048576"));
            line(format!("fsync(3<{real}.tmp>) = 0"));
            line(format!("close(3<{real}.tmp>) = 0"));
            line(format!("rename(\"{p}.tmp\", \"{p}\") = 0"));
        }
        if step > 0 {
            (0..2).for_each(|r| line(format!("unlink(\"{named}/s_{}/r{r}.pt\") = 0", step - 1)));
            line(format!("rmdir(\"{named}/s_{}\") = 0", step - 1));
        }
    }
    out
}

/// A root reached through a symbolic link is one directory of two names: strace prints a
/// descriptor's resolved and a call's as the application wrote it, and under either half the
/// calls were dropped with no word (RC6). A capture's record says where the root led, and every
/// tool counts both; of a bare trace the name the kernel never uses is refused, since what it
/// counts is half the calls, and the other is warned of.
#[test]
fn a_root_reached_through_a_link_is_counted_under_both_its_names() {
    let d = tmp("linked-root");
    let straight = d.join("straight.txt");
    std::fs::write(&straight, saves_through("/mnt/real")).unwrap();
    let cap = d.join("cap");
    let write = |trace: &str| {
        node_capture(&cap, trace);
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(cap.join("capture.json")).unwrap()).unwrap();
        rec["roots"] = json!([{"path": "/data", "resolved": "/mnt/real"}]);
        std::fs::write(cap.join("capture.json"), rec.to_string()).unwrap();
    };
    write(&saves_through("/data"));
    let run = |cmd: &str, trace: &Path, root: &str| -> (Value, String) {
        let out = d.join("out.json");
        let mut args = vec![cmd, s(trace), "--root", root, "-o", s(&out)];
        if cmd == "digest" {
            args.push("--no-questions");
        }
        let o = tool(&args);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        let made = std::fs::read_to_string(&out).unwrap();
        let mut doc: Value = match cmd {
            "export" => made.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).collect(),
            _ => serde_json::from_str(&made).unwrap(),
        };
        // what names the input
        for v in [&mut doc] {
            if v.is_array() {
                v[0]["root"] = Value::Null;
                continue;
            }
            for k in ["root", "roots", "trace", "trace_sha256"] {
                v.as_object_mut().unwrap().remove(k);
                v.get_mut("metrics").and_then(Value::as_object_mut).map(|m| m.remove(k));
            }
            v["notes"].as_object_mut().unwrap().remove("capture");
        }
        (doc, text(&o).1)
    };
    for cmd in ["metrics", "digest", "export"] {
        let (want, _) = run(cmd, &straight, "/mnt/real");
        for (trace, root) in [(cap.clone(), "/data"), (cap.join("trace.txt"), "/data"), (cap.clone(), "/mnt/real")] {
            let (got, err) = run(cmd, &trace, root);
            assert_eq!(got, want, "{cmd} {} --root {root}", trace.display());
            assert!(!err.contains("link"), "{err}");
        }
        // a directory in the root, by either name
        assert_eq!(run(cmd, &cap, "/data/s_1").0, run(cmd, &straight, "/mnt/real/s_1").0, "{cmd}");
        // no record: what is left out is said
        let bare = d.join("bare.txt");
        std::fs::write(&bare, saves_through("/data")).unwrap();
        let o = tool(&[cmd, s(&bare), "--root", "/data", "-o", s(&d.join("no.json"))]);
        assert!(o.status.code() == Some(1) && text(&o).1.contains("a symbolic link leads every open by a name under --root /data out of it (8 open(s) led out, as /data/s_0/r0.pt.tmp to /mnt/real/s_0/r0.pt.tmp)"), "{}", text(&o).1);
        let (_, err) = run(cmd, &bare, "/mnt/real");
        assert!(err.contains("8 open(s) by a name outside --root led under it"), "{err}");
    }
    // a directory of links to files elsewhere under other names, a Hugging Face snapshot, is itself
    // the root, and every other call in it is counted, with a warning
    let hub = d.join("hub.txt");
    let mut t = String::from("1 100.000001 execve(\"/bin/a\", [\"a\"], 0x7ffd /* 1 var */) = 0 <0.000100>\n");
    for i in 0..5 {
        t += &format!("1 100.0{i}0001 stat(\"/hf/rev/f{i}\", {{st_mode=S_IFREG|0644, st_size=4096, ...}}) = 0 <0.000010>\n");
    }
    t += "1 100.100001 openat(AT_FDCWD</w>, \"/hf/rev/f0\", O_RDONLY) = 3</hf/blobs/ab12> <0.000010>\n1 100.110001 read(3</hf/blobs/ab12>, \"\"..., 4096) = 4096 <0.000010>\n1 100.120001 close(3</hf/blobs/ab12>) = 0 <0.000010>\n";
    std::fs::write(&hub, t).unwrap();
    let (got, err) = run("metrics", &hub, "/hf/rev");
    assert!(got["total"]["counts"]["stat"] == 5 && err.contains("1 open(s) by a name under --root led outside it"), "{got} {err}");
    // a set reads each node's trace by its own record
    let of = |dir: &Path, root: &str| {
        let sha = sha256_of(&dir.join("trace.txt"));
        std::fs::write(dir.join("capture-set.json"), json!({"aeiou_capture_set": 1, "ranks": 1, "status": "complete", "nodes": [{"rank": 0, "host": "a", "directory": s(dir), "source": "strace", "trace_sha256": sha}]}).to_string()).unwrap();
        run("metrics", dir, root).0["total"].clone()
    };
    let one = d.join("one");
    node_capture(&one, &saves_through("/mnt/real"));
    assert_eq!(of(&cap, "/data"), of(&one, "/mnt/real"));
    // two nodes whose `/data` leads to a directory of each its own
    let far = d.join("far");
    node_capture(&far, &saves_through("/data").replace("/mnt/real/", "/mnt/disk/"));
    let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(far.join("capture.json")).unwrap()).unwrap();
    rec["roots"] = json!([{"path": "/data", "resolved": "/mnt/disk"}]);
    std::fs::write(far.join("capture.json"), rec.to_string()).unwrap();
    let node = |rank: u32, dir: &Path| json!({"rank": rank, "host": "a", "directory": s(dir), "source": "strace", "trace_sha256": sha256_of(&dir.join("trace.txt"))});
    let alone = of(&one, "/mnt/real");
    std::fs::write(cap.join("capture-set.json"), json!({"aeiou_capture_set": 1, "ranks": 2, "status": "complete", "nodes": [node(0, &cap), node(1, &far)]}).to_string()).unwrap();
    let both = run("metrics", &cap, "/data").0["total"].clone();
    for k in ["ops", "bytes_written"] {
        assert_eq!(both[k].as_u64(), alone[k].as_u64().map(|n| 2 * n), "{k}");
    }
}

/// The names of a linked root an application makes itself: relative to a working directory above
/// the link's end, as `cd /home/u; run data` where `/home` is a link; with `..`; and by `$PWD`,
/// where the root was given relative. All are the root's, by either name of it (RC6: they were
/// left out, and the digest called a checkpoint pruned `kept`).
#[test]
fn a_linked_root_is_counted_by_the_relative_names_of_it() {
    let d = tmp("linked-relative");
    let straight = d.join("straight");
    node_capture(&straight, &saves_through("/mnt/real"));
    for (k, (named, cwd, rec, root)) in [
        ("home/u/data", "/mnt", json!({"roots": [{"path": "/x/home/u/data", "resolved": "/mnt/home/u/data"}]}), "/x/home/u/data"),
        ("../home/u/data", "/mnt/tmp", json!({"roots": [{"path": "/x/home/u/data", "resolved": "/mnt/home/u/data"}]}), "/mnt/home/u/data"),
        ("/x/home/u/data", "/mnt/home/u", json!({"roots": [{"path": "data", "resolved": "/mnt/home/u/data"}], "pwd": "/x/home/u"}), "/x/home/u/data"),
        ("/x/home/u/data", "/mnt/home/u", json!({"roots": [{"path": "data", "resolved": "/mnt/home/u/data"}], "pwd": "/x/home/u"}), "/mnt/home/u/data"),
        ("data", "/mnt/home/u", json!({"roots": [{"path": "data", "resolved": "/mnt/home/u/data"}], "pwd": "/x/home/u"}), "/x/home/u/data"),
    ].into_iter().enumerate() {
        let real = rec["roots"][0]["resolved"].as_str().unwrap();
        let trace = saves_through(named).replace("/mnt/real/", &format!("{real}/")).replace("AT_FDCWD</w>", &format!("AT_FDCWD<{cwd}>"));
        let cap = d.join(format!("cap{k}"));
        node_capture(&cap, &trace);
        let mut own: Value = serde_json::from_str(&std::fs::read_to_string(cap.join("capture.json")).unwrap()).unwrap();
        own["roots"] = rec["roots"].clone();
        own["command"] = json!({"cwd": cwd, "pwd": rec["pwd"]});
        std::fs::write(cap.join("capture.json"), own.to_string()).unwrap();
        let of = |trace: &Path, root: &str| -> Value {
            let out = d.join("out.json");
            let o = tool(&["digest", s(trace), "--root", root, "--no-questions", "-o", s(&out)]);
            assert_eq!(o.status.code(), Some(0), "{k}: {}", text(&o).1);
            assert!(!text(&o).1.contains("link"), "{k}: {}", text(&o).1);
            let doc: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
            let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap().clone();
            json!([doc["metrics"]["total"], site["retention"], site["template"]])
        };
        assert_eq!(of(&cap, root), of(&straight, "/mnt/real"), "{k}: {named} --root {root}");
    }
}

/// The strace of `calls` under `/d`, each a lane, its start in milliseconds, and its text.
fn timed_strace(calls: &[(u32, u64, String)]) -> String {
    calls.iter().map(|(pid, ms, c)| format!("{pid} {}.{:03}000 {c} <0.000010>\n", 1_700_000_000 + ms / 1000, ms % 1000)).collect()
}

/// The digest's document of `trace`, read under `/d` with `more`.
fn digest_of(dir: &Path, trace: &str, more: &[&str]) -> Value {
    let f = dir.join("t.strace");
    std::fs::write(&f, trace).unwrap();
    let o = tool(&[&["digest", s(&f), "--root", "/d", "--no-questions"], more].concat());
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    serde_json::from_slice(&o.stdout).unwrap()
}

/// A file of one write, synced, at `ms`: its calls.
fn saved(ms: u64, path: &str) -> Vec<(u32, u64, String)> {
    [
        format!("openat(AT_FDCWD</d>, \"/d/{path}\", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/{path}>"),
        format!("write(3</d/{path}>, \"\"..., 1048576) = 1048576"),
        format!("fsync(3</d/{path}>) = 0"),
        format!("close(3</d/{path}>) = 0"),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, c)| (7, ms + i as u64, c))
    .collect()
}

/// A save written under a temporary name, its file's or its directory's, renamed, and removed
/// two saves later was `kept`, and its owner's true answer refused (RC6): the removal is of the
/// open that wrote the file, whatever its name by then.
#[test]
fn a_save_renamed_into_place_and_pruned_is_kept_so_many() {
    let d = tmp("renamed-saves");
    let call = |ms: u64, c: String| (7u32, ms, c);
    let retention = |calls: &[(u32, u64, String)], more: &[&str]| {
        let doc = digest_of(&d, &timed_strace(calls), more);
        let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap().clone();
        (site["retention"].clone(), doc["rejected"].clone(), site["facts"].clone())
    };
    for how in ["direct", "file", "one name", "directory", "file and directory", "rotated"] {
        let mut calls = vec![];
        for n in 0..6u64 {
            let ms = 1000 * n;
            let dir = matches!(how, "directory" | "file and directory");
            let (tmp, name) = match how {
                "direct" => (format!("m_{n}.pt"), format!("m_{n}.pt")),
                "file" => (format!("m_{n}.pt.part"), format!("m_{n}.pt")),
                "one name" => ("new.part".into(), format!("m_{n}.pt")),
                "directory" => (format!("tmp-c-{n}/x.bin"), format!("c-{n}/x.bin")),
                "file and directory" => (format!("tmp-c-{n}/x.part"), format!("c-{n}/x.bin")),
                _ => ("new.part".into(), "last.0".into()),
            };
            calls.extend(saved(ms, &tmp));
            if how == "rotated" {
                if n > 1 {
                    // over the oldest from the third save on
                    calls.push(call(ms + 10, "rename(\"/d/last.0\", \"/d/older.1\") = 0".into()));
                } else if n == 1 {
                    calls.push(call(ms + 10, "rename(\"/d/last.0\", \"/d/older.1\") = 0".into()));
                }
            }
            if how == "file and directory" {
                calls.push(call(ms + 10, format!("rename(\"/d/{tmp}\", \"/d/tmp-c-{n}/x.bin\") = 0")));
            }
            if dir {
                calls.push(call(ms + 11, format!("rename(\"/d/tmp-c-{n}\", \"/d/c-{n}\") = 0")));
            } else if tmp != name {
                calls.push(call(ms + 11, format!("rename(\"/d/{tmp}\", \"/d/{name}\") = 0")));
            }
            if n >= 2 && how != "rotated" {
                calls.push(call(ms + 12, format!("unlink(\"/d/{}\") = 0", name.replace(&n.to_string(), &(n - 2).to_string()))));
            }
        }
        let (r, ..) = retention(&calls, &[]);
        assert_eq!(r, json!({"verdict": "keeps", "n": 2, "deleted": 4, "unsafe": 0}), "{how}");
    }
    // removed before the next was written: as unsafe as under its own name
    let mut calls = vec![];
    for n in 0..4u64 {
        if n > 0 {
            calls.push(call(1000 * n - 1, format!("unlink(\"/d/m_{}.pt\") = 0", n - 1)));
        }
        calls.extend(saved(1000 * n, &format!("m_{n}.pt.part")));
        calls.push(call(1000 * n + 11, format!("rename(\"/d/m_{n}.pt.part\", \"/d/m_{n}.pt\") = 0")));
    }
    assert_eq!(retention(&calls, &[]).0["verdict"], "unsafe");
    // nothing removed
    calls.retain(|(_, _, c)| !c.starts_with("unlink"));
    assert_eq!(retention(&calls, &[]).0["verdict"], "kept");
}

/// An open that moved no data (for a stat, an fsync, an advice, a copy in the kernel) was a save
/// or a sample's read like the rest (RC6), where a template's data goes one way: twice the saves,
/// half of them synced, sizes drawn, and two passes where there was one.
#[test]
fn an_open_that_moved_no_data_is_no_save_and_no_read() {
    let d = tmp("moved-nothing");
    let site = |calls: &[(u32, u64, String)]| digest_of(&d, &timed_strace(calls), &[])["sites"][0].clone();
    let open = |ms: u64, p: &str, then: &[&str]| -> Vec<(u32, u64, String)> {
        let mut v = vec![(7, ms, format!("openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY) = 3</d/{p}>"))];
        v.extend(then.iter().map(|c| (7, ms, c.replace("FD", &format!("3</d/{p}>")))));
        v.push((7, ms, format!("close(3</d/{p}>) = 0")));
        v
    };
    let stat = "fstat(FD, {st_mode=S_IFREG|0644, st_size=1048576, ...}) = 0";
    for then in [stat, "fsync(FD) = 0"] {
        let mut calls = vec![];
        for n in 0..6u64 {
            let mut one = saved(1000 * n, &format!("m_{n}.pt"));
            if then != stat {
                // synced by the later open alone
                one.retain(|(_, _, c)| !c.starts_with("fsync"));
            }
            calls.extend(one);
            calls.extend(open(1000 * n + 500, &format!("m_{n}.pt"), &[then]));
        }
        let s = site(&calls);
        assert_eq!((&s["kind"], &s["saves"]["count"], &s["sync"]["fsync_share"], &s["size"]["verdict"]), (&json!("bulk_write"), &json!(6), &json!(1.0), &json!("constant")), "{then}: {s}");
        assert_eq!(s["saves"]["interval_ns"]["n"], 5, "{s}");
    }
    // a file made and left empty is of its save
    let mut calls = vec![];
    for n in 0..4u64 {
        calls.extend(saved(1000 * n, &format!("m_{n}_0.pt")));
        calls.extend(saved(1000 * n + 5, &format!("m_{n}_1.pt")).into_iter().filter(|(_, _, c)| !c.starts_with("write")));
    }
    let s = site(&calls);
    assert_eq!((&s["touches"], &s["saves"]["count"]), (&json!(8), &json!(4)), "{s}");
    // every file looked at in order, then one shuffled pass that reads them
    let read = |n: u64| format!("read(FD, \"\"..., 1048576) = {n}");
    let mut calls: Vec<_> = (0..100u64).flat_map(|i| open(i, &format!("s_{i:03}"), &[stat])).collect();
    let (mut order, mut x): (Vec<usize>, u64) = ((0..100).collect(), 88172645463325252);
    for i in (1..100).rev() {
        (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
        order.swap(i, (x >> 16) as usize % (i + 1));
    }
    let pass: Vec<_> = order.iter().enumerate().map(|(i, p)| open(1000 + i as u64, &format!("s_{p:03}"), &[&read(4096)])).collect();
    calls.extend(pass.concat());
    let s = site(&calls);
    assert_eq!((&s["kind"], &s["touches"], &s["epochs"]), (&json!("set"), &json!(100), &json!([100])), "{s}");
    assert_eq!((&s["selection"]["verdict"], &s["order"]["verdict"], &s["size"]["verdict"]), (&json!("undecided"), &json!("permuted"), &json!("constant")), "{s}");
    // an empty sample is read, at its end
    let calls: Vec<_> = (0..20u64).flat_map(|i| open(i, &format!("s_{i:03}"), &[&read(if i == 3 { 0 } else { 4096 })])).collect();
    assert_eq!(site(&calls)["touches"], 20);
}

/// A log appended to by a shell's `>>`, opened by the shell and written by its child, was
/// `overwrite` (RC6): with its size unknown its writes are exported from 0, each open's again.
#[test]
fn a_log_appended_by_another_lane_than_opened_it_is_not_rewritten() {
    let d = tmp("append-lanes");
    let appends = |first: Option<&str>| {
        let mut calls: Vec<(u32, u64, String)> = first.map(|c| (7, 0, c.to_string())).into_iter().collect();
        for i in 0..5u32 {
            let (ms, child) = (100 * (1 + i as u64), 10 + i);
            calls.push((7, ms, "openat(AT_FDCWD</d>, \"/d/log\", O_WRONLY|O_CREAT|O_APPEND, 0666) = 1</d/log>".into()));
            calls.push((7, ms + 1, format!("clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f) = {child}")));
            calls.push((7, ms + 2, "close(1</d/log>) = 0".into()));
            calls.push((child, ms + 3, "write(1</d/log>, \"\"..., 3000) = 3000".into()));
            calls.push((child, ms + 4, "close(1</d/log>) = 0".into()));
        }
        digest_of(&d, &timed_strace(&calls), &[])["sites"][0].clone()
    };
    for first in [None, Some("truncate(\"/d/log\", 0) = 0")] {
        let s = appends(first);
        assert_eq!((&s["kind"], &s["rewrite"]["verdict"], &s["rewrite"]["rewritten_paths"]), (&json!("bulk_write"), &json!("new_names"), &json!(0)), "{first:?}: {s}");
        assert_eq!(s["label"]["verdict"], "undecided", "{s}");
    }
}

/// A directory removed is an item removed (RC6): only unlinks were counted, and IO500's
/// mdtest directories were `0 removed` under a life of `mkdir > rmdir`.
#[test]
fn a_directory_removed_is_counted() {
    let d = tmp("rmdir");
    let mut calls: Vec<(u32, u64, String)> = (0..4u64).map(|i| (7, i, format!("mkdir(\"/d/dir.{i}\", 0777) = 0"))).collect();
    calls.push((7, 5, "rmdir(\"/d/dir.3\") = -1 ENOTEMPTY (Directory not empty)".into()));
    calls.extend((0..3u64).map(|i| (7, 10 + i, format!("rmdir(\"/d/dir.{i}\") = 0"))));
    let s = digest_of(&d, &timed_strace(&calls), &[])["sites"][0].clone();
    assert_eq!((&s["kind"], &s["items"], &s["lifetime"]["removed"]), (&json!("metadata"), &json!(4), &json!(3)), "{s}");
}

/// G28 (brief item 88, addition 4, 2026-12-17): in a capture whose record says the command was
/// `aeiou run`, a lane whose every call is on the root or a `.aeiou` name is the runner's own
/// (its empty check, its manifest and the root's fsync), set aside before the analysis and
/// said in a note; the same lane in another program's capture is the application's and kept.
#[test]
fn the_runners_own_lane_is_set_aside_in_a_capture_of_aeiou_run() {
    let d = tmp("runner-lane");
    let mut t = String::new();
    let mut at = 1700000000.0f64;
    let mut line = |tid: u32, call: &str| {
        at += 0.001;
        t += &format!("{tid} {at:.6} {call} <0.000010>\n");
    };
    // the runner's main thread: the root's empty check, then its manifest and the root's fsync
    line(100, "newfstatat(AT_FDCWD</d>, \"/d\", {st_mode=S_IFDIR|0755, st_size=4096, ...}, 0) = 0");
    line(100, "openat(AT_FDCWD</d>, \"/d\", O_RDONLY|O_CLOEXEC|O_DIRECTORY) = 3</d>");
    line(100, "getdents64(3</d>, 0x5 /* 2 entries */, 32768) = 48");
    line(100, "close(3</d>) = 0");
    // a dataset's first file, whose st_blksize a parameter reads (RC3), after its manifest, and
    // a namespace's root made and listed
    line(100, "openat(AT_FDCWD</d>, \"/d/s/.aeiou-dataset.json\", O_RDONLY|O_CLOEXEC) = 3</d/s/.aeiou-dataset.json>");
    line(100, "read(3</d/s/.aeiou-dataset.json>, \"\"..., 4096) = 100");
    line(100, "close(3</d/s/.aeiou-dataset.json>) = 0");
    line(100, "statx(AT_FDCWD</d>, \"/d/s/000.npz\", AT_STATX_SYNC_AS_STAT, STATX_ALL, {stx_mask=STATX_ALL, stx_size=4096}) = 0");
    line(100, "mkdir(\"/d/out\", 0777) = 0");
    line(100, "openat(AT_FDCWD</d>, \"/d/out\", O_RDONLY|O_CLOEXEC|O_DIRECTORY) = 3</d/out>");
    line(100, "getdents64(3</d/out>, 0x5 /* 2 entries */, 32768) = 48");
    line(100, "close(3</d/out>) = 0");
    // the residency sample of a cold start, and the flush of a namespace's root (RC5)
    line(100, "openat(AT_FDCWD</d>, \"/d/s/001.npz\", O_RDONLY|O_CLOEXEC) = 3</d/s/001.npz>");
    line(100, "close(3</d/s/001.npz>) = 0");
    line(100, "openat(AT_FDCWD</d>, \"/d/out\", O_RDONLY|O_CLOEXEC) = 3</d/out>");
    line(100, "fsync(3</d/out>) = 0");
    line(100, "close(3</d/out>) = 0");
    // the actors: each reads its files
    for (tid, k) in [(101, 0), (102, 1), (101, 2), (102, 3)] {
        let p = format!("/d/s/{k:03}.npz");
        line(tid, &format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY|O_CLOEXEC) = 4<{p}>"));
        line(tid, &format!("read(4<{p}>, \"x\"..., 4096) = 4096"));
        line(tid, &format!("close(4<{p}>) = 0"));
    }
    line(100, "openat(AT_FDCWD</d>, \"/d/.aeiou-namespace.json.tmp.100\", O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0644) = 3</d/.aeiou-namespace.json.tmp.100>");
    line(100, "write(3</d/.aeiou-namespace.json.tmp.100>, \"{}\", 2) = 2");
    line(100, "close(3</d/.aeiou-namespace.json.tmp.100>) = 0");
    line(100, "rename(\"/d/.aeiou-namespace.json.tmp.100\", \"/d/.aeiou-namespace.json\") = 0");
    line(100, "openat(AT_FDCWD</d>, \"/d\", O_RDONLY|O_CLOEXEC|O_DIRECTORY) = 3</d>");
    line(100, "fsync(3</d>) = 0");
    line(100, "close(3</d>) = 0");
    let digest_of = |tag: &str, argv: serde_json::Value| -> Value {
        let cap = d.join(tag);
        node_capture(&cap, &t);
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(cap.join("capture.json")).unwrap()).unwrap();
        rec["command"]["argv"] = argv;
        std::fs::write(cap.join("capture.json"), rec.to_string()).unwrap();
        let o = tool(&["digest", s(&cap), "--root", "/d", "--no-questions"]);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let lanes = |doc: &Value| doc["lanes"].as_array().unwrap().len();
    let names = |doc: &Value| doc["templates"].as_array().unwrap().iter().map(|t| t["template"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let run = digest_of("run", serde_json::json!(["/opt/aeiou/bin/aeiou", "run", "x.ast.json", "--root", "/d"]));
    assert_eq!(lanes(&run), 2, "{}", run["lanes"]);
    assert!(names(&run).iter().all(|n| n != "." && !n.starts_with(".aeiou")), "{:?}", names(&run));
    assert_eq!(run["notes"]["runner_lanes"], "1 lane set aside as `aeiou run`'s own (the capture's command): a call on a `.aeiou` name, by path or through an open, which no workload's lane makes, or every call on the root; `metrics` counts them");
    // another program, or `aeiou` doing something else: the lane is the application's
    for (tag, argv) in [("app", serde_json::json!(["/usr/bin/python3", "train.py"])), ("dry", serde_json::json!(["aeiou", "dry-run", "x.ast.json"]))] {
        let doc = digest_of(tag, argv);
        assert_eq!(lanes(&doc), 3, "{tag}");
        assert!(names(&doc).iter().any(|n| n == "."), "{tag}: {:?}", names(&doc));
        assert!(doc["notes"].get("runner_lanes").is_none(), "{tag}");
    }
}

/// RC5 (2026-12-30): the same of real captures of the runner itself, so what it calls on the
/// storage cannot drift from what the digest knows. A run that reads a dataset, by blocks of its
/// storage's size, and writes a namespace in a directory of its own, and one that empties that
/// directory first: the digest holds the actor's lane and names alone, and its structure is its
/// plan's. Until then the namespace root's flush, an open without O_DIRECTORY, kept the main
/// thread's lane, and no such capture's was. One actor, so that no verdict is the run's timing;
/// not `--judge`, since `metrics` counts the runner's calls (G28), a third of so short a run's.
#[test]
fn a_real_capture_of_aeiou_run_has_its_plans_structure() {
    let d = tmp("runner-lane-real");
    let root = d.join("r");
    std::fs::create_dir(&root).unwrap();
    let ast = json!({
        "ast": "0.36", "name": "rw", "doc": "reads a dataset in its storage's blocks and writes a namespace",
        "params": {"tp": {"default": 1, "unit": "count", "doc": "GPUs a replica", "cli": false},
                   "pp": {"default": 1, "unit": "count", "doc": "GPUs a replica", "cli": false},
                   "blk": {"default": {"from": "st_blksize", "of": "t", "fallback": 4096}, "unit": "bytes"}},
        "datasets": {"t": {"pattern": "t/{id:04}.bin", "layout": "whole", "access": "map", "count": 16, "size": {"const": 9000}, "seed": 1}},
        "namespaces": {"o": {"pattern": "o/{g}_{a}.bin", "fields": {"g": "int", "a": "int"}, "size": "as_written", "seed": 2}},
        "actors": {"a": {"body": [{"loop": {"index": "i", "to": 4, "body": [
            {"let": {"name": "f", "value": {"consume": "t"}}},
            {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}},
            {"read": {"file": {"ref": "f"}, "len": {"param": "blk"}, "repeat": "until_eof"}},
            {"close": {"file": {"ref": "f"}}},
            {"let": {"name": "c", "value": {"object": {"namespace": "o", "fields": {"g": {"actor": "id"}, "a": {"index": "i"}}}}}},
            {"open": {"file": {"ref": "c"}, "flags": ["WRONLY", "CREAT"], "mode": 420}},
            {"write": {"file": {"ref": "c"}, "len": 4096}},
            {"close": {"file": {"ref": "c"}}}]}}]}}});
    let x = d.join("rw.ast.json");
    std::fs::write(&x, ast.to_string()).unwrap();
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let ok = |o: Output| {
        assert_eq!(o.status.code(), Some(0), "{}{}", text(&o).0, text(&o).1);
        o
    };
    ok(Command::new(aeiou).args(["datagen", s(&x), "--root", s(&root), "--replicas", "1"]).output().unwrap());
    let blk = std::os::unix::fs::MetadataExt::blksize(&std::fs::metadata(root.join("t/0000.bin")).unwrap()).to_string();
    let plan = d.join("plan.jsonl");
    ok(Command::new(aeiou).args(["dry-run", s(&x), "--replicas", "1", "--st-blksize", &blk, "--emit-trace", s(&plan)]).output().unwrap());
    let digest = |of: &Path, to: &str| -> Value {
        let to = d.join(to);
        let mut args = vec!["digest", s(of), "--no-questions", "-o", s(&to)];
        if of.is_dir() {
            args.extend(["--root", s(&root)]);
        }
        ok(tool(&args));
        serde_json::from_str(&std::fs::read_to_string(&to).unwrap()).unwrap()
    };
    digest(&plan, "plan.json");
    for (tag, more) in [("fresh", None), ("again", Some("--clean-namespaces"))] {
        let cap = d.join(tag);
        let mut args = vec!["capture", "--source", "strace", "--root", s(&root), "-o", s(&cap)];
        args.extend(["--accept", "alone", "--accept", "clock"]);
        args.extend(["--", aeiou, "run", s(&x), "--root", s(&root), "--replicas", "1", "--no-drop-caches"]);
        args.extend(more);
        ok(tool(&args));
        let doc = digest(&cap, &format!("{tag}.json"));
        let mut names: Vec<&str> = doc["templates"].as_array().unwrap().iter().map(|t| t["template"].as_str().unwrap()).collect();
        names.sort();
        assert_eq!((names, doc["lanes"].as_array().unwrap().len()), (vec!["o/{a}_{b}.bin", "t/{a:04}.bin"], 1), "{tag}");
        ok(tool(&["compare", s(&d.join(format!("{tag}.json"))), s(&d.join("plan.json"))]));
    }
}

/// RC3 (2026-12-29): a lane that only reads through an open another lane made (its lines carry
/// the open's id and no path), or only submits on one, is the workload's, never set aside as
/// `aeiou run`'s own; a lane whose every call is on the runner's own opens still is.
#[test]
fn a_lane_on_another_lanes_open_is_the_workloads() {
    let d = tmp("runner-lane-shared");
    let mut t = String::new();
    let mut at = 1700000000.0f64;
    let mut line = |tid: u32, call: &str| {
        at += 0.001;
        t += &format!("{tid} {at:.6} {call} <0.000010>\n");
    };
    let thread = "child_stack=0x7f, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD, parent_tid=[0], tls=0x7f, child_tidptr=0x7f";
    for c in [101, 102, 103, 104, 105] {
        line(100, &format!("clone({thread}) = {c}"));
    }
    line(100, "openat(AT_FDCWD</d>, \"/d\", O_RDONLY|O_CLOEXEC|O_DIRECTORY) = 3</d>");
    line(101, "openat(AT_FDCWD</d>, \"/d/index\", O_RDONLY|O_CLOEXEC) = 4</d/index>");
    line(101, "pread64(4</d/index>, \"\"..., 4096, 0) = 4096");
    for k in 1..4 {
        line(102, &format!("pread64(4</d/index>, \"\"..., 4096, {}) = 4096", k * 8192));
        line(103, &format!("io_submit(0x7f, 1, [{{aio_data=0, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=4</d/index>, aio_buf=0x55, aio_nbytes=4096, aio_offset={}}}]) = 1", k * 65536));
        line(103, "io_getevents(0x7f, 1, 1, [{data=0, obj=0x55, res=4096, res2=0}], NULL) = 1");
    }
    // one that only stats the workload's files, and none of the runner's: the workload's
    line(105, "newfstatat(AT_FDCWD</d>, \"/d/index\", {st_mode=S_IFREG|0644, st_size=9}, 0) = 0");
    // a thread of the runner's own, on the root through its main thread's open
    line(104, "fsync(3</d>) = 0");
    line(101, "close(4</d/index>) = 0");
    line(100, "close(3</d>) = 0");
    let digest_of = |tag: &str, argv: serde_json::Value| -> Value {
        let cap = d.join(tag);
        node_capture(&cap, &t);
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(cap.join("capture.json")).unwrap()).unwrap();
        rec["command"]["argv"] = argv;
        std::fs::write(cap.join("capture.json"), rec.to_string()).unwrap();
        let o = tool(&["digest", s(&cap), "--root", "/d", "--no-questions"]);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let index = |doc: &Value| doc["templates"].as_array().unwrap().iter().find(|t| t["template"] == "index").unwrap().clone();
    let (run, app) = (digest_of("run", serde_json::json!(["aeiou", "run", "x.ast.json", "--root", "/d"])), digest_of("app", serde_json::json!(["python3", "x.py"])));
    // `lanes` tells of the lanes that opened what they or others used, or submitted, or stat'ed
    let lanes = |doc: &Value| doc["lanes"].as_array().unwrap().iter().map(|l| l["lane"].as_i64().unwrap()).collect::<Vec<_>>();
    assert_eq!((lanes(&run), lanes(&app)), (vec![1, 3, 4], vec![0, 1, 3, 4]), "{}", app["lanes"]);
    assert_eq!(index(&run)["ops"], index(&app)["ops"]);
    assert!(run["notes"]["runner_lanes"].as_str().unwrap().starts_with("2 lanes "), "{}", run["notes"]);
}

/// G23 (stage B, 2026-12-17): a capture set's directory, rank 0's capture with its
/// `capture-set.json`, is read as one capture: the nodes' lines merged by time on rank 0's clock
/// (each node's stamps less its offset), its pids, a clone's result among them, numbered
/// `rank × 10,000,000 + pid` so two nodes' pids never meet, each node's first process an
/// instance, and the set, its offsets and their bounds said in the document.
#[test]
fn a_capture_set_is_read_as_one_capture() {
    let d = tmp("capture-set");
    let (n0, n1) = (d.join("cap-n0"), d.join("cap-n1"));
    let line = |pid: u32, t: f64, p: &str| {
        format!(
            "{pid} {t:.6} openat(AT_FDCWD</d>, \"/d/{p}\", O_RDONLY|O_CLOEXEC) = 3</d/{p}> <0.000010>\n{pid} {:.6} read(3</d/{p}>, \"x\"..., 4096) = 4096 <0.000100>\n{pid} {:.6} close(3</d/{p}>) = 0 <0.000005>\n",
            t + 0.001,
            t + 0.002
        )
    };
    let (mut a, mut b) = (String::new(), String::from("100 1700000001.999000 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f) = 101 <0.000020>\n"));
    // node 0's clone is unfinished when node 1's first process appears: a node's process is
    // never another node's child
    a += "100 1699999999.990000 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD, child_tidptr=0x7f <unfinished ...>\n";
    a += "100 1700000000.200000 <... clone resumed>) = 102 <0.000020>\n";
    for k in 0..6 {
        a += &line(100, 1700000000.0 + k as f64 * 0.01, &format!("train/s_{:03}.npz", 2 * k));
        // node 1's clock runs 2 s ahead of rank 0's: its reads fall between node 0's
        b += &line(101, 1700000002.005 + k as f64 * 0.01, &format!("train/s_{:03}.npz", 2 * k + 1));
    }
    node_capture(&n0, &a);
    node_capture(&n1, &b);
    let node = |rank: i64, dir: &Path, off: f64| {
        serde_json::json!({"rank": rank, "host": format!("n{rank}"), "directory": dir, "source": "strace", "clock_offset_s": off, "clock_bound_s": 0.0002,
                           "trace_sha256": sha256_of(&dir.join("trace.txt")), "exit": 0, "complete": true})
    };
    let set = serde_json::json!({"aeiou_capture_set": 1, "capture_id": "job-1", "ranks": 2, "nodes": [node(0, &n0, 0.0), node(1, &n1, 2.0)],
                                 "clock_end": {"0": {"offset_s": 0.0, "bound_s": 0.0001}, "1": {"offset_s": 2.0003, "bound_s": 0.0002}}, "status": "complete"});
    std::fs::write(n0.join("capture-set.json"), set.to_string()).unwrap();

    let o = tool(&["metrics", s(&n0), "--root", "/d"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let m: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!((m["total"]["ops"].as_u64(), m["instances"].as_u64()), (Some(36), Some(2)), "{m}");
    assert_eq!(m["notes"].get("threads_without_clone"), None, "a node's first process is its capture's root: {m}");
    assert_eq!(m["capture_set"]["nodes"].as_array().map(Vec::len), Some(2), "{m}");

    let o = tool(&["digest", s(&n0), "--root", "/d", "--no-questions"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let cs = &doc["capture_set"];
    assert_eq!((cs["capture_id"].as_str(), cs["status"].as_str()), (Some("job-1"), Some("complete")), "{cs}");
    let n = &cs["nodes"][1];
    assert_eq!((n["rank"].as_i64(), n["offset_s"].as_f64(), n["bound_s"].as_f64(), n["offset_end_s"].as_f64(), n["pids_from"].as_i64()), (Some(1), Some(2.0), Some(0.0002), Some(2.0003), Some(10_000_000)), "{n}");
    assert_eq!((cs["directory"].as_str(), n["trace"].as_str()), (Some("cap-n0"), Some("cap-n1/trace.txt")), "{cs}");
    assert!(!text(&o).0.contains(s(&d)), "{}", text(&o).0);
    let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "set").expect("a set site");
    // rank 0's clock interleaves them: one pass over the twelve, in order, two lanes apart
    assert_eq!((site["touches"].as_i64(), site["shares"]["verdict"].as_str(), site["shares"]["lanes"].as_i64()), (Some(12), Some("disjoint"), Some(2)), "{site}");
    assert_eq!(site["order"]["merged"]["verdict"], "sequential", "{site}");
    assert_eq!(doc["source"], "strace");

    // a node's trace that is not the one the set recorded is refused, naming it
    std::fs::write(n1.join("trace.txt"), b.replace("4096) = 4096", "4096) = 4095")).unwrap();
    let (_, err) = text(&tool(&["digest", s(&n0), "--root", "/d", "--no-questions"]));
    assert!(err.contains("cap-n1/trace.txt") && err.contains("not the trace the capture set recorded"), "{err}");
    // and a node whose directory is not here, nor beside the set's, is named
    std::fs::remove_dir_all(&n1).unwrap();
    let (_, err) = text(&tool(&["digest", s(&n0), "--root", "/d", "--no-questions"]));
    assert!(err.contains("rank 1") && err.contains("cap-n1"), "{err}");
}

/// A capture that says itself incomplete is said so by each reader, on standard error and in the
/// document, which is what leaves its owner: one capture, by its directory or its trace's name;
/// a set, for a node's, for a rank that is not there, and for how it ended.
#[test]
fn an_incomplete_capture_is_said_so_in_every_document_made_of_it() {
    let d = tmp("incomplete-capture");
    let line = |pid: u32, k: u32| {
        format!("{pid} 1700000000.{k:06} openat(AT_FDCWD</d>, \"/d/f{k}\", O_RDONLY) = 3</d/f{k}> <0.000010>\n{pid} 1700000000.{:06} read(3</d/f{k}>, \"x\"..., 4096) = 4096 <0.000100>\n{pid} 1700000000.{:06} close(3</d/f{k}>) = 0 <0.000005>\n", k + 1, k + 2)
    };
    let (n0, n1) = (d.join("n0"), d.join("n1"));
    let node = |rank: i64, dir: &Path, why: Option<&str>| {
        node_capture(dir, &(0..4).map(|k| line(100, 10 * k)).collect::<String>());
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("capture.json")).unwrap()).unwrap();
        rec["complete"] = serde_json::json!(why.is_none());
        rec["incomplete_because"] = serde_json::json!(why.map(|w| [w]));
        std::fs::write(dir.join("capture.json"), rec.to_string()).unwrap();
        serde_json::json!({"rank": rank, "host": "h", "directory": dir, "source": "strace", "trace_sha256": sha256_of(&dir.join("trace.txt")), "exit": 0, "complete": why.is_none()})
    };
    let every = |trace: &Path, want: Option<&str>| {
        let out = d.join("doc.json");
        for args in [&["metrics"][..], &["digest", "--no-questions"], &["export"]] {
            let o = tool(&[args, &[s(trace), "--root", "/d", "-o", s(&out)]].concat());
            let (_, err) = text(&o);
            assert_eq!(o.status.code(), Some(0), "{err}");
            let doc = std::fs::read_to_string(&out).unwrap();
            let doc: Value = serde_json::from_str(if args[0] == "export" { doc.lines().next().unwrap() } else { &doc }).unwrap();
            let said = doc["notes"]["capture_incomplete"].as_str();
            assert_eq!((said.is_some(), err.contains("the trace is incomplete: ")), (want.is_some(), want.is_some()), "{args:?} {}: {err}", trace.display());
            assert!(want.is_none_or(|w| said.unwrap().contains(w) && err.contains(w)), "{args:?}: {said:?} {err}");
        }
        tool(&["digest", "--no-questions", s(trace), "--root", "/d", "-o", s(&out)]);
        let (compared, _) = text(&tool(&["compare", s(&out), s(&out)]));
        assert_eq!(compared.contains("WARNING: A is of an incomplete capture: "), want.is_some(), "{compared}");
    };
    let (ok, bad) = (node(0, &n0, None), node(1, &n1, Some("3 path(s) not copied")));
    every(&n0, None);
    every(&n1, Some("3 path(s) not copied"));
    every(&n1.join("trace.txt"), Some("3 path(s) not copied"));
    let set = |nodes: Vec<&Value>, status: &str| std::fs::write(n0.join("capture-set.json"), serde_json::json!({"aeiou_capture_set": 1, "capture_id": "j", "ranks": 2, "nodes": nodes, "clock_end": null, "status": status}).to_string()).unwrap();
    set(vec![&ok, &bad], "complete");
    every(&n0, Some("rank 1: 3 path(s) not copied"));
    set(vec![&ok], "incomplete: rank 1 was lost");
    every(&n0, Some("rank 1 was lost; no capture of 1 of its 2 ranks (1)"));
    std::fs::remove_file(n0.join("capture-set.json")).unwrap();
    // a strace capture killed before its end: its record names a trace and has no sum of it
    let recorded = |dir: &Path, f: &dyn Fn(&mut Value)| {
        let path = dir.join("capture.json");
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        f(&mut rec);
        std::fs::write(&path, rec.to_string()).unwrap();
    };
    recorded(&n0, &|r| {
        r["trace"] = serde_json::json!({"file": "trace.txt"});
        r["in_progress"] = serde_json::json!({"pid": 1});
        r["complete"] = serde_json::json!(false);
        r["incomplete_because"] = serde_json::json!(["the capture did not finish"]);
    });
    every(&n0, Some("the capture did not finish"));
    every(&n0.join("trace.txt"), Some("the capture did not finish"));
    // another trace beside it, or one with no record, is not that one
    std::fs::copy(n0.join("trace.txt"), n0.join("mine.txt")).unwrap();
    every(&n0.join("mine.txt"), None);
    std::fs::copy(n0.join("trace.txt"), d.join("trace.txt")).unwrap();
    every(&d.join("trace.txt"), None);
    // one that ended well, whatever its record lacks
    for lacks in ["sha256", "trace", "complete"] {
        node(0, &n0, None);
        recorded(&n0, &|r| {
            let of = if lacks == "sha256" { &mut r["trace"] } else { r };
            of.as_object_mut().unwrap().remove(lacks).unwrap();
        });
        every(&n0.join("trace.txt"), None);
    }
    // a trace that is not the one the record is of
    std::fs::write(n1.join("trace.txt"), (0..5).map(|k| line(100, 10 * k)).collect::<String>()).unwrap();
    every(&n1.join("trace.txt"), None);
}

/// RC10: a node lost during the capture left a set with `"nodes": []`, read by nothing: the nodes
/// that ended well are found beside rank 0's, by their own records, and the rest named.
#[test]
fn a_set_that_lost_a_node_is_read_by_the_nodes_there_are() {
    let d = tmp("set-lost");
    let dir = |r: i64| d.join(format!("cap-{r}"));
    let write = |r: i64, f: &dyn Fn(&mut Value)| {
        let t = 1_700_000_000.0 + r as f64 * 2.0;
        node_capture(&dir(r), &(0..4).map(|k| format!("100 {:.6} openat(AT_FDCWD</d>, \"/d/f{r}{k}\", O_RDONLY) = 3</d/f{r}{k}> <0.000010>\n100 {:.6} read(3</d/f{r}{k}>, \"x\"..., 4096) = 4096 <0.000100>\n100 {:.6} close(3</d/f{r}{k}>) = 0 <0.000005>\n", t + k as f64, t + k as f64 + 0.1, t + k as f64 + 0.2)).collect::<String>());
        let mut rec: Value = serde_json::from_str(&std::fs::read_to_string(dir(r).join("capture.json")).unwrap()).unwrap();
        rec["complete"] = serde_json::json!(true);
        for (k, v) in [("rank", serde_json::json!(r)), ("ranks", serde_json::json!(4)), ("capture_id", Value::Null), ("coordinator", serde_json::json!("n0:29871")), ("barrier", serde_json::json!({"arrived": t - 1.1, "released": t - 1.0})), ("end", serde_json::json!({"realtime": t - 0.2})), ("host", serde_json::json!({"name": format!("n{r}")})), ("clock", serde_json::json!({"offset_to_rank_0": {"offset_s": r as f64 * 2.0, "bound_s": 0.001}}))] {
            rec[k] = v;
        }
        f(&mut rec);
        std::fs::write(dir(r).join("capture.json"), rec.to_string()).unwrap();
    };
    // when rank 3's clock showed rank 0's start
    let at = 1_700_000_005.0;
    write(0, &|_| {});
    // rank 1 was killed; rank 3's directory is of the job started again, 1.2 s after this start
    write(1, &|r| {
        r["trace"] = serde_json::json!({"file": "trace.txt"});
        r["complete"] = serde_json::json!(false);
        for k in ["barrier", "clock", "coordinator"] {
            r.as_object_mut().unwrap().remove(k).unwrap();
        }
    });
    write(2, &|_| {});
    write(3, &|r| r["barrier"]["released"] = serde_json::json!(at + 1.2));
    std::fs::write(dir(0).join("capture-set.json"), serde_json::json!({"aeiou_capture_set": 1, "capture_id": null, "ranks": 4, "coordinator": "n0:29871", "nodes": [], "clock_end": null, "status": "incomplete: rank 1 (n1): connection closed"}).to_string()).unwrap();
    for cmd in [&["metrics"][..], &["digest", "--no-questions"]] {
        let o = tool(&[cmd, &[s(&dir(0)), "--root", "/d"]].concat());
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
        let nodes: Vec<(i64, f64, &str)> = doc["capture_set"]["nodes"].as_array().unwrap().iter().map(|n| (n["rank"].as_i64().unwrap(), n["offset_s"].as_f64().unwrap(), n["host"].as_str().unwrap())).collect();
        assert_eq!(nodes, [(0, 0.0, "n0"), (2, 4.0, "n2")]);
        let why = doc["notes"]["capture_incomplete"].as_str().unwrap();
        assert!(why.contains("rank 1 (n1): connection closed") && why.contains("no capture of 2 of its 4 ranks (1, 3)"), "{why}");
        assert!(text(&o).1.contains(why), "{}", text(&o).1);
    }
    let ranks = || serde_json::from_slice::<Value>(&tool(&["metrics", s(&dir(0)), "--root", "/d"]).stdout).unwrap()["capture_set"]["nodes"].as_array().unwrap().iter().map(|n| n["rank"].as_i64().unwrap()).collect::<Vec<_>>();
    // one let go before this start, and one this start was slow to reach while its command ran
    write(3, &|r| r["barrier"]["released"] = serde_json::json!(at - 1.2));
    assert_eq!(ranks(), [0, 2]);
    write(3, &|r| r["barrier"]["released"] = serde_json::json!(at + 0.6));
    assert_eq!(ranks(), [0, 2, 3]);
    std::fs::remove_file(dir(3).join("capture.json")).unwrap();
    // a trace changed since, or two directories that both say they are a rank's: not guessed
    std::fs::create_dir(d.join("cap-2b")).unwrap();
    std::fs::copy(dir(2).join("capture.json"), d.join("cap-2b").join("capture.json")).unwrap();
    std::fs::write(d.join("cap-2b").join("trace.txt"), "").unwrap();
    assert_eq!(ranks(), [0, 2]);
    std::fs::remove_file(d.join("cap-2b").join("capture.json")).unwrap();
    std::fs::write(dir(2).join("trace.txt"), "").unwrap();
    assert_eq!(ranks(), [0]);
}

#[test]
fn digest_usage_errors_and_failures() {
    let d = tmp("digest-usage");
    let (_, err) = text(&tool(&["digest"]));
    assert!(err.starts_with("aeiou-trace digest: the following required arguments were not provided:\n  <TRACE>"), "{err}");
    assert!(err.contains("Usage: aeiou-trace digest [OPTIONS] --root <DIR> <TRACE>"), "{err}");
    let trace = d.join("t.strace");
    std::fs::write(&trace, npz_strace(&["a/1.npz", "a/2.npz"])).unwrap();
    let o = tool(&["digest", s(&trace), "--no-questions"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--root <DIR>") && text(&o).1.contains("needed for an strace; an exported trace file carries its root"), "{}", text(&o).1);
    for (args, want) in [
        (vec!["--epochs", "0"], "--epochs must be at least 1"),
        (vec!["--candidates", "0"], "--candidates must be at least 1"),
    ] {
        let mut a = vec!["digest", s(&trace), "--root", "/d"];
        a.extend(args);
        let o = tool(&a);
        assert_eq!(o.status.code(), Some(2));
        assert!(text(&o).1.starts_with(&format!("aeiou-trace digest: {want}")), "{}", text(&o).1);
    }
    let o = tool(&["digest", "-", "--root", "/d"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("the digest reads the trace as a file, never stdin"), "{}", text(&o).1);
    let o = tool(&["digest", "/no/such/trace", "--root", "/d"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.starts_with("aeiou-trace digest: /no/such/trace: No such file or directory"), "{}", text(&o).1);
    let o = tool(&["digest", s(&trace), "--root", "/nowhere", "--no-questions"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.starts_with(&format!("aeiou-trace digest: {}: no call under --root /nowhere", s(&trace))), "{}", text(&o).1);
    // answers named and absent, with no terminal to ask on
    let missing = d.join("none.answers.json");
    let o = Command::new(bin()).args(["digest", s(&trace), "--root", "/d", "--answers", s(&missing)]).stdin(Stdio::null()).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("no such answers file, and no terminal to ask on"), "{}", text(&o).1);
    // an application the records do not have, and records that are not there
    let o = tool(&["digest", s(&trace), "--root", "/d", "--application", "nope"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.starts_with("aeiou-trace digest: --application nope: no such application record; one of diskann, faiss, io500, ior, lmcache, md-workbench, mdtest, milvus, pfind, pytorch-dcp"), "{}", text(&o).1);
    let o = tool(&["digest", s(&trace), "--root", "/d", "--applications", s(&d.join("absent"))]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("absent: no such directory of application records"), "{}", text(&o).1);
}

/// A trace of the golden corpus (`tests/digest/`), copied to `to`.
fn corpus_trace(name: &str, to: &Path) {
    std::fs::copy(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/digest").join(name), to).unwrap();
}

/// `aeiou-trace` with its standard input a terminal (a pseudo-terminal, echo off) on which the
/// lines `typed` are typed, then end of input.
fn on_terminal(args: &[&str], typed: &[&str]) -> Output {
    use std::os::fd::FromRawFd;
    unsafe {
        let m = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        assert!(m >= 0 && libc::grantpt(m) == 0 && libc::unlockpt(m) == 0);
        let slave = libc::open(libc::ptsname(m), libc::O_RDWR | libc::O_NOCTTY);
        assert!(slave >= 0);
        let mut t: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(slave, &mut t), 0);
        t.c_lflag &= !libc::ECHO;
        assert_eq!(libc::tcsetattr(slave, libc::TCSANOW, &t), 0);
        let mut input: String = typed.iter().map(|l| format!("{l}\n")).collect();
        input.push('\x04'); // VEOF at the start of a line: end of input
        assert_eq!(libc::write(m, input.as_ptr().cast(), input.len()), input.len() as isize);
        let o = Command::new(bin()).args(args).env_remove("AEIOU_PYTHON").stdin(Stdio::from(std::os::fd::OwnedFd::from_raw_fd(slave))).output().unwrap();
        libc::close(m);
        o
    }
}

/// The answer "none of these" to the list of the shipped application records.
fn none_of_these() -> String {
    (aeiou::applications::shipped().apps.len() + 1).to_string()
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn digest_asks_on_a_terminal_and_writes_the_answers_beside_the_document() {
    let d = tmp("digest-ask");
    let tr = d.join("t.txt");
    corpus_trace("trace-1b35ac0c.in", &tr);
    let out = d.join("t.digest.json");
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "-o", s(&out), "--answered-by", "tester"], &[&none_of_these(), "7", "4", "1", "shuffle=True", "3", "", "2", "because"]);
    let (stdout, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{err}");
    let doc = read_json(&out);
    assert_eq!(doc["sites"][0]["selection"]["verdict"], "consume"); // 7 candidates refute a draw after 7 touches without a repeat
    let asked: Vec<&str> = doc["asserted"].as_array().unwrap().iter().map(|a| a.get("fact").unwrap_or(&a["question"]).as_str().unwrap()).collect();
    assert_eq!(asked, ["candidates", "passes", "size", "order"]);
    assert!(doc["asserted"].as_array().unwrap().iter().all(|a| a["by"] == "tester" && a["at"].as_str().unwrap().ends_with("+00:00")));
    assert_eq!(doc["trace_sha256"], sha256_of(&tr));
    let af = d.join("t.answers.json");
    let header = read_json(&af);
    assert_eq!((&header["trace"], &header["trace_sha256"], &header["by"]), (&Value::from(s(&tr)), &doc["trace_sha256"], &Value::from("tester")));
    assert_eq!(header["answers"].as_array().unwrap().len(), 4);
    assert!(header["application"].is_null());
    // the questions on stderr, the report on stdout, and what was kept said after it
    assert!(err.contains("How many files of this kind") && err.contains("number (Enter for don't know): "), "{err}");
    assert!(stdout.starts_with("digest of ") && stdout.contains(&format!("written: {}", s(&out))), "{stdout}");
    assert!(err.ends_with(&format!("answers: {}\nreplay without questions: aeiou-trace digest {} --root /d --answers {} -o {}\n", s(&af), s(&tr), s(&af), s(&out))), "{err}");
    // the command it says, run as a shell runs it, writes the same document again, whatever the
    // options and the names (RC3: it left out all but --root, --answers, and -o, unquoted)
    let odd = d.join("tt q's");
    std::fs::create_dir_all(&odd).unwrap();
    let (tr2, out2) = (odd.join("t $1.txt"), odd.join("e.digest.json"));
    std::fs::copy(&tr, &tr2).unwrap();
    let o = on_terminal(
        &["digest", s(&tr2), "--root", "/d", "--exclude", "*.nothing*", "--exclude=-x*", "--cwd", "/d", "--epochs", "4", "--candidates", "100", "--paths", "--metrics-block", "4096", "--chain-gap-us", "50", "-o", s(&out2), "--answered-by", "tester"],
        &[&none_of_these(), "", "1", "shuffle=True", "3", "", "2", "because"],
    );
    let err2 = text(&o).1;
    assert_eq!(o.status.code(), Some(0), "{err2}");
    let first = std::fs::read(&out2).unwrap();
    std::fs::remove_file(&out2).unwrap();
    let line = err2.lines().find_map(|l| l.strip_prefix("replay without questions: aeiou-trace ")).unwrap_or_else(|| panic!("{err2}"));
    let o = std::process::Command::new("sh").arg("-c").arg(format!("\"$T\" {line}")).env("T", env!("CARGO_BIN_EXE_aeiou-trace")).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{line}\n{}", text(&o).1);
    assert_eq!(String::from_utf8(std::fs::read(&out2).unwrap()).unwrap(), String::from_utf8(first).unwrap(), "{line}");
    // the file replays without a terminal, the same assertions
    let again = d.join("again.json");
    let o = tool(&["digest", s(&tr), "--root", "/d", "-o", s(&again), "--answers", s(&af)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc2 = read_json(&again);
    assert_eq!((&doc2["asserted"], &doc2["sites"]), (&doc["asserted"], &doc["sites"]));
}

#[test]
fn digest_asks_nothing_with_no_questions_and_keeps_answers_where_it_is_told() {
    let d = tmp("digest-ask-not");
    let tr = d.join("t.txt");
    corpus_trace("trace-1b35ac0c.in", &tr);
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "--no-questions"], &["100"]);
    assert_eq!(o.status.code(), Some(0));
    // asked nothing: the one line is the warning that the trace prints its calls' bytes
    let err = text(&o).1;
    assert!(err.starts_with("aeiou-trace digest: WARNING: this trace may hold secrets:") && err.lines().count() == 1, "{err}");
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["asserted"], serde_json::json!([]));
    // a terminal, no -o and no --answers: the answers are in the document only, and it says so
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "--text"], &[&none_of_these(), "", "", "1", "", "3", "", "3", ""]);
    let (out, err) = text(&o);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert!(out.contains("asserted") && err.ends_with("answers: in the document only (give -o or --answers FILE to keep them as a file)\n"), "{err}");
    assert!(!std::fs::read_dir(&*d).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().ends_with(".answers.json")));
    // a terminal and an --answers path that does not exist yet: asked, then written there
    let new = d.join("new.json");
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "--answers", s(&new)], &[&none_of_these(), "", "", "1", "", "3", "", "3", ""]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    assert_eq!(read_json(&new)["answers"][0]["answer"], "consume");
    // nothing answered: no file, and the document as without questions
    let none = d.join("none.json");
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "--answers", s(&none)], &[]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    assert!(!none.exists());
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["asserted"], serde_json::json!([]));
}

#[test]
fn digest_states_the_application_and_replays_it() {
    let d = tmp("digest-app");
    let tr = d.join("t.txt");
    corpus_trace("trace-a1c52e89.in", &tr);
    let o = tool(&["digest", s(&tr), "--root", "/d", "--application", "pytorch-dcp@2.14.1"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let app = &doc["application"];
    assert_eq!((&app["record"], &app["exact"]), (&Value::from("2.14"), &Value::from(true)));
    assert_eq!(app["options"], serde_json::json!({"single_file_per_rank": "one file per rank", "sync_files": "fsync on"}));
    assert!(app.get("app").is_none());
    let asserted: Vec<&str> = doc["asserted"].as_array().unwrap().iter().map(|a| a["question"].as_str().unwrap()).collect();
    assert_eq!(asserted, ["size"]); // the record's label is about a bulk write, and this template is read
    assert!(doc["asserted"][0]["by"].as_str().unwrap().contains("record"));
    let o = tool(&["digest", s(&tr), "--root", "/d", "--application", "pytorch-dcp@2.9"]);
    assert_eq!(o.status.code(), Some(0));
    assert!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["application"]["record"].is_null());
    // stated, with an --answers file named that is not there and no terminal to ask on
    let o = Command::new(bin()).args(["digest", s(&tr), "--root", "/d", "--application", "pytorch-dcp", "--answers", s(&d.join("x.json"))]).stdin(Stdio::null()).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("x.json: no such answers file, and no terminal to ask on"), "{}", text(&o).1);
    // on a terminal with the application stated: the options are asked, the answers file carries the application, the replay restores it
    let out = d.join("t.digest.json");
    let o = on_terminal(&["digest", s(&tr), "--root", "/d", "-o", s(&out), "--application", "pytorch-dcp@2.14.1"], &["2", "1", "", "", "3", "", "3", ""]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc = read_json(&out);
    assert_eq!(doc["application"]["options"], serde_json::json!({"single_file_per_rank": "one file per item", "sync_files": "fsync on"}));
    let af = d.join("t.answers.json");
    assert_eq!(read_json(&af)["application"], doc["application"]);
    let again = d.join("again.json");
    assert_eq!(tool(&["digest", s(&tr), "--root", "/d", "-o", s(&again), "--answers", s(&af)]).status.code(), Some(0));
    let again = read_json(&again);
    assert_eq!((&again["application"], &again["asserted"]), (&doc["application"], &doc["asserted"]));
    // the records of another tree
    let o = tool(&["digest", s(&tr), "--root", "/d", "--applications", s(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../applications")), "--application", "pytorch-dcp@2.14"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["application"]["record"], "2.14");
}

#[test]
fn digest_replays_an_answers_file_and_says_when_it_is_another_traces() {
    let d = tmp("digest-answers");
    let trace = d.join("t.strace");
    let paths: Vec<String> = (0..30).map(|i| format!("train/s_{i:03}.npz")).collect();
    std::fs::write(&trace, npz_strace(&paths.iter().map(String::as_str).collect::<Vec<_>>())).unwrap();
    let answers = d.join("a.answers.json");
    let header = |sha: &str| serde_json::json!({"aeiou_answers": 1, "trace": "t", "trace_sha256": sha, "by": "owner@host", "at": "2026-10-31T00:00:00+00:00", "application": null,
        "answers": [{"template": "train/s_{a:03}.npz", "fact": "candidates", "value": 31}, {"template": "train/s_{a:03}.npz", "question": "order", "answer": "permuted"}]});
    std::fs::write(&answers, header(&sha256_of(&trace)).to_string()).unwrap();
    let o = tool(&["digest", s(&trace), "--root", "/d", "--answers", s(&answers)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["asserted"][0]["value"], 31);
    assert_eq!(doc["asserted"][0]["by"], "owner@host");
    assert_eq!(doc["sites"][0]["selection"]["verdict"], "consume");
    assert!(doc["notes"].get("answers_trace").is_none());
    std::fs::write(&answers, header("0").to_string()).unwrap();
    let doc: Value = serde_json::from_slice(&tool(&["digest", s(&trace), "--root", "/d", "--answers", s(&answers)]).stdout).unwrap();
    assert!(doc["notes"]["answers_trace"].as_str().unwrap().contains("a.answers.json was answered on another trace (t)"), "{}", doc["notes"]);
    let mut moved = header("0");
    moved["trace"] = serde_json::json!("/home/owner/study/t.strace");
    std::fs::write(&answers, moved.to_string()).unwrap();
    let o = tool(&["digest", s(&trace), "--root", "/d", "--answers", s(&answers)]);
    assert!(!text(&o).0.contains("/home/owner") && !text(&o).0.contains(s(&d)) && text(&o).0.contains("on another trace (t.strace)"), "{}", text(&o).0);
    for (body, want) in [("{", "a.answers.json: "), ("[]", "not an aeiou_answers: 1 file"), (r#"{"aeiou_answers": 1, "answers": [1]}"#, "answers must be a list of objects")] {
        std::fs::write(&answers, body).unwrap();
        let o = tool(&["digest", s(&trace), "--root", "/d", "--answers", s(&answers)]);
        assert_eq!(o.status.code(), Some(1));
        assert!(text(&o).1.contains(want), "{want}: {}", text(&o).1);
    }
}

/// The peak resident set of `aeiou-trace args`, in KiB, measured from a fresh process (this test
/// binary run again for `peak_of_a_child` alone): a child's `ru_maxrss` counts the peak of the
/// process it was forked from, and this one, running every test of the crate, reaches gigabytes
/// under coverage, which the child would report as its own.
fn peak_kib(args: &[&str]) -> i64 {
    let o = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "trace_tool::peak_of_a_child", "--nocapture", "--test-threads=1"])
        .env("AEIOU_TEST_PEAK_ARGS", args.join("\x1f"))
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&o.stdout);
    let n = out.split("peak_kib=").nth(1).and_then(|r| r.split_whitespace().next());
    n.unwrap_or_else(|| panic!("no peak: {out}{}", String::from_utf8_lossy(&o.stderr))).parse().unwrap()
}

#[test]
#[ignore = "a helper: run by peak_kib in a fresh process, never alone"]
fn peak_of_a_child() {
    let args = std::env::var("AEIOU_TEST_PEAK_ARGS").unwrap();
    let child = Command::new(bin()).args(args.split('\x1f')).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let mut status = 0;
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let pid = unsafe { libc::wait4(child.id() as libc::pid_t, &mut status, 0, &mut ru) };
    assert_eq!(pid, child.id() as libc::pid_t);
    assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
    println!("peak_kib={}", ru.ru_maxrss);
}

#[test]
fn the_digests_memory_follows_the_opens_never_the_ops() {
    // the same 200 opens of 200 files, each reading the same 16 blocks once or 300 times over:
    // 3,200 reads against 960,000, and the peak the same within a few MiB
    let d = tmp("digest-memory");
    let write = |name: &str, rounds: usize| -> PathBuf {
        let p = d.join(name);
        let mut f = std::io::BufWriter::new(std::fs::File::create(&p).unwrap());
        writeln!(f, r#"{{"aeiou_trace":1,"root":"/d","lanes":1,"lines":0,"opens":200,"creates":[],"notes":{{}}}}"#).unwrap();
        let mut t = 0;
        for i in 0..200 {
            writeln!(f, r#"{{"lane":0,"t":{t},"dur":1,"op":"open","fd":{i},"path":"f/{i:04}.bin","flags":["RDONLY"]}}"#).unwrap();
            for _ in 0..rounds {
                for b in 0..16 {
                    t += 1;
                    writeln!(f, r#"{{"lane":0,"t":{t},"dur":1,"op":"read","fd":{i},"offset":{},"len":4096,"ret":4096}}"#, b * 4096).unwrap();
                }
            }
            t += 1;
            writeln!(f, r#"{{"lane":0,"t":{t},"dur":1,"op":"close","fd":{i},"ret":0}}"#).unwrap();
        }
        p
    };
    let (small, large) = (write("small.jsonl", 1), write("large.jsonl", 300));
    let a = peak_kib(&["digest", s(&small), "--no-questions"]);
    let b = peak_kib(&["digest", s(&large), "--no-questions"]);
    assert!(b < a + 8 * 1024, "{a} KiB for 3,200 reads, {b} KiB for 960,000");
}

#[test]
fn digest_takes_the_metrics_options_and_refuses_those_a_file_cannot_answer() {
    // an strace: the section is `aeiou-trace metrics` of it under the same options
    for (name, opts) in [("metrics-05125926", vec!["--instance-root", "401", "--instance-root", "402"]), ("metrics-2604699b", vec!["--chain-gap-us", "50000"])] {
        let mut args: Vec<String> = vec!["digest".into(), s(&fixture(&format!("{name}.in"))).to_string(), "--root".into(), "/d".into(), "--no-questions".into()];
        args.extend(opts.iter().map(|o| o.to_string()));
        let o = tool(&args.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(o.status.code(), Some(0), "{name}: {}", text(&o).1);
        let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(doc["metrics"], golden(name)["metrics"], "{name}");
    }
    let file = fixture("metrics_file-070d3851.in");
    let o = tool(&["digest", s(&file), "--no-questions", "--metrics-block", "4096"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["metrics"]["block"], 4096);
    // the process tree and the rounds' ends are an strace's; a file or a log carries neither
    for (input, root) in [(file.clone(), None), (fixture("objectlog-2e5ae1d9.in"), Some(golden("objectlog-2e5ae1d9")["args"]["root"].as_str().unwrap().to_string()))] {
        for opt in [["--instance-root", "7"], ["--chain-gap-us", "10"]] {
            let mut args = vec!["digest", s(&input), "--no-questions", opt[0], opt[1]];
            if let Some(r) = &root {
                args.extend(["--root", r.as_str()]);
            }
            let o = tool(&args);
            assert_eq!(o.status.code(), Some(2), "{opt:?} {input:?}");
            let (_, err) = text(&o);
            assert!(err.starts_with(&format!("aeiou-trace digest: {}: only an strace", opt[0])), "{err}");
        }
    }
    let (_, err) = text(&tool(&["digest", s(&file), "--metrics-block", "0"]));
    assert!(err.starts_with("aeiou-trace digest: --metrics-block must be at least 1"), "{err}");
}

/// What frees or moves space is exported as the call it was (`DESIGN_REVIEW.md` §3.92): a
/// `truncate` by path with its length, a `fallocate` with its mode by name, and a mode with a
/// bit no flag is left out and noted, never written as another.
#[test]
fn export_keeps_truncates_and_fallocate_modes() {
    let d = tmp("space");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000100 write(3</d/f>, "x"..., 65536) = 65536 <0.000010>"#,
            r#"100 1700000000.000200 fallocate(3</d/f>, FALLOC_FL_KEEP_SIZE|FALLOC_FL_PUNCH_HOLE, 0, 61440) = 0 <0.000010>"#,
            r#"100 1700000000.000300 fallocate(3</d/f>, 0, 65536, 4096) = 0 <0.000010>"#,
            r#"100 1700000000.000400 fallocate(3</d/f>, FALLOC_FL_COLLAPSE_RANGE, 0, 4096) = 0 <0.000010>"#,
            r#"100 1700000000.000500 fallocate(3</d/f>, 0x100 /* FALLOC_FL_??? */, 0, 4096) = -1 EOPNOTSUPP (Operation not supported) <0.000010>"#,
            r#"100 1700000000.000600 close(3</d/f>) = 0 <0.000010>"#,
            r#"100 1700000000.000700 truncate("/d/f", 100) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<&str> = lines[1..].iter().map(|l| l["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["open", "write", "fallocate", "fallocate", "fallocate", "close", "truncate"]);
    assert_eq!(lines[3]["mode"], serde_json::json!(["KEEP_SIZE", "PUNCH_HOLE"]));
    assert_eq!(lines[4].get("mode"), None, "mode 0 is written as no mode");
    assert_eq!(lines[5]["mode"], serde_json::json!(["COLLAPSE_RANGE"]));
    assert_eq!((&lines[7]["path"], &lines[7]["len"]), (&serde_json::json!("f"), &serde_json::json!(100)));
    let notes = &lines[0]["notes"];
    assert_eq!(notes["not_exported:fallocate:mode 0x100 /* FALLOC_FL_??? */"], 1, "{notes}");
    assert!(notes.get("not_exported:truncate").is_none(), "{notes}");
}

/// An `access`, `faccessat`, or `faccessat2` is exported as an `access` with its mode by name
/// (contract 0.42, `IO500_REGISTER.md` G10): IOR's `access(F_OK)` before its create, pfind's
/// `faccessat2` of a start ending in `/`, the root itself among them, as a `stat` of it is.
#[test]
fn export_keeps_accesses_with_their_modes() {
    let d = tmp("access");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 access("/d/f", F_OK) = -1 ENOENT (No such file or directory) <0.000010>"#,
            r#"100 1700000000.000100 openat(AT_FDCWD</d>, "/d/f", O_WRONLY|O_CREAT, 0644) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000200 close(3</d/f>) = 0 <0.000010>"#,
            r#"100 1700000000.000300 faccessat(AT_FDCWD</d>, "f", R_OK|W_OK) = 0 <0.000010>"#,
            r#"100 1700000000.000400 faccessat2(AT_FDCWD</d>, "/d/", F_OK, AT_EACCESS) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<&str> = lines[1..].iter().map(|l| l["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["access", "open", "close", "access", "access"], "{}", lines[0]);
    assert_eq!((&lines[1]["path"], &lines[1]["mode"], &lines[1]["ret"]), (&serde_json::json!("f"), &serde_json::json!(["F_OK"]), &serde_json::json!("ENOENT")));
    assert_eq!(lines[4]["mode"], serde_json::json!(["R_OK", "W_OK"]));
    assert_eq!(lines[5]["path"], serde_json::json!("."));
}

/// Calls on a descriptor of a file unlinked while open are exported (`FS_API_SWEEP.md` S-5):
/// strace 6.8 prints its path as `3</d/f>(deleted)`, `(deleted)` after the brackets.
#[test]
fn export_keeps_calls_on_an_unlinked_file() {
    let d = tmp("deleted");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR|O_CREAT|O_EXCL, 0600) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000100 unlink("/d/f") = 0 <0.000010>"#,
            r#"100 1700000000.000200 write(3</d/f>(deleted), "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000300 pread64(3</d/f>(deleted), "x"..., 4096, 0) = 4096 <0.000010>"#,
            r#"100 1700000000.000400 close(3</d/f>(deleted)) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<&str> = lines[1..].iter().map(|l| l["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["open", "unlink", "write", "read", "close"]);
    assert!(lines[0].get("missing_opens").is_none(), "{}", lines[0]);
    assert!(lines[0]["notes"].get("opens_synthesized").is_none(), "{}", lines[0]);
}

/// Every AIO request is read as strace prints it (`FS_API_SWEEP.md` S-6): a sync or a NOOP
/// ends at its descriptor and never runs into the next request, a vectored request moves its
/// iovec's bytes, `aio_rw_flags` before the opcode is no obstacle, and a submit that took only
/// the first `ret` requests issued only those.
#[test]
fn export_reads_every_aio_request_as_strace_prints_it() {
    let d = tmp("aio");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000100 io_setup(16, [0x7f0000000000]) = 0 <0.000010>"#,
            r#"100 1700000000.000200 io_submit(0x7f0000000000, 4, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_FSYNC, aio_fildes=3</d/f>}, {aio_data=0x2, aio_lio_opcode=IOCB_CMD_PWRITEV, aio_fildes=3</d/f>, aio_buf=[{iov_base="xx"..., iov_len=4096}, {iov_base="xx"..., iov_len=4096}], aio_offset=0}, {aio_data=0x3, aio_rw_flags=RWF_DSYNC, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</d/f>, aio_buf="xx"..., aio_nbytes=4096, aio_offset=8192}, {aio_data=0x4, aio_lio_opcode=IOCB_CMD_PREADV, aio_fildes=3</d/f>, aio_buf=[{iov_base=0x1, iov_len=512}], aio_offset=0}]) = 4 <0.000010>"#,
            r#"100 1700000000.000300 io_getevents(0x7f0000000000, 4, 16, [{data=0x1, obj=0x1, res=0, res2=0}, {data=0x2, obj=0x2, res=8192, res2=0}, {data=0x3, obj=0x3, res=4096, res2=0}, {data=0x4, obj=0x4, res=512, res2=0}], NULL) = 4 <0.000010>"#,
            r#"100 1700000000.000400 io_submit(0x7f0000000000, 2, [{aio_data=0x5, aio_lio_opcode=IOCB_CMD_NOOP, aio_fildes=3</d/f>}, {aio_data=0x6, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/f>, aio_buf=0x1, aio_nbytes=4096, aio_offset=0}]) = -1 EINVAL (Invalid argument) <0.000010>"#,
            r#"100 1700000000.000500 io_submit(0x7f0000000000, 2, [{aio_data=0x7, aio_lio_opcode=IOCB_CMD_FDSYNC, aio_fildes=3</d/f>}, {aio_data=0x8, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/f>, aio_buf=0x1, aio_nbytes=4096, aio_offset=0}]) = 1 <0.000010>"#,
            r#"100 1700000000.000600 close(3</d/f>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<&str> = lines[1..].iter().map(|l| l["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["open", "submit", "close"], "{lines:?}");
    let members: Vec<(&str, i64, i64)> = lines[2]["ops"].as_array().unwrap().iter().map(|m| (m["op"].as_str().unwrap(), m["offset"].as_i64().unwrap(), m["len"].as_i64().unwrap())).collect();
    assert_eq!(members, [("write", 0, 8192), ("write", 8192, 4096), ("read", 0, 512)]);
    assert!(lines[0].get("missing_opens").is_none(), "{}", lines[0]);
}

/// `openat2` is read from its `open_how` struct and `creat` keeps its mode (`FS_API_SWEEP.md`
/// S-7, S-8), as strace 6.8 prints them; a `resolve` other than 0 is left out and noted.
#[test]
fn export_reads_openat2_and_creat() {
    let d = tmp("openat2");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat2(AT_FDCWD</d>, "a", {flags=O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, mode=0640, resolve=RESOLVE_NO_SYMLINKS|RESOLVE_BENEATH}, 24) = 3</d/a> <0.000010>"#,
            r#"100 1700000000.000100 write(3</d/a>, "x", 1) = 1 <0.000010>"#,
            r#"100 1700000000.000200 close(3</d/a>) = 0 <0.000010>"#,
            r#"100 1700000000.000300 openat2(AT_FDCWD</d>, "a", {flags=O_RDONLY, resolve=0}, 24) = 3</d/a> <0.000010>"#,
            r#"100 1700000000.000400 close(3</d/a>) = 0 <0.000010>"#,
            r#"100 1700000000.000500 openat2(AT_FDCWD</d>, "nope", {flags=O_RDONLY, resolve=0}, 24) = -1 ENOENT (No such file or directory) <0.000010>"#,
            r#"100 1700000000.000600 creat("/d/b", 0600) = 3</d/b> <0.000010>"#,
            r#"100 1700000000.000700 write(3</d/b>, "y", 1) = 1 <0.000010>"#,
            r#"100 1700000000.000800 close(3</d/b>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let opens: Vec<(&Value, &Value, Option<&Value>)> = lines[1..].iter().filter(|l| l["op"] == "open").map(|l| (&l["path"], &l["flags"], l.get("mode"))).collect();
    use serde_json::json as j;
    assert_eq!(
        opens,
        [
            (&j!("a"), &j!(["WRONLY", "CREAT", "TRUNC", "CLOEXEC"]), Some(&j!(0o640))),
            (&j!("a"), &j!(["RDONLY"]), None),
            (&j!("nope"), &j!(["RDONLY"]), None),
            (&j!("b"), &j!(["WRONLY", "CREAT", "TRUNC"]), Some(&j!(0o600))),
        ]
    );
    assert_eq!(lines[0]["notes"]["not_exported:openat2:resolve RESOLVE_NO_SYMLINKS|RESOLVE_BENEATH"], 1, "{}", lines[0]);
}

/// A `pwritev2` with `RWF_APPEND` writes at the end of the file whatever its offset
/// (`FS_API_SWEEP.md` S-9), and an append moves the position only when the call names no
/// offset (`pwritev2` at -1, `write`): a `pwrite` on an `O_APPEND` file leaves it where it was.
#[test]
fn export_places_appends_at_the_end_and_moves_the_position_as_the_kernel_does() {
    let d = tmp("rwf_append");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000100 write(3</d/f>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000200 pwritev2(3</d/f>, [{iov_base="x"..., iov_len=4096}], 1, 0, RWF_APPEND) = 4096 <0.000010>"#,
            r#"100 1700000000.000300 read(3</d/f>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000400 pwritev2(3</d/f>, [{iov_base="x"..., iov_len=4096}], 1, -1, RWF_DSYNC|RWF_APPEND) = 4096 <0.000010>"#,
            r#"100 1700000000.000500 read(3</d/f>, "", 4096) = 0 <0.000010>"#,
            r#"100 1700000000.000600 close(3</d/f>) = 0 <0.000010>"#,
            r#"100 1700000000.000700 openat(AT_FDCWD</d>, "/d/g", O_RDWR|O_CREAT|O_TRUNC|O_APPEND, 0644) = 3</d/g> <0.000010>"#,
            r#"100 1700000000.000800 write(3</d/g>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000900 lseek(3</d/g>, 0, SEEK_SET) = 0 <0.000010>"#,
            r#"100 1700000000.001000 pwrite64(3</d/g>, "x"..., 4096, 0) = 4096 <0.000010>"#,
            r#"100 1700000000.001100 read(3</d/g>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.001200 close(3</d/g>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let data: Vec<(&str, i64)> = lines[1..].iter().filter(|l| l["op"] == "read" || l["op"] == "write").map(|l| (l["op"].as_str().unwrap(), l["offset"].as_i64().unwrap_or(-1))).collect();
    assert_eq!(data, [("write", 0), ("write", 4096), ("read", 4096), ("write", 8192), ("read", 12288), ("write", 0), ("write", 4096), ("read", 0)], "{lines:?}");
}

/// A call no op covers is noted by name when it names a path or a descriptor under the root
/// (`FS_API_SWEEP.md` S-1 to S-3), as the man page promises, whether or not strace split it:
/// a copy, a `sendfile` out of a file, the metadata reads and writes, a lock; an `fcntl` by
/// its command (`F_SETFL` with the flags it set), none for those that change nothing on the
/// file; and an `io_uring_setup`, whose ring's I/O no strace shows. Calls elsewhere are not.
#[test]
fn export_notes_by_name_every_call_on_the_root_it_does_not_count() {
    let d = tmp("by_name");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000010 openat(AT_FDCWD</d>, "/d/g", O_WRONLY|O_CREAT, 0644) = 4</d/g> <0.000010>"#,
            r#"100 1700000000.000020 access("/d/f", R_OK) = 0 <0.000010>"#,
            r#"100 1700000000.000030 faccessat2(AT_FDCWD</d>, "f", W_OK, AT_EACCESS) = 0 <0.000010>"#,
            r#"100 1700000000.000040 readlink("/d/l", "f", 4095) = 1 <0.000010>"#,
            r#"100 1700000000.000050 statfs("/d", {f_type=NFS_SUPER_MAGIC, f_bsize=1048576}) = 0 <0.000010>"#,
            r#"100 1700000000.000060 getxattr("/d/f", "user.x", NULL, 0) = -1 ENODATA (No data available) <0.000010>"#,
            r#"100 1700000000.000070 copy_file_range(3</d/f>, NULL, 4</d/g>, NULL, 4096, 0) = 4096 <0.000010>"#,
            r#"100 1700000000.000080 sendfile(5<socket:[77]>, 3</d/f>, NULL, 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000090 fcntl(3</d/f>, F_SETFL, O_RDWR|O_DIRECT) = 0 <0.000010>"#,
            r#"100 1700000000.000100 fcntl(3</d/f>, F_SETLKW, {l_type=F_WRLCK, l_whence=SEEK_SET, l_start=0, l_len=0}) = 0 <0.000010>"#,
            r#"100 1700000000.000110 fcntl(3</d/f>, F_GETFL) = 0x4002 (flags O_RDWR|O_DIRECT) <0.000010>"#,
            r#"100 1700000000.000120 fcntl(3</d/f>, F_SETFD, FD_CLOEXEC) = 0 <0.000010>"#,
            r#"100 1700000000.000130 flock(3</d/f>, LOCK_EX <unfinished ...>"#,
            r#"101 1700000000.000140 access("/etc/passwd", R_OK) = 0 <0.000010>"#,
            r#"100 1700000000.000150 <... flock resumed>) = 0 <0.000020>"#,
            r#"100 1700000000.000160 futex(0x7f0000000000, FUTEX_WAKE_PRIVATE, 1) = 0 <0.000010>"#,
            r#"100 1700000000.000170 sendto(5<socket:[77]>, "/d/f", 4, 0, NULL, 0) = 4 <0.000010>"#,
            r#"100 1700000000.000180 io_uring_setup(8, {flags=0, sq_thread_cpu=0, sq_thread_idle=0}) = 6<anon_inode:[io_uring]> <0.000010>"#,
            r#"100 1700000000.000190 close(4</d/g>) = 0 <0.000010>"#,
            r#"100 1700000000.000200 close(3</d/f>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let header: Value = serde_json::from_str(std::fs::read_to_string(&out).unwrap().lines().next().unwrap()).unwrap();
    let notes: Vec<(&str, i64)> = header["notes"].as_object().unwrap().iter().filter(|(k, _)| k.starts_with("not_counted:")).map(|(k, v)| (k.as_str(), v.as_i64().unwrap())).collect();
    assert_eq!(
        notes,
        [
            ("not_counted:copy_file_range", 1),
            ("not_counted:fcntl:F_SETFL O_RDWR|O_DIRECT", 1),
            ("not_counted:fcntl:F_SETLKW", 1),
            ("not_counted:flock", 1),
            ("not_counted:getxattr", 1),
            ("not_counted:io_uring_setup", 1),
            ("not_counted:readlink", 1),
            ("not_counted:sendfile", 1),
            ("not_counted:statfs", 1),
        ],
        "{header}"
    );
    // an `access` and a `faccessat2` on the root are the `access` op since contract 0.42, not noted
    let ops: Vec<String> = std::fs::read_to_string(&out).unwrap().lines().skip(1).map(|l| serde_json::from_str::<Value>(l).unwrap()["op"].as_str().unwrap().to_string()).collect();
    assert_eq!(ops.iter().filter(|o| *o == "access").count(), 2, "{ops:?}");
    // the metrics carry the same notes
    let o = tool(&["metrics", s(&trace), "--root", "/d"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let m: Value = serde_json::from_str(&text(&o).0).unwrap();
    assert_eq!(m["notes"]["not_counted:sendfile"], 1, "{m}");
}

/// The calls on a mapping name only its address: one inside a range an `mmap` of a file under
/// the root returned is noted by name (`FS_API_SWEEP.md` S-4), followed through `mremap` and
/// forgotten at `munmap`; one on any other mapping is not; and a `sync()`, which writes back
/// every filesystem's dirty pages, the root's among them, is noted wherever it is.
#[test]
fn export_notes_the_calls_on_a_mapping_of_the_root_and_sync() {
    let d = tmp("mapping");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDWR) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000010 mmap(NULL, 8192, PROT_READ|PROT_WRITE, MAP_SHARED, 3</d/f>, 0) = 0x7f0000000000 <0.000010>"#,
            r#"100 1700000000.000020 mmap(NULL, 4096, PROT_READ, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0) = 0x7f1000000000 <0.000010>"#,
            r#"100 1700000000.000030 msync(0x7f0000001000, 4096, MS_SYNC) = 0 <0.000010>"#,
            r#"100 1700000000.000040 madvise(0x7f0000000000, 8192, MADV_WILLNEED) = 0 <0.000010>"#,
            r#"100 1700000000.000050 mlock(0x7f0000000000, 4096) = 0 <0.000010>"#,
            r#"100 1700000000.000060 msync(0x7f1000000000, 4096, MS_SYNC) = 0 <0.000010>"#,
            r#"100 1700000000.000070 mremap(0x7f0000000000, 8192, 16384, MREMAP_MAYMOVE) = 0x7f2000000000 <0.000010>"#,
            r#"100 1700000000.000080 msync(0x7f0000000000, 4096, MS_SYNC) = 0 <0.000010>"#,
            r#"100 1700000000.000090 msync(0x7f2000003000, 4096, MS_ASYNC) = 0 <0.000010>"#,
            r#"100 1700000000.000100 munmap(0x7f2000000000, 16384) = 0 <0.000010>"#,
            r#"100 1700000000.000110 msync(0x7f2000000000, 4096, MS_SYNC) = -1 ENOMEM (Cannot allocate memory) <0.000010>"#,
            r#"100 1700000000.000120 sync() = 0 <0.000010>"#,
            r#"100 1700000000.000130 close(3</d/f>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let header: Value = serde_json::from_str(std::fs::read_to_string(&out).unwrap().lines().next().unwrap()).unwrap();
    let notes: Vec<(&str, i64)> = header["notes"].as_object().unwrap().iter().filter(|(k, _)| k.starts_with("not_counted:")).map(|(k, v)| (k.as_str(), v.as_i64().unwrap())).collect();
    assert_eq!(
        notes,
        [("not_counted:madvise", 1), ("not_counted:mlock", 1), ("not_counted:mremap", 1), ("not_counted:msync", 2), ("not_counted:munmap", 1), ("not_counted:sync", 1)],
        "{header}"
    );
    let o = tool(&["metrics", s(&trace), "--root", "/d"]);
    let m: Value = serde_json::from_str(&text(&o).0).unwrap();
    assert_eq!(m["notes"]["not_counted:msync"], 2, "{m}");
}

/// An `O_PATH` or `O_TMPFILE` open is left out of the export and noted, never written as an open
/// of the file or of the directory (`FS_API_SWEEP.md` S-10), and the calls on its descriptor
/// are noted as calls on an open not exported; an open's flag the trace file has no name for is
/// noted by name.
#[test]
fn export_leaves_out_o_path_and_o_tmpfile_opens_and_names_dropped_flags() {
    let d = tmp("o_path");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d", O_RDWR|O_TMPFILE, 0600) = 3</d/#1185826>(deleted) <0.000010>"#,
            r#"100 1700000000.000100 write(3</d/#1185826>(deleted), "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000200 close(3</d/#1185826>(deleted)) = 0 <0.000010>"#,
            r#"100 1700000000.000300 openat(AT_FDCWD</d>, "/d/f", O_PATH|O_CLOEXEC) = 4</d/f> <0.000010>"#,
            r#"100 1700000000.000400 fstat(4</d/f>, {st_mode=S_IFREG|0644, st_size=0, ...}) = 0 <0.000010>"#,
            r#"100 1700000000.000500 close(4</d/f>) = 0 <0.000010>"#,
            r#"100 1700000000.000600 openat(AT_FDCWD</d>, "/d/g", O_RDONLY|O_NONBLOCK|O_NOCTTY) = 5</d/g> <0.000010>"#,
            r#"100 1700000000.000700 close(5</d/g>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<(&str, &Value)> = lines[1..].iter().map(|l| (l["op"].as_str().unwrap(), &l["path"])).collect();
    assert_eq!(ops, [("open", &serde_json::json!("g")), ("close", &Value::Null)]);
    let notes = &lines[0]["notes"];
    for (k, n) in [
        ("not_exported:open:O_TMPFILE", 1),
        ("not_exported:open:O_PATH", 1),
        ("not_exported:write:its open not exported", 1),
        ("not_exported:fstat:its open not exported", 1),
        ("not_exported:close:its open not exported", 2),
        ("open_flags_dropped:O_NONBLOCK", 1),
        ("open_flags_dropped:O_NOCTTY", 1),
    ] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
    assert!(notes.get("open_flags_dropped").is_none(), "{notes}");
    assert!(lines[0].get("missing_opens").is_none(), "{}", lines[0]);
}

/// Calls the trace file cannot say yet are noted and left out, never exported as another call
/// or as a word the runner refuses (`FS_API_SWEEP.md` S-27, S-28, S-25): an `lseek` to
/// `SEEK_DATA` or `SEEK_HOLE` (the open's later reads and writes then carry their offsets), a
/// `renameat2` with a flag but `RENAME_NOREPLACE`, and that too where it was refused for what is
/// there (RC7: done, it is a rename, `mv`'s), and a rename into the root from outside it.
#[test]
fn export_notes_and_leaves_out_what_the_trace_file_cannot_say() {
    let d = tmp("cannot-say");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 openat(AT_FDCWD</d>, "/d/f", O_RDONLY) = 3</d/f> <0.000010>"#,
            r#"100 1700000000.000100 lseek(3</d/f>, 4096, SEEK_DATA) = 8192 <0.000010>"#,
            r#"100 1700000000.000200 read(3</d/f>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000300 lseek(3</d/f>, 12288, SEEK_HOLE) = 16384 <0.000010>"#,
            r#"100 1700000000.000400 close(3</d/f>) = 0 <0.000010>"#,
            r#"100 1700000000.000500 renameat2(AT_FDCWD</d>, "/d/a", AT_FDCWD</d>, "/d/b", RENAME_EXCHANGE) = 0 <0.000010>"#,
            r#"100 1700000000.000600 renameat2(AT_FDCWD</d>, "/d/c", AT_FDCWD</d>, "/d/e", RENAME_NOREPLACE) = 0 <0.000010>"#,
            r#"100 1700000000.000700 renameat2(AT_FDCWD</d>, "/d/g", AT_FDCWD</d>, "/d/h", 0) = 0 <0.000010>"#,
            r#"100 1700000000.000800 rename("/tmp/x", "/d/y") = 0 <0.000010>"#,
            r#"100 1700000000.000900 renameat2(AT_FDCWD</d>, "/d/i", AT_FDCWD</d>, "/d/j", RENAME_NOREPLACE) = -1 EEXIST (File exists) <0.000010>"#,
            r#"100 1700000000.001000 renameat2(AT_FDCWD</d>, "/d/k", AT_FDCWD</d>, "/d/l", RENAME_NOREPLACE) = -1 ENOENT (No such file or directory) <0.000010>"#,
            r#"100 1700000000.001100 openat(AT_FDCWD</d>, "/d/j", O_WRONLY|O_CREAT, 0644) = 3</d/j> <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<(&str, &Value)> = lines[1..].iter().map(|l| (l["op"].as_str().unwrap(), &l["offset"])).collect();
    assert_eq!(ops, [("open", &Value::Null), ("read", &json!(8192)), ("close", &Value::Null), ("rename", &Value::Null), ("rename", &Value::Null), ("rename", &Value::Null), ("open", &Value::Null)], "{lines:#?}");
    let renames: Vec<_> = lines[4..7].iter().map(|l| (l["path"].as_str().unwrap(), l["to"].as_str().unwrap(), l["ret"].as_str())).collect();
    assert_eq!(renames, [("c", "e", None), ("g", "h", None), ("k", "l", Some("ENOENT"))]);
    // `j` was there, which the refusal showed
    assert_eq!((&lines[0]["creates"], &lines[0]["moved_to"]), (&json!([]), &json!(["e", "h"])));
    let notes = &lines[0]["notes"];
    for (k, n) in [
        ("not_exported:lseek:SEEK_DATA", 1),
        ("not_exported:lseek:SEEK_HOLE", 1),
        ("not_exported:renameat2:RENAME_EXCHANGE", 1),
        ("not_exported:renameat2:RENAME_NOREPLACE refused", 1),
        ("not_exported:rename:source outside the root", 1),
        ("calls_not_exported", 5),
    ] {
        assert_eq!(notes[k], n, "{k}: {notes}");
    }
}

/// The digest records per template what its calls did to the space its files hold
/// (`DESIGN_REVIEW.md` §3.92): truncating opens, of a path the trace wrote before and of one it
/// had not seen, truncates by path and descriptor, those to 0, `fallocate` by mode, and the
/// ranges freed; a template that did none of it has no `space`.
#[test]
fn digest_records_what_freed_or_moved_space() {
    let d = tmp("digest-space");
    let trace = d.join("t.strace");
    let mut lines = vec![];
    let mut t = 1700000000.0f64;
    let mut call = |l: &str| {
        lines.push(format!("100 {t:.6} {l} <0.000010>"));
        t += 0.001;
    };
    for _ in 0..2 {
        call(r#"openat(AT_FDCWD</d>, "/d/ck/a0.bin", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/ck/a0.bin>"#);
        call(r#"write(3</d/ck/a0.bin>, "x"..., 65536) = 65536"#);
        call(r#"close(3</d/ck/a0.bin>) = 0"#);
    }
    call(r#"openat(AT_FDCWD</d>, "/d/ck/a1.bin", O_RDWR|O_TRUNC) = 3</d/ck/a1.bin>"#);
    call(r#"fallocate(3</d/ck/a1.bin>, FALLOC_FL_KEEP_SIZE|FALLOC_FL_PUNCH_HOLE, 0, 8192) = 0"#);
    call(r#"fallocate(3</d/ck/a1.bin>, 0, 0, 4096) = 0"#);
    call(r#"ftruncate(3</d/ck/a1.bin>, 0) = 0"#);
    call(r#"close(3</d/ck/a1.bin>) = 0"#);
    call(r#"truncate("/d/ck/a0.bin", 100) = 0"#);
    call(r#"rename("/d/ck/a0.bin", "/d/ck/a2.bin") = 0"#);
    call(r#"truncate("/d/ck/a2.bin", 0) = 0"#);
    call(r#"openat(AT_FDCWD</d>, "/d/in/x.dat", O_RDONLY) = 3</d/in/x.dat>"#);
    call(r#"read(3</d/in/x.dat>, "x"..., 10) = 10"#);
    call(r#"close(3</d/in/x.dat>) = 0"#);
    std::fs::write(&trace, lines.join("\n") + "\n").unwrap();
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let ts = doc["templates"].as_array().unwrap();
    let by = |name: &str| ts.iter().find(|t| t["template"].as_str().unwrap().starts_with(name)).unwrap_or_else(|| panic!("{name}: {ts:?}"));
    assert_eq!(
        by("ck/")["space"],
        // a size is known once a truncate set it: a0's first open and a1's are of unknown size;
        // a0's second discards its 64 KiB, a1's ftruncate the 4 KiB allocated, the truncate of
        // a0 to 100 what the second open's write left, and of a2, a0 renamed, its 100 bytes
        serde_json::json!({"truncating_opens": 3, "truncating_opens_of_written": 1, "truncating_opens_of_unseen": 2, "truncate": 2, "ftruncate": 1, "to_zero": 2,
                           "fallocate": {"KEEP_SIZE|PUNCH_HOLE": 1, "allocate": 1}, "freed_ranges_bytes": 8192,
                           "truncated_bytes": 65536 + 4096 + 65436 + 100, "truncates_of_unknown_size": 2})
    );
    assert!(by("in/").get("space").is_none());
    let (out, _) = text(&tool(&["digest", s(&trace), "--root", "/d", "--no-questions", "--text"]));
    assert!(out.contains("       space: 3 truncating opens (1 of a path written before, 2 of one not seen before); truncate 2; ftruncate 1; 2 to length 0; fallocate KEEP_SIZE|PUNCH_HOLE 1; fallocate allocate 1; ranges freed 8.0 KiB; truncates discarded 132.0 KiB, 2 of a size the trace does not show\n"), "{out}");
}

/// A rename moves what the digest knows of every file it moves (`FS_API_SWEEP.md` S-26): a
/// directory's rename moves its files' sizes, so a truncate of one under its new name knows
/// what it discarded; and a rename over a file the trace wrote removes that file, a deletion
/// the retention of its saves counts.
#[test]
fn digest_renames_move_a_directory_s_files_and_replace_their_target() {
    let d = tmp("digest-rename");
    let trace = d.join("t.strace");
    let mut lines = vec![];
    let mut t = 1700000000.0f64;
    let mut call = |l: &str, gap: f64| {
        t += gap;
        lines.push(format!("100 {t:.6} {l} <0.000010>"));
    };
    call(r#"openat(AT_FDCWD</d>, "/d/x/a.bin", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/x/a.bin>"#, 0.001);
    call(r#"write(3</d/x/a.bin>, "x"..., 4096) = 4096"#, 0.001);
    call(r#"close(3</d/x/a.bin>) = 0"#, 0.001);
    call(r#"rename("/d/x", "/d/y") = 0"#, 0.001);
    call(r#"truncate("/d/y/a.bin", 0) = 0"#, 0.001);
    // saves of a ring of two slots, each written whole a minute apart, the third written aside
    // and renamed over the first
    for (i, f) in ["ck/0.bin", "ck/1.bin", "ck/new"].iter().enumerate() {
        call(&format!(r#"openat(AT_FDCWD</d>, "/d/{f}", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/{f}>"#), 60.0);
        for _ in 0..4 {
            call(&format!(r#"write(3</d/{f}>, "x"..., 1048576) = 1048576"#), 0.01);
        }
        call(&format!(r#"close(3</d/{f}>) = 0"#), 0.01);
        let _ = i;
    }
    call(r#"rename("/d/ck/new", "/d/ck/0.bin") = 0"#, 0.01);
    std::fs::write(&trace, lines.join("\n") + "\n").unwrap();
    let o = tool(&["digest", s(&trace), "--root", "/d", "--no-questions"]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    let ts = doc["templates"].as_array().unwrap();
    let by = |name: &str| ts.iter().find(|t| t["template"].as_str().unwrap().starts_with(name)).unwrap_or_else(|| panic!("{name}: {ts:?}"));
    assert_eq!(by("y/")["space"]["truncated_bytes"], 4096, "{}", by("y/"));
    assert_eq!(by("y/")["space"]["truncates_of_unknown_size"], 0, "{}", by("y/"));
    let sites = doc["sites"].as_array().unwrap();
    let ck = sites.iter().find(|s| s["kind"] == "bulk_write").unwrap_or_else(|| panic!("{sites:#?}"));
    assert_eq!(ck["retention"]["deleted"], 1, "{ck:#}");
}

/// A descriptor whose open the trace does not show (held from before `strace` began: attached
/// with `-p`, inherited, received over a socket; here a fork's parent closing its own descriptor 3,
/// not the one its child opened, since a fork copies the table) gets an open synthesized at
/// its first use, marked `synthesized`, its flags its use, so its calls are replayed and not
/// lost; the header lists each such open (`missing_opens`), and the command warns, loudly,
/// that the trace is incomplete and how, and goes on.
#[test]
fn export_synthesizes_the_open_a_trace_is_missing_and_warns() {
    let d = tmp("no-open");
    let trace = d.join("t.strace");
    std::fs::write(
        &trace,
        [
            r#"100 1700000000.000000 read(5</d/held>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000100 lseek(5</d/held>, 0, SEEK_SET) = 0 <0.000010>"#,
            r#"100 1700000000.000200 fstat(5</d/held>, {st_mode=S_IFREG|0644, st_size=8192, ...}) = 0 <0.000010>"#,
            r#"100 1700000000.000300 write(5</d/held>, "x"..., 10) = 10 <0.000010>"#,
            r#"100 1700000000.000400 close(5</d/held>) = 0 <0.000010>"#,
            r#"100 1700000000.000500 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|CLONE_CHILD_SETTID|SIGCHLD, child_tidptr=0x7f) = 101 <0.000050>"#,
            r#"101 1700000000.000600 openat(AT_FDCWD</d>, "/d/x", O_RDONLY) = 3</d/x> <0.000010>"#,
            r#"101 1700000000.000700 read(3</d/x>, "x"..., 4096) = 4096 <0.000010>"#,
            r#"100 1700000000.000800 close(3</d/x>) = 0 <0.000010>"#,
            "",
        ]
        .join("\n"),
    )
    .unwrap();
    let out = d.join("t.jsonl");
    let o = tool(&["export", s(&trace), "--root", "/d", "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<(i64, &str, i64)> = lines[1..].iter().map(|l| (l["lane"].as_i64().unwrap(), l["op"].as_str().unwrap(), l["fd"].as_i64().unwrap_or(-1))).collect();
    // the held descriptor's open, then its calls; the child's own open; the parent's descriptor 3
    // its own open, never the child's
    assert_eq!(ops, [(0, "open", 0), (0, "read", 0), (0, "lseek", 0), (0, "fstat", 0), (0, "write", 0), (0, "close", 0), (1, "open", 1), (1, "read", 1), (0, "open", 2), (0, "close", 2)]);
    assert_eq!((&lines[1]["flags"], &lines[1]["synthesized"]), (&serde_json::json!(["RDWR"]), &serde_json::json!(true)), "read and written");
    assert_eq!(&lines[9]["flags"], &serde_json::json!(["RDONLY"]));
    assert!(lines[7].get("synthesized").is_none());
    let h = &lines[0];
    assert_eq!(h["missing_opens"], serde_json::json!([{"path": "held", "lane": 0, "first": "read"}, {"path": "x", "lane": 0, "first": "close"}]));
    assert_eq!(h["notes"]["opens_synthesized"], 2, "{h}");
    let (_, err) = text(&o);
    assert!(err.starts_with("aeiou-trace export: WARNING: the trace is incomplete: 2 descriptor(s) were used without the open that made them, held from before strace began"), "{err}");
    assert!(err.contains("  held (first used by read in lane 0)\n  x (first used by close in lane 0)\n"), "{err}");
    assert!(err.contains("trace the command from its start: strace -f --seccomp-bpf ... -o FILE COMMAND"), "{err}");
    // the runner replays it, an open of an existing path; the digest and metrics warn too
    for cmd in [vec!["digest", s(&trace), "--root", "/d", "--no-questions"], vec!["metrics", s(&trace), "--root", "/d"]] {
        let o = tool(&cmd);
        assert_eq!(o.status.code(), Some(0), "{cmd:?}: {}", text(&o).1);
        assert!(text(&o).1.contains(": WARNING: the trace is incomplete: 2 descriptor(s)"), "{cmd:?}: {}", text(&o).1);
    }
}

/// The lines of an export of `trace` under `/d`, its header first, and what the tool said.
fn exported(tag: &str, trace: &[u8], root: &str) -> (Vec<Value>, String) {
    let d = tmp(tag);
    let (t, x) = (d.join("t.txt"), d.join("x.jsonl"));
    std::fs::write(&t, trace).unwrap();
    let o = tool(&["export", s(&t), "--root", root, "-o", s(&x)]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}{err}");
    (std::fs::read_to_string(&x).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect(), out + &err)
}

/// An open lives until the last line that names it: what comes after a first close, through a
/// duplicate or another process's copy, was dropped from the digest (2026-12-30, RC4; a shell's
/// `echo hello > f` had an open and a close and no write), and only from the digest: `metrics`
/// counted it. The same of an strace, of its export, and of a request log's lines.
#[test]
fn a_digest_counts_the_calls_after_a_first_close() {
    let mut t = String::new();
    for i in 0..3 {
        t += &format!(
            "10 {i}.100000 openat(AT_FDCWD</d>, \"f{i}\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</d/f{i}> <0.000010>\n\
             10 {i}.200000 dup2(3</d/f{i}>, 1) = 1</d/f{i}> <0.000010>\n\
             10 {i}.300000 close(3</d/f{i}>) = 0 <0.000010>\n\
             10 {i}.400000 write(1</d/f{i}>, \"\"..., 6) = 6 <0.000010>\n\
             10 {i}.500000 fsync(1</d/f{i}>) = 0 <0.000010>\n"
        );
    }
    let d = tmp("digest-dup");
    let (f, x) = (d.join("t.txt"), d.join("x.jsonl"));
    std::fs::write(&f, &t).unwrap();
    assert!(tool(&["export", s(&f), "--root", "/d", "-o", s(&x)]).status.success());
    for args in [&["digest", s(&f), "--root", "/d", "--no-questions"][..], &["digest", s(&x), "--no-questions"][..]] {
        let o = tool(args);
        let doc: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {:?}", text(&o)));
        let tp = &doc["templates"][0];
        assert_eq!(tp["ops"], json!({"open": 3, "close": 3, "write": 3, "fsync": 3}), "{args:?}");
        assert_eq!(tp["bytes_written"], doc["metrics"]["total"]["bytes_written"], "{args:?}");
        let phase = &doc["lanes"][0]["phases"][0];
        assert_eq!((&phase["motif"], &phase["units"]), (&json!("open close write fsync"), &json!(3)), "{args:?}");
        assert!(doc["notes"].as_object().unwrap().keys().all(|k| !k.contains("unknown_open")), "{}", doc["notes"]);
    }
}

/// A rename over a file the trace had read is not among what the trace creates, nor is a
/// directory it removed and made again (2026-12-30, RC4).
#[test]
fn a_path_the_trace_found_there_is_no_create() {
    let t = r#"10 1.000000 openat(AT_FDCWD</d>, "latest", O_RDONLY) = 3</d/latest> <0.000010>
10 1.100000 openat(AT_FDCWD</d>, "latest.tmp", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4</d/latest.tmp> <0.000010>
10 1.200000 rename("/d/latest.tmp", "/d/latest") = 0 <0.000010>
10 1.300000 rmdir("/d/old") = 0 <0.000010>
10 1.400000 mkdir("/d/old", 0777) = 0 <0.000010>
10 1.500000 mkdir("/d/new", 0777) = 0 <0.000010>
"#;
    let (x, _) = exported("creates", t.as_bytes(), "/d");
    assert_eq!(x[0]["creates"], json!(["latest.tmp", "new"]));
}

fn at_us(i: usize) -> String {
    format!("10 1700000000.{:06}", i * 1000)
}

/// `calls`, each with a thread, a time, and a duration, as strace prints them.
fn strace_of(calls: &[&str]) -> String {
    calls.iter().enumerate().map(|(i, c)| format!("{} {c} <0.000010>\n", at_us(i))).collect()
}

/// A mapping longer than its file (page-rounded, or a reservation) reads no more than the file
/// holds (2026-12-30, RC4): clipped where the trace knows the size, and marked where it does not.
#[test]
fn a_mapping_s_read_ends_at_the_files_end() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD</d>, "in", O_RDONLY) = 3</d/in>"#,
        r#"mmap(NULL, 12288, PROT_READ, MAP_SHARED, 3</d/in>, 0) = 0x7f0000000000"#,
        r#"openat(AT_FDCWD</d>, "out", O_RDWR|O_CREAT|O_TRUNC, 0644) = 4</d/out>"#,
        r#"write(4</d/out>, ""..., 50) = 50"#,
        r#"mmap(NULL, 8192, PROT_READ, MAP_SHARED, 4</d/out>, 0) = 0x7f0000010000"#,
        r#"mmap(NULL, 4096, PROT_READ, MAP_SHARED, 4</d/out>, 4096) = 0x7f0000020000"#,
    ]);
    let (x, _) = exported("mapped", t.as_bytes(), "/d");
    let maps: Vec<_> = x.iter().filter(|l| l["op"] == "read").map(|l| (l["len"].clone(), l["ret"].clone(), l["mapped"].clone())).collect();
    assert_eq!(maps, [(json!(12288), json!(12288), json!(true)), (json!(8192), json!(50), json!(true)), (json!(4096), Value::Null, json!(true))]);
}

/// A key an application may use and no path under the root can be (`../x`, `/x`, one with a NUL): its requests
/// are left out and counted, where one stopped the whole log as an internal error.
#[test]
fn a_key_that_is_no_path_is_left_out_and_counted() {
    let rec = |name: &str, key: &str, q: Value| json!({"version": "1", "time": "2024-01-01T00:00:01Z", "api": {"name": name, "bucket": "b", "object": key, "statusCode": 200, "tx": 5, "rx": 5, "timeToResponseInNS": "5000000"}, "remotehost": "h", "requestQuery": q});
    let log: String = [
        rec("GetObject", "ok", json!({})),
        rec("GetObject", "../x", json!({})),
        rec("PutObject", "a/..", json!({})),
        rec("HeadObject", "/x", json!({})),
        rec("DeleteObject", "a/../b", json!({})),
        rec("ListObjectsV2", "", json!({"prefix": "../p/"})),
        rec("GetObject", "a..b/..c", json!({})),
        rec("GetObject", "a\0b", json!({})),
    ]
    .iter()
    .map(|r| format!("{r}\n"))
    .collect();
    let (x, _) = exported("odd-keys", log.as_bytes(), "b");
    assert_eq!(x[0]["notes"]["requests_key_not_a_path"], json!(6), "{}", x[0]);
    assert_eq!(x.iter().filter(|l| l["op"] == "open").map(|l| l["path"].clone()).collect::<Vec<_>>(), [json!("ok"), json!("a..b/..c")]);
}

/// A `Range` whose end passes the largest offset is open-ended, one whose end is before its
/// start no range at all (RFC 9110 14.1.1), with no `Content-Range` in the log to place either.
#[test]
fn a_range_s_end_past_the_largest_offset_is_open_ended() {
    let rec = |range: &str| json!({"version": "1", "time": "2024-01-01T00:00:01Z", "api": {"name": "GetObject", "bucket": "b", "object": "k", "statusCode": 206, "tx": 100, "timeToResponseInNS": "5000000"}, "remotehost": "h", "requestHeader": {"Range": range}});
    let log: String = ["bytes=7-9223372036854775807", "bytes=7-18446744073709551615", "bytes=0-9223372036854775807", "bytes=10-5", "bytes=18446744073709551615-", "bytes=7-9"].map(|r| format!("{}\n", rec(r))).concat();
    let (x, _) = exported("odd-ranges", log.as_bytes(), "b");
    let got: Vec<_> = x.iter().filter(|l| l["op"] == "read").map(|l| (l["offset"].clone(), l["len"].clone())).collect();
    let n = Value::Null;
    assert_eq!(got, [(json!(7), json!(100)), (json!(7), json!(100)), (json!(0), json!(100)), (n.clone(), json!(100)), (n, json!(100)), (json!(7), json!(3))]);
}

/// No line of a trace may panic the tool: application text between the calls that holds a `) = `
/// before its parenthesis, and `strace -Y`'s process names, which are read past.
#[test]
fn text_that_only_looks_like_a_call_and_strace_y_are_read() {
    let t = format!(
        "loss) = 0.25 (epoch 1)\n10 loss) = 0.25 (/d/x <y>)\nwrite) = 5(3</d/a>)\n\
         10<python3> 1700000000.000001 openat(AT_FDCWD</d>, \"a\", O_RDONLY) = 3</d/a> <0.000010>\n\
         10<Web Content> 1700000000.000101 read(3</d/a>, <unfinished ...>\n\
         11<b> 1700000000.000111 access(\"/d/q\", R_OK) = 0 <0.000010>\n\
         10<Web Content> 1700000000.000121 <... read resumed>\"\"..., 100) = 100 <0.000020>\n\
         [pid 10<x>] 1700000000.000201 close(3</d/a>) = 0 <0.000010>\n"
    );
    let (x, _) = exported("strace-Y", t.as_bytes(), "/d");
    let ops: Vec<_> = x[1..].iter().map(|l| (l["lane"].as_u64().unwrap(), l["op"].as_str().unwrap().to_string())).collect();
    assert_eq!(ops, [(0, "open".into()), (1, "access".into()), (0, "read".into()), (0, "close".into())]);
    for args in [&["metrics"][..], &["digest", "--no-questions"][..]] {
        let d = tmp("strace-Y2");
        std::fs::write(d.join("t"), &t).unwrap();
        let o = tool(&[&args[..1], &[s(&d.join("t")), "--root", "/d"], &args[1..]].concat());
        assert!(o.status.success(), "{:?}", text(&o));
    }
}

/// A trace that went through a tool that writes CRLF line ends reads as it was: every call an
/// `<unfinished ...>` line began was dropped, unsaid.
#[test]
fn crlf_line_ends_lose_no_call() {
    let t = "10 1.000000 openat(AT_FDCWD</d>, \"a\", O_RDONLY) = 3</d/a> <0.000010>\n\
             10 1.100000 read(3</d/a>,  <unfinished ...>\n\
             11 1.200000 access(\"/d/q\", R_OK) = 0 <0.000010>\n\
             10 1.300000 <... read resumed>\"\"..., 100) = 100 <0.200000>\n";
    let (lf, _) = exported("lf", t.as_bytes(), "/d");
    let (crlf, _) = exported("crlf", t.replace('\n', "\r\n").as_bytes(), "/d");
    assert_eq!(lf[1..], crlf[1..]);
    assert_eq!(lf.len(), 4);
}

/// The copies the kernel makes move the positions of the descriptors they are given no offset
/// for: they stay uncounted, and what follows them is placed where it was.
#[test]
fn a_copy_moves_the_positions_it_uses() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD</d>, "src", O_RDONLY) = 3</d/src>"#,
        r#"openat(AT_FDCWD</d>, "dst", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 4</d/dst>"#,
        r#"write(4</d/dst>, ""..., 4096) = 4096"#,
        r#"copy_file_range(3</d/src>, NULL, 4</d/dst>, NULL, 65536, 0) = 65536"#,
        r#"write(4</d/dst>, ""..., 4096) = 4096"#,
        r#"read(3</d/src>, ""..., 4096) = 4096"#,
        r#"copy_file_range(3</d/src>, [0] => [10], 4</d/dst>, [5] => [15], 10, 0) = 10"#,
        r#"sendfile(4</d/dst>, 3</d/src>, NULL, 1000) = 1000"#,
        r#"write(4</d/dst>, ""..., 1) = 1"#,
        r#"read(3</d/src>, ""..., 1) = 1"#,
        r#"sendfile(4</d/dst>, 3</d/src>, [0] => [1000], 1000) = 1000"#,
        r#"write(4</d/dst>, ""..., 1) = 1"#,
        r#"read(3</d/src>, ""..., 1) = 1"#,
        r#"splice(3</d/src>, NULL, 6<pipe:[1]>, NULL, 500, SPLICE_F_MOVE) = 500"#,
        r#"splice(5<pipe:[1]>, NULL, 4</d/dst>, NULL, 500, SPLICE_F_MOVE) = 300"#,
        r#"write(4</d/dst>, ""..., 1) = 1"#,
        r#"read(3</d/src>, ""..., 1) = 1"#,
        r#"copy_file_range(3</d/src>, NULL, 4</d/dst>, NULL, 65536, 0) = -1 EXDEV (Invalid cross-device link)"#,
        r#"read(3</d/src>, ""..., 1) = 1"#,
    ]);
    let (x, _) = exported("copies", t.as_bytes(), "/d");
    // each line's offset, or the position the runner has reached
    let mut pos = [0i64; 2];
    let mut got = Vec::new();
    for l in x.iter().filter(|l| l["op"] == "read" || l["op"] == "write") {
        let fd = l["fd"].as_u64().unwrap() as usize;
        let at = l["offset"].as_i64().unwrap_or(pos[fd]);
        if l["offset"].is_null() {
            pos[fd] = at + l["ret"].as_i64().unwrap();
        }
        got.push((fd, at));
    }
    assert_eq!(got, [(1, 0), (1, 69632), (0, 65536), (1, 74728), (0, 70632), (1, 75729), (0, 70633), (1, 76030), (0, 71134), (0, 71135)]);
    assert_eq!(x[0]["notes"]["not_counted:copy_file_range"], json!(3), "{}", x[0]);
}

/// `fchdir` of a trace without `-y` goes where its descriptor was opened; of one the trace shows
/// no open of, nowhere known, and what follows is left out and said, not placed in the old one.
#[test]
fn fchdir_without_annotations_moves_the_directory() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD, "/d/a", O_RDONLY|O_DIRECTORY) = 3"#,
        r#"chdir("/d/b") = 0"#,
        r#"unlink("t") = 0"#,
        r#"fchdir(3) = 0"#,
        r#"unlink("t") = 0"#,
        r#"fchdir(9) = 0"#,
        r#"unlink("t") = 0"#,
    ]);
    let (x, _) = exported("fchdir", t.as_bytes(), "/d");
    assert_eq!(x.iter().filter(|l| l["op"] == "unlink").map(|l| l["path"].clone()).collect::<Vec<_>>(), [json!("b/t"), json!("a/t")]);
    assert_eq!(x[0]["notes"]["relative_paths_skipped"], json!(1), "{}", x[0]);
}

/// The API's name an SDK adds to every target (`x-id`) names nothing else.
#[test]
fn an_x_id_changes_no_request() {
    let rec = |m: &str, t: &str, status: u32| format!("{}\n", json!({"start": 1.0, "end": 1.5, "pid": 7, "tid": 8, "method": m, "target": t, "request": {"host": "127.0.0.1:9000"}, "status": status, "response": {"content-length": "5"}}));
    let of = |tag: &str, log: String| {
        let (x, _) = exported(tag, log.as_bytes(), "b");
        x
    };
    let head = "{\"aeiou_requests\":1}\n";
    let with = [rec("DELETE", "/b/k?x-id=DeleteObject", 204), rec("GET", "/b?x-id=ListObjects", 200), rec("GET", "/b/k?x-id=GetObject&partNumber=1", 200), rec("DELETE", "/b/k?tagging&x-id=DeleteObjectTagging", 204), rec("DELETE", "/b/k?versionId=3&x-id=DeleteObject", 204)].concat();
    let without = [rec("DELETE", "/b/k", 204), rec("GET", "/b", 200), rec("GET", "/b/k?partNumber=1", 200), rec("DELETE", "/b/k?tagging", 204), rec("DELETE", "/b/k?versionId=3", 204)].concat();
    let (a, b) = (of("x-id", format!("{head}{with}")), of("no-x-id", format!("{head}{without}")));
    assert_eq!(a, b);
    assert_eq!(b[1]["op"], json!("unlink"));
    assert_eq!(b[0]["notes"]["requests_not_exported:DELETE?tagging"], json!(1));
}

/// A file of unknown size cut or grown by `ftruncate` has that size from then on: the appends
/// after it are placed at its end, as after a `truncate` by its path.
#[test]
fn an_ftruncate_makes_an_unknown_size_known() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD</d>, "log", O_WRONLY|O_APPEND) = 3</d/log>"#,
        r#"ftruncate(3</d/log>, 100) = 0"#,
        r#"write(3</d/log>, ""..., 23) = 23"#,
        r#"write(3</d/log>, ""..., 7) = 7"#,
    ]);
    let (x, _) = exported("ftruncate", t.as_bytes(), "/d");
    assert_eq!(x.iter().filter(|l| l["op"] == "write").map(|l| l["offset"].clone()).collect::<Vec<_>>(), [json!(100), json!(123)]);
}

/// A file named like the end of a call is a file.
#[test]
fn a_name_that_holds_a_return_value_keeps_its_open() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD</d>, "a) = 3", O_RDONLY) = 4</d/a) = 3>"#,
        r#"read(4</d/a) = 3>, ""..., 10) = 10"#,
        r#"access("/d/x\") = 0", R_OK) = -1 ENOENT (No such file or directory)"#,
        r#"prctl(PR_CAPBSET_READ, 1<<CAP_CHOWN) = 0"#,
        r#"close(4</d/a) = 3>)                 = 0"#,
    ]);
    let (x, _) = exported("name-ret", t.as_bytes(), "/d");
    assert_eq!(x[1..].iter().map(|l| l["op"].clone()).collect::<Vec<_>>(), [json!("open"), json!("read"), json!("access"), json!("close")]);
    assert_eq!((&x[1]["path"], &x[2]["len"], &x[3]["path"], &x[3]["ret"]), (&json!("a) = 3"), &json!(10), &json!("x\") = 0"), &json!("ENOENT")));
    assert!(x[0]["notes"].as_object().unwrap().keys().all(|k| !k.contains("open")), "{}", x[0]);
}

/// Names that differ only in bytes that are no UTF-8 are different files, and are said.
#[test]
fn names_that_are_no_utf_8_stay_apart() {
    let t = strace_of(&[r#"unlink("/d/a\377") = 0"#, r#"unlink("/d/a\376") = 0"#, r#"unlink("/d/\303\251") = 0"#, r#"unlink("/d/a\377") = 0"#]);
    let (x, _) = exported("latin", t.as_bytes(), "/d");
    assert_eq!(x[1..].iter().map(|l| l["path"].clone()).collect::<Vec<_>>(), [json!("a\\xff"), json!("a\\xfe"), json!("é"), json!("a\\xff")]);
    assert_eq!(x[0]["notes"]["names_not_utf8"], json!(2), "{}", x[0]);
}

/// An eBPF capture's `io_setup` holds where the context was put, not the context: it is no
/// context without an `io_submit` (2026-12-30, RC4), which is said of an strace's alone.
#[test]
fn an_io_setup_of_an_ebpf_capture_is_not_a_context_without_requests() {
    let t = |ctx: &str| strace_of(&[r#"openat(AT_FDCWD</d>, "a", O_RDONLY) = 3</d/a>"#, &format!("io_setup(64, {ctx}) = 0")]);
    let note = |tag: &str, ctx: &str| exported(tag, t(ctx).as_bytes(), "/d").0[0]["notes"].get("aio_contexts_without_io_submit").cloned();
    assert_eq!(note("setup-ebpf", "0x7fff14ceecb8"), None);
    assert_eq!(note("setup-strace", "[0x73fec5e14000]"), Some(json!(1)));
}

/// RC5: `-o` naming the trace left the export, the metrics, or the digest where a capture had been,
/// and exit 0. A link of either kind is the file it leads to; so is standard input.
#[test]
fn no_output_replaces_a_file_the_command_reads() {
    let d = tmp("apart");
    let (t, soft, hard) = (d.join("t.txt"), d.join("soft"), d.join("hard"));
    std::fs::copy(fixture("export-0070bb6a.in"), &t).unwrap();
    std::os::unix::fs::symlink("t.txt", &soft).unwrap();
    std::fs::hard_link(&t, &hard).unwrap();
    let was = std::fs::read(&t).unwrap();
    let refused = |o: Output, want: &str| {
        let (_, err) = text(&o);
        assert_eq!(std::fs::read(&t).unwrap(), was, "{err}");
        assert!(o.status.code() == Some(2) && err.contains(want), "{err}");
    };
    for sub in ["export", "metrics", "digest"] {
        for out in [&t, &soft, &hard] {
            refused(tool(&[sub, s(&t), "--root", "/d", "-o", s(out)]), &format!("-o {}: the same file as the trace {}, ", out.display(), t.display()));
        }
    }
    let o = Command::new(bin()).args(["metrics", "-", "--root", "/d", "-o", s(&t)]).stdin(std::fs::File::open(&t).unwrap()).output().unwrap();
    refused(o, "the same file as the trace /dev/stdin");
    // the answers: read, they are kept; and a document is not written over a record of --applications
    let doc = d.join("a.json");
    std::fs::write(&doc, "{}").unwrap();
    refused(tool(&["digest", s(&t), "--root", "/d", "--answers", s(&doc), "-o", s(&doc)]), "the same file as --answers ");
    refused(tool(&["digest", s(&t), "--root", "/d", "--answers", s(&d.join("new")), "-o", s(&d.join("new"))]), "the same file as -o ");
    // its own output again, and a device
    for out in [d.join("m.json"), d.join("m.json"), "/dev/null".into()] {
        let o = tool(&["metrics", s(&t), "--root", "/d", "-o", s(&out)]);
        assert!(o.status.success(), "{:?}", text(&o));
    }
}

/// RC5: a second root mistyped left its part of the workload out with no word, and options of what
/// the command would not do were taken in silence.
#[test]
fn an_option_of_the_trace_tool_with_no_effect_says_so() {
    let d = tmp("no-effect");
    let t = d.join("t.txt");
    std::fs::copy(fixture("export-0070bb6a.in"), &t).unwrap();
    let o = tool(&["metrics", s(&t), "--root", "/d", "--root", "/nowhere"]);
    let (doc, err) = text(&o);
    assert!(o.status.success() && err.contains("WARNING: no path of the trace is under --root /nowhere:"), "{err}");
    assert_eq!(serde_json::from_str::<Value>(&doc).unwrap()["notes"]["roots_with_no_path"], "/nowhere");
    let (doc, err) = text(&tool(&["metrics", s(&t), "--root", "/d"]));
    assert!(!doc.contains("roots_with_no_path") && !err.contains("no path of the trace"), "{err}");
    for (args, want) in [
        (vec!["digest", s(&t), "--root", "/d", "--no-questions", "--answered-by", "x"], "--answered-by: nothing is asked"),
        (vec!["digest", s(&t), "--root", "/d", "--answered-by", ""], "--answered-by: empty"),
        (vec!["capture", "--root", "/d", "-o", "/nowhere/c", "--requests-buffer", "1MiB", "--", "true"], "--requests-buffer: the request library's log, and this capture preloads none"),
        (vec!["capture", "--root", "/d", "-o", "/nowhere/c", "--coordinator", "h:1", "--", "true"], "--coordinator h:1: no --ranks is given"),
    ] {
        let o = tool(&args);
        assert!(o.status.code() == Some(2) && text(&o).1.contains(want), "{args:?}: {}", text(&o).1);
    }
}

/// RC5: messages that named neither the option nor what is wrong.
#[test]
fn the_trace_tool_names_what_is_wrong_with_a_record_and_a_root() {
    let d = tmp("named");
    let t = d.join("t.txt");
    std::fs::copy(fixture("export-0070bb6a.in"), &t).unwrap();
    let o = tool(&["digest", s(&t), "--root", "/d", "--applications", s(&d)]);
    assert!(text(&o).1.contains(&format!("--applications {}: no application records (no attributes.toml in it", s(&d))), "{}", text(&o).1);
    let o = tool(&["digest", s(&t), "--root", "/d", "--application", "@1"]);
    assert!(o.status.code() == Some(2) && text(&o).1.contains("--application @1: expected NAME[@VERSION], and the name is empty"), "{}", text(&o).1);
    // a dry run's trace has no root
    let e = d.join("e.jsonl");
    let ast = d.join("w.ast.json");
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "w", "datasets": {"d": {"layout": "whole", "access": "map", "pattern": "d/f{id}", "count": 2, "size": {"const": 4096}, "seed": 1}},
        "actors": {"gpu": {"body": [{"let": {"name": "f", "value": {"file": {"dataset": "d", "id": 0}}}}, {"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]}}}"#).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["dry-run", s(&ast), "--replicas", "1", "--emit-trace", s(&e)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", text(&o).1);
    for sub in ["metrics", "digest"] {
        let o = tool(&[sub, s(&e), "--root", "/data"]);
        assert!(o.status.code() == Some(1) && text(&o).1.contains("has no root, its paths being relative to a run's --root; leave --root /data out"), "{}", text(&o).1);
        assert!(tool(&[sub, s(&e)]).status.success());
    }
}

/// A path with a NUL in an exported file is refused with its line, by `metrics` and `digest`
/// (RC5: the digest, which marks a path's numbers with one, panicked).
#[test]
fn an_exported_path_with_a_nul_is_refused_with_its_line() {
    let d = tmp("nul");
    let f = d.join("t.jsonl");
    for line in [
        r#"{"lane":0,"t":0,"dur":1,"op":"stat","path":"a\u0000b","ret":0}"#,
        r#"{"lane":0,"t":0,"dur":1,"op":"rename","path":"a","to":"b\u0000c","ret":0}"#,
        r#"{"lane":0,"t":0,"dur":1,"op":"open","fd":0,"path":"a\u0000b","flags":["RDONLY"],"ret":0}"#,
    ] {
        std::fs::write(&f, format!("{{\"aeiou_trace\":1,\"root\":\"/d\",\"lanes\":1}}\n{line}\n")).unwrap();
        for args in [&["metrics", s(&f)][..], &["digest", "--no-questions", s(&f)]] {
            let o = tool(args);
            let (_, err) = text(&o);
            assert_eq!(o.status.code(), Some(1), "{args:?} {line}: {err}");
            assert!(err.contains("line 2") && err.contains("holds a NUL"), "{args:?} {line}: {err}");
        }
    }
    // in an strace, the kernel's: a path ends there
    let t = strace_of(&[r#"openat(AT_FDCWD</d>, "a1\0b2", O_RDONLY) = 4</d/a1\0b2>"#, r#"newfstatat(AT_FDCWD</d>, "c\x003", {}, 0) = 0"#]);
    std::fs::write(&f, t).unwrap();
    let o = tool(&["digest", "--no-questions", "--root", "/d", "-o", s(&d.join("d.json")), s(&f)]);
    assert!(o.status.success(), "{}", text(&o).1);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(d.join("d.json")).unwrap()).unwrap();
    assert_eq!((&v["templates"].as_array().unwrap().len(), v.to_string().contains("\\u0000")), (&2, false), "{}", v["templates"]);
}

/// The directory a trace names at `AT_FDCWD</d>` is the relative paths' of the calls that take no
/// directory (`rename`, `unlink`, `mkdir`, `stat`), before any `chdir` (RC5: they were skipped, so
/// a checkpoint written in the working directory and renamed there was never renamed).
#[test]
fn a_relative_path_is_in_the_directory_the_trace_has_named() {
    let calls = [
        r#"openat(AT_FDCWD</d>, "ck.tmp", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/ck.tmp>"#,
        r#"write(3</d/ck.tmp>, ""..., 10) = 10"#,
        r#"rename("ck.tmp", "ck") = 0"#,
        r#"write(3</d/ck>, ""..., 10) = 10"#,
        r#"chdir("/d/e") = 0"#,
        r#"unlink("x") = 0"#,
    ];
    let (x, _) = exported("relative", strace_of(&calls).as_bytes(), "/d");
    assert_eq!(x[0]["notes"].get("relative_paths_skipped"), None, "{}", x[0]);
    assert_eq!(x[0].get("missing_opens"), None, "{}", x[0]);
    let of = |op: &str| x.iter().find(|l| l["op"] == op).unwrap().clone();
    assert_eq!((&of("rename")["path"], &of("rename")["to"], &of("unlink")["path"]), (&json!("ck.tmp"), &json!("ck"), &json!("e/x")));
    // a `chdir` of another thread, done as the open that names the directory waits
    let t = format!(
        "{} clone3({{flags=CLONE_FS|CLONE_VM}}, 88) = 200 <0.000010>\n{} openat(AT_FDCWD</d>, \"a\", O_RDONLY <unfinished ...>\n200 1700000000.002500 chdir(\"/d/e\") = 0 <0.000010>\n{} <... openat resumed>) = 3</d/a> <0.000200>\n{} unlink(\"x\") = 0 <0.000010>\n",
        at_us(0), at_us(1), at_us(4), at_us(5)
    );
    let (x, _) = exported("relative-chdir", t.as_bytes(), "/d");
    assert_eq!(x.iter().find(|l| l["op"] == "unlink").unwrap()["path"], json!("e/x"), "{t}");
}

/// `strace -yy` prints a connected socket with an arrow, `TCP:[a->b]`, which ends no annotation
/// (RC5: the arguments after it were one, so a file sent to a socket was not followed, and the
/// reads after it were at the wrong place). A file's name may end in `-`.
#[test]
fn a_socket_s_arrow_does_not_end_its_annotation() {
    for sock in ["TCP:[127.0.0.1:80->127.0.0.1:5000]", "UNIX-STREAM:[11->12,\"/run/s\"]", "socket:[7]"] {
        let t = strace_of(&[
            r#"openat(AT_FDCWD</d>, "f-", O_RDONLY) = 4</d/f->"#,
            &format!(r#"sendfile(5<{sock}>, 4</d/f->, NULL, 30) = 30"#),
            r#"read(4</d/f->, ""..., 10) = 10"#,
        ]);
        let (x, _) = exported("arrow", t.as_bytes(), "/d");
        assert_eq!(x[0]["notes"]["not_counted:sendfile"], json!(1), "{sock}: {}", x[0]);
        let r = x.iter().find(|l| l["op"] == "read").unwrap();
        assert_eq!((&r["offset"], &r["len"]), (&json!(30), &json!(10)), "{sock}: {r}");
    }
}

/// `statx` of a descriptor with no path at all (`NULL`, Linux 6.11) is an `fstat`, as with `""`;
/// and a `memfd_create`'s name is no path in the working directory (RC5).
#[test]
fn a_statx_of_no_path_is_an_fstat_and_a_memfd_is_no_file() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD</d>, "a", O_RDONLY) = 3</d/a>"#,
        r#"statx(3</d/a>, NULL, AT_STATX_SYNC_AS_STAT|AT_EMPTY_PATH, STATX_SIZE, {stx_size=1}) = 0"#,
        r#"memfd_create("a", 0) = 4</memfd:a>(deleted)"#,
    ]);
    let (x, _) = exported("statx-null", t.as_bytes(), "/d");
    assert_eq!(x.iter().filter(|l| l["op"] == "fstat").count(), 1, "{x:?}");
    assert_eq!(x[0]["notes"].get("not_counted:memfd_create"), None, "{}", x[0]);
}

/// A call that is not counted is noted where the trace prints no path of its descriptor (no
/// `-y`), by the open it shows, and a copy moves its position (RC5: `metrics` said nothing of a file
/// copied out, and the reads after a copy were at the offsets before it).
#[test]
fn a_call_left_out_is_noted_without_annotations_too() {
    let t = strace_of(&[
        r#"openat(AT_FDCWD, "/d", O_RDONLY|O_DIRECTORY) = 3"#,
        r#"openat(AT_FDCWD, "/d/a", O_RDWR) = 4"#,
        r#"openat(AT_FDCWD, "/x", O_RDONLY) = 6"#,
        r#"sendfile(5, 4, NULL, 30) = 30"#,
        r#"copy_file_range(6, NULL, 4, NULL, 30, 0) = 30"#,
        r#"read(4, ""..., 5) = 5"#,
        r#"fchmod(4, 0600) = 0"#,
        r#"fcntl(4, F_SETFL, O_RDONLY|O_APPEND) = 0"#,
        r#"utimensat(3, "a", NULL, 0) = 0"#,
        r#"chdir("/d") = 0"#,
        r#"linkat(AT_FDCWD, "a", AT_FDCWD, "b", 0) = 0"#,
        // of a file outside, a descriptor not known, a number that is none
        r#"fchown(6, 1, 1) = 0"#,
        r#"flock(9, LOCK_SH) = 0"#,
        r#"readahead(6, 4, 4) = 0"#,
    ]);
    let (x, _) = exported("no-y", t.as_bytes(), "/d");
    let mut notes: Vec<&str> = x[0]["notes"].as_object().unwrap().keys().filter_map(|k| k.strip_prefix("not_counted:")).collect();
    notes.sort_unstable();
    assert_eq!(notes, ["copy_file_range", "fchmod", "fcntl:F_SETFL O_RDONLY|O_APPEND", "linkat", "sendfile", "utimensat"], "{}", x[0]);
    // past what the two copies took and gave
    let read = x.iter().find(|l| l["op"] == "read").unwrap();
    assert_eq!(read["offset"], json!(60), "{read}");
}

/// A path's control characters are printed escaped (RC5: a newline in a file's name began a line
/// of the report, and an escape reached the terminal); the document holds the path as it is.
#[test]
fn a_path_s_control_characters_are_escaped_in_the_report() {
    let d = tmp("ctl");
    let f = d.join("t.txt");
    let calls: Vec<String> = (0..3).flat_map(|i| [format!(r#"openat(AT_FDCWD</d>, "/d/q\n\33[31m{i}.x", O_RDONLY) = 4</d/q\n\33[31m{i}.x>"#), format!(r#"close(4</d/q\n\33[31m{i}.x>) = 0"#)]).collect();
    std::fs::write(&f, strace_of(&calls.iter().map(String::as_str).collect::<Vec<_>>())).unwrap();
    let o = tool(&["digest", "--no-questions", "--root", "/d", "-o", s(&d.join("d.json")), s(&f)]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    let all = out + &err;
    assert!(all.contains("q\\n\\u{1b}["), "{all}");
    assert!(!all.chars().any(|c| c.is_control() && c != '\n') && !all.lines().any(|l| l.starts_with('[')), "{all:?}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(d.join("d.json")).unwrap()).unwrap();
    assert!(v["templates"][0]["template"].as_str().unwrap().starts_with("q\n\x1b["), "{}", v["templates"]);
}

/// Saves written through a link inside the root, `runs/current`, and pruned by its name: the
/// removals name no file written, so nothing is said to be kept (RC6: `kept`, with no word).
#[test]
fn a_save_pruned_by_a_link_s_name_in_the_root_is_not_called_kept() {
    let d = tmp("linked-inside");
    for (named, verdict) in [("sub", "undecided"), ("real", "keeps")] {
        let mut calls = vec![];
        for n in 0..6u64 {
            calls.extend(saved(1000 * n, &format!("real/m_{n}.pt")).into_iter().map(|(p, t, c)| (p, t, c.replace("\"/d/real", &format!("\"/d/{named}")))));
            if n > 1 {
                calls.push((7, 1000 * n + 10, format!("unlink(\"/d/{named}/m_{}.pt\") = 0", n - 2)));
            }
        }
        let doc = digest_of(&d, &timed_strace(&calls), &[]);
        let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap();
        assert_eq!(site["retention"]["verdict"], verdict, "{}", site["retention"]);
        assert_eq!(doc["notes"]["opens_linked_within_root"], if named == "sub" { json!(6) } else { Value::Null });
    }
    let err = text(&tool(&["metrics", s(&d.join("t.strace")), "--root", "/d"])).1;
    assert!(!err.contains("link"), "{err}");
}

/// A script's `cd` through a symbolic link (RC13): strace prints the `chdir` as called and every
/// open after by the directory's own name, and what the calls with no directory argument rename,
/// remove, and make by relative names was dropped with no word, or counted under the link's name.
#[test]
fn a_cd_through_a_link_leaves_relative_names_under_the_directory_s_own() {
    let d = tmp("cd-link");
    let job = |cd: &str, real: &str, first: &str| -> String {
        let mut t = vec![format!("7 chdir(\"{cd}\") = 0"), format!("7 {first}"), "7 clone(child_stack=NULL, flags=CLONE_CHILD_CLEARTID|SIGCHLD) = 8".into()];
        t.push(format!("8 openat(AT_FDCWD<{real}>, \"/etc/ld.so.cache\", O_RDONLY|O_CLOEXEC) = 3</etc/ld.so.cache>"));
        t.push("8 mkdir(\"ck\", 0777) = 0".into());
        for k in 0..3 {
            t.push(format!("8 openat(AT_FDCWD<{real}>, \"ck/tmp\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3<{real}/ck/tmp>"));
            t.push(format!("8 write(3<{real}/ck/tmp>, \"\"..., 4096) = 4096"));
            t.push(format!("8 close(3<{real}/ck/tmp>) = 0"));
            t.push(format!("8 rename(\"ck/tmp\", \"ck/s_{k}\") = 0"));
            if k > 0 {
                t.push(format!("8 unlink(\"ck/s_{}\") = 0", k - 1));
            }
        }
        t.push("8 rmdir(\"old\") = 0".into());
        t.iter().enumerate().map(|(i, l)| l.split_once(' ').map(|(p, c)| format!("{p} {} {c} <0.000010>\n", &at_us(i)[3..])).unwrap()).collect()
    };
    let quiet = "getpid() = 7";
    let run = |cmd: &str, t: &str, root: &str| -> (Option<i32>, String, String) {
        let (f, out) = (d.join("t.txt"), d.join("out.json"));
        std::fs::write(&f, t).unwrap();
        let _ = std::fs::remove_file(&out);
        let o = tool(&[&[cmd, s(&f), "--root", root, "-o", s(&out)][..], if cmd == "digest" { &["--no-questions"] } else { &[] }].concat());
        (o.status.code(), std::fs::read_to_string(&out).unwrap_or_default(), text(&o).1)
    };
    for (cd, real, root) in [("/l", "/r", "/r"), ("/l/p/q", "/r/q", "/r"), ("/r/cur", "/r/exp5", "/r"), ("/l", "/r", "/r/ck")] {
        for cmd in ["metrics", "export", "digest"] {
            let strip = |t: String| t.lines().filter(|l| !l.contains("trace_sha256")).collect::<Vec<_>>().join("\n");
            let (got, want) = (run(cmd, &job(cd, real, quiet), root), run(cmd, &job(real, real, quiet), root));
            assert_eq!((got.0, strip(got.1), got.2.replace(cd, real)), (Some(0), strip(want.1), want.2), "{cmd} {cd}");
        }
    }
    let counts = |t: &str| serde_json::from_str::<Value>(&run("metrics", t, "/r").1).unwrap();
    let c = counts(&job("/l", "/r", quiet))["total"]["counts"].clone();
    assert_eq!([&c["rename"], &c["unlink"], &c["mkdir"], &c["rmdir"]], [3, 2, 1, 1], "{c}");
    // before the trace shows the directory's name, and by the link's whole name: said, not resolved
    for (first, writes) in [("mkdir(\"new\", 0777) = 0", Value::Null), ("rename(\"/l/a\", \"/l/b\") = 0", json!(2))] {
        let (t, names) = (job("/l", "/r", first), if writes.is_null() { 1 } else { 2 });
        let v = counts(&t);
        assert_eq!((&v["notes"]["names_through_a_link"], &v["notes"]["opens_linked_to_write"]), (&json!(names), &writes), "{first}");
        for cmd in ["metrics", "export", "digest"] {
            let err = run(cmd, &t, "/r").2;
            assert!(err.contains(&format!("{names} name(s) that calls gave")) && err.contains(if names == 1 { "`/l/new` the first" } else { "`/l/a` the first" }) && err.contains("readlink -f"), "{cmd} {first}: {err}");
        }
    }
    // --root by the link's name, of a bare trace: no descriptor is under it
    let (code, _, err) = run("metrics", &job("/l", "/r", quiet), "/l");
    assert!(code == Some(1) && err.contains("leads every open by a name under --root /l out of it (the working directory led out, as /l to /r)"), "{err}");
    // without -y a `getcwd` tells it, and under the name the application uses nothing moves
    let bare = |t: String| t.replace("AT_FDCWD</r>", "AT_FDCWD").lines().map(|l| match l.find("</r/").or(l.find("</etc")) { Some(i) => format!("{}{}\n", &l[..i], &l[i + l[i..].find('>').unwrap() + 1..]), None => format!("{l}\n") }).collect::<String>();
    let t = bare(job("/l", "/r", "getcwd(\"/r\", 4096) = 3"));
    assert!(!t.contains("</"), "{t}");
    assert_eq!([&counts(&t)["total"]["counts"]["rename"], &counts(&t)["total"]["counts"]["open"]], [3, 3]);
    let v: Value = serde_json::from_str(&run("metrics", &t, "/l").1).unwrap();
    assert_eq!([&v["total"]["counts"]["rename"], &v["total"]["counts"]["open"]], [3, 3], "{v}");
}

/// A rename or a removal by a link's name, left out of the export, may have taken a person's file whose
/// name the trace then made: nothing is listed as surely the trace's (RC13, S1: the run advised
/// --clean-namespaces, which removed the person's file), however the link was shown and whenever.
#[test]
fn a_file_taken_by_a_link_s_name_is_never_the_trace_s() {
    let make = |by: &str| [format!("7 openat(AT_FDCWD</r>, \"{by}in\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</r/in>"), "7 close(3</r/in>) = 0".to_string()];
    let job = |first: &[&str], by: &str| first.iter().map(|l| format!("7 {l}")).chain(make(by)).collect::<Vec<_>>();
    let text = |l: &[String]| l.iter().enumerate().map(|(i, l)| l.split_once(' ').map(|(p, c)| format!("{p} {} {c} <0.000010>\n", &at_us(i)[3..])).unwrap()).collect::<String>();
    let none = json!([]);
    for (tag, first, by, doubt, takes) in [
        ("before the directory is shown", &["chdir(\"/l\") = 0", "rename(\"in\", \"in.old\") = 0"][..], "", true, 2),
        ("removed", &["chdir(\"/l\") = 0", "unlink(\"in\") = 0"], "", true, 1),
        ("by `..`", &["chdir(\"/h/l/d\") = 0", "chdir(\"..\") = 0", "unlink(\"in\") = 0"], "", true, 1),
        ("whole", &["chdir(\"/l\") = 0", "openat(AT_FDCWD</r>, \"/etc/x\", O_RDONLY) = 3</etc/x>", "renameat2(AT_FDCWD</r>, \"/l/in\", AT_FDCWD</r>, \"/l/in.old\", RENAME_NOREPLACE) = 0"], "", true, 2),
        ("whole, and no cd", &["rename(\"/l/in\", \"/l/in.old\") = 0"], "/l/", true, 2),
        ("whole, of a directory above", &["chdir(\"/l/d\") = 0", "openat(AT_FDCWD</r/d>, \"/etc/x\", O_RDONLY) = 3</etc/x>", "rename(\"/l/in\", \"/l/in.old\") = 0"], "/r/", true, 2),
        ("and the link is gone after", &["chdir(\"/l\") = 0", "openat(AT_FDCWD</r>, \"/etc/x\", O_RDONLY) = 3</etc/x>", "unlink(\"/l/in\") = 0", "unlink(\"/l\") = 0", "mkdir(\"/l\", 0777) = 0", "unlink(\"/l/y\") = 0"], "", true, 1),
        ("refused", &["chdir(\"/l\") = 0", "rename(\"in\", \"in.old\") = -1 ENOENT (No such file or directory)"], "", false, 0),
        ("looked at", &["chdir(\"/l\") = 0", "stat(\"/l/in\", {st_mode=S_IFREG|0644, st_size=3, ...}) = 0"], "", false, 0),
        ("beside the link", &["openat(AT_FDCWD</h>, \"/h/f\", O_RDONLY) = 3</h/f>", "chdir(\"/h/r\") = 0", "unlink(\"/h/z\") = 0"], "", false, 0),
    ] {
        let (x, err) = exported("linked-takes", text(&job(first, by)).as_bytes(), "/r");
        let h = &x[0];
        let listed = (h["creates"].clone(), h.get("in_doubt").unwrap_or(&none).clone());
        assert_eq!(listed, if doubt { (json!([]), json!(["in"])) } else { (json!(["in"]), json!([])) }, "{tag}: {h}");
        assert_eq!(h["notes"]["renames_and_removals_through_a_link"].as_u64().unwrap_or(0), takes, "{tag}: {h}");
        assert_eq!(err.contains("--clean-namespaces removes nothing"), doubt, "{tag}: {err}");
        assert!(doubt || !err.contains("name(s) that calls gave"), "{tag}: {err}");
    }
    // `/h/r` leads to `/m/r`, and the link is `/h` or `/h/r`: not `/h` where the kernel names a file in it
    for (other, takes) in [("/h/f", Value::Null), ("/m/f", json!(1))] {
        let t = [format!("7 openat(AT_FDCWD</m>, \"{other}\", O_RDONLY) = 3<{other}>"), "7 chdir(\"/h/r\") = 0".into(), "7 openat(AT_FDCWD</m/r>, \"/m/g\", O_RDONLY) = 3</m/g>".into(), "7 unlink(\"/h/z\") = 0".into()];
        assert_eq!(exported("which-link", text(&t).as_bytes(), "/m").0[0]["notes"]["renames_and_removals_through_a_link"], takes, "{other}");
    }
    // `/h` was a directory, and the trace then made it a link: the removal is told, or is the export's
    let t = ["7 openat(AT_FDCWD</m>, \"/h/f\", O_RDONLY) = 3</h/f>", "7 rename(\"/h\", \"/o\") = 0", "7 symlink(\"/m\", \"/h\") = 0", "7 chdir(\"/h/r\") = 0", "7 openat(AT_FDCWD</m/r>, \"/m/g\", O_RDONLY) = 4</m/g>", "7 unlink(\"/h/z\") = 0"].map(String::from);
    let (x, _) = exported("made-link", text(&t).as_bytes(), "/m");
    let told = x[0]["notes"]["renames_and_removals_through_a_link"] == 1;
    assert!(told || x.iter().any(|l| l["op"] == "unlink" && l["path"] == "z"), "{x:?}");
    // and one named by what the link was, before the trace made another there and the directory was shown
    for by in [&["symlink(\"e2\", \"/r/t\") = 0", "rename(\"/r/t\", \"/r/latest\") = 0"][..], &["unlink(\"/r/latest\") = 0", "symlink(\"e2\", \"/r/latest\") = 0"]] {
        let t: Vec<String> = ["chdir(\"/r/latest\") = 0"].iter().chain(by).chain(&["rename(\"a\", \"a.old\") = 0", "openat(AT_FDCWD</r/e1>, \"a\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</r/e1/a>", "mkdir(\"/r/k\", 0777) = 0"]).map(|c| format!("7 {c}")).collect();
        let (x, err) = exported("link-changed", text(&t).as_bytes(), "/r");
        assert!(x[0]["in_doubt"] == json!(["e1/a"]) && x[0]["creates"] == json!(["k"]), "{}", x[0]);
        assert!(err.contains("name(s) that calls gave"), "{err}");
    }
    // the person's file of a tree like the program's is there after the run that refuses it
    let d = tmp("linked-takes-run");
    let (t, x, root) = (d.join("t.txt"), d.join("x.jsonl"), d.join("root"));
    std::fs::write(&t, text(&job(&["chdir(\"/l\") = 0", "rename(\"in\", \"in.old\") = 0"], ""))).unwrap();
    assert!(tool(&["export", s(&t), "--root", "/r", "-o", s(&x)]).status.success());
    std::fs::write(d.join("t.ast.json"), json!({"ast": "0.36", "name": "t", "doc": "t", "params": {}, "datasets": {}, "actors": {"app": {"count": 1, "body": [{"trace": {"file": "x.jsonl", "sha256": sha256_of(&x)}}]}}}).to_string()).unwrap();
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("in"), b"mine").unwrap();
    for option in [&[][..], &["--clean-namespaces"]] {
        let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", s(&d.join("t.ast.json")), "--replicas", "1", "--no-drop-caches", "--time-scale", "0", "--root", s(&root)]).args(option).env_remove("AEIOU_CONFIG").output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success() && err.contains("may be your own") && err.contains("by the name of a symbolic link") && !err.contains("or pass --clean"), "{err}");
        assert_eq!(std::fs::read(root.join("in")).unwrap(), b"mine");
    }
}

/// What a removal by a link's name under the root took is in the export, so only that name is in doubt, and
/// what the trace made elsewhere is its own, as where the link is a file's (RC13: all was, and the run said the removal was left
/// out). Where a rename then moved what was at that name on, all is.
#[test]
fn a_file_removed_by_a_link_s_name_under_the_root_leaves_the_rest_the_trace_s() {
    let text = |l: &[&str]| l.iter().enumerate().map(|(i, c)| format!("7 {} {c} <0.000010>\n", &at_us(i)[3..])).collect::<String>();
    let made = ["mkdir(\"/r/e3\", 0777) = 0", "openat(AT_FDCWD</h>, \"/r/e3/x\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</r/e3/x>", "close(3</r/e3/x>) = 0"];
    let open = "openat(AT_FDCWD</h>, \"/r/latest/a\", O_RDONLY) = 4</r/e1/a>";
    let again = "openat(AT_FDCWD</h>, \"/r/e1/s\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3</r/e1/s>";
    for (tag, calls, creates, doubt) in [
        ("a directory's link", &[open, "unlink(\"/r/latest/s\") = 0"][..], json!(["e3", "e3/x"]), Value::Null),
        ("a file's", &["openat(AT_FDCWD</h>, \"/r/sub/a\", O_RDONLY) = 4</r/full/a>", "unlink(\"/r/sub/s\") = 0"], json!(["e3", "e3/x"]), Value::Null),
        ("made again", &[open, "unlink(\"/r/latest/s\") = 0", again], json!(["e3", "e3/x"]), json!(["e1/s"])),
        ("below it", &[open, "rename(\"/r/latest/s\", \"/r/latest/t\") = 0", "mkdir(\"/r/e1/s\", 0777) = 0", "mkdir(\"/r/e1/s/u\", 0777) = 0"], json!(["e3", "e3/x"]), json!(["e1/s", "e1/s/u"])),
        ("moved on", &[open, "rename(\"/r/latest/s\", \"/r/latest/t\") = 0", "rename(\"/r/e1/t\", \"/r/v\") = 0"], json!([]), json!(["e3", "e3/x"])),
    ] {
        let t: Vec<&str> = calls.iter().chain(&made).copied().collect();
        let (x, _) = exported("linked-inside", text(&t).as_bytes(), "/r");
        assert_eq!((&x[0]["creates"], &x[0]["in_doubt"]), (&creates, &doubt), "{tag}: {}", x[0]);
        assert!(x[0]["notes"].get("renames_and_removals_through_a_link").is_none(), "{tag}: {}", x[0]);
    }
}

/// An export is of its trace alone: a link that leads into the root on this host, which no call of the trace
/// shows, changes nothing in it (RC13). And every name in doubt that is there is told at once, up to ten.
#[test]
fn an_export_asks_nothing_of_the_disk_and_a_refusal_names_all_in_doubt() {
    let d = tmp("linked-disk");
    let d = d.canonicalize().unwrap();
    let (real, link, t, x) = (d.join("real"), d.join("link"), d.join("t.txt"), d.join("x.jsonl"));
    std::fs::create_dir(&real).unwrap();
    let (r, l) = (s(&real), s(&link));
    let export = |first: &str, files: usize| {
        let mut calls = vec![first.to_string(), format!("rename(\"{l}/f0\", \"{l}/f0.old\") = 0")];
        for i in 0..files {
            calls.push(format!("openat(AT_FDCWD</h>, \"{r}/f{i}\", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 3<{r}/f{i}>"));
            calls.push(format!("close(3<{r}/f{i}>) = 0"));
        }
        std::fs::write(&t, calls.iter().enumerate().map(|(i, c)| format!("7 {} {c} <0.000010>\n", &at_us(i)[3..])).collect::<String>()).unwrap();
        let o = tool(&["export", s(&t), "--root", r, "-o", s(&x)]);
        assert!(o.status.success(), "{o:?}");
        std::fs::read_to_string(&x).unwrap()
    };
    let none = export("getpid() = 7", 1);
    std::os::unix::fs::symlink("real", &link).unwrap();
    assert_eq!(export("getpid() = 7", 1), none);
    // the trace shows the link
    let h: Value = serde_json::from_str(export(&format!("openat(AT_FDCWD</h>, \"{l}/g\", O_RDONLY) = 3<{r}/g>"), 12).lines().next().unwrap()).unwrap();
    assert!(h["creates"] == json!([]) && h["in_doubt"].as_array().unwrap().len() == 12, "{h}");
    std::fs::write(d.join("t.ast.json"), json!({"ast": "0.36", "name": "t", "doc": "t", "params": {}, "datasets": {}, "actors": {"app": {"count": 1, "body": [{"trace": {"file": "x.jsonl", "sha256": sha256_of(&x)}}]}}}).to_string()).unwrap();
    std::fs::write(real.join("g"), b"mine").unwrap();
    for i in 0..12 {
        std::fs::write(real.join(format!("f{i}")), b"mine").unwrap();
    }
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", s(&d.join("t.ast.json")), "--replicas", "1", "--no-drop-caches", "--time-scale", "0", "--root", r, "--clean-namespaces"]).env_remove("AEIOU_CONFIG").output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let told = (0..12).filter(|i| err.contains(&format!("f{i} ("))).count();
    assert!(!o.status.success() && told == 10 && err.contains(", and 2 more exist, "), "{err}");
    assert!((0..12).all(|i| std::fs::read(real.join(format!("f{i}"))).unwrap() == b"mine"));
}

/// The links are looked up, not each tried for each directory (RC13: 125,000 took 76 s).
#[test]
fn many_directories_entered_by_a_link_are_read_in_a_time_that_grows_with_them() {
    let d = tmp("many-links");
    let f = d.join("t.txt");
    let mut t = String::new();
    for i in 0..60_000 {
        let p = 1000 + i;
        // a link each
        for c in [format!("chdir(\"/l/s{i}\") = 0"), "mkdir(\"m\", 0777) = 0".to_string(), format!("newfstatat(AT_FDCWD</r/t{i}>, \"b\", 0x7, 0) = 0")] {
            t += &format!("{p} 1700000000.000001 {c} <0.000010>\n");
        }
    }
    std::fs::write(&f, t).unwrap();
    let from = std::time::Instant::now();
    let o = tool(&["metrics", s(&f), "--root", "/r"]);
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["notes"]["names_through_a_link"], 60_000, "{}", v["notes"]);
    assert!(from.elapsed().as_secs() < 12, "{:?}", from.elapsed());
}

/// What may print another directory than the one held and is no link's: a rename in flight, another
/// thread's `chdir` in flight, a `..` (RC13).
#[test]
fn a_directory_s_other_name_that_no_link_gave_is_no_link() {
    let d = tmp("cd-no-link");
    let run = |lines: &[&str]| -> Value {
        let f = d.join("t.txt");
        std::fs::write(&f, lines.iter().enumerate().map(|(i, l)| l.split_once(' ').map(|(p, c)| format!("{p} {} {c}\n", &at_us(i)[3..])).unwrap()).collect::<String>()).unwrap();
        let o = tool(&["metrics", s(&f), "--root", "/r"]);
        assert!(o.status.success() && !text(&o).1.contains("link"), "{}", text(&o).1);
        serde_json::from_slice::<Value>(&o.stdout).unwrap()
    };
    let v = run(&[
        "7 clone(child_stack=NULL, flags=CLONE_FS|CLONE_FILES|CLONE_THREAD) = 8 <0.000010>",
        "7 chdir(\"/r/a\") = 0 <0.000010>",
        "7 chdir(\"/w\" <unfinished ...>",
        "8 openat(AT_FDCWD</w>, \"/r/x\", O_RDONLY) = 3</r/x> <0.000010>",
        "7 <... chdir resumed>) = 0 <0.000010>",
        "8 mkdir(\"m\", 0777) = 0 <0.000010>",
        "7 chdir(\"/r/a\") = 0 <0.000010>",
        "8 rename(\"/r/a\", \"/r/b\" <unfinished ...>",
        "7 openat(AT_FDCWD</r/b>, \"y\", O_RDONLY) = 4</r/b/y> <0.000010>",
        "8 <... rename resumed>) = 0 <0.000010>",
        "7 unlink(\"/r/a/gone\") = 0 <0.000010>",
        "7 unlink(\"y\") = 0 <0.000010>",
    ]);
    let c = &v["total"]["counts"];
    assert_eq!((&c["mkdir"], &c["unlink"], &c["rename"]), (&Value::Null, &json!(2), &json!(1)), "{v}");
    let v = run(&[
        "7 chdir(\"/h/l\") = 0 <0.000010>",
        "7 chdir(\"..\") = 0 <0.000010>",
        "7 openat(AT_FDCWD</r>, \"/r/x\", O_RDONLY) = 3</r/x> <0.000010>",
        "7 unlink(\"y\") = 0 <0.000010>",
        "7 unlink(\"/h/z\") = 0 <0.000010>",
    ]);
    assert_eq!(v["total"]["counts"]["unlink"], 1, "{v}");
    // an eBPF capture's text, which may keep the name of a link the trace made and has since removed
    let v = run(&[
        "7 --- aeiou: trace format 1",
        "7 symlink(\"e1\", \"/r/new\") = 0 <0.000010>",
        "7 rename(\"/r/new\", \"/r/cur\") = 0 <0.000010>",
        "7 chdir(\"/r/cur\") = 0 <0.000010>",
        "7 unlink(\"/r/cur\") = 0 <0.000010>",
        "7 openat(AT_FDCWD</r/cur>, \"/r/x\", O_RDONLY) = 3</r/x> <0.000010>",
        "7 mkdir(\"/r/e1/a\", 0777) = 0 <0.000010>",
        "7 rmdir(\"a\") = 0 <0.000010>",
    ]);
    assert_eq!(v["total"]["counts"]["rmdir"], 1, "{v}");
}

/// A rotation whose files are all of one template, `ckpt.0` to `ckpt.2`: each save lost, the one
/// the oldest name gave up, is counted deleted once (RC6: twice).
#[test]
fn a_rotation_s_deletions_are_counted_once() {
    let d = tmp("rotated");
    let mut calls = vec![];
    for n in 0..6u64 {
        for k in [2, 1] {
            if n >= k {
                calls.push((7, 1000 * n + 2 - k, format!("rename(\"/d/ckpt.{}\", \"/d/ckpt.{k}\") = 0", k - 1)));
            }
        }
        calls.extend(saved(1000 * n + 10, "ckpt.0"));
    }
    let doc = digest_of(&d, &timed_strace(&calls), &[]);
    let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap();
    assert_eq!(site["retention"], json!({"verdict": "keeps", "n": 2, "deleted": 3, "unsafe": 0}));
}

/// One file four lanes write, a part each, and one of them or a later open syncs: the bytes of
/// all four are synced (RC6: only the last writer's), and none that a later open truncated away.
#[test]
fn an_fsync_is_of_every_open_that_wrote_the_file() {
    let d = tmp("shared-sync");
    for (how, share) in [("later", 1.0), ("own", 1.0), ("none", 0.0), ("truncated", 0.25)] {
        let mut calls = vec![];
        for n in 0..5u64 {
            let (ms, p) = (1000 * n, format!("/d/ck_{n}"));
            let trunc = if how == "truncated" { "|O_TRUNC" } else { "" };
            for (r, at) in (1..5u32).map(|r| (r, ms + 10 * u64::from(r))) {
                calls.push((r, at, format!("openat(AT_FDCWD</d>, \"{p}\", O_WRONLY|O_CREAT{trunc}, 0644) = 3<{p}>")));
                calls.push((r, at + 1, format!("pwrite64(3<{p}>, \"\"..., 100000, {}) = 100000", 100_000 * (r - 1))));
                if how == "own" && r == 4 {
                    calls.push((r, at + 2, format!("fsync(3<{p}>) = 0")));
                }
                calls.push((r, at + 3, format!("close(3<{p}>) = 0")));
            }
            if matches!(how, "later" | "truncated") {
                calls.push((1, ms + 60, format!("openat(AT_FDCWD</d>, \"{p}\", O_RDONLY) = 3<{p}>")));
                calls.push((1, ms + 61, format!("fsync(3<{p}>) = 0")));
                calls.push((1, ms + 62, format!("close(3<{p}>) = 0")));
            }
        }
        let doc = digest_of(&d, &timed_strace(&calls), &[]);
        let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap();
        assert_eq!(site["sync"], json!({"fsync_share": share, "opens": 20}), "{how}");
    }
}

/// A save written under a temporary name, linked to its own, and the temporary name removed: no
/// save is deleted by that, so it is not `unsafe` (RC6); how many are kept is not told.
#[test]
fn a_temporary_name_linked_and_removed_is_no_save_deleted() {
    let d = tmp("hard-linked");
    for (link, verdict) in [("link(\"/d/%.tmp\", \"/d/%\")", "undecided"), ("linkat(AT_FDCWD</d>, \"/d/%.tmp\", AT_FDCWD</d>, \"/d/%\", 0)", "undecided"), ("", "unsafe")] {
        let mut calls = vec![];
        for n in 0..6u64 {
            calls.extend(saved(1000 * n, &format!("m_{n}.pt.tmp")));
            if !link.is_empty() {
                calls.push((7, 1000 * n + 10, format!("{} = 0", link.replace('%', &format!("m_{n}.pt")))));
            }
            calls.push((7, 1000 * n + 11, format!("unlink(\"/d/m_{n}.pt.tmp\") = 0")));
        }
        let doc = digest_of(&d, &timed_strace(&calls), &[]);
        let site = doc["sites"].as_array().unwrap().iter().find(|s| s["kind"] == "bulk_write").unwrap();
        assert_eq!(site["retention"]["verdict"], verdict, "{link}: {}", site["retention"]);
    }
}

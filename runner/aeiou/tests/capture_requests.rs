//! `aeiou-trace capture --requests shim` (`DESIGN_REVIEW.md` §3.96, phase 2 of brief item 54):
//! the library preloaded into the command records the HTTP heads of its object requests, over
//! plain HTTP through libc's socket calls (curl against MinIO, signed) and over TLS through a
//! shared libssl (curl against a local HTTPS server), into `requests.jsonl` with each response;
//! no secret of the request reaches the capture's files; the library's own calls in the trace
//! are only its start's; a full log counts what it dropped; a process the library did not reach
//! is named; the anchors are sent to each endpoint at the start and the end; the readers take
//! the capture directory, its trace for a directory's root and its requests for a bucket's.
//! MinIO is `TEST_MINIO_BIN`'s, never skipped (`tests/object.rs`); curl, openssl, and python3
//! are the host's, as the object tests' curl is.
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_aeiou-trace")
}

fn tmp(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("capture_requests", tag)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// The checks a test on a shared machine waives (`tests/capture.rs`).
const WAIVE: [&str; 4] = ["--accept", "alone", "--accept", "clock"];

fn capture(args: &[&str]) -> Output {
    Command::new(bin()).arg("capture").args(args).env_remove("http_proxy").env_remove("https_proxy").output().unwrap()
}

fn record(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("capture.json")).unwrap()).unwrap()
}

fn requests(dir: &Path) -> (Value, Vec<Value>) {
    let text = std::fs::read_to_string(dir.join("requests.jsonl")).unwrap();
    let mut lines = text.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
    let head = lines.next().unwrap();
    (head, lines.collect())
}

/// A Python HTTP server of `dir` on a port of its own choosing, over TLS with `tls`'s
/// certificate and key (TLS 1.2 at most, so the anchor's 1.2 path is taken); killed when dropped.
struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn server(dir: &Path, tls: Option<(&Path, &Path)>) -> Server {
    let script = "import http.server, ssl, sys\n\
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), http.server.SimpleHTTPRequestHandler)\n\
if len(sys.argv) > 2:\n    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)\n    ctx.maximum_version = ssl.TLSVersion.TLSv1_2\n    ctx.load_cert_chain(sys.argv[1], sys.argv[2])\n    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)\n\
print(srv.server_address[1], flush=True)\n\
srv.serve_forever()\n";
    let mut c = Command::new("python3");
    c.args(["-c", script]).current_dir(dir).stdout(Stdio::piped()).stderr(Stdio::null());
    if let Some((cert, key)) = tls {
        c.args([s(cert), s(key)]);
    }
    let mut child = c.spawn().expect("python3");
    let mut line = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    Server { port: line.trim().parse().expect("the server's port"), child }
}

/// The trace's calls on `name`: the call's name of each line that mentions it.
fn calls_on(trace: &Path, name: &str) -> Vec<String> {
    std::fs::read_to_string(trace)
        .unwrap()
        .lines()
        .filter(|l| l.contains(name))
        .map(|l| {
            let mut t = l.split_whitespace().skip(2);
            let first = t.next().unwrap_or("");
            let call = if first == "<..." { t.next().unwrap_or("") } else { first };
            call.split('(').next().unwrap_or("").to_string()
        })
        .collect()
}

#[cfg(feature = "object")]
#[test]
fn object_requests_over_http_are_recorded_with_their_responses_and_never_a_secret() {
    let m = crate::object::minio("object_requests_over_http_are_recorded_with_their_responses_and_never_a_secret");
    let d = tmp("http");
    let data = d.join("data");
    std::fs::create_dir(&data).unwrap();
    std::fs::write(d.join("obj"), vec![7u8; 4096]).unwrap();
    assert!(crate::object::curl(&m, "/bench/obj", &["-T", s(&d.join("obj"))]).status.success());
    // the credentials in a file of curl's, so neither the command line nor the environment
    // (both in the trace and the record) holds them: only the requests' heads could
    let cfg = d.join("curl.cfg");
    std::fs::write(&cfg, format!("user = \"{}:{}\"\naws-sigv4 = \"aws:amz:us-east-1:s3\"\nsilent\nfail\n", crate::object::USER, m.secret)).unwrap();
    let out = d.join("cap");
    let script = format!("curl -K {cfg} -r 0-99 -o {part} {url}/bench/obj && curl -K {cfg} -I -o /dev/null {url}/bench/obj", cfg = s(&cfg), part = s(&data.join("part")), url = m.url);
    let endpoint = format!("{}/bench", m.url);
    let mut args = vec!["--root", s(&data), "--endpoint", &endpoint, "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));

    let rec = record(&out);
    let r = &rec["requests"];
    assert_eq!(r["source"], "shim", "{r}");
    assert!(r["library"]["path"].as_str().unwrap().ends_with("libaeiou_capture.so") && r["library"]["sha256"].as_str().unwrap().len() == 64, "{r}");
    assert_eq!((r["requests"].as_u64(), r["answered"].as_u64(), r["log"]["dropped"].as_u64(), r["log"]["torn"].as_u64()), (Some(2), Some(2), Some(0), Some(0)), "{r}");
    // sh and both curls loaded the library; every process the trace saw begin did
    assert!(r["processes"]["reached"].as_u64().unwrap() >= 3, "{r}");
    assert_eq!(r["processes"]["not_reached"], serde_json::json!([]), "{r}");
    assert!(rec["not_seen"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().starts_with("object-store requests of clients the library does not reach")), "{}", rec["not_seen"]);

    let (head, reqs) = requests(&out);
    assert_eq!((head["aeiou_requests"].as_u64(), head["requests"].as_u64()), (Some(1), Some(2)));
    // by method, not position: the requests are in the order of their wall-clock starts, and a
    // host whose clock is stepped (WSL2 follows its host's) can put the second curl's first
    let get = reqs.iter().find(|r| r["method"] == "GET").unwrap_or_else(|| panic!("no GET: {reqs:?}"));
    let headr = reqs.iter().find(|r| r["method"] == "HEAD").unwrap_or_else(|| panic!("no HEAD: {reqs:?}"));
    assert_eq!((get["method"].as_str(), get["target"].as_str(), get["via"].as_str(), get["status"].as_u64()), (Some("GET"), Some("/bench/obj"), Some("socket"), Some(206)), "{get}");
    assert_eq!(get["request"]["range"], "bytes=0-99", "{get}");
    assert_eq!(get["response"]["content-range"], "bytes 0-99/4096", "{get}");
    assert_eq!(get["peer"], m.url.trim_start_matches("http://"), "{get}");
    assert!(get["end"].as_f64().unwrap() >= get["start"].as_f64().unwrap());
    assert_eq!(headr["status"].as_u64(), Some(200), "{headr}");
    assert!(headr["pid"] != get["pid"], "two curls, two processes");

    // the request's secrets are in none of the capture's own files
    for f in ["requests.jsonl", "requests.bin", "capture.json"] {
        let text = String::from_utf8_lossy(&std::fs::read(out.join(f)).unwrap()).into_owned();
        for secret in [m.secret.as_str(), "Signature=", "AWS4-HMAC-SHA256", "x-amz-content-sha256"] {
            assert!(!text.contains(secret), "{secret} in {f}");
        }
    }
    // the library's own calls in the trace: its start's, and the environment execve shows
    let calls = calls_on(&out.join("trace.txt"), "requests.bin");
    assert!(calls.iter().all(|c| ["openat", "fstat", "newfstatat", "mmap", "close", "execve"].contains(&c.as_str())), "{calls:?}");
    assert!(calls.iter().filter(|c| *c == "mmap").count() >= 3, "{calls:?}");

    // the anchors, at the start and the end, refused by the store and logged by it
    let anchors = rec["anchors"].as_array().unwrap();
    assert_eq!(anchors.len(), 2, "{anchors:?}");
    for (a, when) in anchors.iter().zip(["start", "end"]) {
        assert!(a["target"].as_str().unwrap().starts_with("/bench/aeiou-anchor-") && a["target"].as_str().unwrap().ends_with(when), "{a}");
        assert_eq!(a["status"], 403, "{a}");
        assert!(a["received"].as_f64().unwrap() >= a["sent"].as_f64().unwrap());
    }
    assert!(anchors[0]["received"].as_f64().unwrap() <= get["start"].as_f64().unwrap() && anchors[1]["sent"].as_f64().unwrap() >= headr["end"].as_f64().unwrap());

    // the readers take the directory: its requests for a bucket's root, its trace for a directory's
    let metrics = |root: &str| Command::new(bin()).args(["metrics", s(&out), "--root", root]).output().unwrap();
    let o = metrics("bench");
    assert!(o.status.success(), "{}", err(&o));
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["total"]["bytes_read"], 100, "{}", doc["total"]);
    assert_eq!(doc["notes"]["lanes"], "one per client thread (pid/tid)", "{}", doc["notes"]);
    let o = metrics(s(&data));
    assert!(o.status.success(), "{}", err(&o));
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["total"]["bytes_written"], 100, "{}", doc["total"]);
    let o = Command::new(bin()).args(["export", s(&out), "--root", "bench", "-o", s(&d.join("x.trace"))]).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
    let o = Command::new(bin()).args(["metrics", s(&out), "--root", "bench", "--root", "/x"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", err(&o));
    assert!(err(&o).contains("a capture directory's roots are all directories (its trace.txt) or all one bucket (its requests.jsonl)"), "{}", err(&o));
}

#[cfg(feature = "object")]
#[test]
fn requests_over_tls_are_seen_through_a_shared_libssl_and_anchored_over_https() {
    let d = tmp("tls");
    let (cert, key) = (d.join("cert.pem"), d.join("key.pem"));
    let o = Command::new("openssl").args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-days", "1", "-keyout", s(&key), "-out", s(&cert)]).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
    let www = d.join("www");
    std::fs::create_dir(&www).unwrap();
    std::fs::write(www.join("f"), b"hello").unwrap();
    let srv = server(&www, Some((&cert, &key)));
    let url = format!("https://127.0.0.1:{}", srv.port);
    let out = d.join("cap");
    let script = format!("curl -sk -o /dev/null {url}/f");
    let mut args = vec!["--endpoint", &url, "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let (_, reqs) = requests(&out);
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    let q = &reqs[0];
    assert_eq!((q["via"].as_str(), q["method"].as_str(), q["target"].as_str(), q["status"].as_u64()), (Some("ssl"), Some("GET"), Some("/f"), Some(200)), "{q}");
    assert_eq!(q["response"]["content-length"], "5", "{q}");
    // the descriptor under the SSL connection, and the peer its connect named
    assert!(q["fd"].as_i64().unwrap() >= 0 && q["peer"] == format!("127.0.0.1:{}", srv.port), "{q}");
    let rec = record(&out);
    for a in rec["anchors"].as_array().unwrap() {
        assert_eq!(a["status"], 404, "{a}");
    }
}

#[test]
fn a_full_log_counts_what_it_dropped_and_a_process_the_library_missed_is_named() {
    let d = tmp("full");
    let www = d.join("www");
    std::fs::create_dir(&www).unwrap();
    let srv = server(&www, None);
    let url = format!("http://127.0.0.1:{}", srv.port);
    let out = d.join("cap");
    let script = format!("for i in $(seq 40); do curl -s -o /dev/null {url}/www/o; done");
    let mut args = vec!["--endpoint", &url, "--requests-buffer", "8KiB", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let rec = record(&out);
    let r = &rec["requests"];
    assert_eq!(r["log"]["capacity"], 8192, "{r}");
    assert!(r["log"]["dropped"].as_u64().unwrap() > 0 && r["requests"].as_u64().unwrap() < 40, "{r}");
    // cut to what was recorded
    assert_eq!(std::fs::metadata(out.join("requests.bin")).unwrap().len(), r["log"]["used"].as_u64().unwrap());
    // the processes' own records were dropped with the rest: which the library missed is unknown
    assert!(r["processes"]["not_reached"].is_null() && r["processes"]["not_reached_unknown"].as_str().unwrap().contains("the log was full"), "{r}");
    assert!(err(&o).contains("WARNING: the request log was full: "), "{}", err(&o));
    // said by the record, by the file itself, and by each reader, in its document too
    assert_eq!((r["complete"].as_bool(), rec["complete"].as_bool()), (Some(false), Some(true)), "{r}");
    let (head, _) = requests(&out);
    for why in [&r["incomplete_because"], &head["incomplete_because"]] {
        assert!(why[0].as_str().unwrap().contains("of the request log dropped"), "{why}");
    }
    let metrics = d.join("m.json");
    for (cmd, notes) in [("metrics", "/notes"), ("digest", "/notes"), ("digest", "/metrics/notes")] {
        let more: &[&str] = if cmd == "digest" { &["--no-questions"] } else { &[] };
        let o = Command::new(bin()).args([cmd, s(&out), "--root", "www"]).args(more).args(["-o", s(&metrics)]).output().unwrap();
        assert!(o.status.success() && err(&o).contains("its requests are incomplete: "), "{cmd}: {}", err(&o));
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(&metrics).unwrap()).unwrap();
        assert!(doc.pointer(notes).unwrap()["capture_incomplete"].as_str().unwrap().contains("dropped"), "{cmd}: {}", doc.pointer(notes).unwrap());
    }
    let o = Command::new(bin()).args(["compare", s(&metrics), s(&metrics)]).output().unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).contains("WARNING: B is of an incomplete capture: "), "{}", String::from_utf8_lossy(&o.stdout));
    // a plain server answers the anchor's HEAD of a name it does not have
    assert_eq!(rec["anchors"][0]["status"], 404, "{}", rec["anchors"]);

    let out = d.join("cap2");
    let script = format!("curl -s -o /dev/null {url}/; env -u LD_PRELOAD curl -s -o /dev/null {url}/; env -u LD_PRELOAD true");
    let mut args = vec!["--endpoint", &url, "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let r = &record(&out)["requests"];
    let missed = r["processes"]["not_reached"].as_array().unwrap();
    // one that made no connection is told of in the record alone
    let missed: Vec<(&str, bool)> = missed.iter().map(|m| (m["exe"].as_str().unwrap().rsplit('/').next().unwrap(), m["connected"].as_bool().unwrap())).collect();
    assert_eq!(missed, [("curl", true), ("true", false)]);
    assert!(err(&o).contains("WARNING: 1 process(es) began without the library"), "{}", err(&o));
    assert_eq!((r["requests"].as_u64(), r["complete"].as_bool()), (Some(1), Some(true)), "{r}");
    // and so does every reader, whose document leaves the capture's directory; the root path's object
    // is no request of a bucket's, so a log of one is put there
    let q = out.join("requests.jsonl");
    let text = std::fs::read_to_string(&q).unwrap().replace("\"target\":\"/\"", "\"target\":\"/b/k\"");
    std::fs::write(&q, text).unwrap();
    for (cmd, notes) in [("metrics", "/notes"), ("export", "/notes"), ("digest", "/metrics/notes")] {
        let f = d.join(cmd);
        let o = Command::new(bin()).args([cmd, s(&q), "--root", "b", "-o", s(&f)]).stdin(Stdio::null()).output().unwrap();
        let all = err(&o) + &String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success() && all.contains("WARNING: 1 process(es) began without the library") && all.matches("began without").count() == 1, "{cmd}: {all}");
        let text = std::fs::read_to_string(&f).unwrap();
        let doc: Value = serde_json::from_str(if cmd == "export" { text.lines().next().unwrap() } else { &text }).unwrap();
        assert!(doc.pointer(notes).unwrap()["processes_not_reached"].as_str().is_some_and(|w| w.contains("/curl") && !w.contains("/true")), "{cmd}: {doc}");
    }
}

/// The log's blocks are reserved before the command starts, so a full disk can never reach the
/// application through its mapping (SIGBUS): the `space` check counts them, and with it waived
/// the reservation itself refuses, nothing started and no log left.
#[test]
fn a_log_the_disk_cannot_hold_is_refused_before_the_command_starts() {
    let d = tmp("space");
    let (out, ran) = (d.join("cap"), d.join("ran"));
    let mut args = vec!["--requests", "shim", "--endpoint", "s3://b", "--requests-buffer", "4000000GiB", "-o", s(&out)];
    args.extend(WAIVE);
    let run = |more: &[&str]| {
        let o = capture(&[&args[..], more, &["--", "touch", s(&ran)]].concat());
        assert!(!o.status.success() && !ran.exists(), "{}", err(&o));
        err(&o)
    };
    let e = run(&[]);
    assert!(e.contains("a check failed; nothing was started") && e.contains("(the request log's --requests-buffer in it)"), "{e}");
    let e = run(&["--accept", "space"]);
    assert!(e.contains("(--requests-buffer) could not be reserved, so nothing was started") && e.contains("No space left on device"), "{e}");
    assert!(!out.join("requests.bin").exists());
}

#[test]
fn requests_none_records_none_and_bad_values_are_usage_errors() {
    let d = tmp("none");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let mut args = vec!["--root", s(&root), "--endpoint", "s3://bucket/p", "--requests", "none", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "true"]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let rec = record(&out);
    assert_eq!(rec["requests"]["source"], "none", "{}", rec["requests"]);
    assert!(!out.join("requests.bin").exists() && !out.join("requests.jsonl").exists());
    assert!(rec["anchors"][0]["not_sent"].as_str().unwrap().contains("names no HTTP host"), "{}", rec["anchors"]);
    // no --endpoint: none unless asked
    let out2 = d.join("cap2");
    let mut args = vec!["--root", s(&root), "-o", s(&out2)];
    args.extend(WAIVE);
    args.extend(["--", "true"]);
    assert!(capture(&args).status.success());
    assert_eq!(record(&out2)["requests"]["source"], "none");
    assert_eq!(record(&out2)["anchors"], serde_json::json!([]));

    for (bad, want) in [(["--requests", "frob"], "invalid value 'frob' for '--requests <MODE>'"), (["--requests-buffer", "1TB"], "--requests-buffer 1TB: the unit is KiB, MiB, or GiB")] {
        let out3 = d.join("cap3");
        let mut args = vec!["--root", s(&root), "-o", s(&out3)];
        args.extend(bad);
        args.extend(["--", "true"]);
        let o = capture(&args);
        assert_eq!(o.status.code(), Some(2), "{}", err(&o));
        assert!(err(&o).contains(want), "{want}: {}", err(&o));
    }
}

/// `from` copied into `dir`, by a process of its own: a descriptor of this one's open to write a
/// program, held a moment by another test's fork, would make its `exec` fail (ETXTBSY).
fn copied(from: &Path, dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    assert!(Command::new("cp").args([from, dir]).status().unwrap().success());
    dir.join(from.file_name().unwrap())
}

#[test]
fn a_binary_without_its_library_fails_the_requests_check_unless_it_is_waived() {
    let d = tmp("nolib");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let lone = copied(Path::new(bin()), &d.join("bin"));
    let run = |out: &Path, extra: &[&str]| {
        Command::new(&lone).arg("capture").args(["--root", s(&root), "--endpoint", "s3://bucket", "-o", s(out)]).args(WAIVE).args(extra).args(["--", "true"]).output().unwrap()
    };
    let o = run(&d.join("cap"), &[]);
    assert_eq!(o.status.code(), Some(1), "{}", err(&o));
    assert!(err(&o).contains("requests") && err(&o).contains("FAILED") && err(&o).contains("libaeiou_capture.so is not beside"), "{}", err(&o));
    assert!(!d.join("cap").exists());
    let o = run(&d.join("cap"), &["--accept", "requests"]);
    assert!(o.status.success(), "{}", err(&o));
    let r = &record(&d.join("cap"))["requests"];
    assert_eq!(r["source"], "none", "{r}");
    assert!(r["why"].as_str().unwrap().contains("waived"), "{r}");
}

/// The dynamic loader splits `LD_PRELOAD` at spaces and colons: a library under such a path
/// would not be loaded, and the capture would record no request.
#[test]
fn a_library_whose_path_ld_preload_cannot_say_fails_the_requests_check() {
    let d = tmp("path");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let library = Path::new(bin()).parent().unwrap().join("deps/libaeiou_capture.so");
    for name in ["sp ace", "co:lon"] {
        let release = d.join(name);
        let tool = copied(Path::new(bin()), &release.join("bin"));
        copied(&library, &release.join("lib"));
        let out = d.join(format!("{name}.cap"));
        let run = |extra: &[&str]| Command::new(&tool).arg("capture").args(["--root", s(&root), "--endpoint", "s3://bucket", "-o", s(&out)]).args(WAIVE).args(extra).args(["--", "true"]).output().unwrap();
        let o = run(&[]);
        assert_eq!(o.status.code(), Some(1), "{}", err(&o));
        assert!(err(&o).contains("FAILED") && err(&o).contains("at a space or a colon"), "{}", err(&o));
        assert!(!out.exists());
        // waived, it runs without the library, and says so
        let o = run(&["--accept", "requests"]);
        assert!(o.status.success() && !err(&o).contains("cannot be preloaded"), "{}", err(&o));
        assert_eq!(record(&out)["requests"]["source"], "none");
    }
}

/// A PUT sent with `Expect: 100-continue` is answered by the response after the `100 Continue`,
/// whether the two arrive apart (`/apart/`) or in one read (`/together/`).
#[test]
fn a_put_that_waits_for_100_continue_is_answered_by_its_final_response() {
    let d = tmp("expect");
    let data = d.join("data");
    std::fs::create_dir(&data).unwrap();
    std::fs::write(d.join("obj"), vec![7u8; 100]).unwrap();
    let script = r#"import socket
s = socket.create_server(('127.0.0.1', 0))
print(s.getsockname()[1], flush=True)
first = b'HTTP/1.1 100 Continue\r\n\r\n'
last = b'HTTP/1.1 200 OK\r\nETag: "e"\r\nContent-Length: 0\r\n\r\n'
while True:
    c, _ = s.accept()
    b = b''
    while b'\r\n\r\n' not in b:
        b += c.recv(65536)
    if b'/together/' in b:
        c.sendall(first + last)
    else:
        c.sendall(first)
        n = 0
        while n < 100:
            n += len(c.recv(65536)) or 100
        c.sendall(last)
    while c.recv(65536):
        pass
    c.close()
"#;
    let mut child = Command::new("python3").args(["-c", script]).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().expect("python3");
    let mut line = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let srv = Server { port: line.trim().parse().expect("the server's port"), child };
    let out = d.join("cap");
    let put = |k: &str| format!("curl -s -H 'Expect: 100-continue' -T {} http://127.0.0.1:{}/b/{k}/x", s(&d.join("obj")), srv.port);
    let script = format!("{} && {}", put("apart"), put("together"));
    let mut args = vec!["--root", s(&data), "--requests", "shim", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let (_, reqs) = requests(&out);
    assert_eq!(reqs.len(), 2, "{reqs:?}");
    for q in &reqs {
        assert_eq!((q["method"].as_str(), q["request"]["expect"].as_str(), q["status"].as_u64(), q["response"]["etag"].as_str()), (Some("PUT"), Some("100-continue"), Some(200), Some("\"e\"")), "{q}");
    }
    assert_eq!(record(&out)["requests"]["responses_unpaired"], 0);
}

/// A client that retries on a new connection the request its last one left unanswered, eight
/// times over, each connection on the descriptor the last one had: over HTTP, over TLS on a
/// socket, and over TLS through memory buffers, as asyncio does, which has no descriptor. Every
/// answer, its ETag the key asked for, is its own request's.
#[test]
fn an_answer_is_its_own_request_s_after_one_left_unanswered_on_another_connection() {
    let d = tmp("retry");
    let data = d.join("data");
    std::fs::create_dir(&data).unwrap();
    let (cert, key) = (d.join("cert.pem"), d.join("key.pem"));
    let o = Command::new("openssl").args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-days", "1", "-keyout", s(&key), "-out", s(&cert)]).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
    let client = d.join("client.py");
    std::fs::write(
        &client,
        r#"import socket, ssl, sys, threading
how = sys.argv[1]
srv = socket.create_server(('127.0.0.1', 0))
if how != 'http':
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(sys.argv[2], sys.argv[3])
def serve():
    while True:
        c, _ = srv.accept()
        try:
            if how != 'http':
                c = ctx.wrap_socket(c, server_side=True)
            while True:
                b = c.recv(65536)
                if not b or b'/dead' in b:
                    break
                c.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: ' + b.split(b' ')[1] + b'\r\n\r\n')
        except OSError:
            pass
        c.close()
threading.Thread(target=serve, daemon=True).start()
cctx = ssl._create_unverified_context()
class Buffers:
    def __init__(self, s):
        self.s, self.i, self.o = s, ssl.MemoryBIO(), ssl.MemoryBIO()
        self.t = cctx.wrap_bio(self.i, self.o)
        self.run(self.t.do_handshake)
    def run(self, f, *a):
        while True:
            try:
                r = f(*a)
                self.s.sendall(self.o.read())
                return r
            except ssl.SSLWantReadError:
                self.s.sendall(self.o.read())
                b = self.s.recv(65536)
                self.i.write(b) if b else self.i.write_eof()
    def sendall(self, b): self.run(self.t.write, b)
    def recv(self, n): return self.run(self.t.read, n)
    def close(self):
        del self.t
        self.s.close()
def go(keys):
    c = socket.create_connection(srv.getsockname())
    c = {'http': lambda: c, 'tls': lambda: cctx.wrap_socket(c), 'buffers': lambda: Buffers(c)}[how]()
    for k in keys:
        c.sendall(b'GET /%s HTTP/1.1\r\nHost: h\r\n\r\n' % k.encode())
        try:
            r = c.recv(65536)
        except OSError:
            r = b''
        assert (b'ETag: /' + k.encode() in r) == ('dead' not in k), (k, r)
    c.close()
for i in range(8):
    go(['dead%d' % i])
    go(['a%d' % i, 'b%d' % i])
"#,
    )
    .unwrap();
    for how in ["http", "tls", "buffers"] {
        let out = d.join(how);
        let mut args = vec!["--root", s(&data), "--requests", "shim", "-o", s(&out)];
        args.extend(WAIVE);
        args.extend(["--", "python3", s(&client), how, s(&cert), s(&key)]);
        let o = capture(&args);
        assert!(o.status.success(), "{how}: {}", err(&o));
        let (_, reqs) = requests(&out);
        assert_eq!(reqs.len(), 24, "{how}: {reqs:?}");
        for q in &reqs {
            let target = q["target"].as_str().unwrap();
            assert_eq!(q["response"]["etag"].as_str(), (!target.starts_with("/dead")).then_some(target), "{how}: {q}");
        }
        assert_eq!(record(&out)["requests"]["responses_unpaired"], 0, "{how}");
    }
}

/// `script`, a Python program of its own server and client, captured: the record, its requests
/// in the order sent, and what the capture printed. The script finds `answer(conn)`, a loop
/// that reads requests of `conn` and answers each with its target as the ETag, and the length
/// its target ends in.
fn python(tag: &str, script: &str, more: &[&str]) -> (crate::common::TempDir, Value, Vec<Value>, String) {
    let d = tmp(tag);
    let data = d.join("data");
    std::fs::create_dir(&data).unwrap();
    let prog = d.join("prog.py");
    let common = r#"import http.client, os, re, socket, sys, threading, time
srv = socket.create_server(('127.0.0.1', 0)); port = srv.getsockname()[1]
def head(target, how=b'200 OK', n=None):
    n = int(re.search(rb'(\d*)$', target).group(1) or 0) if n is None else n
    return b'HTTP/1.1 ' + how + b'\r\nETag: "' + target + b'"\r\nContent-Length: %d\r\n\r\n' % n
def answer(c):
    b = b''
    while True:
        while b'\r\n\r\n' not in b:
            g = c.recv(65536)
            if not g: return
            b += g
        h, b = b.split(b'\r\n\r\n', 1)
        method, target = h.split(b' ')[:2]
        m = re.search(rb'(?i)content-length: *(\d+)', h)
        n = int(m.group(1)) if m else 0
        while len(b) < n: b += c.recv(65536)
        b = b[n:]
        r = head(target)
        c.sendall(r if method == b'HEAD' else r + b'y' * int(re.search(rb'Length: (\d+)', r).group(1)))
"#;
    std::fs::write(&prog, format!("{common}{script}")).unwrap();
    let out = d.join("cap");
    let mut args = vec!["--root", s(&data), "--requests", "shim", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(more);
    args.extend(["--", "timeout", "60", "python3", s(&prog)]);
    let o = capture(&args);
    assert!(o.status.success(), "{}", err(&o));
    let (rec, q) = (record(&out), requests(&out).1);
    (d, rec, q, err(&o))
}

/// Each request's target, and its answer's, by the ETag.
fn answers(q: &[Value]) -> Vec<(&str, Option<&str>)> {
    q.iter().map(|q| (q["target"].as_str().unwrap(), q["response"]["etag"].as_str().map(|e| e.trim_matches('"')))).collect()
}

/// An object whose bytes are a request's, sent after its head as Python's `http.client` does, and
/// one whose bytes are an answer's, read after its head: neither is a request nor an answer, and
/// every later answer on the connection is its own request's.
#[test]
fn an_object_whose_bytes_look_like_a_request_is_none() {
    let script = r#"def serve():
    while True: threading.Thread(target=answer, args=(srv.accept()[0],), daemon=True).start()
threading.Thread(target=serve, daemon=True).start()
c = http.client.HTTPConnection('127.0.0.1', port)
for body in (b'GET /index.html HTTP/1.1\r\nHost: x\r\n\r\n', iter([b'x', b'PUT /in/chunk HTTP/1.1\r\n\r\n'])):
    c.request('PUT', '/b/up', body=body, headers={} if isinstance(body, bytes) else {'Content-Length': '27'})
    c.getresponse().read()
for n in (1000, 2000, 3000):
    c.request('GET', f'/b/obj-{n}'); c.getresponse().read()
"#;
    let (_d, rec, q, _) = python("inbody", script, &[]);
    let want: Vec<(&str, Option<&str>)> = ["/b/up", "/b/up", "/b/obj-1000", "/b/obj-2000", "/b/obj-3000"].map(|t| (t, Some(t))).to_vec();
    assert_eq!(answers(&q), want, "{rec}");
    assert_eq!((rec["requests"]["heads_in_bodies"].as_u64(), rec["requests"]["responses_unpaired"].as_u64()), (Some(2), Some(0)), "{}", rec["requests"]);
}

/// Requests pipelined in one write and answered in one read are each seen; a request, or an
/// answer, that comes a byte at a time is not, which is counted and said, and the answers after
/// it are still their own requests'.
#[test]
fn a_head_the_library_cannot_see_is_said_and_shifts_no_other_s_answer() {
    let script = r#"def serve():
    for _ in range(2): threading.Thread(target=answer, args=(srv.accept()[0],), daemon=True).start()
threading.Thread(target=serve, daemon=True).start()
req = lambda *names: b''.join(b'GET /b/%s HTTP/1.1\r\nHost: h\r\n\r\n' % n for n in names)
def whole(c, name, by=65536):
    want = len(head(b'/b/' + name)) + int(re.search(rb'(\d*)$', name).group(1) or 0); got = 0
    while got < want: got += len(c.recv(min(by, want - got)))
c = socket.create_connection(('127.0.0.1', port))
c.sendall(req(b'p-10', b'q-20', b'r-30')); time.sleep(0.3)
want = sum(len(head(b'/b/' + n)) + k for n, k in ((b'p-10', 10), (b'q-20', 20), (b'r-30', 30)))
assert len(c.recv(65536)) == want
for name, sent, read in ((b's-5', 99, 1), (b't-6', 99, 65536), (b'u-7', 1, 65536), (b'v-8', 99, 65536)):
    r = req(name)
    for i in range(0, len(r), sent): c.sendall(r[i:i + sent])
    whole(c, name, read)
"#;
    let (_d, rec, q, said) = python("unseen", script, &[]);
    let t = |k: &'static str| (k, Some(k));
    assert_eq!(answers(&q), [t("/b/p-10"), t("/b/q-20"), t("/b/r-30"), ("/b/s-5", None), t("/b/t-6"), t("/b/v-8")], "{}", rec["requests"]);
    let r = &rec["requests"];
    assert_eq!((r["answers_not_seen"].as_u64(), r["requests_not_seen"].as_u64(), r["responses_unpaired"].as_u64()), (Some(1), Some(1), Some(1)), "{r}");
    assert!(said.contains("WARNING: requests.jsonl: 1 answer(s) whose head was not seen"), "{said}");
}

/// botocore's way with a PUT sent with `Expect: 100-continue` (`awsrequest.py`): its status line
/// read from an unbuffered file, a byte a call, and, where that is no `100`, the rest of the
/// answer from a buffered one. Over HTTP and through a shared libssl, one connection each: an
/// empty object's 200, a 403 and a 503 before the body, whose own bytes look like an answer, a
/// `100` and then the answer, and an answer that arrives a byte at a time; every one is its own
/// request's, a GET's after them too, and the export makes the empty object.
#[test]
fn an_answer_botocore_reads_a_byte_at_a_time_is_its_request_s() {
    let script = r#"import ssl, subprocess
crt, key = [os.path.join(os.path.dirname(os.path.abspath(__file__)), n) for n in ('c.pem', 'k.pem')]
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost', '-days', '1', '-keyout', key, '-out', crt], check=True, capture_output=True)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
fake = b'HTTP/1.1 299 no\r\n\r\n'
def serve(c):
    f = c.makefile('rb')
    while line := f.readline():
        target = line.split()[1]; n = 0
        while (h := f.readline()) != b'\r\n':
            if h.lower().startswith(b'content-length:'): n = int(h.split(b':')[1])
        if b'/go' in target: c.sendall(b'HTTP/1.1 100 Continue\r\n\r\n'); f.read(n)
        if b'/no' in target: r = head(target, target[-3:] + b' No', len(fake)) + fake
        elif b'/get' in target: r = head(target, n=100000 * len(fake)) + fake * 100000
        else: r = head(target, n=0)
        for i in range(0, len(r), 1 if b'slow' in target else len(r)): c.sendall(r[i:i + 1] if b'slow' in target else r)
def accept():
    for i in range(2):
        c = srv.accept()[0]; c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        serve(ctx.wrap_socket(c, server_side=True) if i else c)
threading.Thread(target=accept, daemon=True).start()
for tls in (False, True):
    s = socket.create_connection(('127.0.0.1', port))
    if tls: s = ssl._create_unverified_context().wrap_socket(s)
    for name, body in (('_SUCCESS', b''), ('no-403', b'x' * 50), ('go', b'x' * 50), ('no-503', b'x' * 50), ('slow', b''), ('go-slow', b'x' * 50), ('last', b'')):
        s.sendall(f'PUT /b/{name}{int(tls)} HTTP/1.1\r\nHost: h\r\nExpect: 100-continue\r\nContent-Length: {len(body)}\r\n\r\n'.replace('no-4031', 'no1-403').replace('no-5031', 'no1-503').replace('no-4030', 'no0-403').replace('no-5030', 'no0-503').encode())
        raw = s.makefile('rb', 0); line = raw.readline()
        if b' 100 ' in line:
            while raw.readline() != b'\r\n': pass
            s.sendall(body)
        # a byte a read: several that came together on a busy host would be a head cut in two
        raw.close(); f = s.makefile('rb', 0 if 'slow' in name else -1)
        if b' 100 ' in line: f.readline()
        n = 0
        while (h := f.readline()) != b'\r\n':
            if h.startswith(b'Content-Length:'): n = int(h.split(b':')[1])
        assert len(f.read(n)) == n; f.close()
    s.sendall(f'GET /b/get{int(tls)} HTTP/1.1\r\nHost: h\r\n\r\n'.encode()); f = s.makefile('rb')
    while f.readline() != b'\r\n': pass
    assert len(f.read(100000 * len(fake))) == 100000 * len(fake)
    f.close(); s.close()
"#;
    let (d, rec, q, _) = python("bytewise", script, &[]);
    let names: Vec<String> = (0..2).flat_map(|t| [format!("/b/_SUCCESS{t}"), format!("/b/no{t}-403"), format!("/b/go{t}"), format!("/b/no{t}-503"), format!("/b/slow{t}"), format!("/b/go-slow{t}"), format!("/b/last{t}"), format!("/b/get{t}")]).collect();
    let want: Vec<(&str, Option<&str>)> = names.iter().map(|n| (n.as_str(), Some(n.as_str()))).collect();
    assert_eq!(answers(&q), want, "{}", rec["requests"]);
    for q in &q {
        let (t, status) = (q["target"].as_str().unwrap(), q["status"].as_u64().unwrap());
        assert_eq!(status, if t.ends_with("-403") { 403 } else if t.ends_with("-503") { 503 } else { 200 }, "{q}");
        assert_eq!((q["truncated"].as_bool(), q["via"].as_str()), (Some(false), Some(if t.ends_with('1') || t.contains('1') { "ssl" } else { "socket" })), "{q}");
    }
    let r = &rec["requests"];
    assert_eq!(["unanswered", "responses_unpaired", "heads_cut", "answers_not_seen", "requests_not_seen"].map(|k| r[k].as_u64()), [Some(0); 5], "{r}");
    let out = d.join("t.jsonl");
    let o = Command::new(bin()).args(["export", s(&d.join("cap")), "--root", "b", "-o", s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", err(&o));
    let head: Value = serde_json::from_str(std::fs::read_to_string(&out).unwrap().lines().next().unwrap()).unwrap();
    assert!(head["creates"].as_array().unwrap().iter().any(|c| c == "_SUCCESS0"), "{head}");
}

/// A program with two clients, one whose requests the library reads and one with TLS of its own
/// to the same server (RC13: a Python job that lists with boto3 and reads with pyarrow was called
/// whole, without its reads): the capture says what it did not see, and every reader repeats it.
/// Without the second the same program's capture is whole, whatever else it connects to: a pool's
/// connection never used, one refused, another server over TLS of its own, a store of `torchrun`'s
/// that is no HTTP, and asyncio, whose TLS is in memory.
#[test]
fn a_client_with_tls_of_its_own_beside_one_that_is_seen_makes_the_requests_incomplete() {
    let script = r#"import asyncio, ssl, subprocess
crt, key = [os.path.join(os.path.dirname(os.path.abspath(__file__)), n) for n in ('c.pem', 'k.pem')]
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost', '-days', '1', '-keyout', key, '-out', crt], check=True, capture_output=True)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
def quiet(c):
    try: answer(ctx.wrap_socket(c, server_side=True) if c.recv(1, socket.MSG_PEEK) == b'\x16' else c)
    except (OSError, ValueError, AttributeError): pass
def serve(l):
    while True: threading.Thread(target=quiet, args=(l.accept()[0],), daemon=True).start()
logs = socket.create_server(('127.0.0.1', 0))
for l in (srv, logs): threading.Thread(target=serve, args=(l,), daemon=True).start()
data = b'\x17\x03\x03\x01\x2c' + b'x' * 300
def hello():
    i, o = ssl.MemoryBIO(), ssl.MemoryBIO()
    try: ssl._create_unverified_context().wrap_bio(i, o, server_hostname='localhost').do_handshake()
    except ssl.SSLWantReadError: return o.read()
def own(to, *sent):
    s = socket.create_connection(to)
    for b in sent: s.sendall(b)
    return s
store, other = srv.getsockname(), logs.getsockname()
c = http.client.HTTPSConnection(*store, context=ssl._create_unverified_context())
c.request('GET', '/b/seen-10'); c.getresponse().read()
c = http.client.HTTPConnection(*store); c.request('GET', '/b/plain-10'); c.getresponse().read()
done = b'\x14\x03\x03\x00\x01\x01\x17\x03\x03\x00\x45' + b'f' * 69
keep = [own(store), own(store, hello()), own(store, hello(), done), own(other, hello(), done, data), own(other, b'\x00\x05store')]
try: socket.create_connection(('127.0.0.1', 1))
except OSError: pass
async def read():
    for i in range(2):
        r, w = await asyncio.open_connection(*store, ssl=ssl._create_unverified_context())
        w.write(f'GET /b/async{i}-10 HTTP/1.1\r\nHost: {store[0]}:{store[1]}\r\n\r\n'.encode()); await w.drain()
        await r.readuntil(b'\r\n\r\n'); await r.readexactly(10); w.close()
asyncio.run(read())
"#;
    let want: Vec<(&str, Option<&str>)> = ["/b/seen-10", "/b/plain-10", "/b/async0-10", "/b/async1-10"].map(|t| (t, Some(t))).to_vec();
    let (_d, rec, q, said) = python("whole", script, &[]);
    let r = &rec["requests"];
    assert_eq!((answers(&q), r["complete"].as_bool()), (want.clone(), Some(true)), "{r}");
    let c = r["connections_not_seen"].as_array().unwrap();
    assert!(c.len() == 1 && c[0]["connections"] == 1 && c[0]["store"] == false, "{r}");
    assert!(said.contains("note: what was sent on 1 connection(s) to others than the store was not seen") && !said.contains("WARNING: requests.jsonl"), "{said}");

    let more = format!("{script}keep += [own(store, hello(), done + data), own(store, hello(), done, data)]\n");
    let (d, rec, q, said) = python("own", &more, &[]);
    let r = &rec["requests"];
    assert_eq!((answers(&q), r["complete"].as_bool()), (want, Some(false)), "{r}");
    assert!(r["connections_not_seen"].as_array().unwrap().iter().any(|c| c["connections"] == 2 && c["store"] == true), "{r}");
    assert!(said.contains("WARNING: requests.jsonl: the requests on 2 connection(s) to the store were not seen"), "{said}");
    for (cmd, more) in [("metrics", &[][..]), ("digest", &["--no-questions"][..])] {
        let o = Command::new(bin()).args([cmd, s(&d.join("cap")), "--root", "b"]).args(more).args(["-o", s(&d.join("out.json"))]).output().unwrap();
        assert!(o.status.success() && err(&o).contains("its requests are incomplete: the requests on 2 connection(s) to the store"), "{cmd}: {}", err(&o));
    }
}

/// A program that looks at the beginning of an object and closes the connection, over HTTP and
/// through a shared libssl, took what it read and not the object (RC13: five looks of 1000 bytes at
/// an object of 64 MiB were 320 MiB read); one read whole, and one a child's exit closes too, are whole.
#[test]
fn an_object_closed_early_counts_what_came_of_it() {
    let script = r#"import ssl, subprocess
crt, key = [os.path.join(os.path.dirname(os.path.abspath(__file__)), n) for n in ('c.pem', 'k.pem')]
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost', '-days', '1', '-keyout', key, '-out', crt], check=True, capture_output=True)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
def quiet(c):
    try: answer(ctx.wrap_socket(c, server_side=True) if c.recv(1, socket.MSG_PEEK) == b'\x16' else c)
    except OSError: pass
def serve():
    while True: threading.Thread(target=quiet, args=(srv.accept()[0],), daemon=True).start()
threading.Thread(target=serve, daemon=True).start()
for c in (http.client.HTTPConnection('127.0.0.1', port), http.client.HTTPSConnection('127.0.0.1', port, context=ssl._create_unverified_context())):
    for name, n in (('whole-100000', None), ('early-4000000', 1000)):
        c.request('GET', f'/b/{name}'); r = c.getresponse(); r.read(n)
    r.close(); c.close(); del r
c = http.client.HTTPConnection('127.0.0.1', port); c.request('GET', '/b/forked-3000000'); r = c.getresponse(); r.read(10)
if os.fork() == 0: c.sock.close(); r.close(); os._exit(0)
os.wait(); r.read(); c.close()
"#;
    let (d, rec, q, _) = python("early", script, &[]);
    assert_eq!(q.len(), 5, "{}", rec["requests"]);
    let received: Vec<Option<u64>> = q.iter().map(|q| q["received"].as_u64()).collect();
    for (i, n) in received.iter().enumerate() {
        assert!(if i == 1 || i == 3 { n.is_some_and(|n| (1000..1_000_000).contains(&n)) } else { n.is_none() }, "{received:?}");
    }
    let o = Command::new(bin()).args(["metrics", s(&d.join("cap")), "--root", "b"]).output().unwrap();
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(doc["total"]["bytes_read"].as_u64(), Some(3_200_000 + received.iter().flatten().sum::<u64>()), "{}", err(&o));
    assert_eq!(doc["notes"]["gets_closed_early"], 2, "{}", doc["notes"]);
}

/// A body taken where the library sees no call, by `splice` or by a system call of the program's own,
/// or by a forked child (the attack on RC13's fix: 324 bytes of 3,000,000), leaves its GET the
/// length its answer states, as does one over TLS, and one read on by a second reference to an `SSL`; what is read and closed beside them is still cut.
#[test]
fn a_body_that_left_unseen_keeps_the_length_its_answer_states() {
    let script = r#"import ctypes, platform, ssl, subprocess
crt, key = [os.path.join(os.path.dirname(os.path.abspath(__file__)), n) for n in ('c.pem', 'k.pem')]
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost', '-days', '1', '-keyout', key, '-out', crt], check=True, capture_output=True)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
def quiet(c):
    try: answer(ctx.wrap_socket(c, server_side=True) if c.recv(1, socket.MSG_PEEK) == b'\x16' else c)
    except OSError: pass
def serve():
    while True: threading.Thread(target=quiet, args=(srv.accept()[0],), daemon=True).start()
threading.Thread(target=serve, daemon=True).start()
libc = ctypes.CDLL(None, use_errno=True); buf = ctypes.create_string_buffer(65536)
READ = {'x86_64': 0, 'aarch64': 63}[platform.machine()]
def splice(s, n):
    k = ctypes.c_ssize_t(libc.splice(s.fileno(), None, w, None, ctypes.c_size_t(min(n, 65536)), 0)).value
    os.read(r, 65536); return k
def own(s, n): return libc.syscall(READ, s.fileno(), buf, ctypes.c_size_t(min(n, 65536)))
def child(s, n):
    if os.fork() == 0:
        while n: n -= len(s.recv(min(n, 65536)))
        os._exit(0)
    os.wait(); return n
def little(s, n): s.recv(1000); return n
r, w = os.pipe()
for name, tls, take in (('splice', 0, splice), ('syscall', 0, own), ('child', 0, child), ('tlschild', 1, child), ('little', 0, little), ('tlslittle', 1, little)):
    s = socket.create_connection(('127.0.0.1', port))
    if tls: s = ssl._create_unverified_context().wrap_socket(s)
    s.sendall(f'GET /b/{name}-3000000 HTTP/1.1\r\nHost: h\r\n\r\n'.encode())
    left = 3000000 - len(s.recv(900).split(b'\r\n\r\n', 1)[1])
    while left:
        k = take(s, left); assert k > 0, (name, k, ctypes.get_errno()); left -= k
    s.close()
# through the process's own names, where the library's are first
ctypes.CDLL(ssl._ssl.__file__, mode=ctypes.RTLD_GLOBAL); so = ctypes.CDLL([l.split()[-1] for l in open('/proc/self/maps') if 'libssl' in l][0], mode=ctypes.RTLD_GLOBAL); g = ctypes.CDLL(None)
for f in ('TLS_client_method', 'SSL_CTX_new', 'SSL_new'): getattr(g, f).restype = ctypes.c_void_p
s = socket.create_connection(('127.0.0.1', port)); p = ctypes.c_void_p
c = p(g.SSL_new(p(g.SSL_CTX_new(p(g.TLS_client_method())))))
g.SSL_set_fd(c, s.fileno()); assert g.SSL_connect(c) == 1
m = b'GET /b/upref-3000000 HTTP/1.1\r\nHost: h\r\n\r\n'; assert g.SSL_write(c, m, len(m)) == len(m)
k = g.SSL_read(c, buf, 900); left = 3000000 - len(buf.raw[:k].split(b'\r\n\r\n', 1)[1])
g.SSL_up_ref(c); g.SSL_free(c)
while left: k = g.SSL_read(c, buf, min(left, 65536)); assert k > 0; left -= k
g.SSL_free(c); s.close()
"#;
    let (_d, rec, q, _) = python("unseen-body", script, &[]);
    let received: Vec<(&str, bool)> = q.iter().map(|q| (q["target"].as_str().unwrap(), q["received"].is_u64())).collect();
    assert_eq!(received, [("/b/splice-3000000", false), ("/b/syscall-3000000", false), ("/b/child-3000000", false), ("/b/tlschild-3000000", false), ("/b/little-3000000", true), ("/b/tlslittle-3000000", true), ("/b/upref-3000000", false)], "{}", rec["requests"]);
}

/// A capture killed outright keeps its request log, which `--convert` makes `requests.jsonl` of;
/// until then a reader says so, and a capture still running is not converted under its command.
#[test]
fn a_killed_capture_s_requests_are_converted() {
    let d = tmp("killed");
    let www = d.join("www");
    std::fs::create_dir(&www).unwrap();
    let srv = server(&www, None);
    let url = format!("http://127.0.0.1:{}", srv.port);
    let (out, ready, go) = (d.join("cap"), d.join("ready"), d.join("go"));
    let script = format!("curl -s -o /dev/null {url}/b/x; touch {}; until [ -e {} ]; do sleep 0.05; done", s(&ready), s(&go));
    let mut c = Command::new(bin());
    c.args(["capture", "--source", "strace", "--endpoint", &url, "-o", s(&out)]).args(WAIVE).args(["--", "timeout", "60", "sh", "-c", &script]);
    let mut child = c.env_remove("http_proxy").stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let wait = |p: &Path| {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !p.exists() {
            assert!(std::time::Instant::now() < end, "no {}", p.display());
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };
    wait(&ready);
    let run = |args: &[&str]| Command::new(bin()).args(args).output().unwrap();
    let o = run(&["capture", "--convert", s(&out)]);
    assert!(!o.status.success() && err(&o).contains("is writing it"), "{}", err(&o));
    child.kill().unwrap();
    child.wait().unwrap();
    let o = run(&["metrics", s(&out), "--root", "b"]);
    assert!(!o.status.success() && err(&o).contains("--convert") && !err(&o).contains("--requests none"), "{}", err(&o));
    let o = run(&["capture", "--convert", s(&out)]);
    std::fs::write(&go, "").unwrap();
    assert!(o.status.success(), "{}", err(&o));
    let (_, q) = requests(&out);
    assert_eq!((q.len(), q[0]["target"].as_str(), q[0]["status"].as_u64()), (1, Some("/b/x"), Some(404)), "{q:?}");
    let rec = record(&out);
    assert_eq!((rec["requests"]["requests"].as_u64(), rec["complete"].as_bool()), (Some(1), Some(false)), "{rec}");
}

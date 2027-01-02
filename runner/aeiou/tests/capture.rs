//! `aeiou-trace capture` (`DESIGN_REVIEW.md` §3.96, brief item 54, phase 1): the strace source
//! starting the command, the capture directory and its record (`capture.json`), the checks as
//! the first step of every capture and their waivers by name, the dry `--check`, a signal sent
//! to the tool reaching the command, and several ranks over the coordinator: the start barrier,
//! the clock offsets, a check failing on one rank starting nothing anywhere, and rank 0's
//! `capture-set.json`. The pieces without a process (mountinfo, the comparisons) are the unit
//! tests of `capture.rs`. strace is required (`dev.sh` needs it; CI installs it): never skipped.
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_aeiou-trace")
}

fn tmp(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("capture", tag)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

/// The checks a test on a shared machine waives: other tests' captures run beside it
/// (`alone`), and a test host's clock may be unsynchronized (`clock`).
const WAIVE: [&str; 4] = ["--accept", "alone", "--accept", "clock"];

fn capture(args: &[&str]) -> Output {
    Command::new(bin()).arg("capture").args(args).output().unwrap()
}

fn record(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("capture.json")).unwrap()).unwrap()
}

fn check<'a>(rec: &'a Value, name: &str) -> &'a Value {
    rec["checks"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap_or_else(|| panic!("no check {name}: {}", rec["checks"]))
}

fn sha256(p: &Path) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(std::fs::read(p).unwrap()).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn usage_errors_list_everything_missing_at_once() {
    let o = capture(&[]);
    assert_eq!(o.status.code(), Some(2));
    let (_, err) = text(&o);
    assert!(err.starts_with("aeiou-trace capture: the following required arguments were not provided:"), "{err}");
    for want in ["-o <DIR>", "--root <DIR>", "<COMMAND>"] {
        assert!(err.contains(want), "{want}: {err}");
    }
    assert!(err.contains("Usage: aeiou-trace capture [OPTIONS] -o <DIR> -- <COMMAND>..."), "{err}");

    // a check is waived by its name alone
    let d = tmp("usage");
    let out = d.join("c");
    let o = capture(&["--root", s(&d), "-o", s(&out), "--accept", "frob", "--", "true"]);
    assert_eq!(o.status.code(), Some(2));
    let err = text(&o).1;
    assert!(err.contains("--accept frob: no such check; one of ") && err.contains("output-outside-roots"), "{err}");
    // the eBPF source's buffer: not with strace, and a size the kernel's ring buffer can be
    let o = capture(&["--source", "strace", "--buffer", "1GiB", "--root", s(&d), "-o", s(&out), "--", "true"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--buffer: the eBPF source's ring buffer; strace has none"), "{}", text(&o).1);
    let o = capture(&["--buffer", "3MiB", "--root", s(&d), "-o", s(&out), "--", "true"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--buffer 3MiB: a power of two from 64KiB to 2GiB"), "{}", text(&o).1);
    // --convert takes no other option, and needs a capture that kept its records
    let o = capture(&["--convert", s(&d), "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o).1);
    let o = capture(&["--convert", s(&d)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("no syscalls.bin (a capture under --source ebpf keeps one) nor requests.bin (one with --requests shim)"), "{}", text(&o).1);
    // several ranks: the source is named, the coordinator given
    let o = capture(&["--ranks", "2", "--rank", "0", "--root", s(&d), "-o", s(&out), "--", "true"]);
    assert_eq!(o.status.code(), Some(2));
    let err = text(&o).1;
    assert!(err.contains("--coordinator <HOST:PORT>") && err.contains("--source <SOURCE>"), "{err}");
    // an endpoint is a URL
    let o = capture(&["--endpoint", "bucket", "-o", s(&out), "--", "true"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).1.contains("--endpoint bucket: expected a URL, SCHEME://HOST[/PATH]"), "{}", text(&o).1);
    assert!(!out.exists());

    let help = text(&Command::new(bin()).args(["capture", "--help"]).output().unwrap()).0;
    for flag in ["--source", "--root", "--endpoint", "--cold", "--accept", "--check", "--capture-id", "--ranks", "--rank", "--coordinator", "--out"] {
        assert!(help.contains(flag), "{flag}: {help}");
    }
}

#[test]
fn a_capture_writes_the_trace_and_its_record_and_exits_with_the_command_s_status() {
    let d = tmp("one");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("a.bin"), vec![7u8; 10000]).unwrap();
    let out = d.join("cap-%h-%p");
    let script = format!("cat {}/a.bin > /dev/null; exit 3", s(&root));
    let mut args = vec!["--root", s(&root), "--endpoint", "s3://bucket/pre", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    let (_, err) = text(&o);
    assert_eq!(o.status.code(), Some(3), "{err}");
    // %h and %p expanded: the one directory there is
    let dirs: Vec<PathBuf> = std::fs::read_dir(&*d).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("cap-")).collect();
    assert_eq!(dirs.len(), 1, "{dirs:?}");
    let dir = &dirs[0];
    let name = dir.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with(&format!("cap-{}-", aeiou::run::hostname())) && name.rsplit('-').next().unwrap().parse::<u32>().is_ok(), "{name}");
    assert!(err.contains(&format!("written: {}", dir.display())), "{err}");

    let trace = dir.join("trace.txt");
    let t = std::fs::read_to_string(&trace).unwrap();
    assert!(t.contains("a.bin") && t.contains("execve("), "{t}");
    let rec = record(dir);
    assert_eq!(rec["aeiou_capture"], 1);
    assert_eq!(rec["tool"]["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(rec["source"]["name"], "strace");
    let line: Vec<&str> = rec["source"]["line"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(&line[..3], ["strace", "-f", "--seccomp-bpf"]);
    let set = line.iter().find(|a| a.starts_with("trace=")).unwrap();
    assert!(set.contains("%network") && set.contains("%file"), "{set}");
    assert!(rec["source"]["version"].as_str().unwrap().chars().next().unwrap().is_ascii_digit(), "{}", rec["source"]);
    assert_eq!(rec["command"]["argv"], serde_json::json!(["sh", "-c", script]));
    assert_eq!(rec["command"]["cwd"], std::env::current_dir().unwrap().to_str().unwrap());
    assert_eq!(rec["command"]["uid"], unsafe { libc::getuid() });
    assert_eq!(rec["exit"], serde_json::json!({"status": 3}));
    assert!(rec["interrupted"].is_null());
    let (start, end) = (rec["start"]["realtime"].as_f64().unwrap(), rec["end"]["realtime"].as_f64().unwrap());
    assert!(start > 1.7e9 && end >= start, "{start} {end}");
    assert!(rec["start"]["realtime_minus_monotonic"].as_f64().unwrap() > 1.0e9);
    assert_eq!(rec["trace"]["file"], "trace.txt");
    assert_eq!(rec["trace"]["sha256"], sha256(&trace));
    assert_eq!(rec["trace"]["bytes"], t.len());
    let r = &rec["roots"][0];
    assert_eq!(r["path"], s(&root));
    assert!(r["fs_type"].is_string() && r["mount_point"].is_string() && r["options"].is_string(), "{r}");
    assert_eq!(rec["endpoints"], serde_json::json!([{"url": "s3://bucket/pre", "scheme": "s3"}]));
    assert_eq!(rec["cache"], "not dropped");
    assert_eq!(rec["losses"]["events"], 0);
    assert!(rec["mountstats"].as_str().unwrap().contains("untraced"));
    assert!(rec["not_seen"].as_array().unwrap().iter().any(|v| v.as_str().unwrap().contains("mapped")), "{}", rec["not_seen"]);
    assert!(rec["host"]["kernel"].is_string() && rec["host"]["cpus"].is_number());
    // the clocks watched while the command ran: the wall clock's steps, the clock's rate, and
    // what they did to the trace (on a sound host, none)
    let c = &rec["clock"];
    assert!(c["steps"].is_array() && c["rate_ppm"].is_number() && c["warnings"].is_array(), "{c}");
    assert_eq!(rec["waivers"], serde_json::json!(["alone", "clock"]));
    for c in ["source", "root", "output-local", "output-outside-roots", "space"] {
        assert_eq!(check(&rec, c)["ok"], true, "{c}: {}", check(&rec, c));
    }
    assert_eq!(check(&rec, "cold")["ok"], true, "not asked");
    assert!(rec["inherited_descriptors"].as_array().unwrap().iter().any(|d| d["fd"] == 0));
    assert!(rec["ranks"].is_null() && rec["capture_id"].is_null());
    assert_eq!(rec["changes_at_end"], serde_json::json!([]));

    // the readers take the capture's trace.txt as they take any strace
    let o = Command::new(bin()).args(["metrics", s(&trace), "--root", s(&root)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o).1);
    let m: Value = serde_json::from_str(&text(&o).0).unwrap();
    assert_eq!(m["total"]["bytes_read"], 10000);
}

/// A command with a secret in its environment, its arguments, and the bytes it writes, reads,
/// and sends, under `source`: no file of the capture holds any of them (brief item 62).
pub fn no_secret_reaches_a_capture_file(exe: &Path, source: &str, extra: &[&str]) {
    let d = tmp(&format!("secret-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let secrets = ["S1-env-a8f3c0", "S2-data-b71e22", "S3-option-c90d41", "S4-value-d0e5a7", "S5-url-e44f19", "S6-script-f61b20"];
    // the data's secret in a file, so it is on no command line
    std::fs::write(d.join("src"), secrets[1]).unwrap();
    let src = d.join("src");
    let script = format!(
        "export IN_A_SCRIPT_KEY={}; cat {src} > {r}/f; cat {r}/f > /dev/null; printf %s \"$AEIOU_TEST_SECRET\" | cat > /dev/null; python3 -I -c 'import socket; a, b = socket.socketpair(); a.send(open(\"{src}\", \"rb\").read()); b.recv(64)'",
        secrets[5],
        src = s(&src),
        r = s(&root)
    );
    let env = format!("AEIOU_TEST_SECRET={}", secrets[0]);
    let opt = format!("--password={}", secrets[2]);
    let url = format!("https://user:{}@host/b", secrets[4]);
    let mut args = vec!["--source", source, "--root", s(&root), "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(extra);
    args.extend(["--", "env", &env, "sh", "-c", &script, "sh", &opt, "--token", secrets[3], &url]);
    let o = Command::new(exe).arg("capture").args(&args).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let mut files = 0;
    for e in std::fs::read_dir(&out).unwrap() {
        let p = e.unwrap().path();
        let bytes = std::fs::read(&p).unwrap();
        for sec in secrets {
            assert!(!bytes.windows(sec.len()).any(|w| w == sec.as_bytes()), "{sec} in {}", p.display());
        }
        files += 1;
    }
    assert!(files >= 2, "trace.txt and capture.json at least");
    let rec = record(&out);
    let argv: Vec<&str> = rec["command"]["argv"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(argv[..2], ["env", "AEIOU_TEST_SECRET=<redacted>"]);
    assert!(argv.iter().any(|a| a.contains("export IN_A_SCRIPT_KEY=<redacted>")), "{argv:?}");
    assert_eq!(argv[argv.len() - 4..], ["--password=<redacted>", "--token", "<redacted>", "https://user:<redacted>@host/b"]);
    assert_eq!(rec["command"]["redacted"], serde_json::json!([1, 4, 6, 8, 9]));
    assert_eq!(rec["command"]["argv_kept"], "recorded");
    // the calls are there, as addresses where the bytes were
    let t = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(t.contains("execve(\"") && t.contains("/f>"), "{t}");
    // nothing a reader warns of
    let o = Command::new(bin()).args(["metrics", s(&out.join("trace.txt")), "--root", s(&root)]).output().unwrap();
    assert!(o.status.success() && !text(&o).1.contains("WARNING"), "{}", text(&o).1);
    let m: Value = serde_json::from_str(&text(&o).0).unwrap();
    assert!(m["notes"].get("trace_may_hold_secrets").is_none(), "{}", m["notes"]);
}

#[test]
fn no_secret_reaches_a_strace_capture_and_argv_none_keeps_the_program_alone() {
    no_secret_reaches_a_capture_file(Path::new(bin()), "strace", &[]);
    let d = tmp("argv-none");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let mut args = vec!["--source", "strace", "--root", s(&root), "--argv", "none", "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "true", "positional-secret-f00d"]);
    let o = capture(&args);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let rec = record(&out);
    assert_eq!((&rec["command"]["argv"], &rec["command"]["argv_kept"], &rec["command"]["redacted"]), (&serde_json::json!(["true"]), &serde_json::json!("none"), &serde_json::json!([])));
    assert!(!std::fs::read_to_string(out.join("capture.json")).unwrap().contains("f00d"));
}

/// RC13: `wget URL` without `-O` names the download after the presigned URL, and the trace, its export,
/// and its digest had a signature that opened the object. The capture warns of the trace and changes
/// nothing in it; what is made of it holds no such name, and two such files stay two.
#[test]
fn a_file_named_after_a_presigned_url_is_warned_of_and_its_signature_is_in_no_digest_or_export() {
    let d = tmp("presigned");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let of = |name: &str, command: &str| {
        let out = d.join(name);
        let mut args = vec!["--root", s(&root), "-o", s(&out)];
        args.extend(WAIVE);
        args.extend(["--", "sh", "-c", command]);
        let o = Command::new(bin()).arg("capture").args(&args).current_dir(&root).output().unwrap();
        assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
        (out, text(&o).1)
    };
    let (out, err) = of("plain", "echo x > 'a.tar?versionId=3'; cat a.tar*");
    assert!(!err.contains("WARNING: trace.txt"), "{err}");
    assert_eq!(record(&out)["trace"]["secret_in_a_name"], false);
    let (out, err) = of("cap", "for i in 1 2; do f=\"b.tar?X-Amz-Credential=CRED%2F$i&X-Amz-Expires=60&X-Amz-Signature=f00d$i\"; echo x > \"$f\"; cat \"$f\"; done > /dev/null");
    assert!(err.contains("WARNING: trace.txt names a file whose name holds a secret") && !err.contains("f00d") && !err.contains("CRED"), "{err}");
    let trace = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(trace.contains("X-Amz-Signature=f00d1"));
    let rec = record(&out);
    assert_eq!((&rec["trace"]["secret_in_a_name"], rec["trace"]["sha256"].as_str()), (&Value::Bool(true), Some(sha256(&out.join("trace.txt")).as_str())));
    for (tool, extra) in [("export", vec!["-o", "x.jsonl"]), ("metrics", vec![]), ("digest", vec!["--paths", "-o", "d.json"])] {
        let o = Command::new(bin()).args([tool, s(&out), "--root", s(&root)]).args(&extra).current_dir(&*d).stdin(Stdio::null()).output().unwrap();
        let (stdout, stderr) = text(&o);
        assert_eq!(o.status.code(), Some(0), "{tool}: {stderr}");
        let files: String = ["x.jsonl", "d.json"].iter().filter_map(|f| std::fs::read_to_string(d.join(f)).ok()).collect();
        for sec in ["f00d", "CRED"] {
            assert!(!format!("{stdout}{stderr}{files}").contains(sec), "{tool}: {sec}");
        }
        assert_eq!(tool == "export", stderr.contains("2 name(s) hold a secret of a URL's"), "{tool}: {stderr}");
    }
    let x = std::fs::read_to_string(d.join("x.jsonl")).unwrap();
    for i in 1..=2 {
        let opens = x.lines().filter(|l| l.contains("\"op\":\"open\"") && l.contains(&format!("X-Amz-Signature=REDACTED-{i}\""))).count();
        assert_eq!(opens, 2, "{x}");
    }
}

#[test]
fn a_failed_check_starts_nothing_and_a_waiver_by_name_lets_it_run() {
    let d = tmp("checks");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let marker = d.join("ran");
    let out = root.join("cap");
    let script = format!("touch {}", s(&marker));
    let mut args = vec!["--root", s(&root), "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    let err = text(&o).1;
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("output-outside-roots") && err.contains("FAILED") && err.contains("nothing was started"), "{err}");
    assert!(!marker.exists() && !out.exists());

    let mut args = vec!["--root", s(&root), "-o", s(&out), "--accept", "output-outside-roots"];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    assert!(marker.exists());
    let rec = record(&out);
    assert_eq!(rec["waivers"], serde_json::json!(["output-outside-roots", "alone", "clock"]));
    let c = check(&rec, "output-outside-roots");
    assert_eq!((c["ok"].as_bool(), c["waived"].as_bool()), (Some(false), Some(true)), "{c}");
    assert!(text(&o).1.contains("waived"), "{}", text(&o).1);

    // -o names a directory that must be empty
    std::fs::remove_file(&marker).unwrap();
    let busy = d.join("busy");
    std::fs::create_dir(&busy).unwrap();
    std::fs::write(busy.join("x"), "").unwrap();
    let mut args = vec!["--root", s(&root), "-o", s(&busy)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", &script]);
    let o = capture(&args);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).1.contains("is not empty"), "{}", text(&o).1);
    assert!(!marker.exists());

    // --cold drops the page cache, which needs root; a capture that cannot is refused by the check
    if unsafe { libc::geteuid() } != 0 {
        let cold = d.join("cold");
        let mut args = vec!["--root", s(&root), "-o", s(&cold), "--cold"];
        args.extend(WAIVE);
        args.extend(["--", "sh", "-c", &script]);
        let o = capture(&args);
        assert_eq!(o.status.code(), Some(1));
        assert!(text(&o).1.contains("cold") && text(&o).1.contains("root"), "{}", text(&o).1);
        assert!(!marker.exists());
    }
}

#[test]
fn check_alone_runs_the_checks_and_starts_nothing() {
    let d = tmp("dry");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let mut args = vec!["--check", "--root", s(&root), "-o", s(&out)];
    args.extend(WAIVE);
    let o = capture(&args);
    let err = text(&o).1;
    assert_eq!(o.status.code(), Some(0), "{err}");
    for c in ["source", "root", "clock", "output-local", "output-outside-roots", "space", "alone", "cold"] {
        assert!(err.contains(c), "{c}: {err}");
    }
    assert!(!out.exists(), "a dry check writes nothing");
    // and fails as a capture would
    let inside = root.join("in");
    let mut args = vec!["--check", "--root", s(&root), "-o", s(&inside)];
    args.extend(WAIVE);
    let o = capture(&args);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o).1);
    assert!(text(&o).1.contains("output-outside-roots"), "{}", text(&o).1);
}

#[test]
fn a_signal_sent_to_the_tool_reaches_the_command_and_the_record_says_so() {
    let d = tmp("signal");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let ready = d.join("ready");
    let script = format!("trap 'exit 7' TERM; touch {}; while :; do sleep 0.05; done", s(&ready));
    let mut c = Command::new(bin());
    c.arg("capture").args(["--root", s(&root), "-o", s(&out)]).args(WAIVE).args(["--", "sh", "-c", &script]);
    let child = c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    let until = Instant::now() + Duration::from_secs(20);
    while !ready.exists() {
        assert!(Instant::now() < until, "the command never started");
        std::thread::sleep(Duration::from_millis(20));
    }
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let o = child.wait_with_output().unwrap();
    assert_eq!(o.status.code(), Some(7), "{}", text(&o).1);
    let rec = record(&out);
    assert_eq!(rec["interrupted"], "SIGTERM");
    assert_eq!(rec["exit"], serde_json::json!({"status": 7}));
}

/// The command starts with the signal dispositions and the mask of whoever ran the tool, not the
/// tool's own (RC2 review, C4): Rust's runtime ignores SIGPIPE, `std::process::Command` puts it to
/// its default whatever it was, and what is ignored or blocked survives `exec`.
pub fn the_command_starts_with_the_callers_signals(exe: &Path, source: &str) {
    let d = tmp(&format!("signals-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let grep = ["grep", "-E", "^Sig(Blk|Ign|Cgt)", "/proc/self/status"];
    // SIGPIPE, SIGINT, SIGHUP, and SIGUSR1; SIGTERM blocked
    for (tag, before) in [("plain", ""), ("ignored", "signal.signal(signal.SIGPIPE, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN); signal.signal(signal.SIGUSR1, signal.SIG_IGN); signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM])")] {
        // as a shell starts a program: python's own changes undone first
        let start = format!("import os, signal, sys\nfor n in (signal.SIGPIPE, signal.SIGINT, signal.SIGXFSZ): signal.signal(n, signal.SIG_DFL)\n{before}\nos.execvp(sys.argv[1], sys.argv[1:])");
        let run = |args: &[&str]| {
            let o = Command::new("python3").args(["-c", &start]).args(args).output().unwrap();
            assert!(o.status.success(), "{}", text(&o).1);
            text(&o).0
        };
        let want = run(&grep);
        assert_eq!(want.lines().count(), 3, "{want}");
        let out = d.join(tag);
        let mut args = vec![s(exe), "capture", "--source", source, "--root", s(&root), "-o", s(&out), "--accept", "fault-around"];
        args.extend(WAIVE);
        args.push("--");
        args.extend(grep);
        assert_eq!(run(&args), want, "{source}, {tag}");
    }
}

#[test]
fn the_command_starts_with_the_signals_it_would_have() {
    the_command_starts_with_the_callers_signals(Path::new(bin()), "strace");
}

/// Starts the tool on a shell command, with `extra` options.
fn start(exe: &Path, source: &str, root: &Path, out: &Path, extra: &[&str], command: &[&str]) -> std::process::Child {
    let mut c = Command::new(exe);
    c.args(["capture", "--source", source, "--root", s(root), "-o", s(out), "--accept", "fault-around"]).args(WAIVE).args(extra).arg("--").args(command);
    c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
}

fn wait_for(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_secs(secs);
    while !done() {
        assert!(Instant::now() < until, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Every signal that would end the tool is caught and passed on to the command, whose own
/// handler decides (RC2 review, C11): a dropped session's SIGHUP, SIGQUIT, and the SIGUSR1 and
/// SIGUSR2 a scheduler sends for a checkpoint, which interrupt nothing.
pub fn the_signals_sent_to_the_tool_reach_the_command(exe: &Path, source: &str) {
    let d = tmp(&format!("sigs-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    for (signo, name, ends) in [(libc::SIGHUP, "HUP", true), (libc::SIGQUIT, "QUIT", true), (libc::SIGUSR1, "USR1", false), (libc::SIGUSR2, "USR2", false)] {
        let (out, ready, got) = (d.join(name), d.join(format!("ready-{name}")), d.join(format!("got-{name}")));
        let script = format!("trap 'echo x >> {}; exit 7' {name}; touch {}; i=0; while [ $i -lt 1200 ]; do sleep 0.05; i=$((i+1)); done", s(&got), s(&ready));
        let child = start(exe, source, &root, &out, &[], &["sh", "-c", &script]);
        wait_for("the command never started", 60, || ready.exists());
        unsafe { libc::kill(child.id() as i32, signo) };
        let o = child.wait_with_output().unwrap();
        assert_eq!(o.status.code(), Some(7), "{name}: {:?} {}", o.status, text(&o).1);
        assert_eq!(std::fs::read_to_string(&got).unwrap(), "x\n", "{name}");
        let rec = record(&out);
        assert_eq!(rec["exit"], serde_json::json!({"status": 7}), "{name}");
        assert_eq!(rec["interrupted"], if ends { serde_json::json!(format!("SIG{name}")) } else { Value::Null }, "{name}");
    }
}

#[test]
fn every_signal_sent_to_the_tool_reaches_the_command() {
    the_signals_sent_to_the_tool_reach_the_command(Path::new(bin()), "strace");
}

/// The tool on a shell script as the foreground job of a terminal of its own, its standard error
/// in `OUT.err`, and the terminal's master.
fn on_a_pty(exe: &Path, source: &str, root: &Path, out: &Path, script: &str) -> (std::process::Child, std::fs::File) {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    let (master, slave) = unsafe {
        let (mut m, mut s) = (0, 0);
        assert_eq!(libc::openpty(&mut m, &mut s, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()), 0);
        libc::fcntl(m, libc::F_SETFD, libc::FD_CLOEXEC);
        (std::fs::File::from_raw_fd(m), std::fs::File::from_raw_fd(s))
    };
    let tty = slave.as_raw_fd();
    let mut c = Command::new(exe);
    c.args(["capture", "--source", source, "--root", s(root), "-o", s(out), "--accept", "fault-around"]).args(WAIVE).args(["--", "sh", "-c", script]);
    c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(std::fs::File::create(out.with_extension("err")).unwrap());
    unsafe {
        c.pre_exec(move || {
            if libc::setsid() < 0 || libc::ioctl(tty, libc::TIOCSCTTY as _, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })
    };
    (c.spawn().unwrap(), master)
}

fn state(pid: i32) -> Option<char> {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).ok().and_then(|t| t.rsplit(") ").next().and_then(|r| r.chars().next()))
}

/// The pid a script wrote to `ready`.
fn pid_in(ready: &Path) -> i32 {
    wait_for("the command never started", 60, || std::fs::read_to_string(ready).is_ok_and(|t| t.ends_with('\n')));
    std::fs::read_to_string(ready).unwrap().trim().parse().unwrap()
}

/// Ctrl-C with the tool held stopped until process `ends` has ended by it, so that the tool finds
/// both at once, as it does by chance on a busy host.
fn ctrl_c_held(tool: i32, master: &mut std::fs::File, ends: i32) {
    use std::io::Write;
    unsafe { libc::kill(tool, libc::SIGSTOP) };
    wait_for("the tool did not stop", 20, || state(tool) == Some('T'));
    master.write_all(b"\x03").unwrap();
    wait_for("the command did not end", 60, || matches!(state(ends), Some('Z') | None));
    unsafe { libc::kill(tool, libc::SIGCONT) };
}

/// Ctrl-C reaches the command and the tool at once, and a command that ends at once is as a rule
/// reaped before the tool looks at its signals: the record says SIGINT all the same (RC13).
#[test]
fn a_ctrl_c_the_command_ends_at_once_by_is_in_the_record() {
    let d = tmp("ctrl-c");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    for i in 0..3 {
        let (out, ready) = (d.join(format!("cap-{i}")), d.join(format!("ready-{i}")));
        let script = format!("trap 'exit 0' INT; echo $PPID > {}; while :; do sleep 0.01; done", s(&ready));
        let (mut child, mut master) = on_a_pty(Path::new(bin()), "strace", &root, &out, &script);
        // strace, whose end is what the tool waits for
        let strace = pid_in(&ready);
        ctrl_c_held(child.id() as i32, &mut master, strace);
        child.wait().unwrap();
        let rec = record(&out);
        assert_eq!((&rec["interrupted"], &rec["exit"]), (&serde_json::json!("SIGINT"), &serde_json::json!({"status": 0})), "{i}");
    }
}

/// A script that dies of Ctrl-C before the worker it started has saved: the capture goes on until
/// the worker ends, its writes in the trace (RC13: under eBPF a Ctrl-C read as the script was
/// reaped ended the capture, `complete: true`). A second Ctrl-C ends it at once, and under eBPF,
/// where the worker runs on, the trace is not complete.
pub fn a_ctrl_c_leaves_the_workers_traced_to_their_end(exe: &Path, source: &str) {
    use std::io::Write;
    let d = tmp(&format!("workers-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    for twice in [false, true] {
        let (out, ready, go) = (d.join(format!("cap-{twice}")), d.join(format!("ready-{twice}")), d.join(format!("go-{twice}")));
        let saved = |i: usize| root.join(format!("{twice}-block-{i}"));
        // a shell starts a background job with SIGINT ignored
        let worker = format!("n=0; while [ ! -e {} ] && [ $n -lt 1200 ]; do sleep 0.05; n=$((n+1)); done; for i in 1 2 3 4 5; do echo x > {}/{twice}-block-$i; done", s(&go), s(&root));
        let (mut child, mut master) = on_a_pty(exe, source, &root, &out, &format!("({worker}) & echo $$ > {}; wait", s(&ready)));
        let sh = pid_in(&ready);
        ctrl_c_held(child.id() as i32, &mut master, sh);
        wait_for("the command was not reaped", 20, || state(sh).is_none());
        // many turns of the tool's wait
        std::thread::sleep(Duration::from_millis(300));
        if twice {
            master.write_all(b"\x03").unwrap();
            let mut over = false;
            let until = Instant::now() + Duration::from_secs(20);
            while !over && Instant::now() < until {
                over = child.try_wait().unwrap().is_some();
                std::thread::sleep(Duration::from_millis(20));
            }
            // the worker, where it runs on, ends
            std::fs::write(&go, "").unwrap();
            assert!(over, "a second Ctrl-C did not end the capture");
        } else {
            std::fs::write(&go, "").unwrap();
            child.wait().unwrap();
        }
        let (rec, said) = (record(&out), std::fs::read_to_string(out.with_extension("err")).unwrap());
        assert_eq!((&rec["interrupted"], &rec["exit"]), (&serde_json::json!("SIGINT"), &serde_json::json!({"signal": "SIGINT"})), "{said}");
        if !twice {
            let trace = std::fs::read_to_string(out.join("trace.txt")).unwrap();
            assert!((1..=5).all(|i| trace.contains(s(&saved(i)))), "{said}\n{trace}");
            assert_eq!(rec["complete"], true, "{said}");
        } else if source == "ebpf" {
            ran_on_untraced(&rec, &said);
        }
    }
}

/// An eBPF capture ended while a process of the command ran says it is not whole.
fn ran_on_untraced(rec: &Value, said: &str) {
    assert!(rec["processes_traced_at_end"].as_u64().unwrap() >= 1, "{said}");
    assert_eq!(rec["complete"], false, "{said}");
    assert!(rec["incomplete_because"][0].as_str().unwrap().contains("ran on untraced") && said.contains("THE TRACE IS INCOMPLETE"), "{said}");
}

#[test]
fn a_ctrl_c_leaves_the_workers_of_a_script_traced_to_their_end() {
    a_ctrl_c_leaves_the_workers_traced_to_their_end(Path::new(bin()), "strace");
}

/// A signal before the command starts (here, while an anchor waits on an endpoint that never
/// answers) ends the tool: nothing is started, and the directory can be given again (RC2
/// review, C12).
pub fn a_signal_before_the_start_starts_nothing(exe: &Path, source: &str) {
    use std::os::unix::process::ExitStatusExt;
    let d = tmp(&format!("early-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/bucket", l.local_addr().unwrap());
    let (out, ran) = (d.join("cap"), d.join("ran"));
    for signo in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        let child = start(exe, source, &root, &out, &["--requests", "none", "--endpoint", &url], &["touch", s(&ran)]);
        // the anchor's connection: the checks are done, the command not started; its
        // time limit is 10 s, and unloading the probes on a busy host takes some
        let conn = l.accept().unwrap();
        let t = Instant::now();
        unsafe { libc::kill(child.id() as i32, signo) };
        let o = child.wait_with_output().unwrap();
        assert_eq!(o.status.signal(), Some(signo), "{:?} {}", o.status, text(&o).1);
        assert!(t.elapsed() < Duration::from_secs(8), "it took {:?}", t.elapsed());
        assert!(text(&o).1.contains("before the command was started: nothing was run"), "{}", text(&o).1);
        drop(conn);
        assert!(!ran.exists(), "the command ran after signal {signo}");
        assert!(std::fs::read_dir(&out).map_or(true, |mut e| e.next().is_none()), "{:?}", std::fs::read_dir(&out).unwrap().collect::<Vec<_>>());
    }
}

#[test]
fn a_signal_before_the_command_starts_starts_nothing() {
    a_signal_before_the_start_starts_nothing(Path::new(bin()), "strace");
}

/// Once the command has ended, a terminating signal ends a capture its left-behind processes
/// keep going (RC2 review, C16); the command's own status is still the tool's.
pub fn a_signal_ends_a_capture_of_processes_left_behind(exe: &Path, source: &str) {
    let d = tmp(&format!("left-{source}"));
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    // `deaf`: the process left ignores SIGTERM, which only strace has to end (its tracees
    // cannot outlive it)
    for deaf in [false, true] {
        let (out, pidfile) = (d.join(format!("cap-{deaf}")), d.join(format!("pid-{deaf}")));
        let left = format!("{}echo $$ > {}; exec sleep 60 > /dev/null 2>&1", if deaf { "trap '' TERM; " } else { "" }, s(&pidfile));
        let script = format!("setsid sh -c '{}' & while [ ! -s {} ]; do sleep 0.05; done; echo $$ > {}.cmd; exit 3", left.replace('\'', "'\\''"), s(&pidfile), s(&pidfile));
        let mut child = start(exe, source, &root, &out, &[], &["sh", "-c", &script]);
        let cmd = d.join(format!("pid-{deaf}.cmd"));
        wait_for("the command never started", 60, || std::fs::read_to_string(&cmd).is_ok_and(|t| t.ends_with('\n')));
        let pid = |p: &Path| std::fs::read_to_string(p).unwrap().trim().parse::<i32>().unwrap();
        let (cmd, left) = (pid(&cmd), pid(&pidfile));
        wait_for("the command did not end", 20, || !Path::new(&format!("/proc/{cmd}")).exists());
        std::thread::sleep(Duration::from_millis(200));
        assert!(child.try_wait().unwrap().is_none(), "the tool waits for the processes left");
        let t = Instant::now();
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        if deaf && source == "strace" {
            std::thread::sleep(Duration::from_millis(500));
            assert!(child.try_wait().unwrap().is_none());
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        }
        let o = child.wait_with_output().unwrap();
        // the process left is not the capture's to end under eBPF
        let alive = unsafe { libc::kill(left, 0) } == 0;
        unsafe { libc::kill(left, libc::SIGKILL) };
        assert!(t.elapsed() < Duration::from_secs(20), "it took {:?}", t.elapsed());
        assert_eq!(o.status.code(), Some(3), "{:?} {}", o.status, text(&o).1);
        let rec = record(&out);
        assert_eq!((&rec["interrupted"], &rec["exit"]["status"]), (&serde_json::json!("SIGTERM"), &serde_json::json!(3)), "{}", text(&o).1);
        assert_eq!(alive, source == "ebpf", "{}", text(&o).1);
        if source == "ebpf" {
            assert_eq!(rec["processes_traced_at_end"], 1);
            ran_on_untraced(&rec, &text(&o).1);
        }
    }
}

#[test]
fn a_signal_ends_a_capture_the_command_has_left() {
    a_signal_ends_a_capture_of_processes_left_behind(Path::new(bin()), "strace");
}

/// Captures started together with one `-o`: one takes the directory, the others start nothing
/// and say how each gets its own (RC2 review, C7).
#[test]
fn a_capture_directory_is_one_capture_s() {
    let d = tmp("claim");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let children: Vec<_> = (0..4).map(|i| start(Path::new(bin()), "strace", &root, &out, &["--capture-id", "x"], &["sh", "-c", &format!("echo {i} >> {}; sleep 1", s(&d.join("ran")))])).collect();
    let outs: Vec<Output> = children.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
    let won: Vec<usize> = (0..4).filter(|&i| outs[i].status.success()).collect();
    assert_eq!(won.len(), 1, "{:#?}", outs.iter().map(|o| (o.status, text(o).1)).collect::<Vec<_>>());
    assert_eq!(std::fs::read_to_string(d.join("ran")).unwrap(), format!("{}\n", won[0]), "a refused capture started its command");
    let rec = record(&out);
    assert!(rec["command"]["argv"][2].as_str().unwrap().starts_with(&format!("echo {} ", won[0])), "{}", rec["command"]);
    assert_eq!(rec["trace"]["sha256"], sha256(&out.join("trace.txt")));
    for o in outs.iter().filter(|o| !o.status.success()) {
        assert_eq!(o.status.code(), Some(1), "{}", text(o).1);
        assert!(text(o).1.contains("give each its own directory: %p"), "{}", text(o).1);
    }
}

/// A command that is not there leaves no directory: strace said so after it was made, and the next
/// try with the command spelled right was refused a directory that is taken (RC4 review). And a
/// directory root written relative is said to be read as a bucket's name.
#[test]
fn a_mistyped_command_takes_no_directory_and_a_relative_root_is_said() {
    let d = tmp("typo");
    let (root, out) = (d.join("data"), d.join("cap"));
    std::fs::create_dir(&root).unwrap();
    let run = |cmd: &[&str]| start(Path::new(bin()), "strace", &root, &out, &["--requests", "none"], cmd).wait_with_output().unwrap();
    for (name, why) in [("no-such-program-aeiou", "not found on the PATH"), ("/no/such/program", "No such file or directory"), ("/etc/passwd", "not a file that can be executed")] {
        let o = run(&[name, "x"]);
        assert_eq!(o.status.code(), Some(1), "{}", text(&o).1);
        assert!(text(&o).1.contains(&format!("{name}: {why}")), "{}", text(&o).1);
        assert!(!out.exists());
    }
    let o = run(&["sh", "-c", "true"]);
    assert!(o.status.success(), "{}", text(&o).1);
    let o = Command::new(bin()).arg("digest").arg(&out).args(["--root", "data", "--no-questions"]).output().unwrap();
    assert!(!o.status.success() && text(&o).1.contains("read for --root data, which is no directory here and so taken for a bucket's name"), "{}", text(&o).1);
}

/// Two ranks of one host with one directory are refused at the checks, before any command.
#[test]
fn ranks_of_one_host_with_one_directory_start_nothing() {
    let d = tmp("claim-ranks");
    std::fs::create_dir(d.join("data")).unwrap();
    let outs = ranks(&d, 2, |_| d.join("cap"), |r| format!("echo {r} >> {}", s(&d.join("ran"))));
    for o in &outs {
        assert_eq!(o.status.code(), Some(1), "{}", text(o).1);
        assert!(text(o).1.contains("ranks 0 and 1") && text(o).1.contains("%p"), "{}", text(o).1);
    }
    assert!(!d.join("ran").exists() && !d.join("cap").exists());
}

/// A capture killed outright leaves its directory saying so: the next capture given it is told
/// what it holds and what to do (RC2 review, C7).
#[test]
fn a_killed_capture_s_directory_says_what_it_is() {
    let d = tmp("claim-killed");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let (out, ready) = (d.join("cap"), d.join("ready"));
    let mut child = start(Path::new(bin()), "strace", &root, &out, &[], &["sh", "-c", &format!("touch {}; sleep 2", s(&ready))]);
    wait_for("the command never started", 60, || ready.exists());
    let again = || {
        let o = start(Path::new(bin()), "strace", &root, &out, &[], &["true"]).wait_with_output().unwrap();
        assert_eq!(o.status.code(), Some(1), "{}", text(&o).1);
        text(&o).1
    };
    let running = again();
    assert!(running.contains(&format!("another capture (pid {}", child.id())) && running.contains("is writing it"), "{running}");
    child.kill().unwrap();
    child.wait().unwrap();
    let rec = record(&out);
    assert_eq!((&rec["complete"], &rec["in_progress"]["pid"]), (&serde_json::json!(false), &serde_json::json!(child.id())), "{rec:#}");
    let killed = again();
    assert!(killed.contains("did not finish") && killed.contains("give another -o") && killed.contains("remove the directory"), "{killed}");
}

/// strace writes its trace with no way to say it could not but its own standard error: a trace
/// it could not write whole is not `complete` (RC2 review, C14). A file size limit stands for a
/// full disk.
#[test]
fn a_trace_strace_could_not_write_is_not_complete() {
    let d = tmp("strace-full");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let limited = "import os, resource, signal, sys\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\nresource.setrlimit(resource.RLIMIT_FSIZE, (100000, 100000))\nos.execv(sys.argv[1], sys.argv[1:])";
    let job = format!("import os\nfor i in range(3000): os.stat({:?})", s(&root));
    let o = Command::new("python3").env("LLVM_PROFILE_FILE", crate::common::NO_PROFILE).args(["-c", limited, bin(), "capture", "--source", "strace", "--root", s(&root), "-o", s(&out)]).args(WAIVE).args(["--", "python3", "-c", &job]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    let rec = record(&out);
    assert_eq!(rec["complete"], false, "{}", rec["losses"]);
    let why = rec["incomplete_because"][0].as_str().unwrap();
    assert!(why.contains("trace.txt") && why.contains("strace"), "{why}");
    assert!(text(&o).1.contains("THE TRACE IS INCOMPLETE"), "{}", &text(&o).1[text(&o).1.len() - 600..]);
}

/// A strace that ended before its tracees did is no whole trace either.
#[test]
fn a_killed_strace_s_trace_is_not_complete() {
    let d = tmp("strace-killed");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let o = start(Path::new(bin()), "strace", &root, &out, &[], &["sh", "-c", "kill -KILL $PPID; sleep 1"]).wait_with_output().unwrap();
    assert!(!o.status.success());
    let rec = record(&out);
    assert_eq!(rec["complete"], false, "{}", text(&o).1);
    assert!(rec["incomplete_because"][0].as_str().unwrap().contains("strace ended before"), "{}", rec["incomplete_because"]);
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// `n` captures of `command(rank)` under `d/data` over the coordinator, rank r's in `out(r)`.
fn ranks(d: &Path, n: usize, out: impl Fn(usize) -> PathBuf, command: impl Fn(usize) -> String) -> Vec<Output> {
    let root = d.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let coordinator = format!("127.0.0.1:{}", free_port());
    let mut children = Vec::new();
    for r in 0..n {
        let mut c = Command::new(bin());
        c.arg("capture").args(["--source", "strace", "--root", s(&root), "-o"]).arg(out(r));
        c.args(["--ranks", &n.to_string(), "--rank", &r.to_string(), "--coordinator", &coordinator]).args(WAIVE);
        c.args(["--", "sh", "-c", &command(r)]);
        children.push(c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap());
        if r == 0 {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    children.into_iter().map(|c| c.wait_with_output().unwrap()).collect()
}

#[test]
fn ranks_meet_at_a_start_barrier_measure_their_clocks_and_rank_0_writes_the_set() {
    let d = tmp("ranks");
    let outs = ranks(&d, 2, |r| d.join(format!("r{r}")), |r| format!("echo {r} > /dev/null; exit {r}"));
    for (r, o) in outs.iter().enumerate() {
        assert_eq!(o.status.code(), Some(r as i32), "rank {r}: {}", text(o).1);
    }
    let recs: Vec<Value> = (0..2).map(|r| record(&d.join(format!("r{r}")))).collect();
    let arrived = recs.iter().map(|r| r["barrier"]["arrived"].as_f64().unwrap()).fold(0.0, f64::max);
    for (r, rec) in recs.iter().enumerate() {
        assert_eq!(rec["rank"], r);
        assert_eq!(rec["ranks"], 2);
        assert!(rec["barrier"]["released"].as_f64().unwrap() >= arrived, "rank {r} released before every rank arrived");
        assert!(rec["start"]["realtime"].as_f64().unwrap() >= rec["barrier"]["released"].as_f64().unwrap());
        let off = &rec["clock"]["offset_to_rank_0"];
        assert!(off["offset_s"].as_f64().unwrap().abs() < 0.05 && off["bound_s"].as_f64().unwrap() >= 0.0, "{off}");
        for c in ["release", "same-source", "mounts", "clock-offset"] {
            assert_eq!(check(rec, c)["ok"], true, "rank {r} {c}: {}", check(rec, c));
        }
    }
    let set: Value = serde_json::from_str(&std::fs::read_to_string(d.join("r0").join("capture-set.json")).unwrap()).unwrap();
    assert_eq!(set["aeiou_capture_set"], 1);
    assert_eq!(set["ranks"], 2);
    assert_eq!(set["status"], "complete");
    let nodes = set["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    for (r, n) in nodes.iter().enumerate() {
        assert_eq!(n["rank"], r);
        assert_eq!(n["directory"], s(&d.join(format!("r{r}"))));
        assert_eq!(n["source"], "strace");
        assert_eq!(n["losses"], 0);
        assert_eq!(n["exit"], serde_json::json!({"status": r}));
        assert_eq!(n["trace_sha256"], recs[r]["trace"]["sha256"]);
        assert!(n["clock_offset_s"].is_number() && n["clock_bound_s"].is_number(), "{n}");
    }
    assert!(!d.join("r1").join("capture-set.json").exists(), "rank 0's alone");
}

#[test]
fn a_check_failing_on_one_rank_starts_no_rank_and_every_rank_names_it() {
    let d = tmp("ranks-fail");
    let marker = |r: usize| d.join(format!("ran{r}"));
    // rank 1 writes its capture under the root it captures
    let outs = ranks(
        &d,
        2,
        |r| if r == 1 { d.join("data").join("r1") } else { d.join("r0") },
        |r| format!("touch {}", s(&marker(r))),
    );
    for (r, o) in outs.iter().enumerate() {
        let err = text(o).1;
        assert_eq!(o.status.code(), Some(1), "rank {r}: {err}");
        assert!(err.contains("rank 1") && err.contains("output-outside-roots"), "rank {r}: {err}");
        assert!(!marker(r).exists(), "rank {r} started its command");
    }
}

#[test]
fn a_root_that_is_no_directory_and_a_missing_strace_fail_their_checks() {
    let d = tmp("bad-root");
    let file = d.join("file");
    std::fs::write(&file, "").unwrap();
    let none = d.join("none");
    let out = d.join("cap");
    let mut args = vec!["--check", "--root", s(&file), "--root", s(&none), "-o", s(&out)];
    args.extend(WAIVE);
    let o = capture(&args);
    let err = text(&o).1;
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains(&format!("{}: not a directory", s(&file))) && err.contains(&format!("{}: No such file", s(&none))), "{err}");

    // no strace on the PATH: the source cannot run, and the check says so
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let o = Command::new(bin()).arg("capture").args(["--check", "--root", s(&root), "-o", s(&out)]).args(WAIVE).env("PATH", s(&d)).output().unwrap();
    let err = text(&o).1;
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("source") && err.contains("strace: not found on the PATH"), "{err}");
}

#[test]
fn another_capture_on_the_host_fails_alone_unless_it_is_of_the_same_capture_id() {
    let d = tmp("alone");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let ready = d.join("ready");
    let script = format!("touch {}; exec sleep 30", s(&ready));
    let mut first = Command::new(bin())
        .arg("capture")
        .args(["--root", s(&root), "-o", s(&d.join("first")), "--capture-id", "job-a"])
        .args(WAIVE)
        .args(["--", "sh", "-c", &script])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let until = Instant::now() + Duration::from_secs(20);
    while !ready.exists() {
        assert!(Instant::now() < until, "the first capture never started");
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = first.id().to_string();
    let dry = |id: &str| capture(&["--check", "--root", s(&root), "-o", s(&d.join("second")), "--capture-id", id, "--accept", "clock"]);
    let o = dry("job-b");
    let err = text(&o).1;
    assert_eq!(o.status.code(), Some(1), "{err}");
    let line = err.lines().find(|l| l.contains(" alone ")).unwrap();
    assert!(line.contains("FAILED") && line.contains(&pid), "{err}");
    // of the same capture id it is a sibling, never named (other tests' captures may be)
    let o = dry("job-a");
    let line = text(&o).1.lines().find(|l| l.contains(" alone ")).unwrap().to_string();
    assert!(!line.split(|c: char| !c.is_ascii_digit()).any(|w| w == pid), "{line}");
    unsafe { libc::kill(first.id() as i32, libc::SIGTERM) };
    let _ = first.wait();
}

#[test]
fn a_command_a_signal_ends_ends_the_tool_by_it_once_the_record_is_written() {
    use std::os::unix::process::ExitStatusExt;
    let d = tmp("killed");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let out = d.join("cap");
    let mut args = vec!["--root", s(&root), "-o", s(&out)];
    args.extend(WAIVE);
    args.extend(["--", "sh", "-c", "kill -KILL $$"]);
    let o = capture(&args);
    assert_eq!(o.status.signal(), Some(libc::SIGKILL), "{:?} {}", o.status, text(&o).1);
    let rec = record(&out);
    assert_eq!(rec["exit"], serde_json::json!({"signal": "SIGKILL"}));
    assert!(rec["interrupted"].is_null());
}

#[test]
fn a_dry_check_on_several_ranks_compares_them_and_makes_no_directory() {
    let d = tmp("ranks-dry");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let coordinator = format!("127.0.0.1:{}", free_port());
    let children: Vec<_> = (0..2)
        .map(|r| {
            let c = Command::new(bin())
                .arg("capture")
                .args(["--check", "--source", "strace", "--root", s(&root), "-o"])
                .arg(d.join(format!("r{r}")))
                .args(["--ranks", "2", "--rank", &r.to_string(), "--coordinator", &coordinator])
                .args(WAIVE)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            if r == 0 {
                std::thread::sleep(Duration::from_millis(100));
            }
            c
        })
        .collect();
    for (r, c) in children.into_iter().enumerate() {
        let o = c.wait_with_output().unwrap();
        let err = text(&o).1;
        assert_eq!(o.status.code(), Some(0), "rank {r}: {err}");
        for c in ["release", "same-source", "mounts", "clock-offset"] {
            assert!(err.contains(c), "rank {r} {c}: {err}");
        }
        assert!(err.contains("rank 1 ("), "rank {r} prints every node's rows: {err}");
        assert!(!d.join(format!("r{r}")).exists());
    }
}

/// A rank whose capture is written waits for the others' as long as their commands run, says so,
/// and a Ctrl-C ends the wait: its own capture is whole, and rank 0's set says why it is not
/// (RC4 review: the signals were caught and never looked at, so only a SIGKILL ended it).
#[test]
fn a_signal_ends_a_rank_s_wait_for_the_others() {
    for waits in [1usize, 0] {
        let d = tmp(&format!("ranks-leave-{waits}"));
        let root = d.join("data");
        std::fs::create_dir_all(&root).unwrap();
        let coordinator = format!("127.0.0.1:{}", free_port());
        let mut children: Vec<_> = (0..2usize)
            .map(|r| {
                let mut c = Command::new(bin());
                c.arg("capture").args(["--source", "strace", "--root", s(&root), "-o"]).arg(d.join(format!("r{r}")));
                c.args(["--ranks", "2", "--rank", &r.to_string(), "--coordinator", &coordinator]).args(WAIVE);
                c.args(["--", "sleep", if r == waits { "0" } else { "20" }]);
                c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
            })
            .collect();
        let rec = d.join(format!("r{waits}")).join("capture.json");
        let t = std::time::Instant::now();
        while !std::fs::read_to_string(&rec).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).is_some_and(|r| r["complete"] == true) {
            assert!(t.elapsed() < Duration::from_secs(60), "no record");
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(1500));
        let t = std::time::Instant::now();
        assert_eq!(unsafe { libc::kill(children[waits].id() as i32, libc::SIGINT) }, 0);
        while children[waits].try_wait().unwrap().is_none() && t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let took = t.elapsed();
        let outs: Vec<Output> = children.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
        let err = text(&outs[waits]).1;
        // rank 0 gives the others 5 s to hear why
        assert!(took < Duration::from_secs(12), "rank {waits} went on waiting for {took:?}: {err}");
        assert_eq!(outs[waits].status.code(), Some(1), "{err}");
        assert!(err.contains("waiting for the other ranks' captures to end") && err.contains(&format!("SIGINT on rank {waits} as it waited for the other ranks' captures")), "{err}");
        for r in 0..2 {
            assert_eq!(record(&d.join(format!("r{r}")))["exit"], serde_json::json!({"status": 0}), "rank {r}: {}", text(&outs[r]).1);
        }
        let set: Value = serde_json::from_str(&std::fs::read_to_string(d.join("r0").join("capture-set.json")).unwrap()).unwrap();
        assert!(set["status"].as_str().unwrap().contains(&format!("SIGINT on rank {waits}")), "{set}");
    }
}

#[test]
fn a_rank_lost_during_the_capture_leaves_rank_0_s_set_incomplete() {
    let d = tmp("ranks-lost");
    // rank 1's command kills rank 1's capture tool (its grandparent: sh, strace, the tool)
    let outs = ranks(&d, 2, |r| d.join(format!("r{r}")), |r| if r == 1 { "kill -KILL $(awk '{print $4}' /proc/$PPID/stat)".to_string() } else { "sleep 1".to_string() });
    assert_eq!(outs[0].status.code(), Some(1), "{}", text(&outs[0]).1);
    let set: Value = serde_json::from_str(&std::fs::read_to_string(d.join("r0").join("capture-set.json")).unwrap()).unwrap();
    assert!(set["status"].as_str().unwrap().starts_with("incomplete: "), "{set}");
    // rank 0's own capture is whole
    assert_eq!(record(&d.join("r0"))["exit"], serde_json::json!({"status": 0}));
}

/// What `cmd` makes of the capture `cap`, and its standard error.
fn read(cap: &Path, root: &Path, cmd: &[&str]) -> (Value, String) {
    let o = Command::new(bin()).args(cmd).args([s(cap), "--root", s(root)]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", text(&o).1);
    (serde_json::from_slice(&o.stdout).unwrap(), text(&o).1)
}

/// What is left of a strace capture killed with its strace is read with a warning (RC10): it had
/// none, its record naming a trace with no sum of it.
#[test]
fn a_killed_strace_capture_is_read_as_incomplete() {
    use std::os::unix::process::CommandExt;
    let d = tmp("killed-read");
    let (root, out) = (d.join("data"), d.join("cap"));
    std::fs::create_dir(&root).unwrap();
    let job = format!("for i in $(seq 400); do echo x > {}/$$-$i; sleep 0.05; done", s(&root));
    let mut c = Command::new(bin());
    c.args(["capture", "--source", "strace", "--root", s(&root), "-o", s(&out)]).args(WAIVE).args(["--", "sh", "-c", &job]);
    let mut child = c.process_group(0).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    wait_for("the command never wrote", 60, || std::fs::read_dir(&root).unwrap().count() > 4);
    unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
    child.wait().unwrap();
    for cmd in [&["metrics"][..], &["digest", "--no-questions"]] {
        let (doc, err) = read(&out, &root, cmd);
        let why = doc["notes"]["capture_incomplete"].as_str().unwrap_or("none");
        assert!(why.contains("the capture did not finish") && err.contains(why), "{cmd:?}: {why} {err}");
    }
}

/// A set of three ranks that lost one is read from the two there are (RC10): it was refused.
#[test]
fn a_set_that_lost_a_rank_is_read_from_the_others() {
    let d = tmp("set-read");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    let job = format!("for i in $(seq 20); do echo x > {}/$$-$i; sleep 0.05; done", s(&root));
    // rank 1's command kills rank 1's capture tool
    let outs = ranks(&d, 3, |r| d.join(format!("r{r}")), |r| if r == 1 { "kill -KILL $(awk '{print $4}' /proc/$PPID/stat)".to_string() } else { job.clone() });
    assert_eq!(outs[2].status.code(), Some(1), "{}", text(&outs[2]).1);
    let (doc, err) = read(&d.join("r0"), &root, &["metrics"]);
    let why = doc["notes"]["capture_incomplete"].as_str().unwrap_or("none");
    let found: Vec<i64> = doc["capture_set"]["nodes"].as_array().unwrap().iter().map(|n| n["rank"].as_i64().unwrap()).collect();
    assert_eq!((found, &doc["instances"], &doc["total"]["counts"]["write"]), (vec![0, 2], &serde_json::json!(2), &serde_json::json!(40)));
    assert!(why.contains("rank 1") && why.contains("no capture of 1 of its 3 ranks (1)") && err.contains(why), "{why} {err}");
}

#[test]
fn a_program_outside_the_command_is_not_in_a_strace_capture() {
    let t = tmp("others");
    let root = t.join("data");
    let out = t.join("cap");
    let o = crate::capture_ebpf::beside_an_outsider(&t, &root, |insider| capture(&[&WAIVE[..], &["--source", "strace", "--root", s(&root), "-o", s(&out), "--", "python3", s(insider), s(&root)]].concat()));
    assert!(o.status.success(), "{:?}", text(&o));
    let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(body.contains("insider-19") && body.contains("insider-child-2"), "the command's own calls: {body}");
    assert!(!body.contains("/outsider-"), "a program outside the command reached the trace");
}

/// Captured from a directory a link leads to, with the root given relative, the root is counted by
/// the name `$PWD` gives it and by its own alike: the record says what `$PWD` was (RC6).
#[test]
fn a_directory_reached_by_a_link_is_recorded_by_both_names() {
    let t = tmp("pwd");
    std::fs::create_dir_all(t.join("real/u/data")).unwrap();
    std::os::unix::fs::symlink("real", t.join("home")).unwrap();
    let (by_link, out) = (t.join("home/u"), t.join("cap"));
    let run = |pwd: &Path, out: &Path| {
        let args = [&["capture"], &WAIVE[..], &["--source", "strace", "--root", "data", "-o", s(out), "--", "sh", "-c", "mkdir data/a \"$PWD/data/b\"; rmdir data/b \"$PWD/data/a\"; echo x > \"$PWD/data/f\"; rm data/f"]].concat();
        let o = Command::new(bin()).args(args).current_dir(&by_link).env("PWD", pwd).output().unwrap();
        assert!(o.status.success(), "{:?}", text(&o));
        record(out)["command"].clone()
    };
    assert_eq!(run(&by_link, &out)["pwd"], s(&by_link));
    let total = |root: &Path| {
        let o = Command::new(bin()).args(["metrics", s(&out), "--root", s(root)]).output().unwrap();
        assert!(o.status.success() && !text(&o).1.contains("link"), "{:?}", text(&o));
        let doc: Value = serde_json::from_slice(&o.stdout).unwrap();
        ["mkdir", "rmdir", "open", "write", "unlink"].map(|k| doc["total"]["counts"][k].as_u64())
    };
    for root in [by_link.join("data"), t.join("real/u/data").canonicalize().unwrap()] {
        assert_eq!(total(&root), [2, 2, 1, 1, 1].map(Some), "{}", root.display());
    }
    // a `$PWD` that is another directory's name, or this one's own, is not kept
    assert_eq!(run(Path::new("/"), &t.join("cap2")).get("pwd"), None);
}

/// A command that crashed was captured whole: strace ends by its command's signal, and the core
/// the kernel then writes of strace itself, where cores go to a program, was taken for messages
/// of a trace it could not write. (Where cores go to a file, strace leaves none, and this shows
/// nothing.)
#[test]
fn a_command_that_crashes_is_captured_whole() {
    let d = tmp("crash");
    let root = d.join("data");
    std::fs::create_dir(&root).unwrap();
    for sig in ["SEGV", "ABRT", "KILL"] {
        let out = d.join(sig);
        let o = start(Path::new(bin()), "strace", &root, &out, &["--requests", "none"], &["sh", "-c", &format!("kill -{sig} $$")]).wait_with_output().unwrap();
        let rec = record(&out);
        assert_eq!((rec["exit"]["signal"].as_str(), rec["complete"].as_bool()), (Some(format!("SIG{sig}").as_str()), Some(true)), "{} {}", rec["incomplete_because"], text(&o).1);
    }
}

/// `-o` naming a file (`-o trace.txt`, as strace's) was said to be a directory that is not empty.
#[test]
fn an_output_that_is_a_file_is_said_to_be_one() {
    let d = tmp("out-file");
    let (root, out) = (d.join("data"), d.join("trace.txt"));
    std::fs::create_dir(&root).unwrap();
    std::fs::write(&out, "mine").unwrap();
    let o = start(Path::new(bin()), "strace", &root, &out, &["--requests", "none"], &["true"]).wait_with_output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", text(&o).1);
    assert!(text(&o).1.contains("trace.txt: is not a directory: -o names the directory"), "{}", text(&o).1);
    assert_eq!(std::fs::read(&out).unwrap(), b"mine");
}

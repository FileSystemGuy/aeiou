//! `aeiou-trace capture --source ebpf` (`DESIGN_REVIEW.md` §3.96 "Phase 3", brief item 54):
//! the same command captured under strace and under eBPF gives the same parsed calls (every op
//! of the export, lane by lane, and the metrics), through threads, a fork, `dup`, `chdir`, and
//! relative paths; a ring buffer too small loses events and says so loudly; the command's
//! environment is the user's although the tool is secure-exec; the probes need privilege. The
//! pieces without a kernel (the table, BTF, the loss record) are the unit tests of `ebpf.rs`,
//! the converter's of `ebpf_text.rs`.
//!
//! The probes need `CAP_BPF` and `CAP_PERFMON`: each test runs a copy of the binary given them
//! with `sudo -n setcap` (password-less in CI; locally, `sudo -v` first), or through
//! `tests/aeiou_grant_ebpf.py` where a developer installed it. The tests named `..._as_root` capture
//! as root (POSIX AIO's uprobes, the host's fault-around): `sudo -n` as a whole. Never skipped:
//! without sudo the test fails and says how; `dev.sh` leaves these tests out only when
//! `AEIOU_WITHOUT` names `ebpf`, and the root ones alone when it names `ebpf-root`.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_aeiou-trace")
}

fn tmp(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("capture-ebpf", tag)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The grant a developer installs from `tests/aeiou_grant_ebpf.py`, allowed password-less by sudoers.
const GRANT: &str = "/usr/local/sbin/aeiou-grant-ebpf";

/// A copy of the built binary with the file capabilities the probes need, made once per binary
/// (named by its SHA-256, so a build that links the same bytes again keeps the grant) on the
/// temporary directory's disk.
fn privileged() -> PathBuf {
    use sha2::Digest;
    let sha: String = sha2::Sha256::digest(std::fs::read(bin()).unwrap()).iter().take(8).map(|b| format!("{b:02x}")).collect();
    let dir = std::env::temp_dir().join(format!("aeiou-capture-ebpf-bin-{sha}"));
    let exe = dir.join("aeiou-trace");
    let granted = || {
        Command::new("getcap").arg(&exe).output().is_ok_and(|o| {
            let t = String::from_utf8_lossy(&o.stdout);
            t.contains("cap_bpf") && t.contains("cap_perfmon")
        })
    };
    if exe.exists() && granted() {
        crate::common::used(&dir);
        return exe;
    }
    sweep_copies(&std::env::temp_dir());
    std::fs::create_dir_all(&dir).unwrap();
    let part = dir.join(format!("aeiou-trace.{}", std::process::id()));
    std::fs::copy(bin(), &part).unwrap();
    // a developer's machine may allow the grant alone, password-less (tests/aeiou_grant_ebpf.py); CI's
    // sudo has no password
    let o = if Path::new(GRANT).exists() {
        Command::new("sudo").args(["-n", GRANT]).arg(&part).output().unwrap()
    } else {
        Command::new("sudo").args(["-n", "setcap", "cap_bpf,cap_perfmon+ep"]).arg(&part).output().unwrap()
    };
    if !o.status.success() {
        let _ = std::fs::remove_file(&part);
    }
    assert!(
        o.status.success(),
        "granting cap_bpf,cap_perfmon+ep to {}: {} (the eBPF tests need it: install tests/aeiou_grant_ebpf.py as it says, or run `sudo -v` first, or leave them out with AEIOU_WITHOUT=ebpf)",
        part.display(),
        String::from_utf8_lossy(&o.stderr).trim()
    );
    std::fs::rename(&part, &exe).unwrap();
    exe
}

/// Remove the copies of builds that no run has used for a day, 130 MB each (RC4: 65 of them after
/// one), but for one a process runs. That is told by its command line, which any process may read
/// where `/proc/PID/exe` of a binary with capabilities is refused.
fn sweep_copies(tmp: &Path) {
    let running: Vec<Vec<u8>> = std::fs::read_dir("/proc").unwrap().flatten().filter_map(|p| std::fs::read(p.path().join("cmdline")).ok()).collect();
    crate::common::sweep(tmp, |n| {
        let ours = n.strip_prefix("aeiou-capture-ebpf-bin-").is_some_and(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        let at = tmp.join(n);
        ours && !running.iter().any(|c| c.windows(s(&at).len()).any(|w| w == s(&at).as_bytes()))
    });
}

#[test]
fn a_sweep_of_copies_keeps_the_recent_and_the_running() {
    let t = tmp("sweep");
    let name = |k: usize| format!("aeiou-capture-ebpf-bin-{k:016x}");
    for d in [name(1), name(2), name(3), "aeiou-capture-ebpf-bin-notes".into()] {
        std::fs::create_dir(t.join(&d)).unwrap();
        std::fs::copy("/bin/sleep", t.join(&d).join("aeiou-trace")).unwrap();
        std::fs::File::open(t.join(&d)).unwrap().set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(90_000)).unwrap();
    }
    crate::common::used(&t.join(name(2)));
    let mut run = Command::new(t.join(name(3)).join("aeiou-trace")).arg("60").spawn().unwrap();
    sweep_copies(&t);
    run.kill().unwrap();
    run.wait().unwrap();
    let mut left: Vec<String> = std::fs::read_dir(&*t).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    assert_eq!(left, [name(2), name(3), "aeiou-capture-ebpf-bin-notes".into()]);
}

/// The checks a test on a shared machine waives (`tests/capture.rs`), and `fault-around`, which
/// fails on a host at the kernel's default under the file capabilities (no root to set it;
/// `faults_on_a_mapping_are_traced_as_runs` and `the_fault_around_check_refuses_or_passes_as_the_host_is`
/// are its tests).
const WAIVE: [&str; 6] = ["--accept", "alone", "--accept", "clock", "--accept", "fault-around"];

fn capture(exe: &Path, args: &[&str]) -> Output {
    Command::new(exe).arg("capture").args(WAIVE).args(args).output().unwrap()
}

/// The host's `fault_around_bytes`, held by a test that changes it (every capture as root sets
/// it to a page for its command, then puts it back) or whose faults depend on it, for as long as
/// the test runs: tests run in parallel, and a capture as root ending put it back under a
/// capture of the faults test's (CI, 2026-11-05). A lock on a file of the temporary directory,
/// so it holds across nextest's processes; released when dropped.
fn fault_around_lock() -> std::fs::File {
    use std::os::fd::AsRawFd;
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(std::env::temp_dir().join("aeiou-capture-ebpf-fault-around.lock")).unwrap();
    assert_eq!(unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) }, 0, "{}", std::io::Error::last_os_error());
    f
}

/// A capture as root, of the built binary with no file capabilities: POSIX AIO's uprobes need
/// `CAP_SYS_ADMIN` (DESIGN_REVIEW.md §3.98 "Phase 4 step 4", brief item 68). `sudo -n`, as the
/// grant is (password-less in CI; locally after `sudo -v` in a terminal); what it wrote under
/// `own` is given back to the user after. Its test holds `fault_around_lock`.
fn capture_as_root(args: &[&str], own: &Path) -> Output {
    // under `cargo llvm-cov` the profile's path goes through sudo's reset environment, so the
    // code only root runs is measured too; elsewhere `env` adds nothing
    let profile: Vec<String> = std::env::var("LLVM_PROFILE_FILE").into_iter().map(|p| format!("LLVM_PROFILE_FILE={p}")).collect();
    let o = Command::new("sudo").args(["-n", "env"]).args(&profile).args([bin(), "capture"]).args(WAIVE).args(args).output().unwrap();
    assert!(!text(&o).contains("sudo: a password is required"), "the POSIX AIO tests capture as root: run `sudo -v` in a terminal first, or leave the eBPF tests out with AEIOU_WITHOUT=ebpf");
    let id = |f: &str| String::from_utf8(Command::new("id").arg(f).output().unwrap().stdout).unwrap().trim().to_string();
    let c = Command::new("sudo").args(["-n", "chown", "-R", &format!("{}:{}", id("-u"), id("-g"))]).arg(own).output().unwrap();
    assert!(c.status.success(), "{}", text(&c));
    o
}

fn record(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("capture.json")).unwrap()).unwrap()
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// A program of many kinds of call under `root`: writes and reads of every family, `dup`,
/// `lseek`, `fstat`, `chdir` and relative paths after it, a rename and a listing, four
/// threads in turn, a forked child, unlink and rmdir.
const PROGRAM: &str = r#"
import os, sys, threading
d = sys.argv[1]
os.makedirs(d + "/sub", exist_ok=True)
fd = os.open(d + "/a", os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
os.write(fd, b"x" * 10000); os.pwrite(fd, b"y" * 100, 20000); os.writev(fd, [b"a" * 10, b"b" * 20]); os.fsync(fd); os.close(fd)
fd = os.open(d + "/a", os.O_RDONLY)
os.read(fd, 4096); os.pread(fd, 100, 5000); os.lseek(fd, 0, os.SEEK_SET); os.readv(fd, [bytearray(10), bytearray(30)])
fd2 = os.dup(fd); os.read(fd2, 7); os.close(fd2); os.fstat(fd); os.close(fd)
os.chdir(d)
os.rename("a", "sub/b"); os.stat("sub/b"); list(os.scandir("sub"))
def w(i):
    f = os.open("t%d" % i, os.O_CREAT | os.O_RDWR, 0o600); os.write(f, b"z" * (1000 * (i + 1))); os.pread(f, 10, 0); os.close(f)
# one after another: the metrics' distances across threads depend on how threads interleave,
# which differs from run to run under any source
for i in range(4):
    t = threading.Thread(target=w, args=(i,)); t.start(); t.join()
pid = os.fork()
if pid == 0:
    f = os.open("child", os.O_CREAT | os.O_WRONLY, 0o600); os.write(f, b"c" * 333); os.close(f); os._exit(0)
os.waitpid(pid, 0)
os.unlink("sub/b"); os.rmdir("sub")
try:
    os.open("missing", os.O_RDONLY)
except OSError:
    pass
"#;

/// The export of a capture's trace without what timing decides: its header's counts, and each
/// lane's ops in order without their times, the lanes sorted (their numbers are the order
/// threads first appeared, which the scheduler decides).
fn parsed(exe_dir: &Path, root: &Path) -> (Value, Vec<Vec<Value>>) {
    let out = exe_dir.join("export.jsonl");
    let o = Command::new(bin()).args(["export", "--root", s(root), "-o", s(&out), s(exe_dir)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let body = std::fs::read_to_string(&out).unwrap();
    let mut lines = body.lines();
    let mut head: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    head.as_object_mut().unwrap().remove("root");
    // each process as how many lanes are its and whether its end was seen: when is timing's
    if let Some(of) = head.get_mut("processes") {
        let mut each: std::collections::BTreeMap<String, (u64, bool)> = Default::default();
        for l in of.as_array().unwrap() {
            let e = each.entry(l[0].to_string()).or_insert((0, !l[1].is_null()));
            e.0 += 1;
        }
        let mut each: Vec<_> = each.into_values().collect();
        each.sort();
        *of = serde_json::json!(each);
    }
    let mut lanes: Vec<Vec<Value>> = Vec::new();
    for l in lines {
        let mut v: Value = serde_json::from_str(l).unwrap();
        let lane = v["lane"].as_u64().unwrap() as usize;
        let m = v.as_object_mut().unwrap();
        for k in ["lane", "t", "dur"] {
            m.remove(k);
        }
        if lanes.len() <= lane {
            lanes.resize(lane + 1, Vec::new());
        }
        lanes[lane].push(v);
    }
    // an open's id is the order of opens across lanes, which timing decides too
    for lane in lanes.iter_mut() {
        for op in lane.iter_mut() {
            op.as_object_mut().unwrap().remove("fd");
        }
    }
    lanes.sort_by_key(|l| serde_json::to_string(l).unwrap());
    (head, lanes)
}

fn metrics(dir: &Path, root: &Path) -> Value {
    let o = Command::new(bin()).args(["metrics", "--root", s(root), s(dir)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let mut v: Value = serde_json::from_str(&String::from_utf8_lossy(&o.stdout)).unwrap();
    v.as_object_mut().unwrap().remove("trace");
    v
}

/// One capture of the program under `source`, its data under the same root each time.
fn run(exe: &Path, source: &str, t: &Path, root: &Path, extra: &[&str]) -> (PathBuf, Output) {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root).unwrap();
    let prog = t.join("program.py");
    std::fs::write(&prog, PROGRAM).unwrap();
    let out = t.join(format!("cap-{source}"));
    let mut args = vec!["--source", source, "--root", s(root), "-o", s(&out)];
    args.extend_from_slice(extra);
    args.extend(["--", "python3", s(&prog), s(root)]);
    let o = capture(exe, &args);
    (out, o)
}

#[test]
fn ebpf_gives_the_calls_strace_gives() {
    let exe = privileged();
    let t = tmp("same");
    let root = t.join("data");
    let (st, o) = run(Path::new(bin()), "strace", &t, &root, &[]);
    assert!(o.status.success(), "{}", text(&o));
    let (eb, o) = run(&exe, "ebpf", &t, &root, &[]);
    assert!(o.status.success(), "{}", text(&o));

    let rec = record(&eb);
    assert_eq!(rec["source"]["name"], "ebpf");
    assert_eq!(rec["source"]["privilege"], "cap_bpf,cap_perfmon");
    // POSIX AIO's uprobes need CAP_SYS_ADMIN: under file capabilities it is said why, and the
    // trace's POSIX AIO is strace's (brief item 68)
    assert_eq!(rec["posix_aio"]["traced"], false, "{}", rec["posix_aio"]);
    assert!(rec["posix_aio"]["why"].as_str().unwrap().contains("CAP_SYS_ADMIN"), "{}", rec["posix_aio"]);
    assert!(rec["not_seen"].to_string().contains("which thread issued a POSIX AIO request"), "{}", rec["not_seen"]);
    assert_eq!(rec["complete"], true, "{}", rec["losses"]);
    assert_eq!(rec["losses"]["events"], 0);
    assert_eq!(rec["reader"]["file"], "syscalls.bin");
    assert!(rec["reader"]["records"].as_u64().unwrap() > 100, "{}", rec["reader"]);
    assert_eq!(rec["conversion"]["exits_without_entry"], 0, "{}", rec["conversion"]);
    assert_eq!(rec["conversion"]["descriptors_unresolved"], 0, "{}", rec["conversion"]);
    assert_eq!(rec["exit"]["status"], 0);
    assert!(eb.join("syscalls.bin").is_file() && eb.join("trace.txt").is_file());
    assert_eq!(record(&st)["complete"], true);

    let (sh, sl) = parsed(&st, &root);
    let (eh, el) = parsed(&eb, &root);
    assert_eq!(eh, sh, "the exports' headers");
    assert_eq!(el.len(), 6, "the main thread, four threads, the child: {el:#?}");
    for (a, b) in sl.iter().zip(el.iter()) {
        assert_eq!(b, a, "a lane's ops: strace {a:#?}\nebpf {b:#?}");
    }
    assert_eq!(el, sl);
    // the same numbers; each says which source took it (its capture.json's, G25, 2026-12-17)
    let (mut me, mut ms) = (metrics(&eb, &root), metrics(&st, &root));
    assert_eq!((me["source"].as_str(), ms["source"].as_str()), (Some("ebpf"), Some("strace")));
    me["source"] = Value::Null;
    ms["source"] = Value::Null;
    assert_eq!(me, ms);

    // the trace begins at the command's exec, as strace's does, after the header of its format
    // when io_uring's requests are traced (DESIGN_REVIEW.md §3.98)
    let first = std::fs::read_to_string(eb.join("trace.txt")).unwrap();
    let mut lines = first.lines();
    let mut first = lines.next().unwrap();
    // and libaio's completions (phase 4 step 3), and POSIX AIO (step 4)
    let paio = "aeiou_aio_read aeiou_aio_write aeiou_aio_fsync aeiou_lio_listio aeiou_aio_serve aeiou_aio_suspend aeiou_aio_return aeiou_aio_cancel aeiou_aio_refused";
    let kinds = [("uring", "aeiou_uring_sqe aeiou_uring_cqe"), ("faults", "aeiou_fault"), ("aio", "aeiou_aio_issue aeiou_aio_complete"), ("posix_aio", paio)]
        .iter()
        .filter(|(k, _)| rec[*k]["traced"] == true)
        .map(|(_, v)| *v)
        .collect::<Vec<_>>()
        .join(" ");
    if !kinds.is_empty() {
        assert!(first.starts_with("0 ") && first.contains(&format!(" --- aeiou: trace format 1, records {kinds} ---")), "{first}");
        first = lines.next().unwrap();
        if rec["faults"]["first_touch_observed"] == false {
            assert!(first.starts_with("0 ") && first.contains(" --- aeiou: faults: a first touch of a page may not fault"), "{first}");
            first = lines.next().unwrap();
        }
    }
    assert!(first.contains(" execve(\"") && first.contains("python3"), "{first}");
    // the failed open, as strace prints it
    let body = std::fs::read_to_string(eb.join("trace.txt")).unwrap();
    assert!(body.contains("\"missing\", O_RDONLY|O_CLOEXEC) = -1 ENOENT (No such file or directory) <"), "{body}");
    assert!(body.contains("+++ exited with 0 +++"));
    // execve's arguments and environment are not copied: no secret of them in the trace
    assert!(!body.contains("PATH="), "the environment reached the trace");
}

#[test]
fn a_full_buffer_loses_events_and_says_so() {
    let exe = privileged();
    let t = tmp("loss");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let eb = t.join("cap");
    // cached calls as fast as a thread makes them, into the smallest ring buffer
    let burst = format!("import os\nf = os.open({:?}, os.O_CREAT | os.O_RDWR)\nfor i in range(300000): os.pread(f, 1, 0)\n", s(&root.join("f")));
    let o = capture(&exe, &["--source", "ebpf", "--buffer", "64KiB", "--root", s(&root), "-o", s(&eb), "--", "python3", "-c", &burst]);
    // the command's status, as ever
    assert!(o.status.success(), "{}", text(&o));
    let err = text(&o);
    let rec = record(&eb);
    assert_eq!(rec["complete"], false);
    let lost = rec["losses"]["events"].as_u64().unwrap();
    assert!(lost > 0, "{}", rec["losses"]);
    assert!(err.contains(&format!("THE TRACE IS INCOMPLETE: {lost} event(s) lost")), "{err}");
    assert!(err.contains("--buffer ") && err.contains("--source strace"), "{err}");
    assert!(rec["losses"]["suggested_buffer"].as_u64().unwrap() >= 8192);
    assert!(!rec["losses"]["windows"].as_array().unwrap().is_empty());
    let body = std::fs::read_to_string(eb.join("trace.txt")).unwrap();
    assert!(body.contains("--- aeiou: ") && body.contains("event(s) lost on cpu"), "no loss marker");
    // the readers still read it: the marker is a line they skip
    let o = Command::new(bin()).args(["metrics", "--root", s(&root), s(&eb)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
}

#[test]
fn the_command_keeps_the_users_environment() {
    let exe = privileged();
    let t = tmp("env");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let out = t.join("cap");
    let dump = t.join("env.txt");
    // a secure-exec binary's glibc strips LD_LIBRARY_PATH and TMPDIR from its own environment
    let o = Command::new(&exe)
        .arg("capture")
        .args(WAIVE)
        .args(["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "sh", "-c", &format!("env > {}", s(&dump))])
        .env("LD_LIBRARY_PATH", "/nonexistent-aeiou-test")
        .env("TMPDIR", "/tmp")
        .env("AEIOU_TEST_MARK", "kept")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let env = std::fs::read_to_string(&dump).unwrap();
    for want in ["LD_LIBRARY_PATH=/nonexistent-aeiou-test", "TMPDIR=/tmp", "AEIOU_TEST_MARK=kept"] {
        assert!(env.lines().any(|l| l == want), "{want} not in the command's environment:\n{env}");
    }
}

#[test]
fn the_command_status_and_a_missing_program() {
    let exe = privileged();
    let t = tmp("status");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let o = capture(&exe, &["--source", "ebpf", "--root", s(&root), "-o", s(&t.join("a")), "--", "sh", "-c", "exit 7"]);
    assert_eq!(o.status.code(), Some(7), "{}", text(&o));
    assert_eq!(record(&t.join("a"))["exit"]["status"], 7);
    let o = capture(&exe, &["--source", "ebpf", "--root", s(&root), "-o", s(&t.join("b")), "--", "no-such-program-aeiou"]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("no-such-program-aeiou: not found on the PATH"), "{}", text(&o));
}

#[test]
fn the_command_starts_with_the_signals_it_would_have() {
    crate::capture::the_command_starts_with_the_callers_signals(&privileged(), "ebpf");
}

/// A command the kernel cannot execute: the reason on standard error, as strace gives one
/// (RC2 review, C17).
#[test]
fn a_command_that_cannot_be_executed_says_why() {
    let exe = privileged();
    let t = tmp("noexec");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let script = t.join("no-interpreter");
    std::fs::write(&script, "echo hello\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let run = |tag: &str, prog: &str| capture(&exe, &["--source", "ebpf", "--root", s(&root), "-o", s(&t.join(tag)), "--", prog]);
    let o = run("b", s(&script));
    assert_eq!(o.status.code(), Some(127), "{}", text(&o));
    assert!(text(&o).contains(&format!("aeiou-trace capture: {}: cannot be executed: Exec format error\n", s(&script))), "{}", text(&o));
    assert_eq!(record(&t.join("b"))["exit"]["status"], 127);
    // one that is not there, or no file: seen before anything is made
    for (prog, why) in [("./nope-aeiou", "No such file or directory"), (s(&root), "not a file that can be executed")] {
        let o = run("a", prog);
        assert_eq!(o.status.code(), Some(1), "{}", text(&o));
        assert!(text(&o).contains(&format!("{prog}: {why}")) && !t.join("a").exists(), "{}", text(&o));
    }
}

#[test]
fn every_signal_sent_to_the_tool_reaches_the_command() {
    crate::capture::the_signals_sent_to_the_tool_reach_the_command(&privileged(), "ebpf");
}

#[test]
fn a_signal_before_the_command_starts_starts_nothing() {
    crate::capture::a_signal_before_the_start_starts_nothing(&privileged(), "ebpf");
}

#[test]
fn a_signal_ends_a_capture_the_command_has_left() {
    crate::capture::a_signal_ends_a_capture_of_processes_left_behind(&privileged(), "ebpf");
}

#[test]
fn a_ctrl_c_leaves_the_workers_of_a_script_traced_to_their_end() {
    crate::capture::a_ctrl_c_leaves_the_workers_traced_to_their_end(&privileged(), "ebpf");
}

/// libaio by its system calls, and vectored reads: `N` reads of a page in one `io_submit`, their
/// results in one `io_getevents`, then a `readv` of 200 parts.
const AIO: &str = r#"
import ctypes, os, platform, struct, sys
path, n = sys.argv[1], int(sys.argv[2])
arm = platform.machine() == "aarch64"
SETUP, SUBMIT, GETEVENTS = (0, 2, 4) if arm else (206, 209, 208)
c = ctypes.CDLL(None, use_errno=True)
fd = os.open(path, os.O_RDONLY)
ctx = ctypes.c_ulong(0)
assert c.syscall(SETUP, ctypes.c_long(n), ctypes.byref(ctx)) == 0, ctypes.get_errno()
buf = ctypes.create_string_buffer(4096)
cbs = ctypes.create_string_buffer(64 * n)
for i in range(n):
    struct.pack_into("<QIIHhIQQqQII", cbs, 64 * i, i, 0, 0, 0, 0, fd, ctypes.addressof(buf), 4096, 4096 * (i % 64), 0, 0, 0)
ptrs = (ctypes.c_void_p * n)(*[ctypes.addressof(cbs) + 64 * i for i in range(n)])
assert c.syscall(SUBMIT, ctx, ctypes.c_long(n), ptrs) == n, ctypes.get_errno()
ev = ctypes.create_string_buffer(32 * n)
assert c.syscall(GETEVENTS, ctx, ctypes.c_long(n), ctypes.c_long(n), ev, None) == n
assert os.readv(fd, [bytearray(10) for _ in range(200)]) == 2000
"#;

/// An `io_submit` of any length is traced whole, and one past what the probes can copy is said
/// so: the trace is not `complete` (RC2 review, C6).
#[test]
fn an_io_submit_is_traced_whole_or_not_complete() {
    let exe = privileged();
    let t = tmp("aio-long");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("big"), vec![7u8; 64 * 4096]).unwrap();
    let prog = t.join("aio.py");
    std::fs::write(&prog, AIO).unwrap();
    let run = |source: &str, n: u64| {
        let out = t.join(format!("{source}-{n}"));
        let o = capture(if source == "ebpf" { &exe } else { Path::new(bin()) }, &["--source", source, "--root", s(&root), "-o", s(&out), "--", "python3", s(&prog), s(&root.join("big")), &n.to_string()]);
        assert!(o.status.success(), "{source} {n}: {}", text(&o));
        let m = metrics(&out, &root);
        (record(&out), m, text(&o))
    };
    // one chunk, one past the entry's own 32, two chunks, several
    for n in [32u64, 64, 300, 1000] {
        let (_, sm, _) = run("strace", n);
        let (rec, em, _) = run("ebpf", n);
        assert_eq!(rec["complete"], true, "{n}: {} {}", rec["losses"], rec["conversion"]);
        for k in ["bytes_read", "counts", "request_size", "popularity_bytes"] {
            assert_eq!(em["total"][k], sm["total"][k], "{n}: {k}");
        }
        assert_eq!(em["total"]["counts"]["read"], n + 1, "{n}: {em:#}");
        assert!(em["notes"].as_object().unwrap().keys().all(|k| !k.contains("truncated")), "{n}: {}", em["notes"]);
    }
    let (rec, em, said) = run("ebpf", 9000);
    assert_eq!(rec["complete"], false, "{}", rec["conversion"]);
    let read = em["total"]["counts"]["read"].as_u64().unwrap();
    let lost = rec["conversion"]["array_elements_not_copied"].as_u64().unwrap();
    assert!(read > 7000 && lost > 0, "{read} read, {lost} not copied");
    assert_eq!(em["notes"]["aio_requests_truncated"], 9001 - read, "{}", em["notes"]);
    assert!(said.contains("THE TRACE IS INCOMPLETE") && rec["incomplete_because"][0].as_str().unwrap().contains("not copied"), "{said}");
}

/// Processes in a PID namespace of their own (`unshare -p`, a container the command runs) are
/// threads of their own in the trace, not all thread 0 (RC2 review, C3).
#[test]
fn processes_of_a_nested_pid_namespace_keep_their_threads() {
    let exe = privileged();
    let t = tmp("pidns");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("big"), vec![7u8; 5000]).unwrap();
    // unprivileged user namespaces, or where a host forbids them, root's
    let user = Command::new("unshare").args(["-Urpf", "true"]).output().unwrap().status.success();
    let ns: &[&str] = if user { &["unshare", "-Urpf"] } else { &["sudo", "-n", "unshare", "-pf"] };
    let job = format!("for i in 1 2 3; do head -c 5000 {} > /dev/null & done; wait", s(&root.join("big")));
    let out = t.join("cap");
    let o = Command::new(&exe).arg("capture").args(WAIVE).args(["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--"]).args(ns).args(["sh", "-c", &job]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let rec = record(&out);
    assert_eq!(rec["complete"], true, "{}", rec["losses"]);
    let c = &rec["conversion"];
    assert_eq!((c["entries_without_exit"].as_u64(), c["exits_without_entry"].as_u64(), c["descriptors_unresolved"].as_u64()), (Some(0), Some(0), Some(0)), "{c}");
    let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(body.lines().all(|l| !l.starts_with("0 ") || l.contains("--- aeiou: ")), "calls of thread 0: {body}");
    let m = metrics(&out, &root);
    assert_eq!((&m["total"]["counts"]["open"], &m["total"]["bytes_read"]), (&serde_json::json!(3), &serde_json::json!(15000)), "{m:#}");
}

/// A python program's export and metrics under strace and under eBPF.
fn both_sources(tag: &str, files: &[&str], prog: &str) -> [(Value, Vec<Vec<Value>>); 2] {
    let exe = privileged();
    let t = tmp(tag);
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    for n in files {
        std::fs::write(root.join(n), vec![7u8; 200]).unwrap();
    }
    ["strace", "ebpf"].map(|source| {
        let out = t.join(source);
        let o = capture(if source == "ebpf" { &exe } else { Path::new(bin()) }, &["--source", source, "--root", s(&root), "-o", s(&out), "--", "python3", "-c", prog, s(&root)]);
        assert!(o.status.success(), "{}", text(&o));
        parsed(&out, &root)
    })
}

/// A byte printed in octal before a digit reads back as under strace (RC2 review, C8).
#[test]
fn a_name_with_an_escaped_byte_before_a_digit_reads_as_under_strace() {
    let [strace, ebpf] = both_sources(
        "names",
        &["loss<0.5>12.bin", "a\u{1}7", "a\u{1}8", "caf\u{e9}1", "tab\t1"],
        "import os, sys\nd = sys.argv[1]\nfor n in sorted(os.listdir(d)):\n    f = os.open(d + '/' + n, os.O_RDONLY); os.read(f, 200); os.close(f)\n",
    );
    assert_eq!(ebpf, strace);
    let all = serde_json::to_string(&ebpf.1).unwrap();
    assert!(all.contains("loss<0.5>12.bin"), "{all}");
}

/// A descriptor closed by `close_range` and used again by a pipe is not its old file (RC2 review,
/// C9), in this process or in a thread whose table `unshare` made its own.
#[test]
fn a_descriptor_used_again_by_a_pipe_is_not_its_old_file() {
    let [strace, ebpf] = both_sources(
        "pipes",
        &["big"],
        "import os, socket, sys\nfor pair in (os.pipe, lambda: [x.detach() for x in socket.socketpair()]):\n    fd = os.open(sys.argv[1] + '/big', os.O_RDONLY)\n    os.read(fd, 10)\n    os.closerange(fd, fd + 50)\n    r, w = pair()\n    assert r == fd\n    os.write(w, b'x' * 100); os.read(r, 100); os.close(r); os.close(w)\n",
    );
    assert_eq!(ebpf, strace);
}

/// The reader's disk full (a file size limit stands for it): the command runs on and its status
/// is kept, the record is written and says what was lost, and the records that were written are
/// converted, now and by `--convert` (RC2 review, C15).
#[test]
fn a_full_disk_under_the_records_leaves_a_record_and_what_was_written() {
    let exe = privileged();
    let t = tmp("ebpf-full");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let out = t.join("cap");
    let limited = "import os, resource, signal, sys\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\nresource.setrlimit(resource.RLIMIT_FSIZE, (200000, 200000))\nos.execv(sys.argv[1], sys.argv[1:])";
    let job = format!("import os, sys\nfor i in range(100000): os.stat({:?})\nsys.exit(5)", s(&root));
    let o = Command::new("python3").env("LLVM_PROFILE_FILE", crate::common::NO_PROFILE).args(["-c", limited, s(&exe), "capture"]).args(WAIVE).args(["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", "-c", &job]).output().unwrap();
    assert_eq!(o.status.code(), Some(5), "{}", text(&o));
    let rec = record(&out);
    assert_eq!((&rec["complete"], &rec["exit"]["status"]), (&serde_json::json!(false), &serde_json::json!(5)));
    assert!(rec["losses"]["not_written"].as_u64().unwrap() > 1000, "{}", rec["losses"]);
    assert!(rec["incomplete_because"][0].as_str().unwrap().contains("syscalls.bin"), "{}", rec["incomplete_because"]);
    assert!(text(&o).contains("THE TRACE IS INCOMPLETE"), "{}", text(&o));
    let o = Command::new(bin()).args(["capture", "--convert", s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(body.contains("execve(") && body.contains("stat"), "{body}");
    assert_eq!(record(&out)["complete"], false, "converting again does not find what was lost");
    let o = Command::new(bin()).args(["metrics", "--root", s(&root), s(&out)]).output().unwrap();
    assert!(o.status.success() && text(&o).contains("trace_incomplete"), "{}", text(&o));
}

/// A capture killed outright: what its reader wrote is converted by `--convert`, a last record cut
/// short left out, and the record says it did not finish.
#[test]
fn a_killed_capture_is_converted_as_far_as_it_went() {
    let exe = privileged();
    let t = tmp("ebpf-killed");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let (out, ready) = (t.join("cap"), t.join("ready"));
    // more than the reader's own buffer holds
    let job = format!("import os, time\nfor i in range(150000): os.stat({:?})\nopen({:?}, 'w').close()\ntime.sleep(3)", s(&root), s(&ready));
    let mut child = Command::new(&exe).arg("capture").args(WAIVE).args(["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", "-c", &job]).stderr(std::process::Stdio::null()).spawn().unwrap();
    for _ in 0..3000 {
        if ready.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(ready.exists());
    std::thread::sleep(std::time::Duration::from_millis(300));
    child.kill().unwrap();
    child.wait().unwrap();
    // cut in a record, as a full disk or a crash leaves it
    let f = std::fs::OpenOptions::new().write(true).open(out.join("syscalls.bin")).unwrap();
    let len = f.metadata().unwrap().len();
    assert!(len > 1 << 20, "{len}");
    f.set_len(len - 5).unwrap();
    let o = Command::new(bin()).args(["capture", "--convert", s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let rec = record(&out);
    assert_eq!(rec["complete"], false);
    assert!(rec["incomplete_because"].to_string().contains("did not finish"), "{}", rec["incomplete_because"]);
    let o = Command::new(bin()).args(["metrics", "--root", s(&root), s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
}

/// Records reach `syscalls.bin` once a second, not 8 MiB at a time (RC7: a slow application's
/// capture, killed, kept its header alone).
#[test]
fn a_killed_capture_of_a_slow_program_keeps_all_but_its_last_second() {
    let exe = privileged();
    let t = tmp("ebpf-killed-slow");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a"), vec![7u8; 4096]).unwrap();
    let (out, ready) = (t.join("cap"), t.join("ready"));
    let job = format!("import os, time\nf = os.open({:?}, os.O_RDONLY)\nfor i in range(100): os.pread(f, 10, i)\nopen({:?}, 'w').close()\ntime.sleep(4)", s(&root.join("a")), s(&ready));
    let mut child = Command::new(&exe).arg("capture").args(WAIVE).args(["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", "-c", &job]).stderr(std::process::Stdio::null()).spawn().unwrap();
    for _ in 0..3000 {
        if ready.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(ready.exists());
    std::thread::sleep(std::time::Duration::from_millis(2000));
    child.kill().unwrap();
    child.wait().unwrap();
    let o = Command::new(bin()).args(["capture", "--convert", s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(metrics(&out, &root)["total"]["bytes_read"], 1000);
}

/// A capture under eBPF of a Python program given `args`: its record, its metrics' document, and
/// what `metrics` printed.
fn of_python(tag: &str, prog: &str, args: &[&str]) -> (Value, Value, String) {
    let exe = privileged();
    let t = tmp(tag);
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a"), vec![7u8; 1 << 20]).unwrap();
    let out = t.join("cap");
    let o = capture(&exe, &[&["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", "-c", prog, s(&root)], args].concat());
    assert!(o.status.success(), "{}", text(&o));
    let m = Command::new(bin()).args(["metrics", "--root", s(&root), s(&out)]).output().unwrap();
    assert!(m.status.success(), "{}", text(&m));
    (record(&out), serde_json::from_slice(&m.stdout).unwrap(), String::from_utf8_lossy(&m.stderr).into_owned())
}

/// `io_uring` by its calls alone: `reg`, a file registered through the ring's registered index,
/// 16 reads of 64 KiB of it (`regtwo`, with a second ring made before; `regclosed`, that one closed;
/// `regagain`, `reg` in another process while a ring is open here); `skipfail`, a linked read that
/// fails and asked for no completion, `skipread`, eight that succeed so, or `skipnone`, a nop, an
/// fsync, and a close that do, then `over`; `update`, `stale`, and `cross` as they say; `over`, 64 reads of
/// 16 KiB submitted before any completion is taken, a completion ring of 16 (`oversame`, all of
/// one `user_data`).
const RING: &str = r#"
import ctypes, mmap, os, struct, sys
L = ctypes.CDLL(None, use_errno=True); L.syscall.restype = ctypes.c_long
def call(*a):
    r = L.syscall(*[ctypes.c_long(x) if isinstance(x, int) else x for x in a])
    assert r >= 0, (a, os.strerror(ctypes.get_errno()))
    return r
mode = sys.argv[2]
if mode in ("regtwo", "regclosed", "regagain"):
    other = call(425, 4, ctypes.create_string_buffer(120))
if mode == "regclosed":
    os.close(other)
if mode == "regagain":
    import subprocess
    sys.exit(subprocess.run([sys.executable, "-c", sys.orig_argv[2], sys.argv[1], "reg"]).returncode)
p = ctypes.create_string_buffer(120)
ring = call(425, 8, p)
sqn, cqn = struct.unpack_from("II", p, 0)
sq, cq = struct.unpack_from("7I", p, 40), struct.unpack_from("7I", p, 80)
m = mmap.mmap(ring, max(sq[6] + 4 * sqn, cq[5] + 16 * cqn), mmap.MAP_SHARED)
e = mmap.mmap(ring, 64 * sqn, mmap.MAP_SHARED, offset=0x10000000)
u32 = lambda o: struct.unpack_from("I", m, o)[0]
def put(fd, flags, off, n, ud, op=22, at=None):
    t = u32(sq[1]); k = t & (sqn - 1)
    e[64 * k:64 * k + 64] = struct.pack("BBHiQQIIQ24x", op, flags, 0, fd, off, at or (ctypes.addressof(buf) if n else 0), n, 0, ud)
    struct.pack_into("I", m, sq[6] + 4 * k, k); struct.pack_into("I", m, sq[1], t + 1)
def take():
    h = u32(cq[0]); got = []
    while h != u32(cq[1]):
        got.append(struct.unpack_from("i", m, cq[5] + 16 * (h & (cqn - 1)) + 8)[0]); h += 1
    struct.pack_into("I", m, cq[0], h)
    return got
buf = ctypes.create_string_buffer(65536)
f = os.open(sys.argv[1] + "/a", os.O_RDONLY)
total = []
if mode in ("update", "stale", "cross"):
    # slot 0 changed out of the trace's sight: from a to b by a request; to a pipe by the ring's
    # index, another ring open; or left, a put in the slot of a ring registered through this one
    def index(of, via):
        r = ctypes.create_string_buffer(struct.pack("IIQ", 0xffffffff, 0, of), 16)
        call(427, via, 20, r, 1)
        return struct.unpack_from("I", r, 0)[0]
    b = os.open(sys.argv[1] + "/../b", os.O_RDWR | os.O_CREAT); os.write(b, bytes(5000))
    call(427, ring, 2, ctypes.byref(ctypes.c_int(b if mode == "cross" else f)), 1)
    other = call(425, 4, ctypes.create_string_buffer(120)) if mode != "update" else -1
    if mode == "update":
        new = ctypes.c_int(b)
        put(-1, 0, 0, 1, 1, 20, ctypes.addressof(new)); call(426, ring, 1, 1, 1, 0, 0); assert take() == [1]
    elif mode == "stale":
        r, w = os.pipe(); os.write(w, bytes(5000)); new = ctypes.c_int(r)
        u = ctypes.create_string_buffer(struct.pack("IIQ", 0, 0, ctypes.addressof(new)), 16)
        call(427, index(ring, ring), 6 | 0x80000000, u, 1)
    else:
        at = index(other, ring); os.close(other)
        call(427, at, 2 | 0x80000000, ctypes.byref(ctypes.c_int(f)), 1)
    put(0, 1, 0, 5000, 2); call(426, ring, 1, 1, 1, 0, 0); assert take() == [5000]
    sys.exit(0)
if mode.startswith("reg"):
    r = ctypes.create_string_buffer(struct.pack("IIQ", 0xffffffff, 0, ring), 16)
    call(427, ring, 20, r, 1)
    at = struct.unpack_from("I", r, 0)[0]
    call(427, at, 2 | 0x80000000, ctypes.byref(ctypes.c_int(f)), 1)
    for i in range(16):
        put(0, 1, 65536 * i, 65536, i); call(426, at, 1, 1, 1 | 16, 0, 0); total += take()
else:
    if mode == "skipfail":
        put(f, 64 | 4, 1 << 40, 4096, 100); put(f, 0, 0, 4096, 101)
        call(426, ring, 2, 1, 1, 0, 0); assert take() == [0]
    if mode == "skipread":
        for i in range(8):
            put(f, 64, 16384 * i, 16384, 100)
        call(426, ring, 8, 0, 0, 0, 0)
    if mode == "skipnone":
        put(-1, 64, 0, 0, 100, 0); put(f, 64, 0, 0, 101, 3); put(os.dup(f), 64, 0, 0, 102, 19)
        call(426, ring, 3, 0, 0, 0, 0)
    for i in range(64):
        put(f, 0, 16384 * i, 16384, 0 if mode == "oversame" else i + 1)
        if i % 8 == 7:
            call(426, ring, 8, 0, 0, 0, 0)
    while len(total) < 64:
        call(426, ring, 0, 1, 1, 0, 0); total += take()
assert sum(total) == 1 << 20, total
"#;

/// `RING` in modes that are whole, then in one that is not complete, for `why` and nothing of a socket.
fn ring(whole: &[&str], not: &str, why: &str) {
    for mode in whole {
        let (rec, m, _) = of_python("ring", RING, &[mode]);
        assert_eq!((m["total"]["bytes_read"].as_u64(), &rec["complete"]), (Some(1 << 20), &Value::Bool(true)), "{mode}: {} {}", rec["incomplete_because"], rec["conversion"]);
    }
    let (rec, _, said) = of_python("ring", RING, &[not]);
    assert_eq!(rec["complete"], false, "{not}: {}", rec["conversion"]);
    let because = rec["incomplete_because"].to_string();
    assert!(because.contains(why) && !because.contains("socket") && said.contains(why), "{not}: {because} {said}");
}

#[test]
fn io_uring_completions_past_a_full_ring_are_whole_or_not_complete() {
    ring(&["over", "skipfail", "skipnone"], "oversame", "completion was not recorded");
}

/// Reads that succeeded with no completion, as they asked (IOSQE_CQE_SKIP_SUCCESS): the capture and
/// `metrics` say them, and count none of their bytes.
#[test]
fn io_uring_reads_that_skip_their_completions_are_said_not_counted() {
    let exe = privileged();
    let t = tmp("skipread");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a"), vec![7u8; 1 << 20]).unwrap();
    let out = t.join("cap");
    let o = capture(&exe, &["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", "-c", RING, s(&root), "skipread"]);
    let m = Command::new(bin()).args(["metrics", "--root", s(&root), s(&out)]).output().unwrap();
    let rec = record(&out);
    assert_eq!(rec["complete"], false, "{}", rec["conversion"]);
    for said in [text(&o), String::from_utf8_lossy(&m.stderr).into_owned()] {
        assert!(said.contains("8 io_uring read(s) or write(s) of files that asked for no completion") && said.contains("131072 bytes"), "{said}");
    }
    assert_eq!(serde_json::from_slice::<Value>(&m.stdout).unwrap()["total"]["bytes_read"], 1 << 20);
}

#[test]
fn files_registered_by_a_ring_s_index_are_known_or_not_complete() {
    ring(&["reg", "regclosed", "regagain"], "regtwo", "registered index");
}

/// Reads of a registered slot changed out of the trace's sight: said, and never of the file the
/// slot held before, or another ring's holds.
#[test]
fn reads_of_a_slot_changed_out_of_sight_are_of_no_file() {
    let slot = "1 io_uring request(s) on registered files the trace cannot name";
    for (mode, why) in [("update", slot), ("stale", slot), ("cross", "1 registration(s) of files")] {
        let (rec, m, said) = of_python("slots", RING, &[mode]);
        assert_eq!((&rec["complete"], &m["total"]["bytes_read"]), (&Value::Bool(false), &0.into()), "{mode}: {}", rec["conversion"]);
        assert!(said.contains(why), "{mode}: {said}");
    }
}

/// 32-bit calls (`int 0x80`, whose `read` is the 64-bit table's `close`) are not traced as
/// others, and the capture says so.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_32_bit_program_s_calls_are_said_not_traced() {
    let prog = r#"
import ctypes, mmap, sys
open(sys.argv[1] + "/a").close()
m = mmap.mmap(-1, 1 << 16, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x40, prot=7)
code = bytes.fromhex("5389f889f387d1cd805bc3")
m[:len(code)] = code
at = ctypes.addressof(ctypes.c_char.from_buffer(m))
path = (sys.argv[1] + "/a").encode() + bytes(1)
m[4096:4096 + len(path)] = path
sys32 = ctypes.CFUNCTYPE(ctypes.c_int, *[ctypes.c_uint] * 4)(at)
f = sys32(5, at + 4096, 0, 0)
assert f >= 0 and sys32(3, f, at + 8192, 5000) == 5000
"#;
    let (rec, _, said) = of_python("compat", prog, &[]);
    assert_eq!(rec["complete"], false);
    assert_eq!(rec["losses"]["calls_32_bit"], 2, "{}", rec["losses"]);
    assert!(said.contains("a 32-bit program ran under the command"), "{said}");
}

/// Descriptors received over a socket: a file read at an offset makes the capture incomplete; a
/// pipe's are noted; maps of shared memory, a DataLoader's batches, say nothing.
#[test]
fn reads_of_a_received_descriptor_are_said() {
    let prog = r#"
import mmap, os, socket, sys
a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
r, w = os.pipe(); os.write(w, b"hello")
f = os.open(sys.argv[1] + "/a", os.O_RDONLY)
if sys.argv[2] == "shared":
    f = os.memfd_create("m")
    os.write(f, b"z" * 4096)
if os.fork() == 0:
    _, fds, _, _ = socket.recv_fds(b, 10, 2)
    if sys.argv[2] == "file":
        assert len(os.pread(fds[0], 1000, 0)) == 1000
    else:
        assert mmap.mmap(fds[0], 4096)[0] == 122
    if sys.argv[2] == "file":
        assert os.read(fds[1], 100) == b"hello"
    os._exit(0)
socket.send_fds(a, [b"x"], [f, r])
assert os.wait()[1] == 0
"#;
    let (rec, m, said) = of_python("scm", prog, &["file"]);
    assert_eq!((&rec["complete"], &rec["conversion"]["files_unnamed"], &rec["conversion"]["calls_unnamed"]), (&Value::Bool(false), &1.into(), &1.into()), "{}", rec["conversion"]);
    assert!(said.contains("aeiou-trace metrics: note: 1 read(s) or write(s) on descriptors one process passed to another"), "{said}");
    assert_eq!(m["notes"]["calls_on_unnamed_descriptors"], 1, "{}", m["notes"]);
    let (rec, m, said) = of_python("scm", prog, &["shared"]);
    assert_eq!((&rec["complete"], &rec["conversion"]["files_unnamed"]), (&Value::Bool(true), &0.into()), "{}", rec["incomplete_because"]);
    assert_eq!((&rec["conversion"]["calls_unnamed"], &rec["conversion"]["maps_unnamed"]), (&0.into(), &1.into()), "{}", rec["conversion"]);
    assert!(said.is_empty() && m["notes"].get("calls_on_unnamed_descriptors").is_none(), "{said} {}", m["notes"]);
}

/// RC13: loads through `latest/`, which the job moves: each of the file it was of then.
#[test]
fn loads_through_a_link_the_job_moves_are_of_the_files_then() {
    let prog = r#"
import os, sys
os.chdir(sys.argv[1])
def load(): return open("latest/m", "rb").read()
def save(n, d):
    os.mkdir(f"step{n}"); open(f"step{n}/m", "wb").write(d)
    os.symlink(f"step{n}", "latest.tmp"); os.replace("latest.tmp", "latest")
for n in range(1, 4):
    save(n, b"x" * n); load()
"#;
    let (rec, m, said) = of_python("links", prog, &[]);
    assert_eq!((&rec["complete"], &rec["conversion"]["links_changed_since_opened"]), (&Value::Bool(true), &0.into()), "{}", rec["conversion"]);
    assert!(said.is_empty(), "{said}");
    // three files of 1, 2, and 3 bytes, each written and then read whole
    assert_eq!((&m["total"]["bytes_read"], &m["total"]["reuse_extents"]["read_after_write"]["n"]), (&6.into(), &6.into()), "{}", m["total"]);
}

#[test]
fn without_privilege_the_source_check_says_why_and_auto_takes_strace() {
    let t = tmp("unpriv");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let o = capture(Path::new(bin()), &["--source", "ebpf", "--root", s(&root), "--check", "-o", s(&t.join("x"))]);
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("cap_bpf,cap_perfmon") && text(&o).contains("--source strace runs as any user"), "{}", text(&o));
    let o = capture(Path::new(bin()), &["--root", s(&root), "--check", "-o", s(&t.join("y"))]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("strace") && text(&o).contains("auto: eBPF needs root"), "{}", text(&o));
}

#[test]
fn convert_writes_the_trace_again_from_the_records() {
    let exe = privileged();
    let t = tmp("convert");
    let root = t.join("data");
    let (eb, o) = run(&exe, "ebpf", &t, &root, &[]);
    assert!(o.status.success(), "{}", text(&o));
    let before = std::fs::read(eb.join("trace.txt")).unwrap();
    std::fs::remove_file(eb.join("trace.txt")).unwrap();
    let o = Command::new(bin()).args(["capture", "--convert", s(&eb)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(std::fs::read(eb.join("trace.txt")).unwrap(), before);
}

#[test]
fn no_secret_reaches_an_ebpf_capture() {
    crate::capture::no_secret_reaches_a_capture_file(&privileged(), "ebpf", &["--accept", "fault-around"]);
}

/// A program outside the command, writing under the same root all through the capture: its
/// calls are in neither source's trace (DESIGN_REVIEW.md §3.98, "Other programs on a node").
pub const OUTSIDER: &str = r#"
import os, sys, time
d = sys.argv[1]
os.makedirs(d, exist_ok=True)
open(d + "/outsider-ready", "w").close()
i = 0
while not os.path.exists(d + "/outsider-stop"):
    with open("%s/outsider-%d" % (d, i % 8), "w") as f:
        f.write("o" * 100)
    i += 1
    time.sleep(0.002)
"#;

/// The command of the outsider tests: it forks children that exit, writes under the root, and
/// waits long enough for the outsider to write many times.
pub const INSIDER: &str = r#"
import os, sys, time
d = sys.argv[1]
for k in range(3):
    pid = os.fork()
    if pid == 0:
        with open("%s/insider-child-%d" % (d, k), "w") as f:
            f.write("i")
        os._exit(0)
    os.waitpid(pid, 0)
for k in range(20):
    with open("%s/insider-%d" % (d, k), "w") as f:
        f.write("i" * 10)
    time.sleep(0.01)
"#;

/// Runs the outsider, then `capture` (given the root and the insider's path), then stops the
/// outsider; the capture's output, and how many files the outsider wrote meanwhile.
pub fn beside_an_outsider(t: &Path, root: &Path, capture: impl FnOnce(&Path) -> Output) -> Output {
    std::fs::create_dir_all(root).unwrap();
    let (o, i) = (t.join("outsider.py"), t.join("insider.py"));
    std::fs::write(&o, OUTSIDER).unwrap();
    std::fs::write(&i, INSIDER).unwrap();
    let mut child = Command::new("python3").arg(&o).arg(root).spawn().unwrap();
    let ready = root.join("outsider-ready");
    for _ in 0..500 {
        if ready.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(ready.exists(), "the outsider did not start");
    let out = capture(&i);
    std::fs::write(root.join("outsider-stop"), b"").unwrap();
    assert!(child.wait().unwrap().success());
    out
}

#[test]
fn a_program_outside_the_command_is_not_traced_and_no_exited_process_stays_in_the_tree() {
    let exe = privileged();
    let t = tmp("others");
    let root = t.join("data");
    let out = t.join("cap");
    let o = beside_an_outsider(&t, &root, |insider| capture(&exe, &["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", s(insider), s(&root)]));
    assert!(o.status.success(), "{}", text(&o));
    let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
    assert!(body.contains("insider-19") && body.contains("insider-child-2"), "the command's own calls: {body}");
    assert!(!body.contains("/outsider-"), "a program outside the command reached the trace");
    let rec = record(&out);
    assert_eq!(rec["complete"], true, "{}", rec["losses"]);
    assert_eq!(rec["losses"]["untraced_processes"], 0, "{}", rec["losses"]);
    // the command and its three children have exited: none is still traced
    assert_eq!(rec["processes_traced_at_end"], 0, "{rec:#}");
}

/// The runner's own `io_uring` engine as the traced application (DESIGN_REVIEW.md §3.98, brief
/// item 54 phase 4): `aeiou run --posix io_uring` of npy_per_sample's smoke set opens, reads,
/// and closes in the ring, and its capture under eBPF reads as the same run under `--posix
/// sync` does, the same reads of the same bytes of the same files and the same `fstat`s (the
/// engine's `IORING_OP_STATX` of a descriptor), with and without a kernel
/// submission thread (SQPOLL, whose requests no call of the application's submits). What each
/// thread's order decides (runs, reuse) differs between the backends by design and is not
/// compared.
#[test]
fn io_uring_requests_are_traced_and_read_as_the_calls_they_do() {
    let exe = privileged();
    let t = tmp("uring");
    let root = t.join("data");
    let m = crate::common::workloads().join("input-pipeline/map/npy-per-sample");
    let (ast, params) = (m.join("npy_per_sample.ast.json"), m.join("params/smoke.params.json"));
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let o = Command::new(aeiou).args(["datagen", s(&ast), "--params-file", s(&params), "--root", s(&root)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let dry = t.join("dry.json");
    let o = Command::new(aeiou).args(["dry-run", s(&ast), "--params-file", s(&params), "--replicas", "1", "--metrics-json", s(&dry)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let dry: Value = serde_json::from_str(&std::fs::read_to_string(&dry).unwrap()).unwrap();
    // what the order of a thread's calls does not decide
    let fixed = |m: &Value| {
        let t = &m["total"];
        serde_json::json!({
            "bytes_read": t["bytes_read"], "bytes_written": t["bytes_written"],
            "read": t["counts"]["read"], "open": t["counts"]["open"], "close": t["counts"]["close"],
            "fstat": t["counts"]["fstat"], "stat": t["counts"]["stat"],
            "request_size": t["request_size"], "popularity_bytes": t["popularity_bytes"], "popularity_objects": t["popularity_objects"],
        })
    };
    let mut seen = Vec::new();
    for (tag, posix, extra) in [("sync", "sync", &[][..]), ("uring", "io_uring", &[][..]), ("sqpoll", "io_uring", &["--sqpoll", "10"][..])] {
        let out = t.join(format!("cap-{tag}"));
        let mut args = vec!["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", aeiou, "run", s(&ast), "--params-file", s(&params), "--param", "step_time=0", "--replicas", "1", "--root", s(&root), "--posix", posix];
        args.extend_from_slice(extra);
        let o = Command::new(&exe).arg("capture").args(WAIVE).args(&args).env_remove("AEIOU_CONFIG").output().unwrap();
        assert!(o.status.success(), "{tag}: {}", text(&o));
        let rec = record(&out);
        assert_eq!(rec["complete"], true, "{tag}: {}", rec["losses"]);
        assert_eq!(rec["uring"]["traced"], true, "{tag}: {}", rec["uring"]);
        let not_seen = rec["not_seen"].to_string();
        assert!(!not_seen.contains("the submission queue's entries are not") && not_seen.contains("SQPOLL"), "{tag}: {not_seen}");
        assert_eq!(rec["conversion"]["uring_completions_unmatched"], 0, "{tag}: {}", rec["conversion"]);
        let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
        let sqes = body.lines().filter(|l| l.contains(" aeiou_uring_sqe(") && l.contains("op=IORING_OP_READ,")).count();
        if posix == "sync" {
            assert_eq!(sqes, 0, "{tag}");
        } else {
            assert!(sqes as u64 >= dry["total"]["counts"]["read"].as_u64().unwrap(), "{tag}: {sqes} reads in the ring");
            assert!(body.contains("op=IORING_OP_OPENAT, dirfd=") && body.contains(" aeiou_uring_cqe("), "{tag}");
        }
        let got = metrics(&out, &root);
        if posix != "sync" {
            // the engine's statx in the ring is noted by name, never dropped in silence
            assert!(got["notes"].as_object().unwrap().keys().all(|k| !k.starts_with("not_counted:aeiou_uring_sqe:IORING_OP_READ")), "{tag}: {}", got["notes"]);
        }
        seen.push((tag, fixed(&got)));
    }
    // the dry run counts the lengths the abstract asks for, a read past a file's end included; a
    // trace the bytes each call returned
    let (got, asked) = (seen[0].1["bytes_read"].as_u64().unwrap(), dry["total"]["bytes_read"].as_u64().unwrap());
    assert!(got > 0 && got <= asked, "the sync run read {got} of the {asked} bytes the dry run asks");
    for (tag, f) in &seen[1..] {
        assert_eq!(f, &seen[0].1, "{tag} against sync");
    }
}

/// The runner's own libaio engine as the traced application (DESIGN_REVIEW.md §3.98 "Phase 4
/// step 3"): `aeiou run --posix libaio` of npy_per_sample's smoke set, through the page cache
/// and with `--cache direct`, captured under eBPF, reads as the same run under `--posix sync`
/// does with the same cache, every request numbered after its `io_submit` and answered by its
/// completion, none unmatched or left in flight; through the page cache every completion is
/// posted inside the `io_submit` that took it (buffered kernel AIO is synchronous), and with
/// `--cache direct` some are posted after it returned.
#[test]
fn libaio_completions_are_traced_and_read_as_the_calls_they_do() {
    let exe = privileged();
    let t = tmp("aio");
    let root = t.join("data");
    let m = crate::common::workloads().join("input-pipeline/map/npy-per-sample");
    let (ast, params) = (m.join("npy_per_sample.ast.json"), m.join("params/smoke.params.json"));
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let o = Command::new(aeiou).args(["datagen", s(&ast), "--params-file", s(&params), "--root", s(&root)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let fixed = |m: &Value| {
        let t = &m["total"];
        serde_json::json!({
            "bytes_read": t["bytes_read"], "bytes_written": t["bytes_written"],
            "read": t["counts"]["read"], "open": t["counts"]["open"], "close": t["counts"]["close"],
            "request_size": t["request_size"], "popularity_bytes": t["popularity_bytes"], "popularity_objects": t["popularity_objects"],
        })
    };
    for cache in ["per-open", "direct"] {
        let mut seen = Vec::new();
        for posix in ["sync", "libaio"] {
            let tag = format!("{posix}-{cache}");
            let out = t.join(format!("cap-{tag}"));
            let args = ["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", aeiou, "run", s(&ast), "--params-file", s(&params), "--param", "step_time=0", "--replicas", "1", "--root", s(&root), "--posix", posix, "--cache", cache];
            let o = Command::new(&exe).arg("capture").args(WAIVE).args(args).env_remove("AEIOU_CONFIG").output().unwrap();
            assert!(o.status.success(), "{tag}: {}", text(&o));
            let rec = record(&out);
            assert_eq!(rec["complete"], true, "{tag}: {}", rec["losses"]);
            assert_eq!((&rec["aio"]["traced"], &rec["aio"]["completions_at"]), (&serde_json::json!(true), &serde_json::json!("aio_complete")), "{tag}: {}", rec["aio"]);
            assert!(!rec["not_seen"].to_string().contains("when a libaio request completed"), "{tag}: {}", rec["not_seen"]);
            let c = &rec["conversion"];
            assert_eq!((c["aio_completions_unmatched"].as_u64(), c["aio_in_flight_at_end"].as_u64()), (Some(0), Some(0)), "{tag}: {c}");
            let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
            let (issues, completes) = (body.lines().filter(|l| l.contains(" aeiou_aio_issue(")).count() as u64, body.lines().filter(|l| l.contains(" aeiou_aio_complete(")).count() as u64);
            let got = metrics(&out, &root);
            let notes = got["notes"].as_object().unwrap();
            assert!(notes.get("aio_results_assumed_complete").is_none(), "{tag}: {notes:?}");
            if posix == "sync" {
                assert_eq!((issues, completes), (0, 0), "{tag}");
            } else {
                assert!(issues > 0 && issues == completes && issues == c["aio_requests"].as_u64().unwrap(), "{tag}: {issues} issued, {completes} completed, {c}");
                let inside = c["aio_completed_in_submit"].as_u64().unwrap();
                assert_eq!(notes.get("aio_completed_in_submit").and_then(Value::as_u64).unwrap_or(0), inside, "{tag}: {notes:?}");
                if cache == "per-open" {
                    assert_eq!(inside, issues, "{tag}: a buffered request completes inside its io_submit");
                } else {
                    assert!(inside < issues, "{tag}: {inside} of {issues} direct requests completed inside their io_submit");
                }
                eprintln!("{tag}: {issues} requests, {inside} completed inside io_submit, never reaped by a call: {:?}", notes.get("aio_completed_never_reaped"));
            }
            seen.push((tag, fixed(&got)));
        }
        assert_eq!(seen[1].1, seen[0].1, "{} against {}", seen[1].0, seen[0].0);
    }
}

/// The runner's own POSIX AIO engine as the traced application (DESIGN_REVIEW.md §3.98 "Phase 4
/// step 4"): `aeiou run --posix posix-aio` of npy_per_sample's smoke set, captured under eBPF,
/// reads as the same run under `--posix sync` does, every request served by a glibc helper's
/// call and collected by `aio_return`, none ambiguous or left in flight, and the export's data in
/// as many lanes as the sync run's (each actor's thread its own), none in a glibc helper's.
#[test]
fn posix_aio_requests_are_traced_and_read_as_the_calls_they_do_as_root() {
    let _held = fault_around_lock();
    let t = tmp("paio");
    let root = t.join("data");
    let m = crate::common::workloads().join("input-pipeline/map/npy-per-sample");
    let (ast, params) = (m.join("npy_per_sample.ast.json"), m.join("params/smoke.params.json"));
    let aeiou = env!("CARGO_BIN_EXE_aeiou");
    let o = Command::new(aeiou).args(["datagen", s(&ast), "--params-file", s(&params), "--root", s(&root)]).env_remove("AEIOU_CONFIG").output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    let fixed = |m: &Value| {
        let t = &m["total"];
        serde_json::json!({
            "bytes_read": t["bytes_read"], "bytes_written": t["bytes_written"],
            "read": t["counts"]["read"], "open": t["counts"]["open"], "close": t["counts"]["close"],
            "request_size": t["request_size"], "popularity_bytes": t["popularity_bytes"], "popularity_objects": t["popularity_objects"],
        })
    };
    let mut seen = Vec::new();
    let mut data_lanes = 0;
    for posix in ["sync", "posix-aio"] {
        let out = t.join(format!("cap-{posix}"));
        let args = ["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", aeiou, "run", s(&ast), "--params-file", s(&params), "--param", "step_time=0", "--replicas", "1", "--root", s(&root), "--posix", posix];
        let o = capture_as_root(&args, &t);
        assert!(o.status.success(), "{posix}: {}", text(&o));
        let rec = record(&out);
        assert_eq!(rec["complete"], true, "{posix}: {}", rec["losses"]);
        assert_eq!(rec["posix_aio"]["traced"], true, "{posix}: {}", rec["posix_aio"]);
        assert!(rec["source"]["line"][0].as_str().unwrap().contains("(POSIX AIO)"), "{}", rec["source"]["line"]);
        assert!(!rec["not_seen"].to_string().contains("which thread issued a POSIX AIO request"), "{posix}: {}", rec["not_seen"]);
        let c = &rec["conversion"];
        let n = c["posix_aio_requests"].as_u64().unwrap();
        assert_eq!(
            (c["posix_aio_served"].as_u64(), c["posix_aio_ambiguous"].as_u64(), c["posix_aio_never_collected"].as_u64(), c["posix_aio_in_flight_at_end"].as_u64(), c["posix_aio_libraries_not_traced"].as_array().map(Vec::len)),
            (Some(n), Some(0), Some(0), Some(0), Some(0)),
            "{posix}: {c}"
        );
        let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
        let serves = body.lines().filter(|l| l.contains(" aeiou_aio_serve(")).count() as u64;
        let got = metrics(&out, &root);
        let (_, lanes) = parsed(&out, &root);
        let with_data = lanes.iter().filter(|l| l.iter().any(|op| op["op"] == "submit" || op["op"] == "read")).count();
        if posix == "sync" {
            assert_eq!((n, serves), (0, 0), "{posix}");
            data_lanes = with_data;
        } else {
            assert!(n > 0 && serves == n, "{posix}: {n} requests, {serves} served lines, {c}");
            let notes = got["notes"].as_object().unwrap();
            assert!(notes.keys().all(|k| !k.starts_with("posix_aio_")), "{posix}: {notes:?}");
            // the reads in the actors' lanes, as the sync run's are: a helper's would be a lane more
            assert_eq!(with_data, data_lanes, "{posix}: {lanes:#?}");
            eprintln!("{posix}: {n} requests served by glibc's helpers");
        }
        seen.push((posix, fixed(&got)));
    }
    assert_eq!(seen[1].1, seen[0].1, "{} against {}", seen[1].0, seen[0].0);
}

/// POSIX AIO through the C library, by ctypes: two writes waited for by `aio_suspend`, one to an
/// `O_APPEND` file at an offset the kernel ignores, an `aio_fsync(O_DSYNC)`, a `lio_listio`
/// (`LIO_WAIT`) of two reads with a null entry between them, and a read.
const PAIO: &str = r#"
import ctypes, os, struct, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
d = sys.argv[1]
def cb(fd, op, buf, n, off):
    b = ctypes.create_string_buffer(168)
    struct.pack_into("ii", b, 0, fd, op)
    struct.pack_into("QQ", b, 16, ctypes.addressof(buf), n)
    struct.pack_into("i", b, 44, 1)
    struct.pack_into("q", b, 128, off)
    return b
def wait(c):
    lst = (ctypes.c_void_p * 1)(ctypes.addressof(c))
    while libc.aio_error(c) == 115:
        libc.aio_suspend(lst, 1, None)
    return libc.aio_return(c)
fd = os.open(d + "/f", os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
fa = os.open(d + "/g", os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_TRUNC, 0o644)
bufs = [ctypes.create_string_buffer(b"w" * 4096, 4096) for _ in range(4)]
ws = [cb(fd, 1, bufs[i], 4096, i * 4096) for i in range(2)]
for c in ws:
    assert libc.aio_write(c) == 0
for c in ws:
    assert wait(c) == 4096
a = cb(fa, 1, bufs[2], 100, 999999)
assert libc.aio_write(a) == 0 and wait(a) == 100
s = cb(fd, 0, bufs[3], 0, 0)
assert libc.aio_fsync(os.O_DSYNC, s) == 0 and wait(s) == 0
rs = [cb(fd, 0, bufs[i], 4096, i * 4096) for i in range(2)]
lst = (ctypes.c_void_p * 3)(ctypes.addressof(rs[0]), None, ctypes.addressof(rs[1]))
assert libc.lio_listio(0, lst, 3, None) == 0
for c in rs:
    assert libc.aio_return(c) == 4096
r = cb(fd, 0, bufs[0], 1000, 0)
assert libc.aio_read(r) == 0 and wait(r) == 1000
os.close(fd)
os.close(fa)
"#;

/// Every POSIX AIO function the probes take, through ctypes (`PAIO`): under eBPF each request is
/// numbered and served, collected, and counted in the issuing thread, the `lio_listio` one line
/// of its two reads, the fsync the issuer's `fdatasync`; the metrics are strace's, which counts
/// the same calls as the helpers' own.
#[test]
fn every_posix_aio_function_is_traced_as_root() {
    let _held = fault_around_lock();
    let t = tmp("paio-fns");
    let root = t.join("data");
    let prog = t.join("paio.py");
    std::fs::write(&prog, PAIO).unwrap();
    let mut got = Vec::new();
    for source in ["strace", "ebpf"] {
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let out = t.join(format!("cap-{source}"));
        let args = ["--source", source, "--root", s(&root), "-o", s(&out), "--", "python3", s(&prog), s(&root)];
        let o = if source == "ebpf" { capture_as_root(&args, &t) } else { capture(Path::new(bin()), &args) };
        assert!(o.status.success(), "{source}: {}", text(&o));
        assert_eq!(std::fs::metadata(root.join("g")).unwrap().len(), 100, "the append");
        let m = metrics(&out, &root);
        let total = &m["total"];
        assert_eq!((total["bytes_read"].as_u64(), total["bytes_written"].as_u64(), total["counts"]["fdatasync"].as_u64()), (Some(8192 + 1000), Some(8192 + 100), Some(1)), "{source}: {total}");
        got.push(total.clone());
        if source == "strace" {
            assert!(record(&out)["not_seen"].to_string().contains("which thread issued a POSIX AIO request"));
            continue;
        }
        let rec = record(&out);
        let c = &rec["conversion"];
        assert_eq!(
            (c["posix_aio_requests"].as_u64(), c["posix_aio_served"].as_u64(), c["posix_aio_never_collected"].as_u64(), c["posix_aio_in_flight_at_end"].as_u64(), c["posix_aio_ambiguous"].as_u64()),
            (Some(7), Some(7), Some(0), Some(0), Some(0)),
            "{c}"
        );
        let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
        let count = |k: &str| body.lines().filter(|l| l.contains(&format!(" {k}("))).count();
        assert_eq!((count("aeiou_aio_write"), count("aeiou_aio_fsync"), count("aeiou_lio_listio"), count("aeiou_aio_read"), count("aeiou_aio_serve"), count("aeiou_aio_return")), (3, 1, 1, 1, 7, 7), "{body}");
        let lio = body.lines().find(|l| l.contains(" aeiou_lio_listio(")).unwrap();
        assert!(lio.contains("mode=LIO_WAIT") && lio.matches("op=LIO_READ").count() == 2 && lio.contains("nent=3"), "{lio}");
        assert!(body.lines().any(|l| l.contains(" aeiou_aio_fsync(") && l.contains("op=O_DSYNC")), "{body}");
        assert!(body.lines().any(|l| l.contains(" aeiou_aio_suspend(ids=[")), "{body}");
        // the data ops in the python thread's lane alone
        let (_, lanes) = parsed(&out, &root);
        let with_data = lanes.iter().filter(|l| l.iter().any(|op| matches!(op["op"].as_str(), Some("submit" | "read" | "write" | "fdatasync")))).count();
        assert_eq!(with_data, 1, "{lanes:#?}");
    }
    assert_eq!(got[1]["bytes_read"], got[0]["bytes_read"]);
    assert_eq!(got[1]["counts"], got[0]["counts"]);
}

/// A file written a page at a time (so it is cached in folios of a page: a large write caches
/// large folios, and a fault maps the whole folio), mapped and read a page at a time, in two
/// halves 50 ms apart, then one store.
const MAPPED: &str = r#"
import mmap, os, sys, time
d, page, n = sys.argv[1], mmap.PAGESIZE, 128
fd = os.open(d + "/m", os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
for i in range(n):
    os.pwrite(fd, b"m" * page, i * page)
m = mmap.mmap(fd, n * page, mmap.MAP_SHARED, mmap.PROT_READ)
s = 0
for i in range(0, n // 2):
    s += m[i * page]
time.sleep(0.05)
for i in range(n // 2, n):
    s += m[i * page]
m.close()
w = mmap.mmap(fd, page, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
w[0] = 1
w.close()
os.close(fd)
"#;

/// Faults on a mapping (DESIGN_REVIEW.md §3.98 "Phase 4 step 2"): the file's faults in the trace
/// as runs (each half one, the pause between them past `--fault-gap`, the store its own),
/// counted by the metrics apart from the calls and not replayed by the export; every page
/// where the host's fault-around is one page (the check's verdict), fault-around's stride where
/// not; a longer `--fault-gap` makes the halves one run.
#[test]
fn faults_on_a_mapping_are_traced_as_runs() {
    let _held = fault_around_lock();
    let exe = privileged();
    let t = tmp("faults");
    let root = t.join("data");
    let prog = t.join("mapped.py");
    std::fs::write(&prog, MAPPED).unwrap();
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    let mut runs_of = Vec::new();
    let mut observed_all = true;
    for (tag, gap) in [("default", None), ("long-gap", Some("200ms"))] {
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let out = t.join(format!("cap-{tag}"));
        let mut args = vec!["--source", "ebpf", "--root", s(&root), "-o", s(&out)];
        if let Some(g) = gap {
            args.extend(["--fault-gap", g]);
        }
        args.extend(["--", "python3", s(&prog), s(&root)]);
        let o = capture(&exe, &args);
        assert!(o.status.success(), "{tag}: {}", text(&o));
        let rec = record(&out);
        assert_eq!(rec["complete"], true, "{tag}: {}", rec["losses"]);
        assert_eq!(rec["faults"]["traced"], true, "{tag}: {}", rec["faults"]);
        assert_eq!(rec["faults"]["gap_ns"], if gap.is_some() { 200_000_000 } else { 1_000_000 });
        assert!(rec["source"]["line"][0].as_str().unwrap().contains("fentry,fexit:handle_mm_fault"), "{}", rec["source"]["line"]);
        let observed = rec["faults"]["first_touch_observed"] == true;
        // the check taken again at the end, where the start passed (held by the lock: no capture
        // as root changes the setting under this one)
        assert_eq!(rec["faults"]["first_touch_at_end"] == true, observed, "{tag}: {}", rec["faults"]);
        observed_all &= observed;
        let not_seen = rec["not_seen"].to_string();
        assert!(!not_seen.contains("the page faults they cause are not system calls") && not_seen.contains("after its first"), "{not_seen}");
        assert_eq!(not_seen.contains("the fault-around check was waived"), !observed, "{not_seen}");
        let body = std::fs::read_to_string(out.join("trace.txt")).unwrap();
        let file = format!("aeiou_fault(path=\"{}/m\"", std::fs::canonicalize(&root).unwrap().display());
        assert!(body.contains(&file), "{tag}: {body}");
        let m = metrics(&out, &root);
        let f = &m["faults"];
        // a warm cache: no fault read the disk
        assert_eq!((f["major"].as_u64(), f["write"].as_u64(), f["in_call"].as_u64()), (Some(0), Some(1), Some(0)), "{tag}: {f}");
        let strides: Vec<i64> = f["stride"].as_object().unwrap().keys().map(|k| k.parse().unwrap()).collect();
        if observed {
            assert_eq!(f["faults"], 129, "{tag}: every page once, and the store: {f}");
            assert_eq!(strides, [page as i64], "{tag}: {f}");
        } else {
            // the kernel mapped pages ahead (fault-around, large folios: on this box at the
            // default, one fault mapped all 128 pages): the first touch and the store at least
            let n = f["faults"].as_u64().unwrap();
            assert!((2..129).contains(&n), "{tag}: {f}");
            assert!(strides.iter().all(|&s| s > page as i64), "{tag}: {f}");
        }
        assert!(m["notes"]["faults_kernel_observed"].is_string());
        assert_eq!(m["notes"].get("faults_first_touch_unseen").is_some(), !observed, "{}", m["notes"]);
        assert_eq!(rec["conversion"]["faults_failed"], 0, "{}", rec["conversion"]);
        runs_of.push(f["runs"].as_u64().unwrap());
        // the export keeps the mappings as reads of their ranges and says what it does not replay
        let exp = t.join(format!("export-{tag}.jsonl"));
        let o = Command::new(bin()).args(["export", "--root", s(&root), "-o", s(&exp), s(&out)]).output().unwrap();
        assert!(o.status.success(), "{}", text(&o));
        let head: Value = serde_json::from_str(std::fs::read_to_string(&exp).unwrap().lines().next().unwrap()).unwrap();
        assert_eq!(head["notes"]["faults_not_replayed"], f["faults"], "{head}");
    }
    // the halves, and the store, as runs; a gap longer than the pause joins the halves (where
    // every page faults: where not, which touches fault is how the kernel cached the file that
    // time, and a run is the first touch's and the store's at least)
    if observed_all {
        assert_eq!(runs_of, [3, 2]);
    } else {
        assert!(runs_of.iter().all(|&r| r >= 2), "{runs_of:?}");
    }
}

/// `MAPPED`'s first half, then the host's fault-around made 16 pages (the program runs as root),
/// then its second half: the change another capture as root, ending, or an administrator makes.
const MAPPED_THEN_AROUND: &str = r#"
import mmap, os, sys
d, page, n = sys.argv[1], mmap.PAGESIZE, 128
fd = os.open(d + "/m", os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
for i in range(n):
    os.pwrite(fd, b"m" * page, i * page)
m = mmap.mmap(fd, n * page, mmap.MAP_SHARED, mmap.PROT_READ)
s = 0
for i in range(0, n // 2):
    s += m[i * page]
with open("/sys/kernel/debug/fault_around_bytes", "w") as f:
    f.write(str(16 * page))
for i in range(n // 2, n):
    s += m[i * page]
m.close()
os.close(fd)
"#;

/// A host's fault-around changed during a capture (DESIGN_REVIEW.md §3.98 "Phase 4 step 2", found
/// in CI 2026-11-05): the check, passed at the start, is taken again when the command ends and
/// fails, so the record, `not_seen`, the trace's line, and the metrics say a first touch may not
/// have faulted and why, and `--convert` writes the same line again from the record. As root:
/// the setting is the host's, put back as the test found it.
#[test]
fn a_fault_around_changed_during_the_capture_is_said_as_root() {
    let _held = fault_around_lock();
    const AT: &str = "/sys/kernel/debug/fault_around_bytes";
    let sudo = |args: &[&str]| {
        let o = Command::new("sudo").arg("-n").args(args).output().unwrap();
        assert!(o.status.success(), "sudo -n {args:?}: {}", text(&o));
        String::from_utf8(o.stdout).unwrap().trim().to_string()
    };
    let before = sudo(&["cat", AT]);
    let t = tmp("around-changed");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let prog = t.join("mapped.py");
    std::fs::write(&prog, MAPPED_THEN_AROUND).unwrap();
    let out = t.join("cap");
    let args = ["--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "python3", s(&prog), s(&root)];
    let o = capture_as_root(&args, &t);
    sudo(&["sh", "-c", &format!("echo {before} > {AT}")]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("fault-around changed during the capture"), "{}", text(&o));
    let rec = record(&out);
    let f = &rec["faults"];
    assert_eq!((&f["traced"], &f["first_touch_observed"], &f["first_touch_at_end"]), (&Value::Bool(true), &Value::Bool(false), &Value::Bool(false)), "{f}");
    let not_seen = rec["not_seen"].to_string();
    assert!(not_seen.contains("changed during the capture") && !not_seen.contains("the fault-around check was waived"), "{not_seen}");
    let line = |out: &Path| std::fs::read_to_string(out.join("trace.txt")).unwrap().lines().find(|l| l.contains("--- aeiou: faults: ")).map(str::to_string);
    let l = line(&out).unwrap();
    assert!(l.contains("a first touch of a page may not fault") && l.contains("changed during the capture"), "{l}");
    assert!(metrics(&out, &root)["notes"]["faults_first_touch_unseen"].is_number());
    let o = Command::new(bin()).args(["capture", "--convert", s(&out)]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(line(&out).unwrap(), l);
}

/// `fault-around` fails where a first touch may not fault and nothing is started, saying how
/// to set it; passes where it does.
#[test]
fn the_fault_around_check_refuses_or_passes_as_the_host_is() {
    let _held = fault_around_lock();
    let exe = privileged();
    let t = tmp("fault-around");
    let root = t.join("data");
    std::fs::create_dir_all(&root).unwrap();
    let out = t.join("cap");
    let o = Command::new(&exe).args(["capture", "--accept", "alone", "--accept", "clock", "--source", "ebpf", "--root", s(&root), "-o", s(&out), "--", "true"]).output().unwrap();
    if aeiou::capture::first_touch_faults(&t).unwrap() {
        assert!(o.status.success(), "{}", text(&o));
        assert_eq!(record(&out)["faults"]["first_touch_observed"], true);
    } else {
        assert!(!o.status.success(), "{}", text(&o));
        let msg = text(&o);
        assert!(msg.contains("fault-around") && msg.contains("/sys/kernel/debug/fault_around_bytes") && msg.contains("nothing was started"), "{msg}");
        assert!(!out.join("trace.txt").exists());
    }
}

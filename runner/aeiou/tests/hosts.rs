//! Runs and datagens of several hosts at their edges (RC3): a stop signal on a host that has
//! done its share, a host that hears why it stops, a process too many, and rank 0 gone. Every
//! "host" is a process or a socket on this machine.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// `aeiou CMD AST --root ROOT ARGS` as rank `rank` of `ranks`, its output piped.
fn start(cmd: &str, ast: &Path, root: &Path, args: &[&str], rank: i64, ranks: i64, port: u16) -> Child {
    Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .arg(cmd).arg(ast).arg("--root").arg(root).args(args)
        .args(["--ranks", &ranks.to_string(), "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")])
        .env_remove("AEIOU_CONFIG")
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn signal(c: &Child, sig: i32) {
    assert_eq!(unsafe { libc::kill(c.id() as i32, sig) }, 0);
}

/// Read `out` to the first line that has `what`; the rest is read by a thread, so no pipe fills.
fn until(out: std::process::ChildStdout, what: &str) -> std::thread::JoinHandle<String> {
    let mut r = BufReader::new(out);
    let mut seen = String::new();
    while !seen.lines().last().is_some_and(|l| l.contains(what)) {
        assert!(r.read_line(&mut seen).unwrap() > 0, "ended without `{what}`:\n{seen}");
    }
    std::thread::spawn(move || {
        let _ = r.read_to_string(&mut seen);
        seen
    })
}

/// Its exit status and stderr, once it ends; killed (`None`) after `within`.
fn ended(c: &mut Child, within: Duration) -> (Option<i32>, String) {
    let t = Instant::now();
    let st = loop {
        if let Some(st) = c.try_wait().unwrap() {
            break st.code();
        }
        if t.elapsed() > within {
            let _ = c.kill();
            let _ = c.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut err = String::new();
    c.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    (st, err)
}

/// Ctrl-C while one host has done its share and waits for the others (every host but the one
/// that writes an `array` file, for the whole datagen): on that host it stops every host, as on
/// any other, and one elsewhere is a stop on it too, not a failure (RC3: the first did nothing,
/// both exiting 0, and after the second it exited 1 with "stopped").
#[test]
fn ctrl_c_stops_a_datagen_whose_other_host_has_done_its_share() {
    let dir = crate::common::tmpdir("hosts", "array");
    let ast = dir.join("arr.ast.json");
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "arr", "params": {}, "datasets": {"d": {"pattern": "d/a.bin", "layout": "array", "slot": 4096, "access": "indexed", "count": 98304, "size": {"const": 4096}, "seed": 7}}, "actors": {"a": {"count": 1, "body": []}}}"#).unwrap();
    for at in [1usize, 0] {
        let root = dir.join(format!("root{at}"));
        let port = free_port();
        let mut hosts: Vec<Child> = (0..2).map(|r| start("datagen", &ast, &root, &["--writers", "1"], r, 2, port)).collect();
        let out0 = until(hosts[0].stdout.take().unwrap(), "start gate");
        let out1 = until(hosts[1].stdout.take().unwrap(), "start gate");
        // rank 0, the writer, is held while the other does its share (none) and says so; held
        // before the other's gate it could hold back the word that opens it
        signal(&hosts[0], libc::SIGSTOP);
        std::thread::sleep(Duration::from_millis(500));
        signal(&hosts[at], libc::SIGINT);
        std::thread::sleep(Duration::from_millis(100));
        signal(&hosts[0], libc::SIGCONT);
        let ends: Vec<_> = hosts.iter_mut().map(|c| ended(c, Duration::from_secs(60))).collect();
        let outs = [out0.join().unwrap(), out1.join().unwrap()];
        for (rank, (code, err)) in ends.iter().enumerate() {
            assert_eq!(*code, Some(130), "SIGINT to rank {at}, rank {rank}: {err}\n{}", outs[rank]);
        }
        let m = aeiou::payload::Manifest::read(&root.join("d")).unwrap();
        assert!(m.state == "writing" && !m.progress["stopped"].is_null(), "{}", m.progress);
    }
}

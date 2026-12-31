//! Runs and datagens of several hosts at their edges (RC3): a stop signal on a host that has
//! done its share, a host that hears why it stops, a process too many, and rank 0 gone. Every
//! "host" is a process or a socket on this machine.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aeiou::coord::{Server, Tcp};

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

fn put(s: &mut TcpStream, bodies: &[String]) {
    let all: Vec<u8> = bodies.iter().flat_map(|b| [&(b.len() as u32).to_be_bytes()[..], b.as_bytes()].concat()).collect();
    s.write_all(&all).unwrap();
}

/// The next frame that is no heartbeat; `None` when the peer closed.
fn next(s: &mut TcpStream) -> Option<String> {
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    loop {
        let mut hdr = [0u8; 4];
        s.read_exact(&mut hdr).ok()?;
        let mut body = vec![0u8; u32::from_be_bytes(hdr) as usize];
        s.read_exact(&mut body).ok()?;
        if body != b"\"Heartbeat\"" {
            return Some(String::from_utf8(body).unwrap());
        }
    }
}

fn hello(rank: i64) -> String {
    serde_json::json!({"Hello": {"rank": rank, "ranks": 2, "host": format!("raw{rank}"), "identity": {"cfg": "c"}, "layers": {}, "participants": [], "facts": null}}).to_string()
}

fn tcp(server: &Server, rank: i64) -> anyhow::Result<Tcp> {
    Tcp::connect(&server.addr.to_string(), rank, 2, &format!("host{rank}"), &serde_json::json!({"cfg": "c"}), &serde_json::json!({}), &[], Arc::new(AtomicBool::new(false)))
}

/// Rank 0, its own share done, hears a host's `Halt` and that host's part, stopped short, at
/// once: the corpus is not complete, whatever rank 0's own watch has seen by then (RC3: within
/// its 20 ms the manifest was written `complete` with files missing).
#[test]
fn a_part_stopped_short_is_never_a_complete_corpus() {
    use aeiou::eval::{build_model, Config, Params};
    let loaded = aeiou::load(&crate::common::file_per_sample_as_it_was()).unwrap();
    let cfg = Config { seed: 1, replicas: 2, overrides: vec![("samples".into(), "100".into())], sets: vec![], st_blksize: Default::default(), hosts: 1 };
    let params = Params::new(&loaded.ast, &cfg).unwrap();
    let model = build_model(&loaded.ast, &cfg, &params).unwrap();
    for _ in 0..3 {
        let root = crate::common::tmpdir("hosts", "short");
        let server = Server::start("127.0.0.1:0", 2).unwrap();
        let mut raw = TcpStream::connect(server.addr).unwrap();
        put(&mut raw, &[hello(1)]);
        assert!(next(&mut raw).unwrap().contains("Welcome"));
        let r = std::thread::scope(|s| {
            let h = s.spawn(|| {
                let t = tcp(&server, 0).unwrap();
                let opts = aeiou::datagen::DatagenOpts { root: root.to_path_buf(), endpoints: Default::default(), writers: 2, dedupe: 1, compress: 1, datasets: vec![], rank: 0, ranks: 2, progress: Duration::from_secs(30), resume: None, resize: None, settle: None, sigint: false, ignore_space: false, state: None };
                let hosts = aeiou::datagen::Hosts { tcp: &t, server: Some(&server) };
                aeiou::datagen::datagen(&loaded, &cfg, &params, &model, &opts, Some(&hosts), &mut Vec::new()).map(|_| ())
            });
            // the three rounds that find the hosts' roots one place, rank 1 missing none
            for (n, mine) in [(1, serde_json::json!({"halted": false})), (2, serde_json::json!({"left": null, "halted": false})), (3, serde_json::json!({"missed": [], "halted": false}))] {
                put(&mut raw, &[serde_json::json!({"Done": mine}).to_string()]);
                let all = next(&mut raw).unwrap();
                assert!(all.contains("Judge") && all.contains(&format!("\"round\":{n}")), "{all}");
            }
            put(&mut raw, &["\"Ready\"".into()]);
            assert!(next(&mut raw).unwrap().contains("Start"));
            // rank 1 takes a run it never writes, and rank 0 writes the others
            put(&mut raw, &["{\"Claim\": {\"dataset\": \"train\", \"ticket\": 1}}".into()]);
            let g = next(&mut raw).unwrap();
            assert!(g.contains("Grant") && !g.contains("null"), "{g}");
            std::thread::sleep(Duration::from_millis(600));
            let part = serde_json::json!({"Done": {"host": "raw1", "halted": true, "state": null, "datasets": {"train": {"rank": 1, "host": "raw1", "files_written": 0, "bytes_written": 0, "files_found": 0, "bytes_found": 0, "started": 1, "finished": 1, "direct": false}}}});
            put(&mut raw, &["\"Halt\"".into(), part.to_string()]);
            // hears the end and goes, as a host does
            while next(&mut raw).is_some_and(|m| !m.contains("Result")) {}
            drop(raw);
            h.join().unwrap()
        });
        let e = r.expect_err("a stopped datagen");
        assert!(e.downcast_ref::<aeiou::datagen::Stopped>().is_some(), "{e:#}");
        let m = aeiou::payload::Manifest::read(&root.join("train")).unwrap();
        assert_eq!(m.state, "writing");
    }
}

const STEPS: &str = r#"{"ast": "0.36", "name": "w", "params": {"steps": {"default": 5, "unit": "count", "doc": "steps"}, "step_ns": {"default": 0, "unit": "count", "doc": "step"}, "skew_ns": {"default": 0, "unit": "count", "doc": "more a step an instance id"}},
"namespaces": {"out": {"pattern": "out/r{r}.s{s}", "fields": {"r": "int", "s": "int"}, "size": 4096, "seed": 3}},
"actors": {"rank": {"count": {"param": "replicas"}, "body": [{"loop": {"index": "s", "to": {"param": "steps"}, "body": [
 {"let": {"name": "f", "value": {"object": {"namespace": "out", "fields": {"r": {"actor": "id"}, "s": {"index": "s"}}}}}},
 {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}},
 {"compute": {"ns": {"add": [{"param": "step_ns"}, {"mul": [{"actor": "id"}, {"param": "skew_ns"}]}]}}}]}}]}}}"#;

/// A host still counting what its plan writes when another is refused says why the run ends, as
/// a host at the gate does (RC3: "stopped while the run's writes were counted").
#[test]
fn a_host_in_the_space_walk_hears_why_another_stopped_the_run() {
    let dir = crate::common::tmpdir("hosts", "walk");
    let ast = dir.join("w.ast.json");
    std::fs::write(&ast, STEPS).unwrap();
    let port = free_port();
    // a plan far past the walk's 10 s
    let args = ["--replicas", "3", "--param", "steps=300000000"];
    let mut hosts: Vec<Child> = (0..2).map(|r| start("run", &ast, &dir, &args, r, 3, port)).collect();
    let outs: Vec<_> = hosts.iter_mut().map(|c| until(c.stdout.take().unwrap(), "space: walking")).collect();
    hosts.push(start("run", &ast, &dir, &[&args[..], &["--seed", "2"]].concat(), 2, 3, port));
    let ends: Vec<_> = hosts.iter_mut().map(|c| ended(c, Duration::from_secs(60))).collect();
    for (rank, (code, err)) in ends.iter().enumerate() {
        assert_eq!(*code, Some(1), "rank {rank}: {err}");
        assert!(err.contains("not the same run: seed 2 differs from rank ") && !err.contains("writes were counted"), "rank {rank}: {err}");
    }
    outs.into_iter().for_each(|h| drop(h.join()));
}

/// A namespace's manifest is finished when the run is, its slowest host's end, not rank 0's own:
/// the next run's `--max-gap` counts from it (RC3).
#[test]
fn a_namespace_is_finished_when_its_slowest_host_is() {
    let dir = crate::common::tmpdir("hosts", "finished");
    let ast = dir.join("w.ast.json");
    std::fs::write(&ast, STEPS).unwrap();
    let (root, res, port) = (dir.join("root"), crate::common::results("hosts", "finished"), free_port());
    std::fs::create_dir(&root).unwrap();
    // the instance on rank 1 takes 2 s, rank 0's none
    let prefix = res.prefix().display().to_string();
    let args = ["--replicas", "2", "--param", "steps=2", "--param", "skew_ns=1000000000", "--results", &prefix];
    let hosts: Vec<Child> = (0..2).map(|r| start("run", &ast, &root, &args, r, 2, port)).collect();
    for c in hosts {
        let o = c.wait_with_output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    }
    let read = |p: &Path| -> serde_json::Value { serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap() };
    let took = |v: &serde_json::Value| v["finished"].as_f64().unwrap() - v["started"].as_f64().unwrap();
    let m = read(&root.join("out/.aeiou-namespace.json"));
    let run = if m["finished"].is_null() { &m["run"] } else { &m };
    assert!((2.0..10.0).contains(&took(run)), "{m}");
    let d = read(&res.report());
    assert!((2.0..10.0).contains(&took(&d)), "{} to {}", d["started"], d["finished"]);
}

/// Rank 0's process gone: the others say whose connection closed, before the gate and in a run
/// (RC3: "connection closed" alone).
#[test]
fn the_hosts_left_by_rank_0_name_the_coordinator() {
    let dir = crate::common::tmpdir("hosts", "gone");
    let ast = dir.join("w.ast.json");
    std::fs::write(&ast, STEPS).unwrap();
    for (at, ranks) in [("start gate", 2), ("connected as", 3)] {
        let (root, port) = (dir.join(format!("root{ranks}")), free_port());
        std::fs::create_dir(&root).unwrap();
        // of three, the last never comes, so the gate stays shut
        let mut hosts: Vec<Child> = (0..2).map(|r| start("run", &ast, &root, &["--replicas", "3", "--param", "steps=100000", "--param", "step_ns=10000000"], r, ranks, port)).collect();
        let outs: Vec<_> = hosts.iter_mut().map(|c| until(c.stdout.take().unwrap(), at)).collect();
        std::thread::sleep(Duration::from_millis(300));
        hosts[0].kill().unwrap();
        let (code, err) = ended(&mut hosts[1], Duration::from_secs(30));
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains(&format!("coordinator 127.0.0.1:{port}: ")), "{at}: {err}");
        hosts[0].wait().unwrap();
        outs.into_iter().for_each(|h| drop(h.join()));
    }
}

/// A process too many (a rank started twice, a second run on the port) hears at once that the
/// hosts are all there, and the run it is no part of goes on (RC3: refused the connection, it
/// tried for 120 s).
#[test]
fn a_process_too_many_is_told_and_the_run_goes_on() {
    let server = Server::start("127.0.0.1:0", 2).unwrap();
    let (t0, t1) = (tcp(&server, 0).unwrap(), tcp(&server, 1).unwrap());
    std::thread::sleep(Duration::from_millis(200));
    let t = Instant::now();
    for rank in [1, 5] {
        let mut raw = TcpStream::connect(server.addr).expect("the coordinator listens on");
        put(&mut raw, &[hello(rank)]);
        let m = next(&mut raw).expect("a Stop");
        assert!(m.contains("Stop") && m.contains("its 2 hosts are all connected") && m.contains("rank 1 is host1"), "{m}");
    }
    let e = format!("{:#}", tcp(&server, 1).err().expect("refused"));
    assert!(e.contains("refused rank 1") && e.contains("all connected"), "{e}");
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
    // the run is none the wiser: the gate opens, and rank 0's end waits for its own hosts alone
    let gate = std::thread::scope(|s| {
        let h = s.spawn(|| t1.ready());
        (t0.ready(), h.join().unwrap())
    });
    assert!(gate.0.is_ok() && gate.1.is_ok(), "{gate:?}");
    std::thread::scope(|s| {
        s.spawn(|| server.finish(true, 7, None));
        assert_eq!(t1.result().unwrap(), (true, 7, None));
    });
}

/// A host at its limit of tasks cannot start a thread: whichever one it is, the datagen fails as
/// it does on any error, saying which limit, on every host (RC4 review: the panic waited for the
/// threads already started, and the datagen went on printing its progress). The limit is made of
/// address space, which the test controls and the user's other processes do not: with stacks of
/// 8 GiB, a process has room for `room` threads at once.
#[test]
fn a_datagen_that_cannot_start_a_thread_fails_on_every_host() {
    let dir = crate::common::tmpdir("hosts", "nothread");
    let ast = dir.join("small.ast.json");
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "small", "params": {}, "datasets": {"d": {"pattern": "d/{id div 100}/{id}", "layout": "whole", "access": "indexed", "count": 20000, "size": {"const": 100}, "seed": 7}}, "actors": {"a": {"count": 1, "body": []}}}"#).unwrap();
    let limited = |c: &mut Command, room: u64| {
        use std::os::unix::process::CommandExt;
        c.env("RUST_MIN_STACK", (8u64 << 30).to_string());
        let max = libc::rlimit { rlim_cur: (room * 8 + 4) << 30, rlim_max: (room * 8 + 4) << 30 };
        // SAFETY: `setrlimit` is async-signal-safe
        unsafe { c.pre_exec(move || if libc::setrlimit(libc::RLIMIT_AS, &max) == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }) };
    };
    for room in 0..8 {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["datagen", ast.to_str().unwrap(), "--writers", "12", "--root"]).arg(dir.join(format!("one{room}"))).env_remove("AEIOU_CONFIG").stdout(Stdio::null()).stderr(Stdio::piped());
        limited(&mut c, room);
        let (code, err) = ended(&mut c.spawn().unwrap(), Duration::from_secs(30));
        assert!(code == Some(1) && err.contains("starting a thread for") && err.contains("ulimit -u"), "room for {room}: {code:?}: {err}");
    }
    // the other host fails with it, named: rank 1's writers, past the threads its connection takes
    let port = free_port();
    let root = dir.join("two");
    let mut hosts: Vec<Child> = (0..2)
        .map(|r| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.args(["datagen", ast.to_str().unwrap(), "--writers", "12", "--ranks", "2", "--rank", &r.to_string(), "--coordinator", &format!("127.0.0.1:{port}"), "--root"]).arg(&root);
            c.env_remove("AEIOU_CONFIG").stdout(Stdio::null()).stderr(Stdio::piped());
            if r == 1 {
                limited(&mut c, 8);
            }
            c.spawn().unwrap()
        })
        .collect();
    for (r, c) in hosts.iter_mut().enumerate() {
        let (code, err) = ended(c, Duration::from_secs(30));
        assert!(code == Some(1) && err.contains("starting a thread for a writer"), "rank {r}: {code:?}: {err}");
    }
}

/// A relay between one host and rank 0 at `to`, `edit` given each frame on its way: what it returns
/// is passed on, after its delay. Its port.
fn relay(to: u16, edit: impl Fn(bool, &str) -> Option<Duration> + Send + Sync + 'static) -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let edit = Arc::new(edit);
    std::thread::spawn(move || {
        let (host, _) = l.accept().unwrap();
        let t = Instant::now();
        let rank0 = loop {
            match TcpStream::connect(("127.0.0.1", to)) {
                Ok(s) => break s,
                Err(e) => assert!(t.elapsed() < Duration::from_secs(60), "{e}"),
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        for (up, mut from, mut into) in [(true, host.try_clone().unwrap(), rank0.try_clone().unwrap()), (false, rank0, host)] {
            let edit = edit.clone();
            into.set_nodelay(true).unwrap();
            std::thread::spawn(move || {
                let mut pass = || -> std::io::Result<()> {
                    loop {
                        let mut hdr = [0u8; 4];
                        from.read_exact(&mut hdr)?;
                        let mut body = vec![0u8; u32::from_be_bytes(hdr) as usize];
                        from.read_exact(&mut body)?;
                        if let Some(wait) = edit(up, std::str::from_utf8(&body).unwrap()) {
                            std::thread::sleep(wait);
                            into.write_all(&[&hdr[..], &body].concat())?;
                        }
                    }
                };
                let _ = pass();
                let _ = into.shutdown(std::net::Shutdown::Both);
            });
        }
    });
    port
}

/// The merged report gives the bound on each host's clock, and it holds over the run: rank 1's
/// clock is rank 0's here, and what rank 0 sends it is 100 ms late, before the gate in one run and
/// after it in the other, which moves the offset measured by 50 ms (RC5: the bound was dropped, and
/// the clocks measured once).
#[test]
fn an_offset_between_hosts_is_given_with_its_bound_over_the_run() {
    let ast = r#"{"ast": "0.41", "name": "t", "params": {}, "actors": {"gpu": {"body": [{"barrier": {"scope": "global"}},
        {"let": {"name": "t0", "value": {"clock": {}}}}, {"emit": {"name": "first", "value": {"ref": "t0"}, "reduce": "min"}}]}}}"#;
    for after in [false, true] {
        let dir = crate::common::tmpdir("hosts", &format!("bound{after}"));
        let (file, root, res, port) = (dir.join("t.ast.json"), dir.join("root"), crate::common::results("hosts", &format!("bound{after}")), free_port());
        std::fs::write(&file, ast).unwrap();
        std::fs::create_dir(&root).unwrap();
        let started = AtomicBool::new(false);
        let via = relay(port, move |up, m| {
            use std::sync::atomic::Ordering::SeqCst;
            let late = started.load(SeqCst) == after;
            if m.starts_with("{\"Start\"") {
                started.store(true, SeqCst);
            }
            Some(Duration::from_millis(if !up && late && m.starts_with("{\"Clock\"") { 100 } else { 0 }))
        });
        let prefix = res.prefix().display().to_string();
        let args = ["--replicas", "2", "--no-drop-caches", "--results", &prefix];
        let hosts = [start("run", &file, &root, &args, 0, 2, port), start("run", &file, &root, &args, 1, 2, via)];
        let outs = hosts.map(|c| c.wait_with_output().unwrap());
        for o in &outs {
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        }
        let r: serde_json::Value = serde_json::from_slice(&std::fs::read(res.report()).unwrap()).unwrap();
        let ns = |k: &str| r["result"][k]["1"].as_i64().unwrap_or_else(|| panic!("no {k}: {}", r["result"]));
        let (offset, bound) = (ns("clock_offsets_ns"), ns("clock_bounds_ns"));
        assert!(bound >= offset.abs() && bound >= 50_000_000, "after {after}: {offset} within {bound}");
        let text = String::from_utf8_lossy(&outs[0].stdout);
        assert!(text.contains("clocks: the hosts' clocks are within "), "{text}");
    }
}

/// Rank 0 names the hosts every other waits for, whichever wait it is, and goes on waiting: a host
/// that has not come, one alive that never is ready, one alive whose share never ends (RC5: not a
/// word, for as long as it lasted).
#[test]
fn a_host_the_others_wait_for_is_named() {
    let ast = r#"{"ast": "0.36", "name": "t", "params": {}, "actors": {"gpu": {"body": [{"barrier": {"scope": "global"}}]}}}"#;
    for (kept, want) in [("", "for rank 1 to connect"), ("\"Ready\"", "for rank 1 (HOST) to be ready to start"), ("{\"Report\"", "for rank 1 (HOST) to end its share")] {
        let dir = crate::common::tmpdir("hosts", &format!("late{}", kept.len()));
        let (file, root, port) = (dir.join("t.ast.json"), dir.join("root"), free_port());
        std::fs::write(&file, ast).unwrap();
        std::fs::create_dir(&root).unwrap();
        let host = |rank, port| Command::new(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&file).arg("--root").arg(&root)
            .args(["--replicas", "2", "--no-drop-caches", "--ranks", "2", "--rank", rank, "--coordinator", &format!("127.0.0.1:{port}")])
            .env_remove("AEIOU_CONFIG").env("AEIOU_COORD_HEARTBEAT_MS", "1000")
            .stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let mut zero = host("0", port);
        let one = (!kept.is_empty()).then(|| host("1", relay(port, move |up, m| (!(up && m.starts_with(kept))).then_some(Duration::ZERO))));
        // the wait has no end of its own: what is read is the line, or the run's end without it
        let want = want.replace("HOST", &aeiou::run::hostname());
        let mut seen = String::new();
        let found = BufReader::new(zero.stderr.take().unwrap()).lines().map_while(Result::ok).any(|l| {
            seen += &format!("{l}\n");
            l.starts_with("coordinator: waiting ") && l.ends_with(&want)
        });
        for mut c in [Some(zero), one].into_iter().flatten() {
            let _ = c.kill();
            let _ = c.wait();
        }
        assert!(found, "no `{want}` in:\n{seen}");
    }
}

/// Rank 0's connections are counted as it opens them, two descriptors a host, and a limit with no
/// room for them is said at once (RC5: one a host was counted, the run failed half way through the
/// hosts' coming, and rank 0 waited out the connect window for hosts it could not hear).
#[test]
fn a_rank_0_without_room_for_the_hosts_says_so_at_once() {
    let ast = r#"{"ast": "0.36", "name": "t", "params": {}, "actors": {"gpu": {"body": [{"barrier": {"scope": "global"}}]}}}"#;
    let dir = crate::common::tmpdir("hosts", "fds");
    let (file, root) = (dir.join("t.ast.json"), dir.join("root"));
    std::fs::write(&file, ast).unwrap();
    std::fs::create_dir(&root).unwrap();
    let run = |ranks: &str, more: &str| {
        let o = Command::new("sh").arg("-c").arg(format!("ulimit -n 120; exec \"$@\" {more}")).arg("sh")
            .arg(env!("CARGO_BIN_EXE_aeiou")).arg("run").arg(&file).arg("--root").arg(&root)
            .args(["--replicas", ranks, "--no-drop-caches", "--ranks", ranks, "--rank", "0", "--coordinator", &format!("127.0.0.1:{}", free_port())])
            .env_remove("AEIOU_CONFIG").output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    // 60 hosts fit by one descriptor a host, not by two
    let t = Instant::now();
    let (code, err) = run("60", "");
    assert!(code == Some(1) && err.contains("RLIMIT_NOFILE is 120"), "{code:?}: {err}");
    let (code, err) = run("60", "--ignore-limits");
    assert!(code == Some(1) && err.contains("60 hosts need ") && err.contains("whose limit is 120") && err.contains("`ulimit -n`"), "{code:?}: {err}");
    assert!(t.elapsed() < Duration::from_secs(60), "{:?}", t.elapsed());
}

/// Instances that pass a barrier unequal numbers of times are said to, on one host and on several,
/// whoever is first at it (RC5: only when an instance finished while others waited).
#[test]
fn unequal_barriers_are_warned_of_whatever_the_timing() {
    // instance 1 passes three times as instance 0 has long finished, on a host of its own or not
    let ast = r#"{"ast": "0.36", "name": "t", "params": {}, "actors": {"gpu": {"body": [
        {"loop": {"index": "i", "to": {"add": [1, {"mul": [3, {"actor": "id"}]}]}, "body": [
            {"compute": {"ns": {"mul": [100000000, {"actor": "id"}]}}}, {"barrier": {"scope": "global"}}]}}]}}}"#;
    for ranks in [1, 2] {
        let dir = crate::common::tmpdir("hosts", &format!("unequal{ranks}"));
        let (file, root, port) = (dir.join("t.ast.json"), dir.join("root"), free_port());
        std::fs::write(&file, ast).unwrap();
        std::fs::create_dir(&root).unwrap();
        let hosts: Vec<Child> = (0..ranks).map(|r| start("run", &file, &root, &["--replicas", "2", "--no-drop-caches"], r, ranks, port)).collect();
        let outs: Vec<_> = hosts.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
        for o in &outs {
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        }
        let text = String::from_utf8_lossy(&outs[0].stdout);
        assert!(text.contains("WARNING: barrier `global` was released 3 time(s) without instances that had finished"), "{ranks} hosts: {text}");
    }
}

/// Every instance writes a file of its own under `out/`.
const WRITES: &str = r#"{"ast": "0.36", "name": "writes", "params": {}, "namespaces": {"o": {"pattern": "out/{i}", "fields": {"i": "int"}, "size": 4096, "seed": 1}}, "actors": {"a": {"count": {"param": "replicas"}, "body": [
  {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"i": {"actor": "id"}}}}}},
  {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}, {"write": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}]}}}"#;

fn files(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d).map(|r| r.map(|e| e.unwrap().file_name().into_string().unwrap()).collect()).unwrap_or_default();
    v.sort();
    v
}

/// A run whose output is not one place on every host that writes there is refused on every host, by
/// the host and its path, before anything is written (RC6: each wrote its share to its own
/// storage, and the run was valid, its rate of two storages). One place under another path is one,
/// also when a host sees it late; and a host that runs no instance needs none.
#[test]
fn a_run_whose_hosts_write_to_unlike_places_is_refused() {
    let dir = crate::common::tmpdir("hosts", "places");
    let ast = dir.join("writes.ast.json");
    std::fs::write(&ast, WRITES).unwrap();
    // what rank 0's root holds first, the hosts' roots, and further arguments
    let run = |roots: [&Path; 2], more: &[&str]| -> Vec<(Option<i32>, String)> {
        let port = free_port();
        let args = [&["--no-drop-caches"], more].concat();
        let mut hosts: Vec<Child> = (0..2).map(|r| start("run", &ast, roots[r as usize], &args, r, 2, port)).collect();
        let outs: Vec<_> = hosts.iter_mut().map(|c| until(c.stdout.take().unwrap(), "")).collect();
        let ends = hosts.iter_mut().map(|c| ended(c, Duration::from_secs(60))).collect();
        outs.into_iter().for_each(|o| drop(o.join().unwrap()));
        ends
    };
    let (one, other) = (dir.join("one"), dir.join("other"));
    std::fs::create_dir_all(&one).unwrap();
    let refused = |ends: &[(Option<i32>, String)]| {
        for (rank, (code, err)) in ends.iter().enumerate() {
            assert!(*code == Some(1) && err.contains(&format!("namespace(s) o: {} on rank 1 (", other.join("out").display())) && err.contains("is not the directory rank 0 has there"), "rank {rank}: {code:?} {err}");
        }
    };
    let passed = |ends: &[(Option<i32>, String)]| assert!(ends.iter().all(|e| e.0 == Some(0)), "{ends:?}");
    // the other host's mount is missing: no such directory, and then an empty one below its mount point
    refused(&run([&one, &other], &["--replicas", "2"]));
    assert!(files(&one.join("out")).is_empty() && files(&other).is_empty(), "{:?} {:?}", files(&one.join("out")), files(&other));
    // the same place by another path, one that is there only after a while
    let link = dir.join("link");
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_secs(3));
            std::os::unix::fs::symlink(&one, &link).unwrap();
        });
        passed(&run([&one, &link], &["--replicas", "2"]));
    });
    let whole = [".aeiou-namespace.json", "0", "1"];
    assert_eq!(files(&one.join("out")), whole);
    std::fs::create_dir_all(other.join("out")).unwrap();
    refused(&run([&one, &other], &["--replicas", "2", "--clean-namespaces"]));
    assert!(files(&one.join("out")).is_empty() && files(&other.join("out")).is_empty());
    // the host without the mount runs none of the instances, until the ranks are rotated
    passed(&run([&one, &other], &["--replicas", "1", "--clean-namespaces"]));
    assert_eq!(files(&one.join("out")), [".aeiou-namespace.json", "0"]);
    refused(&run([&one, &other], &["--replicas", "1", "--clean-namespaces", "--rank-rotate", "1"]));
    // what a run killed as its hosts looked has left is no file of anyone's
    std::fs::remove_dir_all(one.join("out")).unwrap();
    std::fs::create_dir(one.join("out")).unwrap();
    std::fs::write(one.join("out/.aeiou-state-probe-0123456789abcdef"), b"").unwrap();
    passed(&run([&one, &one], &["--replicas", "2"]));
}

/// On a file system that a run has filled, `--clean-namespaces` cannot write its own mark either: the
/// refusal names the way on (RC6: only `No space left on device`), and the way works.
#[test]
fn a_clean_of_a_full_file_system_names_the_way_on() {
    let dir = crate::common::tmpdir("hosts", "full");
    let ast = dir.join("writes.ast.json");
    std::fs::write(&ast, WRITES).unwrap();
    std::fs::create_dir(dir.join("mnt")).unwrap();
    let user = Command::new("unshare").args(["-Urm", "true"]).output().unwrap().status.success();
    let ns: &[&str] = if user { &["unshare", "-Urm"] } else { &["sudo", "-n", "unshare", "-m"] };
    let script = r#"mount -t tmpfs -o size=256k x mnt && mkdir mnt/out && echo '{"aeiou_claim": 1}' > mnt/out/.aeiou-namespace.started || exit 9
        i=0; while head -c 32768 /dev/zero > mnt/out/$i; do i=$((i+1)); done 2>/dev/null
        run() { "$0" run "$1" --root mnt --replicas 1 --no-drop-caches --clean-namespaces 2>&1 > /dev/null; echo "exit $?"; }
        run "$1"; rm mnt/out/1; run "$1"; ls mnt/out"#;
    let o = Command::new(ns[0]).args(&ns[1..]).args(["sh", "-c", script, env!("CARGO_BIN_EXE_aeiou")]).arg(&ast).current_dir(&*dir).env_remove("AEIOU_CONFIG").output().unwrap();
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    let (first, second) = out.split_once("exit 1\n").unwrap_or_else(|| panic!("{out}{}", String::from_utf8_lossy(&o.stderr)));
    assert!(first.contains("No space left on device") && first.contains("remove a file or two of the last run's by hand"), "{out}");
    assert_eq!(second, "exit 0\n0\n", "{out}");
}

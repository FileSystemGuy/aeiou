//! Contract 0.41 (brief item 88, stage A1; `DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed",
//! P1′ to P4): a `hook` called out by instance, host, or run, its generic meaning or the command
//! `--hook` binds; `clock` and `emit`, the run's clock read and reported, an instant on rank 0's
//! clock; each phase's marks; `hosts` and `host_ranks`; and a namespace's `content`, IOR's words.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

/// An IOR-like abstract: each instance writes `n` transfers of `xfer` bytes to its own file of
/// a namespace whose content is IOR's `timestamp` words (`id << 32 | 7 + word`), in a phase,
/// then calls out `hooks`, and emits the write's start, end, and duration and `host_ranks`.
fn doc(hooks: &[(&str, &str)]) -> Value {
    let mut body = vec![
        json!({"let": {"name": "t0", "value": {"clock": {}}}}),
        json!({"phase": {"name": "write", "body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "w", "fields": {"k": {"actor": "id"}}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}},
            {"loop": {"index": "i", "to": {"param": "n"}, "body": [{"write": {"file": {"ref": "f"}, "len": {"param": "xfer"}}}]}},
            {"close": {"file": {"ref": "f"}}}]}}),
    ];
    for (name, scope) in hooks {
        body.push(json!({"hook": {"name": name, "scope": scope}}));
    }
    body.extend([
        json!({"let": {"name": "t1", "value": {"clock": {}}}}),
        json!({"emit": {"name": "write_start", "value": {"ref": "t0"}, "reduce": "min"}}),
        json!({"emit": {"name": "write_end", "value": {"ref": "t1"}, "reduce": "max"}}),
        json!({"emit": {"name": "write_ns", "value": {"sub": [{"ref": "t1"}, {"ref": "t0"}]}, "reduce": "hist"}}),
        json!({"emit": {"name": "bytes", "value": {"mul": [{"param": "n"}, {"param": "xfer"}]}, "reduce": "sum"}}),
        json!({"emit": {"name": "host_ranks", "value": {"param": "host_ranks"}, "reduce": "max"}}),
    ]);
    json!({"ast": "0.41", "name": "ior_toy",
        "params": {"xfer": {"default": 1001}, "n": {"default": 3}},
        "namespaces": {"w": {"pattern": "f.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3,
            "content": {"word": {"add": [{"mul": [{"actor": "id"}, 4294967296_i64]}, {"add": [7, {"word": {}}]}]}}}},
        "actors": {"gpu": {"count": {"param": "replicas"}, "body": body}}})
}

fn write(dir: &Path, d: &Value) -> PathBuf {
    let p = dir.join("ior_toy.ast.json");
    std::fs::write(&p, serde_json::to_string_pretty(d).unwrap()).unwrap();
    p
}

fn aeiou() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.env_remove("AEIOU_CONFIG");
    c
}

fn out(o: &std::process::Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// The bytes IOR's `timestamp` buffer gives a transfer of `len` for instance `id`.
fn ior_bytes(id: u64, len: usize) -> Vec<u8> {
    let mut v: Vec<u8> = (0..len / 8).flat_map(|i| ((id << 32) | (7 + i as u64)).to_le_bytes()).collect();
    v.extend((len / 8 * 8..len).map(|i| i as u8));
    v
}

fn lines(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p).unwrap_or_default().lines().map(str::to_string).collect()
}

#[test]
fn one_host_writes_ior_s_words_calls_out_by_scope_and_reports_its_emits() {
    for posix in ["sync", "io_uring"] {
        let t = crate::common::tmpdir("callouts", posix);
        let root = t.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let ast = write(&t, &doc(&[("sync", "instance"), ("drop_caches", "host")]));
        let res = crate::common::results("callouts", posix);
        let (ilog, hlog) = (t.join("instance.log"), t.join("host.log"));
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "3", "--no-drop-caches", "--posix", posix]).arg("--root").arg(&root)
            .arg("--results").arg(res.prefix())
            .arg("--hook").arg(format!("sync=echo $AEIOU_HOOK $AEIOU_HOOK_INSTANCE $AEIOU_HOOK_RANK >> {}", ilog.display()))
            .arg("--hook").arg(format!("drop_caches=echo $AEIOU_HOOK $AEIOU_HOOK_INSTANCE >> {}; test -d \"$AEIOU_HOOK_RUN_DIR\"", hlog.display()))
            .output().unwrap();
        assert!(o.status.success(), "{posix}: {}", out(&o));
        // every transfer of an instance carries the same bytes: its words, then the tail's
        // bytes the low byte of their index
        for id in 0..3u64 {
            let got = std::fs::read(root.join(format!("f.{id}"))).unwrap();
            assert_eq!(got, ior_bytes(id, 1001).repeat(3), "{posix}: f.{id}");
        }
        let mut il = lines(&ilog);
        il.sort();
        assert_eq!(il, ["sync 0 0", "sync 1 0", "sync 2 0"], "{posix}: an instance's hook, each instance");
        assert_eq!(lines(&hlog).len(), 1, "{posix}: a host's hook, once: {:?}", lines(&hlog));
        let r = res.json();
        let host = &r["result"];
        let results = &host["results"];
        assert_eq!(results["emit.host_ranks"], json!(3.0), "{posix}: {results}");
        assert_eq!(results["emit.bytes"], json!(3.0 * 3003.0));
        assert_eq!(results["emit.write_ns.count"], json!(3.0));
        let (s, e) = (results["emit.write_start"].as_f64().unwrap(), results["emit.write_end"].as_f64().unwrap());
        assert!(0.0 <= s && s < e, "{posix}: {results}");
        assert_eq!(results["emit.write_start.raw"], results["emit.write_start"]);
        let wall = results["phase.write.wall_s"].as_f64().unwrap();
        assert!(wall > 0.0 && wall <= (e - s) / 1e9, "{posix}: the phase lies within the emits: {results}");
        assert_eq!(host["hooks"]["sync"]["calls"], json!(3));
        assert_eq!(host["hooks"]["drop_caches"]["calls"], json!(1));
        let text = String::from_utf8_lossy(&o.stdout);
        assert!(text.contains("result.emit.host_ranks = 3") && text.contains("hook drop_caches calls=1") && text.contains(" wall="), "{text}");
    }
}

#[test]
fn a_generic_hook_is_called_out_with_no_binding() {
    let t = crate::common::tmpdir("callouts", "generic");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = write(&t, &doc(&[("sync", "run")]));
    let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches"]).arg("--root").arg(&root).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("hook sync calls=1"), "{}", out(&o));
}

#[test]
fn two_hosts_call_out_a_run_hook_on_rank_0_and_put_instants_on_its_clock() {
    let t = crate::common::tmpdir("callouts", "two");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = write(&t, &doc(&[("sync", "run"), ("drop_caches", "host")]));
    let (rlog, hlog) = (t.join("run.log"), t.join("host.log"));
    let res = crate::common::results("callouts", "two");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut children = Vec::new();
    for rank in 0..2 {
        let mut c = aeiou();
        c.args(["run", ast.to_str().unwrap(), "--replicas", "3", "--no-drop-caches", "--ranks", "2", "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")])
            .arg("--root").arg(&root).arg("--results").arg(res.prefix())
            .arg("--hook").arg(format!("sync=echo $AEIOU_HOOK_RANK >> {}", rlog.display()))
            .arg("--hook").arg(format!("drop_caches=echo $AEIOU_HOOK_RANK >> {}", hlog.display()));
        children.push(c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap());
        if rank == 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    for c in children {
        let o = c.wait_with_output().unwrap();
        assert!(o.status.success(), "{}", out(&o));
    }
    assert_eq!(lines(&rlog), ["0"], "the run's hook, on rank 0 alone");
    let mut h = lines(&hlog);
    h.sort();
    assert_eq!(h, ["0", "1"], "a host's hook, once on each host");
    for id in 0..3u64 {
        assert_eq!(std::fs::read(root.join(format!("f.{id}"))).unwrap(), ior_bytes(id, 1001).repeat(3));
    }
    let r = res.json();
    let merged = &r["result"];
    let results = &merged["results"];
    // 3 instances on 2 hosts: 2 on host 0, so host 0's block is `ceil(3 / 2)`
    assert_eq!(results["emit.host_ranks"], json!(2.0), "{results}");
    assert!(merged["clock_offsets_ns"].get("1").is_some(), "{merged}");
    assert!(results["phase.write.wall_s"].as_f64().unwrap() > 0.0);
    assert_eq!(merged["hooks"]["sync"]["calls"], json!(1));
    assert_eq!(merged["hooks"]["drop_caches"]["calls"], json!(2));
    // A4: every barrier release rank 0 sent, from its sending to each host's receipt on rank
    // 0's clock (the hooks' barriers here), and each host's coordinator threads' CPU
    let host1: Value = serde_json::from_slice(&std::fs::read(res.run().join("rank-1.report.json")).unwrap()).unwrap();
    let (all, h0, h1) = (&merged["barrier_release"], &r["this_host"]["barrier_release"], &host1["result"]["barrier_release"]);
    let n = |h: &Value| h["count"].as_u64().unwrap_or_else(|| panic!("no count: {h}"));
    assert!(n(h0) > 0 && n(h0) == n(h1) && n(all) == n(h0) + n(h1), "{all} {h0} {h1}");
    assert!(all["max_ns"].as_u64().unwrap() < 2_000_000_000, "{all}");
    for (who, d) in [("rank 0", &r["this_host"]), ("rank 1", &host1["result"])] {
        assert!(d["counters"]["coord_cpu_ns"].as_u64().unwrap() > 0, "{who}: {}", d["counters"]);
    }
}

/// A hook's command is shown without its secrets, in a run that passes, in one it fails, and where
/// two hosts' differ: by the secret alone too, which the refusal says (RC7).
#[test]
fn a_hooks_command_is_shown_without_its_secrets() {
    let t = crate::common::tmpdir("callouts", "secret");
    let root = t.join("root");
    let ast = write(&t, &doc(&[("sync", "instance")]));
    let host = |res: &crate::common::Results, hook: &str, more: &[&str]| {
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut c = aeiou();
        c.args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches", "--root"]).arg(&root).arg("--results").arg(res.prefix()).args(["--hook", hook]).args(more);
        c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap()
    };
    let clean = |o: &std::process::Output, res: &crate::common::Results| {
        assert!(!out(o).contains("S3CR"), "{}", out(o));
        assert_eq!(res.runs().iter().map(|r| crate::common::files_with(r, "S3CR").len()).sum::<usize>(), 0);
    };
    for (cmd, shown) in [
        ("true http://u:S3CR@h/", "true http://u:<redacted>@h/"),
        ("true http://u:p/S3CR@h/", "true http://u:<redacted>@h/"),
        ("API_KEY=S3CR true", "API_KEY=<redacted> true"),
        ("true --password S3CR", "true --password <redacted>"),
    ] {
        let res = crate::common::results("callouts", "secret");
        let o = host(&res, &format!("sync={cmd}"), &[]).wait_with_output().unwrap();
        assert!(o.status.success(), "{}", out(&o));
        clean(&o, &res);
        assert_eq!(res.json()["options"]["hooks"]["sync"], json!({"command": shown, "redacted": true}));
        assert!(out(&o).contains(&format!("  hook = sync={shown} ")), "{}", out(&o));
        let res = crate::common::results("callouts", "secret-fails");
        let o = host(&res, &format!("sync={cmd}; false"), &[]).wait_with_output().unwrap();
        assert!(!o.status.success() && out(&o).contains("ended exit status: 1"), "{}", out(&o));
        clean(&o, &res);
        let o = host(&res, &format!("synk={cmd}"), &[]).wait_with_output().unwrap();
        assert!(out(&o).contains("no hook `synk`"), "{}", out(&o));
        clean(&o, &res);
    }
    let res = crate::common::results("callouts", "secret-two");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port().to_string();
    let at = format!("127.0.0.1:{port}");
    let pair = |cmds: [&str; 2], at: &str| {
        let hosts = [0, 1].map(|r| host(&res, &format!("sync={}", cmds[r]), &["--ranks", "2", "--rank", &r.to_string(), "--coordinator", at]));
        hosts.map(|c| c.wait_with_output().unwrap())
    };
    let secret = ["true http://u:0S3CR@h/", "true http://u:1S3CR@h/"];
    for (cmds, what) in [(secret, "'s only in what is redacted there"), ([secret[0], "false http://u:0S3CR@h/"], r#"'s {"sync":{"command":""#)] {
        for o in pair(cmds, &at) {
            assert!(!o.status.success() && out(&o).contains("not the same run: hooks {") && out(&o).contains(what), "{}", out(&o));
            clean(&o, &res);
        }
    }
    // one command on both hosts: the same run, and nothing said to guess the secret against
    for o in pair([secret[0]; 2], &at) {
        assert!(o.status.success(), "{}", out(&o));
        clean(&o, &res);
    }
    let bound = std::collections::BTreeMap::from([("sync".to_string(), secret[0].to_string())]);
    let sha = aeiou::hook::identity(&bound)["sync"]["sha256"].as_str().unwrap().to_string();
    assert_eq!(res.runs().iter().map(|r| crate::common::files_with(r, &sha).len()).sum::<usize>(), 0);
}

/// A `run` hook is called out once whichever hosts hold the instances: under `--rank-rotate`, with
/// more hosts than instances, rank 0 holds none (RC5: nobody called it, and nothing said so).
#[test]
fn a_run_hook_is_called_out_where_instance_0_is() {
    for posix in ["sync", "io_uring"] {
        let t = crate::common::tmpdir("callouts", &format!("rotated-{posix}"));
        let root = t.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let ast = write(&t, &doc(&[("sync", "run")]));
        let log = t.join("run.log");
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let children: Vec<_> = (0..3).map(|rank| {
            let mut c = aeiou();
            c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--posix", posix, "--rank-rotate", "1"])
                .args(["--ranks", "3", "--rank", &rank.to_string(), "--coordinator", &format!("127.0.0.1:{port}")])
                .arg("--root").arg(&root).arg("--hook").arg(format!("sync=echo $AEIOU_HOOK_RANK $AEIOU_HOOK_INSTANCE >> {}", log.display()));
            c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap()
        }).collect();
        for c in children {
            let o = c.wait_with_output().unwrap();
            assert!(o.status.success(), "{}", out(&o));
        }
        assert_eq!(lines(&log), ["2 0"], "{posix}");
    }
}

#[test]
fn host_ranks_enters_the_plan_and_the_dry_run_reads_no_clock() {
    let t = crate::common::tmpdir("callouts", "plan");
    let mut d = doc(&[]);
    // a loop over the instances on host 0, as IOR's read-back reads a neighbour's file
    d["actors"]["gpu"]["body"].as_array_mut().unwrap().push(json!({"loop": {"index": "h", "to": {"param": "host_ranks"}, "body": [
        {"let": {"name": "g", "value": {"object": {"namespace": "w", "fields": {"k": {"mod": [{"add": [{"actor": "id"}, {"param": "host_ranks"}]}, {"param": "replicas"}]}}}}}},
        {"stat": {"file": {"ref": "g"}}}]}}));
    let ast = write(&t, &d);
    let ops = |ranks: &str| {
        let o = aeiou().args(["dry-run", ast.to_str().unwrap(), "--replicas", "4", "--ranks", ranks]).output().unwrap();
        assert!(o.status.success(), "{}", out(&o));
        let s = String::from_utf8_lossy(&o.stdout).into_owned();
        s.lines().find(|l| l.starts_with("fingerprint ")).unwrap().to_string()
    };
    assert_ne!(ops("1"), ops("2"), "`hosts` changes what an abstract that reads it plans");
}

#[test]
fn the_run_refuses_a_hook_it_cannot_bind_and_a_compression_no_content_takes() {
    let t = crate::common::tmpdir("callouts", "usage");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = write(&t, &doc(&[("sync", "instance")]));
    for (extra, want) in [
        (vec!["--hook", "fsync=true"], "no hook `fsync`"),
        (vec!["--hook", "sync"], "expected NAME=COMMAND"),
        (vec!["--hook", "drop_caches=true"], "the abstract calls out no hook `drop_caches`"),
        (vec!["--write-compress", "2"], "declares its content"),
        (vec!["--hook", "sync=false"], "hook `sync`: `false` ended"),
    ] {
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches"]).arg("--root").arg(&root).args(&extra).output().unwrap();
        assert!(!o.status.success(), "{extra:?}");
        assert!(out(&o).contains(want), "{extra:?}: {}", out(&o));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
    }
}

/// A4: a content's bytes are its words whichever way they are made and written: an expression
/// affine in `word` filled by a loop, any other by the interpreter; a write of whole words
/// straight from them under a buffered backend, a write with a tail, or under `--cache direct`,
/// copied into the aligned buffer. Every file is the formula's bytes, every transfer the same.
#[test]
fn a_content_s_bytes_are_its_words_on_every_path() {
    let affine = json!({"sub": [{"mul": [{"word": {}}, 3]}, {"neg": {"add": [{"actor": "id"}, 2]}}]});
    let other = json!({"add": [{"mod": [{"word": {}}, 5]}, {"mul": [{"actor": "id"}, 1000]}]});
    let cases: [(&str, Value, fn(u64, u64) -> u64); 2] = [("affine", affine, |id, i| 3 * i + id + 2), ("other", other, |id, i| i % 5 + 1000 * id)];
    for (name, word, f) in cases {
        for (posix, xfer) in [("per-open", 4096), ("per-open", 1001), ("direct", 4096)] {
            let t = crate::common::tmpdir("callouts", &format!("bytes-{name}-{posix}-{xfer}"));
            let root = t.join("root");
            std::fs::create_dir_all(&root).unwrap();
            let mut d = doc(&[]);
            d["namespaces"]["w"]["content"]["word"] = word.clone();
            d["params"]["xfer"]["default"] = json!(xfer);
            let ast = write(&t, &d);
            let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches", "--posix", "sync", "--cache", posix]).arg("--root").arg(&root).output().unwrap();
            assert!(o.status.success(), "{name} {posix} {xfer}: {}", out(&o));
            for id in 0..2u64 {
                let mut one: Vec<u8> = (0..xfer / 8).flat_map(|i| f(id, i as u64).to_le_bytes()).collect();
                one.extend((xfer / 8 * 8..xfer).map(|i| i as u8));
                assert_eq!(std::fs::read(root.join(format!("f.{id}"))).unwrap(), one.repeat(3), "{name} {posix} {xfer}: f.{id}");
            }
        }
    }
}

/// A4: the bytes aeiou makes for writes' buffers, and the time it takes, are reported apart from
/// the ops' times: none for a content's whole words written as they are, every byte for a
/// content's copy with a tail and for a namespace's generated payload.
#[test]
fn the_bytes_made_for_writes_are_reported_apart() {
    for (what, xfer, content) in [("words", 4096, true), ("tail", 1001, true), ("payload", 4096, false)] {
        let t = crate::common::tmpdir("callouts", &format!("fill-{what}"));
        let root = t.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let mut d = doc(&[]);
        d["params"]["xfer"]["default"] = json!(xfer);
        if !content {
            d["namespaces"]["w"].as_object_mut().unwrap().remove("content");
        }
        let ast = write(&t, &d);
        let res = crate::common::results("callouts", &format!("fill-{what}"));
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches"]).arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
        assert!(o.status.success(), "{what}: {}", out(&o));
        let r = res.json();
        let fill = &r["result"]["fill"];
        let made = if what == "words" { 0 } else { 2 * 3 * xfer };
        assert_eq!(fill["bytes"], json!(made), "{what}: {}", r["result"]);
        assert_eq!(fill["ns"].as_u64().unwrap() > 0, made > 0, "{what}: {fill}");
        let text = String::from_utf8_lossy(&o.stdout);
        assert!(text.contains("write buffers made: "), "{what}: {text}");
    }
}

/// A4: each phase's CPU, the thread time of the instances while in it (user and system), where an
/// instance has a thread of its own; an event loop's thread is every instance's, so under
/// `io_uring` the phases carry none.
#[test]
fn a_phase_s_cpu_is_its_instances_thread_time() {
    let mut d = doc(&[]);
    d["params"]["xfer"]["default"] = json!(1 << 20);
    d["params"]["n"]["default"] = json!(64);
    d["namespaces"]["w"].as_object_mut().unwrap().remove("content");
    let body = d["actors"]["gpu"]["body"].as_array_mut().unwrap();
    body.push(json!({"phase": {"name": "look", "body": [
        {"let": {"name": "g", "value": {"object": {"namespace": "w", "fields": {"k": {"actor": "id"}}}}}},
        {"stat": {"file": {"ref": "g"}}}]}}));
    for posix in ["sync", "io_uring"] {
        let t = crate::common::tmpdir("callouts", &format!("phase-cpu-{posix}"));
        let root = t.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let ast = write(&t, &d);
        let res = crate::common::results("callouts", &format!("phase-cpu-{posix}"));
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "2", "--no-drop-caches", "--posix", posix]).arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
        assert!(o.status.success(), "{posix}: {}", out(&o));
        let r = res.json();
        let ph = &r["result"]["phases"];
        let cpu = |p: &str| ph[p]["cpu_user_ns"].as_u64().zip(ph[p]["cpu_sys_ns"].as_u64()).map(|(u, s)| u + s);
        let text = String::from_utf8_lossy(&o.stdout);
        if posix == "sync" {
            // 128 MiB of payload made in the write phase: milliseconds of CPU; a stat each, far less
            let (w, l) = (cpu("write").expect("write's cpu"), cpu("look").expect("look's cpu"));
            assert!(w > 5_000_000 && w > 10 * l, "write {w} ns, look {l} ns: {ph}");
            assert!(text.lines().any(|l| l.starts_with("phase write") && l.contains(" cpu=")), "{text}");
        } else {
            assert_eq!((cpu("write"), cpu("look")), (None, None), "{ph}");
            assert!(!text.lines().any(|l| l.starts_with("phase write") && l.contains(" cpu=")), "{text}");
        }
    }
}

/// RC4: a hook of one instance is that instance's wait alone. Under an event loop it was called on
/// the loop's thread: the reads the other instances had in flight ended when it did, and their
/// computes with them.
#[test]
fn a_hook_holds_no_other_instance() {
    let f = json!({"file": {"dataset": "d", "id": 0}});
    let d = json!({"ast": "0.41", "name": "held",
        "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 1, "size": {"const": 4096}, "seed": 7}},
        "actors": {
            "h": {"count": 1, "body": [{"compute": {"ns": 20_000_000}}, {"hook": {"name": "sync", "scope": "instance"}}]},
            "r": {"count": 2, "body": [{"open": {"file": f, "flags": ["RDONLY"]}},
                {"loop": {"index": "i", "to": 40, "body": [
                    {"let": {"name": "t0", "value": {"clock": {}}}},
                    {"compute": {"ns": 2_000_000}}, {"read": {"file": f, "len": 4096, "offset": 0}},
                    {"let": {"name": "t1", "value": {"clock": {}}}},
                    {"emit": {"name": "turn", "value": {"sub": [{"ref": "t1"}, {"ref": "t0"}]}, "reduce": "max"}}]}},
                {"close": {"file": f}}]}}});
    let t = crate::common::tmpdir("callouts", "held");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = write(&t, &d);
    let o = aeiou().args(["datagen", ast.to_str().unwrap(), "--root"]).arg(&root).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    for posix in ["sync", "io_uring", "libaio"] {
        let mut c = aeiou();
        let res = crate::common::results("callouts", &format!("held-{posix}"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--hook", "sync=sleep 1", "--posix", posix]);
        if posix != "sync" {
            c.args(["--threads", "1"]);
        }
        let o = c.arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
        assert!(o.status.success(), "{posix}: {}", out(&o));
        let r = &res.json()["result"];
        let turn = r["results"]["emit.turn"].as_f64().unwrap();
        assert!(turn < 0.7e9, "{posix}: an iteration of 2 ms took {turn} ns beside another instance's hook");
        let h = &r["hooks"]["sync"];
        assert!(h["calls"] == 1 && h["ns"].as_u64().unwrap() >= 1_000_000_000, "{posix}: {h}");
        assert!(r["elapsed_ns"].as_u64().unwrap() >= 1_000_000_000, "{posix}: the run ended before its hook");
    }
    // one that fails is the run's error, naming the instance
    for posix in ["sync", "io_uring", "libaio"] {
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--hook", "sync=exit 3", "--posix", posix]).arg("--root").arg(&root).output().unwrap();
        assert!(!o.status.success() && out(&o).contains("hook `sync`: `exit 3` ended exit status: 3") && out(&o).contains("h#0"), "{posix}: {}", out(&o));
    }
}

/// RC4: the buffers an instance's thread faults in are in neither a phase's wall time nor the
/// run's: with 256 MiB of them, the first of two like phases took as long as they did.
#[test]
fn a_phase_s_wall_time_holds_no_making_of_buffers() {
    let f = json!({"file": {"dataset": "d", "id": 0}});
    let part = |name: &str| json!({"phase": {"name": name, "body": [{"open": {"file": f, "flags": ["RDONLY"]}}, {"read": {"file": f, "len": 4096, "offset": 0}}, {"close": {"file": f}}]}});
    let d = json!({"ast": "0.36", "name": "ready",
        "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 1, "size": {"const": 4096}, "seed": 7}},
        "actors": {"gpu": {"count": 1, "body": [part("first"), part("second")]}}});
    let t = crate::common::tmpdir("callouts", "ready");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let ast = write(&t, &d);
    let o = aeiou().args(["datagen", ast.to_str().unwrap(), "--root"]).arg(&root).output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
    for posix in ["sync", "posix-aio", "mmap"] {
        // the least of a few runs: a busy host adds to a run and takes nothing from one
        let mut least = (f64::MAX, f64::MAX);
        for i in 0..4 {
            let res = crate::common::results("callouts", &format!("ready-{posix}-{i}"));
            let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--buffer-mib", "256", "--posix", posix]).arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
            assert!(o.status.success(), "{posix}: {}", out(&o));
            let r = &res.json()["result"];
            least = (least.0.min(r["results"]["phase.first.wall_s"].as_f64().unwrap()), least.1.min(r["elapsed_ns"].as_f64().unwrap() / 1e9));
        }
        assert!(least.0 < 0.010 && least.1 < 0.015, "{posix}: phase and run, seconds: {least:?}");
    }
}

/// RC4: a phase's first op is in its CPU. The switch came after that op had completed, so a phase
/// of one large write showed none and the phase before it had it all; a `parallel`'s sub-actor,
/// whose thread begins in no phase, lost it.
#[test]
fn a_phase_s_first_op_is_in_its_cpu() {
    let file = |k: Value| json!({"object": {"namespace": "w", "fields": {"k": k}}});
    let open = |k: Value| json!({"open": {"file": file(k), "flags": ["WRONLY", "CREAT"]}});
    let big = |k: Value| json!({"phase": {"name": "big", "body": [{"write": {"file": file(k), "len": 64 << 20}}]}});
    let close = |k: Value| json!({"close": {"file": file(k)}});
    let doc = |body: Value| json!({"ast": "0.36", "name": "first_op",
        "namespaces": {"w": {"pattern": "f.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3}},
        "actors": {"gpu": {"count": 1, "body": body}}});
    let s = json!({"index": "s"});
    for (tag, body) in [
        ("alone", json!([{"phase": {"name": "small", "body": [open(json!(0))]}}, big(json!(0)), close(json!(0))])),
        ("parallel", json!([{"parallel": {"index": "s", "width": 3, "body": [open(s.clone()), big(s.clone()), close(s)]}}])),
    ] {
        let t = crate::common::tmpdir("callouts", &format!("first-op-{tag}"));
        let root = t.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let ast = write(&t, &doc(body));
        let res = crate::common::results("callouts", &format!("first-op-{tag}"));
        let o = aeiou().args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--posix", "sync"]).arg("--root").arg(&root).arg("--results").arg(res.prefix()).output().unwrap();
        assert!(o.status.success(), "{tag}: {}", out(&o));
        let r = res.json();
        let ph = &r["result"]["phases"];
        let cpu = |p: &str| ph[p]["cpu_user_ns"].as_u64().unwrap() + ph[p]["cpu_sys_ns"].as_u64().unwrap();
        // the making of the bytes alone is that much CPU, all of it the phase's
        let fill = r["result"]["fill"]["ns"].as_u64().unwrap();
        assert!(fill > 1_000_000 && cpu("big") > 5_000_000, "{tag}: {fill} ns of making: {ph}");
        if tag == "alone" {
            assert!(cpu("small") < cpu("big") / 2, "{tag}: {ph}");
        }
    }
}

/// RC3 review: a run whose one namespace is at the root and whose other is in a directory of it
/// was refused of an empty root, and with `--clean-namespaces` ended on the manifest of the one
/// whose directory it had removed. Both roots get their manifests.
#[test]
fn a_run_with_a_namespace_root_below_anothers_starts_and_ends() {
    let t = crate::common::tmpdir("callouts", "nested");
    let d = json!({"ast": "0.36", "name": "n", "namespaces": {
        "w": {"pattern": "f.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 3},
        "dirs": {"pattern": "d/x{k}", "fields": {"k": "int"}, "size": 0, "seed": 4}},
        "actors": {"gpu": {"body": [{"stat": {"file": {"object": {"namespace": "dirs", "fields": {"k": 0}}}, "expect": ["ENOENT"]}}]}}});
    let ast = write(&t, &d);
    for (tag, more) in [("plain", &[][..]), ("clean", &["--clean-namespaces"][..])] {
        let root = t.join(tag);
        std::fs::create_dir_all(&root).unwrap();
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        assert!(o.status.success(), "{tag}: {}", out(&o));
        assert!(root.join(".aeiou-namespace.json").exists() && root.join("d/.aeiou-namespace.json").exists(), "{tag}");
    }
}

/// RC4 review: a namespace whose root is `--root` itself, as IO500's is, took whatever lay there
/// for its leftovers: `--clean-namespaces`, which the refusal told a person to pass, deleted other
/// workloads' datasets and a person's own files. Neither is deleted now, at any depth, and a run
/// that is refused deletes nothing; what a run wrote, one that died included, still is.
#[test]
fn clean_namespaces_deletes_only_what_runs_wrote() {
    let t = crate::common::tmpdir("callouts", "clean");
    let ast = write(&t, &doc(&[]));
    let root = t.join("root");
    let put = |f: &str, text: &str| {
        std::fs::create_dir_all(root.join(f).parent().unwrap()).unwrap();
        std::fs::write(root.join(f), text).unwrap();
    };
    let run = |more: &[&str]| {
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        (o.status.success(), out(&o))
    };
    let clean = &["--clean-namespaces"][..];
    // a person's files: the flag is not offered as the way out, and does not delete them
    put("notes/f", "mine");
    for more in [&[][..], clean] {
        let (ok, text) = run(more);
        assert!(!ok && text.contains("is not empty (1 entries, e.g. ") && text.contains("nothing there says that a run of aeiou wrote it") && text.contains("a directory of its own (--root"), "{text}");
        assert_eq!(std::fs::read_to_string(root.join("notes/f")).unwrap(), "mine");
    }
    std::fs::remove_dir_all(root.join("notes")).unwrap();
    // a run's: refused, and emptied, by the directory's name
    let (ok, text) = run(&[]);
    assert!(ok, "{text}");
    assert!(root.join(".aeiou-namespace.json").exists() && !root.join(".aeiou-namespace.started").exists());
    let (ok, text) = run(&[]);
    assert!(!ok && text.contains("(2 entries") && text.contains("or pass --clean-namespaces to delete all of it"), "{text}");
    put("f.77", "stale");
    let (ok, text) = run(clean);
    assert!(ok && text.contains(&format!("namespace root {} emptied", root.join("").display())) && !root.join("f.77").exists(), "{text}");
    // another workload's dataset or state below it, however deep, whole or part made
    for m in [".aeiou-dataset.json", ".aeiou-state.json", ".aeiou-state.dirty"] {
        put(&format!("a/b/c/{m}"), "{}");
        for more in [&[][..], clean] {
            let (ok, text) = run(more);
            assert!(!ok && text.contains("that is not this workload's (") && text.contains(&format!("a/b/c/{m})")) && text.contains("a directory of its own (--root"), "{text}");
            assert!(root.join("a/b/c").join(m).exists() && root.join("f.0").exists() && root.join(".aeiou-namespace.json").exists());
        }
        std::fs::remove_file(root.join("a/b/c").join(m)).unwrap();
    }
    // a link is deleted, and what it leads to is not looked at
    let away = t.join("away");
    std::fs::create_dir_all(&away).unwrap();
    std::fs::write(away.join(".aeiou-dataset.json"), "{}").unwrap();
    std::os::unix::fs::symlink(&away, root.join("link")).unwrap();
    let (ok, text) = run(clean);
    assert!(ok && away.join(".aeiou-dataset.json").exists() && !root.join("link").exists(), "{text}");
}

/// A `--clean-namespaces` that does not get to its end leaves what the next one empties: the
/// manifest, which says the files are a run's, was among the first of them deleted (RC4).
#[test]
fn a_clean_that_fails_part_way_is_done_by_the_next() {
    use std::os::unix::fs::PermissionsExt;
    // SAFETY: no arguments, no side effects
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("a directory's mode does not bind root: nothing to fail");
        return;
    }
    let t = crate::common::tmpdir("callouts", "half_clean");
    let ast = write(&t, &doc(&[]));
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let run = |more: &[&str]| {
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        (o.status.success(), out(&o))
    };
    let (ok, text) = run(&[]);
    assert!(ok, "{text}");
    // directories that cannot be emptied, some of them listed after the manifest
    let mode = |m: u32| (0..16).for_each(|i| std::fs::set_permissions(root.join(format!("d{i}")), PermissionsExt::from_mode(m)).unwrap());
    (0..16).for_each(|i| {
        std::fs::create_dir(root.join(format!("d{i}"))).unwrap();
        std::fs::write(root.join(format!("d{i}/f")), "x").unwrap();
    });
    mode(0o555);
    // as a clean stopped once it had deleted the manifest leaves it, whichever came first
    for pass in 0..2 {
        let (ok, text) = run(&["--clean-namespaces"]);
        assert!(!ok && text.contains("--clean-namespaces: removing") && !text.contains("nothing there says"), "{pass}: {text}");
        let _ = std::fs::remove_file(root.join(".aeiou-namespace.json"));
    }
    mode(0o755);
    let (ok, text) = run(&["--clean-namespaces"]);
    assert!(ok && !root.join("d0").exists() && !root.join(".aeiou-namespace.started").exists(), "{text}");
}

/// A run that dies leaves the sign that its files are a run's, so `--clean-namespaces` empties
/// them; one refused before its gate leaves none, and the sign alone is an empty root.
#[test]
fn a_run_that_dies_leaves_its_roots_to_be_emptied() {
    let t = crate::common::tmpdir("callouts", "died");
    let mut d = doc(&[]);
    d["actors"]["gpu"]["body"].as_array_mut().unwrap().push(json!({"stat": {"file": {"object": {"namespace": "w", "fields": {"k": 9}}}}}));
    let ast = write(&t, &d);
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let run = |more: &[&str]| {
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        (o.status.success(), out(&o))
    };
    let sign = root.join(".aeiou-namespace.started");
    let (ok, text) = run(&["--results", root.join("r").to_str().unwrap()]);
    assert!(!ok && !sign.exists(), "refused before the gate: {text}");
    // (the run's directory, refused for being in the root, is left there)
    for e in std::fs::read_dir(&root).unwrap() {
        std::fs::remove_dir_all(e.unwrap().path()).unwrap();
    }
    for pass in 0..2 {
        let (ok, text) = run(&["--clean-namespaces"]);
        assert!(!ok && text.contains("f.9") && !text.contains("is not empty"), "{pass}: {text}");
        assert!(sign.exists() && !root.join(".aeiou-namespace.json").exists() && root.join("f.0").exists(), "{pass}");
    }
    std::fs::remove_file(root.join("f.0")).unwrap();
    let (_, text) = run(&[]);
    assert!(text.contains("f.9") && !text.contains("is not empty"), "{text}");
}

/// A run held at its hook, its ops issued, until `end`.
struct HeldRun {
    kid: std::process::Child,
    go: PathBuf,
}

impl HeldRun {
    fn begin(ast: &Path, root: &Path, go: PathBuf) -> HeldRun {
        let at = go.with_extension("at");
        let hook = format!("sync=touch {}; while [ ! -e {} ]; do sleep 0.01; done", at.display(), go.display());
        let kid = aeiou().arg("run").arg(ast).args(["--replicas", "1", "--no-drop-caches", "--hook", &hook, "--root"]).arg(root).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        let t = std::time::Instant::now();
        while !at.exists() {
            assert!(t.elapsed() < std::time::Duration::from_secs(60), "the run never came to its hook");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        HeldRun { kid, go }
    }

    fn end(self) -> (bool, String) {
        std::fs::write(&self.go, "").unwrap();
        let o = self.kid.wait_with_output().unwrap();
        (o.status.success(), out(&o))
    }
}

/// While a run is at work on a namespace's root another is refused, `--clean-namespaces` or not,
/// told whose the root is, and changes nothing (RC5 review: both ran and both passed over one root,
/// and the flag emptied it under the first). One whose mark was taken over by hand all the same is
/// invalid and writes no manifest over what is there.
#[test]
fn a_root_a_run_is_at_work_on_is_no_other_run_s() {
    let t = crate::common::tmpdir("callouts", "live");
    let ast = write(&t, &doc(&[("sync", "run")]));
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let sign = root.join(".aeiou-namespace.started");
    let other = |more: &[&str]| {
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        (o.status.success(), out(&o))
    };
    let run = HeldRun::begin(&ast, &root, t.join("go1"));
    let mark = std::fs::read(&sign).unwrap();
    for more in [&[][..], &["--clean-namespaces"]] {
        let (ok, text) = other(more);
        assert!(!ok && text.contains("in use by `aeiou run` on ") && text.contains(&format!("pid {}, begun ", run.kid.id())) && !text.contains("clean-namespaces to delete"), "{text}");
        assert!(root.join("f.0").exists() && std::fs::read(&sign).unwrap() == mark);
    }
    let (ok, text) = run.end();
    assert!(ok && text.contains("namespace manifest ") && !sign.exists(), "{text}");
    // a run elsewhere may be dead, which this host cannot see: the one command that says so
    let mut o = aeiou::claim::owner("x", "aeiou run");
    (o["host"], o["boot_id"], o["machine_id"]) = (json!("far"), json!("b"), json!("m"));
    std::fs::write(&sign, json!({"owner": o}).to_string()).unwrap();
    let (ok, text) = other(&["--clean-namespaces"]);
    let command = format!("truncate -s 0 '{}'", sign.display());
    assert!(!ok && text.contains("on far, pid ") && text.contains(&command) && root.join("f.0").exists(), "{text}");
    assert!(Command::new("sh").args(["-c", &command]).status().unwrap().success());
    let (ok, text) = other(&["--clean-namespaces"]);
    assert!(ok && !sign.exists(), "{text}");
    // the mark of a live run taken over by hand
    std::fs::remove_file(root.join("f.0")).unwrap();
    std::fs::remove_file(root.join(".aeiou-namespace.json")).unwrap();
    let run = HeldRun::begin(&ast, &root, t.join("go2"));
    std::fs::write(&sign, "").unwrap();
    let (ok, text) = run.end();
    assert!(!ok && text.contains("was taken over while it was at work") && !root.join(".aeiou-namespace.json").exists(), "{text}");
}

/// An input root with a mark at it is refused, whatever its manifest says: the run that was emptying
/// it was killed on the way (RC5 review: the old manifest stood over what was left, and the reader
/// passed the gate and died of a missing file), is at work, or did not come to its end. And a clean
/// deletes the manifests before anything they speak of.
#[test]
fn an_input_root_with_a_mark_is_not_whole() {
    use std::os::unix::fs::PermissionsExt;
    let t = crate::common::tmpdir("callouts", "halfgone");
    let mut d = doc(&[("sync", "run")]);
    d["namespaces"]["w"].as_object_mut().unwrap().remove("content");
    let ast = write(&t, &d);
    let dir = t.join("reader");
    std::fs::create_dir_all(&dir).unwrap();
    let mut d = doc(&[]);
    d["namespaces"]["w"]["input"] = json!(true);
    d["namespaces"]["w"].as_object_mut().unwrap().remove("content");
    let body = d.pointer_mut("/actors/gpu/body/1/phase/body").unwrap();
    body[1]["open"]["flags"] = json!(["RDONLY"]);
    let read = body[2]["loop"]["body"][0]["write"].take();
    body[2]["loop"]["body"][0] = json!({"read": read});
    let reader = write(&dir, &d);
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let go = |ast: &Path, more: &[&str]| {
        let o = aeiou().arg("run").arg(ast).args(["--replicas", "1", "--no-drop-caches", "--root"]).arg(&root).args(more).output().unwrap();
        (o.status.success(), out(&o))
    };
    let (sign, manifest) = (root.join(".aeiou-namespace.started"), root.join(".aeiou-namespace.json"));
    assert!(go(&ast, &[]).0);
    let (ok, text) = go(&reader, &[]);
    assert!(ok, "{text}");
    // killed as it emptied the root
    std::fs::write(&sign, "ior_toy").unwrap();
    let (ok, text) = go(&reader, &[]);
    assert!(!ok && text.contains("did not come to its end") && text.contains("--clean-namespaces"), "{text}");
    // a mark that could not be removed from beside its manifest says that it is done
    std::fs::write(&sign, r#"{"complete": true}"#).unwrap();
    assert!(go(&reader, &[]).0);
    std::fs::write(&sign, "").unwrap();
    // SAFETY: no arguments, no side effects
    if unsafe { libc::geteuid() } != 0 {
        // whatever the order of the listing: directories that cannot be emptied, all about it
        let mode = |m: u32| (0..16).for_each(|i| std::fs::set_permissions(root.join(format!("d{i}")), PermissionsExt::from_mode(m)).unwrap());
        for i in 0..16 {
            std::fs::create_dir_all(root.join(format!("d{i}"))).unwrap();
            std::fs::write(root.join(format!("d{i}/x")), "").unwrap();
        }
        mode(0o555);
        let (ok, text) = go(&ast, &["--clean-namespaces"]);
        let left = manifest.exists();
        mode(0o755);
        assert!(!ok && !left && sign.exists(), "{text}");
    }
    assert!(go(&ast, &["--clean-namespaces"]).0);
    let run = HeldRun::begin(&ast, &{ std::fs::remove_dir_all(&root).unwrap(); std::fs::create_dir_all(&root).unwrap(); root.clone() }, t.join("go"));
    let (ok, text) = go(&reader, &[]);
    assert!(!ok && text.contains("in use by `aeiou run` on "), "{text}");
    assert!(run.end().0);
    assert!(go(&reader, &[]).0);
}

/// A root above or below one a run is at work on is not that run's to lose either (RC5 review): a
/// clean of the outer took the inner's files for leftovers, and a run in a directory of the outer's
/// took the outer's mark for a dead run's sign.
#[test]
fn a_clean_leaves_a_live_run_above_or_below_alone() {
    let t = crate::common::tmpdir("callouts", "nested");
    let outer = write(&t, &doc(&[("sync", "run")]));
    let dir = t.join("inner");
    std::fs::create_dir_all(&dir).unwrap();
    let mut d = doc(&[("sync", "run")]);
    d["namespaces"]["w"]["pattern"] = json!("a/b/f.{k}");
    let inner = write(&dir, &d);
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let clean = |ast: &Path| {
        let o = aeiou().arg("run").arg(ast).args(["--replicas", "1", "--no-drop-caches", "--clean-namespaces", "--root"]).arg(&root).output().unwrap();
        (o.status.success(), out(&o))
    };
    // an earlier run of the outer's, dead: its sign is over the whole of the root
    std::fs::write(root.join(".aeiou-namespace.started"), "").unwrap();
    let run = HeldRun::begin(&inner, &root, t.join("go1"));
    let (ok, text) = clean(&outer);
    assert!(!ok && text.contains("a/b below its root is in use by `aeiou run` on ") && root.join("a/b/f.0").exists(), "{text}");
    let (ok, text) = run.end();
    assert!(ok, "{text}");
    let (ok, text) = clean(&outer);
    assert!(ok && !root.join("a").exists(), "{text}");
    std::fs::remove_file(root.join("f.0")).unwrap();
    std::fs::remove_file(root.join(".aeiou-namespace.json")).unwrap();
    let run = HeldRun::begin(&outer, &root, t.join("go2"));
    std::fs::create_dir_all(root.join("a/b")).unwrap();
    std::fs::write(root.join("a/b/f.0"), "the outer's").unwrap();
    let (ok, text) = clean(&inner);
    assert!(!ok && text.contains("which holds its root, is in use by `aeiou run` on ") && root.join("a/b/f.0").exists(), "{text}");
    let (ok, text) = run.end();
    assert!(ok, "{text}");
}

/// RC3 review: `--write-compress` was refused of an abstract whose every namespace declares its
/// content, and taken in silence, as another workload, of one whose other namespace is written
/// no file, as one of directories (IO500's mdtest). What counts is what a `write` names: refused where every
/// one is declared content, from the command line and from a lock; taken where one is not.
#[test]
fn a_ratio_that_changes_no_byte_is_refused_wherever_the_namespaces_hold_none() {
    let t = crate::common::tmpdir("callouts", "ratio");
    let root = t.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let mut d = doc(&[]);
    d["namespaces"]["w"]["pattern"] = json!("w/f.{k}");
    d["namespaces"]["dirs"] = json!({"pattern": "d/x{k}", "fields": {"k": "int"}, "size": 0, "seed": 4});
    d["actors"]["gpu"]["body"].as_array_mut().unwrap().insert(0, json!({"stat": {"file": {"object": {"namespace": "dirs", "fields": {"k": 0}}}, "expect": ["ENOENT"]}}));
    let run = |d: &Value, args: &[&str], env: &[(&str, &str)]| {
        let ast = write(&t, d);
        let o = aeiou().arg("run").arg(&ast).args(["--replicas", "1", "--clean-namespaces", "--no-drop-caches", "--root"]).arg(&root).args(args).envs(env.iter().copied()).output().unwrap();
        (o.status.code(), out(&o))
    };
    let (code, text) = run(&d, &["--write-compress", "2"], &[]);
    assert!(code == Some(2) && text.contains("--write-compress 2: every namespace this abstract writes declares its content"), "{text}");
    let (code, text) = run(&d, &[], &[("AEIOU_WRITE_COMPRESS", "2")]);
    assert!(code == Some(0) && text.contains("--write-compress from env AEIOU_WRITE_COMPRESS is not used"), "{text}");
    // a handle chosen by a `cond`, one arm of it of made-up bytes: the ratio is that arm's
    d["namespaces"]["plain"] = json!({"pattern": "plain/p.{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 5});
    let f = &mut d["actors"]["gpu"]["body"][2]["phase"]["body"][0]["let"]["value"];
    *f = json!({"cond": {"if": {"lt": [{"actor": "id"}, 1]}, "then": {"object": {"namespace": "plain", "fields": {"k": {"actor": "id"}}}}, "else": f.clone()}});
    let (code, text) = run(&d, &["--write-compress", "2"], &[]);
    assert_eq!(code, Some(0), "{text}");
}

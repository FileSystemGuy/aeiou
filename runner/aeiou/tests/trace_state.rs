//! What `aeiou-trace` keeps between a trace's calls (the release-candidate review of 2026-12-29):
//! an open's position and a file's size follow the file whatever its name does (a rename, a
//! directory's rename, an exchange, an unlink, a hard link), appends go to its end by every
//! interface, a failed open says nothing of what was there, and a clock time past midnight is
//! the next day's; and the object-log records that stopped a whole log. Each through the
//! command line, over a trace written here.
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{json, Value};

fn tool(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_aeiou-trace")).args(args).output().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The header and the lines `export` makes of `input` under `root`, checked to agree with
/// `metrics` of the same input on every total.
fn exported(tag: &str, root: &str, input: &str) -> (Value, Vec<Value>) {
    let d = crate::common::tmpdir("trace-state", tag);
    let (t, out) = (d.join("t.txt"), d.join("t.jsonl"));
    std::fs::write(&t, input).unwrap();
    let o = tool(&["export", s(&t), "--root", root, "-o", s(&out)]);
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let mut lines = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect::<Vec<Value>>();
    let total = |args: &[&str]| serde_json::from_slice::<Value>(&tool(args).stdout).unwrap()["total"].clone();
    let (a, b) = (total(&["metrics", s(&t), "--root", root]), total(&["metrics", s(&out)]));
    for k in ["bytes_read", "bytes_written", "reuse_extents", "popularity_objects", "run_length"] {
        // runs are in the order of completion in the metrics, of submission in the export
        if k == "run_length" && ["libaio", "io_uring"].contains(&tag) {
            continue;
        }
        assert_eq!(a[k], b[k], "{tag}: {k} of the trace and of its export");
    }
    let header = lines.remove(0);
    (header, lines)
}

/// An strace of `calls`, each `[TID ]CALL`, a tenth of a millisecond apart.
fn strace(calls: &[&str]) -> String {
    calls.iter().enumerate().map(|(i, c)| {
        let (tid, call) = c.split_once(' ').filter(|(t, _)| t.parse::<u32>().is_ok()).unwrap_or(("1", c));
        let took = if call.ends_with("...>") || call.starts_with("aeiou_") { "" } else { " <0.000010>" };
        format!("{tid} 1700000000.{:06} {call}{took}\n", (i + 1) * 100)
    }).collect()
}

/// Each read and write in the file's order: its op and offset, a sequential one's worked out as
/// the runner's descriptor would.
fn places(lines: &[Value]) -> Vec<(String, i64)> {
    let mut pos = std::collections::HashMap::new();
    let mut out = Vec::new();
    for e in lines {
        let fd = e["fd"].as_u64().unwrap_or(0);
        match e["op"].as_str().unwrap() {
            "open" => drop(pos.insert(fd, 0)),
            "submit" => out.extend(e["ops"].as_array().unwrap().iter().map(|m| (m["op"].as_str().unwrap().to_string(), m["offset"].as_i64().unwrap()))),
            op @ ("read" | "write") => {
                let at = e["offset"].as_i64().unwrap_or_else(|| {
                    let p = pos.get_mut(&fd).unwrap();
                    *p += e["ret"].as_i64().unwrap_or(0);
                    *p - e["ret"].as_i64().unwrap_or(0)
                });
                out.push((op.to_string(), at));
            }
            _ => {}
        }
    }
    out
}

fn writes(lines: &[Value]) -> Vec<i64> {
    places(lines).into_iter().filter(|(op, _)| op == "write").map(|(_, at)| at).collect()
}

fn no_open_missing(header: &Value) {
    assert!(header.get("missing_opens").is_none() && header["notes"].get("opens_synthesized").is_none(), "{header}");
}

#[test]
fn an_open_s_position_follows_its_file_through_a_rename() {
    let create = r#"openat(AT_FDCWD</d>, "/d/a.tmp", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/a.tmp>"#;
    let (h, l) = exported("rename", "/d", &strace(&[create, r#"write(3</d/a.tmp>, ""..., 100) = 100"#, r#"rename("/d/a.tmp", "/d/a") = 0"#, r#"write(3</d/a>, ""..., 100) = 100"#, "close(3</d/a>) = 0"]));
    no_open_missing(&h);
    assert_eq!(l.iter().map(|e| e["op"].as_str().unwrap()).collect::<Vec<_>>(), ["open", "write", "rename", "write", "close"]);
    assert_eq!(writes(&l), [0, 100]);

    // the directory above it renamed, and again; a file unlinked in it moves with it, and the
    // working directory too
    let (h, l) = exported("rename-dir", "/d", &strace(&[
        r#"chdir("/d/p") = 0"#,
        r#"openat(AT_FDCWD</d/p>, "a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/p/a>"#,
        r#"openat(AT_FDCWD</d/p>, "b", O_RDWR|O_CREAT|O_TRUNC, 0644) = 4</d/p/b>"#,
        r#"write(3</d/p/a>, ""..., 10) = 10"#,
        r#"write(4</d/p/b>, ""..., 20) = 20"#,
        r#"unlink("b") = 0"#,
        r#"rename("/d/p", "/d/q") = 0"#,
        r#"rename("a", "c") = 0"#,
        r#"rename("/d/q", "/d/r") = 0"#,
        r#"write(3</d/r/c>, ""..., 10) = 10"#,
        r#"write(4</d/r/b>(deleted), ""..., 20) = 20"#,
        "close(3</d/r/c>) = 0",
        "close(4</d/r/b>(deleted)) = 0",
    ]));
    no_open_missing(&h);
    assert_eq!(writes(&l), [0, 0, 10, 20]);
    assert_eq!(l.iter().filter(|e| e["op"] == "rename").map(|e| (e["path"].as_str().unwrap(), e["to"].as_str().unwrap())).collect::<Vec<_>>(), [("p", "q"), ("q/a", "q/c"), ("q", "r")]);

    // two names exchanged, and a file renamed over another that is open
    let (h, l) = exported("exchange", "/d", &strace(&[
        r#"openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/a>"#,
        r#"openat(AT_FDCWD</d>, "/d/b", O_RDWR|O_CREAT|O_TRUNC, 0644) = 4</d/b>"#,
        r#"write(3</d/a>, ""..., 10) = 10"#,
        r#"write(4</d/b>, ""..., 20) = 20"#,
        r#"renameat2(AT_FDCWD</d>, "a", AT_FDCWD</d>, "b", RENAME_EXCHANGE) = 0"#,
        r#"write(3</d/b>, ""..., 10) = 10"#,
        r#"write(4</d/a>, ""..., 20) = 20"#,
        r#"rename("/d/a", "/d/b") = 0"#,
        r#"write(3</d/b>(deleted), ""..., 10) = 10"#,
        r#"write(4</d/b>, ""..., 20) = 20"#,
    ]));
    no_open_missing(&h);
    assert_eq!(writes(&l), [0, 0, 10, 20, 20, 40]);
}

#[test]
fn a_rename_beside_other_threads_calls_loses_no_position() {
    let share = "clone3({flags=CLONE_VM|CLONE_FILES, exit_signal=0}, 88) = 2";
    let (h, l) = exported("in-flight", "/d", &strace(&[
        share,
        r#"openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/a>"#,
        r#"write(3</d/a>, ""..., 10) = 10"#,
        // begun before the rename, returned after it
        r#"write(3</d/a>, ""..., 20 <unfinished ...>"#,
        r#"2 rename("/d/a", "/d/b") = 0"#,
        "<... write resumed>) = 20",
        // the rename done in the kernel, its return not yet shown
        r#"2 rename("/d/b", "/d/c" <unfinished ...>"#,
        r#"write(3</d/c>, ""..., 30) = 30"#,
        "2 <... rename resumed>) = 0",
        r#"write(3</d/c>, ""..., 40) = 40"#,
        r#"2 renameat2(AT_FDCWD</d>, "c", AT_FDCWD</d>, "e", RENAME_NOREPLACE <unfinished ...>"#,
        "close(3</d/e>) = 0",
        "2 <... renameat2 resumed>) = 0",
    ]));
    no_open_missing(&h);
    assert_eq!(writes(&l), [0, 10, 30, 60]);
}

#[test]
fn a_file_renamed_into_the_root_while_open_is_replayed_where_it_was_written() {
    // opened outside the root: its open is not exported, so one is synthesized, and the write
    // after the rename keeps its place
    let (h, l) = exported("staged", "/d", &strace(&[
        r#"openat(AT_FDCWD</d>, "/tmp/a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</tmp/a>"#,
        r#"write(3</tmp/a>, ""..., 100) = 100"#,
        r#"rename("/tmp/a", "/d/a") = 0"#,
        r#"write(3</d/a>, ""..., 100) = 100"#,
        "close(3</d/a>) = 0",
    ]));
    assert_eq!(h["missing_opens"][0]["path"], "a", "{h}");
    assert_eq!(writes(&l), [100]);
    // on NFS an unlink of an open file is the client's rename to a name of its own
    let (h, l) = exported("nfs", "/d", &strace(&[
        r#"openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/a>"#,
        r#"write(3</d/a>, ""..., 100) = 100"#,
        r#"unlink("/d/a") = 0"#,
        r#"write(3</d/.nfs00000000000a1b2c00000001>, ""..., 100) = 100"#,
        "close(3</d/.nfs00000000000a1b2c00000001>) = 0",
    ]));
    no_open_missing(&h);
    assert_eq!(writes(&l), [0, 100]);
}

const LOG: &str = r#"openat(AT_FDCWD</d>, "/d/log", O_WRONLY|O_CREAT|O_TRUNC|O_APPEND, 0644)"#;

#[test]
fn an_append_goes_to_its_file_s_end_whatever_its_name_has_become() {
    // a log rotated by unlink: the old file's end and the new one's
    let (_, l) = exported("rotated", "/d", &strace(&[
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        r#"unlink("/d/log") = 0"#,
        &format!("{LOG} = 4</d/log>"),
        r#"write(3</d/log>(deleted), ""..., 50) = 50"#,
        r#"write(4</d/log>, ""..., 50) = 50"#,
        r#"write(3</d/log>(deleted), ""..., 50) = 50"#,
    ]));
    assert_eq!(writes(&l), [0, 100, 0, 150]);

    // rotated by rename, over an older one still open, and the new one made as before
    let (_, l) = exported("rotated-rename", "/d", &strace(&[
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        r#"rename("/d/log", "/d/log.1") = 0"#,
        &format!("{LOG} = 4</d/log>"),
        r#"write(4</d/log>, ""..., 7) = 7"#,
        r#"write(3</d/log.1>, ""..., 50) = 50"#,
        r#"rename("/d/log", "/d/log.1") = 0"#,
        r#"write(3</d/log.1>(deleted), ""..., 50) = 50"#,
        r#"write(4</d/log.1>, ""..., 50) = 50"#,
        // appended through another open by its new name
        r#"openat(AT_FDCWD</d>, "/d/log.1", O_WRONLY|O_APPEND) = 5</d/log.1>"#,
        r#"write(5</d/log.1>, ""..., 5) = 5"#,
        r#"write(4</d/log.1>, ""..., 5) = 5"#,
    ]));
    assert_eq!(writes(&l), [0, 0, 100, 150, 7, 57, 62]);

    // one file under two names; a rename of one over the other does nothing
    let (h, l) = exported("hard-link", "/d", &strace(&[
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        r#"link("/d/log", "/d/l2") = 0"#,
        r#"linkat(AT_FDCWD</d>, "l2", AT_FDCWD</d>, "l3", 0) = 0"#,
        r#"rename("/d/log", "/d/l2") = 0"#,
        r#"unlink("/d/log") = 0"#,
        r#"openat(AT_FDCWD</d>, "/d/l3", O_WRONLY|O_APPEND) = 4</d/l3>"#,
        r#"write(4</d/l3>, ""..., 10) = 10"#,
        r#"write(3</d/log>(deleted), ""..., 10) = 10"#,
        r#"truncate("/d/l2", 5) = 0"#,
        r#"write(3</d/log>(deleted), ""..., 10) = 10"#,
    ]));
    assert!(h["notes"].get("append_to_unknown_size").is_none(), "{h}");
    assert_eq!(writes(&l), [0, 100, 110, 5]);
}

#[test]
fn an_append_by_io_submit_io_uring_or_posix_aio_goes_to_the_end() {
    let cb = |n: u32, rw: &str, len: u32| format!("{{aio_data=0x{n}, {rw}aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</d/log>, aio_buf=\"\"..., aio_nbytes={len}, aio_offset=0}}");
    let (_, l) = exported("libaio", "/d", &strace(&[
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        &format!("io_submit(0x7f, 2, [{}, {}]) = 2", cb(1, "", 10), cb(2, "", 20)),
        // collected the other way round, the second short
        "io_getevents(0x7f, 2, 2, [{data=0x2, obj=0x5, res=15, res2=0}, {data=0x1, obj=0x6, res=10, res2=0}], NULL) = 2",
        r#"write(3</d/log>, ""..., 1) = 1"#,
    ]));
    assert_eq!(writes(&l), [0, 100, 110, 125]);
    let (_, l) = exported("libaio-rwf", "/d", &strace(&[
        r#"openat(AT_FDCWD</d>, "/d/log", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/log>"#,
        r#"write(3</d/log>, ""..., 100) = 100"#,
        &format!("io_submit(0x7f, 2, [{}, {}]) = 2", cb(1, "aio_rw_flags=RWF_DSYNC|RWF_APPEND, ", 10), cb(2, "", 20)),
        "io_getevents(0x7f, 2, 2, [{data=0x1, obj=0x5, res=10, res2=0}, {data=0x2, obj=0x6, res=20, res2=0}], NULL) = 2",
    ]));
    assert_eq!(writes(&l), [0, 100, 0]);

    let sqe = |id: u32, off: i64, more: &str| format!("aeiou_uring_sqe(ring=5, id={id}, op=IORING_OP_WRITE, fd=3</d/log>, off={off}, len=10{more}, user_data=0x0) = 0");
    let cqe = |id: u32| format!("aeiou_uring_cqe(ring=5, id={id}, user_data=0x0, flags=0) = 10");
    let (_, l) = exported("io_uring", "/d", &strace(&[
        "0 --- aeiou: trace format 1, records aeiou_uring_sqe aeiou_uring_cqe ---",
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        &sqe(1, 0, ""),
        &sqe(2, 7, ""),
        "io_uring_enter(5, 2, 2, IORING_ENTER_GETEVENTS, NULL, 8) = 2",
        &cqe(2),
        &cqe(1),
        // at the file's position: the end too
        &sqe(3, -1, ""),
        "io_uring_enter(5, 1, 1, IORING_ENTER_GETEVENTS, NULL, 8) = 1",
        &cqe(3),
        r#"write(3</d/log>, ""..., 1) = 1"#,
    ]));
    assert_eq!(writes(&l), [0, 100, 110, 120, 130]);

    let (_, l) = exported("posix-aio", "/d", &strace(&[
        "0 --- aeiou: trace format 1, records aeiou_aio_write aeiou_aio_serve aeiou_aio_return ---",
        "clone3({flags=CLONE_VM|CLONE_FILES, exit_signal=0}, 88) = 2",
        &format!("{LOG} = 3</d/log>"),
        r#"write(3</d/log>, ""..., 100) = 100"#,
        "aeiou_aio_write(id=1, aiocb=0xa100, fd=3</d/log>, off=9999, len=10, notify=SIGEV_NONE) = 0",
        "2 aeiou_aio_serve(id=1) = 0",
        "2 pwrite64(3</d/log>, 0x1, 10, 9999) = 10",
        "aeiou_aio_return(id=1) = 10",
    ]));
    assert_eq!(writes(&l), [0, 100]);
}

#[test]
fn the_creates_are_the_paths_not_seen_to_exist_before() {
    let creates = |tag: &str, calls: &[&str]| exported(tag, "/d", &strace(calls)).0["creates"].clone();
    let make = r#"openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT, 0644) = 3</d/a>"#;
    for (tag, failed) in [
        ("enoent", r#"openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = -1 ENOENT (No such file or directory)"#),
        ("emfile", r#"openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT, 0644) = -1 EMFILE (Too many open files)"#),
        ("stat", r#"access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#),
    ] {
        assert_eq!(creates(tag, &[failed, make]), json!(["a"]), "{tag}");
    }
    for (tag, there) in [
        ("opened", r#"openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 4</d/a>"#),
        ("eexist", r#"openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)"#),
        ("accessed", r#"access("/d/a", F_OK) = 0"#),
        ("unlinked", r#"unlink("/d/a") = 0"#),
        ("truncated", r#"truncate("/d/a", 0) = 0"#),
    ] {
        assert_eq!(creates(tag, &[there, make]), json!([]), "{tag}");
    }
    // `b` is what was `a` before the trace (2026-12-31), needed absent and never removed
    let (h, _) = exported("renamed", "/d", &strace(&[r#"rename("/d/a", "/d/b") = 0"#, make]));
    assert_eq!((&h["creates"], &h["moved_to"]), (&json!([]), &json!(["b"])));
}

/// A file an open would have made or found (`O_CREAT`, no `O_EXCL` or `O_TRUNC`) was there before
/// where the open that is taken to have made it then finds bytes in it no call had put there; one
/// opened to append with nothing to tell by is said to be in doubt (RC8: a person's log was listed
/// under `creates`, and `--clean-namespaces` deleted it).
#[test]
fn a_file_appended_to_is_the_traces_only_where_it_shows_so() {
    let app = r#"1 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/a>"#;
    let app2 = r#"2 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/a>"#;
    let rdwr = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0644) = 3</d/a>"#;
    let write = r#"1 write(3</d/a>, ""..., 10) = 10"#;
    let end = |n: i64| format!("1 lseek(3</d/a>, 0, SEEK_END) = {n}");
    let creat = r#"1 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_CLOEXEC, 0600) = 3</d/a>"#;
    let creat2 = r#"2 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_CLOEXEC, 0600) = 3</d/a>"#;
    let (creat2n, write2) = (creat2.replacen('2', "20000001", 1), write.replacen('1', "2", 1));
    let (e0, e10, e13) = (end(0), end(10), end(3893));
    let clone = "1 clone(child_stack=0x7f0000000000, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) = 2";
    let (a, none) = (json!(["a"]), json!([]));
    for (tag, calls, creates, doubt) in [
        ("python's log there before", vec![app, &e13, write], &none, &none),
        // empty when it was opened: nothing of a person's is lost with it
        ("python's log made", vec![app, &e0, write, &e10], &a, &none),
        ("a log of no bytes when opened", vec![app, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0644, st_size=0, ...}) = 0"#, write], &a, &none),
        ("the same by statx", vec![app, r#"1 statx(3</d/a>, "", AT_STATX_SYNC_AS_STAT|AT_EMPTY_PATH, STATX_ALL, {stx_mask=STATX_ALL, stx_mode=S_IFREG|0644, stx_size=0, ...}) = 0"#, write], &a, &none),
        ("bytes by its fstat", vec![app, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0644, st_size=3893, ...}) = 0"#, write], &none, &none),
        // whatever the open's flags, and whichever open of the trace shows them before any changed it
        ("a private file there before", vec![creat, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=288, ...}) = 0"#, write], &none, &none),
        ("the same of two processes", vec![creat, creat2, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=288, ...}) = 0"#, write, &write2, "2 close(3</d/a>) = 0"], &none, &none),
        ("read by another open", vec![creat, r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 4</d/a>"#, r#"1 read(4</d/a>, ""..., 100) = 100"#, write], &none, &none),
        ("the same, a thread waiting", vec![clone, "2 futex(0x7f0000000000, FUTEX_WAIT_PRIVATE, 0, NULL <unfinished ...>", creat, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=288, ...}) = 0"#, write, "2 <... futex resumed>) = 0"], &none, &none),
        ("the same, another lane looking", vec![clone, creat, "2 fstat(3</d/a>,  <unfinished ...>", r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=288, ...}) = 0"#, "2 <... fstat resumed>{st_mode=S_IFREG|0600, st_size=288, ...}) = 0", write], &none, &none),
        // several of the trace's make a file together: the bytes are another's write, done or in flight
        ("made by two processes", vec![creat, creat2, &write2, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=10, ...}) = 0"#, write], &a, &none),
        ("the other write in flight", vec![creat, creat2, r#"2 write(3</d/a>, ""..., 10 <unfinished ...>"#, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=10, ...}) = 0"#, "2 <... write resumed>) = 10", write], &a, &none),
        ("the other grows it", vec![creat, creat2, "2 ftruncate(3</d/a>, 4096) = 0", r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=4096, ...}) = 0"#, write], &a, &none),
        ("the other submits a write", vec![creat, creat2, "2 io_setup(8, [0x7f0000000000]) = 0", r#"2 io_submit(0x7f0000000000, 1, [{aio_data=0, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</d/a>, aio_buf=""..., aio_nbytes=10, aio_offset=0}]) = 1"#, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=10, ...}) = 0"#, write], &a, &none),
        ("the other copies into it", vec![creat, creat2, "2 sendfile(3</d/a>, 5</x/b>, NULL, 10) = 10", r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=10, ...}) = 0"#, write], &a, &none),
        ("a writer killed in its write", vec![creat, r#"1 write(3</d/a>, ""..., 1000000) = ?"#, creat2, r#"2 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=4096, ...}) = 0"#, &write2], &a, &none),
        ("a ring grows it", vec![creat, "1 io_uring_setup(64, 0x7ffe) = 5", "1 aeiou_uring_sqe(ring=5, id=1, op=IORING_OP_FALLOCATE, fd=3</d/a>, off=0, len=0, user_data=0x0) = 0", "1 aeiou_uring_cqe(ring=5, id=1, user_data=0x0, flags=0) = 0", r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=4096, ...}) = 0"#, write], &a, &none),
        ("made by two nodes", vec![creat, "1 close(5</d/b>) = 0", &creat2n, r#"20000001 fstat(3</d/a>, {st_mode=S_IFREG|0600, st_size=10, ...}) = 0"#, write], &a, &none),
        ("emptied by the trace", vec![app, "1 ftruncate(3</d/a>, 0) = 0", &e0, write], &none, &a),
        ("being emptied by the trace", vec![clone, app, "2 ftruncate(3</d/a>, 0 <unfinished ...>", &e0, "2 <... ftruncate resumed>) = 0", write], &none, &a),
        ("empty, then appended to again", vec![rdwr, &e0, "1 close(3</d/a>) = 0", app, write], &a, &none),
        ("looked for and not there", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, app, write], &a, &none),
        ("read and not there", vec![r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = -1 ENOENT (No such file or directory)"#, app, write], &a, &none),
        // absent is the file's own path by its own name, in a trace of one node that shows all: else doubt
        ("no name, where it was the directory", vec![r#"1 newfstatat(AT_FDCWD</d/a>, "", 0x7ffc00000000, 0) = -1 ENOENT (No such file or directory)"#, app, write], &none, &a),
        ("through a directory not there", vec![r#"1 openat(AT_FDCWD</d>, "nodir/../a", O_RDONLY) = -1 ENOENT (No such file or directory)"#, app, write], &none, &a),
        ("below a descriptor", vec![r#"1 faccessat(7</d>, "a", F_OK) = -1 ENOENT (No such file or directory)"#, app, write], &none, &a),
        ("not there, and bytes in it when opened", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, app, r#"1 fstat(3</d/a>, {st_mode=S_IFREG|0644, st_size=3492, ...}) = 0"#, write], &none, &none),
        ("not there on another node", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, "1 close(5</d/b>) = 0", r#"20000001 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/a>"#], &none, &a),
        ("not there, and events lost", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, "--- aeiou: 3 event(s) lost", app, write], &none, &a),
        ("not there, and a mount since", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, r#"1 mount("/x", "/d", NULL, MS_BIND, NULL) = 0"#, app, write], &none, &a),
        ("not there, and a rename not shown done", vec![clone, r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, r#"2 rename("/x/a", "/d/a" <unfinished ...>"#, app, "2 <... rename resumed>) = 0"], &none, &a),
        ("opened with no path told", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, r#"1 openat(AT_FDCWD, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3"#], &none, &a),
        ("a size not asked for", vec![app, r#"1 statx(3</d/a>, "", AT_EMPTY_PATH, STATX_TYPE, {stx_mask=STATX_TYPE|STATX_MODE, stx_mode=S_IFREG|0644, stx_size=0, ...}) = 0"#, write], &none, &a),
        ("not there, and a rename left out since", vec![r#"1 access("/d/a", F_OK) = -1 ENOENT (No such file or directory)"#, r#"1 renameat2(AT_FDCWD</d>, "/d/b", AT_FDCWD</d>, "/d/a", RENAME_EXCHANGE) = 0"#, app, write], &none, &a),
        ("a shell's >>", vec![app, write], &none, &a),
        ("exclusive", vec![r#"openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_EXCL|O_APPEND, 0644) = 3</d/a>"#, write], &a, &none),
        ("truncated", vec![r#"openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_TRUNC|O_APPEND, 0644) = 3</d/a>"#, write], &a, &none),
        ("a database there before", vec![rdwr, r#"1 pread64(3</d/a>, ""..., 100, 0) = 100"#, write], &none, &none),
        ("a database made", vec![rdwr, r#"1 pread64(3</d/a>, "", 100, 0) = 0"#, write, r#"1 pread64(3</d/a>, ""..., 100, 0) = 10"#], &a, &none),
        ("grown, then read", vec![rdwr, r#"1 ftruncate(3</d/a>, 4096) = 0"#, r#"1 read(3</d/a>, ""..., 100) = 100"#], &a, &none),
        // what another process appended is the trace's too
        ("two appending", vec![app, app2, r#"2 write(3</d/a>, ""..., 10) = 10"#, &e10], &none, &a),
        ("two appending, one seeing bytes first", vec![app, app2, &e10, r#"2 write(3</d/a>, ""..., 10) = 10"#], &none, &none),
        ("two, one of them read-write", vec![rdwr, app2, r#"2 write(3</d/a>, ""..., 10) = 10"#, &e10], &none, &a),
        // and what a thread is still writing
        ("a write not shown done", vec![clone, rdwr, r#"2 write(3</d/a>, ""..., 10 <unfinished ...>"#, &e10, "2 <... write resumed>) = 10"], &a, &none),
        ("a copy into it", vec![rdwr, r#"1 sendfile(3</d/a>, 5</x/b>, NULL, 10) = 10"#, &e10], &a, &none),
        ("a copy out of it", vec![rdwr, r#"1 sendfile(5</x/b>, 3</d/a>, NULL, 10) = 10"#], &none, &none),
        ("a write of another file's not shown done", vec![clone, rdwr, r#"2 write(4</d/b>, ""..., 10 <unfinished ...>"#, &e10, "2 <... write resumed>) = 10"], &none, &none),
        ("linked", vec![r#"link("/d/b", "/d/a") = 0"#, rdwr, &e10], &none, &a),
        ("touched and appended to", vec![rdwr, "1 close(3</d/a>) = 0", app, write], &none, &a),
        // the bytes may be what a rename left out brought there, the trace's own or a person's
        ("a rename left out", vec![r#"1 renameat2(AT_FDCWD</d>, "/d/b", AT_FDCWD</d>, "/d/a", RENAME_EXCHANGE) = 0"#, rdwr, &e10], &none, &a),
        ("events lost", vec!["--- aeiou: 3 event(s) lost", rdwr, &e10], &none, &a),
    ] {
        let t = strace(&calls).replace(" --- aeiou: 3 event(s) lost <0.000010>", " --- aeiou: 3 event(s) lost");
        let h = exported_only(tag, &t);
        assert_eq!((&h["creates"], h.get("in_doubt").unwrap_or(&none)), (creates, doubt), "{tag}: {h}");
    }
    // the doubt goes with the file: its rotated name holds what it held
    let h = exported_only("rotated", &strace(&[app, write, r#"1 rename("/d/a", "/d/a.1") = 0"#]));
    assert_eq!((&h["creates"], &h["in_doubt"]), (&none, &json!(["a", "a.1"])), "{h}");
    // in a directory the trace made, whatever is there is the trace's; `mkdir -p` of one there made none
    let log = [r#"openat(AT_FDCWD</d>, "/d/r/s/log", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/r/s/log>"#, r#"write(3</d/r/s/log>, ""..., 10) = 10"#, "close(3</d/r/s/log>) = 0"];
    let (made, sub, there) = (r#"mkdir("/d/r", 0755) = 0"#, r#"mkdir("/d/r/s", 0755) = 0"#, r#"mkdir("/d/r/s", 0755) = -1 EEXIST (File exists)"#);
    let rm = [r#"unlink("/d/r/s/log") = 0"#, r#"rmdir("/d/r/s") = 0"#];
    for (tag, calls, creates, doubt) in [
        ("made", [&[made, sub][..], &log].concat(), json!(["r", "r/s", "r/s/log"]), json!([])),
        ("there", [&[there][..], &log].concat(), json!([]), json!(["r/s/log"])),
        ("made again", [&[made, sub][..], &log, &rm, &[sub], &log].concat(), json!(["r", "r/s", "r/s/log"]), json!([])),
        ("there, emptied, and made again", [&[there][..], &rm[1..], &[sub], &log].concat(), json!(["r/s/log"]), json!([])),
        ("there, its log appended to, and made again", [&[there][..], &log, &rm, &[sub], &log].concat(), json!([]), json!(["r/s/log"])),
        ("its directory not there", [&[r#"openat(AT_FDCWD</d>, "/d/r", O_RDONLY|O_DIRECTORY) = -1 ENOENT (No such file or directory)"#][..], &log].concat(), json!([]), json!(["r/s/log"])),
        // Python's `stat("")`, by what numpy and torch import
        ("no name, in its directory", [&[r#"chdir("/d/r/s") = 0"#, r#"stat("", 0x7ffc00000000) = -1 ENOENT (No such file or directory)"#][..], &log].concat(), json!([]), json!(["r/s/log"])),
        ("made, and events lost", [&[made, sub, "--- aeiou: 3 event(s) lost"][..], &log].concat(), json!(["r", "r/s"]), json!(["r/s/log"])),
        ("made, and bytes in its log", [&[made, sub, log[0], r#"fstat(3</d/r/s/log>, {st_mode=S_IFREG|0644, st_size=3492, ...}) = 0"#][..], &log[1..]].concat(), json!(["r", "r/s"]), json!([])),
    ] {
        let h = exported_only(&format!("dir-{tag}"), &strace(&calls).replace("lost <0.000010>", "lost"));
        assert_eq!((&h["creates"], h.get("in_doubt").unwrap_or(&none)), (&creates, &doubt), "{tag}: {h}");
    }
}

/// A call refused for the empty name (`rm -f "$UNSET"`, cmake's `mkdir("")` of each part of an absolute
/// path) named nothing, never the working directory: the export, the metrics, and the digest leave
/// it out alike and note it (RC9: the replay made, opened, or removed the person's directory). With
/// `AT_EMPTY_PATH` the empty name is the descriptor.
#[test]
fn a_call_on_the_empty_name_is_on_nothing() {
    let no = "-1 ENOENT (No such file or directory)";
    let (cd, other) = (r#"chdir("/d/p") = 0"#, [r#"openat(AT_FDCWD</d/p>, "/d/p/x", O_RDONLY) = 3</d/p/x>"#, r#"read(3</d/p/x>, ""..., 10) = 10"#, "close(3</d/p/x>) = 0"]);
    for (call, op) in [
        (r#"mkdir("", 0777)"#, "mkdir"),
        (r#"mkdirat(AT_FDCWD</d/p>, "", 0777)"#, "mkdir"),
        (r#"unlink("")"#, "unlink"),
        (r#"unlinkat(AT_FDCWD</d/p>, "", 0)"#, "unlink"),
        (r#"unlinkat(AT_FDCWD</d/p>, "", AT_REMOVEDIR)"#, "rmdir"),
        (r#"rmdir("")"#, "rmdir"),
        (r#"open("", O_RDONLY)"#, "open"),
        (r#"openat(AT_FDCWD</d/p>, "", O_WRONLY|O_CREAT|O_TRUNC, 0666)"#, "open"),
        (r#"truncate("", 0)"#, "truncate"),
        (r#"access("", F_OK)"#, "access"),
        (r#"stat("", 0x7ffc00000000)"#, "stat"),
        (r#"newfstatat(AT_FDCWD</d/p>, "", 0x7ffc00000000, 0)"#, "stat"),
        (r#"rename("", "/d/q")"#, "rename"),
        (r#"rename("/d/p/x", "")"#, "rename"),
        (r#"renameat2(AT_FDCWD</d/p>, "x", AT_FDCWD</d/p>, "", RENAME_NOREPLACE)"#, "rename"),
        (r#"renameat(AT_FDCWD</x>, "", AT_FDCWD</d/p>, "y")"#, "rename"),
    ] {
        let t = strace(&[&[cd, &format!("{call} = {no}")][..], &other].concat());
        let (h, lines) = exported("empty-name", "/d", &t);
        assert_eq!(lines.iter().map(|l| l["op"].as_str().unwrap()).collect::<Vec<_>>(), ["open", "read", "close"], "{call}");
        assert_eq!(h["notes"], json!({"calls_not_exported": 1, format!("not_exported:{op}:the empty name"): 1}), "{call}");
        let d = crate::common::tmpdir("trace-state", "empty-name-metrics");
        let (f, out) = (d.join("t.txt"), d.join("t.jsonl"));
        std::fs::write(&f, &t).unwrap();
        let doc = |o: Output| serde_json::from_slice::<Value>(&o.stdout).unwrap_or_else(|e| panic!("{call}: {e}: {}", String::from_utf8_lossy(&o.stderr)));
        let m = doc(tool(&["metrics", s(&f), "--root", "/d"]));
        assert_eq!(m["total"]["counts"], json!({"open": 1, "read": 1, "close": 1}), "{call}: {m}");
        assert_eq!(m["notes"][format!("not_counted:{op}:the empty name")], 1, "{call}: {m}");
        assert!(tool(&["export", s(&f), "--root", "/d", "-o", s(&out)]).status.success());
        assert_eq!(doc(tool(&["metrics", s(&out)]))["total"]["counts"], m["total"]["counts"], "{call}");
        let g = doc(tool(&["digest", s(&f), "--root", "/d", "--no-questions"]));
        assert_eq!(g["metrics"]["total"]["counts"], m["total"]["counts"], "{call}");
    }
    // the descriptor's, and one whose directory and names are outside the root
    for (call, ops, notes) in [
        (r#"newfstatat(3</d/p/x>, "", {st_mode=S_IFREG|0644, st_size=10, ...}, AT_EMPTY_PATH) = 0"#, vec!["open", "fstat", "close"], json!({})),
        (r#"unlinkat(AT_FDCWD</x>, "", 0) = -1 ENOENT (No such file or directory)"#, vec!["open", "close"], json!({})),
    ] {
        let (h, lines) = exported("empty-name-else", "/d", &strace(&[other[0], call, other[2]]));
        assert_eq!((lines.iter().map(|l| l["op"].as_str().unwrap()).collect::<Vec<_>>(), &h["notes"]), (ops, &notes), "{call}");
    }
}

/// A file the trace appended to and then showed to hold more than the trace had written to it was there
/// before, and the replay, which needs it, runs on it and never removes it (RC9: `echo x >> results.txt;
/// grep x results.txt` could be replayed on no tree). Shown as much as the trace wrote, or where
/// the trace may not show all that wrote there, nothing is told.
#[test]
fn a_file_shown_to_hold_more_than_the_trace_wrote_was_there_before() {
    let app = r#"1 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/a>"#;
    let app2 = r#"2 openat(AT_FDCWD</d>, "/d/a", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3</d/a>"#;
    let creat = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0644) = 3</d/a>"#;
    let (write, write2) = (r#"1 write(3</d/a>, ""..., 10) = 10"#, r#"2 write(3</d/a>, ""..., 10) = 10"#);
    let (close, open) = ("1 close(3</d/a>) = 0", r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 4</d/a>"#);
    let read = |n: i64| format!(r#"1 read(4</d/a>, ""..., 98304) = {n}"#);
    let (r10, r11, r20, r21, r30) = (read(10), read(11), read(20), read(21), read(30));
    let size = |n: i64| format!(r#"1 fstat(4</d/a>, {{st_mode=S_IFREG|0644, st_size={n}, ...}}) = 0"#);
    let (s10, s20, s4096) = (size(10), size(20), size(4096));
    let clone = "1 clone(child_stack=0x7f0000000000, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) = 2";
    let (a, t, none) = (json!(["a"]), json!(["t"]), json!([]));
    for (tag, calls, creates, doubt) in [
        ("read", vec![app, write, close, open, &r20], &none, &none),
        ("one byte more", vec![app, write, close, open, &r11], &none, &none),
        ("its size", vec![app, write, close, open, &s20], &none, &none),
        ("its end", vec![app, write, close, open, "1 lseek(4</d/a>, -5, SEEK_END) = 15"], &none, &none),
        ("read further on", vec![app, write, close, open, r#"1 pread64(4</d/a>, ""..., 5, 6) = 5"#], &none, &none),
        ("read in two", vec![app, write, close, open, &r10, r#"1 read(4</d/a>, ""..., 98304) = 1"#], &none, &none),
        ("copied out", vec![app, write, close, open, "1 sendfile(5</x/b>, 4</d/a>, NULL, 20) = 20"], &none, &none),
        ("after two appends", vec![app, app2, write, write2, close, open, &r21], &none, &none),
        ("neither to append nor to truncate", vec![creat, write, open, &s20], &none, &none),
        ("and renamed after", vec![app, write, close, open, &r20, r#"1 rename("/d/a", "/d/a.1") = 0"#], &none, &none),
        ("and appended to again", vec![app, write, close, open, &r20, app, write, close], &none, &none),
        // no more than the trace wrote
        ("as much", vec![app, write, close, open, &r10], &none, &a),
        ("its size as much", vec![app, write, close, open, &s10, "1 lseek(4</d/a>, 0, SEEK_END) = 10"], &none, &a),
        ("as much as two wrote", vec![app, app2, write, write2, close, open, &r20], &none, &a),
        ("past a hole of its own", vec![creat, r#"1 pwrite64(3</d/a>, ""..., 10, 4086) = 10"#, open, &s4096], &a, &none),
        ("past a seek of its own", vec![creat, "1 lseek(3</d/a>, 4086, SEEK_SET) = 4086", write, open, &s4096], &a, &none),
        ("at a place another lane may have moved", vec![clone, creat, write, r#"2 write(3</d/a>, ""..., 10) = 10"#, open, &s4096], &a, &none),
        ("by a descriptor held from before", vec![app, write, r#"2 write(7</d/a>, ""..., 10) = 10"#, open, &s4096], &none, &a),
        // or by a call that gives no such sum
        ("made longer", vec![app, write, "1 ftruncate(3</d/a>, 4096) = 0", open, &s4096], &none, &a),
        ("made longer by its name", vec![app, write, r#"1 truncate("/d/a", 4096) = 0"#, open, &s4096], &none, &a),
        ("allocated", vec![app, write, "1 fallocate(3</d/a>, 0, 0, 4096) = 0", open, &s4096], &none, &a),
        ("copied into", vec![creat, write, "1 sendfile(3</d/a>, 5</x/b>, NULL, 10) = 10", open, &s20], &a, &none),
        ("cloned into", vec![creat, write, "1 ioctl(3</d/a>, BTRFS_IOC_CLONE or FICLONE, 5</x/b>) = 0", open, &s20], &a, &none),
        ("submitted to", vec![creat, write, r#"1 io_submit(0x7f0000000000, 1, [{aio_data=0, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</d/a>, aio_buf=""..., aio_nbytes=10, aio_offset=10}]) = 1"#, open, &s20], &a, &none),
        // or where the trace may not show all
        ("a write in flight", vec![app, app2, write, r#"2 write(3</d/a>, ""..., 10 <unfinished ...>"#, open, &r20, "2 <... write resumed>) = 10"], &none, &a),
        ("a copy in flight", vec![app, app2, write, "2 sendfile(3</d/a>, 5</x/b>, NULL, 10 <unfinished ...>", open, &r20, "2 <... sendfile resumed>) = 10"], &none, &a),
        ("a writer killed", vec![app, app2, write, r#"2 write(3</d/a>, ""..., 10) = ?"#, "2 +++ killed by SIGKILL +++", open, &r20], &none, &a),
        ("a writer killed, its call not ended", vec![app, app2, write, r#"2 write(3</d/a>, ""..., 10 <unfinished ...>"#, "2 +++ killed by SIGKILL +++", open, &r20], &none, &a),
        ("a copy killed", vec![app, app2, write, "2 sendfile(3</d/a>, 5</x/b>, NULL, 10) = ?", "2 +++ killed by SIGKILL +++", open, &r20], &none, &a),
        ("events lost", vec![app, write, "--- aeiou: 3 event(s) lost", close, open, &r20], &none, &a),
        ("a ring", vec!["1 io_uring_setup(64, 0x7ffe) = 5", app, write, close, open, &r20], &none, &a),
        ("another name", vec![app, write, r#"1 link("/d/a", "/d/b") = 0"#, open, &r20], &none, &a),
        ("two nodes", vec![app, write, "20000001 close(5</d/b>) = 0", open, &r20], &none, &a),
        ("an open with no path told", vec![app, write, r#"1 openat(AT_FDCWD, "/d/l", O_WRONLY|O_APPEND) = 7"#, r#"1 write(7, ""..., 10) = 10"#, open, &r20], &none, &a),
        // another file by then
        ("removed, and made again", vec![app, write, close, r#"1 unlink("/d/a") = 0"#, app, write, open, &r30], &none, &a),
        ("renamed over", vec![app, write, close, r#"1 openat(AT_FDCWD</d>, "/d/t", O_WRONLY|O_CREAT|O_EXCL, 0644) = 5</d/t>"#, r#"1 write(5</d/t>, ""..., 30) = 30"#, r#"1 rename("/d/t", "/d/a") = 0"#, open, &r30], &t, &a),
    ] {
        let t = strace(&calls).replace("lost <0.000010>", "lost").replace("+++ <0.000010>", "+++");
        let h = exported_only(&format!("more-{tag}"), &t);
        assert_eq!((&h["creates"], h.get("in_doubt").unwrap_or(&none)), (creates, doubt), "{tag}: {h}");
    }
    // and replayed on the tree from before, it is the person's
    let (h, lines) = exported("more", "/d", &strace(&[app, write, close, open, &r20, &r0_of(4), "1 close(4</d/a>) = 0"]));
    let d = crate::common::tmpdir("trace-state", "more-run");
    let text: String = std::iter::once(&h).chain(&lines).map(|l| format!("{l}\n")).collect();
    std::fs::write(d.join("t.jsonl"), &text).unwrap();
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    std::fs::write(d.join("t.ast.json"), json!({"ast": "0.36", "name": "t", "doc": "t", "params": {}, "datasets": {}, "actors": {"app": {"count": 1, "body": [{"trace": {"file": "t.jsonl", "sha256": sha}}]}}}).to_string()).unwrap();
    for clean in ["--no-clean-namespaces", "--clean-namespaces"] {
        let root = d.join(clean);
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("a"), b"0123456789").unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_aeiou")).args(["run", s(&d.join("t.ast.json")), "--replicas", "1", "--root", s(&root), clean, "--no-drop-caches", "--time-scale", "0"]).env_remove("AEIOU_CONFIG").output().unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success() && e.contains("writes to, cuts"), "{clean}: {e}");
        let after = std::fs::read(root.join("a")).unwrap();
        assert_eq!((after.len(), &after[..10]), (20, &b"0123456789"[..]), "{clean}");
    }
}

/// The most a file the trace made can hold is the same in whatever order its calls are reported, two in
/// flight at once in either; what the trace shows was not there, or empty, is its own whatever is in it
/// after; and a copy of a file into itself reads what it wrote (RC9's review: the trace's own file was in no
/// list, and a second replay ran on what the first left).
#[test]
fn a_file_of_the_traces_own_is_listed_in_whatever_order_its_writes_are_reported() {
    let app = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_APPEND, 0644) = 3</d/a>"#;
    let app2 = r#"2 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_APPEND, 0644) = 4</d/a>"#;
    let at2 = r#"2 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0644) = 4</d/a>"#;
    let creat = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0644) = 3</d/a>"#;
    let creat5 = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0644) = 5</d/a>"#;
    let absent = r#"1 stat("/d/a", 0x7ffe) = -1 ENOENT (No such file or directory)"#;
    let write = r#"1 write(3</d/a>, ""..., 11) = 11"#;
    let append2 = r#"2 write(4</d/a>, ""..., 11) = 11"#;
    let clone = "1 clone(child_stack=0x7f0000000000, flags=CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) = 2";
    // an append reported before the write past it that reached the file first
    let crossed = [r#"1 write(3</d/a>, ""..., 11 <unfinished ...>"#, r#"2 pwrite64(4</d/a>, ""..., 100, 1000 <unfinished ...>"#, "1 <... write resumed>) = 11", "2 <... pwrite64 resumed>) = 100"];
    let end = |n: i64| format!("1 lseek(3</d/a>, 0, SEEK_END) = {n}");
    let (e0, e11, e22, e40, e1111, e1112) = (end(0), end(11), end(22), end(40), end(1111), end(1112));
    let itself = r#"1 sendfile(3</d/a>, 3</d/a>, [0] => [500], 500) = 500"#;
    let (a, none) = (json!(["a"]), json!([]));
    for (tag, calls, creates, doubt) in [
        ("crossed", [&[app, at2][..], &crossed, &[&e1111]].concat(), &none, &a),
        ("crossed, the file shown absent", [&[absent, app, at2][..], &crossed, &[&e1111]].concat(), &a, &none),
        ("crossed, and a byte more", [&[app, at2][..], &crossed, &[&e1112]].concat(), &none, &none),
        // bytes of a program the trace does not show, in the trace's own file
        ("shown absent", vec![absent, app, write, &e40], &a, &none),
        ("shown empty", vec![app, &e0, write, &e40], &a, &none),
        ("neither", vec![app, write, &e40], &none, &none),
        ("into itself", vec![creat, write, itself], &a, &none),
        ("into itself by another open", vec![creat, creat5, write, r#"1 copy_file_range(5</d/a>, [0] => [500], 3</d/a>, NULL, 500, 0) = 500"#], &a, &none),
        ("into itself, not written before", vec![creat, itself], &none, &none),
        // a position after an append is where that ended, which the trace does not tell
        ("read on after an append", vec![app, app2, "1 lseek(3</d/a>, 100, SEEK_END) = 100", write, append2, r#"1 read(3</d/a>, ""..., 10) = 10"#], &none, &a),
        ("read on after an append, from a place told", vec![app, app2, write, append2, "1 lseek(3</d/a>, 30, SEEK_SET) = 30", r#"1 read(3</d/a>, ""..., 10) = 10"#], &none, &none),
        // or where another lane's call, returning later, had moved it
        ("after a read in flight", vec![clone, creat, creat5, r#"1 pwrite64(5</d/a>, ""..., 11, 89) = 11"#, r#"2 read(3</d/a>,  <unfinished ...>"#, write, r#"2 <... read resumed>""..., 100) = 100"#, "1 lseek(5</d/a>, 0, SEEK_END) = 111"], &a, &none),
        ("a read from where a seek in flight put it", vec![clone, creat, creat5, r#"1 pwrite64(5</d/a>, ""..., 11, 89) = 11"#, "1 lseek(3</d/a>, 90, SEEK_SET) = 90", "2 lseek(3</d/a>, 0, SEEK_SET <unfinished ...>", r#"1 read(3</d/a>, ""..., 50) = 50"#, "2 <... lseek resumed>) = 0"], &a, &none),
        // appends put on a descriptor, or taken off, and a flag not named
        ("made to append", vec![creat, write, "1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_APPEND) = 0", r#"1 pwrite64(3</d/a>, ""..., 11, 0) = 11"#, &e22], &a, &none),
        ("made to append, not written before", vec![creat, "1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_APPEND) = 0", &e11], &none, &none),
        ("made not to append", vec![app, write, "1 fcntl(3</d/a>, F_SETFL, O_RDWR) = 0", r#"1 pwrite64(3</d/a>, ""..., 11, 1100) = 11"#, &e1111], &none, &a),
        ("not appended by a flag", vec![app, r#"1 pwritev2(3</d/a>, [{iov_base=""..., iov_len=11}], 1, 1100, 0x20 /* RWF_??? */) = 11"#, &e1111], &none, &a),
        ("the other flags as they were", vec![app, write, "1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_APPEND|O_NONBLOCK) = 0", &e40], &none, &none),
        // a person's `/d/b`, renamed to the name of one that was in doubt: in doubt there, as it was
        ("another renamed there since", vec![app, write, &e40, r#"1 openat(AT_FDCWD</d>, "/d/b", O_RDWR|O_CREAT, 0644) = 5</d/b>"#, r#"1 rename("/d/b", "/d/a") = 0"#, r#"1 rename("/d/a", "/d/z") = 0"#], &json!(["b"]), &json!(["z"])),
        // by another name, a link the trace made and removed, as an eBPF capture prints it
        ("through a link since removed", vec![app, write, r#"1 symlink("a", "/d/s") = 0"#, r#"1 openat(AT_FDCWD</d>, "/d/s", O_WRONLY|O_APPEND) = 5</d/s>"#, r#"1 write(5</d/s>, ""..., 11) = 11"#, r#"1 unlink("/d/s") = 0"#, &e22], &none, &a),
        // a write through an open of the name's earlier file, by what is told
        ("through an open from before it was removed", vec![app, r#"1 unlink("/d/a") = 0"#, app2, append2, write, "2 lseek(4</d/a>, 0, SEEK_END) = 22"], &none, &a),
    ] {
        let h = exported_only(&format!("order-{tag}"), &strace(&calls));
        assert_eq!((&h["creates"], h.get("in_doubt").unwrap_or(&none)), (creates, doubt), "{tag}: {h}");
    }
    // a person's file renamed to where the trace had made one and removed it: absent before, whatever was seen there since
    let h = exported_only("order-moved", &strace(&[app, r#"1 unlink("/d/a") = 0"#, r#"2 openat(AT_FDCWD</d>, "/d/a", O_RDONLY) = 4</d/a>"#, r#"1 stat("/d/b", {st_mode=S_IFREG|0644, st_size=5, ...}) = 0"#, r#"1 rename("/d/b", "/d/a") = 0"#]));
    assert_eq!((&h["creates"], h.get("in_doubt"), &h["moved_to"]), (&none, None, &a), "{h}");
}

/// Two tasks in the same rename at once, one of which finds nothing there: whichever returns first, a
/// descriptor printed by the new name meanwhile is the file's, the file made since at the old name another,
/// and every export of the trace the same (RC9: one of several was taken by chance, a different one in each
/// pass, and `aeiou-trace export` of one capture panicked or gave one of three files).
#[test]
fn a_rename_two_tasks_are_in_is_done_once() {
    let begun = [
        r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_EXCL, 0644) = 3</d/a>"#,
        r#"1 write(3</d/a>, ""..., 10) = 10"#,
        r#"3 rename("/d/a", "/d/z" <unfinished ...>"#,
        r#"2 rename("/d/a", "/d/z" <unfinished ...>"#,
        r#"1 write(3</d/z>, ""..., 10) = 10"#,
        r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_EXCL, 0644) = 4</d/a>"#,
    ];
    let after = [r#"1 rename("/d/a", "/d/b") = 0"#, r#"1 write(4</d/b>, ""..., 7) = 7"#, r#"1 write(3</d/z>, ""..., 10) = 10"#, "1 close(4</d/b>) = 0", "1 close(3</d/z>) = 0"];
    let (did, not) = ("<... rename resumed>) = 0", "<... rename resumed>) = -1 ENOENT (No such file or directory)");
    for (k, ends) in [[(2, did), (3, not)], [(3, did), (2, not)], [(3, not), (2, did)], [(2, not), (3, did)]].iter().enumerate() {
        let ends = ends.map(|(t, e)| format!("{t} {e}"));
        for _ in 0..8 {
            let (h, l) = exported(&format!("twice-{k}"), "/d", &strace(&[&begun[..], &[&ends[0], &ends[1]], &after].concat()));
            let on: Vec<_> = l.iter().filter(|e| e["op"] == "write").map(|e| (e["fd"].as_i64().unwrap(), e["len"].as_i64().unwrap())).collect();
            assert_eq!(on, [(0, 10), (0, 10), (1, 7), (0, 10)], "{k}: {l:?}");
            assert_eq!((&h["opens"], h["notes"].get("descriptors_without_open")), (&json!(2), None), "{k}: {h}");
        }
    }
}

/// A read at the end of descriptor `fd`'s file `/d/a`.
fn r0_of(fd: i64) -> String {
    format!(r#"1 read({fd}</d/a>, "", 98304) = 0"#)
}

/// A read or a write after the program took `O_DIRECT` off its open (GNU `dd oflag=direct`, before its last,
/// partial block) is marked, whatever descriptor and lane it is by, and is no other number (RC9); an open
/// it is put on again is marked nowhere, nor one that did not have it from its open.
#[test]
fn a_call_after_o_direct_is_taken_off_is_marked() {
    let open = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_TRUNC|O_DIRECT, 0644) = 3</d/a>"#;
    let plain = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/a>"#;
    let (off, on) = ("1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_LARGEFILE) = 0", "1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_DIRECT|O_LARGEFILE) = 0");
    let write = r#"1 write(3</d/a>, ""..., 4096) = 4096"#;
    let last = r#"1 write(3</d/a>, ""..., 10) = 10"#;
    for (tag, calls, marks) in [
        ("dd", vec![open, write, off, last, "1 fsync(3</d/a>) = 0", r#"1 pread64(3</d/a>, ""..., 10, 0) = 10"#], vec![false, true, true]),
        ("never", vec![open, write, write], vec![false, false]),
        ("other flags", vec![open, write, "1 fcntl(3</d/a>, F_SETFL, O_RDWR|O_APPEND|O_DIRECT) = 0", write], vec![false, false]),
        ("a call that failed", vec![open, "1 fcntl(3</d/a>, F_SETFL, O_RDWR) = -1 EPERM (Operation not permitted)", write], vec![false]),
        ("by a duplicate", vec![open, "1 dup(3</d/a>) = 4</d/a>", "1 fcntl(4</d/a>, F_SETFL, O_RDWR) = 0", last], vec![true]),
        ("by another process", vec![open, "1 clone(child_stack=NULL, flags=SIGCHLD) = 2", write, off, r#"2 write(3</d/a>, ""..., 10) = 10"#], vec![false, true]),
        ("put on again", vec![open, write, off, last, on, write], vec![false, false, false]),
        ("only put on", vec![plain, write, on, write], vec![false, false]),
        ("put on, and taken off", vec![plain, on, write, off, last], vec![false, false]),
        ("another open", vec![open, off, last, r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDONLY|O_DIRECT) = 5</d/a>"#, r#"1 read(5</d/a>, ""..., 4096) = 10"#], vec![true, false]),
        ("submitted", vec![open, off, r#"1 io_submit(0x7f0000000000, 1, [{aio_data=0, aio_lio_opcode=IOCB_CMD_PWRITE, aio_fildes=3</d/a>, aio_buf=""..., aio_nbytes=10, aio_offset=0}]) = 1"#], vec![true]),
    ] {
        let (_, lines) = exported("direct-off", "/d", &strace(&calls));
        let marked: Vec<bool> = lines.iter().flat_map(|l| l["ops"].as_array().cloned().unwrap_or(vec![l.clone()])).filter(|l| l["op"] == "read" || l["op"] == "write").map(|l| match l.get("direct") {
            None => false,
            Some(v) => { assert_eq!(v, &json!(false), "{tag}"); true }
        }).collect();
        assert_eq!(marked, marks, "{tag}: {lines:?}");
    }
}

/// The header of `input`'s export under `/d`.
fn exported_only(tag: &str, input: &str) -> Value {
    exported_and_said(tag, input).0
}

/// The header and lines of `input`'s export under `/d`, and what it said.
fn exported_and_said(tag: &str, input: &str) -> (Value, Vec<Value>, String) {
    let d = crate::common::tmpdir("trace-state", &tag.replace([' ', '\'', '>', '/', ','], "-"));
    let (t, out) = (d.join("t.txt"), d.join("t.jsonl"));
    std::fs::write(&t, input).unwrap();
    let o = tool(&["export", s(&t), "--root", "/d", "-o", s(&out)]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(0), "{tag}: {e}");
    let mut l: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    (l.remove(0), l, e)
}

/// A symbolic link the trace made is no file of the replay's, which makes none: its rename, its
/// removal, and the looks at it are left out and noted, and a path through it is the file it leads
/// to (RC8: `latest`, as every trainer keeps one, stopped the replay).
#[test]
fn a_symbolic_link_the_trace_made_is_left_out_and_seen_through() {
    let mk = [r#"mkdir("/d/s2", 0755) = 0"#, r#"openat(AT_FDCWD</d>, "/d/s2/m", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/s2/m>"#, "close(3</d/s2/m>) = 0"];
    let ops = |tag: &str, more: &[&str]| {
        let (h, l, _) = exported_and_said(tag, &strace(&[&mk[..], more].concat()));
        (l[3..].iter().map(|e| format!("{} {}", e["op"].as_str().unwrap(), e["path"].as_str().unwrap_or(""))).collect::<Vec<_>>(), h)
    };
    let link = [r#"symlink("s2", "/d/latest.tmp") = 0"#, r#"rename("/d/latest.tmp", "/d/latest") = 0"#];
    let (l, h) = ops("latest", &[&link[..], &[
        r#"lstat("/d/latest", {st_mode=S_IFLNK|0777, st_size=2, ...}) = 0"#,
        r#"stat("/d/latest/m", {st_mode=S_IFREG|0644, st_size=0, ...}) = 0"#,
        r#"access("/d/latest/../s2/m", F_OK) = 0"#,
        r#"truncate("/d/latest/m", 7) = 0"#,
        r#"unlink("/d/latest") = 0"#,
        r#"stat("/d/latest/m", 0x7ffc00000000) = -1 ENOENT (No such file or directory)"#,
    ]].concat());
    assert_eq!(l, ["stat s2/m", "access s2/m", "truncate s2/m", "stat latest/m"], "{h}");
    assert_eq!((&h["creates"], h.get("moved_to")), (&json!(["s2", "s2/m"]), None), "{h}");
    let n = &h["notes"];
    assert_eq!((&n["calls_not_exported"], &n["not_exported:rename:a symbolic link the trace made"], &n["not_exported:stat:a symbolic link the trace made"], &n["not_exported:unlink:a symbolic link the trace made"]), (&json!(3), &json!(1), &json!(1), &json!(1)), "{h}");
    // its directory renamed; a link by a descriptor, absolute, to a file; one of a link; and a
    // truncate, which follows it
    let (l, h) = ops("moved", &[
        r#"mkdir("/d/t", 0755) = 0"#,
        r#"symlinkat("/d/s2/m", 5</d/t>, "f") = 0"#,
        r#"symlink("f", "/d/t/g") = 0"#,
        r#"rename("/d/t", "/d/u") = 0"#,
        r#"truncate("/d/u/g", 3) = 0"#,
        r#"openat(AT_FDCWD, "/d/u/f", O_RDONLY) = 4"#,
        r#"close(4) = 0"#,
    ]);
    assert_eq!(l, ["mkdir t", "rename t", "truncate s2/m", "open s2/m", "close "], "{h}");
    // a file renamed over the link is a file; the refused link was none
    let (l, _) = ops("over", &[
        r#"symlink("s2/m", "/d/x") = 0"#,
        r#"symlink("s2/m", "/d/s2") = -1 EEXIST (File exists)"#,
        r#"rename("/d/s2/m", "/d/x") = 0"#,
        r#"unlink("/d/x") = 0"#,
        r#"rmdir("/d/s2") = 0"#,
    ]);
    assert_eq!(l, ["rename s2/m", "unlink x", "rmdir s2"]);
    // a directory entered by a link is the one it led to then
    let (l, _) = ops("entered", &[
        r#"symlink("s2", "/d/latest") = 0"#,
        r#"chdir("/d/latest") = 0"#,
        r#"unlink("/d/latest") = 0"#,
        r#"symlink("s3", "/d/latest") = 0"#,
        r#"stat("m", {st_mode=S_IFREG|0644, st_size=0, ...}) = 0"#,
        r#"stat("../latest/n", 0x7ffc00000000) = -1 ENOENT (No such file or directory)"#,
    ]);
    assert_eq!(l, ["stat s2/m", "stat s3/n"]);
    // an open refused for the link itself is left out as its other calls are; one that follows it
    // is of the file it leads to
    let (l, h) = ops("refused", &[
        r#"symlink("s2/m", "/d/f") = 0"#,
        r#"openat(AT_FDCWD</d>, "/d/f", O_RDONLY|O_NOFOLLOW) = -1 ELOOP (Too many levels of symbolic links)"#,
        r#"openat(AT_FDCWD</d>, "/d/f", O_WRONLY|O_CREAT|O_EXCL, 0644) = -1 EEXIST (File exists)"#,
        r#"openat(AT_FDCWD</d>, "/d/f", O_WRONLY) = -1 EACCES (Permission denied)"#,
        r#"openat(AT_FDCWD</d>, "/d/s2/f", O_RDONLY|O_NOFOLLOW) = -1 ENOENT (No such file or directory)"#,
    ]);
    assert_eq!(l, ["open s2/m", "open s2/f"], "{h}");
    assert_eq!((&h["notes"]["calls_not_exported"], &h["notes"]["not_exported:open:a symbolic link the trace made"]), (&json!(2), &json!(2)), "{h}");
    // two links that change places; and the owner of a link changed, which shows no file at its name
    let (l, h) = ops("exchanged", &[
        r#"symlink("s2", "/d/x") = 0"#,
        r#"symlink("s3", "/d/y") = 0"#,
        r#"lchown("/d/x", 1000, 1000) = 0"#,
        r#"renameat2(AT_FDCWD</d>, "/d/x", AT_FDCWD</d>, "/d/y", RENAME_EXCHANGE) = 0"#,
        r#"access("/d/x/m", F_OK) = -1 ENOENT (No such file or directory)"#,
        r#"access("/d/y/m", F_OK) = 0"#,
        r#"unlink("/d/x") = 0"#,
        r#"openat(AT_FDCWD</d>, "/d/x", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/x>"#,
        "close(3</d/x>) = 0",
    ]);
    assert_eq!(l, ["access s3/m", "access s2/m", "open x", "close "], "{h}");
    assert_eq!(h["creates"], json!(["s2", "s2/m", "x"]), "{h}");
    // two links of a circle lead nowhere, and end
    let (l, _) = ops("circle", &[r#"symlink("q", "/d/p") = 0"#, r#"symlink("p", "/d/q") = 0"#, r#"stat("/d/p/x", 0x7ffc00000000) = -1 ELOOP (Too many levels of symbolic links)"#]);
    assert_eq!(l.len(), 1, "{l:?}");
}

/// The rename of a link the trace made brought no person's file anywhere (RC12: `ln -sfn step_3 latest` put
/// every log appended to in doubt, whatever had shown it there before or made by the trace). One left out that may
/// have, and a name the link was renamed over, which a replay leaves as it was, still do.
#[test]
fn a_link_s_rename_puts_no_other_file_in_doubt() {
    let link = [r#"symlink("s2", "/d/l.tmp") = 0"#, r#"rename("/d/l.tmp", "/d/latest") = 0"#];
    let log = |p: &str, size: i64| vec![
        format!(r#"openat(AT_FDCWD</d>, "{p}", O_WRONLY|O_CREAT|O_APPEND, 0644) = 3<{p}>"#),
        format!("fstat(3<{p}>, {{st_mode=S_IFREG|0644, st_size={size}, ...}}) = 0"),
        format!(r#"write(3<{p}>, ""..., 46) = 46"#),
        format!("close(3<{p}>) = 0"),
    ];
    let h = |tag: &str, before: &[&str], p: &str, size: i64| {
        let after = log(p, size);
        exported_only(&format!("link {tag}"), &strace(&before.iter().copied().chain(after.iter().map(String::as_str)).collect::<Vec<_>>()))
    };
    let (none, x, a) = (json!([]), json!(["log"]), json!(["s2", "s2/log"]));
    for (tag, before, p, size, creates, doubt) in [
        ("a person's", &link[..], "/d/log", 11, &none, None),
        ("the trace's", &link[..], "/d/log", 0, &x, None),
        ("in its directory", &[r#"mkdir("/d/s2", 0755) = 0"#, link[0], link[1]], "/d/s2/log", 0, &a, None),
        ("two that change places", &[link[0], link[1], r#"symlink("s3", "/d/y") = 0"#, r#"renameat2(AT_FDCWD</d>, "/d/latest", AT_FDCWD</d>, "/d/y", RENAME_EXCHANGE) = 0"#], "/d/log", 0, &x, None),
        // a file from elsewhere, or the other side of an exchange, may be a person's
        ("with one from outside", &[link[0], link[1], r#"rename("/x/log", "/d/log") = 0"#], "/d/log", 11, &none, Some(&x)),
        ("exchanged with a file", &[link[0], r#"renameat2(AT_FDCWD</d>, "/d/l.tmp", AT_FDCWD</d>, "/d/log", RENAME_EXCHANGE) = 0"#, r#"unlink("/d/log") = 0"#], "/d/log", 0, &none, Some(&x)),
        ("exchanged with a file, then used", &[link[0], r#"renameat2(AT_FDCWD</d>, "/d/l.tmp", AT_FDCWD</d>, "/d/log", RENAME_EXCHANGE) = 0"#], "/d/l.tmp", 11, &none, Some(&json!(["l.tmp"]))),
        // the link over what may be a person's log, which is there in a replay, which makes no link
        ("over it", &[link[0], r#"rename("/d/l.tmp", "/d/log") = 0"#, r#"unlink("/d/log") = 0"#], "/d/log", 0, &none, Some(&x)),
    ] {
        let h = h(tag, before, p, size);
        assert_eq!((&h["creates"], h.get("in_doubt")), (creates, doubt), "{tag}: {h}");
    }
    // the same, made anew by an open that would have failed on one there
    let h = exported_only("link over, excl", &strace(&[link[0], r#"rename("/d/l.tmp", "/d/log") = 0"#, r#"unlink("/d/log") = 0"#, r#"openat(AT_FDCWD</d>, "/d/log", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/log>"#]));
    assert_eq!((&h["creates"], &h["in_doubt"]), (&none, &x), "{h}");
    // and one a call had shown there is the application's own, in no list
    let h = exported_only("link over, seen", &strace(&[r#"stat("/d/log", {st_mode=S_IFREG|0644, st_size=11, ...}) = 0"#, link[0], r#"rename("/d/l.tmp", "/d/log") = 0"#, r#"unlink("/d/log") = 0"#, r#"openat(AT_FDCWD</d>, "/d/log", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/log>"#]));
    assert_eq!((&h["creates"], h.get("in_doubt")), (&none, None), "{h}");
}

/// What only a call the file leaves out put in a file (`sendfile`, `copy_file_range`, `FICLONE`) is
/// not there in a replay: a trace that reads it back says so in its header and at the export
/// (RC8: a mapped read of such a file ended at byte 0 and the run passed).
#[test]
fn a_read_of_what_a_left_out_copy_wrote_is_said() {
    let open = r#"openat(AT_FDCWD</d>, "/d/b", O_RDWR|O_CREAT|O_TRUNC, 0644) = 3</d/b>"#;
    let send = r#"sendfile(3</d/b>, 5</x/a>, NULL, 100) = 100"#;
    let copy = r#"copy_file_range(5</x/a>, NULL, 3</d/b>, NULL, 100, 0) = 100"#;
    let clone = r#"ioctl(3</d/b>, BTRFS_IOC_CLONE or FICLONE, 5</x/a>) = 0"#;
    let read = r#"pread64(3</d/b>, ""..., 50, 20) = 50"#;
    let map = r#"mmap(NULL, 100, PROT_READ, MAP_SHARED, 3</d/b>, 0) = 0x7f0000000000"#;
    let write = |at: i64, n: i64| format!(r#"pwrite64(3</d/b>, ""..., {n}, {at}) = {n}"#);
    let (all, half, after) = (write(0, 100), write(0, 50), write(100, 10));
    let tail = r#"pread64(3</d/b>, ""..., 10, 100) = 10"#;
    for (tag, calls, want) in [
        ("sendfile read", vec![open, send, read], Some("sendfile")),
        ("copy read", vec![open, copy, read], Some("copy_file_range")),
        ("copy mapped", vec![open, copy, map], Some("copy_file_range")),
        ("clone read", vec![open, clone, read], Some("FICLONE")),
        ("clone refused", vec![open, r#"ioctl(3</d/b>, BTRFS_IOC_CLONE or FICLONE, 5</x/a>) = -1 EOPNOTSUPP (Operation not supported)"#, copy], None),
        ("never read", vec![open, send], None),
        ("written over", vec![open, send, &all, read], None),
        ("written over in part", vec![open, send, &half, read], Some("sendfile")),
        ("a hole of the copy's", vec![open, send, &after, read], Some("sendfile")),
        ("only what a write put", vec![open, send, &after, tail], None),
        ("cut off", vec![open, send, "ftruncate(3</d/b>, 0) = 0", &all, read], None),
        ("made anew", vec![open, send, "close(3</d/b>) = 0", open, &all, read], None),
        ("renamed and reopened", vec![open, send, "close(3</d/b>) = 0", r#"rename("/d/b", "/d/c") = 0"#, r#"openat(AT_FDCWD</d>, "/d/c", O_RDONLY) = 3</d/c>"#, r#"read(3</d/c>, ""..., 100) = 100"#], Some("sendfile")),
        ("made at its length", vec![open, "ftruncate(3</d/b>, 100) = 0", send, read], Some("sendfile")),
        ("over what a write put", vec![open, &all, send, read], None),
        ("into what was there", vec![r#"openat(AT_FDCWD</d>, "/d/b", O_RDWR) = 3</d/b>"#, send, read], None),
        ("a copy out", vec![open, &all, "sendfile(5</x/a>, 3</d/b>, NULL, 100) = 100", read], None),
        ("by io_submit", vec![open, send, r#"io_submit(0x7f0000000000, 1, [{aio_data=0x1, aio_lio_opcode=IOCB_CMD_PREAD, aio_fildes=3</d/b>, aio_buf=0x1, aio_nbytes=100, aio_offset=0}]) = 1"#, r#"io_getevents(0x7f0000000000, 1, 1, [{data=0x1, obj=0x1, res=100, res2=0}], NULL) = 1"#], Some("sendfile")),
    ] {
        let (h, _, said) = exported_and_said(tag, &strace(&calls));
        let path = if tag.starts_with("renamed") { "c" } else { "b" };
        assert_eq!(h.get("unfilled").cloned(), want.map(|c| json!([{"path": path, "call": c}])), "{tag}: {h}");
        assert_eq!(want.is_some(), said.contains("WARNING") && said.contains(&format!("`{path}`")) && want.is_some_and(|c| said.contains(c)), "{tag}: {said}");
    }
    // the copy's file is not forgotten among the names since
    let others: Vec<String> = (0..1100).flat_map(|i| [format!(r#"openat(AT_FDCWD</d>, "/d/z{i}", O_RDONLY) = 4</d/z{i}>"#), format!("close(4</d/z{i}>) = 0")]).collect();
    let mut calls = vec![open, clone, "close(3</d/b>) = 0"];
    calls.extend(others.iter().map(String::as_str));
    calls.extend([r#"openat(AT_FDCWD</d>, "/d/b", O_RDONLY) = 3</d/b>"#, read]);
    let (h, _, _) = exported_and_said("many names", &strace(&calls));
    assert_eq!(h["unfilled"], json!([{"path": "b", "call": "FICLONE"}]), "{h}");
}

const HEAD: &str = r#"{"aeiou_requests":1}"#;

fn request(at: f64, method: &str, target: &str) -> String {
    json!({"start": at, "end": at + 0.1, "pid": 1, "tid": 1, "via": "socket", "method": method, "target": target, "request": {"host": "h:9000"}, "status": 200, "response": {}}).to_string()
}

#[test]
fn a_query_s_parameter_with_no_value_hides_none_after_it() {
    let (h, l) = exported("query", "b", &format!("{HEAD}\n{}\n", request(1.0, "GET", "/b?list-type=2&fetch-owner&prefix=p%2F&delimiter=%2F")));
    assert_eq!((l[0]["op"].as_str(), l[0]["path"].as_str()), (Some("open"), Some("p")), "{l:?}");
    assert!(h["notes"].get("list_recursive").is_none(), "{h}");
}

#[test]
fn a_record_of_no_client_s_request_does_not_stop_an_s3_log() {
    let owner = "7".repeat(64);
    let record = |rest: &str| format!("{owner} b [06/Feb/2019:00:00:38 +0000] {rest}\n");
    let log = record(r#"1.2.3.4 r R1 REST.GET.OBJECT k "GET /b/k HTTP/1.1" 200 - 100 100 70 10 "-" "-" - x"#)
        // the form of the format's own example, a job of the store's
        + &record("- r R2 S3.COMPUTE.OBJECT.CHECKSUM k - - - - 1048576 - - - - - x= - - - - - - - -")
        + &record("- AmazonS3 R3 S3.EXPIRE.OBJECT k - - - - 100 - - - - - x")
        // a quote in the request line, which the format leaves unescaped, and a record with
        // fields at its end this reader does not know
        + &record(r#"1.2.3.4 r R4 REST.GET.OBJECT q "GET /b/q?x-a="b" c" HTTP/1.1" 200 - 7 7 70 10 "-" "a "b" c" - x SigV4 - - h - - Yes us-east-1 new"#)
        // no request line, though a client's
        + &record("1.2.3.4 r R5 REST.PUT.OBJECT p - 200 - - 9 70 10 - - - x");
    let (h, l) = exported("s3", "b", &log);
    let data: Vec<(&str, i64)> = l.iter().filter_map(|e| e["len"].as_i64().map(|n| (e["op"].as_str().unwrap(), n))).collect();
    assert_eq!(data, [("read", 100), ("read", 7), ("write", 9)], "{l:?}");
    assert_eq!(h["notes"]["requests_without_request_line"], 3, "{h}");
    assert_eq!((h["notes"]["requests_not_exported:S3.COMPUTE.OBJECT.CHECKSUM"].as_u64(), h["notes"]["requests_not_exported:S3.EXPIRE.OBJECT"].as_u64()), (Some(1), Some(1)), "{h}");
}

/// The key of an S3 access log's record is the one its request line names, in either host style, whether the
/// key field was encoded twice, as most operations' are, or once; where that line names none, the operation
/// tells (RC10: decoded once, a partitioned dataset's `date%3D2026-01-01/` was the digest's and the export's).
#[test]
fn an_s3_log_s_key_is_the_one_its_request_line_names() {
    let record = |op: &str, key: &str, line: &str| format!("{} b [06/Feb/2019:00:00:38 +0000] 1.2.3.4 r R1 {op} {key} {line} 200 - 100 100 70 10 \"-\" \"-\" - x\n", "7".repeat(64));
    let get = "REST.GET.OBJECT";
    for (name, op, key, line, want) in [
        ("encoded twice", get, "run/date%253D2026-01-01/part%2520000.parquet", r#""GET /b/run/date%3D2026-01-01/part%20000.parquet HTTP/1.1""#, "run/date=2026-01-01/part 000.parquet"),
        ("encoded once", get, "run/date%3D2026-01-01/part%20000.parquet", r#""GET /b/run/date%3D2026-01-01/part%20000.parquet HTTP/1.1""#, "run/date=2026-01-01/part 000.parquet"),
        ("virtual-hosted", get, "run/date%253D1/x", r#""GET /run/date%3D1/x?x-id=GetObject HTTP/1.1""#, "run/date=1/x"),
        ("sent as it is", get, "run/date%253D1/x", r#""GET /b/run/date=1/x HTTP/1.1""#, "run/date=1/x"),
        ("a key that holds a %", get, "a%252541", r#""GET /b/a%2541 HTTP/1.1""#, "a%41"),
        ("one encoded once", get, "a%2541", r#""GET /b/a%2541 HTTP/1.1""#, "a%41"),
        ("a plus", get, "a%252Bb", r#""GET /b/a%2Bb HTTP/1.1""#, "a+b"),
        ("letters outside ASCII", get, "caf%25C3%25A9/%25E6%2597%25A5", r#""GET /b/caf%C3%A9/%E6%97%A5 HTTP/1.1""#, "café/日"),
        ("a bucket named as the directory", get, "b/x%2520y", r#""GET /b/x%20y HTTP/1.1""#, "b/x y"),
        ("the same, by its path", get, "b/x%2520y", r#""GET /b/b/x%20y HTTP/1.1""#, "b/x y"),
        ("a plain key", get, "k", r#""GET /b/k HTTP/1.1""#, "k"),
        ("an object named -", get, "-", r#""GET /b/- HTTP/1.1""#, "-"),
        ("no request line", get, "a%253Db", "-", "a=b"),
        ("the line's is another", get, "a%253Db", r#""PUT /b/other HTTP/1.1""#, "a=b"),
        ("a part", "REST.HEAD.OBJECT", "a%253Db", r#""HEAD /b/a%3Db?partNumber=1 HTTP/1.1""#, "a=b"),
    ] {
        let (_, l) = exported("s3-key", "b", &record(op, key, line));
        assert_eq!(l[0]["path"], want, "{name}: {l:?}");
    }
    // what the store did itself and a multi-object delete's keys are encoded once; neither is a call
    let root = |op: &str, key: &str, line: &str| exported("s3-own", "b", &(record(op, key, line) + &record(get, "a%3Db/k", r#""GET /b/a%3Db/k HTTP/1.1""#))).0["notes"].clone();
    for (op, line) in [("BATCH.DELETE.OBJECT", r#""POST /b/?delete HTTP/1.1""#), ("S3.EXPIRE.OBJECT", "-"), ("REST.COPY.OBJECT_GET", r#""PUT /b/other HTTP/1.1""#)] {
        assert_eq!(root(op, "a%3Db/j", line)[format!("requests_not_exported:{op}")], 1, "{op}");
    }
    // a listing has no key; its directory is its prefix's, as the objects' below it are
    let (_, l) = exported("s3-list", "b", &record("REST.GET.BUCKET", "-", r#""GET /b?list-type=2&prefix=run%2Fdate%3D1%2F&delimiter=%2F HTTP/1.1""#));
    assert_eq!(l[0]["path"], "run/date=1", "{l:?}");
}

#[test]
fn a_character_past_ascii_where_a_log_has_none_does_not_panic() {
    let minio = |time: &str| format!("{{\"time\":\"{time}\",\"api\":{{\"name\":\"GetObject\",\"bucket\":\"b\",\"object\":\"x\",\"statusCode\":200,\"tx\":5}}}}\n");
    let (h, _) = exported("iso", "b", &(minio("2026-01-01T00:00:0é.000Z") + &minio("2026-01-01T00:00:01.000Z")));
    assert_eq!(h["notes"]["requests_without_time"], 1, "{h}");
    // a `%` before a character of two bytes is itself
    let (_, l) = exported("percent", "b", &format!("{HEAD}\n{}\n", request(1.0, "GET", "/b/%é%4")));
    assert_eq!(l[0]["path"], "%é%4", "{l:?}");
    // an S3 record's time
    let owner = "7".repeat(64);
    let good = format!("{owner} b [06/Feb/2019:00:00:38 +0000] h r R REST.HEAD.OBJECT k \"HEAD /b/k HTTP/1.1\" 200 - - 5 1 1 \"-\" \"-\" - x\n");
    let (h, _) = exported("access", "b", &(good.clone() + &good.replace("00:00:38 +0000", "00:00:3é +000")));
    assert_eq!(h["notes"]["requests_without_time"], 1, "{h}");
}

/// A request MinIO refuses before it knows what was asked (a bucket name it cannot have, pyarrow's
/// probe `/$extremelyunlikelytoexist$`) is logged with an `api` and no name in it: counted, and
/// the log read on (RC8). A line with no `api` is still no audit entry.
#[test]
fn a_minio_entry_with_no_name_does_not_stop_the_log() {
    let get = r#"{"time":"2026-01-01T00:00:01.000Z","api":{"name":"GetObject","bucket":"b","object":"x","statusCode":200,"tx":5}}"#;
    let none = r#"{"time":"2026-01-01T00:00:00.000Z","trigger":"incoming","api":{"status":"Bad Request","statusCode":400,"rx":0,"tx":305},"requestPath":"/$extremelyunlikelytoexist$"}"#;
    let blank = none.replace(r#""api":{"#, r#""api":{"name":"","#);
    let (h, l) = exported("unnamed", "b", &format!("{none}\n{get}\n{blank}\n"));
    assert_eq!((l.len(), h["notes"]["requests_not_exported:unnamed"].as_u64()), (3, Some(2)), "{h}");
    let d = crate::common::tmpdir("trace-state", "no-api");
    std::fs::write(d.join("t"), format!("{get}\n{{\"time\":\"x\"}}\n")).unwrap();
    let o = tool(&["metrics", s(&d.join("t")), "--root", "b"]);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("line 2: no api"), "{o:?}");
}

#[test]
fn clock_times_run_on_past_midnight() {
    let times = |tag: &str, at: &[&str]| -> Vec<i64> {
        let t: String = at.iter().map(|t| format!("1 {t} access(\"/d/a\", F_OK) = 0 <0.000010>\n")).collect();
        exported(tag, "/d", &t).1.iter().map(|e| e["t"].as_i64().unwrap() / 1_000_000).collect()
    };
    assert_eq!(times("midnight", &["23:59:59.900000", "00:00:00.100000", "12:00:00.000000", "23:59:59.900000", "00:00:00.900000"]), [0, 200, 43_200_100, 86_400_000, 86_401_000]);
    // lines a little out of order, on either side of it, and at the trace's very start
    assert_eq!(times("disorder", &["23:59:59.900000", "23:59:59.800000", "00:00:00.100000", "23:59:59.950000", "00:00:00.050000", "00:00:00.200000"]), [100, 0, 300, 150, 250, 400]);
    assert_eq!(times("start", &["00:00:00.100000", "23:59:59.900000", "00:00:00.300000"]), [200, 0, 400]);
    // a clock set back an hour, and a quiet half day, are what they say
    assert_eq!(times("back", &["03:00:00", "02:00:00", "16:00:00"]), [3_600_000, 0, 50_400_000]);
    // times since the epoch, as the capture has, are never moved
    assert_eq!(times("epoch", &["1700092799.900000", "1700006400.000000"]), [86_399_900, 0]);
}

/// A name another process found before the call that makes it returned is that call's where a call was told
/// before that nothing is there, and its line is written before the one that found it (RC10): a file handed
/// over by a rename to a process that polls for it was in no list, and no tree served its replay. Each
/// case's calls, `creates`, whether the name is one the run needs absent, and the line the maker's is before.
#[test]
fn a_name_found_before_the_call_that_makes_it_returned_is_the_traces() {
    let made = |s: &str| [s, "1 close(3</d/t>) = 0"].map(str::to_string).to_vec();
    let tmp = made(r#"1 openat(AT_FDCWD</d>, "t", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/t>"#);
    let none = r#"2 stat("/d/q", 0x7ffe) = -1 ENOENT (No such file or directory)"#;
    let there = r#"2 stat("/d/q", {st_mode=S_IFREG|0644, st_size=5, ...}) = 0"#;
    let empty = r#"2 stat("/d/q", {st_mode=S_IFREG|0644, st_size=0, ...}) = 0"#;
    let (ren, done) = (r#"1 rename("/d/t", "/d/q" <unfinished ...>"#, "1 <... rename resumed>) = 0");
    let (mk, mkd) = (r#"1 mkdir("/d/q", 0755 <unfinished ...>"#, "1 <... mkdir resumed>) = 0");
    let (cr, crd) = (r#"1 openat(AT_FDCWD</d>, "q", O_WRONLY|O_CREAT|O_TRUNC, 0644 <unfinished ...>"#, "1 <... openat resumed>) = 3</d/q>");
    let (ap, excl) = (cr.replace("O_TRUNC", "O_APPEND"), cr.replace("O_TRUNC", "O_EXCL"));
    let open = [r#"2 openat(AT_FDCWD</d>, "q", O_RDONLY) = 4</d/q>"#, r#"2 read(4</d/q>, ""..., 8192) = 5"#, "2 close(4</d/q>) = 0"];
    let with = |pre: &[String], rest: &[&str]| pre.iter().map(String::as_str).chain(rest.iter().copied()).map(str::to_string).collect::<Vec<_>>();
    let dir = [r#"1 mkdir("/d/t", 0755) = 0"#, r#"1 openat(AT_FDCWD</d>, "t/x", O_WRONLY|O_CREAT, 0644) = 3</d/t/x>"#, "1 close(3</d/t/x>) = 0"].map(str::to_string);
    let (nx, x) = (none.replace("/q", "/q/x"), there.replace("/q", "/q/x"));
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, Vec<String>, &[&str], Option<&str>)> = vec![
        ("a rename", with(&tmp, &[&[none, ren, there, done], &open[..]].concat()), &["t", "q"], Some("stat")),
        ("a rename, the file opened too", with(&tmp, &[none, ren, there, open[0], done, open[1], open[2]]), &["t", "q"], Some("stat")),
        ("a rename found by an open", with(&tmp, &[none, ren, open[0], done, open[1], open[2]]), &["t", "q"], Some("open")),
        ("two that found it", with(&tmp, &[none, ren, there, &there.replace("2 ", "3 "), done]), &["t", "q"], Some("stat")),
        ("a mkdir", with(&[], &[none, mk, empty, mkd]), &["q"], Some("stat")),
        ("a mkdir another was refused for too", with(&[], &[none, mk, empty, r#"3 mkdir("/d/q", 0755) = -1 EEXIST (File exists)"#, mkd]), &["q"], Some("stat")),
        ("an open that truncates", with(&[], &[none, cr, empty, crd, "1 close(3</d/q>) = 0"]), &["q"], Some("stat")),
        ("an open with O_EXCL", with(&[], &[none, &excl, empty, crd]), &["q"], Some("stat")),
        ("a directory of the trace's", with(&dir, &[none, ren, there, &x, done]), &["t", "t/x", "q", "q/x"], Some("stat")),
        ("a file in one, polled for itself", with(&dir, &[&nx, ren, &x, done]), &["t", "t/x", "q", "q/x"], Some("stat")),
        ("another rename in flight", with(&tmp, &[none, r#"4 rename("/d/a", "/d/b" <unfinished ...>"#, ren, there, done, "4 <... rename resumed>) = 0"]), &["t", "q"], Some("stat")),
        ("made again", with(&tmp, &[none, ren, there, done, r#"2 unlink("/d/q") = 0"#, &tmp[0], &tmp[1], ren, there, done]), &["t", "q"], Some("stat")),
        ("nothing said so, in a directory the trace made", with(&[r#"1 mkdir("/d/q", 0755) = 0"#.to_string()], &[r#"1 mkdir("/d/q/x", 0755 <unfinished ...>"#, &x, mkd]), &["q", "q/x"], Some("stat")),
        ("one that looks at it begun before it was made, and told after", with(&[], &[none, cr, r#"2 stat("/d/q",  <unfinished ...>"#, crd, "2 <... stat resumed>{st_mode=S_IFREG|0644, st_size=0, ...}) = 0"]), &["q"], Some("stat")),
        ("one that renames it", with(&tmp, &[none, ren, r#"2 rename("/d/q", "/d/w" <unfinished ...>"#, done, "2 <... rename resumed>) = 0"]), &["t", "q", "w"], Some("rename")),
        ("found before another removed it, and told after", with(&tmp, &[&ren.replace(" <unfinished ...>", ") = 0"), r#"2 stat("/d/q",  <unfinished ...>"#, r#"3 rename("/d/q", "/d/w") = 0"#, "2 <... stat resumed>{st_mode=S_IFREG|0644, st_size=5, ...}) = 0", none]), &["t", "q", "w"], Some("stat")),
        ("so opened", with(&tmp, &[&ren.replace(" <unfinished ...>", ") = 0"), r#"2 openat(AT_FDCWD</d>, "q", O_RDONLY <unfinished ...>"#, r#"3 unlink("/d/q") = 0"#, "2 <... openat resumed>) = 4</d/q>", open[1], open[2]]), &["t", "q"], Some("open")),
        // as before, for what was there may be a person's
        ("looked at before it was not there", with(&[], &[cr, r#"2 stat("/d/q",  <unfinished ...>"#, &none.replace("2 ", "3 "), crd, "2 <... stat resumed>{st_mode=S_IFREG|0644, st_size=0, ...}) = 0"]), &[], None),
        ("nothing said it was not there", with(&tmp, &[ren, there, done]), &["t"], None),
        ("shown there before", with(&tmp, &[there, none, ren, there, done]), &["t"], None),
        ("found before the rename began", with(&tmp, &[none, there, ren, done]), &["t"], None),
        ("the rename refused", with(&tmp, &[none, ren, there, "1 <... rename resumed>) = -1 EACCES (Permission denied)"]), &["t"], None),
        ("bytes an open cannot have written", with(&[], &[none, cr, there, crd]), &[], None),
        ("an open that appends", with(&[], &[none, &ap, empty, crd]), &[], None),
        ("one that makes or keeps", with(&[], &[none, &cr.replace("|O_TRUNC", ""), empty, crd]), &[], None),
        ("another rename to it in flight", with(&tmp, &[none, r#"4 rename("/d/a", "/d/q" <unfinished ...>"#, ren, there, done]), &["t"], None),
        ("another of the directory it is in", with(&tmp, &[none, r#"4 rename("/d/a", "/d" <unfinished ...>"#, ren, there, done]), &["t"], None),
        ("lost events", with(&tmp, &["--- aeiou: 3 event(s) lost", none, ren, there, done]), &["t"], None),
        ("a ring", with(&tmp, &["1 io_uring_setup(64, 0x7ffe) = 5", none, ren, there, done]), &["t"], None),
        ("removed meanwhile", with(&tmp, &[none, ren, there, r#"2 unlink("/d/q") = 0"#, done]), &["t"], None),
        ("what it renames seen meanwhile", with(&tmp, &[none, ren, there, &there.replace("/q", "/t"), done]), &["t"], None),
        ("its own source a person's", with(&[], &[none, ren, there, done]), &[], Some("stat")),
    ];
    for (name, calls, creates, before) in cases {
        let (h, l) = exported("found", "/d", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
        assert_eq!(h["creates"], json!(creates), "{name}: {h}");
        assert!(h.get("in_doubt").is_none(), "{name}: {h}");
        let moved = match name { "its own source a person's" => json!(["q"]), "another rename in flight" => json!(["b"]), _ => Value::Null };
        assert_eq!(h.get("moved_to").unwrap_or(&Value::Null), &moved, "{name}: {h}");
        let maker = |e: &Value| e["ret"].is_null() && (e["to"] == "q" || e["path"] == "q" && (e["op"] == "mkdir" || e["op"] == "open" && e["flags"].to_string().contains("CREAT")));
        let under = |e: &Value| e["path"].as_str().is_some_and(|p| p == "q" || p == "q/x") && e["ret"].is_null();
        let (m, f) = (l.iter().rposition(maker), l.iter().rposition(|e| under(e) && !maker(e) && Some(e["op"].as_str().unwrap()) == before));
        match before {
            Some(_) => assert!(m.unwrap() < f.unwrap() && (under(&l[m.unwrap() + 1]) || name.starts_with("one that")), "{name}: {l:#?}"),
            None => assert!(m.is_none_or(|m| l[m + 1..].iter().all(|e| !under(e))) || name.starts_with("looked"), "{name}: {l:#?}"),
        }
        let gone = l.iter().position(|e| e["ret"].is_null() && (e["op"] == "unlink" || e["op"] == "rename") && e["path"] == "q");
        assert!(name == "made again" || name.starts_with("removed") || gone.is_none_or(|g| f.is_none_or(|f| f <= g)), "{name}: {l:#?}");
        // every lane's lines in the order of their calls, and the opens' ids in that of the lines
        let ids: Vec<i64> = l.iter().filter(|e| e["op"] == "open").map(|e| e["fd"].as_i64().unwrap()).collect();
        assert!(ids.iter().enumerate().all(|(i, id)| i as i64 == *id), "{name}: {ids:?}");
        for lane in 0..5 {
            let t: Vec<i64> = l.iter().filter(|e| e["lane"] == lane).map(|e| e["t"].as_i64().unwrap()).collect();
            assert!(t.is_sorted(), "{name}: {t:?}");
        }
    }
}

/// What is at a name is taken for the trace's, where a call that looked at it or moved it overlapped the one that
/// made it, only where nothing of a person's can have been there (RC10's own fix listed them): not once a rename
/// brought such a thing to the name, or to a directory above it, though a call was told before that nothing is
/// there or the directory is the trace's; nor for an open that keeps what it finds.
#[test]
fn a_persons_file_is_not_the_traces_by_a_call_told_earlier_that_none_was_there() {
    let none = |n: &str| format!(r#"1 stat("/d/{n}", 0x7ffe) = -1 ENOENT (No such file or directory)"#);
    let mv = |lane: u32, a: &str, b: &str| format!(r#"{lane} rename("/d/{a}", "/d/{b}") = 0"#);
    let excl = |n: &str| format!(r#"1 openat(AT_FDCWD</d>, "{n}", O_WRONLY|O_CREAT|O_EXCL, 0644) = 3</d/{n}>"#);
    let [mvs, mvd] = ["2 rename(\"/d/SLOT\", \"/d/done\" <unfinished ...>", "2 <... rename resumed>) = 0"];
    let taken = |n: &str| mvs.replace("SLOT", n);
    let mk = |n: &str| format!(r#"1 mkdir("/d/{n}", 0755) = 0"#);
    for (name, calls, creates, moved) in [
        ("a name a person's file was moved to", vec![none("slot"), mv(1, "mine", "slot"), taken("slot"), excl("slot"), mvd.into()], json!([]), json!(["slot", "done"])),
        ("one in a directory the trace made", vec![mk("w"), mv(1, "mine", "w/slot"), taken("w/slot"), excl("w/slot"), mvd.into()], json!(["w"]), json!(["w/slot", "done"])),
        ("one in a directory moved there", vec![none("x"), none("x/f"), mv(1, "dir", "x"), taken("x/f"), excl("x/f"), mvd.into()], json!([]), json!(["x", "done"])),
        ("one moved on with the directory it is in", vec![mk("w"), mv(1, "mine", "w/f"), mv(1, "w", "v"), taken("v/f"), excl("v/f"), mvd.into()], json!(["w", "v"]), json!(["w/f", "done"])),
        ("shown there since by another program", vec![none("slot"), r#"3 stat("/d/slot", {st_mode=S_IFREG|0644, st_size=5, ...}) = 0"#.into(), taken("slot"), excl("slot"), mvd.into()], json!([]), json!(["done"])),
        ("moved there by a rename in flight", vec![none("slot"), r#"4 rename("/d/mine", "/d/slot" <unfinished ...>"#.into(), taken("slot"), excl("slot"), mvd.into()], json!([]), json!(["done"])),
        ("taken away by a call begun before the trace made it", vec![none("slot"), taken("slot"), excl("slot"), mvd.into()], json!([]), json!(["done"])),
        ("the trace's own, told so", vec![none("slot"), excl("slot").replace(") = 3</d/slot>", " <unfinished ...>"), taken("slot"), "1 <... openat resumed>) = 3</d/slot>".into(), mvd.into()], json!(["slot", "done"]), Value::Null),
    ] {
        let h = exported_only("strange", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
        assert_eq!((h["creates"].clone(), h["moved_to"].clone()), (creates, moved), "{name}: {h}");
    }
    // a log another program made since: 500 bytes no call of the trace's wrote
    let (app, appd) = (r#"2 openat(AT_FDCWD</d>, "log", O_WRONLY|O_CREAT|O_APPEND, 0644 <unfinished ...>"#, "2 <... openat resumed>) = 3</d/log>");
    let (w, c) = (r#"2 write(3</d/log>, ""..., 2) = 2"#, "2 close(3</d/log>) = 0");
    let none = none("log");
    for (name, calls) in [
        ("a stat begun before", vec![&none, r#"1 stat("/d/log",  <unfinished ...>"#, app, appd, r#"1 <... stat resumed>{st_mode=S_IFREG|0644, st_size=500, ...}) = 0"#, w, c]),
        ("an access", vec![&none, app, r#"1 access("/d/log", F_OK) = 0"#, appd, w, c]),
        ("one that reads it", vec![&none, app, r#"1 openat(AT_FDCWD</d>, "log", O_RDONLY) = 4</d/log>"#, r#"1 read(4</d/log>, ""..., 4096) = 500"#, appd, w, c]),
    ] {
        for flags in ["O_WRONLY|O_CREAT|O_APPEND", "O_WRONLY|O_CREAT", "O_RDWR|O_CREAT|O_CLOEXEC"] {
            let calls: Vec<String> = calls.iter().map(|l| l.replace("O_WRONLY|O_CREAT|O_APPEND", flags)).collect();
            let h = exported_only("log", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
            assert_eq!(h["creates"], json!([]), "{name}, {flags}: {h}");
        }
    }
}

/// A rename told of after another process had made the name anew, or after the name it brought something to was
/// moved on, still moved what was there before (RC10): `mv out out.old` that returns after another's `mkdir out`
/// left `out/result.txt`, the person's, in `creates`, and the refusal advised the option that removes it.
#[test]
fn a_rename_that_returns_after_its_name_was_made_again_moved_what_was_there_before() {
    let file = |n: &str, flags: &str| format!(r#"2 openat(AT_FDCWD</d>, "{n}", O_WRONLY|O_CREAT|{flags}, 0644) = 3</d/{n}>"#);
    let there = r#"2 mkdir("/d/out", 0755) = -1 EEXIST (File exists)"#.to_string();
    let mk = |n: &str| format!(r#"2 mkdir("/d/{n}", 0755) = 0"#);
    let begin = |lane: u32, a: &str, b: &str| format!(r#"{lane} rename("/d/{a}", "/d/{b}" <unfinished ...>"#);
    let end = |lane: u32| format!("{lane} <... rename resumed>) = 0");
    let mv = |lane: u32, a: &str, b: &str| format!(r#"{lane} rename("/d/{a}", "/d/{b}") = 0"#);
    let result = file("out/result.txt", "O_TRUNC");
    for (name, calls, creates, moved) in [
        ("put aside and made anew", vec![there.clone(), begin(1, "out", "old"), mk("out"), end(1), result.clone()], json!([]), json!(["old"])),
        ("not shown there before", vec![begin(1, "out", "old"), mk("out"), end(1), result.clone()], json!([]), json!(["old"])),
        ("made in before it is told", vec![there.clone(), begin(1, "out", "old"), mk("out"), result.clone(), end(1)], json!([]), json!(["old"])),
        ("the trace's own, put aside", vec![mk("out"), begin(1, "out", "old"), mk("out"), end(1), result], json!(["out", "old", "out/result.txt"]), Value::Null),
        ("a person's file brought, moved on, and told last", vec![begin(3, "mine", "slot"), file("slot", "O_EXCL"), mv(1, "slot", "done"), end(3)], json!([]), json!(["done", "slot"])),
        ("the trace's own so brought", vec![file("t", "O_EXCL"), begin(3, "t", "slot"), file("slot", "O_EXCL"), mv(1, "slot", "done"), end(3)], json!(["t", "slot", "done"]), Value::Null),
        ("one brought, and moved on twice", vec![begin(3, "mine", "slot"), file("slot", "O_EXCL"), mv(1, "slot", "done"), mv(1, "done", "last"), end(3)], json!(["done"]), json!(["last", "slot"])),
        ("one moved on with the directory it was brought to", vec![mk("w"), begin(3, "mine", "w/f"), mv(1, "w", "v"), mv(1, "v/f", "x"), end(3)], json!(["w", "v"]), json!(["x", "w/f"])),
        ("a job two workers took, the loser told last", vec![file("job", "O_TRUNC"), begin(3, "job", "run"), mv(1, "job", "run"), mv(1, "run", "done"), "3 <... rename resumed>) = -1 ENOENT (No such file or directory)".into()], json!(["job", "run", "done"]), Value::Null),
        ("one not cut by what made it", vec![there.replace("/out", "/job").replace("mkdir", "stat").replace(", 0755", ", 0x7ffe").replace("EEXIST (File exists)", "ENOENT (No such file or directory)"), file("job", "O_NOCTTY"), begin(3, "job", "run"), mv(1, "job", "run"), mv(1, "run", "done"), "3 <... rename resumed>) = -1 ENOENT (No such file or directory)".into()], json!(["job", "run", "done"]), Value::Null),
        ("a person's the trace put back, two workers after it", vec![begin(3, "mine", "run"), mv(1, "mine", "run"), mv(1, "run", "done"), "3 <... rename resumed>) = -1 ENOENT (No such file or directory)".into()], json!([]), json!(["run", "done"])),
        ("one brought, and moved on over a person's", vec![r#"4 stat("/d/done", {st_mode=S_IFREG|0644, st_size=3, ...}) = 0"#.into(), begin(3, "mine", "slot"), file("slot", "O_EXCL"), mv(1, "slot", "done"), end(3)], json!([]), json!(["slot"])),
        ("one brought over what the trace brings", vec![file("t", "O_EXCL"), begin(1, "t", "slot"), mv(2, "mine", "slot"), end(1), mv(2, "slot", "done")], json!(["t"]), json!(["slot", "done"])),
        ("one brought over a directory just made", vec![r#"1 mkdir("/d/w", 0755 <unfinished ...>"#.into(), mv(2, "mine", "w"), "1 <... mkdir resumed>) = 0".into(), mv(2, "w", "done")], json!([]), json!(["w", "done"])),
    ] {
        let h = exported_only("aside", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
        assert_eq!((h["creates"].clone(), h["moved_to"].clone()), (creates, moved), "{name}: {h}");
    }
    // a log in doubt, brought by a rename told last and moved on meanwhile, takes its doubt along
    let calls = [file("log", "O_APPEND"), file("e", "O_EXCL"), begin(3, "log", "e"), mv(1, "e", "t"), end(3)];
    let h = exported_only("aside", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
    assert_eq!((&h["creates"], &h["in_doubt"]), (&json!([]), &json!(["log", "e", "t"])), "{h}");
    // renames in flight together may return in any order: a person's file that came down the chain is never listed
    fn orders(of: Vec<usize>) -> Vec<Vec<usize>> {
        let rest = |i: usize| of.iter().copied().filter(move |k| *k != i).collect();
        if of.is_empty() { vec![vec![]] } else { of.iter().flat_map(|i| orders(rest(*i)).into_iter().map(move |o| [vec![*i], o].concat())).collect() }
    }
    for n in [3, 4] {
        let names = ["mine", "a", "b", "c", "d"];
        for order in orders((0..n).collect()) {
            let mut calls: Vec<String> = names[1..n].iter().map(|k| file(k, "O_EXCL")).collect();
            calls.extend((0..n).map(|i| begin(i as u32 + 2, names[i], names[i + 1])));
            calls.extend(order.iter().map(|i| end(*i as u32 + 2)));
            let h = exported_only("chain", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
            assert!(!h["creates"].as_array().unwrap().contains(&json!(names[n])), "{order:?}: {h}");
        }
    }
}

/// Two names exchanged hold each other's: what the trace made at the one is no longer there, and a person's
/// directory may be (RC10: `cur.new/a` stayed in `creates`, and a replay with the option on the tree the program
/// left removed the person's file of that name). Where both are the trace's, nothing of a person's is at either.
#[test]
fn what_two_exchanged_names_hold_is_in_doubt_unless_both_are_the_traces() {
    let mk = |n: &str| format!(r#"1 mkdir("/d/{n}", 0755) = 0"#);
    let file = |n: &str| format!(r#"1 openat(AT_FDCWD</d>, "{n}", O_WRONLY|O_CREAT|O_TRUNC, 0644) = 3</d/{n}>"#);
    let swap = |a: &str, b: &str| format!(r#"1 renameat2(AT_FDCWD</d>, "{a}", AT_FDCWD</d>, "{b}", RENAME_EXCHANGE) = 0"#);
    let mv = |a: &str, b: &str| format!(r#"1 rename("/d/{a}", "/d/{b}") = 0"#);
    let read = |n: &str| format!(r#"1 openat(AT_FDCWD</d>, "{n}", O_RDONLY) = 3</d/{n}>"#);
    for (name, calls, creates, doubt, moved) in [
        ("a person's directory", vec![mk("new"), file("new/a"), swap("new", "cur")], json!([]), json!(["new", "new/a"]), Value::Null),
        ("the other way about", vec![mk("new"), file("new/a"), swap("cur", "new")], json!([]), json!(["new", "new/a"]), Value::Null),
        ("written to since", vec![mk("new"), swap("new", "cur"), file("new/a"), file("cur/b")], json!([]), json!(["new", "new/a", "cur/b"]), Value::Null),
        ("brought there since", vec![mk("t"), swap("new", "cur"), mv("t", "cur")], json!(["t"]), json!(["cur"]), Value::Null),
        ("put aside since", vec![mk("new"), file("new/a"), swap("new", "cur"), mv("new", "old")], json!([]), json!(["new"]), json!(["old"])),
        ("both the trace's", vec![mk("new"), file("new/a"), mk("cur"), swap("new", "cur")], json!(["new", "new/a", "cur"]), Value::Null, Value::Null),
        ("both the trace's, a person's file on its way to one", vec![file("new"), file("cur"), r#"2 rename("/d/mine", "/d/new" <unfinished ...>"#.into(), swap("new", "cur"), "2 <... rename resumed>) = 0".into()], json!([]), json!(["cur"]), json!(["new"])),
        ("one the trace's, with a person's file in it", vec![mk("new"), mk("cur"), mv("mine", "cur/a"), file("new/a"), swap("new", "cur")], json!([]), json!(["new", "cur", "new/a"]), json!(["cur/a"])),
        // (a name read before is the application's data, and must be there)
        ("a person's file read before, and written after", vec![read("cur"), file("new"), swap("new", "cur"), file("cur")], json!([]), json!(["new"]), Value::Null),
        ("one in a person's directory read before", vec![read("cur/a"), mk("new"), file("new/a"), swap("new", "cur"), file("cur/a"), file("cur/b")], json!([]), json!(["new", "new/a", "cur/b"]), Value::Null),
        ("two of a person's, one found after", vec![swap("x", "y"), r#"1 mkdir("/d/x", 0755) = -1 EEXIST (File exists)"#.into(), file("x")], json!([]), Value::Null, Value::Null),
        ("two of a person's, and nothing told of it", vec![swap("x", "y"), file("x")], json!([]), json!(["x"]), Value::Null),
        ("refused", vec![mk("new"), swap("new", "cur").replace("= 0", "= -1 ENOENT (No such file or directory)")], json!(["new"]), Value::Null, Value::Null),
        ("moved on before the exchange is told", vec![mk("new"), swap("new", "cur").replace("1 ", "2 ").replace(") = 0", " <unfinished ...>"), mv("new", "old"), "2 <... renameat2 resumed>) = 0".into()], json!([]), json!(["new"]), json!(["old"])),
    ] {
        let h = exported_only("swap", &strace(&calls.iter().map(String::as_str).collect::<Vec<_>>()));
        let of = |k: &str| h.get(k).cloned().unwrap_or_default();
        assert_eq!((of("creates"), of("in_doubt"), of("moved_to")), (creates, doubt, moved), "{name}: {h}");
    }
}

/// A call that changes nothing in a file, before the read that shows its bytes, does not hide whose they are
/// (RC11): bash's `exec 9<>counter; read -u 9 n` and perl's `sysopen` ask TCGETS first, and the person's
/// counter was in `creates`, which `--clean-namespaces` removes.
#[test]
fn a_call_that_changes_nothing_does_not_hide_whose_a_file_is() {
    let rdwr = r#"1 openat(AT_FDCWD</d>, "/d/a", O_RDWR|O_CREAT, 0666) = 3</d/a>"#;
    let (read, none_read) = (r#"1 read(3</d/a>, ""..., 4096) = 4096"#, r#"1 read(3</d/a>, "", 4096) = 0"#);
    let (a, none) = (json!(["a"]), json!([]));
    for (call, hides) in [
        ("1 ioctl(3</d/a>, TCGETS, 0x7ffc0) = -1 ENOTTY (Inappropriate ioctl for device)", false),
        ("1 ioctl(3</d/a>, SNDCTL_TMR_TIMEBASE or TCGETS, 0x7ffc0) = -1 ENOTTY (Inappropriate ioctl for device)", false),
        ("1 ioctl(3</d/a>, FIOCLEX) = 0", false),
        ("1 ioctl(3</d/a>, FIONREAD, [4096]) = 0", false),
        ("1 ioctl(3</d/a>, FS_IOC_GETFLAGS, [FS_EXTENT_FL]) = 0", false),
        ("1 ftruncate(3</d/a>, -1) = -1 EINVAL (Invalid argument)", false),
        ("1 fallocate(3</d/a>, 0, 0, 4096) = -1 EOPNOTSUPP (Operation not supported)", false),
        // what may have put the bytes there
        ("1 ftruncate(3</d/a>, 4096) = 0", true),
        ("1 fallocate(3</d/a>, 0, 0, 4096) = 0", true),
        ("1 fallocate(3</d/a>, 0, 0, 1048576) = -1 ENOSPC (No space left on device)", true),
        ("1 ioctl(3</d/a>, BTRFS_IOC_CLONE or FICLONE, 5</x/b>) = 0", true),
        ("1 ioctl(3</d/a>, _IOC(_IOC_WRITE, 0x94, 0x9, 0x4), 0x7ffc0) = 0", true),
    ] {
        let h = exported_only("asks", &strace(&[rdwr, call, read]));
        assert_eq!((&h["creates"], &h["in_doubt"]), (if hides { &a } else { &none }, &Value::Null), "{call}: {h}");
        // the trace's own, empty as it was opened, is so still
        let h = exported_only("asks", &strace(&[rdwr, none_read, call, r#"1 pwrite64(3</d/a>, ""..., 10, 0) = 10"#, r#"1 pread64(3</d/a>, ""..., 10, 0) = 10"#]));
        assert_eq!((&h["creates"], &h["in_doubt"]), (&a, &Value::Null), "{call}: {h}");
    }
}

/// A call in flight that only looks, by whatever name and at whatever path, or maps and unmaps memory, puts no
/// log in doubt (RC11): `stat`, `access`, and `execve` name no descriptor, and one rank's import of a module
/// left another's log, there before, in doubt. One that may put bytes or a file there does as before.
#[test]
fn a_call_in_flight_that_only_looks_casts_no_doubt() {
    let app = r#"1 openat(AT_FDCWD</d>, "r.log", O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC, 0666) = 3</d/r.log>"#;
    let write = r#"1 write(3</d/r.log>, ""..., 10) = 10"#;
    let (none, log) = (json!([]), json!(["r.log"]));
    for (begun, ended, doubt) in [
        (r#"stat("/usr/lib/x.py", "#, "{st_mode=S_IFREG|0644, st_size=5, ...}) = 0", false),
        (r#"lstat("/usr/lib/x.py", "#, "{st_mode=S_IFREG|0644, st_size=5, ...}) = 0", false),
        (r#"stat("/d/r.log", "#, "{st_mode=S_IFREG|0644, st_size=13, ...}) = 0", false),
        (r#"access("/etc/ld.so.preload", R_OK"#, ") = -1 ENOENT (No such file or directory)", false),
        (r#"faccessat2(-1, "/d/r.log", R_OK, 0"#, ") = 0", false),
        (r#"execve("/usr/bin/ls", ["ls"], 0x7ffc0 /* 9 vars */"#, ") = 0", false),
        (r#"readlink("/usr", "#, "0x7ffc0, 1023) = -1 EINVAL (Invalid argument)", false),
        (r#"chdir("/usr""#, ") = 0", false),
        (r#"statfs("/usr", "#, "{f_type=EXT2_SUPER_MAGIC}) = 0", false),
        (r#"lgetxattr("/d/r.log", "security.selinux", "#, "0x7ffc0, 255) = -1 ENODATA (No data available)", false),
        ("dup2(5</d/r.log>, 1", ") = 1</d/r.log>", false),
        ("ioctl(5</d/r.log>, FIOCLEX", ") = 0", false),
        ("mmap(NULL, 8192, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0", ") = 0x7f0000000000", false),
        ("munmap(0x7f0000000000, 46468", ") = 0", false),
        ("madvise(0x7f0000000000, 8368128, MADV_DONTNEED", ") = 0", false),
        ("madvise(0x7f0000000000, 8368128, MADV_HUGEPAGE", ") = 0", false),
        ("mremap(0x7f0000000000, 135168, 266240, MREMAP_MAYMOVE", ") = 0x7f0000100000", false),
        (r#"write(5</d/r.log>, ""..., 13"#, ") = 13", true),
        ("ftruncate(5</d/r.log>, 13", ") = 0", true),
        (r#"truncate("/d/r.log", 13"#, ") = 0", true),
        ("ioctl(5</d/r.log>, BTRFS_IOC_CLONE or FICLONE, 6</x/b>", ") = 0", true),
        (r#"rename("/d/x", "/d/r.log""#, ") = -1 ENOENT (No such file or directory)", true),
        (r#"link("/d/x", "/d/r.log""#, ") = -1 EEXIST (File exists)", true),
        (r#"unlink("/d/r.log""#, ") = 0", true),
        ("madvise(0x7f0000000000, 4096, MADV_REMOVE", ") = 0", true),
        ("madvise(0x7f0000000000, 4096, MADV_FREE", ") = 0", true),
        ("msync(0x7f0000000000, 4096, MS_SYNC", ") = 0", true),
    ] {
        let name = begun.split('(').next().unwrap();
        let (b, e) = (format!("2 {begun} <unfinished ...>"), format!("2 <... {name} resumed>{ended}"));
        let h = exported_only("looks", &strace(&[app, &b, "1 lseek(3</d/r.log>, 0, SEEK_END) = 13", &e, write]));
        assert_eq!((&h["creates"], h.get("in_doubt").unwrap_or(&none)), (&none, if doubt { &log } else { &none }), "{begun}: {h}");
    }
}

/// Under strace a log appended to is in doubt where an `io_uring` of the program's may have done I/O, and not
/// where its ring did none (RC10); and where the trace shows the log's size, the header has the one it had
/// before the trace's first write (Node and torchrun open a ring for epoll's sake, and no tree served).
#[test]
fn a_ring_casts_doubt_only_where_it_may_have_written_and_the_size_before_is_told() {
    let set = |flags: &str| format!("2 io_uring_setup(256, {{flags={flags}, sq_thread_cpu=0, sq_thread_idle=0, sq_entries=256}}) = 5<anon_inode:[io_uring]>");
    let plain = set("IORING_SETUP_NO_SQARRAY");
    let enter = |n: i64| format!("2 io_uring_enter(5<anon_inode:[io_uring]>, {n}, {n}, IORING_ENTER_GETEVENTS, NULL, 0) = {n}");
    let log = [
        r#"1 openat(AT_FDCWD</d>, "log", O_WRONLY|O_CREAT|O_APPEND, 0666) = 3</d/log>"#, r#"1 write(3</d/log>, ""..., 6) = 6"#, "1 close(3</d/log>) = 0",
        r#"1 openat(AT_FDCWD</d>, "log", O_RDONLY) = 3</d/log>"#, "1 fstat(3</d/log>, {st_mode=S_IFREG|0644, st_size=10, ...}) = 0", r#"1 read(3</d/log>, ""..., 8192) = 10"#, "1 close(3</d/log>) = 0",
    ];
    for (name, ring, doubt) in [
        ("none", vec![], false),
        ("a ring nothing was submitted to", vec![plain.clone()], false),
        ("one only waited on", vec![plain.clone(), enter(0)], false),
        ("one refused", vec!["2 io_uring_setup(256, 0x7ffe) = -1 EPERM (Operation not permitted)".to_string()], false),
        ("one submitted to", vec![plain.clone(), enter(2)], true),
        ("one being submitted to", vec![plain.clone(), enter(1).replace(") = 1", " <unfinished ...>")], true),
        ("one the kernel polls", vec![set("IORING_SETUP_SQPOLL|IORING_SETUP_NO_SQARRAY")], true),
        ("one whose flags are not told", vec!["2 io_uring_setup(256, 0x7ffe) = 5<anon_inode:[io_uring]>".to_string()], true),
    ] {
        let (h, _) = exported("rings", "/d", &strace(&ring.iter().map(String::as_str).chain(log).collect::<Vec<_>>()));
        let (lists, sizes) = if doubt { (json!(["log"]), json!({"log": 4})) } else { (Value::Null, Value::Null) };
        assert_eq!((&h["creates"], &h["in_doubt"], &h["in_doubt_sizes"]), (&json!([]), &lists, &sizes), "{name}: {h}");
    }
    let (on, end) = (enter(2), |n: i64| format!("1 lseek(3</d/log>, 0, SEEK_END) = {n}"));
    for (name, calls, sizes) in [
        ("by an lseek before the write", vec![log[0], &end(23), log[1], log[2]], json!({"log": 23})),
        ("again and again", vec![log[0], &end(23), log[1], log[2], log[0], &end(29), log[1], log[2]], json!({"log": 23})),
        ("two that do not agree", vec![log[0], &end(23), log[1], log[2], log[0], &end(30), log[1], log[2]], Value::Null),
        ("by a read shorter than asked for", vec![log[0], log[1], log[2], log[3], log[5], log[6]], json!({"log": 4})),
        ("a read of all it asked for, that tells no end", vec![log[0], log[1], log[2], log[3], r#"1 read(3</d/log>, ""..., 10) = 10"#, log[6]], Value::Null),
        ("nothing there", vec![log[0], log[1], log[2], log[3], "1 fstat(3</d/log>, {st_mode=S_IFREG|0644, st_size=6, ...}) = 0"], Value::Null),
        ("an append that returned as the size was asked", vec![log[0], r#"2 openat(AT_FDCWD</d>, "log", O_WRONLY|O_APPEND) = 4</d/log>"#, "1 lseek(3</d/log>, 0, SEEK_END <unfinished ...>", r#"2 write(4</d/log>, ""..., 5) = 5"#, "1 <... lseek resumed>) = 23", log[1], &end(34)], json!({"log": 23})),
        ("another writer in flight", vec![log[0], r#"2 openat(AT_FDCWD</d>, "log", O_WRONLY|O_APPEND) = 4</d/log>"#, r#"2 write(4</d/log>, ""..., 5 <unfinished ...>"#, &end(23), log[1], log[2]], Value::Null),
        ("cut", vec![log[0], "1 ftruncate(3</d/log>, 0) = 0", log[1], log[2], log[3], log[4]], Value::Null),
        ("put aside", vec![log[0], &end(23), log[1], log[2], r#"1 rename("/d/log", "/d/log.1") = 0"#], json!({"log": 23})),
    ] {
        let h = exported_only("sizes", &strace(&[&plain, &on].into_iter().map(String::as_str).chain(calls).collect::<Vec<_>>()));
        assert!(h["in_doubt"].to_string().contains("log"), "{name}: {h}");
        assert_eq!(h["in_doubt_sizes"], sizes, "{name}: {h}");
    }
}

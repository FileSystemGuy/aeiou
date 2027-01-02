//! The object engine (`object.rs`, the cargo feature `object`) through the binary: `aeiou
//! datagen` writes a dataset declared `protocol: s3` into a MinIO bucket, the bytes of
//! each object are the bytes the POSIX writer puts in the file of the same name (a multipart
//! upload included), and `aeiou run` reads it back to the dry run's fingerprint, every read
//! returning the computed count; a run writes a namespace into a bucket (uploads, multipart
//! ones included, `rename` as a copy and a `DELETE`, the namespace manifest as an object), its
//! objects the bytes a POSIX run writes, and a second abstract reads it back as its input. The
//! refusals need no server.
//!
//! The tests that need a server start their own MinIO from the binary `TEST_MINIO_BIN` names
//! (CI downloads the pinned release; `runner/REFERENCE.md` §16), and fail, naming it, when it
//! is unset: a Rust test has no skipped state, and one that returned early would pass with
//! nothing tested (its message hidden, as a passing test's output is).

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

pub(crate) const USER: &str = "aeiou";
/// Each server's secret is its own, so a request that reaches another test's server is refused
/// (403), never answered for it.
static SERVERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn tmpdir(tag: &str) -> crate::common::TempDir {
    crate::common::tmpdir("object", tag)
}

/// A committed example with its datasets and namespaces `names` declared `protocol: s3`, as a
/// file in `dir`; when no name is left `posix`, its declared POSIX API and cache mode go too
/// (V19: an API only for a protocol with names).
fn object_variant(example: &str, names: &[&str], dir: &Path) -> PathBuf {
    let mut d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(crate::common::workload_ast(example)).unwrap()).unwrap();
    for n in names {
        if let Some(ns) = d.get_mut("namespaces").and_then(|v| v.get_mut(*n)) {
            ns["protocol"] = "s3".into();
            continue;
        }
        d["datasets"][*n]["protocol"] = "s3".into();
    }
    let all = d.get("datasets").and_then(|v| v.as_object()).map_or(0, |m| m.len()) + d.get("namespaces").and_then(|v| v.as_object()).map_or(0, |m| m.len());
    if names.len() == all {
        let top = d.as_object_mut().unwrap();
        top.remove("posix");
        top.remove("cache");
    }
    let p = dir.join(format!("{example}.object.ast.json"));
    std::fs::write(&p, serde_json::to_string(&d).unwrap()).unwrap();
    p
}

/// A MinIO server on an address of its own and a free port of it, with a directory of its own, killed when dropped.
pub(crate) struct Minio {
    child: Child,
    pub(crate) url: String,
    pub(crate) secret: String,
    _dir: crate::common::TempDir,
}

impl Drop for Minio {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The loopback address of one server, no other's: the process's id in its last two bytes and
/// a count of the process's in its second, so apart from every server of another test's process
/// (nextest runs one a test) but one 65,536 ids away, and from this one's. A free port alone is
/// not enough: two servers can draw one, and started within some 50 ms of each other both stay
/// up on it (`servers_started_at_once_answer_their_own`).
fn server_address() -> String {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let (n, pid) = (N.fetch_add(1, std::sync::atomic::Ordering::Relaxed), std::process::id());
    format!("127.{}.{}.{}", 1 + n % 254, pid >> 8 & 255, pid & 255)
}

/// A MinIO server at `address` and `port`, its console on a port of its own, not yet up.
fn start_minio(bin: &std::ffi::OsStr, address: &str, port: u16, secret: String) -> Minio {
    let dir = tmpdir("minio");
    let child = Command::new(bin)
        .args(["server", dir.to_str().unwrap(), "--address", &format!("{address}:{port}"), "--console-address", &format!("{address}:0"), "--quiet"])
        .env("MINIO_ROOT_USER", USER)
        .env("MINIO_ROOT_PASSWORD", &secret)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("starting MinIO");
    Minio { child, url: format!("http://{address}:{port}"), secret, _dir: dir }
}

pub(crate) fn minio(test: &str) -> Minio {
    let Some(bin) = std::env::var_os("TEST_MINIO_BIN") else {
        panic!("{test}: TEST_MINIO_BIN is not set: it names a MinIO server binary, the pinned release .github/workflows/ci.yml downloads (runner/REFERENCE.md §16)");
    };
    // the free port is released before MinIO binds it, so another program can take it first (no
    // other test's server: `server_address`): MinIO then exits, and is started again on another
    // port. A PUT that the
    // server carried out but whose answer was lost under load is answered 409 when retried:
    // the bucket is there, and with a secret of its own the server can only be this one
    let mut exits = Vec::new();
    for _ in 0..5 {
        let address = server_address();
        let port = TcpListener::bind((address.as_str(), 0)).unwrap().local_addr().unwrap().port();
        let secret = format!("aeiou-secret-{}-{}", std::process::id(), SERVERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let mut m = start_minio(&bin, &address, port, secret);
        let t0 = Instant::now();
        loop {
            let code = Command::new("curl")
                .args(["-s", "-o", "/dev/null", "-w", "%{http_code}", "--aws-sigv4", "aws:amz:us-east-1:s3", "--user", &format!("{USER}:{}", m.secret), "-X", "PUT"])
                .arg(format!("{}/bench", m.url))
                .env_remove("http_proxy")
                .output()
                .unwrap();
            if matches!(String::from_utf8_lossy(&code.stdout).as_ref(), "200" | "409") {
                return m;
            }
            if let Some(status) = m.child.try_wait().unwrap() {
                exits.push(format!("{}: {status}", m.url));
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(30), "MinIO did not come up at {}", m.url);
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    panic!("{test}: MinIO exited at every start: {}", exits.join("; "));
}

/// A request for `path` on the server, signed with the test's credentials; fails on an HTTP error.
pub(crate) fn curl(m: &Minio, path: &str, args: &[&str]) -> Output {
    curl_at(&m.url, &m.secret, path, args)
}

/// `curl` to a server by its URL and secret, for a thread that does not hold its `Minio`.
fn curl_at(url: &str, secret: &str, path: &str, args: &[&str]) -> Output {
    Command::new("curl").args(["-sf", "--aws-sigv4", "aws:amz:us-east-1:s3", "--user", &format!("{USER}:{secret}")]).args(args).arg(format!("{url}{path}")).env_remove("http_proxy").output().unwrap()
}

/// `aeiou` with the store of `m` in its environment (none when `m` is `None`).
fn aeiou(m: Option<&Minio>, args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    for a in args {
        c.arg(a);
        // file_per_sample's old defaults, required since 2026-10-22, before the test's own values
        if (a.ends_with("/file_per_sample.ast.json") || a.ends_with("/file_per_sample.object.ast.json")) && args.first() != Some(&"check") {
            c.args(crate::common::file_per_sample_args());
        }
    }
    c.env_remove("AEIOU_CONFIG");
    for k in ["AWS_ENDPOINT_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "AWS_ALLOW_HTTP"] {
        c.env_remove(k);
    }
    if let Some(m) = m {
        c.env("AWS_ENDPOINT_URL", &m.url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
    }
    c.output().unwrap()
}

/// `npy_per_sample`'s job and GPU values, required since 2026-10-22 (DESIGN_REVIEW §3.78), which
/// a datagen of its corpus is given as a run is.
const NPY_RUN: &[&str] = &["--param", "batch=2", "--param", "workers=1", "--param", "prefetch=2", "--param", "steps=2", "--param", "step_time=0"];

fn ok(o: &Output) -> String {
    let out = String::from_utf8_lossy(&o.stdout).to_string();
    assert!(o.status.success(), "failed:\n{out}\n{}", String::from_utf8_lossy(&o.stderr));
    out
}

fn refused(o: &Output, what: &str) {
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "expected a refusal containing {what:?}; it succeeded:\n{}", String::from_utf8_lossy(&o.stdout));
    assert!(err.contains(what), "expected {what:?} in:\n{err}");
}

fn fingerprint(out: &str) -> String {
    out.lines().find_map(|l| l.strip_prefix("fingerprint ")).map(|s| s.split_whitespace().next().unwrap().to_string()).expect("a fingerprint line")
}

#[test]
fn an_object_dataset_is_written_byte_for_byte_and_read_back_to_the_fingerprint() {
    let m = minio("an_object_dataset_is_written_byte_for_byte_and_read_back_to_the_fingerprint");
    let dir = tmpdir("large");
    let ast = object_variant("npy_per_sample", &["train"], &dir);
    let ast = ast.to_str().unwrap();
    // 20 MiB samples: three parts each (8 + 8 + 4 MiB), read in 1 MiB requests across the seams
    let params = ["--param", "samples=12", "--param", "sample_mean=20971520", "--param", "sample_sd=0", "--param", "steps=2", "--param", "batch=2", "--param", "workers=1", "--param", "prefetch=2", "--param", "step_time=0"];
    let root = dir.join("root");
    let gen = |root: &Path, endpoint: &str| {
        let mut a = vec!["datagen", ast, "--root", root.to_str().unwrap(), "--endpoint", endpoint];
        a.extend(params);
        aeiou(Some(&m), &a)
    };
    let out = ok(&gen(&root, "train=s3://bench/large"));
    assert!(out.contains("s3 engine: object_store 0.14.2 on tokio (epoll sockets)  runtime threads 2"), "{out}");
    assert!(out.contains("at s3://bench/large  id "), "{out}");
    // a dataset is written once: the prefix is not empty now
    refused(&gen(&root, "train=s3://bench/large"), "s3://bench/large is not empty");

    // the POSIX writer's files, from the same definition, are the objects' bytes
    let posix = dir.join("posix");
    let plain = crate::common::workload_ast("npy_per_sample.ast.json");
    let mut a = vec!["datagen", plain.to_str().unwrap(), "--root", posix.to_str().unwrap()];
    a.extend(params);
    ok(&aeiou(None, &a));
    for id in [0, 5, 11] {
        let rel = format!("{:05}/sample_{id:09}.npz", 0);
        let file = std::fs::read(posix.join("train").join(&rel)).unwrap();
        let obj = curl(&m, &format!("/bench/large/{rel}"), &[]);
        assert!(obj.status.success(), "GET {rel}: {}", String::from_utf8_lossy(&obj.stderr));
        assert_eq!(obj.stdout.len(), 20 << 20, "{rel}");
        assert!(obj.stdout == file, "{rel}: the object's bytes differ from the POSIX writer's");
    }
    // the manifest is an object at the prefix's root
    assert!(curl(&m, "/bench/large/.aeiou-dataset.json", &[]).status.success());

    let mut a = vec!["dry-run", ast, "--replicas", "1"];
    a.extend(params);
    let want = fingerprint(&ok(&aeiou(None, &a)));
    let mut a = vec!["run", ast, "--replicas", "1", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/large", "--expect-fingerprint", &want];
    a.extend(params);
    let out = ok(&aeiou(Some(&m), &a));
    assert!(out.contains("fingerprint matches"), "{out}");
    assert!(out.contains("s3://bench/large is an object store: the report's mount counters and the residency sample do not cover it"), "{out}");
    assert!(out.contains("s3 blocking  root") && out.contains("s3 engine: object_store") && !out.contains("cache per-open"), "{out}");
    // the async client: event loops waiting on the engine's answers, with no ring
    let mut a = vec!["run", ast, "--replicas", "1", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/large", "--expect-fingerprint", &want, "--s3", "async"];
    a.extend(params);
    let out = ok(&aeiou(Some(&m), &a));
    assert!(out.contains("fingerprint matches") && out.contains("s3 async  root"), "{out}");
    assert!(out.contains("s3 async is not the abstract's (s3 blocking)"), "{out}");
}

#[test]
fn listings_and_stats_of_prefixes_read_like_directories() {
    let m = minio("listings_and_stats_of_prefixes_read_like_directories");
    let dir = tmpdir("small");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let ast = ast.to_str().unwrap();
    // four directories of 1300 files, walked by `stat` and `readdir` at startup (the counts are
    // checked against the definition, so the manifest object is not counted), and a header read
    // of 1 MiB past every file's end: a short read, then a read of nothing
    let params = ["--param", "samples=5200", "--param", "steps=6", "--param", "workers=2", "--param", "step_time=0"];
    let root = dir.join("root");
    let mut a = vec!["datagen", ast, "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/small/t", "--object-threads", "3"];
    a.extend(params);
    assert!(ok(&aeiou(Some(&m), &a)).contains("runtime threads 3"));
    let mut a = vec!["dry-run", ast, "--replicas", "2"];
    a.extend(params);
    let want = fingerprint(&ok(&aeiou(None, &a)));
    let mut a = vec!["run", ast, "--replicas", "2", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/small/t", "--expect-fingerprint", &want];
    a.extend(params);
    let out = ok(&aeiou(Some(&m), &a));
    assert!(out.contains("fingerprint matches"), "{out}");
    assert!(out.contains("readdir=8"), "{out}");
    // the same under an event loop: stats, listings, and short reads come back to the loop
    let mut a = vec!["run", ast, "--replicas", "2", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/small/t", "--expect-fingerprint", &want, "--s3", "async", "--threads", "1"];
    a.extend(params);
    let out = ok(&aeiou(Some(&m), &a));
    assert!(out.contains("fingerprint matches") && out.contains("readdir=8"), "{out}");
    // the manifest says where it was checked, and a missing one says to write it
    let mut a = vec!["run", ast, "--replicas", "2", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/elsewhere"];
    a.extend(params);
    refused(&aeiou(Some(&m), &a), "no manifest at s3://bench/elsewhere/.aeiou-dataset.json");
}

#[test]
fn a_namespace_is_written_as_objects_and_read_back_by_another_run() {
    let m = minio("a_namespace_is_written_as_objects_and_read_back_by_another_run");
    let dir = tmpdir("kv");
    // the shared KV store: every chunk file a header and a 6 MiB chunk written under a temporary
    // name and renamed, so with 5 MiB parts each is a multipart upload of two parts and a copy;
    // the system prompts (datasets inside the namespace's root) live under the same prefix
    let objects = ["sysp", "subp", "kv"];
    let writer = object_variant("lmcache_shared_fs", &objects, &dir);
    let reader = object_variant("lmcache_shared_fs_reader", &objects, &dir);
    let (writer, reader) = (writer.to_str().unwrap(), reader.to_str().unwrap());
    let reuse = r#"reuse={"mixture": [{"weight": 0.3, "dist": null}, {"weight": 0.7, "dist": {"const": 2}}]}"#;
    let keep = r#"keep={"empirical": {"values": [0, 50, 100], "weights": [1, 1, 1]}}"#;
    let mut params = vec!["--seed", "5"];
    for p in ["sys_prompts=2", "sys_tokens=2", "chunk_bytes=6291456", "buf=65536", "concurrency=2", "warm=2", "requests=4", reuse, keep, "retain=6", "sys_local=false", "prefill_per_token=0", "decode_per_token=0"] {
        params.extend(["--param", p]);
    }
    // the values the abstracts' defaults held until 2026-10-23 (the shared store's unsettled case chat-64-slots)
    let old = crate::common::lmcache_args(&["chunk_bytes=", "concurrency=", "warm=", "requests=", "reuse=", "keep=", "retain=", "sys_prompts=", "sys_tokens=", "prefill_per_token=", "decode_per_token="]);
    params.extend(old.iter().map(|s| s.as_str()));
    let with = |cmd: &str, ast: &str, extra: &[&str]| {
        let mut a = vec![cmd, ast];
        if cmd != "datagen" {
            a.extend(["--replicas", "1"]);
        }
        a.extend(params.iter().copied().filter(|p| cmd != "datagen" || *p != "--seed" && *p != "5"));
        a.extend(extra);
        a.into_iter().map(String::from).collect::<Vec<_>>()
    };
    let call = |m: Option<&Minio>, a: Vec<String>| aeiou(m, &a.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let root = dir.join("root");
    let root = root.to_str().unwrap();
    let at = ["--root", root, "--endpoint", "kv=s3://bench/kvs"];
    ok(&call(Some(&m), with("datagen", writer, &at)));

    let want = fingerprint(&ok(&call(None, with("dry-run", writer, &[]))));
    let mut a = at.to_vec();
    a.extend(["--expect-fingerprint", &want, "--object-part-mib", "5"]);
    let out = ok(&call(Some(&m), with("run", writer, &a)));
    assert!(out.contains("fingerprint matches"), "{out}");
    assert!(out.contains("runtime threads 2  part 5 MiB"), "{out}");
    assert!(out.contains("namespace manifest s3://bench/kvs/.aeiou-namespace.json"), "{out}");
    // a namespace root holds what a run wrote: a second run is refused, or empties it first,
    // leaving the datasets inside it alone; this one under an event loop, whose objects the
    // POSIX run's files are compared with below
    refused(&call(Some(&m), with("run", writer, &at)), "namespace `kv` root s3://bench/kvs is not empty");
    let mut a = at.to_vec();
    a.extend(["--expect-fingerprint", &want, "--clean-namespaces", "--object-part-mib", "5", "--s3", "async"]);
    let out = ok(&call(Some(&m), with("run", writer, &a)));
    assert!(out.contains(" emptied") && out.contains("fingerprint matches"), "{out}");

    // the same run on a directory: its files are the objects, name for name and byte for byte
    let posix = dir.join("posix");
    let plain = crate::common::workload_ast("lmcache_shared_fs.ast.json");
    let plain = plain.to_str().unwrap();
    ok(&call(None, with("datagen", plain, &["--root", posix.to_str().unwrap()])));
    ok(&call(None, with("run", plain, &["--root", posix.to_str().unwrap()])));
    // the namespace's files the run made, its pattern's `kv/{key}.data` beside the datasets'
    // directories under kv/ (the manifest lists none since A4's fix 3)
    let owned: Vec<String> = std::fs::read_dir(posix.join("kv")).unwrap().map(|e| format!("kv/{}", e.unwrap().file_name().to_string_lossy())).filter(|n| n.ends_with(".data")).collect();
    let names: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
    assert!(!names.is_empty() && names.iter().all(|n| n.ends_with(".data")), "{names:?}");
    let listed = String::from_utf8_lossy(&curl(&m, "/bench?list-type=2&prefix=kvs/", &[]).stdout).to_string();
    for n in &names {
        let rest = n.strip_prefix("kv/").unwrap();
        assert!(listed.contains(&format!("<Key>kvs/{rest}</Key>")), "{rest} not in the bucket");
    }
    assert_eq!(listed.matches(".data</Key>").count(), names.len(), "only the renamed chunks remain: {listed}");
    for n in names.iter().take(3) {
        let rest = n.strip_prefix("kv/").unwrap();
        let obj = curl(&m, &format!("/bench/kvs/{rest}"), &[]);
        assert!(obj.stdout == std::fs::read(posix.join(n)).unwrap(), "{n}: the object's bytes differ from the POSIX run's file");
    }

    // the reader: the namespace is its input, its manifest an object, read to the fingerprint
    let want = fingerprint(&ok(&call(None, with("dry-run", reader, &[]))));
    let mut a = at.to_vec();
    a.extend(["--expect-fingerprint", &want]);
    let out = ok(&call(Some(&m), with("run", reader, &a)));
    assert!(out.contains("input namespace(s) kv at kv/: written by `lmcache_shared_fs`"), "{out}");
    assert!(out.contains("fingerprint matches"), "{out}");
    a.extend(["--s3", "async"]);
    assert!(ok(&call(Some(&m), with("run", reader, &a))).contains("fingerprint matches"));

    // both protocols in one run: the system prompts in a directory, the chunks in the bucket,
    // on the ring and through the engine from the same loops
    std::fs::create_dir_all(dir.join("mixed")).unwrap();
    let mixed = object_variant("lmcache_shared_fs", &["kv"], &dir.join("mixed"));
    let mixed = mixed.to_str().unwrap();
    let mroot = dir.join("mixed/root");
    let mroot = mroot.to_str().unwrap();
    // the prompts' roots lie inside the namespace's: they are placed in directories of their own
    let (sysp, subp) = (format!("sysp={mroot}/sysp"), format!("subp={mroot}/subp"));
    let mat = ["--root", mroot, "--endpoint", "kv=s3://bench/kvmix", "--endpoint", &sysp, "--endpoint", &subp];
    ok(&call(Some(&m), with("datagen", mixed, &mat)));
    let want = fingerprint(&ok(&call(None, with("dry-run", mixed, &[]))));
    let out = ok(&call(Some(&m), with("run", mixed, &[&mat[..], &["--expect-fingerprint", &want, "--posix", "io_uring", "--s3", "async"]].concat())));
    assert!(out.contains("fingerprint matches") && out.contains("posix io_uring  cache per-open  s3 async  root"), "{out}");

    // a write the upload has not reached is refused when it comes (V18: offsets are positional,
    // so the order is known at the write), and the upload is abandoned
    let skip = dir.join("skip.ast.json");
    std::fs::write(
        &skip,
        r#"{"ast": "0.36", "name": "skip",
            "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"gpu": {"body": [{"loop": {"index": "i", "to": 1, "body": [
                {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"index": "i"}}}}}},
                {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
                {"write": {"file": {"ref": "f"}, "len": 4096}},
                {"write": {"file": {"ref": "f"}, "len": 4096, "offset": 8192}},
                {"close": {"file": {"ref": "f"}}}]}}]}}}"#,
    )
    .unwrap();
    let o = aeiou(Some(&m), &["run", skip.to_str().unwrap(), "--replicas", "1", "--root", root, "--endpoint", "o=s3://bench/skip"]);
    refused(&o, "write o/0 at 8192: the object has 4096 bytes written; an upload is written in order from 0 (V18)");
}

#[test]
fn object_names_need_object_endpoints() {
    let dir = tmpdir("refusals");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let ast = ast.to_str().unwrap();
    let root = dir.join("root");
    let root = root.to_str().unwrap();
    let run = |extra: &[&str]| {
        let mut a = vec!["run", ast, "--replicas", "1", "--root", root, "--param", "samples=1300"];
        a.extend(extra);
        aeiou(None, &a)
    };
    refused(&run(&[]), "`train` is declared `protocol: s3` and has no object endpoint: give it --endpoint train=s3://BUCKET[/PREFIX]");
    refused(&run(&["--endpoint", "train=/somewhere"]), "`train` is declared `protocol: s3`; its endpoint is s3://BUCKET[/PREFIX]");
    // an option for a protocol without names changes nothing, and is refused (§3.65)
    refused(&run(&["--endpoint", "train=s3://bench/t", "--posix", "io_uring"]), "--posix: POSIX options, and every dataset and namespace is `protocol: s3`");
    refused(&run(&["--endpoint", "train=s3://bench/t", "--cache", "direct", "--sqpoll", "10"]), "--cache, --sqpoll: POSIX options, and every dataset and namespace is `protocol: s3`");
    refused(&run(&["--endpoint", "train=s3://bench/t", "--s3", "threads"]), "--s3 threads: not one of blocking, async");
    refused(&run(&["--endpoint", "train=s3://bench/t", "--threads", "2"]), "--threads sets the event-loop threads");
    // both protocols: their APIs are of one kind
    let mixed = object_variant("lmcache_shared_fs", &["kv"], &dir);
    let at = ["run", mixed.to_str().unwrap(), "--replicas", "1", "--root", root, "--endpoint", "kv=s3://bench/x", "--endpoint", "sysp=/p/sysp", "--endpoint", "subp=/p/subp"];
    let o = aeiou(None, &[&at[..], &["--posix", "io_uring"]].concat());
    refused(&o, "--posix io_uring with --s3 blocking: one is event-driven and the other a thread per actor");
    let o = aeiou(None, &[&at[..], &["--s3", "async", "--posix", "mmap"]].concat());
    refused(&o, "--posix mmap with --s3 async");
    refused(&run(&["--endpoint", "train=s3://bench/t", "--object-threads", "0"]), "--object-threads 0");
    refused(&run(&["--endpoint", "train=s3://bench/t", "--object-part-mib", "4"]), "--object-part-mib 4: S3 takes parts of 5 MiB to 5 GiB");
    // a part is an upload's, and this one reads (RC5: taken in silence)
    refused(&run(&["--endpoint", "train=s3://bench/t", "--object-part-mib", "8"]), "--object-part-mib: the abstract writes to no object store");
    // a posix abstract has no use for the engine's threads or an object endpoint
    let plain = crate::common::workload_ast("file_per_sample.ast.json");
    let o = aeiou(None, &["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root, "--object-threads", "4"]);
    refused(&o, "--object-threads: no dataset or namespace is placed in an object store");
    let o = aeiou(None, &["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root, "--object-part-mib", "8"]);
    refused(&o, "--object-part-mib: no dataset or namespace is placed in an object store");
    let o = aeiou(None, &["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root, "--endpoint", "train=s3://bench/t"]);
    refused(&o, "`train` is a `posix` dataset or namespace; its endpoint is a directory");
    let o = aeiou(None, &["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root, "--s3", "async"]);
    refused(&o, "--s3: no dataset or namespace is `protocol: s3`");
    let o = aeiou(None, &["run", plain.to_str().unwrap(), "--replicas", "1", "--root", root, "--posix"]);
    refused(&o, "a value is required for '--posix <API>'");
    // an array file has no object form
    let vdb = object_variant("diskann_search", &["index"], &dir);
    // its other names stay posix under its declared `libaio`, so the S3 client is async (V19)
    let mut d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&vdb).unwrap()).unwrap();
    d["s3"] = "async".into();
    std::fs::write(&vdb, d.to_string()).unwrap();
    let old = crate::common::diskann_search_args(&["pq_code=1000000000"]);    // its old defaults, required since 2026-10-23
    let mut args = vec!["datagen", vdb.to_str().unwrap(), "--root", root, "--endpoint", "index=s3://bench/vdb"];
    args.extend(old.iter().map(|s| s.as_str()));
    refused(&aeiou(None, &[&args[..], &["--param", "pq_code=32"]].concat()), "dataset `index`: an `array` dataset is a sparse layout written at offsets and has no object form");
    // and before the space, which a refused datagen never asks to be freed: its posix `pq`,
    // grown to 888 PiB, fits on no host
    let o = aeiou(None, &[&args[..], &["--param", "pq_code=1000000000"]].concat());
    refused(&o, "dataset `index`: an `array` dataset is a sparse layout written at offsets and has no object form");
    assert!(!String::from_utf8_lossy(&o.stderr).contains("space:"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn a_missing_object_is_enoent_whatever_its_key_and_a_read_past_the_end_is_eof() {
    // the engine reads a ranged GET's 416 as EOF; a 404 on a key with "416" in it (here
    // `img_000000416.jpg`), whose message carries the key, is ENOENT all the same
    let m = minio("a_missing_object_is_enoent_whatever_its_key_and_a_read_past_the_end_is_eof");
    let dir = tmpdir("416");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    // without its `fstat`s (a HEAD, which would find the object missing first), so that the
    // ranged GET is the first request for each sample
    fn no_fstat(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Array(a) => {
                a.retain(|n| n.get("fstat").is_none());
                a.iter_mut().for_each(no_fstat);
            }
            serde_json::Value::Object(o) => o.values_mut().for_each(no_fstat),
            _ => {}
        }
    }
    let mut d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ast).unwrap()).unwrap();
    no_fstat(&mut d);
    std::fs::write(&ast, d.to_string()).unwrap();
    let ast = ast.to_str().unwrap();
    // one epoch of all 512 samples, every one read in 1 MiB requests past its end (a short
    // read, then a read of nothing: the 416), no walk to count the files first
    let params = ["--param", "samples=512", "--param", "steps=16", "--param", "batch=32", "--param", "workers=1", "--param", "step_time=0", "--param", "walk=false"];
    let root = dir.join("root");
    let mut a = vec!["datagen", ast, "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/t416"];
    a.extend(params);
    ok(&aeiou(Some(&m), &a));
    let mut a = vec!["dry-run", ast, "--replicas", "1"];
    a.extend(params);
    let want = fingerprint(&ok(&aeiou(None, &a)));
    let mut a = vec!["run", ast, "--replicas", "1", "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/t416", "--expect-fingerprint", &want];
    a.extend(params);
    for s3 in ["blocking", "async"] {
        assert!(ok(&aeiou(Some(&m), &[&a[..], &["--s3", s3]].concat())).contains("fingerprint matches"));
    }
    let gone = "/bench/t416/00000/img_000000416.jpg";
    assert!(curl(&m, gone, &["-X", "DELETE"]).status.success());
    assert!(!curl(&m, gone, &[]).status.success(), "{gone} is still there");
    for s3 in ["blocking", "async"] {
        let o = aeiou(Some(&m), &[&a[..], &["--s3", s3]].concat());
        refused(&o, "s3://bench/t416/00000/img_000000416.jpg");
        refused(&o, "not found");
        refused(&o, "(ENOENT)");
    }
}

/// A resume of an object dataset sends only the unfinished ids whose keys are missing, and
/// counts the ones it finds there as a directory resume counts the ids it writes again
/// (`runner/REFERENCE.md` §5, Resume): the corpus's totals are every file once (RC1 review).
/// Its names hold `~` and `#`, which are keys as written: the listed keys are the names the
/// resume makes, so it finds them (RC1 review, bug R28).
#[test]
fn a_resumed_object_dataset_counts_the_objects_it_finds() {
    let m = minio("a_resumed_object_dataset_counts_the_objects_it_finds");
    let dir = tmpdir("resume");
    let ast = object_variant("npy_per_sample", &["train"], &dir);
    let mut d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ast).unwrap()).unwrap();
    d["datasets"]["train"]["pattern"] = "train/{id div files_per_directory:05}/s~ample#{id:09}.npz".into();
    std::fs::write(&ast, d.to_string()).unwrap();
    let root = dir.join("root");
    let mut a = vec!["datagen", ast.to_str().unwrap(), "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/res"];
    a.extend(["--param", "samples=10", "--param", "sample_mean=1000", "--param", "sample_sd=0"]);
    a.extend(NPY_RUN);
    ok(&aeiou(Some(&m), &a));
    let get = || -> serde_json::Value { serde_json::from_slice(&curl(&m, "/bench/res/.aeiou-dataset.json", &[]).stdout).unwrap() };
    let full = get();
    let (files, bytes) = (full["provenance"]["files_written"].as_u64().unwrap(), full["provenance"]["bytes_written"].as_u64().unwrap());
    assert_eq!(files, 10, "{full}");
    // a datagen killed before its first window: every id unfinished, every object but two sent
    let mut w = full.clone();
    w["state"] = "writing".into();
    w["progress"] = serde_json::json!({"unfinished": [[0, 10]], "files_written": 0, "bytes_written": 0, "updated": 1.0, "progress_secs": 30.0});
    let wfile = dir.join("writing.json");
    std::fs::write(&wfile, serde_json::to_vec(&w).unwrap()).unwrap();
    assert!(curl(&m, "/bench/res/.aeiou-dataset.json", &["-X", "PUT", "--data-binary", &format!("@{}", wfile.display())]).status.success());
    for id in [3, 7] {
        assert!(curl(&m, &format!("/bench/res/00000/s~ample%23{id:09}.npz"), &["-X", "DELETE"]).status.success());
    }
    let out = ok(&aeiou(Some(&m), &["datagen", "--resume", "s3://bench/res"]));
    let after = get();
    assert_eq!(after["state"], "complete", "{after}");
    assert_eq!((after["provenance"]["files_written"].as_u64(), after["provenance"]["bytes_written"].as_u64()), (Some(files), Some(bytes)), "{after}");
    // the resume's own record is what it sent: the two deleted, every sample the same size;
    // the eight found count toward the totals only
    let r = &after["provenance"]["resumes"][0];
    assert_eq!((r["files_written"].as_u64(), r["bytes_written"].as_u64()), (Some(2), Some(bytes / 5)), "{after}");
    assert_eq!((r["files_found"].as_u64(), r["bytes_found"].as_u64()), (Some(8), Some(bytes / 5 * 4)), "{after}");
    assert!(out.contains("dataset train: 2 file(s), "), "{out}");
    assert!(out.contains(", 8 already there at "), "{out}");
    for id in [3, 7] {
        assert!(curl(&m, &format!("/bench/res/00000/s~ample%23{id:09}.npz"), &[]).status.success(), "object {id} was not sent again");
    }
}

/// A settle of an object dataset counts the objects it finds as a resume does, so its totals are
/// what the bucket holds (RC2 review: the ones found were in no total).
#[test]
fn a_settled_object_dataset_counts_the_objects_it_finds() {
    let m = minio("a_settled_object_dataset_counts_the_objects_it_finds");
    let dir = tmpdir("settle");
    let ast = object_variant("npy_per_sample", &["train"], &dir);
    let root = dir.join("root");
    let mut a = vec!["datagen", ast.to_str().unwrap(), "--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/set"];
    a.extend(["--param", "samples=10", "--param", "sample_mean=1000", "--param", "sample_sd=0"]);
    a.extend(NPY_RUN);
    ok(&aeiou(Some(&m), &a));
    let get = || -> serde_json::Value { serde_json::from_slice(&curl(&m, "/bench/set/.aeiou-dataset.json", &[]).stdout).unwrap() };
    let mut w = get();
    let bytes = w["provenance"]["bytes_written"].as_u64().unwrap();
    // a datagen killed before its first window, ids to 8 handed out, every object but one sent
    w["state"] = "writing".into();
    w["progress"] = serde_json::json!({"unfinished": [[0, 10]], "claimed": 8, "claimed_to": 10, "files_written": 0, "bytes_written": 0, "updated": 1.0, "progress_secs": 30.0});
    let wfile = dir.join("writing.json");
    std::fs::write(&wfile, serde_json::to_vec(&w).unwrap()).unwrap();
    assert!(curl(&m, "/bench/set/.aeiou-dataset.json", &["-X", "PUT", "--data-binary", &format!("@{}", wfile.display())]).status.success());
    let key = String::from_utf8(curl(&m, "/bench?list-type=2&prefix=set/", &[]).stdout).unwrap().split("<Key>").skip(1).map(|k| k.split('<').next().unwrap().to_string()).find(|k| k.contains("000000003")).unwrap();
    assert!(curl(&m, &format!("/bench/{key}"), &["-X", "DELETE"]).status.success());
    ok(&aeiou(Some(&m), &["datagen", "--settle", "s3://bench/set"]));
    let after = get();
    assert_eq!((after["state"].as_str(), after["dataset"]["count"].as_u64()), (Some("complete"), Some(8)), "{after}");
    assert_eq!((after["provenance"]["files_written"].as_u64(), after["provenance"]["bytes_written"].as_u64()), (Some(8), Some(bytes / 10 * 8)), "{after}");
    let s = &after["provenance"]["settles"][0];
    assert_eq!((s["files_written"].as_u64(), s["files_found"].as_u64(), s["bytes_found"].as_u64()), (Some(1), Some(7), Some(bytes / 10 * 7)), "{after}");
}

/// An object's key is its name as the application writes it, byte for byte: `~ [ ] # %` are
/// not percent-encoded, so the bucket holds the names the POSIX run's directory holds, and
/// `--clean-namespaces` deletes the keys it lists, foreign and stale ones included, so the
/// next run finds the root empty. A name no key holds as POSIX does is refused (RC1 review,
/// bug R28).
#[test]
fn object_keys_are_the_names_as_written() {
    let m = minio("object_keys_are_the_names_as_written");
    let dir = tmpdir("keys");
    let ast = |to: i64, pattern: &str, protocol: bool| {
        let mut d = serde_json::json!({"ast": "0.36", "name": "sp",
            "namespaces": {"o": {"pattern": pattern, "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"gpu": {"body": [{"loop": {"index": "i", "to": to, "body": [
                {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"index": "i"}}}}}},
                {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
                {"write": {"file": {"ref": "f"}, "len": 4096}},
                {"close": {"file": {"ref": "f"}}},
                {"stat": {"file": {"ref": "f"}}}]}}]}}});
        if !protocol {
            d["namespaces"]["o"].as_object_mut().unwrap().remove("protocol");
        }
        let p = dir.join(format!("sp{to}{protocol}{}.ast.json", pattern.len()));
        std::fs::write(&p, d.to_string()).unwrap();
        p
    };
    let name = "o/ck~pt [{k}]#%.bin";
    let root = dir.join("root");
    let root = root.to_str().unwrap();
    let run = |ast: &Path, extra: &[&str]| aeiou(Some(&m), &[&["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root, "--endpoint", "o=s3://bench/sp"][..], extra].concat());
    let listed = || String::from_utf8_lossy(&curl(&m, "/bench?list-type=2&prefix=sp/", &[]).stdout).to_string();
    let two = ast(2, name, true);
    ok(&run(&two, &[]));
    // the POSIX run's names are the keys
    let posix = dir.join("posix");
    ok(&aeiou(None, &["run", ast(2, name, false).to_str().unwrap(), "--replicas", "1", "--root", posix.to_str().unwrap()]));
    let mut files: Vec<String> = std::fs::read_dir(posix.join("o")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).filter(|n| !n.starts_with(".aeiou")).collect();
    files.sort();
    assert_eq!(files, ["ck~pt [0]#%.bin", "ck~pt [1]#%.bin"]);
    let l = listed();
    for f in &files {
        assert!(l.contains(&format!("<Key>sp/{f}</Key>")), "{f} not in the bucket: {l}");
    }
    let manifest = String::from_utf8_lossy(&curl(&m, "/bench/sp/.aeiou-namespace.json", &[]).stdout).to_string();
    assert!(manifest.contains("\"manifest_version\": 2") && !manifest.contains("\"objects\""), "the manifest lists no objects (A4's fix 3): {manifest}");
    // a foreign key and a stale one: a run is refused, naming one as it is listed; with
    // --clean-namespaces it deletes both, and its own one object is what is left
    assert!(curl(&m, "/bench/sp/foreign~key", &["-X", "PUT", "--data-binary", "x"]).status.success());
    let one = ast(1, name, true);
    refused(&run(&one, &[]), "namespace `o` root s3://bench/sp is not empty (4 objects, e.g. s3://bench/sp/.aeiou-namespace.json)");
    assert!(ok(&run(&one, &["--clean-namespaces"])).contains("namespace root s3://bench/sp emptied"));
    let l = listed();
    assert_eq!(l.matches("<Key>").count(), 2, "{l}");
    assert!(l.contains("<Key>sp/ck~pt [0]#%.bin</Key>") && l.contains("<Key>sp/.aeiou-namespace.json</Key>"), "{l}");
    // the next run finds the root as the last one left it
    refused(&run(&one, &[]), "namespace `o` root s3://bench/sp is not empty (2 objects");
    assert!(ok(&run(&one, &["--clean-namespaces"])).contains("namespace root s3://bench/sp emptied"));
    // keys no run wrote stay, and so does another workload's dataset (RC4 review)
    let at = |b: &str| ["--endpoint".to_string(), format!("o=s3://bench/{b}"), "--clean-namespaces".to_string()];
    let there = |ast: &Path, b: &str| aeiou(Some(&m), &[&["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root][..], &at(b).each_ref().map(|s| s.as_str())].concat());
    assert!(curl(&m, "/bench/theirs/x", &["-X", "PUT", "--data-binary", "x"]).status.success());
    refused(&there(&one, "theirs"), "nothing there says that a run of aeiou wrote it");
    for key in ["sp/other/.aeiou-dataset.json", "sp/other/f"] {
        assert!(curl(&m, &format!("/bench/{key}"), &["-X", "PUT", "--data-binary", "{}"]).status.success());
    }
    refused(&there(&one, "sp"), "holds a dataset that is not this workload's (s3://bench/sp/other/.aeiou-dataset.json)");
    assert!(listed().contains("<Key>sp/other/f</Key>") && curl(&m, "/bench/theirs/x", &[]).status.success());
    // a `..` component no key holds as POSIX does
    let o = aeiou(Some(&m), &["run", ast(1, "o/{k}/../x", true).to_str().unwrap(), "--replicas", "1", "--root", root, "--endpoint", "o=s3://bench/dots"]);
    refused(&o, "s3://bench/dots/0/../x: no object key holds the component \"..\" (`.`, `..`, or a control character)");
}

/// Two endpoints in one bucket are one key space, though each has a store of its own: a
/// namespace emptied by `--clean-namespaces` keeps the keys of a dataset (V12) and of an
/// input namespace (V14) placed below its prefix through their own endpoints, and a `rename`
/// from one endpoint's prefix to another's is a copy between their keys, not `EXDEV`; one into
/// another bucket is (RC1 review).
#[test]
fn endpoints_in_one_bucket_share_its_keys() {
    let m = minio("endpoints_in_one_bucket_share_its_keys");
    let dir = tmpdir("onebucket");
    let root = dir.join("root");
    let root = root.to_str().unwrap();
    let write = |name: &str, more: &str, namespaces: &str, body: &str| {
        let p = dir.join(format!("{name}.ast.json"));
        let ast = format!(r#"{{"ast": "0.36", "name": "{name}", {more} "namespaces": {{{namespaces}}}, "actors": {{"gpu": {{"body": [{body}]}}}}}}"#);
        std::fs::write(&p, ast).unwrap();
        p
    };
    let ns = |name: &str, extra: &str| format!(r#""{name}": {{"pattern": "{name}/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1, "protocol": "s3"{extra}}}"#);
    let bind = |v: &str, n: &str| format!(r#"{{"let": {{"name": "{v}", "value": {{"object": {{"namespace": "{n}", "fields": {{"k": 0}}}}}}}}}}"#);
    let put = |v: &str| format!(r#"{{"open": {{"file": {{"ref": "{v}"}}, "flags": ["WRONLY", "CREAT", "TRUNC"]}}}}, {{"write": {{"file": {{"ref": "{v}"}}, "len": 4096}}}}, {{"close": {{"file": {{"ref": "{v}"}}}}}}"#);
    let get = |v: &str| format!(r#"{{"open": {{"file": {{"ref": "{v}"}}, "flags": ["RDONLY"]}}}}, {{"read": {{"file": {{"ref": "{v}"}}, "len": 4096}}}}, {{"close": {{"file": {{"ref": "{v}"}}}}}}"#);
    let run = |ast: &Path, extra: &[&str]| {
        let mut a = vec!["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root];
        a.extend(extra);
        aeiou(Some(&m), &a)
    };
    let present = |key: &str| curl(&m, &format!("/bench/{key}"), &[]).status.success();

    // a dataset at ns/data, the namespace `o` at ns: emptied twice, the dataset stays and is read
    let dataset = r#""datasets": {"d": {"layout": "whole", "access": "indexed", "pattern": "d/f_{id}", "count": 2, "size": {"const": 4096}, "seed": 7, "protocol": "s3"}},"#;
    let read_d = r#"{"let": {"name": "g", "value": {"file": {"dataset": "d", "id": 0}}}}"#;
    let dn = write("dn", dataset, &ns("o", ""), &format!("{read_d}, {}, {}, {}", get("g"), bind("f", "o"), put("f")));
    let at = ["--endpoint", "d=s3://bench/ns/data", "--endpoint", "o=s3://bench/ns"];
    ok(&aeiou(Some(&m), &[&["datagen", dn.to_str().unwrap(), "--root", root][..], &at[..]].concat()));
    ok(&run(&dn, &at));
    for _ in 0..2 {
        let out = ok(&run(&dn, &[&at[..], &["--clean-namespaces"]].concat()));
        assert!(out.contains("namespace root s3://bench/ns emptied"), "{out}");
    }
    assert!(present("ns/f0") && present("ns/data/f_0") && present("ns/data/f_1") && present("ns/data/.aeiou-dataset.json"));

    // the same places spelled with an empty component, which no key has: the dataset is still
    // the outer's to keep (RC4 review: `--clean-namespaces` deleted it), and the namespace
    // still emptied (it said the object just deleted was still there)
    for (d, o) in [("ns//data", "ns"), ("ns/data", "/ns//"), ("ns///data/", "ns/")] {
        let at = [format!("d=s3://bench/{d}"), format!("o=s3://bench/{o}")];
        let at = ["--endpoint", &at[0], "--endpoint", &at[1], "--clean-namespaces"];
        let out = ok(&run(&dn, &at));
        assert!(out.contains("namespace root s3://bench/") && out.contains("ns emptied"), "{out}");
        assert!(present("ns/f0") && present("ns/data/f_0") && present("ns/data/f_1") && present("ns/data/.aeiou-dataset.json"), "d at {d}, o at {o}");
    }
    let o = "o=s3://bench/deep//er";
    for _ in 0..2 {
        ok(&run(&write("de", "", &ns("o", ""), &format!("{}, {}", bind("f", "o"), put("f"))), &["--endpoint", o, "--clean-namespaces"]));
    }
    assert!(present("deep/er/f0"));

    // an input namespace at in/in, the output `q` at in: the input's objects and manifest stay
    let w = write("w", "", &ns("o", ""), &format!("{}, {}", bind("f", "o"), put("f")));
    ok(&run(&w, &["--endpoint", "o=s3://bench/in/in"]));
    let r = write("r", "", &format!("{}, {}", ns("o", r#", "input": true"#), ns("q", "")), &format!("{}, {}, {}, {}", bind("f", "o"), get("f"), bind("g", "q"), put("g")));
    let at = ["--endpoint", "o=s3://bench/in/in", "--endpoint", "q=s3://bench/in"];
    ok(&run(&r, &at));
    for _ in 0..2 {
        let out = ok(&run(&r, &[&at[..], &["--clean-namespaces"]].concat()));
        assert!(out.contains("namespace root s3://bench/in emptied"), "{out}");
    }
    assert!(present("in/in/f0") && present("in/in/.aeiou-namespace.json") && present("in/f0"));

    // an output namespace's prefix below another's: its keys are its own to report and to delete
    // (RC3 review: the outer reported them as its leftovers)
    let two = |outer: &str, inner: &str| {
        let ast = write(&format!("two{outer}"), "", &format!("{}, {}", ns("o", ""), ns("q", "")), &format!("{}, {}", bind("f", inner), put("f")));
        let at = [format!("{outer}=s3://bench/two{outer}"), format!("{inner}=s3://bench/two{outer}/in")];
        let at = ["--endpoint", &at[0], "--endpoint", &at[1]];
        ok(&run(&ast, &at));
        // the outer's manifest, its one key, is what a second run finds of it
        assert!(curl(&m, &format!("/bench/two{outer}/.aeiou-namespace.json"), &["-X", "DELETE"]).status.success());
        refused(&run(&ast, &at), &format!("namespace `{inner}` root s3://bench/two{outer}/in is not empty (2 objects"));
        let out = ok(&run(&ast, &[&at[..], &["--clean-namespaces"]].concat()));
        assert!(out.contains(&format!("namespace root s3://bench/two{outer}/in emptied")) && !out.contains(&format!("namespace root s3://bench/two{outer} emptied")), "{out}");
    };
    two("o", "q");
    two("q", "o");

    // a rename from one endpoint's prefix to another's in the bucket, and into another bucket
    let rn = write("rn", "", &format!("{}, {}", ns("a", ""), ns("b", "")), &format!(r#"{}, {}, {}, {{"rename": {{"from": {{"ref": "f"}}, "to": {{"ref": "g"}}}}}}"#, bind("f", "a"), bind("g", "b"), put("f")));
    ok(&run(&rn, &["--endpoint", "a=s3://bench/x/tmp", "--endpoint", "b=s3://bench/x/fin"]));
    assert!(present("x/fin/f0") && !present("x/tmp/f0"));
    assert!(curl(&m, "/other", &["-X", "PUT"]).status.success());
    refused(&run(&rn, &["--endpoint", "a=s3://bench/y/tmp", "--endpoint", "b=s3://other/fin"]), "rename a/f0 to b/f0: the target is in another bucket (s3://other/fin)");
}

/// A proxy to `m` on a free port that answers the first `fail` connections' first request
/// itself, `503 SlowDown` as S3 throttles, and closes them; it pipes every other connection
/// to the server. Its URL.
fn throttling_proxy(m: &Minio, fail: usize) -> String {
    use std::io::{Read, Write};
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let upstream = m.url.trim_start_matches("http://").to_string();
    std::thread::spawn(move || {
        for (n, c) in l.incoming().enumerate() {
            let Ok(mut c) = c else { return };
            if n < fail {
                // the request's head and body, then the answer
                let mut got = Vec::new();
                let mut buf = [0u8; 65536];
                let head = loop {
                    let k = c.read(&mut buf).unwrap_or(0);
                    if k == 0 {
                        break None;
                    }
                    got.extend_from_slice(&buf[..k]);
                    if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                        break Some(i + 4);
                    }
                };
                let Some(head) = head else { continue };
                let text = String::from_utf8_lossy(&got[..head]).to_ascii_lowercase();
                let len: usize = text.lines().find_map(|l| l.strip_prefix("content-length:")).map_or(0, |v| v.trim().parse().unwrap());
                while got.len() < head + len {
                    let k = c.read(&mut buf).unwrap_or(0);
                    if k == 0 {
                        break;
                    }
                    got.extend_from_slice(&buf[..k]);
                }
                let body = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>SlowDown</Code><Message>Please reduce your request rate.</Message></Error>";
                let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                continue;
            }
            let s = std::net::TcpStream::connect(&upstream).unwrap();
            let (mut c2, mut s2) = (c.try_clone().unwrap(), s.try_clone().unwrap());
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut c2, &mut s2);
                let _ = s2.shutdown(std::net::Shutdown::Write);
            });
            std::thread::spawn(move || {
                let (mut s, mut c) = (s, c);
                let _ = std::io::copy(&mut s, &mut c);
                let _ = c.shutdown(std::net::Shutdown::Write);
            });
        }
    });
    url
}

/// A proxy to `m` on a free port that passes what the client sends at `rate` bytes a second
/// (a slow link to the store: an upload's part takes a while), and the answers as they come,
/// but for the answer to a `CreateMultipartUpload` (`POST ...?uploads`), which it holds for
/// `hold` (a store slow to begin an upload: its request is made, its answer late). Its URL.
fn slow_proxy(m: &Minio, rate: u64, hold: Duration) -> String {
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicBool, Ordering};
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let upstream = m.url.trim_start_matches("http://").to_string();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(c) = c else { return };
            let s = std::net::TcpStream::connect(&upstream).unwrap();
            let (mut c2, mut s2) = (c.try_clone().unwrap(), s.try_clone().unwrap());
            // a create sent on this connection: its answer, the next one, is held
            let begun = std::sync::Arc::new(AtomicBool::new(false));
            let seen = begun.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 16384];
                loop {
                    let k = c2.read(&mut buf).unwrap_or(0);
                    if k == 0 {
                        break;
                    }
                    let line = String::from_utf8_lossy(&buf[..k.min(512)]).lines().next().unwrap_or("").to_string();
                    if line.starts_with("POST ") && line.contains("?uploads") {
                        seen.store(true, Ordering::SeqCst);
                    }
                    if s2.write_all(&buf[..k]).is_err() {
                        break;
                    }
                    std::thread::sleep(Duration::from_secs_f64(k as f64 / rate as f64));
                }
                let _ = s2.shutdown(std::net::Shutdown::Write);
            });
            std::thread::spawn(move || {
                let (mut s, mut c) = (s, c);
                let mut buf = [0u8; 16384];
                loop {
                    let k = s.read(&mut buf).unwrap_or(0);
                    if k == 0 {
                        break;
                    }
                    if begun.swap(false, Ordering::SeqCst) {
                        std::thread::sleep(hold);
                    }
                    if c.write_all(&buf[..k]).is_err() {
                        break;
                    }
                }
                let _ = c.shutdown(std::net::Shutdown::Write);
            });
        }
    });
    url
}

/// The multipart uploads the bucket has begun and neither completed nor aborted for `key`.
fn open_uploads(m: &Minio, key: &str) -> usize {
    String::from_utf8_lossy(&curl(m, &format!("/bench?uploads&prefix={key}"), &[]).stdout).matches("<UploadId>").count()
}

/// A run that fails under `--s3 async` while an upload's part is on its way leaves no
/// multipart upload on the store: the loop cancels the op and waits for the abort before the
/// process exits (it once exited first, every time over a slow link). Its error names the
/// actor instance, as the thread runner's does (RC1 review).
#[test]
fn a_failed_run_leaves_no_upload_on_the_store() {
    let m = minio("a_failed_run_leaves_no_upload_on_the_store");
    let dir = tmpdir("orphan");
    let ast = dir.join("orphan.ast.json");
    // `w` uploads 40 parts of 5 MiB; `x` fails the run (ENOENT) at 150 ms, a part in flight
    std::fs::write(
        &ast,
        r#"{"ast": "0.36", "name": "orphan",
            "namespaces": {"o": {"pattern": "orph/f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"w": {"body": [
              {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
              {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
              {"loop": {"index": "j", "to": 40, "body": [{"write": {"file": {"ref": "f"}, "len": 5242880}}]}},
              {"close": {"file": {"ref": "f"}}}]},
             "x": {"body": [
              {"compute": {"ns": 150000000}},
              {"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 99}}}}},
              {"stat": {"file": {"ref": "g"}}}]}}}"#,
    )
    .unwrap();
    let url = slow_proxy(&m, 10 << 20, Duration::ZERO);
    for i in 0..2 {
        let prefix = format!("orphan{i}");
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--s3", "async", "--object-part-mib", "5"]);
        c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
        let o = c.output().unwrap();
        refused(&o, &format!("actor `x` instance 0: x#0 [] stat orph/f99: s3://bench/{prefix}/f99: no such object (ENOENT)"));
        assert_eq!(open_uploads(&m, &format!("{prefix}/f0")), 0, "the failed run left its upload on the store");
    }
}

/// An `access` of an object is a HEAD, as a `stat` is (contract 0.42, decided 2026-12-15):
/// `ENOENT` before the object is made, found after, under either engine.
#[test]
fn an_access_of_an_object_is_a_head() {
    let m = minio("an_access_of_an_object_is_a_head");
    let dir = tmpdir("access");
    let ast = dir.join("acc.ast.json");
    std::fs::write(
        &ast,
        r#"{"ast": "0.42", "name": "acc",
            "namespaces": {"o": {"pattern": "f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"w": {"body": [
              {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"actor": "id"}}}}}},
              {"access": {"file": {"ref": "f"}, "mode": ["F_OK"], "expect": ["ENOENT"]}},
              {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
              {"write": {"file": {"ref": "f"}, "len": 100}},
              {"close": {"file": {"ref": "f"}}},
              {"access": {"file": {"ref": "f"}, "mode": ["R_OK"]}}]}}}"#,
    )
    .unwrap();
    for s3 in ["blocking", "async"] {
        let o = aeiou(Some(&m), &["run", ast.to_str().unwrap(), "--replicas", "2", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/acc-{s3}"), "--s3", s3]);
        let out = ok(&o);
        assert!(out.contains("access=4"), "{s3}: {out}");
        assert!(out.contains("expected-errors 2"), "{s3}: {out}");
    }
}

/// A prefix is listed once an open, as a directory is: a second `readdir` finds no entry until an
/// `lseek` to 0 or another open (RC3), under either engine.
#[test]
fn a_prefix_is_listed_once_an_open_until_it_is_rewound() {
    let m = minio("a_prefix_is_listed_once_an_open_until_it_is_rewound");
    let dir = tmpdir("relist");
    let ast = dir.join("t.ast.json");
    let list = r#"{"readdir": {"dir": {"ref": "dd"}, "repeat": "until_end"}}"#;
    std::fs::write(&ast, format!(r#"{{"ast": "0.36", "name": "t",
        "datasets": {{"x": {{"pattern": "x/{{id mod 4}}/{{id}}", "layout": "whole", "access": "indexed", "count": 16, "size": {{"const": 100}}, "seed": 4, "protocol": "s3"}}}},
        "actors": {{"a": {{"body": [{{"let": {{"name": "dd", "value": {{"dir": {{"dataset": "x", "id": 1}}}}}}}},
          {{"open": {{"file": {{"ref": "dd"}}, "flags": ["RDONLY", "DIRECTORY"]}}}}, {list}, {list},
          {{"lseek": {{"file": {{"ref": "dd"}}, "offset": 0, "whence": "SET"}}}}, {list}, {{"close": {{"file": {{"ref": "dd"}}}}}}]}}}}}}"#)).unwrap();
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", "x=s3://bench/relist"]));
    let want = fingerprint(&ok(&aeiou(None, &["dry-run", a, "--replicas", "1"])));
    for s3 in ["blocking", "async"] {
        let out = ok(&aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--no-drop-caches", "--endpoint", "x=s3://bench/relist", "--s3", s3, "--expect-fingerprint", &want]));
        assert!(out.contains("fingerprint matches") && out.contains("readdir=3"), "{s3}: {out}");
    }
}

/// A run that fails while the store has yet to answer the request that begins an upload
/// (`CreateMultipartUpload`) leaves no upload on the store either: the store makes the upload
/// whether or not its answer is taken, so the request runs on a task of its own, which the run
/// waits for and which aborts the upload when the op that wanted it is gone. The op once
/// dropped the request with it, and the upload, its id never known, stayed (a store slow to
/// begin one under load: `a_failed_run_leaves_no_upload_on_the_store` failed so on CI; RC1 review).
#[test]
fn a_failed_run_leaves_no_upload_whose_beginning_was_unanswered() {
    let m = minio("a_failed_run_leaves_no_upload_whose_beginning_was_unanswered");
    let dir = tmpdir("unanswered");
    let ast = dir.join("unanswered.ast.json");
    // `w` begins an upload at its first part; `x` fails the run (ENOENT) at 100 ms, the store's
    // answer to the begin held for 1.5 s
    std::fs::write(
        &ast,
        r#"{"ast": "0.36", "name": "unanswered",
            "namespaces": {"o": {"pattern": "f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"w": {"body": [
              {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
              {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
              {"loop": {"index": "j", "to": 2, "body": [{"write": {"file": {"ref": "f"}, "len": 5242880}}]}},
              {"close": {"file": {"ref": "f"}}}]},
             "x": {"body": [
              {"compute": {"ns": 100000000}},
              {"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 99}}}}},
              {"stat": {"file": {"ref": "g"}}}]}}}"#,
    )
    .unwrap();
    let url = slow_proxy(&m, 1 << 30, Duration::from_millis(1500));
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", "o=s3://bench/unanswered", "--s3", "async", "--object-part-mib", "5"]);
    c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
    let o = c.output().unwrap();
    refused(&o, "actor `x` instance 0: x#0 [] stat f99: s3://bench/unanswered/f99: no such object (ENOENT)");
    assert_eq!(open_uploads(&m, "unanswered/f0"), 0, "the failed run left the upload it began on the store");
}

/// A path unlinked while a handle has it open for writing makes no object at that handle's
/// close, as POSIX leaves no file: the bucket and the namespace manifest agree, and an upload
/// whose parts went out is aborted (RC1 review).
#[test]
fn an_object_unlinked_while_open_for_writing_is_never_made() {
    let m = minio("an_object_unlinked_while_open_for_writing_is_never_made");
    let dir = tmpdir("unlinked");
    let ast = dir.join("ul.ast.json");
    // f0 one PUT's worth, f1 a multipart upload with a part sent before the unlink
    std::fs::write(
        &ast,
        r#"{"ast": "0.36", "name": "ul",
            "namespaces": {"o": {"pattern": "o/f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"gpu": {"body": [{"loop": {"index": "i", "to": 2, "body": [
              {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": {"index": "i"}}}}}},
              {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
              {"loop": {"index": "j", "to": {"add": [1, {"mul": [{"index": "i"}, 2]}]}, "body": [{"write": {"file": {"ref": "f"}, "len": 2621440}}]}},
              {"unlink": {"file": {"ref": "f"}}},
              {"write": {"file": {"ref": "f"}, "len": 4096}},
              {"close": {"file": {"ref": "f"}}}]}}]}}}"#,
    )
    .unwrap();
    for s3 in ["blocking", "async"] {
        let prefix = format!("ul{s3}");
        let o = aeiou(Some(&m), &["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--s3", s3, "--object-part-mib", "5"]);
        ok(&o);
        let listed = String::from_utf8_lossy(&curl(&m, &format!("/bench?list-type=2&prefix={prefix}/"), &[]).stdout).to_string();
        assert_eq!(listed.matches("<Key>").count(), 1, "{s3}: only the manifest: {listed}");
        let manifest: serde_json::Value = serde_json::from_slice(&curl(&m, &format!("/bench/{prefix}/.aeiou-namespace.json"), &[]).stdout).unwrap();
        assert_eq!(manifest["manifest_version"], 2, "{s3}: {manifest}");
        for k in [0, 1] {
            assert_eq!(open_uploads(&m, &format!("{prefix}/f{k}")), 0, "{s3}: f{k}'s upload was left on the store");
        }
    }
}

/// A rename onto a path a handle has open for writing leaves that handle unnamed, as POSIX
/// does: its close makes no object, which would otherwise overwrite the renamed one. A rename
/// of a path whose own upload is unsent is refused: the object is made by the close (V18), so
/// the copy would find nothing, or an older object, and the close would put the object back at
/// the old name (RC1 review).
#[test]
fn a_rename_and_the_handles_open_for_writing_on_its_paths() {
    let m = minio("a_rename_and_the_handles_open_for_writing_on_its_paths");
    let dir = tmpdir("renamed");
    let ns = r#""namespaces": {"o": {"pattern": "o/f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}}"#;
    let bind = r#"{"let": {"name": "s", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
              {"let": {"name": "t", "value": {"object": {"namespace": "o", "fields": {"k": 1}}}}}"#;
    let open = |f: &str, len: u64| format!(r#"{{"open": {{"file": {{"ref": "{f}"}}, "flags": ["WRONLY", "CREAT", "TRUNC"]}}}}, {{"write": {{"file": {{"ref": "{f}"}}, "len": {len}}}}}"#);
    let put = |f: &str, len: u64| format!(r#"{}, {{"close": {{"file": {{"ref": "{f}"}}}}}}"#, open(f, len));
    let rename = r#"{"rename": {"from": {"ref": "s"}, "to": {"ref": "t"}}}"#;
    let write = |name: &str, body: String| {
        let p = dir.join(format!("{name}.ast.json"));
        std::fs::write(&p, format!(r#"{{"ast": "0.36", "name": "{name}", {ns}, "actors": {{"gpu": {{"body": [{bind}, {body}]}}}}}}"#)).unwrap();
        p
    };
    // the target open for writing: t holds s's 8192 bytes, and t's handle closes unnamed
    let onto = write("onto", format!(r#"{}, {}, {rename}, {{"write": {{"file": {{"ref": "t"}}, "len": 1024}}}}, {{"close": {{"file": {{"ref": "t"}}}}}}"#, open("t", 4096), put("s", 8192)));
    // the source open for writing, over an older s: refused, the bucket as the older s left it
    let from = write("from", format!(r#"{}, {}, {rename}, {{"close": {{"file": {{"ref": "s"}}}}}}"#, put("s", 4096), open("s", 8192)));
    let size = |key: &str| -> Option<u64> {
        let o = curl(&m, &format!("/bench/{key}"), &["-I"]);
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length: ").map(|v| v.trim().parse().unwrap())).unwrap())
    };
    for s3 in ["blocking", "async"] {
        let prefix = format!("rn{s3}");
        let o = aeiou(Some(&m), &["run", onto.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--s3", s3]);
        ok(&o);
        assert_eq!((size(&format!("{prefix}/f0")), size(&format!("{prefix}/f1"))), (None, Some(8192)), "{s3}: t is the renamed s");
        let listed = String::from_utf8_lossy(&curl(&m, &format!("/bench?list-type=2&prefix={prefix}/"), &[]).stdout).to_string();
        let keys: Vec<&str> = listed.split("<Key>").skip(1).map(|k| k.split("</Key>").next().unwrap()).collect();
        assert_eq!(keys, [format!("{prefix}/.aeiou-namespace.json"), format!("{prefix}/f1")], "{s3}: {listed}");
        let prefix = format!("rf{s3}");
        let o = aeiou(Some(&m), &["run", from.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--s3", s3]);
        refused(&o, "rename o/f0 to o/f1: the handle open on o/f0 has an upload its close never sent; an object is made by its close, so it is renamed after it (V18)");
        assert_eq!((size(&format!("{prefix}/f0")), size(&format!("{prefix}/f1"))), (Some(4096), None), "{s3}: the older s, untouched");
        assert_eq!(open_uploads(&m, &format!("{prefix}/f0")), 0, "{s3}: s's upload was left on the store");
    }
}

#[test]
fn a_store_throttling_is_retried_and_every_retry_reported() {
    let m = minio("a_store_throttling_is_retried_and_every_retry_reported");
    let dir = tmpdir("throttled");
    let ast = dir.join("put.ast.json");
    std::fs::write(
        &ast,
        r#"{"ast": "0.36", "name": "put",
            "namespaces": {"o": {"pattern": "put/f{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
            "actors": {"gpu": {"body": [
              {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
              {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
              {"write": {"file": {"ref": "f"}, "len": 65536}},
              {"close": {"file": {"ref": "f"}}}]}}}"#,
    )
    .unwrap();
    let run = |url: &str, prefix: &str| {
        let res = crate::common::results("object", prefix);
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--results", res.prefix().to_str().unwrap()]);
        c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
        let out = ok(&c.output().unwrap());
        (out, res.json())
    };
    // straight to the server: none
    let (out, report) = run(&m.url, "calm");
    assert!(out.lines().any(|l| l == "object retries 0"), "{out}");
    assert_eq!(report["result"]["object"], serde_json::json!({"retries": 0, "retries_by_cause": {}}));
    // two requests answered 503 SlowDown: the run succeeds, and says so
    let (out, report) = run(&throttling_proxy(&m, 2), "throttled");
    assert!(out.lines().any(|l| l == "object retries 2  (503 ×2)"), "{out}");
    assert!(out.contains("WARNING: 2 object request(s) failed and were sent again inside their ops' latency (503 ×2); a 503 or 429 is the store throttling"), "{out}");
    assert_eq!(report["result"]["object"], serde_json::json!({"retries": 2, "retries_by_cause": {"503": 2}}));
    assert!(report["result"]["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().starts_with("2 object request(s) failed")), "{report}");
    assert!(curl(&m, "/bench/throttled/f0", &["-I"]).status.success());
}

/// Many small reads and then large ones hold `--buffer-mib` and the op in flight under `--s3 async`
/// (RC5: a large read took the longest-free small buffer and grew it, so in time every small one
/// was large: 256 of 4 MiB here, for one read in flight).
#[test]
fn small_reads_before_large_ones_leave_the_async_buffers_at_their_target() {
    let m = minio("small_reads_before_large_ones_leave_the_async_buffers_at_their_target");
    let dir = tmpdir("buffers");
    let ast = dir.join("sizes.ast.json");
    let f = serde_json::json!({"ref": "f"});
    let reads = |index: &str, n: i64, len: i64| serde_json::json!({"loop": {"index": index, "to": n, "body": [{"read": {"file": f, "offset": 0, "len": len}}]}});
    let doc = serde_json::json!({"ast": "0.36", "name": "sizes",
        "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1, "protocol": "s3"}},
        "actors": {"gpu": {"body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
            {"open": {"file": f, "flags": ["WRONLY", "CREAT", "TRUNC"]}}, {"write": {"file": f, "len": 4 << 20}}, {"close": {"file": f}},
            {"open": {"file": f, "flags": ["RDONLY"]}}, reads("i", 300, 4096), reads("j", 100, 4 << 20), {"close": {"file": f}}]}}});
    std::fs::write(&ast, doc.to_string()).unwrap();
    let res = crate::common::results("object", "buffers");
    ok(&aeiou(Some(&m), &["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", "o=s3://bench/buffers", "--s3", "async", "--buffer-mib", "1", "--results", res.prefix().to_str().unwrap()]));
    let rss = res.json()["result"]["counters"]["maxrss_bytes"].as_u64().unwrap();
    assert!(rss < 250 << 20, "{} MiB resident for one read of 4 MiB in flight", rss >> 20);
}

/// The objects below `prefix/`: each key past the prefix, with its size and ETag (an MD5 of
/// the bytes of an object sent in one PUT), the manifest left out.
fn objects(m: &Minio, prefix: &str) -> std::collections::BTreeMap<String, (u64, String)> {
    let mut out = std::collections::BTreeMap::new();
    let mut token = String::new();
    loop {
        let xml = String::from_utf8_lossy(&curl(m, &format!("/bench?list-type=2&prefix={prefix}/{token}"), &[]).stdout).to_string();
        let tag = |s: &str, t: &str| s.split(&format!("<{t}>")).nth(1).and_then(|r| r.split(&format!("</{t}>")).next()).map(str::to_string);
        for c in xml.split("<Contents>").skip(1) {
            let key = tag(c, "Key").unwrap();
            if !key.ends_with(".aeiou-dataset.json") {
                out.insert(key[prefix.len() + 1..].to_string(), (tag(c, "Size").unwrap().parse().unwrap(), tag(c, "ETag").unwrap()));
            }
        }
        match tag(&xml, "NextContinuationToken") {
            Some(t) => token = format!("&continuation-token={}", t.replace('+', "%2B").replace('/', "%2F").replace('=', "%3D")),
            None => return out,
        }
    }
}

/// A grow and a shrink of a dataset in an object store (`DESIGN_REVIEW.md` §3.70) leave the
/// objects a datagen of the new count sends, byte for byte, and the new count's id: the
/// shrink's removals go out in batches of `DELETE`s, from the top down, and the grow sends
/// what is missing.
#[test]
fn an_object_dataset_grows_and_shrinks_to_the_corpus_of_the_new_count() {
    let m = minio("an_object_dataset_grows_and_shrinks_to_the_corpus_of_the_new_count");
    let dir = tmpdir("resize");
    let ast = object_variant("npy_per_sample", &["train"], &dir);
    let root = dir.join("root");
    let gen = |prefix: &str, n: i64| {
        let n = format!("samples={n}");
        let e = format!("train=s3://bench/{prefix}");
        let a = ["datagen", ast.to_str().unwrap(), "--root", root.to_str().unwrap(), "--endpoint", &e, "--param", &n, "--param", "sample_mean=3000", "--param", "sample_sd=0", "--param", "files_per_directory=8", "--writers", "3"];
        ok(&aeiou(Some(&m), &[&a[..], NPY_RUN].concat()));
    };
    let id = |prefix: &str| -> String {
        let v: serde_json::Value = serde_json::from_slice(&curl(&m, &format!("/bench/{prefix}/.aeiou-dataset.json"), &[]).stdout).unwrap();
        serde_json::from_value::<aeiou::payload::Manifest>(v).unwrap().id()
    };
    gen("rz", 30);
    gen("rz18", 18);
    gen("rz30", 30);
    let out = ok(&aeiou(Some(&m), &["datagen", "--shrink", "18", "s3://bench/rz", "--writers", "3"]));
    assert!(out.contains("count 30 -> 18"), "{out}");
    assert_eq!(objects(&m, "rz"), objects(&m, "rz18"), "the shrunk corpus is not the 18-sample one");
    assert_eq!(id("rz"), id("rz18"));
    let out = ok(&aeiou(Some(&m), &["datagen", "--grow", "30", "s3://bench/rz", "--writers", "3"]));
    assert!(out.contains("count 18 -> 30: 12 file(s) to write"), "{out}");
    assert_eq!(objects(&m, "rz"), objects(&m, "rz30"), "the grown corpus is not the 30-sample one");
    assert_eq!(id("rz"), id("rz30"));
}

/// A shrink stopped after it wrote its new last file, short, and before it removed a name, then
/// settled at the old count: that file is whole again, so the corpus is the old count's, byte for
/// byte (RC4 review: the settle took the short object for the whole one, since it is there, and
/// called the corpus complete).
#[cfg(feature = "formats")]
#[test]
fn a_shrink_settled_at_the_old_count_writes_the_short_file_whole_again() {
    let m = minio("a_shrink_settled_at_the_old_count_writes_the_short_file_whole_again");
    let dir = tmpdir("unshrink");
    let ast = object_variant("tfrecord_stream", &["shards"], &dir);
    let gen = |prefix: &str| {
        let e = format!("shards=s3://bench/{prefix}");
        let mut a = vec!["datagen", ast.to_str().unwrap(), "--root", dir.to_str().unwrap(), "--endpoint", &e];
        for p in ["samples=40", "samples_per_file=7", "sample_median=2000", "batch=1", "cycle=1", "prefetch=1", "steps=1", "step_time=0", "decode=0"] {
            a.extend(["--param", p]);
        }
        ok(&aeiou(Some(&m), &a));
    };
    gen("whole");
    gen("cut");
    let whole = objects(&m, "whole");
    assert_eq!((whole.len(), objects(&m, "cut")), (6, whole.clone()));
    ok(&aeiou(Some(&m), &["datagen", "--shrink", "26", "s3://bench/cut"]));
    let short = objects(&m, "cut");
    let last = whole.keys().nth(3).unwrap().clone();
    assert!(short.len() == 4 && short[&last].0 < whole[&last].0, "{short:?}");
    // the names the shrink removed last, back; and its manifest as its last window left it
    let put = |key: &str, from: &Path| assert!(curl(&m, &format!("/bench/{key}"), &["-X", "PUT", "--data-binary", &format!("@{}", from.display())]).status.success());
    let f = dir.join("object");
    for k in whole.keys().skip(4) {
        std::fs::write(&f, curl(&m, &format!("/bench/whole/{k}"), &[]).stdout).unwrap();
        put(&format!("cut/{k}"), &f);
    }
    let get = |prefix: &str| -> serde_json::Value { serde_json::from_slice(&curl(&m, &format!("/bench/{prefix}/.aeiou-dataset.json"), &[]).stdout).unwrap() };
    let mut w = get("cut");
    w["state"] = "shrinking".into();
    let bytes: u64 = whole.values().take(3).map(|o| o.0).sum();
    w["progress"] = serde_json::json!({"from": 40, "unfinished": [[3, 6]], "claimed": 6, "claimed_to": 3, "files_written": 3, "bytes_written": bytes, "updated": 1.0, "progress_secs": 30.0});
    w["provenance"]["resizes"][0]["finished"] = serde_json::Value::Null;
    std::fs::write(&f, serde_json::to_vec(&w).unwrap()).unwrap();
    put("cut/.aeiou-dataset.json", &f);
    ok(&aeiou(Some(&m), &["datagen", "--settle", "s3://bench/cut"]));
    let after = get("cut");
    assert_eq!((after["state"].as_str(), &after["dataset"]), (Some("complete"), &get("whole")["dataset"]), "{after}");
    assert_eq!(objects(&m, "cut"), whole, "the settled corpus is not the 40-sample one");
}

/// An abstract and the files of a trace (`lines`) over an s3 dataset `d` and an s3
/// namespace `o`, in `dir`; returns the abstract's path.
fn trace_on_objects(dir: &Path, lines: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    std::fs::write(dir.join("t.jsonl"), lines).unwrap();
    let sha: String = Sha256::digest(lines.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let ast = dir.join("t.ast.json");
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "trace_s3", "doc": "t", "params": {{}},
             "datasets": {{"d": {{"layout": "whole", "pattern": "d/f{{id}}", "count": 1, "size": {{"const": 100}}, "seed": 3, "access": "map", "protocol": "s3"}}}},
             "namespaces": {{"o": {{"pattern": "o/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1, "protocol": "s3"}}}},
             "actors": {{"app": {{"count": 1, "body": [{{"trace": {{"file": "t.jsonl", "sha256": "{sha}"}}}}]}}}}}}"#
        ),
    )
    .unwrap();
    ast
}

/// The last close of a traced open of an object sends the object, as an abstract's close
/// does: one PUT, or the completion of parts all sent by the writes (here two whole ones of
/// 5 MiB), under either object API (RC1 review:
/// the trace's close dropped the handle, so its upload was discarded, no object was made,
/// and the namespace manifest listed it anyway).
#[test]
fn a_traces_close_of_an_object_sends_it() {
    let m = minio("a_traces_close_of_an_object_sends_it");
    let dir = tmpdir("trace-close");
    let ast = trace_on_objects(
        &dir,
        r#"{"aeiou_trace":1,"lanes":2,"creates":["o/small","o/large"]}
{"lane":0,"op":"open","fd":0,"path":"o/small","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":0,"op":"write","fd":0,"len":10,"ret":10}
{"lane":1,"op":"open","fd":1,"path":"o/large","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":1,"op":"write","fd":1,"len":4194304,"ret":4194304}
{"lane":1,"op":"write","fd":1,"len":4194304,"ret":4194304}
{"lane":1,"op":"write","fd":1,"len":2097152,"ret":2097152}
{"lane":0,"op":"close","fd":0}
{"lane":1,"op":"close","fd":1}"#,
    );
    let (a, r) = (ast.to_str().unwrap(), dir.join("root"));
    let r = r.to_str().unwrap();
    ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", "d=s3://bench/tcd", "--endpoint", "o=s3://bench/tco"]));
    let size = |key: &str| -> Option<u64> {
        let o = curl(&m, &format!("/bench/{key}"), &["-I"]);
        o.status.success().then(|| String::from_utf8_lossy(&o.stdout).lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length: ").map(|v| v.trim().parse().unwrap())).unwrap())
    };
    for (s3, posix) in [("blocking", "sync"), ("async", "io_uring")] {
        let o = format!("o=s3://bench/tc{s3}");
        ok(&aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/tcd", "--endpoint", &o, "--s3", s3, "--posix", posix, "--object-part-mib", "5", "--time-scale", "0"]));
        assert_eq!((size(&format!("tc{s3}/small")), size(&format!("tc{s3}/large"))), (Some(10), Some(10 << 20)), "{s3}");
        assert_eq!(open_uploads(&m, &format!("tc{s3}/large")), 0, "{s3}");
    }
}

/// A trace whose writes to an object are not in order from 0 (a multipart upload's parts as
/// they came, `FS_API_SWEEP.md` S-29) is refused before the gate: an upload is written in order
/// (V18), so the run would fail at the first write out of order; nothing is sent.
#[test]
fn a_trace_writing_an_object_out_of_order_is_refused_before_the_gate() {
    let m = minio("a_trace_writing_an_object_out_of_order_is_refused_before_the_gate");
    let dir = tmpdir("trace-unordered");
    let lines = [
        r#"{"aeiou_trace":1,"lanes":1,"creates":["o/p"]}"#,
        r#"{"lane":0,"op":"open","fd":0,"path":"o/p","flags":["WRONLY","CREAT","TRUNC"]}"#,
        r#"{"lane":0,"op":"write","fd":0,"offset":10,"len":5,"ret":5}"#,
        r#"{"lane":0,"op":"write","fd":0,"offset":0,"len":10,"ret":10}"#,
        r#"{"lane":0,"op":"close","fd":0}"#,
    ]
    .join("\n");
    let ast = trace_on_objects(&dir, &lines);
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", "d=s3://bench/tu/d", "--endpoint", "o=s3://bench/tu/o"]));
    let o = aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/tu/d", "--endpoint", "o=s3://bench/tu/o", "--time-scale", "0"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("trace `t.jsonl`: o/p (s3://bench/tu/o/p) is written out of order (a write at 10 after the end at 0)"), "{err}");
    let listed = String::from_utf8_lossy(&curl(&m, "/bench?list-type=2&prefix=tu/o/", &[]).stdout).to_string();
    assert!(!listed.contains("<Key>tu/o/p</Key>") && open_uploads(&m, "tu/o/p") == 0, "nothing was sent: {listed}");
}

/// A prefix exists by its keys, so one the trace lists and writes keys below is none of the
/// application's data (RC11: an object log of PUTs, a LIST of their prefix, and GETs was refused for the prefix
/// missing, and pyarrow's writers list theirs before the first PUT). The run warns that what else was there is not
/// shown. One below which the trace reads, looks at, or removes another's key, or writes none, is one, as it is in a directory.
#[test]
fn a_prefix_only_the_traces_keys_make_is_no_input() {
    let m = minio("a_prefix_only_the_traces_keys_make_is_no_input");
    let put = |lane: usize, fd: usize, k: &str| format!(r#"{{"lane":{lane},"op":"open","fd":{fd},"path":"{k}","flags":["WRONLY","CREAT","TRUNC"]}}
{{"lane":{lane},"op":"write","fd":{fd},"len":10,"ret":10}}
{{"lane":{lane},"op":"close","fd":{fd}}}"#);
    let list = |fd: usize, p: &str| format!(r#"{{"lane":0,"op":"open","fd":{fd},"path":"{p}","flags":["RDONLY","DIRECTORY"]}}
{{"lane":0,"op":"readdir","fd":{fd}}}
{{"lane":0,"op":"close","fd":{fd}}}"#);
    let get = |fd: usize, k: &str| format!(r#"{{"lane":0,"op":"open","fd":{fd},"path":"{k}","flags":["RDONLY"]}}
{{"lane":0,"op":"read","fd":{fd},"len":10,"ret":10}}
{{"lane":0,"op":"close","fd":{fd}}}"#);
    let head = r#"{"aeiou_trace":1,"lanes":2,"creates":["o/in/a"]}"#.to_string();
    for (i, (what, lines, missing)) in [
        ("filled", vec![put(1, 0, "o/in/a"), list(1, "o/in"), list(2, "o"), get(3, "o/in/a"), list(4, "o/in"), list(5, "d"), get(6, "d/f0")], None),
        ("listed before", vec![list(0, "o/in"), put(1, 1, "o/in/a"), list(2, "o/in")], None),
        ("listed before, and another's key read", vec![list(0, "o/in"), get(1, "o/in/b"), put(1, 2, "o/in/a")], Some("o/in")),
        ("listed before, and another's key looked at", vec![list(0, "o/in"), put(1, 1, "o/in/a"), r#"{"lane":0,"op":"stat","path":"o/in/b"}"#.to_string()], Some("o/in")),
        ("its own key before it was the trace's", vec![list(0, "o/in"), get(1, "o/in/a"), put(1, 2, "o/in/a")], Some("o/in")),
        ("a prefix in it never written below", vec![list(0, "o/in"), list(1, "o/in/sub"), put(1, 2, "o/in/a")], Some("o/in")),
        ("only listed", vec![list(0, "o/in"), put(1, 1, "o/a")], Some("o/in")),
        ("another's key in it", vec![put(1, 0, "o/in/a"), list(1, "o/in"), get(2, "o/in/b")], Some("o/in")),
        ("another's key removed from it", vec![put(1, 0, "o/in/a"), list(1, "o/in"), r#"{"lane":0,"op":"unlink","path":"o/in/b"}"#.to_string()], Some("o/in")),
        ("beside it", vec![put(1, 0, "o/in/a"), list(1, "o/inn")], Some("o/inn")),
    ].into_iter().enumerate() {
        let dir = tmpdir(&format!("prefix-{i}"));
        let ast = trace_on_objects(&dir, &[vec![head.clone()], lines].concat().join("\n"));
        let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
        let r = root.to_str().unwrap();
        if i == 0 {
            ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", "d=s3://bench/pf/d", "--endpoint", "o=s3://bench/pf/o"]));
        }
        for (s3, posix) in [("blocking", "sync"), ("async", "io_uring")] {
            let o = format!("o=s3://bench/pf{i}/{s3}");
            let run = |clean: &str| aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/pf/d", "--endpoint", &o, "--s3", s3, "--posix", posix, "--time-scale", "0", clean]);
            let Some(p) = missing else {
                let o = run("--no-clean-namespaces");
                let (out, e) = (ok(&o), String::from_utf8_lossy(&o.stderr).to_string());
                let told = if what == "filled" { "0 listed before its first key there, 1 after" } else { "1 listed before its first key there, 0 after" };
                assert!(e.contains("WARNING: trace `t.jsonl` lists") && e.contains(told), "{what}: {e}");
                // a data set the trace did not write is there, with its prefix, and the namespace's root
                let there = if what == "filled" { 3 } else { 0 };
                assert!(out.contains(&format!("trace t.jsonl: {there} input path(s) present under --root, 1 to be created absent")), "{what}: {out}");
                ok(&run("--clean-namespaces"));
                continue;
            };
            refused(&run("--clean-namespaces"), &format!("trace `t.jsonl`: {p} (s3://bench/pf{i}/{s3}{}): No such file or directory", &p[1..]));
        }
        // in a directory nothing but the directory makes it
        let e = aeiou::trace::check_root(&aeiou::load(&ast).unwrap().traces["t.jsonl"], &root, true).unwrap_err().to_string();
        assert!(e.contains(missing.unwrap_or("o/in")) && e.contains("No such file or directory"), "{what}: {e}");
    }
}

/// The export of an object log's `requests` under the bucket `b`, with what it said: as the capture's
/// own (`library`) or as MinIO's audit log, each of a method, a target below the bucket, a status, and the
/// bytes sent or, of a `GET` or a `HEAD`, the object's.
fn exported_log(dir: &Path, library: bool, requests: &[(&str, &str, i64, i64)]) -> (String, String) {
    use serde_json::json;
    let mut lines = vec![];
    if library {
        lines.push(json!({"aeiou_requests": 1, "requests": requests.len()}));
    }
    for (i, (method, target, status, n)) in requests.iter().enumerate() {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let pairs: serde_json::Map<String, serde_json::Value> = query.split('&').filter(|q| !q.is_empty()).map(|q| q.split_once('=').unwrap_or((q, ""))).map(|(k, v)| (k.to_string(), json!(v))).collect();
        // a PUT with a copy source is the store's own copy, as the library's log tells it
        let copy = *method == "COPY";
        let method = &if copy { "PUT" } else { *method };
        let sent = if *method == "PUT" && !copy { *n } else { 0 };
        let got = if matches!(*method, "GET" | "HEAD") { *n } else { 0 };
        lines.push(if library {
            let t = 1_798_855_367.0 + i as f64 / 100.0;
            json!({"start": t, "end": t + 0.001, "pid": 7, "tid": 7, "method": method, "target": format!("/b{target}"), "status": status,
                   "request": if copy { json!({"host": "127.0.0.1:9000", "content-length": "0", "x-amz-copy-source": "b/o/from"}) } else { json!({"host": "127.0.0.1:9000", "content-length": sent.to_string()}) }, "response": {"content-length": got.to_string()}})
        } else {
            let api = match (*method, path.is_empty()) {
                ("GET", true) => "ListObjectsV2",
                ("GET", _) => "GetObject",
                ("HEAD", _) => "HeadObject",
                ("DELETE", _) if pairs.contains_key("uploadId") => "AbortMultipartUpload",
                ("DELETE", _) => "DeleteObject",
                ("POST", _) if pairs.contains_key("uploads") => "NewMultipartUpload",
                ("POST", _) => "CompleteMultipartUpload",
                _ if copy => if pairs.contains_key("partNumber") { "CopyObjectPart" } else { "CopyObject" },
                _ if pairs.contains_key("partNumber") => "PutObjectPart",
                _ => "PutObject",
            };
            json!({"version": "1", "time": format!("2027-01-02T02:02:{:02}.{:02}Z", i / 100, i % 100), "trigger": "incoming", "remotehost": "127.0.0.1", "requestQuery": pairs,
                   // MinIO names what a copy read, and what it made in the path alone
                   "requestPath": format!("/b{path}"), "api": {"name": api, "bucket": "b", "object": if copy { "o/from" } else { path.trim_start_matches('/') }, "statusCode": status, "rx": sent, "tx": if *method == "HEAD" { 0 } else { got }, "timeToResponseInNS": "1000000"},
                   "responseHeader": {"Content-Length": got.to_string()}})
        });
    }
    let (log, out) = (dir.join("requests.log"), dir.join("exported.jsonl"));
    std::fs::write(&log, lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou-trace")).args(["export", log.to_str().unwrap(), "--root", "b", "-o", out.to_str().unwrap()]).output().unwrap();
    ok(&o);
    (std::fs::read_to_string(out).unwrap(), String::from_utf8_lossy(&o.stderr).to_string())
}

/// The keys below `o` of `exported`'s run on an empty prefix `at`, with their sizes, under each object API.
fn run_exported(m: &Minio, dir: &Path, exported: &str, at: &str) -> Vec<std::collections::BTreeMap<String, u64>> {
    let ast = trace_on_objects(dir, exported);
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let (r, d) = (root.to_str().unwrap(), format!("d=s3://bench/{at}/d"));
    ok(&aeiou(Some(m), &["datagen", a, "--root", r, "--endpoint", &d, "--endpoint", &format!("o=s3://bench/{at}/made")]));
    let mut all = vec![];
    for (s3, posix) in [("blocking", "sync"), ("async", "io_uring")] {
        let o = format!("o=s3://bench/{at}/{s3}");
        ok(&aeiou(Some(m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", &d, "--endpoint", &o, "--s3", s3, "--posix", posix, "--object-part-mib", "5", "--time-scale", "0"]));
        let pre = format!("{at}/{s3}");
        all.push(objects(m, &pre).into_iter().filter(|(k, _)| !k.contains(".aeiou")).map(|(k, v)| (k, v.0)).collect());
    }
    all
}

/// The markers of directories that pyarrow's writers and consoles put, empty objects with keys that end in
/// `/`, are left out of an object log's export and said (RC12: a replay put `run/tab/` as `run/tab`, and the
/// namespace's own as the endpoint's prefix itself, and MinIO then listed nothing below either).
#[test]
fn a_directory_marker_of_an_object_log_hides_nothing_in_a_replay() {
    let m = minio("a_directory_marker_of_an_object_log_hides_nothing_in_a_replay");
    let requests = [
        ("HEAD", "/o/tab/", 404, 0),
        ("PUT", "/o/", 200, 0),
        ("PUT", "/o/tab/", 200, 0),
        ("HEAD", "/o/tab/", 200, 0),
        ("GET", "/o/tab/", 200, 0),
        ("GET", "?list-type=2&prefix=o/tab/&delimiter=/", 200, 287),
        ("PUT", "/o/tab/a", 200, 10),
        ("GET", "?list-type=2&prefix=o/tab/&delimiter=/", 200, 300),
        ("GET", "/o/tab/a", 200, 10),
        ("PUT", "/o/gone/", 200, 0),
        ("GET", "?list-type=2&prefix=o/gone/&delimiter=/", 200, 287),
        ("DELETE", "/o/gone/", 204, 0),
    ];
    for library in [true, false] {
        let dir = tmpdir(&format!("marker-log-{library}"));
        let (exported, said) = exported_log(&dir, library, &requests);
        let head: serde_json::Value = serde_json::from_str(exported.lines().next().unwrap()).unwrap();
        assert_eq!((&head["creates"], &head["notes"]["directory_markers_left_out"]), (&serde_json::json!(["o/tab/a"]), &serde_json::json!(7)), "{library}: {head}");
        // a prefix of nothing but its marker is listed in the replay too, and is no data of the application's
        assert_eq!(head["marked"], serde_json::json!(["o", "o/gone", "o/tab"]), "{library}: {head}");
        assert!(said.contains("WARNING: 7 request(s) on directory markers"), "{library}: {said}");
        let want = std::collections::BTreeMap::from([("tab/a".to_string(), 10)]);
        assert_eq!(run_exported(&m, &dir, &exported, &format!("ml{library}")), [want.clone(), want], "{library}");
        let all = String::from_utf8_lossy(&curl(&m, &format!("/bench?list-type=2&prefix=ml{library}"), &[]).stdout).to_string();
        for s3 in ["blocking", "async"] {
            assert!(!all.contains(&format!("<Key>ml{library}/{s3}</Key>")), "{library}: {all}");
        }
        // a prefix that holds only a marker below it, listed before that was put and after, or not before
        let list = ("GET", "?list-type=2&prefix=o/ck/&delimiter=/", 200, 287);
        for (i, log) in [vec![("PUT", "/o/ck/s1/", 200, 0), list, ("PUT", "/o/w", 200, 5)], vec![list, ("PUT", "/o/ck/a/b/", 200, 0), list, ("PUT", "/o/w", 200, 5)]].into_iter().enumerate() {
            let dir = tmpdir(&format!("marker-below-{library}-{i}"));
            let want = std::collections::BTreeMap::from([("w".to_string(), 5)]);
            assert_eq!(run_exported(&m, &dir, &exported_log(&dir, library, &log).0, &format!("mb{library}{i}")), [want.clone(), want], "{library} {i}");
        }
    }
}

/// A part the store refused is in no object, and the replay writes none of its refusals
/// (RC12: it was a write refused and then one at the same place, and the replay, whose store refuses none,
/// stopped half way for an object written out of order).
#[test]
fn a_part_refused_is_not_replayed() {
    let m = minio("a_part_refused_is_not_replayed");
    let (big, last) = (5i64 << 20, 1000);
    let requests = [
        ("POST", "/o/ck?uploads", 200, 0),
        ("PUT", "/o/ck?partNumber=1&uploadId=u", 503, big),
        ("PUT", "/o/ck?partNumber=1&uploadId=u", 503, big),
        ("PUT", "/o/ck?partNumber=1&uploadId=u", 200, big),
        ("PUT", "/o/ck?partNumber=2&uploadId=u", 503, last),
        ("PUT", "/o/ck?partNumber=2&uploadId=u", 200, last),
        ("POST", "/o/ck?uploadId=u", 200, 0),
    ];
    for library in [true, false] {
        let dir = tmpdir(&format!("part-again-{library}"));
        let (exported, said) = exported_log(&dir, library, &requests);
        let head: serde_json::Value = serde_json::from_str(exported.lines().next().unwrap()).unwrap();
        assert_eq!((&head["notes"]["multipart_parts_refused"], head["notes"].get("multipart_parts_out_of_order")), (&serde_json::json!(3), None), "{library}: {head}");
        assert!(said.contains("WARNING: 3 multipart part(s) refused"), "{library}: {said}");
        let want = std::collections::BTreeMap::from([("ck".to_string(), (big + last) as u64)]);
        assert_eq!(run_exported(&m, &dir, &exported, &format!("pa{library}")), [want.clone(), want.clone()], "{library}");
        // refused at every try, and the upload begun again; and refused once, with the next part sent before the end
        for (i, log) in [
            [&requests[..1], &[("PUT", "/o/ck?partNumber=1&uploadId=u", 200, big)], &[requests[4]; 5], &[("DELETE", "/o/ck?uploadId=u", 204, 0)], &requests[..1], &[("PUT", "/o/ck?partNumber=1&uploadId=v", 200, big), ("PUT", "/o/ck?partNumber=2&uploadId=v", 200, last), ("POST", "/o/ck?uploadId=v", 200, 0)]].concat(),
            [&requests[..1], &[("PUT", "/o/ck?partNumber=1&uploadId=u", 503, big), ("PUT", "/o/ck?partNumber=2&uploadId=u", 200, last), ("DELETE", "/o/ck?uploadId=u", 204, 0)], &requests[..1], &[("PUT", "/o/ck?partNumber=1&uploadId=v", 200, big), ("PUT", "/o/ck?partNumber=2&uploadId=v", 200, last), ("POST", "/o/ck?uploadId=v", 200, 0)]].concat(),
        ].into_iter().enumerate() {
            let dir = tmpdir(&format!("part-never-{library}-{i}"));
            let (exported, _) = exported_log(&dir, library, &log);
            assert_eq!(run_exported(&m, &dir, &exported, &format!("pn{library}{i}")), [want.clone(), want.clone()], "{library} {i}");
        }
    }
}

/// An object the store made by a copy of its own, in parts (`s3.copy` above 8 MiB), is not made by a replay,
/// which says so (RC13: it was an upload of 0 bytes, and the replay left an empty object, exit 0); and a replay
/// that needs the object is refused before it starts, for that cause, as one is that needs a small copy's.
#[test]
fn an_object_copied_in_the_store_is_not_replayed_as_an_empty_one() {
    let m = minio("an_object_copied_in_the_store_is_not_replayed_as_an_empty_one");
    let put = ("PUT", "/o/w", 200, 5);
    let copied = [("POST", "/o/ck?uploads", 200, 0), ("COPY", "/o/ck?partNumber=1&uploadId=u", 200, 0), ("COPY", "/o/ck?partNumber=2&uploadId=u", 200, 0), ("POST", "/o/ck?uploadId=u", 200, 0)];
    let refused = |dir: &Path, exported: &str, at: &str| {
        let ast = trace_on_objects(dir, exported);
        let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
        let (r, d, o) = (root.to_str().unwrap(), format!("d=s3://bench/{at}/d"), format!("o=s3://bench/{at}/o"));
        ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", &d, "--endpoint", &o]));
        let out = aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", &d, "--endpoint", &o, "--time-scale", "0"]);
        assert_ne!(out.status.code(), Some(0), "{at}");
        assert!(!objects(&m, &format!("{at}/o")).keys().any(|k| k.ends_with("/w") || k == "w"), "{at}: the replay had begun");
        String::from_utf8_lossy(&out.stderr).to_string()
    };
    for library in [true, false] {
        let dir = tmpdir(&format!("copy-big-{library}"));
        let (exported, said) = exported_log(&dir, library, &[&copied[..], &[put]].concat());
        let head: serde_json::Value = serde_json::from_str(exported.lines().next().unwrap()).unwrap();
        assert_eq!((&head["creates"], &head["notes"]["multipart_copies_left_out"], head["opens"].as_u64()), (&serde_json::json!(["o/w"]), &serde_json::json!(1), Some(1)), "{library}: {head}");
        assert!(said.contains("WARNING: 1 multipart upload(s)") && said.contains("`o/ck`"), "{library}: {said}");
        let want = std::collections::BTreeMap::from([("w".to_string(), 5)]);
        assert_eq!(run_exported(&m, &dir, &exported, &format!("cb{library}")), [want.clone(), want], "{library}");
        // read afterwards, listed, or looked at and removed; the object of a small copy; and one over an object of the trace's own
        let small = ("COPY", "/o/ck", 200, 0);
        let (read, list) = (("GET", "/o/ck", 200, 9), ("GET", "?list-type=2&prefix=o/&delimiter=/", 200, 300));
        for (i, log) in [
            [&[put], &copied[..], &[read]].concat(),
            [&[put], &copied[..], &[("HEAD", "/o/ck", 200, 9), ("DELETE", "/o/ck", 204, 0)]].concat(),
            vec![put, small, read],
            [&[put, ("PUT", "/o/ck", 200, 3)], &copied[..], &[read]].concat(),
            vec![put, ("PUT", "/o/ck", 200, 9), ("DELETE", "/o/ck", 204, 0), small, read],
            // one the trace deletes and never made is its input, copied or not
            vec![put, small, ("DELETE", "/o/ck", 204, 0)],
        ].into_iter().enumerate() {
            let dir = tmpdir(&format!("copy-read-{library}-{i}"));
            let said = refused(&dir, &exported_log(&dir, library, &log).0, &format!("cr{library}{i}"));
            assert!(said.contains("o/ck") && said.contains("a copy inside the store") && said.contains("under a data set's root") && !said.contains("an earlier replay"), "{library} {i}: {said}");
        }
        // nor with a delete of one that is not there, which a store answers as any other (RC13: a `latest` put once,
        // and then deleted and copied anew at each checkpoint, was refused)
        let (rm, no) = (("DELETE", "/o/ck", 204, 0), ("HEAD", "/o/ck", 404, 0));
        for (i, log) in [
            vec![("PUT", "/o/ck", 200, 9), rm, put, small, rm, small, rm],
            vec![("PUT", "/o/ck", 200, 9), rm, small, no, rm, ("PUT", "/o/ck", 200, 3), ("GET", "/o/ck", 200, 3), rm, put],
            vec![("PUT", "/o/ck", 200, 9), small, ("HEAD", "/o/ck", 200, 9), rm, no, small, rm, put],
        ].into_iter().enumerate() {
            let dir = tmpdir(&format!("copy-rm-{library}-{i}"));
            let want = std::collections::BTreeMap::from([("w".to_string(), 5)]);
            assert_eq!(run_exported(&m, &dir, &exported_log(&dir, library, &log).0, &format!("cd{library}{i}")), [want.clone(), want], "{library} {i}");
        }
        // nothing is wrong with what the replay has as the program did
        let dir = tmpdir(&format!("copy-fine-{library}"));
        let log = [&[put, ("PUT", "/o/ck", 200, 9)], &copied[..], &[read, list, ("PUT", "/o/ck", 200, 4), ("GET", "/o/ck", 200, 4)]].concat();
        let want = std::collections::BTreeMap::from([("w".to_string(), 5), ("ck".to_string(), 4)]);
        assert_eq!(run_exported(&m, &dir, &exported_log(&dir, library, &log).0, &format!("cf{library}")), [want.clone(), want], "{library}");
    }
}

/// Of the objects copies inside the store made, a run looks up before the gate those the trace uses and did not
/// make itself, each once (RC13: every one of them was, 20 s for 20,000 on a store of this machine, whatever the
/// trace did with them). Under a directory an unlink of one that is not there fails, so it is refused there.
#[test]
fn only_the_copied_objects_a_trace_needs_are_looked_up() {
    struct Counts(PathBuf, std::cell::RefCell<Vec<String>>);
    impl aeiou::endpoint::Place for Counts {
        fn at(&self, rel: &str) -> PathBuf {
            self.1.borrow_mut().push(rel.to_string());
            self.0.join(rel)
        }
    }
    let dir = tmpdir("copies-looked-up");
    let root = dir.join("root");
    std::fs::create_dir_all(root.join("o")).unwrap();
    let looked = |copied: &[&str], lines: &str| {
        let copied: serde_json::Map<String, serde_json::Value> = copied.iter().map(|k| (k.to_string(), "CopyObject".into())).collect();
        let head = serde_json::json!({"aeiou_trace": 1, "lanes": 1, "creates": ["o/w"], "copied": copied});
        let ast = trace_on_objects(&dir, &format!("{head}\n{lines}"));
        let place = Counts(root.clone(), Default::default());
        let r = aeiou::trace::check_root(&aeiou::load(&ast).unwrap().traces["t.jsonl"], &place, true).map(|_| ()).map_err(|e| e.to_string());
        (r, place.1.into_inner().into_iter().filter(|p| p.starts_with("o/c")).collect::<Vec<_>>())
    };
    let w = r#"{"lane":0,"op":"open","fd":0,"path":"o/w","flags":["WRONLY","CREAT","TRUNC"]}
{"lane":0,"op":"close","fd":0}
"#;
    let stat = r#"{"lane":0,"op":"stat","path":"o/c1"}
"#;
    assert_eq!(looked(&["o/c0", "o/c1", "o/c2"], w), (Ok(()), vec![]));
    std::fs::write(root.join("o/c1"), "x").unwrap();
    assert_eq!(looked(&["o/c0", "o/c1", "o/c2"], &format!("{w}{stat}")), (Ok(()), vec!["o/c1".to_string()]));
    let rm = r#"{"lane":0,"op":"unlink","path":"o/c1"}
"#;
    let said = looked(&["o/c1"], &format!("{w}{rm}{rm}")).0.unwrap_err();
    assert!(said.contains("o/c1") && said.contains("a copy inside the store"), "{said}");
}

/// A trace replays what the application called, whatever it was, so on a name placed in an
/// object store it issues what an abstract may not (V18): each is answered the object way,
/// with the errno its trace line expects. An upload is written in order from 0 (`ESPIPE`
/// elsewhere), read through no handle that writes it (`EBADF`), never truncated, allocated,
/// or opened `RDWR`; a handle that reads writes nothing; a rename
/// stays in the store (`EXDEV`); `mkdir` and `rmdir` send nothing. The input the trace reads
/// is checked in the store before the gate, under both object APIs.
#[test]
fn a_trace_on_object_names_gets_the_object_answers() {
    let m = minio("a_trace_on_object_names_gets_the_object_answers");
    let dir = tmpdir("trace");
    let lines = [
        r#"{"aeiou_trace":1,"lanes":1,"creates":["o/a","o/b","o/e"]}"#,
        r#"{"lane":0,"op":"open","fd":0,"path":"d/f0","flags":["RDONLY"]}"#,
        r#"{"lane":0,"op":"read","fd":0,"offset":0,"len":100,"ret":100}"#,
        r#"{"lane":0,"op":"read","fd":0,"offset":0,"len":0,"ret":0}"#,
        r#"{"lane":0,"op":"read","fd":0,"offset":4096,"len":100,"ret":0}"#,
        r#"{"lane":0,"op":"write","fd":0,"offset":0,"len":1,"ret":"EBADF"}"#,
        r#"{"lane":0,"op":"close","fd":0}"#,
        r#"{"lane":0,"op":"open","fd":1,"path":"o/a","flags":["WRONLY","CREAT","TRUNC"]}"#,
        r#"{"lane":0,"op":"write","fd":1,"len":10,"ret":10}"#,
        r#"{"lane":0,"op":"write","fd":1,"offset":100,"len":10,"ret":"ESPIPE"}"#,
        r#"{"lane":0,"op":"read","fd":1,"offset":0,"len":10,"ret":"EBADF"}"#,
        r#"{"lane":0,"op":"ftruncate","fd":1,"len":0,"ret":"EOPNOTSUPP"}"#,
        r#"{"lane":0,"op":"fallocate","fd":1,"len":10,"ret":"EOPNOTSUPP"}"#,
        r#"{"lane":0,"op":"truncate","path":"o/a","len":0,"ret":"EOPNOTSUPP"}"#,
        r#"{"lane":0,"op":"ioctl","fd":1,"request":"FIONREAD"}"#,
        r#"{"lane":0,"op":"ioctl","fd":1,"request":"TCGETS","ret":"ENOTTY"}"#,
        r#"{"lane":0,"op":"open","fd":2,"path":"o/a","flags":["RDWR"],"ret":"EOPNOTSUPP"}"#,
        r#"{"lane":0,"op":"mkdir","path":"o/sub"}"#,
        r#"{"lane":0,"op":"rmdir","path":"o/sub"}"#,
        r#"{"lane":0,"op":"close","fd":1}"#,
        r#"{"lane":0,"op":"rename","path":"o/a","to":"local/x","ret":"EXDEV"}"#,
        r#"{"lane":0,"op":"rename","path":"o/a","to":"o/b"}"#,
        r#"{"lane":0,"op":"stat","path":"o/a","ret":"ENOENT"}"#,
        r#"{"lane":0,"op":"stat","path":"o/b"}"#,
        r#"{"lane":0,"op":"unlink","path":"o/b"}"#,
        r#"{"lane":0,"op":"open","fd":3,"path":"o/e","flags":["WRONLY","CREAT","TRUNC"]}"#,
        r#"{"lane":0,"op":"close","fd":3}"#,
        r#"{"lane":0,"op":"rename","path":"o/none","to":"o/x","ret":"ENOENT"}"#,
    ]
    .join("\n");
    let ast = trace_on_objects(&dir, &lines);
    let (a, root) = (ast.to_str().unwrap(), dir.join("root"));
    let r = root.to_str().unwrap();
    ok(&aeiou(Some(&m), &["datagen", a, "--root", r, "--endpoint", "d=s3://bench/tr/d", "--endpoint", "o=s3://bench/tr/o"]));
    for (i, (s3, posix)) in [("blocking", "sync"), ("async", "io_uring")].into_iter().enumerate() {
        let o = format!("o=s3://bench/tr/o{i}");
        let out = ok(&aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/tr/d", "--endpoint", &o, "--s3", s3, "--posix", posix, "--time-scale", "0"]));
        assert!(out.contains("trace t.jsonl: 1 input path(s) present under --root, 3 to be created absent"), "{s3}: {out}");
        assert!(out.contains("expected-errors 11"), "{s3}: {out}");
        let listed = String::from_utf8_lossy(&curl(&m, &format!("/bench?list-type=2&prefix=tr/o{i}/"), &[]).stdout).to_string();
        assert!(!listed.contains(&format!("tr/o{i}/a<")) && !listed.contains(&format!("tr/o{i}/b<")) && listed.contains(".aeiou-namespace.json"), "{s3}: {listed}");
        // an object opened for writing and closed with nothing written is one empty PUT
        assert!(listed.contains(&format!("<Key>tr/o{i}/e</Key>")) && listed.contains("<Size>0</Size>"), "{s3}: {listed}");
    }
    // a store that refuses the credentials: the run fails before the gate, naming the store
    let o = Command::new(env!("CARGO_BIN_EXE_aeiou"))
        .args(["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/tr/d", "--endpoint", "o=s3://bench/tr/o8", "--time-scale", "0"])
        .env_remove("AEIOU_CONFIG")
        .env("AWS_ENDPOINT_URL", &m.url)
        .env("AWS_ACCESS_KEY_ID", USER)
        .env("AWS_SECRET_ACCESS_KEY", "not-the-secret")
        .env("AWS_REGION", "us-east-1")
        .env("AWS_ALLOW_HTTP", "true")
        .output()
        .unwrap();
    refused(&o, "s3://bench/tr/");
    assert!(String::from_utf8_lossy(&o.stderr).contains("403"), "{}", String::from_utf8_lossy(&o.stderr));
    // the input the trace reads, missing in the store, is refused before the gate, named there
    curl(&m, "/bench/tr/d/f0", &["-X", "DELETE"]);
    let o = aeiou(Some(&m), &["run", a, "--replicas", "1", "--root", r, "--endpoint", "d=s3://bench/tr/d", "--endpoint", "o=s3://bench/tr/o9", "--time-scale", "0"]);
    refused(&o, "trace `t.jsonl`: d/f0 (s3://bench/tr/d/f0): No such file or directory");
}

/// A namespace in an object store reports no `st_blksize` (contract 0.12): a parameter reading
/// it takes its fallback, and nothing is probed under its prefix.
#[test]
fn an_object_namespace_reports_no_st_blksize_and_takes_the_fallback() {
    let m = minio("an_object_namespace_reports_no_st_blksize_and_takes_the_fallback");
    let dir = tmpdir("ns-blksize");
    let doc = serde_json::json!({
        "ast": "0.36", "name": "w",
        "params": {"b": {"default": {"from": "st_blksize", "of": "o", "fallback": 4096}}},
        "namespaces": {"o": {"pattern": "out/o{n}", "fields": {"n": "int"}, "size": "as_written", "seed": 7, "protocol": "s3"}},
        "actors": {"gpu": {"body": [
            {"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"n": 0}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT", "TRUNC"]}},
            {"write": {"file": {"ref": "f"}, "len": {"param": "b"}}},
            {"close": {"file": {"ref": "f"}}}]}}
    });
    let ast = dir.join("w.ast.json");
    std::fs::write(&ast, doc.to_string()).unwrap();
    let root = dir.join("root");
    let out = ok(&aeiou(Some(&m), &["run", ast.to_str().unwrap(), "--replicas", "1", "--root", root.to_str().unwrap(), "--endpoint", "o=s3://bench/ns"]));
    assert!(out.contains("storage-reported: b=4096 (st_blksize of `o`: the fallback, none reported)"), "{out}");
    assert!(!root.join("out").exists(), "nothing probed on the local root for an object namespace");
}

/// `ast` run on `s3://bench/PREFIX` through `url`, a server's or a proxy's, with its report.
fn run_at(m: &Minio, url: &str, dir: &Path, ast: &Path, prefix: &str, extra: &[&str]) -> (Output, crate::common::Results) {
    let res = crate::common::results("object", "at");
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.args(["run", ast.to_str().unwrap(), "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{prefix}"), "--results", res.prefix().to_str().unwrap()]).args(extra);
    c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
    (c.output().unwrap(), res)
}

/// `open`, `write` of `len`, and `close` of the object bound to `f`.
fn put_object(len: u64) -> String {
    format!(r#"{{"open": {{"file": {{"ref": "f"}}, "flags": ["WRONLY", "CREAT", "TRUNC"]}}}}, {{"write": {{"file": {{"ref": "f"}}, "len": {len}}}}}, {{"close": {{"file": {{"ref": "f"}}}}}}"#)
}

/// A write's part buffer goes back to the pool of the thread that filled it, whichever of the
/// runtime's threads the store let go of it on: under `--s3 async` each object's last part went
/// to a worker's pool, where nothing takes one, and the loop made another, 8 MiB resident for
/// every object closed (RC3 review: 1.6 GB for 200 objects of 4 KiB).
#[test]
fn a_loop_writing_many_objects_keeps_no_buffer_for_each() {
    let m = minio("a_loop_writing_many_objects_keeps_no_buffer_for_each");
    let dir = tmpdir("many");
    let ast = dir.join("many.ast.json");
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "many",
                "namespaces": {{"o": {{"pattern": "o/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1, "protocol": "s3"}}}},
                "actors": {{"gpu": {{"body": [{{"loop": {{"index": "i", "to": 60, "body": [{{"let": {{"name": "f", "value": {{"object": {{"namespace": "o", "fields": {{"k": {{"index": "i"}}}}}}}}}}}}, {}]}}}}]}}}}}}"#,
            put_object(4096)
        ),
    )
    .unwrap();
    for s3 in ["blocking", "async"] {
        let (o, res) = run_at(&m, &m.url, &dir, &ast, s3, &["--replicas", "1", "--s3", s3]);
        ok(&o);
        let rss = res.json()["result"]["counters"]["maxrss_bytes"].as_u64().unwrap();
        assert!(rss < 200 << 20, "--s3 {s3}: {} MiB resident for 60 objects of 4 KiB written one after another", rss >> 20);
    }
}

/// What a proxy does with a request, by its line and its headers.
enum Act {
    /// Send it on, and its answer back.
    Pass,
    /// Close the connection with nothing sent on.
    Reset,
    /// Send it on, and half of its answer's body back, then close.
    Cut,
    /// Send it on, take its answer, and close with none of it sent back.
    Lose,
    /// Send it on, and answer here, 500, whatever its answer.
    Fail,
    /// Keep it, with nothing sent on and no answer, for as long as the client waits.
    Hold,
    /// Answer it here, 200 with this body.
    Say(&'static str),
    /// Answer it here, 501.
    Lack,
}

/// A proxy to `m` that reads the requests one by one: it does with each what `act` says, and
/// keeps their lines. Its URL, and the lines.
fn reading_proxy(m: &Minio, act: impl Fn(&str, &str) -> Act + Send + Sync + 'static) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{BufRead, BufReader, Read, Write};
    fn head(r: &mut impl BufRead) -> Option<String> {
        let mut h = String::new();
        while !h.ends_with("\r\n\r\n") {
            if r.read_line(&mut h).ok()? == 0 {
                return None;
            }
        }
        Some(h)
    }
    fn header<'a>(h: &'a str, name: &str) -> Option<&'a str> {
        h.lines().skip(1).filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim())
    }
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let upstream = m.url.trim_start_matches("http://").to_string();
    let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let (act, seen) = (std::sync::Arc::new(act), lines.clone());
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { return };
            let mut s = std::net::TcpStream::connect(&upstream).unwrap();
            let (act, seen) = (act.clone(), seen.clone());
            std::thread::spawn(move || {
                let (mut from_c, mut from_s) = (BufReader::new(c.try_clone().unwrap()), BufReader::new(s.try_clone().unwrap()));
                // `None` ends the connection: closed by either side, or by the act
                while (|| {
                    let h = head(&mut from_c)?;
                    let line = h.lines().next()?.trim_end_matches(" HTTP/1.1").to_string();
                    let mut body = vec![0u8; header(&h, "content-length").map_or(0, |v| v.parse().unwrap())];
                    from_c.read_exact(&mut body).ok()?;
                    seen.lock().unwrap().push(line.clone());
                    let act = act(&line, &h);
                    match act {
                        Act::Reset => return None,
                        Act::Say(b) => return write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\n\r\n{b}", b.len()).ok(),
                        Act::Lack => return c.write_all(b"HTTP/1.1 501 Not Implemented\r\nContent-Length: 0\r\n\r\n").ok(),
                        Act::Hold => {
                            let _ = from_c.read(&mut [0u8]);
                            return None;
                        }
                        Act::Pass | Act::Cut | Act::Lose | Act::Fail => {}
                    }
                    s.write_all(h.as_bytes()).ok()?;
                    s.write_all(&body).ok()?;
                    let h = head(&mut from_s)?;
                    let mut back = h.clone().into_bytes();
                    let at = back.len();
                    if header(&h, "transfer-encoding") == Some("chunked") {
                        loop {
                            let mut size = String::new();
                            from_s.read_line(&mut size).ok()?;
                            let mut chunk = vec![0u8; usize::from_str_radix(size.trim(), 16).unwrap() + 2];
                            from_s.read_exact(&mut chunk).ok()?;
                            back.extend_from_slice(size.as_bytes());
                            back.extend_from_slice(&chunk);
                            if chunk.len() == 2 {
                                break;
                            }
                        }
                    } else if !line.starts_with("HEAD ") {
                        back.resize(at + header(&h, "content-length").map_or(0, |v| v.parse().unwrap()), 0);
                        from_s.read_exact(&mut back[at..]).ok()?;
                    }
                    match act {
                        Act::Cut => {
                            let _ = c.write_all(&back[..at + (back.len() - at) / 2]);
                            return None;
                        }
                        Act::Lose => return None,
                        Act::Fail => return c.write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n").ok(),
                        _ => {}
                    }
                    c.write_all(&back).ok()
                })()
                .is_some()
                {}
                let _ = c.shutdown(std::net::Shutdown::Both);
                let _ = s.shutdown(std::net::Shutdown::Both);
            });
        }
    });
    (url, lines)
}

/// An abstract of one actor `gpu` whose body, over the namespace `o` of objects `o/f{k}`, is
/// `body`, with `f` bound to `f0`, as a file in `dir`.
fn on_objects(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(format!("{name}.ast.json"));
    let ast = format!(
        r#"{{"ast": "0.36", "name": "{name}",
            "namespaces": {{"o": {{"pattern": "o/f{{k}}", "fields": {{"k": "int"}}, "size": "as_written", "seed": 1, "protocol": "s3"}}}},
            "actors": {{"gpu": {{"body": [{{"let": {{"name": "f", "value": {{"object": {{"namespace": "o", "fields": {{"k": 0}}}}}}}}}}, {body}]}}}}}}"#
    );
    std::fs::write(&p, ast).unwrap();
    p
}

/// An `unlink`, and a `rename`'s second half, is one `DELETE` of the key (§16's table), sent
/// again when the connection breaks, as the other requests are: it was a bulk `DeleteObjects`
/// (`POST /BUCKET?delete`), and the first connection to break under one failed the run (RC3 review).
#[test]
fn an_unlink_is_a_delete_and_is_sent_again() {
    let m = minio("an_unlink_is_a_delete_and_is_sent_again");
    let dir = tmpdir("delete");
    let bind = r#"{"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 1}}}}}"#;
    let ast = on_objects(&dir, "del", &format!(r#"{}, {bind}, {{"rename": {{"from": {{"ref": "f"}}, "to": {{"ref": "g"}}}}}}, {{"unlink": {{"file": {{"ref": "g"}}}}}}"#, put_object(4096)));
    for s3 in ["blocking", "async"] {
        let resets = std::sync::atomic::AtomicUsize::new(0);
        let (url, lines) = reading_proxy(&m, move |line, _| if line.starts_with("DELETE ") && resets.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 { Act::Reset } else { Act::Pass });
        let (o, res) = run_at(&m, &url, &dir, &ast, s3, &["--replicas", "1", "--s3", s3]);
        let lines = lines.lock().unwrap().clone();
        assert!(!lines.iter().any(|l| l.contains("?delete")), "{lines:?}");
        // (the root's mark, made before the run and taken away after it)
        let mark = |m: &str| lines.iter().filter(|l| l.starts_with(m) && l.ends_with("/.aeiou-namespace.started")).count();
        assert_eq!((mark("PUT "), mark("DELETE ")), (1, 1), "{lines:?}");
        let of = |k: &str| lines.iter().filter(|l| **l == format!("DELETE /bench/{s3}/{k}")).count();
        let out = ok(&o);
        // the rename's was reset once and sent again
        assert_eq!((of("f0"), of("f1")), (2, 1), "{lines:?}");
        assert!(out.lines().any(|l| l.starts_with("object retries 1  (")), "{out}");
        assert_eq!(res.json()["result"]["object"]["retries"], 1);
        assert!(!curl(&m, &format!("/bench/{s3}/f0"), &["-I"]).status.success() && !curl(&m, &format!("/bench/{s3}/f1"), &["-I"]).status.success());
    }
}

/// A prefix a run is at work on is no other's, as a directory is (RC5 review: neither was
/// guarded), by a conditional `PUT`; a store that has none is asked once, not ten times, and still
/// refuses the second by a look.
#[test]
fn a_prefix_in_use_is_refused() {
    let m = minio("a_prefix_in_use_is_refused");
    let dir = tmpdir("inuse");
    let ast = on_objects(&dir, "inuse", &put_object(4096));
    let far = {
        let mut o = aeiou::claim::owner("x", "aeiou run");
        (o["host"], o["boot_id"], o["machine_id"]) = ("far".into(), "b".into(), "m".into());
        serde_json::json!({"owner": o}).to_string()
    };
    for (prefix, lacks) in [("has", false), ("lacks", true)] {
        let (url, lines) = reading_proxy(&m, move |line, head| if lacks && line.starts_with("PUT ") && head.to_ascii_lowercase().contains("\r\nif-") { Act::Lack } else { Act::Pass });
        let sign = format!("/bench/{prefix}/.aeiou-namespace.started");
        assert!(curl(&m, &sign, &["-X", "PUT", "--data-binary", &far]).status.success());
        for more in [&["--replicas", "1"][..], &["--replicas", "1", "--clean-namespaces"]] {
            let (o, _) = run_at(&m, &url, &dir, &ast, prefix, more);
            refused(&o, "in use by `aeiou run` on far, pid ");
            refused(&o, &format!("aws s3api put-object --bucket 'bench' --key '{prefix}/.aeiou-namespace.started'"));
        }
        // what that command does
        assert!(curl(&m, &sign, &["-X", "PUT", "--data-binary", ""]).status.success());
        let (o, res) = run_at(&m, &url, &dir, &ast, prefix, &["--replicas", "1"]);
        ok(&o);
        assert_eq!(res.json()["result"]["object"]["retries"], 0);
        assert!(!curl(&m, &sign, &["-I"]).status.success());
        let puts = lines.lock().unwrap().iter().filter(|l| l.starts_with("PUT ") && l.ends_with(".started")).count();
        assert_eq!(puts, if lacks { 2 } else { 1 });
    }
}

/// Of datagens begun together at one empty prefix one writes it and the others are refused, as in a
/// directory (RC5 review: all succeeded, and which corpus was there was not known).
#[test]
fn of_datagens_begun_together_at_a_prefix_one_writes() {
    let m = minio("of_datagens_begun_together_at_a_prefix_one_writes");
    let dir = tmpdir("together");
    let ast = |seed: u64| {
        let p = dir.join(format!("d{seed}.ast.json"));
        std::fs::write(&p, format!(r#"{{"ast": "0.36", "name": "t", "datasets": {{"d": {{"protocol": "s3", "layout": "whole", "access": "map", "pattern": "d/f_{{id}}", "count": 60, "size": {{"const": 3000}}, "seed": {seed}}}}}, "actors": {{"gpu": {{"body": []}}}}}}"#)).unwrap();
        p
    };
    let asts = [ast(1), ast(2), ast(3)];
    for round in 0..3 {
        let kids: Vec<_> = asts
            .iter()
            .map(|a| {
                let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
                c.args(["datagen", a.to_str().unwrap(), "--writers", "1", "--root", dir.to_str().unwrap(), "--endpoint", &format!("d=s3://bench/r{round}")]);
                c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &m.url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
                c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap()
            })
            .collect();
        let ends: Vec<Output> = kids.into_iter().map(|k| k.wait_with_output().unwrap()).collect();
        assert_eq!(ends.iter().filter(|o| o.status.success()).count(), 1, "{ends:?}");
        for o in ends.iter().filter(|o| !o.status.success()) {
            let e = String::from_utf8_lossy(&o.stderr);
            assert!(["in use by `aeiou datagen` on ", "another datagen has just written ", " is not empty", "did not finish"].iter().any(|w| e.contains(w)), "{e}");
        }
        assert!(!curl(&m, &format!("/bench/r{round}/d/.aeiou-claim"), &["-I"]).status.success());
    }
}

/// What `object_store` sends again past the head of an answer is counted too: a `GET` whose
/// body breaks off, resumed from there, and a `CopyObject` answered 200 with an error in its
/// body. Both were inside their ops' latency under `object retries 0` (RC3 review).
#[test]
fn a_body_that_breaks_off_or_holds_an_error_is_a_counted_retry() {
    let m = minio("a_body_that_breaks_off_or_holds_an_error_is_a_counted_retry");
    let dir = tmpdir("cut");
    let first = |act: fn() -> Act, is: fn(&str, &str) -> bool| {
        let n = std::sync::atomic::AtomicUsize::new(0);
        move |line: &str, head: &str| if is(line, head) && n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 { act() } else { Act::Pass }
    };
    let read = r#"{"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "f"}, "len": 262144}}, {"close": {"file": {"ref": "f"}}}"#;
    let ast = on_objects(&dir, "cut", &format!("{}, {read}", put_object(262144)));
    let (url, _) = reading_proxy(&m, first(|| Act::Cut, |line, head| line.starts_with("GET ") && head.to_ascii_lowercase().contains("\r\nrange:")));
    let (o, res) = run_at(&m, &url, &dir, &ast, "cut", &["--replicas", "1"]);
    let out = ok(&o);
    assert!(out.lines().any(|l| l == "object retries 1  (body ×1)"), "{out}");
    assert!(out.contains("WARNING: 1 object request(s) failed and were sent again"), "{out}");
    assert_eq!(res.json()["result"]["object"], serde_json::json!({"retries": 1, "retries_by_cause": {"body": 1}}));

    let bind = r#"{"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": 1}}}}}"#;
    let ast = on_objects(&dir, "copy", &format!(r#"{}, {bind}, {{"rename": {{"from": {{"ref": "f"}}, "to": {{"ref": "g"}}}}}}"#, put_object(4096)));
    let (url, _) = reading_proxy(&m, first(|| Act::Say("<Error><Code>SlowDown</Code></Error>"), |_, head| head.to_ascii_lowercase().contains("\r\nx-amz-copy-source:")));
    let (o, _) = run_at(&m, &url, &dir, &ast, "copy", &["--replicas", "1"]);
    let out = ok(&o);
    assert!(out.lines().any(|l| l == "object retries 1  (200 SlowDown ×1)"), "{out}");
    assert!(curl(&m, "/bench/copy/f1", &["-I"]).status.success());
}

/// The bytes of an object's writes are made before each write's clock, and counted, as a POSIX
/// write's are: they were made inside it, and in no number (RC3 review).
#[test]
fn an_objects_bytes_are_made_before_its_writes_clocks_and_counted() {
    let m = minio("an_objects_bytes_are_made_before_its_writes_clocks_and_counted");
    let dir = tmpdir("made");
    // seven writes that fill no part, so send nothing, then one that fills two and a bit
    let write = |len: u64| format!(r#"{{"write": {{"file": {{"ref": "f"}}, "len": {len}}}}}"#);
    let body = format!(
        r#"{{"open": {{"file": {{"ref": "f"}}, "flags": ["WRONLY", "CREAT", "TRUNC"]}}}}, {}, {}, {{"close": {{"file": {{"ref": "f"}}}}}}"#,
        vec![write(1 << 20); 7].join(", "),
        write(10 << 20)
    );
    let ast = on_objects(&dir, "made", &body);
    for s3 in ["blocking", "async"] {
        let (o, res) = run_at(&m, &m.url, &dir, &ast, s3, &["--replicas", "1", "--s3", s3]);
        let out = ok(&o);
        assert!(out.lines().any(|l| l.starts_with("write buffers made: 17.00 MiB in ")), "{out}");
        let fill = &res.json()["result"]["fill"];
        assert_eq!((fill["bytes"].as_u64(), fill["each"]["count"].as_u64()), (Some(17 << 20), Some(8)), "{fill}");
        // the object is the payload whole, whatever parts its writes filled
        let whole = curl(&m, &format!("/bench/{s3}/f0"), &[]).stdout;
        assert_eq!(whole.len(), 17 << 20);
        assert!(whole == curl(&m, "/bench/blocking/f0", &[]).stdout, "--s3 {s3}: other bytes than under blocking");
    }
}

/// A key that ends in `/` (the "folder" a console makes) is the directory it marks: the root's
/// own is no object of it, neither refused nor counted by a listing, and one below it, which the
/// engine cannot name and so cannot delete, is refused by name rather than reported emptied
/// (RC3 review: `mk/` was read as `mk/mk`, counted, and "emptied" with nothing deleted).
#[test]
fn a_folder_marker_is_the_directory_it_marks() {
    let m = minio("a_folder_marker_is_the_directory_it_marks");
    let dir = tmpdir("marker");
    let mark = |key: &str| assert!(curl(&m, &format!("/bench/{key}"), &["-X", "PUT"]).status.success());
    let ast = on_objects(&dir, "mk", &put_object(4096));
    mark("mk/");
    ok(&run_at(&m, &m.url, &dir, &ast, "mk", &["--replicas", "1"]).0);
    // the object of that run goes, the marker stays, and the run that empties the root passes
    let out = ok(&run_at(&m, &m.url, &dir, &ast, "mk", &["--replicas", "1", "--clean-namespaces"]).0);
    assert!(out.contains("namespace root s3://bench/mk emptied"), "{out}");
    // a marker below the root
    mark("deep/sub/");
    mark("deep/.aeiou-namespace.started"); // a run wrote there
    refused(&run_at(&m, &m.url, &dir, &ast, "deep", &["--replicas", "1"]).0, "namespace `o` root s3://bench/deep is not empty (1 objects, e.g. s3://bench/deep/sub)");
    refused(&run_at(&m, &m.url, &dir, &ast, "deep", &["--replicas", "1", "--clean-namespaces"]).0, "s3://bench/deep/sub is still there after its DELETE");
    // and again: a clean that did not empty the root leaves it a run's, its manifest deleted first
    mark("half/sub/");
    mark("half/.aeiou-namespace.json");
    for _ in 0..2 {
        refused(&run_at(&m, &m.url, &dir, &ast, "half", &["--replicas", "1", "--clean-namespaces"]).0, "s3://bench/half/sub is still there after its DELETE");
    }

    // a dataset's directories marked: datagen takes the root, and the walk counts what it holds
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let ast = ast.to_str().unwrap();
    let params = ["--param", "samples=1300", "--param", "steps=2", "--param", "workers=1", "--param", "step_time=0"];
    let root = dir.join("root");
    let at = ["--root", root.to_str().unwrap(), "--endpoint", "train=s3://bench/marked"];
    mark("marked/");
    ok(&aeiou(Some(&m), &[&["datagen", ast][..], &at, &params].concat()));
    mark("marked/00000/");
    let out = ok(&aeiou(Some(&m), &[&["run", ast, "--replicas", "1"][..], &at, &params].concat()));
    assert!(out.contains("readdir=1"), "{out}");
}

/// A thread that writes small objects holds one part buffer, and the limits check says what the
/// writers hold together: each took two, and no line said so (RC3 review: 836 MiB for 64).
#[test]
fn a_writer_of_small_objects_holds_one_part_buffer_and_the_limits_say_so() {
    let m = minio("a_writer_of_small_objects_holds_one_part_buffer_and_the_limits_say_so");
    let dir = tmpdir("writers");
    let ast = dir.join("writers.ast.json");
    std::fs::write(
        &ast,
        format!(
            r#"{{"ast": "0.36", "name": "writers",
                "namespaces": {{"o": {{"pattern": "o/f{{a}}", "fields": {{"a": "int"}}, "size": "as_written", "seed": 1, "protocol": "s3"}}}},
                "actors": {{"gpu": {{"body": [{{"let": {{"name": "f", "value": {{"object": {{"namespace": "o", "fields": {{"a": {{"actor": "id"}}}}}}}}}}}}, {}]}}}}}}"#,
            put_object(4096)
        ),
    )
    .unwrap();
    let (o, res) = run_at(&m, &m.url, &dir, &ast, "w", &["--replicas", "16"]);
    let out = ok(&o);
    assert!(out.contains("limits: part buffers of the objects written at once ~128.00 MiB; memory available "), "{out}");
    let rss = res.json()["result"]["counters"]["maxrss_bytes"].as_u64().unwrap();
    assert!(rss < 210 << 20, "{} MiB resident for 16 writers of 4 KiB", rss >> 20);
}

/// An endpoint of plain HTTP without `AWS_ALLOW_HTTP` is refused with the variable named; the
/// first request failed as "HTTP error: builder error" (RC3 review).
#[test]
fn a_plain_http_endpoint_needs_aws_allow_http_and_says_so() {
    let dir = tmpdir("http");
    let ast = on_objects(&dir, "http", &put_object(4096));
    let run = |allow: Option<&str>| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", "o=s3://bench/h"]);
        // nothing listens there: a run that gets that far fails on the connection
        c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", "http://127.0.0.1:9").env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", "x").env("AWS_REGION", "us-east-1").env_remove("AWS_ALLOW_HTTP");
        if let Some(v) = allow {
            c.env("AWS_ALLOW_HTTP", v);
        }
        c.output().unwrap()
    };
    let what = "--endpoint o=s3://bench/h: AWS_ENDPOINT_URL is plain HTTP (http://127.0.0.1:9), which the engine uses only with AWS_ALLOW_HTTP=true";
    for allow in [None, Some("false")] {
        let o = run(allow);
        refused(&o, what);
        assert_eq!(o.status.code(), Some(2), "a usage error");
    }
}

/// With no credentials in the environment the engine asks the instance metadata service, which
/// takes 17 s to fail off EC2: it says so at once, naming the variables (RC3 review).
#[test]
fn no_credentials_is_said_at_once() {
    use std::io::{BufRead, BufReader};
    let dir = tmpdir("nocred");
    let ast = on_objects(&dir, "nocred", &put_object(4096));
    let run = |key: Option<&str>| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--root", dir.join("root").to_str().unwrap(), "--endpoint", "o=s3://bench/n"]).env_remove("AEIOU_CONFIG");
        for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("AWS_")) {
            c.env_remove(k);
        }
        // the metadata service of this test: nothing listens there
        c.env("AWS_ENDPOINT_URL", "http://127.0.0.1:9").env("AWS_ALLOW_HTTP", "true").env("AWS_METADATA_ENDPOINT", "http://127.0.0.1:9");
        if let Some(k) = key {
            c.env("AWS_ACCESS_KEY_ID", k).env("AWS_SECRET_ACCESS_KEY", "x");
        }
        let mut child = c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        // what it says before the first request can have failed ten times
        let (tx, rx) = std::sync::mpsc::channel();
        let err = child.stderr.take().unwrap();
        std::thread::spawn(move || BufReader::new(err).lines().map_while(Result::ok).for_each(|l| drop(tx.send(l))));
        let t0 = Instant::now();
        let mut said = Vec::new();
        while let Ok(l) = rx.recv_timeout(Duration::from_secs(3).saturating_sub(t0.elapsed())) {
            said.push(l);
        }
        let _ = child.kill();
        let _ = child.wait();
        said.join("\n")
    };
    let what = "no S3 credentials in the environment (AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY): asking the instance metadata service";
    let said = run(None);
    assert_eq!(said.matches(what).count(), 1, "{said}");
    assert!(!run(Some(USER)).contains("credentials"));
}

/// A report names the server and the region its objects were measured on, without what a URL may
/// carry of a secret: two stores' reports read the same (RC3 review).
#[test]
fn a_report_names_the_server_of_its_objects() {
    let m = minio("a_report_names_the_server_of_its_objects");
    let dir = tmpdir("server");
    let ast = on_objects(&dir, "server", &put_object(4096));
    let (o, res) = run_at(&m, &m.url, &dir, &ast, "server", &["--replicas", "1"]);
    let out = ok(&o);
    assert!(out.contains(&format!("  server {}  region us-east-1", m.url)), "{out}");
    let e = &res.json()["options"]["endpoints"][0];
    assert_eq!((e["uri"].as_str(), e["server"].as_str(), e["region"].as_str()), (Some("s3://bench/server"), Some(m.url.as_str()), Some("us-east-1")), "{e}");
}

/// A request that fails is reported by its URL, which begins with the environment's: without the
/// user and the password that URL may carry, on the terminal and in every file of a run's
/// directory, whether the run fails before its first op or in one (RC7 review: `report.json`,
/// which is shared, held the password).
#[test]
fn a_failed_request_is_reported_without_the_servers_password() {
    let m = minio("a_failed_request_is_reported_without_the_servers_password");
    let dir = tmpdir("password");
    let ast = on_objects(&dir, "password", &put_object(4096));
    let data = object_variant("npy_per_sample", &["train"], &dir);
    let mut datagen = vec!["datagen", data.to_str().unwrap(), "--root", "r", "--endpoint", "train=s3://bench/d", "--param", "samples=10", "--param", "sample_mean=1000", "--param", "sample_sd=0"];
    datagen.extend(NPY_RUN);
    let (proxy, _) = reading_proxy(&m, |line, _| if line.starts_with("PUT ") && line.ends_with("/f0") { Act::Reset } else { Act::Pass });
    let clean = |o: &Output, server: &str| {
        let said = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(!o.status.success() && !said.contains("ter2") && !said.contains("joe"), "{said}");
        // the request is still named
        assert!(said.contains(&format!(" {server}/bench")), "{said}");
    };
    std::thread::scope(|t| {
        for (i, password) in ["hunter2", "hun%40ter2", "hun@ter2", "hun'ter2"].into_iter().enumerate() {
            let (m, dir, ast, proxy, clean) = (&m, &dir, &ast, &proxy, &clean);
            let with = move |url: &str| url.replace("http://", &format!("http://joe:{password}@"));
            let closed = "http://127.0.0.1:1";
            for s3 in ["blocking", "async"] {
                for server in [closed, proxy.as_str()] {
                    t.spawn(move || {
                        let (o, res) = run_at(m, &with(server), dir, ast, &format!("password{i}{s3}"), &["--replicas", "1", "--s3", s3]);
                        clean(&o, server);
                        assert_eq!(crate::common::files_with(&res.run(), &format!(" {server}/bench")), [res.report()], "the error is in the report");
                        assert_eq!(crate::common::files_with(&res.run(), "ter2"), [PathBuf::new(); 0]);
                    });
                }
            }
            for args in [datagen.clone(), vec!["datagen", "--resume", "s3://bench/d"]] {
                t.spawn(move || {
                    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
                    c.args(args).current_dir(&**dir).env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", with(closed)).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", "x").env("AWS_ALLOW_HTTP", "true");
                    clean(&c.output().unwrap(), closed);
                });
            }
        }
    });
}

/// Credentials in an endpoint or a root (`s3://KEY:SECRET@BUCKET`, as other tools take them, a
/// secret key with a `/` in it too) and an endpoint of another scheme are refused, and neither the
/// refusal, the options, nor the report repeats them. A prefix may hold a `:` and an `@`.
#[test]
fn credentials_in_an_endpoint_are_refused_and_not_repeated() {
    let dir = tmpdir("keyed");
    let ast = on_objects(&dir, "keyed", &put_object(4096));
    let res = crate::common::results("object", "keyed");
    let (prefix, ast) = (res.prefix(), ast.to_str().unwrap());
    let prefix = prefix.to_str().unwrap();
    let aeiou = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(args).current_dir(&*dir).env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", "http://127.0.0.1:1").env("AWS_ALLOW_HTTP", "true").env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", "x");
        c.output().unwrap()
    };
    let run = |at: &str, results: &str, endpoint: &str| aeiou(&["run", ast, "--replicas", "1", "--root", at, "--results", results, "--endpoint", endpoint]);
    let held = "reads as credentials, which are read from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY";
    let only = "the object engine knows `s3://BUCKET[/PREFIX]` only";
    let check = |o: Output, what: &str| {
        let said = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(!said.contains("S3CR"), "{said}");
        refused(&o, what);
        assert_eq!(o.status.code(), Some(2), "a usage error");
    };
    for (uri, what) in [
        ("s3://joe:S3CR@bench/x", held),
        ("s3://AKIAX:abS3CR/zzz@bench/x", held),
        ("s3://AKIAX:12/S3CR@bench/x", held),
        ("s3://S3CR@bench/x", held),
        ("https://joe:S3CR@h/bench/x", "only, not `https://`"),
        ("https://joe:p/S3CR@h/bench/x", "only, not `https://`"),
        ("https://h/bench?X-Amz-Signature=S3CR", "only, not `https://`"),
        ("S3://joe:S3CR@bench/x", "only, not `S3://`"),
        ("joe:S3CR@s3://bench/x", only),
        ("s3:///joe:S3CR@bench/x", "no bucket"),
    ] {
        check(run("r", prefix, &format!("o={uri}")), what);
        for change in [&["--resume", uri][..], &["--settle", uri], &["--grow", "9", uri], &["--shrink", "9", uri]] {
            check(aeiou(&[&["datagen"], change].concat()), what);
        }
    }
    for (value, what) in [
        ("o=joe:S3CR@bench/x", "its endpoint is s3://BUCKET[/PREFIX]"),
        ("p=s3://joe:p/S3CR@bench/x", "no dataset or namespace `p`"),
        ("s3://joe:p/S3CR@bench/x", "--endpoint: expected NAME=DIR"),
        ("s3://joe:p/S3CR=@bench/x", "--endpoint: expected NAME=DIR"),
    ] {
        check(run("r", prefix, value), what);
    }
    for at in ["s3://joe:p/S3CR@bench/x", "https://joe:12/S3CR@h/x"] {
        check(run(at, prefix, "o=s3://bench/x"), held);
        check(run("r", at, "o=s3://bench/x"), held);
        check(aeiou(&["datagen", ast, "--root", at]), held);
    }
    assert_eq!(crate::common::files_with(&dir, "S3CR").len() + res.runs().iter().map(|r| crate::common::files_with(r, "S3CR").len()).sum::<usize>(), 0);
    // a prefix is the person's own, shown as given: refused by no more than the server's absence
    let o = run("r", prefix, "o=s3://bench/a@b/c:d@e?key=2");
    refused(&o, "Error performing");
    let said = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(said.contains("  endpoint = o=s3://bench/a@b/c:d@e?key=2 "), "{said}");
    // and another tenant's bucket is a store's own form (Ceph's): the store judges it
    let o = run("r", prefix, "o=s3://tenant:bucket/x");
    refused(&o, "Error performing GET http://127.0.0.1:1/tenant:bucket/x");
}

/// `aeiou run` of `ast` on the bucket's `prefix` with only these `AWS_*` variables.
fn run_in(dir: &Path, ast: &Path, prefix: &str, vars: &[(&str, &str)]) -> (Output, crate::common::Results) {
    let res = crate::common::results("object", "in");
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.args(["run", ast.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--root", "r", "--endpoint", &format!("o=s3://bench/{prefix}"), "--results"]).arg(res.prefix()).current_dir(dir).env_remove("AEIOU_CONFIG");
    for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("AWS_")) {
        c.env_remove(k);
    }
    c.env("AWS_ALLOW_HTTP", "true").envs(vars.iter().copied());
    (c.output().unwrap(), res)
}

/// A URL of the environment that can be read two ways, an unescaped `/` in its password, is
/// refused with its variable named and its value not: `joe:12` was taken for the host and the
/// rest, repeated in the report, for a path. One a request cannot take panicked in the library;
/// the character is named. Judged where the run uses the variable.
#[test]
fn a_url_of_the_environment_that_does_not_parse_cleanly_is_refused_and_not_repeated() {
    let dir = tmpdir("unclean");
    let ast = on_objects(&dir, "unclean", &put_object(4096));
    let (at, keys) = (("AWS_ENDPOINT_URL", "http://127.0.0.1:1"), [("AWS_ACCESS_KEY_ID", USER), ("AWS_SECRET_ACCESS_KEY", "x")]);
    let with: [(&str, Vec<(&str, &str)>); 7] = [
        ("AWS_ENDPOINT_URL", keys.to_vec()),
        ("AWS_ENDPOINT", keys.to_vec()),
        ("AWS_ENDPOINT_URL_S3", [&keys[..], &[at]].concat()),
        ("AWS_PROXY_URL", [&keys[..], &[at]].concat()),
        ("AWS_METADATA_ENDPOINT", vec![at]),
        ("AWS_CONTAINER_CREDENTIALS_FULL_URI", vec![at, ("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "/dev/null")]),
        ("AWS_ENDPOINT_URL_STS", vec![at, ("AWS_WEB_IDENTITY_TOKEN_FILE", "/dev/null"), ("AWS_ROLE_ARN", "arn")]),
    ];
    for (var, others) in with {
        for (url, why) in [
            ("http://joe:12/S3CR@127.0.0.1:1", "cannot be told"),
            ("http://joe:S3CR/x@127.0.0.1:1", "cannot be told"),
            ("http://joe:12?S3CR@127.0.0.1:1", "cannot be told"),
            ("http://joe:S3CR x@127.0.0.1:1", "` ` as %20"),
            ("http://joe:S3CR^é@127.0.0.1:1", "`^` as %5E, `é` as %C3%A9"),
            ("http://joe:S3CR@127.0.0.1:x", "its port"),
        ] {
            let (o, res) = run_in(&dir, &ast, "x", &[&others[..], &[(var, url)]].concat());
            let said = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            assert!(!said.contains("S3CR"), "{said}");
            assert_eq!(res.runs().iter().map(|r| crate::common::files_with(r, "S3CR").len()).sum::<usize>(), 0);
            // a proxy's password may hold what a request's URL may not: the run goes on to fail to connect
            if var != "AWS_PROXY_URL" || why == "cannot be told" {
                refused(&o, &format!("{var} is not a URL the engine can use"));
                refused(&o, why);
                assert_eq!(o.status.code(), Some(2), "{said}");
            } else {
                assert!(!said.contains("is not a URL") && !o.status.success() && o.status.code() != Some(101), "{said}");
            }
        }
    }
}

/// What the refusals must leave alone: a variable that is empty is not set, one this run does not
/// use is not judged, a proxy's password may hold what the library escapes, and a password what a
/// URL may.
#[test]
fn a_url_of_the_environment_that_works_or_is_not_used_is_left_alone() {
    let m = minio("a_url_of_the_environment_that_works_or_is_not_used_is_left_alone");
    let dir = tmpdir("clean");
    let ast = on_objects(&dir, "clean", &put_object(4096));
    let at = |user: &str| m.url.replace("http://", &format!("http://{user}@"));
    let bad = "http://joe:12/S3CR@h";
    let mut cases: Vec<Vec<(&str, String)>> = vec![vec![("AWS_ENDPOINT_URL", m.url.clone())], vec![("AWS_ENDPOINT", m.url.clone())]];
    for v in ["", "minio:9000", bad] {
        cases.push(vec![("AWS_ENDPOINT_URL", v.into()), ("AWS_ENDPOINT_URL_S3", m.url.clone())]);
        for var in ["AWS_ENDPOINT_URL_STS", "AWS_METADATA_ENDPOINT", "AWS_CONTAINER_CREDENTIALS_FULL_URI"] {
            cases.push(vec![("AWS_ENDPOINT_URL", m.url.clone()), (var, v.into())]);
        }
    }
    for var in ["AWS_PROXY_URL", "AWS_ENDPOINT_URL_S3"] {
        cases.push(vec![("AWS_ENDPOINT_URL", m.url.clone()), (var, String::new())]);
    }
    for c in ["^", "|", "{", "}", "\"", "<", ">", "`", "é", "'", "@", "%2F"] {
        cases.push(vec![("AWS_ENDPOINT_URL", m.url.clone()), ("AWS_PROXY_URL", at(&format!("joe:p{c}S3CR")))]);
    }
    for p in ["p'S3CR", "p@S3CR", "p%2FS3CR", "p;,=&$!*()+~S3CR"] {
        cases.push(vec![("AWS_ENDPOINT_URL", at(&format!("joe:{p}")))]);
    }
    for (i, vars) in cases.iter().enumerate() {
        let mut vars: Vec<(&str, &str)> = vars.iter().map(|(k, v)| (*k, v.as_str())).collect();
        vars.extend([("AWS_ACCESS_KEY_ID", USER), ("AWS_SECRET_ACCESS_KEY", m.secret.as_str()), ("AWS_REGION", "us-east-1")]);
        let (o, res) = run_in(&dir, &ast, &format!("clean{i}"), &vars);
        let said = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(o.status.success(), "{vars:?}: {said}");
        assert!(!said.contains("S3CR") && crate::common::files_with(&res.run(), "S3CR").is_empty(), "{vars:?}: {said}");
    }
}

/// Two servers started at once never answer for each other: MinIO looks at its port and then
/// binds it shared, so two started together on one port both stay up and the kernel deals them
/// the connections, half of one's requests refused (403) by the other. Each has an address of
/// its own (`server_address`), so the port may be the same one.
#[test]
fn servers_started_at_once_answer_their_own() {
    let bin = std::env::var_os("TEST_MINIO_BIN").expect("TEST_MINIO_BIN");
    let (a, b) = (server_address(), server_address());
    let port = TcpListener::bind((a.as_str(), 0)).unwrap().local_addr().unwrap().port();
    let servers: Vec<Minio> = [a, b].iter().enumerate().map(|(i, at)| start_minio(&bin, at, port, format!("aeiou-secret-of-{i}"))).collect();
    let code = |m: &Minio, method: &str| {
        let o = Command::new("curl")
            .args(["-s", "-o", "/dev/null", "-w", "%{http_code}", "--aws-sigv4", "aws:amz:us-east-1:s3", "--user", &format!("{USER}:{}", m.secret), "-X", method])
            .arg(format!("{}/bench", m.url))
            .env_remove("http_proxy")
            .output()
            .unwrap();
        String::from_utf8_lossy(&o.stdout).to_string()
    };
    for m in &servers {
        let t0 = Instant::now();
        while !matches!(code(m, "PUT").as_str(), "200" | "409") {
            assert!(t0.elapsed() < Duration::from_secs(30), "MinIO did not come up at {}", m.url);
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    for m in &servers {
        let got: Vec<String> = (0..20).map(|_| code(m, "GET")).collect();
        assert!(got.iter().all(|c| c == "200"), "{}: {got:?}", m.url);
    }
}

/// The request that completes a multipart upload.
fn completes(line: &str) -> bool {
    line.starts_with("POST ") && line.contains("?uploadId=")
}

/// A `CompleteMultipartUpload` the store did and whose answer was lost, broke off, or was a 500, is sent
/// again and answered 404 `NoSuchUpload`: the object is there, so the op, or the datagen's file,
/// is done (RC4 review: one connection broken at that moment failed the run). A 404 with no
/// object of this upload behind it is still the op's error.
#[test]
fn a_completion_whose_answer_was_lost_is_done() {
    let m = minio("a_completion_whose_answer_was_lost_is_done");
    let dir = tmpdir("lost");
    let ast = on_objects(&dir, "lost", &put_object(11 << 20));
    let once = |act: fn() -> Act| {
        let n = std::sync::atomic::AtomicUsize::new(0);
        move |line: &str, _: &str| if completes(line) && n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 { act() } else { Act::Pass }
    };
    for s3 in ["blocking", "async"] {
        for (how, act, cause) in [("reset", (|| Act::Lose) as fn() -> Act, "request"), ("500", || Act::Fail, "500"), ("cut", || Act::Cut, "body")] {
            let (url, lines) = reading_proxy(&m, once(act));
            let at = format!("lost-{s3}-{how}");
            let (o, _) = run_at(&m, &url, &dir, &ast, &at, &["--replicas", "1", "--s3", s3, "--object-part-mib", "5"]);
            let out = ok(&o);
            assert!(out.lines().any(|l| l == format!("object retries 1  ({cause} ×1)")), "{at}: {out}");
            assert_eq!(lines.lock().unwrap().iter().filter(|l| completes(l)).count(), 2, "{at}");
            let head = String::from_utf8_lossy(&curl(&m, &format!("/bench/{at}/f0"), &["-I"]).stdout).to_ascii_lowercase();
            assert!(head.contains(&format!("content-length: {}", 11 << 20)), "{head}");
        }
        // the upload gone before its completion (someone aborted it): the object of that name is an
        // older one, of the same size and as many parts, and is not taken for this upload's
        let twice = on_objects(&dir, "twice", &format!(r#"{0}, {{"compute": {{"ns": 3500000000}}}}, {0}"#, put_object(11 << 20)));
        let (n, server, secret) = (std::sync::atomic::AtomicUsize::new(0), m.url.clone(), m.secret.clone());
        let (url, _) = reading_proxy(&m, move |line, _| {
            if !completes(line) || n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) != 1 {
                return Act::Pass;
            }
            assert!(curl_at(&server, &secret, line.split(' ').nth(1).unwrap(), &["-X", "DELETE"]).status.success());
            Act::Say("<Error><Code>InternalError</Code></Error>")
        });
        let at = format!("lost-{s3}-gone");
        let (o, _) = run_at(&m, &url, &dir, &twice, &at, &["--replicas", "1", "--s3", s3, "--object-part-mib", "5"]);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && err.contains("NoSuchUpload"), "{at}: {err}");
        assert!(curl(&m, &format!("/bench/{at}/f0"), &["-I"]).status.success());
    }
    // a datagen's file
    let (url, _) = reading_proxy(&m, once(|| Act::Lose));
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    c.args(["datagen", ast.to_str().unwrap(), "--root", dir.join("root").to_str().unwrap(), "--endpoint", "train=s3://bench/lostgen"]);
    c.args(crate::common::file_per_sample_args()).args(["--param", "samples=1", "--param", "sample_median=40000000"]);
    c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
    ok(&c.output().unwrap());
}

/// A store that takes a request and never answers it holds the op, and a stop still ends the
/// host: Ctrl-C, or another host's failure, whichever API the run uses, in the listing before the
/// gate and in a datagen too (RC4 review: under `--s3 blocking`, and in every datagen, the host
/// stayed until it was killed, and with it Ctrl-C's report).
#[test]
fn a_stop_ends_a_host_whose_store_does_not_answer() {
    let m = minio("a_stop_ends_a_host_whose_store_does_not_answer");
    let dir = tmpdir("held");
    let read = r#"{"open": {"file": {"ref": "f"}, "flags": ["RDONLY"]}}, {"read": {"file": {"ref": "f"}, "len": 4096}}, {"close": {"file": {"ref": "f"}}}"#;
    let ast = on_objects(&dir, "held", &format!("{}, {read}", put_object(4096)));
    let parts = on_objects(&dir, "parts", &put_object(11 << 20));
    let gen = object_variant("file_per_sample", &["train"], &dir);
    let start = |url: &str, args: &[&str]| -> Child {
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(args).args(["--root", dir.join("root").to_str().unwrap()]);
        c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
        c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap()
    };
    let held = |lines: &std::sync::Arc<std::sync::Mutex<Vec<String>>>, is: fn(&str) -> bool| {
        let t = std::time::Instant::now();
        while !lines.lock().unwrap().iter().any(|l| is(l)) {
            assert!(t.elapsed() < Duration::from_secs(60), "the request never came: {:?}", lines.lock().unwrap());
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    // its status and stderr, and how long it took; killed when it stays a minute
    let ended = |mut c: Child| -> (Option<i32>, String, Duration) {
        let t = std::time::Instant::now();
        while c.try_wait().unwrap().is_none() {
            if t.elapsed() > Duration::from_secs(60) {
                let _ = c.kill();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let o = c.wait_with_output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stderr).to_string(), t.elapsed())
    };
    let int = |c: &Child| assert_eq!(unsafe { libc::kill(c.id() as i32, libc::SIGINT) }, 0);
    let is_get: fn(&str) -> bool = |l| l.starts_with("GET ") && l.ends_with("/f0");
    let is_part: fn(&str) -> bool = |l| l.contains("partNumber=2");
    let is_list: fn(&str) -> bool = |l| l.starts_with("GET ") && l.contains("list-type=2");
    let is_put: fn(&str) -> bool = |l| l.starts_with("PUT ") && !l.contains(".aeiou");
    let mut late = Vec::new();
    for s3 in ["blocking", "async"] {
        for (what, ast, is) in [("read", &ast, is_get), ("part", &parts, is_part), ("list", &ast, is_list)] {
            let (url, lines) = reading_proxy(&m, move |l, _| if is(l) { Act::Hold } else { Act::Pass });
            let at = format!("o=s3://bench/held-{s3}-{what}");
            let c = start(&url, &["run", ast.to_str().unwrap(), "--replicas", "1", "--s3", s3, "--object-part-mib", "5", "--endpoint", &at]);
            held(&lines, is);
            int(&c);
            let (code, err, took) = ended(c);
            if code != Some(130) || took > Duration::from_secs(20) || !err.contains("interrupted (SIGINT)") {
                late.push(format!("run --s3 {s3}, {what} held: {code:?} after {took:?}: {err}"));
            }
            if open_uploads(&m, &format!("held-{s3}-{what}/f0")) != 0 {
                late.push(format!("run --s3 {s3}, {what} held: its upload is left on the store"));
            }
        }
        // another host's failure: rank 0 gone while this one's read is held
        let (url, lines) = reading_proxy(&m, move |l, _| if is_get(l) { Act::Hold } else { Act::Pass });
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (coord, at) = (format!("127.0.0.1:{port}"), format!("o=s3://bench/held-{s3}-gone"));
        let two = dir.join("two.ast.json");
        std::fs::write(&two, std::fs::read_to_string(&ast).unwrap().replace(r#""fields": {"k": 0}"#, r#""fields": {"k": {"actor": "id"}}"#)).unwrap();
        let mut hosts: Vec<Child> = ["0", "1"]
            .iter()
            .map(|r| start(&url, &["run", two.to_str().unwrap(), "--replicas", "2", "--s3", s3, "--ranks", "2", "--rank", r, "--coordinator", &coord, "--endpoint", &at]))
            .collect();
        held(&lines, |l| l.starts_with("GET ") && l.ends_with("/f1"));
        let mut one = hosts.pop().unwrap();
        hosts[0].kill().unwrap();
        let _ = hosts[0].wait();
        std::thread::sleep(Duration::from_millis(10));
        let _ = one.try_wait();
        let (code, err, took) = ended(one);
        if code != Some(1) || took > Duration::from_secs(20) {
            late.push(format!("run --s3 {s3}, rank 0 gone: {code:?} after {took:?}: {err}"));
        }
    }
    for (what, size, is) in [("file", "20000", is_put), ("part", "40000000", is_part)] {
        let (url, lines) = reading_proxy(&m, move |l, _| if is(l) { Act::Hold } else { Act::Pass });
        let at = format!("train=s3://bench/heldgen-{what}");
        let median = format!("sample_median={size}");
        let mut args = vec!["datagen", gen.to_str().unwrap(), "--endpoint", &at];
        let small = crate::common::file_per_sample_args();
        args.extend(small.iter().map(String::as_str));
        args.extend(["--param", "samples=2", "--param", &median, "--writers", "2"]);
        let c = start(&url, &args);
        held(&lines, is);
        int(&c);
        let (code, err, took) = ended(c);
        let m: serde_json::Value = serde_json::from_slice(&curl(&m, &format!("/bench/heldgen-{what}/.aeiou-dataset.json"), &[]).stdout).unwrap();
        if code != Some(130) || took > Duration::from_secs(30) || m["progress"]["stopped"].is_null() {
            late.push(format!("datagen, {what} held: {code:?} after {took:?}: {err}\n{m}"));
        }
    }
    assert!(late.is_empty(), "{}", late.join("\n"));
}

/// A host given another bucket, or another server, than rank 0 ends the datagen as failed on every
/// host, and writes nothing (RC5: each wrote its share, and rank 0's manifest said `complete`).
#[test]
fn hosts_of_two_places_in_a_store_make_no_corpus() {
    let m = minio("hosts_of_two_places_in_a_store_make_no_corpus");
    let dir = tmpdir("twoplaces");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let coord = format!("127.0.0.1:{}", TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port());
    let hosts: Vec<Child> = ["pa", "pb"]
        .iter()
        .enumerate()
        .map(|(r, at)| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.args(["datagen", ast.to_str().unwrap(), "--root", dir.to_str().unwrap(), "--endpoint", &format!("train=s3://bench/{at}")]).args(crate::common::file_per_sample_args());
            c.args(["--param", "samples=40", "--param", "sample_median=1000", "--ranks", "2", "--rank", &r.to_string(), "--coordinator", &coord]);
            c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &m.url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
            c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap()
        })
        .collect();
    for (r, c) in hosts.into_iter().enumerate() {
        let o = c.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.code() == Some(1) && err.contains("s3://bench/pb on rank 1 (") && err.contains("has no manifest of rank 0's"), "rank {r}: {err}");
    }
    let doc: serde_json::Value = serde_json::from_slice(&curl(&m, "/bench/pa/.aeiou-dataset.json", &[]).stdout).unwrap();
    assert_eq!(doc["state"], "writing");
    assert!(!String::from_utf8_lossy(&curl(&m, "/bench?list-type=2&prefix=pb/", &[]).stdout).contains("<Key>"));
}

/// A writer that panics ends the datagen as failed on every host, with its message (RC4 review:
/// the host stayed, waiting for its own watch, and every other host with it).
#[test]
fn a_writers_panic_ends_a_datagen_on_every_host() {
    let m = minio("a_writers_panic_ends_a_datagen_on_every_host");
    let dir = tmpdir("panic");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    ok(&aeiou(Some(&m), &["datagen", ast.to_str().unwrap(), "--root", dir.to_str().unwrap(), "--endpoint", "train=s3://bench/pn", "--param", "samples=40", "--param", "sample_median=1000"]));
    // an answer that names a key never asked about: `object_store` 0.14.2 panics on it
    let odd = "<DeleteResult><Error><Key>no/such/key</Key><Code>AccessDenied</Code><Message>no</Message></Error></DeleteResult>";
    let (url, _) = reading_proxy(&m, move |l, _| if l.contains("?delete") { Act::Say(odd) } else { Act::Pass });
    let coord = format!("127.0.0.1:{}", TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port());
    let hosts: Vec<Child> = ["0", "1"]
        .iter()
        .map(|r| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
            c.args(["datagen", "--shrink", "10", "s3://bench/pn", "--ranks", "2", "--rank", r, "--coordinator", &coord]);
            c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
            c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap()
        })
        .collect();
    let t = Instant::now();
    for (r, mut c) in hosts.into_iter().enumerate() {
        while c.try_wait().unwrap().is_none() {
            if t.elapsed() > Duration::from_secs(30) {
                let _ = c.kill();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let o = c.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "rank {r}, after {:?}: {err}", t.elapsed());
        assert!(err.contains("panicked"), "rank {r}: {err}");
    }
}

/// Each host's environment names its own server. Two that differ are reported, by rank, in the
/// text and in the hosts' facts, and not refused: gateways of one store may be what the hosts are
/// each given (RC4 review: rank 0's report named its own alone, for every host).
#[test]
fn hosts_whose_servers_differ_are_reported() {
    let m = minio("hosts_whose_servers_differ_are_reported");
    let dir = tmpdir("servers");
    let ast = on_objects(&dir, "servers", &put_object(4096).replace(r#""ref": "f""#, r#""ref": "g""#));
    let own = r#"{"let": {"name": "g", "value": {"object": {"namespace": "o", "fields": {"k": {"add": [1, {"actor": "id"}]}}}}}}, "#;
    std::fs::write(&ast, std::fs::read_to_string(&ast).unwrap().replace(r#"{"open""#, &format!(r#"{own}{{"open""#))).unwrap();
    let (gateway, _) = reading_proxy(&m, |_, _| Act::Pass);
    let run = |urls: [&str; 2], at: &str| -> (String, serde_json::Value) {
        let coord = format!("127.0.0.1:{}", TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port());
        let res = crate::common::results("object", "servers");
        let hosts: Vec<Child> = urls
            .iter()
            .enumerate()
            .map(|(r, url)| {
                let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
                c.args(["run", ast.to_str().unwrap(), "--root", dir.join("root").to_str().unwrap(), "--endpoint", &format!("o=s3://bench/{at}"), "--results", res.prefix().to_str().unwrap()]);
                c.args(["--replicas", "2", "--ranks", "2", "--rank", &r.to_string(), "--coordinator", &coord]);
                c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
                c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
            })
            .collect();
        let outs: Vec<String> = hosts.into_iter().map(|c| ok(&c.wait_with_output().unwrap())).collect();
        (outs[0].clone(), res.json())
    };
    let line = |out: &str| out.lines().find(|l| l.contains("object store server")).map(str::to_string);
    let (out, doc) = run([&m.url, &gateway], "two");
    assert_eq!(line(&out), Some(format!("  object store server (AWS_ENDPOINT_URL): rank 0 = {}, rank 1 = {gateway}", m.url)), "{out}");
    assert_eq!((&doc["hosts"][0]["facts"]["object_server"], &doc["hosts"][1]["facts"]["object_server"]), (&serde_json::json!(m.url), &serde_json::json!(gateway)));
    let (out, doc) = run([&m.url, &m.url], "one");
    assert_eq!(line(&out), None, "{out}");
    assert_eq!(doc["hosts"][1]["facts"]["object_server"], serde_json::json!(m.url));
}

/// A datagen that failed ends though the store does not answer what it still has out: the other
/// writers' objects, or the manifest of its progress (RC4: a stop had a limit on that wait, its
/// own failure none).
#[test]
fn a_failed_datagen_does_not_wait_for_a_store_that_does_not_answer() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let m = minio("a_failed_datagen_does_not_wait_for_a_store_that_does_not_answer");
    let dir = tmpdir("failheld");
    let ast = object_variant("file_per_sample", &["train"], &dir);
    let mut wrong = Vec::new();
    for what in ["writers", "progress"] {
        let (puts, notes) = (AtomicU32::new(0), AtomicU32::new(0));
        let (url, lines) = reading_proxy(&m, move |l, _| {
            if !l.starts_with("PUT ") {
                return Act::Pass;
            }
            if l.contains(".aeiou-dataset.json") {
                // those of the claims before the first object go through
                if what == "writers" || puts.load(Ordering::SeqCst) == 0 {
                    return Act::Pass;
                }
                notes.fetch_add(1, Ordering::SeqCst);
                return Act::Hold;
            }
            if puts.fetch_add(1, Ordering::SeqCst) > 0 {
                return Act::Hold;
            }
            // the one that fails, once the other request is out: an answer with no ETag
            let t = Instant::now();
            while (if what == "writers" { puts.load(Ordering::SeqCst) < 2 } else { notes.load(Ordering::SeqCst) == 0 }) && t.elapsed() < Duration::from_secs(30) {
                std::thread::sleep(Duration::from_millis(10));
            }
            Act::Say("")
        });
        let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
        c.args(["datagen", ast.to_str().unwrap(), "--root", dir.to_str().unwrap(), "--endpoint", &format!("train=s3://bench/fh-{what}")]).args(crate::common::file_per_sample_args());
        c.args(["--param", "samples=40", "--param", "sample_median=1000", "--progress-secs", "0.5", "--writers", if what == "writers" { "4" } else { "1" }]);
        c.env_remove("AEIOU_CONFIG").env("AWS_ENDPOINT_URL", &url).env("AWS_ACCESS_KEY_ID", USER).env("AWS_SECRET_ACCESS_KEY", &m.secret).env("AWS_REGION", "us-east-1").env("AWS_ALLOW_HTTP", "true");
        let mut c = c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let t = Instant::now();
        while c.try_wait().unwrap().is_none() {
            if t.elapsed() > Duration::from_secs(60) {
                let _ = c.kill();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let o = c.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        if o.status.code() != Some(1) || !err.contains("fh-") || err.contains("did not answer a request within 10 s of the stop: ") {
            wrong.push(format!("{what}: {:?} after {:?}: {err} {:?}", o.status.code(), t.elapsed(), lines.lock().unwrap().iter().rev().take(4).collect::<Vec<_>>()));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

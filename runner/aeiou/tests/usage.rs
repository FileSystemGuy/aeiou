//! The usage-error frame (`usage.rs`, `runner/REFERENCE.md` §15): every wrong command line, the
//! parser's own mistakes included, is printed as the command's name, the message, the usage
//! line, and the pointer to the help, with exit status 2; every missing requirement is listed
//! at once, from any layer, and the list shrinks by exactly what the next attempt supplies;
//! what the options in effect make required joins the list with the reason; a wrong file for
//! the abstract says what an abstract is; a failure during the work names the command and
//! exits 1.

use std::path::PathBuf;
use std::process::Command;

const MISSING: &str = "the following required arguments were not provided:";

fn aeiou(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_aeiou"));
    for a in args {
        c.arg(a);
        // file_per_sample's old defaults, required since 2026-10-22, before the test's own values
        if a.ends_with("/file_per_sample.ast.json") && args.first() != Some(&"check") {
            c.args(crate::common::file_per_sample_args());
        }
    }
    for (k, _) in std::env::vars() {
        if k.starts_with("AEIOU_") && k != "AEIOU_DROP_CACHES" {
            c.env_remove(k);
        }
    }
    c
}

fn example(name: &str) -> String {
    crate::common::workload_ast(name).display().to_string()
}

/// The stderr of a usage error, split: (message, usage block); asserts the frame.
fn frame(c: &mut Command, prog: &str) -> (String, String) {
    let o = c.output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(2), "stdout:\n{}\nstderr:\n{err}", String::from_utf8_lossy(&o.stdout));
    let footer = format!("\n\nFor more information, try '{prog} --help'.\n");
    assert!(err.starts_with(&format!("{prog}: ")), "{err}");
    assert!(err.ends_with(&footer), "{err}");
    let body = &err[prog.len() + 2..err.len() - footer.len()];
    let (message, usage) = body.split_once("\n\nUsage: ").unwrap_or_else(|| panic!("no usage block:\n{err}"));
    (message.to_string(), format!("Usage: {usage}"))
}

#[test]
fn every_missing_argument_is_listed_at_once_and_the_list_shrinks() {
    let (message, usage) = frame(&mut aeiou(&["datagen"]), "aeiou datagen");
    assert_eq!(
        message,
        format!(
            "{MISSING}\n  <ABSTRACT_PATH>  the abstract (`.ast.json`, written by aeiou-build from a builder script)\n  --root <DIR>     directory the abstract's paths are relative to\n                   (also $AEIOU_ROOT, or `root` in the [datagen] table of the config file)"
        )
    );
    assert!(usage.starts_with("Usage: aeiou datagen [OPTIONS] --root <DIR> <ABSTRACT_PATH>\n"), "{usage}");
    let ast = example("file_per_sample.ast.json");
    let (message, _) = frame(&mut aeiou(&["datagen", &ast]), "aeiou datagen");
    assert_eq!(message, format!("{MISSING}\n  --root <DIR>  directory the abstract's paths are relative to\n                (also $AEIOU_ROOT, or `root` in the [datagen] table of the config file)"));
    // --root from a lower layer is not missing
    let (message, _) = frame(aeiou(&["datagen", &ast, "--replicas", "x"]).env("AEIOU_ROOT", "/nonexistent"), "aeiou datagen");
    assert!(message.starts_with("invalid value 'x' for '--replicas <REPLICAS>'"), "{message}");
    // run: the identity and the root, then what the options in effect make required
    let (message, _) = frame(&mut aeiou(&["run"]), "aeiou run");
    assert_eq!(
        message,
        format!(
            "{MISSING}\n  <ABSTRACT_PATH>        the abstract (`.ast.json`, written by aeiou-build from a builder script)\n  --replicas <REPLICAS>  number of replicas (data-parallel replicas or engines), the instances of every actor template whose count is not its own\n  --root <DIR>           directory the abstract's paths are relative to\n                         (also $AEIOU_ROOT, or `root` in the [run] table of the config file)"
        )
    );
    let (message, _) = frame(aeiou(&["run", &ast, "--replicas", "1", "--ranks", "2", "--report-takes", "--sqpoll-shared"]).env("AEIOU_ROOT", "/nonexistent"), "aeiou run");
    assert_eq!(
        message,
        format!(
            "{MISSING}\n  --coordinator <HOST:PORT>  the coordinator's address: rank 0 listens on it, every rank connects to it\n                             (needed with --ranks 2)\n  --results <PREFIX>         the run's directory, PREFIX-<UTC time>/\n                             (needed by --report-takes)\n  --sqpoll <IDLE_MS>         a kernel submission thread per loop\n                             (needed by --sqpoll-shared)"
        )
    );
    let (message, usage) = frame(&mut aeiou(&["dry-run"]), "aeiou dry-run");
    assert_eq!(message, format!("{MISSING}\n  <ABSTRACT_PATH>        the abstract (`.ast.json`, written by aeiou-build from a builder script)\n  --replicas <REPLICAS>  number of replicas (data-parallel replicas or engines), the instances of every actor template whose count is not its own"));
    assert_eq!(usage, "Usage: aeiou dry-run [OPTIONS] --replicas <REPLICAS> <ABSTRACT_PATH>");
    let (message, usage) = frame(&mut aeiou(&["check"]), "aeiou check");
    assert_eq!(message, format!("{MISSING}\n  <FILES>...  the abstracts to validate (`.ast.json`, written by aeiou-build from builder scripts)"));
    assert_eq!(usage, "Usage: aeiou check [OPTIONS] <FILES>...");
}

#[test]
fn the_parsers_own_errors_and_the_layers_refusals_wear_the_frame() {
    let ast = example("file_per_sample.ast.json");
    let (message, _) = frame(&mut aeiou(&["datagen", "--bogus", &ast, "--root", "/tmp"]), "aeiou datagen");
    assert!(message.starts_with("unexpected argument '--bogus' found"), "{message}");
    let (message, _) = frame(aeiou(&["dry-run", &ast, "--replicas", "1"]).env("AEIOU_REPLICAS", "3"), "aeiou dry-run");
    assert!(message.starts_with("AEIOU_REPLICAS is set, but --replicas is the command line's alone"), "{message}");
    let (message, _) = frame(&mut aeiou(&["dry-run", &ast, "--replicas", "1", "--[no-]metrics"]), "aeiou dry-run");
    assert!(message.ends_with("type --metrics to turn it on or --no-metrics to turn it off"), "{message}");
    let (message, _) = frame(&mut aeiou(&["run", &ast, "--replicas", "1", "--root", "/tmp", "--defer-taskrun", "--sqpoll", "10"]), "aeiou run");
    assert_eq!(message, "--defer-taskrun and --sqpoll exclude each other");
    let (message, _) = frame(&mut aeiou(&["run", &ast, "--replicas", "1", "--root", "/tmp", "--coop-taskrun", "--sqpoll", "10"]), "aeiou run");
    assert_eq!(message, "--coop-taskrun and --sqpoll exclude each other");
    // a backend is an API and a cache mode, each its own flag (DESIGN_REVIEW §3.65)
    let run = |extra: &[&str]| frame(&mut aeiou(&[&["run", &ast, "--replicas", "1", "--root", "/tmp"], extra].concat()), "aeiou run").0;
    assert!(run(&["--posix", "nope"]).starts_with("--posix nope: not one of "));
    assert!(run(&["--cache", "nope"]).starts_with("--cache nope: not one of "));
    assert_eq!(run(&["--posix", "mmap", "--cache", "direct"]), "--cache direct under --posix mmap: its reads are page faults on a mapping");
    // nor an open's own O_DIRECT (FS_API_SWEEP.md S-24): diskann_search opens its index DIRECT
    let ast = example("diskann_search.ast.json");
    let (message, _) = frame(&mut aeiou(&["run", &ast, "--replicas", "1", "--root", "/tmp", "--posix", "mmap"]), "aeiou run");
    assert!(message.starts_with("--posix mmap: the abstract opens with DIRECT (actors/"), "{message}");
    assert!(message.ends_with("), and its reads would be page faults on a mapping, through the page cache"), "{message}");
}

#[test]
fn a_wrong_file_for_the_abstract_says_what_an_abstract_is() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../workloads/input-pipeline/map/file-per-sample/file_per_sample.py").display().to_string();
    let (message, _) = frame(&mut aeiou(&["datagen", "--root", "/tmp", &script]), "aeiou datagen");
    assert_eq!(message, format!("{script}: a builder script, not an abstract; `aeiou-build {script}` writes the abstracts it authors (`<name>.ast.json`) next to it, and those are what the runner takes"));
    let (message, _) = frame(&mut aeiou(&["datagen", "--root", "/tmp", "file_per_sample"]), "aeiou datagen");
    assert_eq!(message, "file_per_sample: No such file or directory (os error 2); an abstract is the `.ast.json` file aeiou-build writes from a builder script");
    let dir = crate::common::tmpdir("usage", "not-an-abstract");
    let bad = dir.join("x.ast.json");
    std::fs::write(&bad, "import aeiou\n").unwrap();
    let (message, _) = frame(&mut aeiou(&["dry-run", "--replicas", "1", bad.to_str().unwrap()]), "aeiou dry-run");
    assert_eq!(message, format!("{}: not an abstract (expected value at line 1 column 1); an abstract is the `.ast.json` file aeiou-build writes from a builder script", bad.display()));
    // an invalid abstract is a failure of the work, not of the line: the command's name, status 1
    std::fs::write(&bad, "{\"not\": \"an abstract\"}\n").unwrap();
    let o = aeiou(&["dry-run", "--replicas", "1", bad.to_str().unwrap()]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.starts_with(&format!("aeiou dry-run: {}: ", bad.display())) && !err.contains("Usage:"), "{err}");
}

/// A number that can only be meaningless is a usage error in the frame, never a panic, a bare
/// parse error with status 1, or a silent clamp (RC1 review): dry-run's --ranks, --steps,
/// --metrics-block, --gpu, --limit, --threads; run's and datagen's zeros.
#[test]
fn a_meaningless_number_is_a_usage_error() {
    let ast = example("file_per_sample.ast.json");
    let dry = |extra: &[&str]| frame(&mut aeiou(&[&["dry-run", &ast, "--replicas", "2"], extra].concat()), "aeiou dry-run").0;
    assert_eq!(dry(&["--ranks", "0"]), "--ranks 0: the run needs at least one host");
    let (message, _) = frame(aeiou(&["dry-run", &ast, "--replicas", "2"]).env("AEIOU_RANKS", "0"), "aeiou dry-run");
    assert_eq!(message, "--ranks 0: the run needs at least one host (--ranks from env AEIOU_RANKS)");
    assert_eq!(dry(&["--ranks=-1"]), "--ranks -1: the run needs at least one host");
    assert_eq!(dry(&["--threads", "0"]), "--threads 0: the walk needs a thread");
    for s in ["1..x", "x..2", "3", "5..1", "2..2", "-1..2"] {
        assert_eq!(dry(&["--gpu", "0", &format!("--steps={s}")]), format!("--steps {s}: expected A..B, whole numbers with 0 <= A < B"));
    }
    assert_eq!(dry(&["--metrics", "--metrics-block", "0"]), "--metrics-block 0: the block size is at least 1 byte");
    assert_eq!(dry(&["--gpu", "0", "--limit", "0"]), "--limit 0: nothing would be printed");
    assert_eq!(dry(&["--gpu=-1"]), "--gpu -1: instance ids start at 0");
    // --gpu 2 of --replicas 2 named no instance and printed nothing, with status 0
    assert_eq!(dry(&["--gpu", "2"]), "--gpu 2: no actor has that instance (ids: gpu 0..2)");
    assert_eq!(dry(&["--gpu", "5"]), "--gpu 5: no actor has that instance (ids: gpu 0..2)");
    let o = aeiou(&["dry-run", &ast, "--replicas", "2", "--gpu", "1", "--steps", "0..1", "--limit", "3"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("gpu#1 [")).count(), 3);
    let run = |extra: &[&str]| frame(&mut aeiou(&[&["run", &ast, "--replicas", "1", "--root", "/nonexistent"], extra].concat()), "aeiou run").0;
    assert_eq!(run(&["--threads", "0"]), "--threads 0: an event loop needs a thread (leave it out for one per core)");
    assert_eq!(run(&["--buffer-mib", "0"]), "--buffer-mib 0: a whole number of MiB above 0 that fits in memory");
    assert_eq!(run(&["--buffer-mib", &(usize::MAX >> 10).to_string()]), format!("--buffer-mib {}: a whole number of MiB above 0 that fits in memory", usize::MAX >> 10));
    assert_eq!(run(&["--write-compress", "0"]), "--write-compress 0: the compression ratio is at least 1");
    assert_eq!(run(&["--time-scale=-1"]), "--time-scale -1: a factor of 0 or more");
    assert_eq!(run(&["--time-scale", "inf"]), "--time-scale inf: a factor of 0 or more");
    assert_eq!(run(&["--iowq-max-workers", "0"]), "--iowq-max-workers 0: a cap of no workers (leave it out for the kernel's default)");
    assert_eq!(run(&["--max-gap", "NaN"]), "--max-gap NaN: a number of seconds, 0 or more");
    let gen = |extra: &[&str]| frame(&mut aeiou(&[&["datagen", &ast, "--root", "/nonexistent"], extra].concat()), "aeiou datagen").0;
    assert_eq!(gen(&["--writers", "0"]), "--writers 0: the datagen needs a writer (leave it out for one per core)");
    assert_eq!(gen(&["--dedupe", "0"]), "--dedupe 0: the dedupe ratio is at least 1");
    // RC4: a billion took every byte of memory to order the sizes of eight billion files
    assert_eq!(gen(&["--dedupe", "65537"]), "--dedupe 65537: the dedupe ratio is at most 65536 (a writer orders the size draws of 8 times as many files at once)");
    assert_eq!(gen(&["--compress", "0"]), "--compress 0: the compression ratio is at least 1");
    // a piece holds one random byte at least: 5000 made 4096 and was recorded as 5000
    assert_eq!(gen(&["--compress", "5000"]), "--compress 5000: the compression ratio is at most 4096 (one random byte in each 4 KiB piece)");
    assert_eq!(run(&["--write-compress", "4097"]), "--write-compress 4097: the compression ratio is at most 4096 (one random byte in each 4 KiB piece)");
    // a window too long for a Duration panicked in the conversion
    assert!(gen(&["--progress-secs", "1e30"]).ends_with(": a positive number of seconds"));
}

/// A name that is none of the abstract's datasets is a usage error naming the ones it has, and
/// nothing is written (RC1 review): `datagen --dataset nosuch` wrote nothing and exited 0, so
/// a typo in a tuning loop looked like success. `--endpoint` with such a name was refused already.
#[test]
fn an_unknown_dataset_name_is_a_usage_error() {
    let ast = example("file_per_sample.ast.json");
    let root = std::env::temp_dir().join(format!("aeiou-usage-dataset-{}", std::process::id()));
    let r = root.to_str().unwrap();
    let gen = |extra: &[&str]| frame(&mut aeiou(&[&["datagen", &ast, "--root", r, "--param", "samples=4"], extra].concat()), "aeiou datagen").0;
    assert_eq!(gen(&["--dataset", "nosuch"]), "--dataset nosuch: the abstract has no dataset `nosuch` (its datasets: `train`)");
    assert_eq!(gen(&["--dataset", "train", "--dataset", "a", "--dataset", "b"]), "--dataset a, b: the abstract has no dataset `a`, `b` (its datasets: `train`)");
    assert_eq!(gen(&["--endpoint", "nosuch=/tmp"]), "--endpoint nosuch=/tmp: the abstract has no dataset or namespace `nosuch`");
    assert!(!root.exists(), "{} was created", root.display());
}

/// An option that only narrows another is never ignored in silence (RC1 review): dry-run's
/// --steps and --limit without --gpu printed instance 0's stream as if --gpu 0 had been given,
/// and --metrics-block without --metrics was dropped with status 0. What
/// each needs joins the list with the options that need it, all at once, in the frame.
#[test]
fn an_option_narrowing_an_absent_one_is_a_usage_error() {
    let ast = example("file_per_sample.ast.json");
    let dry = |extra: &[&str]| frame(&mut aeiou(&[&["dry-run", &ast, "--replicas", "2"], extra].concat()), "aeiou dry-run").0;
    let gpu = "the actor instance whose op stream is printed";
    let metrics = "compute the locality metrics of the op stream (or --metrics-json <FILE>)";
    assert_eq!(dry(&["--limit", "2"]), format!("{MISSING}\n  --gpu <G>  {gpu}\n             (needed by --limit)"));
    assert_eq!(dry(&["--steps", "0..1", "--limit", "2"]), format!("{MISSING}\n  --gpu <G>  {gpu}\n             (needed by --steps, --limit)"));
    // --no-metrics after --metrics turns it off; an explicit default is given all the same
    assert_eq!(dry(&["--metrics", "--no-metrics", "--metrics-block", "8192"]), format!("{MISSING}\n  --metrics  {metrics}\n             (needed by --metrics-block)"));
    assert_eq!(dry(&["--metrics-block", "4096"]), format!("{MISSING}\n  --metrics  {metrics}\n             (needed by --metrics-block)"));
    // every problem at once, with what is missing outright
    let (message, _) = frame(&mut aeiou(&["dry-run", "--steps", "0..1", "--metrics-block", "8192"]), "aeiou dry-run");
    assert_eq!(
        message,
        format!(
            "{MISSING}\n  <ABSTRACT_PATH>        the abstract (`.ast.json`, written by aeiou-build from a builder script)\n  --replicas <REPLICAS>  number of replicas (data-parallel replicas or engines), the instances of every actor template whose count is not its own\n  --gpu <G>              {gpu}\n                         (needed by --steps)\n  --metrics              {metrics}\n                         (needed by --metrics-block)"
        )
    );
    // with what they narrow they run; --metrics-json implies --metrics
    let dir = std::env::temp_dir().join(format!("aeiou-usage-narrow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let json = dir.join("m.json");
    for extra in [
        &["--gpu", "1", "--steps", "0..1", "--limit", "2"][..],
        &["--metrics", "--metrics-block", "8192"][..],
        &["--metrics-json", json.to_str().unwrap(), "--metrics-block", "8192"][..],
    ] {
        let o = aeiou(&[&["dry-run", &ast, "--replicas", "2"], extra].concat()).output().unwrap();
        assert!(o.status.success(), "{extra:?}: {}", String::from_utf8_lossy(&o.stderr));
    }
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap();
    assert_eq!((doc["block"].as_u64(), doc.get("sample")), (Some(8192), None));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// RC4: `--gpu G` walked every instance, on one thread whatever it said, and held every line it was
/// to print until the walk was over. It walks G alone and says so of every number; the numbers of
/// the run (`--metrics`, `--emit-trace`) still have every instance's.
#[test]
fn a_dry_run_of_one_instance_walks_it_alone() {
    let ast = example("file_per_sample.ast.json");
    let run = |extra: &[&str]| {
        let o = aeiou(&[&["dry-run", &ast, "--param", "steps=5", "--param", "samples=20000", "--replicas", "6", "--threads", "3"], extra].concat()).output().unwrap();
        assert!(o.status.success(), "{extra:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    };
    let line = |s: &str, start: &str| s.lines().find(|l| l.starts_with(start)).unwrap_or_else(|| panic!("no `{start}`: {s}")).to_string();
    let stream = |s: &str| s.lines().filter(|l| l.starts_with("gpu#")).map(str::to_string).collect::<Vec<_>>();
    let ops = |s: &str| line(s, "  ops ").split_whitespace().nth(1).unwrap().parse::<u64>().unwrap();
    let (whole, one) = (run(&[]), run(&["--gpu", "4"]));
    assert!(line(&whole, "dry-run took").ends_with(" on 3 thread(s)"));
    assert!(line(&one, "dry-run took").ends_with(" on 1 thread(s)"), "{one}");
    assert_eq!(line(&one, "actor gpu:"), "actor gpu: instance 4 alone, of 6");
    let lines = stream(&one);
    assert!(!lines.is_empty() && lines.iter().all(|l| l.starts_with("gpu#4 ")), "{lines:?}");
    assert_eq!(ops(&one), lines.len() as u64);
    // no number of one instance can be taken for the run's
    assert!(!one.lines().any(|l| l.starts_with("fingerprint ")), "{one}");
    assert!(line(&one, "instance 4's part of the fingerprint: ").len() > 38);
    // the parts of all six sum to the run's
    let hex = |l: String| u64::from_str_radix(l.split_whitespace().last().unwrap(), 16).unwrap();
    let sum = (0..6).fold(0u64, |a, g| a.wrapping_add(hex(line(&run(&["--gpu", &g.to_string(), "--limit", "1"]), &format!("instance {g}'s part of the fingerprint: ")))));
    assert_eq!(sum, hex(line(&whole, "fingerprint ")));
    // what is the run's is walked whole, the lines still G's
    let m = run(&["--gpu", "4", "--metrics"]);
    assert_eq!((ops(&m), line(&m, "fingerprint "), stream(&m).len()), (ops(&whole), line(&whole, "fingerprint "), lines.len()));
}

/// `aeiou run` drops the clients' caches by default (2026-12-04, `DESIGN_REVIEW.md` §3.100,
/// "Stage 5's points"): with no flag and no `AEIOU_DROP_CACHES`, a host without root is refused
/// before the gate, and told of `--no-drop-caches`.
#[test]
fn a_run_drops_caches_by_default() {
    if unsafe { libc::geteuid() } == 0 {
        return; // root may drop: nothing refuses
    }
    let root = crate::common::tmpdir("usage", "dropdefault");
    // no dataset, so nothing before the drop needs datagen
    let ast = root.join("t.ast.json");
    std::fs::write(&ast, serde_json::json!({"ast": "0.36", "name": "t",
        "namespaces": {"o": {"pattern": "o/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 1}},
        "actors": {"gpu": {"count": 1, "body": [{"let": {"name": "f", "value": {"object": {"namespace": "o", "fields": {"k": 0}}}}},
            {"open": {"file": {"ref": "f"}, "flags": ["WRONLY", "CREAT"]}}, {"close": {"file": {"ref": "f"}}}]}}}).to_string()).unwrap();
    let o = aeiou(&["run", ast.to_str().unwrap(), "--root", root.join("r").to_str().unwrap(), "--replicas", "1"])
        .env_remove("AEIOU_DROP_CACHES").output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains("--drop-caches (on by default)") && err.contains("--no-drop-caches"), "{err}");
}

/// A reader that goes away (`| head`) is no failure of the work (RC1 review, runner/REFERENCE.md
/// §15): `check` and `run` panicked on the closed pipe (status 101), `dry-run` said `Broken
/// pipe` with status 1, and a run's JSON report recorded the pipe as the run's error. Now
/// every subcommand drops what it cannot print, says nothing, finishes, and exits 141; the
/// run's report is whole, with no error.
#[test]
fn a_reader_that_goes_away_is_a_quiet_141() {
    use std::process::Stdio;
    let ast = example("file_per_sample.ast.json");
    // stdout a pipe whose read end is closed before the command starts, so its first line
    // never fits in the pipe's buffer (closed after the spawn, a fast child wrote and exited 0)
    let gone = |c: &mut Command| -> (Option<i32>, String) {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let child = c.stdout(Stdio::from(writer)).stderr(Stdio::piped()).spawn().unwrap();
        let o = child.wait_with_output().unwrap();
        (o.status.code(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let small = ["--param", "samples=40", "--param", "steps=4", "--param", "batch=4", "--param", "workers=1", "--param", "prefetch=1"];
    assert_eq!(gone(&mut aeiou(&["check", &ast, &ast, &ast])), (Some(141), String::new()));
    assert_eq!(gone(&mut aeiou(&[&["dry-run", &ast, "--replicas", "2"], &small[..]].concat())), (Some(141), String::new()));
    let root = std::env::temp_dir().join(format!("aeiou-usage-pipe-{}", std::process::id()));
    let r = root.to_str().unwrap();
    assert_eq!(gone(&mut aeiou(&[&["datagen", &ast, "--root", r, "--replicas", "2"], &small[..]].concat())), (Some(141), String::new()));
    let res = crate::common::results("usage", "pipe");
    let j = res.prefix();
    assert_eq!(gone(&mut aeiou(&[&["run", &ast, "--root", r, "--replicas", "2", "--time-scale", "0", "--results", j.to_str().unwrap()], &small[..]].concat())), (Some(141), String::new()));
    let doc = res.json();
    let v = &doc["verdict"];
    assert!(v["ok"] == true && v["error"].is_null() && v["fingerprint"].is_string(), "{v}");
    // the work's own failure keeps its status and its message
    let (code, err) = gone(&mut aeiou(&[&["run", &ast, "--root", r, "--replicas", "2", "--time-scale", "0", "--expect-fingerprint", "0000000000000001"], &small[..]].concat()));
    assert_eq!(code, Some(1), "{err}");
    assert!(err.starts_with("aeiou run: "), "{err}");
    // and with standard error gone as well, still its own status, never a panic's 101 (2026-12-17)
    let (err_r, err_w) = std::io::pipe().unwrap();
    drop(err_r);
    let mut c = aeiou(&[&["run", &ast, "--root", r, "--replicas", "2", "--time-scale", "0", "--expect-fingerprint", "0000000000000001"], &small[..]].concat());
    assert_eq!(c.stdout(Stdio::null()).stderr(Stdio::from(err_w)).status().unwrap().code(), Some(1));
    std::fs::remove_dir_all(&root).unwrap();
}

/// No message of the crate's goes through a macro that panics on a closed pipe: `eprintln!`,
/// `eprint!`, `println!`, `print!` (2026-12-17); standard output through each tool's writer,
/// standard error through `eprintln_or_drop!` and `eprint_or_drop!` (`lib.rs`).
#[test]
fn no_message_goes_through_a_macro_that_panics_on_a_closed_pipe() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut found = vec![];
    let mut dirs = vec![src];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                // a module's unit tests may print; the code they test may not
                let code = text.split("#[cfg(test)]\nmod tests").next().unwrap();
                for (n, line) in code.lines().enumerate() {
                    let l = line.trim_start();
                    if l.starts_with("//") {
                        continue;
                    }
                    for m in ["eprintln!(", "eprint!(", "println!(", "print!("] {
                        if line.match_indices(m).any(|(i, _)| i == 0 || !line.as_bytes()[i - 1].is_ascii_alphanumeric() && line.as_bytes()[i - 1] != b'_') {
                            found.push(format!("{}:{}: {}", p.display(), n + 1, l));
                        }
                    }
                }
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// A run's directory that cannot be made is a usage error before the run, not a failure found
/// after it (RC1 review: the run went to its end, then failed).
#[test]
fn a_results_directory_that_cannot_be_made_is_refused_before_the_run() {
    let ast = example("file_per_sample.ast.json");
    let mut c = aeiou(&["run", &ast, "--replicas", "1", "--root", "/nonexistent", "--results", "/nonexistent/r"]);
    let o = c.output().unwrap();
    assert!(o.stdout.is_empty(), "{}", String::from_utf8_lossy(&o.stdout));
    let (message, _) = frame(&mut c, "aeiou run");
    assert_eq!(message, "--results /nonexistent/r: /nonexistent is not a directory");
}

/// A dry run's output that cannot be written, and an expected workload id that is not the
/// case's, are refused before the walk, minutes for a long case (RC2 review, C15: after it), and
/// asking leaves nothing behind. The walk here would fail: no such refusal is the walk's.
#[test]
fn a_dry_run_asks_for_its_outputs_before_the_walk() {
    let dir = crate::common::tmpdir("usage", "dry-outputs");
    let ast = dir.join("a.ast.json");
    // its one actor divides by zero
    std::fs::write(&ast, r#"{"ast": "0.36", "name": "t", "params": {"z": {"default": 0}}, "actors": {"gpu": {"body": [{"compute": {"ns": {"div": [1, {"param": "z"}]}}},
        {"timeline": {"name": "tl", "body": [{"group": {"name": "g", "measure": "m", "body": [{"compute": {"ns": 1}}]}}]}}]}}}"#).unwrap();
    let a = ast.to_str().unwrap();
    let walk = aeiou(&["dry-run", a, "--replicas", "1"]).output().unwrap();
    assert_eq!(walk.status.code(), Some(1), "{walk:?}");
    let here = dir.to_str().unwrap();
    for flag in ["--metrics-json", "--instances", "--emit-trace"] {
        let (message, _) = frame(&mut aeiou(&["dry-run", a, "--replicas", "1", flag, "/nonexistent/x"]), "aeiou dry-run");
        assert_eq!(message, format!("{flag} /nonexistent/x: No such file or directory (os error 2)"));
        let (message, _) = frame(&mut aeiou(&["dry-run", a, "--replicas", "1", flag, here]), "aeiou dry-run");
        assert_eq!(message, format!("{flag} {here}: Is a directory (os error 21)"));
        // one that can be written gets as far as the walk, and is not made nor cut by asking
        let (new, old) = (dir.join("new"), dir.join("old"));
        std::fs::write(&old, "kept").unwrap();
        for p in [&new, &old] {
            let o = aeiou(&["dry-run", a, "--replicas", "1", flag, p.to_str().unwrap()]).output().unwrap();
            assert_eq!((o.status.code(), &o.stderr), (Some(1), &walk.stderr), "{flag}: {o:?}");
        }
        assert!(!new.exists() && std::fs::read_to_string(&old).unwrap() == "kept", "{flag}");
    }
}

/// RC1 review, runner messages: the io_uring refusal names the knobs given and blames no
/// default; a coordinator address that cannot be one, an empty --param name, a negative
/// --time-scale or --max-gap, and a --expect-dataset-id that is no id are usage errors; every
/// boolean takes --no-x and may be repeated, the last winning (§14), --subset among them; a
/// datagen at a dataset root shows its own usage line.
#[test]
fn messages_say_what_is_wrong() {
    let ast = example("file_per_sample.ast.json");
    let run = |extra: &[&str]| frame(&mut aeiou(&[&["run", &ast, "--replicas", "1", "--root", "/nonexistent"], extra].concat()), "aeiou run").0;
    assert_eq!(run(&["--posix", "sync", "--sqpoll", "5"]), "--sqpoll is an io_uring knob; --posix sync has no ring");
    assert_eq!(run(&["--posix", "sync", "--coop-taskrun", "--iowq-max-workers", "2"]), "--iowq-max-workers, --coop-taskrun are io_uring knobs; --posix sync has no ring");
    assert_eq!(run(&["--ranks", "2", "--coordinator", "localhost:notaport"]), "--coordinator localhost:notaport: expected HOST:PORT, a port number 0 to 65535");
    assert_eq!(run(&["--ranks", "2", "--coordinator", "localhost"]), "--coordinator localhost: expected HOST:PORT, a port number 0 to 65535");
    assert_eq!(run(&["--time-scale", "-1"]), "--time-scale -1: a factor of 0 or more");
    assert_eq!(run(&["--max-gap", "-1"]), "--max-gap -1: a number of seconds, 0 or more");
    assert_eq!(run(&["--expect-dataset-id", "nothex"]), "--expect-dataset-id nothex: not a dataset id (64 lowercase hex digits, as the manifest and the run's dataset line print it)");
    assert_eq!(run(&["--param", "=4"]), "--param =4: expected NAME=VALUE");
    let gen = |extra: &[&str]| frame(&mut aeiou(&[&["datagen"], extra].concat()), "aeiou datagen");
    assert_eq!(gen(&[&ast, "--root", "/nonexistent", "--ranks", "2", "--coordinator", "h:99999"]).0, "--coordinator h:99999: expected HOST:PORT, a port number 0 to 65535");
    assert_eq!(gen(&[&ast, "--root", "/nonexistent", "--progress-secs", "-1"]).0, "--progress-secs -1: a positive number of seconds");
    let (message, usage) = gen(&["--resume", "/nonexistent", "--replicas", "3"]);
    assert!(message.starts_with("--resume takes"), "{message}");
    assert_eq!(usage, "Usage: aeiou datagen [OPTIONS] --resume <ROOT>");
    assert_eq!(gen(&["--grow", "0", "/nonexistent"]).1, "Usage: aeiou datagen [OPTIONS] --grow <N> <ROOT>");
    // the booleans: --no-subset and a repeated --subset parse, and get as far as the abstract
    for extra in [&["--no-subset"][..], &["--subset", "--subset"], &["--subset", "--no-subset"], &["--clean-namespaces", "--clean-namespaces"]] {
        let o = aeiou(&[&["run", "/nonexistent/x.ast.json", "--replicas", "1", "--root", "/nonexistent"], extra].concat()).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.starts_with("aeiou run: /nonexistent/x.ast.json: "), "{extra:?}: {err}");
    }
    // a negative count says what is wrong with it
    let o = aeiou(&["dry-run", &ast, "--replicas", "1", "--param", "samples=-4"]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stderr), "aeiou dry-run: dataset `train`: count -4: a count is 0 or more\n");
}

/// Two datasets placed at one directory, or one inside the other's (by an endpoint, or by an
/// endpoint into the other's place under --root), are a usage error before anything is
/// written (RC1 review): datagen wrote both into one directory, one manifest lost, exit 0.
#[test]
fn two_datasets_in_one_place_are_a_usage_error() {
    let ast = example("faiss_ivf_ondisk.ast.json");
    let dir = crate::common::tmpdir("usage", "datasets-apart");
    let (root, shared) = (dir.join("root"), dir.join("shared"));
    let (r, s) = (root.to_str().unwrap(), shared.to_str().unwrap());
    let old = crate::common::faiss_args(&["lists=40", "index_bytes=5000"]);
    let params: Vec<&str> = ["--param", "lists=40", "--param", "index_bytes=5000"].into_iter().chain(old.iter().map(String::as_str)).collect();
    let gen = |extra: &[&str]| frame(&mut aeiou(&[&["datagen", &ast, "--root", r][..], &params[..], extra].concat()), "aeiou datagen").0;
    let m = gen(&["--endpoint", &format!("lists={s}"), "--endpoint", &format!("index={s}")]);
    assert_eq!(m, format!("datasets `index` and `lists` would share a place: `index` at {s} (--endpoint index={s}), `lists` at {s} (--endpoint lists={s}); each dataset's root is a directory or prefix of its own, never the same as or inside another's (one manifest at each, V13)"));
    let m = gen(&["--endpoint", &format!("index={r}/ivf")]);
    assert!(m.contains(&format!("`index` at {r}/ivf (--endpoint index={r}/ivf), `lists` at {r}/ivf (under --root)")), "{m}");
    let m = frame(&mut aeiou(&[&["run", &ast, "--replicas", "1", "--root", r][..], &params[..], &["--endpoint", &format!("index={r}/ivf/x")]].concat()), "aeiou run").0;
    assert!(m.contains("would share a place"), "{m}");
    assert!(!root.exists() && !shared.exists(), "something was written");
}

/// RC4 review: checks and names refused or corrected before anything is done, each with the way on.
#[test]
fn a_mistake_is_refused_before_the_run_and_by_its_cause() {
    let dir = crate::common::tmpdir("usage", "journeys");
    let ast = crate::common::file_per_sample_as_it_was();
    let a = ast.to_str().unwrap();
    let text = |args: &[&str]| {
        let o = aeiou(args).output().unwrap();
        (o.status.code(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    };
    let root = dir.join("root");
    let run = ["run", a, "--replicas", "1", "--no-drop-caches", "--root", root.to_str().unwrap()];
    // a fingerprint cut short in a paste ran whole and was refused at the end
    for (flag, v) in [("--expect-fingerprint", "8fe6ff980b896b6"), ("--expect-fingerprint", "+fe6ff980b896b6b"), ("--expect-demand", "8fe6"), ("--expect-demand", "8fe6ff980b896b6b0")] {
        let (code, t) = text(&[&run[..], &[flag, v]].concat());
        assert!(code == Some(2) && t.contains(&format!("{flag} {v}: not one (16 hex digits")), "{t}");
    }
    // a completed directory's name made the run's directory beside it
    let at = format!("{}/", dir.display());
    let (ast2, root2) = (dir.join("s.ast.json"), dir.join("r2"));
    std::fs::write(&ast2, r#"{"ast": "0.36", "name": "s", "namespaces": {"w": {"pattern": "w/{k}", "fields": {"k": "int"}, "size": 0, "seed": 1}}, "actors": {"gpu": {"body": [{"stat": {"file": {"object": {"namespace": "w", "fields": {"k": 0}}}, "expect": ["ENOENT"]}}, {"open": {"file": {"object": {"namespace": "w", "fields": {"k": 1}}}, "flags": ["WRONLY", "CREAT", "DIRECT"]}}, {"close": {"file": {"object": {"namespace": "w", "fields": {"k": 1}}}}}]}}}"#).unwrap();
    let (code, t) = text(&["run", ast2.to_str().unwrap(), "--replicas", "1", "--no-drop-caches", "--root", root2.to_str().unwrap(), "--results", &at]);
    assert!(code == Some(2) && t.contains(&format!("--results {at}: a prefix ends in the name")), "{t}");
    // the ops of a dry run spell an open's flags, not the runner's own bits
    let (_, t) = text(&["dry-run", ast2.to_str().unwrap(), "--replicas", "1", "--gpu", "0"]);
    assert!(t.contains("open w/1 flags=WRONLY|CREAT|DIRECT"), "{t}");
    // what datagen only refuses is not offered by its help
    let (_, t) = text(&["datagen", "--help"]);
    assert!(t.contains("--expect-case-sha") && !t.contains("--expect-workload-id"), "{t}");
    assert!(text(&["datagen", a, "--root", "x", "--expect-workload-id", "0"]).1.contains("a run's check"));
}

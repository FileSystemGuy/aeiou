//! `aeiou-trace`: the trace side of the suite (`builder/REFERENCE.md` §7, `DESIGN_REVIEW.md`
//! §3.42, §3.89): the locality metrics of a real application from an strace of it, an exported
//! trace file, or an object-store request log; the runner's trace file for a `trace` node; the
//! structural digest a fit is made from (`aeiou::digest`), with its interview, the application
//! records, and the answers file (`aeiou::interview`, `aeiou::applications`); and the comparison
//! of the application's document with the abstract's, two digests' structure and any two
//! documents' numbers (`aeiou::compare`, §3.89 stage 4); and the capture that starts the
//! application under a trace and keeps the record beside it (`aeiou::capture`, §3.96).

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use serde_json::{json, Value};

use aeiou::usage::{self, Missing, UsageError};
use aeiou::{applications, capset, capture, compare, digest, exclude, export, interview, objectlog, strace};

const ABOUT: &str = "Locality metrics of a real application from an strace of it, the runner's trace file, the structural digest a fit is made from, the comparison of the application's with its abstract's (the digest of aeiou dry-run --emit-trace, or aeiou dry-run --metrics-json), and the capture of the trace with its record";
const EXIT_PIPE: i32 = 141;

#[derive(Parser)]
#[command(name = "aeiou-trace", version, about = ABOUT, override_usage = "aeiou-trace <COMMAND> [ARGS]...", max_term_width = 120)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compute the metrics of a trace (strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy -o FILE)
    #[command(override_usage = "aeiou-trace metrics [OPTIONS] <TRACE>")]
    Metrics(MetricsArgs),
    /// Write the runner's trace file for a `trace` node from an strace (DESIGN_REVIEW.md §3.58): JSON Lines, one lane per traced task, opens by id, paths relative to --root
    #[command(override_usage = "aeiou-trace export [OPTIONS] --root <DIR> -o <FILE> <TRACE>")]
    Export(ExportArgs),
    /// Compare the application's digest or metrics with the abstract's: structure, then numbers
    #[command(override_usage = "aeiou-trace compare [OPTIONS] <A> <B>")]
    Compare(CompareArgs),
    /// Write the structural digest of a trace: path templates, lanes and their phases, a verdict per site on what the trace decides (permutation or draw, order, size), and the open questions ranked by their divergence at scale
    #[command(override_usage = "aeiou-trace digest [OPTIONS] --root <DIR> <TRACE>")]
    Digest(DigestArgs),
    /// Start COMMAND under a trace (strace -f --seccomp-bpf ...) after checking this node (and, with --ranks, every node), and write the capture directory: trace.txt, the trace every subcommand reads, capture.json, the record of what was captured and how, and with an --endpoint requests.jsonl, the object requests the capture's library saw
    #[command(override_usage = "aeiou-trace capture [OPTIONS] -o <DIR> -- <COMMAND>...")]
    Capture(CaptureArgs),
}

#[derive(clap::Args)]
struct CaptureArgs {
    /// What traces the system calls: strace (any user, slower, loses nothing), ebpf (root or the file capabilities cap_bpf,cap_perfmon; can lose events when its --buffer fills), auto (eBPF where granted, else strace; one host only) [default: auto]
    #[arg(long, value_name = "SOURCE", value_parser = ["auto", "ebpf", "strace"])]
    source: Option<String>,
    /// A directory the application's data is under (repeatable): its mount is recorded and compared across nodes. At least one --root or --endpoint
    #[arg(long, value_name = "DIR")]
    root: Vec<String>,
    /// An object store the application talks to, as a URL (s3://BUCKET[/PREFIX], http://HOST:PORT[/BUCKET]; repeatable): recorded with its scheme, sent an anchor HEAD at the start and the end when http(s)
    #[arg(long, value_name = "URL")]
    endpoint: Vec<String>,
    /// Sync and drop the page cache (3 into /proc/sys/vm/drop_caches, root only) before the command starts; recorded either way
    #[arg(long)]
    cold: bool,
    /// shim: preload the capture's library into the command, recording the heads of its HTTP requests and responses (a shared libssl's or libc's socket calls) into requests.jsonl; none: no library [default: shim with an --endpoint, else none]
    #[arg(long, value_name = "MODE", value_parser = ["shim", "none"])]
    requests: Option<String>,
    /// The size of the library's log, reserved before the command starts (KiB, MiB, GiB); a request and its response take about half a KiB [default: 256MiB]
    #[arg(long, value_name = "SIZE")]
    requests_buffer: Option<String>,
    /// The eBPF source's ring buffer, a power of two from 64KiB to 2GiB: a full one loses events, and the capture says so and suggests a larger one [default: 256MiB]
    #[arg(long, value_name = "SIZE")]
    buffer: Option<String>,
    /// The eBPF source's faults on mappings: a thread's faults on a file, one after another at one stride, are one record until one comes more than DURATION after the last ended (ns, us, ms, s), so a pause in the application ends a run [default: 1ms]
    #[arg(long, value_name = "DURATION")]
    fault_gap: Option<String>,
    /// What capture.json keeps of the command line: recorded, every argument, the value of an option or a variable named as a secret (password, token, key, auth, ...) and a URL's password replaced by <redacted>; none, the program alone, for a secret passed by position [default: recorded]
    #[arg(long, value_name = "MODE", value_parser = ["recorded", "none"])]
    argv: Option<String>,
    /// Start although CHECK failed (repeatable; one of the checks by name); printed and recorded
    #[arg(long, value_name = "CHECK")]
    accept: Vec<String>,
    /// Run the checks (with --ranks, on every node and across them) and start nothing; -o is checked and not made
    #[arg(long)]
    check: bool,
    /// Write DIR/trace.txt again from DIR/syscalls.bin, the eBPF source's records, and DIR/requests.jsonl from DIR/requests.bin, the capture library's, with this aeiou-trace's converter, and update DIR/capture.json; starts nothing, takes no other option
    #[arg(long, value_name = "DIR", conflicts_with_all = ["out", "check", "command", "root", "endpoint"])]
    convert: Option<String>,
    /// The capture this node joins (the same on every node); default $SLURM_JOB_ID when set. Captures of one id may share a host
    #[arg(long, value_name = "ID")]
    capture_id: Option<String>,
    /// Number of nodes of the capture; with more than 1, --rank and --coordinator too (aeiou-launch appends all three)
    #[arg(long, value_name = "N")]
    ranks: Option<i64>,
    /// This node's index, 0 to N-1; rank 0 runs the coordinator, compares the nodes, and writes capture-set.json
    #[arg(long, value_name = "R")]
    rank: Option<i64>,
    /// With --ranks above 1: the coordinator's address. Rank 0 listens on it (in-process); every rank connects to it
    #[arg(long, value_name = "HOST:PORT")]
    coordinator: Option<String>,
    /// Required: the capture directory, new or empty, on a node-local disk outside every --root; %h expands to the host, %p to the pid
    #[arg(short, long, value_name = "DIR")]
    out: Option<String>,
    /// After --: the command and its arguments, started under the trace as the invoking user
    #[arg(last = true, value_name = "COMMAND")]
    command: Vec<String>,
}

#[derive(clap::Args)]
struct MetricsArgs {
    /// The strace output file, an exported trace file, an object-store request log (MinIO audit, S3 server access, a capture's requests.jsonl), a capture directory, or - for stdin
    trace: Option<String>,
    /// Count only calls on paths under DIR (repeatable; required for an strace, not for an exported trace file)
    #[arg(long, value_name = "DIR")]
    root: Vec<String>,
    /// Leave out paths whose part below the root matches GLOB (repeatable; * crosses /)
    #[arg(long, value_name = "GLOB")]
    exclude: Vec<String>,
    /// Resolve relative paths against DIR when the trace does not say (no -y)
    #[arg(long, value_name = "DIR")]
    cwd: Option<String>,
    /// The block metrics too, reuse and popularity in blocks of BYTES, as captures taken before 2026-10-22 have them (the extent metrics are always there)
    #[arg(long, value_name = "BYTES")]
    metrics_block: Option<i64>,
    /// The process tree under PID is one instance (repeatable; an strace's alone, and needs clone in it); default: the whole trace is one instance
    #[arg(long, value_name = "PID")]
    instance_root: Vec<i64>,
    /// Report depth: consecutive io_submit rounds of a thread form a chain until more than US microseconds pass between a round's end and the next submit (an strace's alone)
    #[arg(long, value_name = "US", value_parser = non_negative)]
    chain_gap_us: Option<f64>,
    /// Write the JSON document (aeiou_metrics: 2) to FILE instead of stdout
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
}

#[derive(clap::Args)]
struct ExportArgs {
    /// The strace output file, an object-store request log (MinIO audit, S3 server access, a capture's requests.jsonl), a capture directory, or - for stdin
    trace: Option<String>,
    /// Required: export only calls on paths under DIR, written relative to it
    #[arg(long, value_name = "DIR")]
    root: Option<String>,
    /// Leave out paths whose part below the root matches GLOB (repeatable; * crosses /)
    #[arg(long, value_name = "GLOB")]
    exclude: Vec<String>,
    /// Resolve relative paths against DIR when the trace does not say (no -y)
    #[arg(long, value_name = "DIR")]
    cwd: Option<String>,
    /// Required: the trace file to write; its sha256 is printed, for the abstract's `trace` node
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
}

#[derive(clap::Args)]
struct DigestArgs {
    /// The strace output file, an exported trace file, an object-store request log (MinIO audit, S3 server access, a capture's requests.jsonl), or a capture directory; a file, never stdin: the comparison after the fit and a re-run with answers read it again
    trace: Option<String>,
    /// Digest only calls on paths under DIR, written relative to it (required for an strace, not for an exported trace file)
    #[arg(long, value_name = "DIR")]
    root: Option<String>,
    /// Leave out paths whose part below the root matches GLOB (repeatable; * crosses /)
    #[arg(long, value_name = "GLOB")]
    exclude: Vec<String>,
    /// Resolve relative paths against DIR when the trace does not say (no -y)
    #[arg(long, value_name = "DIR")]
    cwd: Option<String>,
    /// Project the open questions over N passes over the set (default 1): the share a draw with replacement never reads is e^-N
    #[arg(long, value_name = "N", allow_negative_numbers = true)]
    epochs: Option<i64>,
    /// The files the application could have chosen among (the corpus); default: the distinct paths the trace touched. Decides a pass from a draw when no path repeats
    #[arg(long, value_name = "N", allow_negative_numbers = true)]
    candidates: Option<i64>,
    /// Include every raw path under each template, and the trace's own path as given (the digest otherwise carries templates, counts, and the trace's file name only)
    #[arg(long)]
    paths: bool,
    /// The block metrics too in the metrics section, reuse and popularity in blocks of BYTES, as captures taken before 2026-10-22 have them
    #[arg(long, value_name = "BYTES", allow_negative_numbers = true)]
    metrics_block: Option<i64>,
    /// The metrics section: the process tree under PID is one instance (repeatable; an strace's alone, and needs clone in it); default: the whole trace is one instance
    #[arg(long, value_name = "PID")]
    instance_root: Vec<i64>,
    /// The metrics section reports depth: consecutive io_submit rounds of a thread form a chain until more than US microseconds pass between a round's end and the next submit (an strace's alone)
    #[arg(long, value_name = "US", value_parser = non_negative)]
    chain_gap_us: Option<f64>,
    /// Print the text report instead of the JSON document (with -o, the report is printed beside the file anyway)
    #[arg(long)]
    text: bool,
    /// Write the JSON document (aeiou_digest: 2) to FILE and print the text report
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// The answers file (aeiou_answers: 1): replayed when it exists, so the questions are not asked; written there after an interactive run. Default after an interactive run with -o: the document's name with .answers.json
    #[arg(long, value_name = "FILE")]
    answers: Option<String>,
    /// Ask nothing even on a terminal: every undecided verdict stays open
    #[arg(long)]
    no_questions: bool,
    /// Record NAME as the one who answered (default: user@host)
    #[arg(long, value_name = "NAME")]
    answered_by: Option<String>,
    /// The application records (default: the ones built into the tool, the checkout's applications/ it was built from)
    #[arg(long, value_name = "DIR")]
    applications: Option<String>,
    /// State the traced application instead of being asked: its record's defaults and assertions apply, with the record as their provenance
    #[arg(long, value_name = "NAME[@VERSION]")]
    application: Option<String>,
}

#[derive(clap::Args)]
struct CompareArgs {
    /// The application's document: a digest (aeiou_digest: 2), or a metrics document (aeiou_metrics: 2, or 1 from before 2026-10-22: numbers only)
    a: Option<String>,
    /// The document A is compared with, the abstract's: the digest of its aeiou dry-run --emit-trace, or its aeiou dry-run --metrics-json
    b: Option<String>,
    /// Use this actor template's metrics of A instead of its total
    #[arg(long, value_name = "NAME")]
    template_a: Option<String>,
    /// Use this actor template's metrics of B instead of its total
    #[arg(long, value_name = "NAME")]
    template_b: Option<String>,
    /// Exit 1 if any distance exceeds X (one number for every row; --judge is the rule by class)
    #[arg(long, value_name = "X", value_parser = non_negative)]
    max_distance: Option<f64>,
    /// Judge each row against the tolerance of its class (A the trace, B the abstract) and exit 1 if any is outside
    #[arg(long)]
    judge: bool,
    /// A tolerance file (aeiou_tolerances: 1): class tolerances that replace the defaults, the rows the trace cannot show, the rows recorded as outside; implies --judge
    #[arg(long, value_name = "FILE")]
    tolerances: Option<String>,
    /// A metrics document of B's abstract at the same parameters and another seed (repeatable): a row's tolerance is raised by its largest distance between B and these; implies --judge
    #[arg(long = "self", value_name = "FILE")]
    selfs: Vec<String>,
    /// Only the rows whose metric starts with PREFIX (repeatable); one that starts none is an error
    #[arg(long, value_name = "PREFIX")]
    only: Vec<String>,
    /// Pair A's template A with B's template B, written as the digests write them, when neither their text nor their shape pairs them (repeatable)
    #[arg(long, value_name = "A=B")]
    pair: Vec<String>,
    /// Print the comparison as one JSON document (aeiou_compare: 1) instead of the text
    #[arg(long)]
    json: bool,
}

/// A finite number at least 0 (`usage.non_negative` of the Python tools).
fn non_negative(s: &str) -> std::result::Result<f64, String> {
    match s.parse::<f64>() {
        Ok(x) if x.is_finite() && x >= 0.0 => Ok(x),
        _ => Err("not a finite number at least 0".into()),
    }
}

/// An OS error as the suite prints one (`No such file or directory (os error 2)`).
fn cause(e: &std::io::Error) -> String {
    e.to_string()
}

/// The trace, `-` for stdin spooled to a file: an export and an object log are read twice.
struct Input {
    path: PathBuf,
    /// Standard input's copy, a file whose name is gone, so that nothing of it is left however
    /// the tool ends.
    spool: Option<Arc<File>>,
    /// A capture set's directory, read as one capture (G23).
    set: Option<capset::Set>,
}

impl Input {
    fn open(name: &str) -> Result<Input> {
        if capset::is_set(std::path::Path::new(name)) {
            return Ok(Input { path: PathBuf::from(name), spool: None, set: Some(capset::Set::open(std::path::Path::new(name))?) });
        }
        if name != "-" {
            File::open(name).map_err(|e| anyhow!("{name}: {}", cause(&e)))?;
            return Ok(Input { path: PathBuf::from(name), spool: None, set: None });
        }
        let mut f = nameless()?;
        std::io::copy(&mut std::io::stdin().lock(), &mut f).map_err(|e| anyhow!("standard input, copied to {}: {}", std::env::temp_dir().display(), cause(&e)))?;
        Ok(Input { path: PathBuf::from(name), spool: Some(Arc::new(f)), set: None })
    }

    /// The links the capture's record tells of, a set's node by its own (RC6: of a root reached
    /// through one half the calls were left out).
    fn links(&self) -> Vec<(i64, Vec<strace::Link>)> {
        if let Some(set) = &self.set {
            return set.links();
        }
        let rec: Value = std::fs::read_to_string(self.path.with_file_name("capture.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        if self.spool.is_some() || self.path.file_name().and_then(|f| f.to_str()) != rec["trace"]["file"].as_str() {
            return vec![];
        }
        vec![(0, strace::links(&rec))]
    }

    fn reader(&self) -> std::io::Result<Box<dyn BufRead>> {
        if let Some(set) = &self.set {
            return set.reader();
        }
        if let Some(f) = &self.spool {
            return Ok(Box::new(BufReader::with_capacity(1 << 20, Spooled { f: f.clone(), at: 0 })));
        }
        Ok(Box::new(BufReader::with_capacity(1 << 20, File::open(&self.path)?)))
    }

    /// `saved::apart` for a command that reads this input and `more`, and writes `outputs`.
    fn apart(&self, outputs: &[(&str, &std::path::Path)], more: &[(String, &std::path::Path)]) -> Result<()> {
        let mut files: Vec<PathBuf> = match &self.set {
            Some(set) => set.nodes.iter().map(|n| n.trace.clone()).chain([set.dir.join("capture.json")]).collect(),
            None if self.spool.is_some() => vec![PathBuf::from("/dev/stdin")],
            None => vec![self.path.clone()],
        };
        // a capture's record, read with its trace
        let records: Vec<PathBuf> = files.iter().map(|f| f.with_file_name("capture.json")).filter(|f| f.is_file()).collect();
        files.extend(records);
        let mut inputs = more.to_vec();
        inputs.extend(files.iter().map(|f| ("the trace".into(), f.as_path())));
        aeiou::saved::apart(outputs, &inputs)
    }

    /// What identifies the input: a file's sha256, a set's of its nodes' traces and offsets.
    fn sha256(&self) -> Result<String> {
        match &self.set {
            Some(set) => Ok(set.sha256()),
            None => sha256_of(&self.path.to_string_lossy()),
        }
    }

    fn first_line(&self) -> Result<String> {
        let mut r = self.reader()?;
        let mut buf = Vec::new();
        r.read_until(b'\n', &mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}

/// A new file in the temporary directory, its name removed as soon as it is open.
fn nameless() -> Result<File> {
    let mut n = 0;
    loop {
        let path = std::env::temp_dir().join(format!("aeiou-trace-stdin-{}-{n}", std::process::id()));
        match OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path) {
            Ok(f) => {
                std::fs::remove_file(&path).map_err(|e| anyhow!("{}: {}", path.display(), cause(&e)))?;
                return Ok(f);
            }
            // one a killed process of this pid left
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && n < 100 => n += 1,
            Err(e) => return Err(anyhow!("{}: {}", path.display(), cause(&e))),
        }
    }
}

/// One reading of the spooled trace from its start, by its descriptor.
struct Spooled {
    f: Arc<File>,
    at: u64,
}

impl Read for Spooled {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.f.read_at(buf, self.at)?;
        self.at += n as u64;
        Ok(n)
    }
}

/// A capture directory (`aeiou-trace capture -o DIR`) read in place of a trace: its trace.txt
/// when the roots are directories, its requests.jsonl when they name a bucket; the command's
/// working directory the default `--cwd`. Anything else is read as it is.
fn in_capture(trace: String, roots: &[&str], cwd: Option<String>) -> Result<(String, Option<String>)> {
    let dir = std::path::Path::new(&trace);
    if !dir.is_dir() {
        return Ok((trace, cwd));
    }
    if capset::is_set(dir) {
        // every node's trace.txt, merged as it is read (G23); its requests are not read as one
        if roots.iter().any(|r| !(std::path::Path::new(r).is_absolute() || r.starts_with('.') || std::path::Path::new(r).is_dir())) {
            return Err(usage::err(format!("{trace}: a capture set is read as its nodes' traces, under directory roots; read a node's requests.jsonl from its own directory")));
        }
        let rec: Value = std::fs::read_to_string(dir.join("capture.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        let cwd = cwd.or_else(|| rec["command"]["cwd"].as_str().map(str::to_string));
        return Ok((trace, cwd));
    }
    let rec: Value = match std::fs::read_to_string(dir.join("capture.json")) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| anyhow!("{trace}/capture.json: {e}"))?,
        Err(_) => return Err(anyhow!("{trace}: a directory, and not a capture's (no capture.json)")),
    };
    let is_dir = |r: &&&str| std::path::Path::new(r).is_absolute() || r.starts_with('.') || std::path::Path::new(r).is_dir();
    let dirs = roots.iter().filter(is_dir).count();
    let file = if dirs == roots.len() {
        "trace.txt"
    } else if dirs == 0 {
        aeiou::requests::FILE
    } else {
        return Err(usage::err(format!("{trace}: a capture directory's roots are all directories (its trace.txt) or all one bucket (its requests.jsonl)")));
    };
    let path = dir.join(file);
    if file == "trace.txt" && !path.exists() && rec["in_progress"].is_object() && dir.join(aeiou::ebpf::FILE).exists() {
        return Err(anyhow!("{trace}: the capture did not finish; aeiou-trace capture --convert {trace} writes the trace.txt of what it recorded"));
    }
    if !path.exists() {
        return Err(anyhow!("{}: no such file: {}", path.display(), if file == "trace.txt" {
            "not a whole capture".to_string()
        } else if dir.join(aeiou::requests::LOG).exists() {
            format!("the capture did not finish, or had no room for it; aeiou-trace capture --convert {trace} writes it from {}", aeiou::requests::LOG)
        } else {
            format!("captured without the library (--requests none). It is read for --root {0}, which is no directory here and so taken for a bucket's name: a directory is given by its whole path", roots[0])
        }));
    }
    let cwd = cwd.or_else(|| rec["command"]["cwd"].as_str().map(str::to_string));
    Ok((path.to_string_lossy().into_owned(), cwd))
}

/// Whether `trace` is a capture of `aeiou run`, by its record's command (G28): the record beside
/// a capture's trace that names it, or a capture set's rank 0's. A command not kept (`--argv none`)
/// is not known to be one.
fn runs_aeiou(trace: &str) -> bool {
    let path = std::path::Path::new(trace);
    let (dir, file) = if capset::is_set(path) { (Some(path), None) } else { (path.parent(), path.file_name().and_then(|f| f.to_str())) };
    let Some(rec) = dir.and_then(|d| std::fs::read_to_string(d.join("capture.json")).ok()).and_then(|t| serde_json::from_str::<Value>(&t).ok()) else {
        return false;
    };
    if file.is_some_and(|f| rec["trace"]["file"].as_str() != Some(f)) {
        return false;
    }
    let argv = &rec["command"]["argv"];
    let program = argv[0].as_str().and_then(|p| std::path::Path::new(p).file_name()).and_then(|f| f.to_str());
    program == Some("aeiou") && argv[1].as_str() == Some("run")
}

/// Why the capture `trace` is of is not whole, or `None`: a set's reasons, or those of the
/// record beside a trace or a request log, wherever the file was named from. The person is warned
/// here, and the document says it (`note_incomplete`). A record of another trace says nothing.
fn capture_incomplete(trace: &str, set: Option<&capset::Set>) -> Option<String> {
    let path = std::path::Path::new(trace);
    let (why, what) = match set {
        Some(set) => (set.incomplete.clone(), "the trace"),
        None => {
            let rec: Value = serde_json::from_str(&std::fs::read_to_string(path.parent()?.join("capture.json")).ok()?).ok()?;
            if path.file_name()? == aeiou::requests::FILE {
                if let Some(w) = aeiou::requests::not_reached_by(&rec["requests"]) {
                    aeiou::eprintln_or_drop!("WARNING: {trace}: {w}");
                }
                (aeiou::requests::incomplete_because(&rec["requests"]), "its requests")
            } else {
                let why = capset::incomplete_because(&rec);
                // a capture killed before its end recorded no trace, or (strace's) its name and no
                // sum (RC10): this one
                let its = if rec["trace"]["sha256"].is_string() {
                    path.file_name()?.to_str() == rec["trace"]["file"].as_str() && !why.is_empty() && sha256_of(trace).ok()?.as_str() == rec["trace"]["sha256"].as_str()?
                } else {
                    path.file_name()? == "trace.txt"
                };
                (if its { why } else { vec![] }, "the trace")
            }
        }
    };
    if why.is_empty() {
        return None;
    }
    let why = why.join("; ");
    aeiou::eprintln_or_drop!("WARNING: {trace}: {what} {} incomplete: {why}", if what == "the trace" { "is" } else { "are" });
    Some(why)
}

/// The document told why its capture is not whole: what leaves its owner is the document.
fn note_incomplete(notes: &mut Value, why: &Option<String>) {
    if let Some(why) = why {
        notes[strace::CAPTURE_INCOMPLETE] = json!(why);
    }
}

/// What an eBPF capture counted that the trace does not show, so the document does: the calls
/// that moved data on descriptors it has no name for (`Stats`'s `calls_unnamed`: a pipe's or a
/// socket's are in no number anyway, a file's should be), and the opens that go by a symbolic
/// link's name (`links_changed_since_opened`).
fn note_unnamed(notes: &mut Value, trace: &str, set: Option<&capset::Set>) {
    let of = |t: &std::path::Path| -> Option<[u64; 2]> {
        let rec: Value = serde_json::from_str(&std::fs::read_to_string(t.parent()?.join("capture.json")).ok()?).ok()?;
        let n = ["calls_unnamed", "links_changed_since_opened"].map(|k| rec["conversion"][k].as_u64().unwrap_or(0));
        if n == [0, 0] {
            return None;
        }
        capture_of(t.to_str()?, None).map(|_| n)
    };
    let all: Vec<[u64; 2]> = match set {
        Some(s) => s.nodes.iter().filter_map(|n| of(&n.trace)).collect(),
        None => of(std::path::Path::new(trace)).into_iter().collect(),
    };
    for (i, k) in ["calls_on_unnamed_descriptors", LINKS_CHANGED].into_iter().enumerate() {
        let n: u64 = all.iter().map(|a| a[i]).sum();
        if n > 0 {
            notes[k] = json!(n);
        }
    }
}

const LINKS_CHANGED: &str = "opens_through_links_changed_since";

fn say_links_changed(tool: &str, notes: &Value) {
    if let Some(n) = notes[LINKS_CHANGED].as_u64() {
        aeiou::eprintln_or_drop!("{tool}: {}", aeiou::ebpf::links_changed(n));
    }
}

/// The record of the capture `trace` is the trace of: the `capture.json` beside it, when its
/// `trace` names this file and this content (`sha` its sha256, made when the record exists);
/// its source's name and the checks it waived. A record of another trace says nothing of it.
fn capture_of(trace: &str, sha: Option<&str>) -> Option<(String, Value)> {
    let path = std::path::Path::new(trace);
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(path.parent()?.join("capture.json")).ok()?).ok()?;
    let file = path.file_name()?.to_str()?;
    if rec["trace"]["file"].as_str() != Some(file) {
        return None;
    }
    let sha = match sha {
        Some(s) => s.to_string(),
        None => sha256_of(trace).ok()?,
    };
    if rec["trace"]["sha256"].as_str() != Some(sha.as_str()) {
        return None;
    }
    let name = rec["source"]["name"].as_str()?.to_string();
    Some((name, rec.get("waivers").cloned().unwrap_or(json!([]))))
}

/// A path as a digest names it: its last `keep` components, for where it was is its owner's; as
/// it was given with `--paths`.
fn named(path: &str, keep: usize, paths: bool) -> String {
    let parts: Vec<&str> = path.split('/').filter(|c| !c.is_empty() && *c != ".").collect();
    if paths || parts.is_empty() || parts[parts.len().saturating_sub(keep)..].contains(&"..") {
        return if paths { path.to_string() } else { "trace".into() };
    }
    parts[parts.len().saturating_sub(keep)..].join("/")
}

fn write_out(path: &PathBuf, text: &str) -> Result<()> {
    aeiou::saved::write(path, text).map_err(|e| anyhow!("{}: {}", path.display(), cause(&e)))
}

/// Standard output, written whole; a reader that went away ends the tool quietly, as the runner.
fn print_out(text: &str) {
    let mut out = std::io::stdout().lock();
    if let Err(e) = out.write_all(text.as_bytes()).and_then(|_| out.flush()) {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            std::process::exit(EXIT_PIPE);
        }
        aeiou::eprintln_or_drop!("aeiou-trace: standard output: {e}");
        std::process::exit(1);
    }
}

fn notes_lines(notes: &Value) -> String {
    notes.as_object().map(|m| m.iter().map(|(k, v)| format!("note: {k}: {}\n", v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))).collect()).unwrap_or_default()
}

/// The warning that a trace is incomplete (`DESIGN_REVIEW.md` §3.92): descriptors used without
/// the open that made them, `missing` the opens the export synthesized (`missing_opens`), or,
/// where the tool exported nothing, their count alone. Printed to stderr; the tool goes on.
fn incomplete(prog: &str, count: u64, missing: Option<&Value>, what: &str) -> String {
    if count == 0 {
        return String::new();
    }
    let mut out = format!(
        "{prog}: WARNING: the trace is incomplete: {count} descriptor(s) were used without the open that made them, held from before strace began (attached with strace -p to a running process, inherited from the shell, or received over a socket, which needs %network in -e trace=); {what}\n"
    );
    for m in missing.and_then(Value::as_array).into_iter().flatten() {
        out += &format!("  {} (first used by {} in lane {})\n", m["path"].as_str().unwrap_or(""), m["first"].as_str().unwrap_or(""), m["lane"]);
    }
    out + "  trace the command from its start: strace -f --seccomp-bpf ... -o FILE COMMAND\n"
}

/// The warning that a trace prints what the capture's line keeps out, where a secret can be
/// (brief item 62): from a metrics document's `notes`. Printed to stderr; the tool goes on.
fn secrets(prog: &str, notes: &Value) -> String {
    let n = |k: &str| notes.get(k).and_then(Value::as_u64).unwrap_or(0);
    let (args, data) = (n(strace::ARGUMENTS_PRINTED), n(strace::DATA_PRINTED));
    if args + data == 0 {
        return String::new();
    }
    format!("{prog}: WARNING: this trace may hold secrets: {args} execve(s) with their arguments and environment, {data} call(s) with their bytes; {}\n", strace::SECRETS)
}

/// The warning for a header (an export's, a trace file's) that lists synthesized opens.
fn incomplete_of(prog: &str, header: &Value) -> String {
    let missing = header.get("missing_opens");
    let n = missing.and_then(Value::as_array).map_or(0, Vec::len) as u64;
    incomplete(prog, n, missing, "an open was synthesized for each at its first use, its flags its use, its position 0, so its calls are replayed:")
}

/// The warnings of what an object log's export left out, or cannot name, by its notes.
fn left_out_of_a_log(header: &Value) -> String {
    let notes = &header["notes"];
    let said = [
        (objectlog::MARKERS_LEFT_OUT, "request(s) on directory markers (empty objects whose keys end in `/`) left out: a replay makes, looks at, and deletes none"),
        (objectlog::KEYS_END_IN_SLASH, "request(s) on objects with bytes whose keys end in `/`: a replay names them without it, which are other keys"),
        (objectlog::PARTS_REFUSED, "multipart part(s) refused by the store left out: a replay sends those it took"),
    ];
    let copies = notes.get(objectlog::COPIES_LEFT_OUT).map(|n| {
        let first = header["copied"].as_object().and_then(|m| m.iter().find(|(_, c)| *c == "UploadPartCopy")).map_or(String::new(), |(k, _)| format!(", `{k}` the first by name,"));
        format!("aeiou-trace export: WARNING: {n} multipart upload(s) with parts the store copied itself (UploadPartCopy){first} left out whole: a replay does not make these objects\n")
    });
    said.iter().filter_map(|(k, what)| notes.get(*k).map(|n| format!("aeiou-trace export: WARNING: {n} {what}\n"))).chain(copies).collect()
}

/// The warning that requests of one lane were in flight at once, which an exported line has after another.
fn one_at_a_time(prog: &str, header: &Value) -> String {
    let notes = &header["notes"];
    let (Some(n), Some(most)) = (notes[objectlog::OVERLAPPING].as_u64(), notes[objectlog::IN_FLIGHT].as_u64()) else { return String::new() };
    let (lane, who) = if header["source"] == "aeiou-requests" { ("thread", "an async client") } else { ("host", "its threads, its processes, or an async client, which the log does not tell apart") };
    format!("{prog}: WARNING: {n} request(s) began before an earlier one of their client {lane} had ended, up to {most} at once ({who}): a lane has them one after another, and so has a replay, whose concurrency is then not the program's\n")
}

/// The warning that an object log's requests under the root went to several hosts, or MinIO deployments, which may
/// be several stores, each with a bucket of that name.
fn several_stores(prog: &str, header: &Value) -> String {
    let Some(stores) = header["stores"].as_array() else { return String::new() };
    let named = stores.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
    let (what, may) = if header["source"] == "minio-audit" { ("MinIO deployments", "") } else { ("hosts", " if they are several stores, and nothing is wrong if they are one store's") };
    format!("{prog}: WARNING: the requests under --root went to {} {what} ({named}): their objects of one name are read as one{may}; for one of them alone, give a log of its lines (and the log's first, in a capture's requests.jsonl)\n", stores.len())
}

/// The warning of the names an export writes without the secret they hold (`strace::NAMES_REDACTED`).
fn names_redacted(notes: &Value) -> String {
    notes.get(strace::NAMES_REDACTED).map_or(String::new(), |n| format!("aeiou-trace export: WARNING: {n} name(s) hold a secret of a URL's (a download named after a presigned one), written as REDACTED-N in the trace file: a replay that reads such a file needs it under the name as written\n"))
}

fn missing_object_root(kind: &str) -> anyhow::Error {
    let mut m = Missing::new();
    m.need(false, "--root <BUCKET[/PREFIX]>", "the bucket, and the prefix under it, whose requests count", Some(&format!("needed for an object log ({kind})")));
    m.check().unwrap_err()
}

/// Refuse an option only an strace can answer for an exported trace file or an object log, by
/// the input's first line.
fn refuse_strace_only(trace: &str, first: &str, mo: &digest::MetricsOpts) -> Result<()> {
    let exported = first.starts_with("{\"aeiou_trace\"");
    if exported || objectlog::source_of(first).is_some() {
        if let Some(opt) = digest::strace_only(mo) {
            return Err(usage::err(format!("{opt}: only an strace has the process tree and the rounds' ends it needs; {trace} is {}", if exported { "an exported trace file" } else { "an object-store request log" })));
        }
    }
    Ok(())
}

fn metrics(a: MetricsArgs) -> Result<()> {
    let mut m = Missing::new();
    let trace = m.want(a.trace, "<TRACE>", "the strace output file, or - for stdin", None);
    m.check()?;
    let roots: Vec<&str> = a.root.iter().map(String::as_str).collect();
    let (trace, cwd) = in_capture(trace.unwrap(), &roots, a.cwd.clone())?;
    if a.metrics_block.is_some_and(|b| b < 1) {
        return Err(usage::err("--metrics-block must be at least 1"));
    }
    let block = a.metrics_block.map(|b| b as u64);
    let input = Input::open(&trace)?;
    if let Some(out) = &a.out {
        input.apart(&[("-o", out)], &[])?;
    }
    let first = input.first_line()?;
    let opener = || input.reader();
    let short = capture_incomplete(&trace, input.set.as_ref());
    refuse_strace_only(&trace, &first, &digest::MetricsOpts { instance_roots: a.instance_root.clone(), chain_gap_us: a.chain_gap_us, ..Default::default() })?;
    let mut log = Value::Null;
    let mut doc = if first.starts_with("{\"aeiou_trace\"") {
        let header: Value = serde_json::from_str(&first).unwrap_or(Value::Null);
        for (carried, root) in header["root"].as_str().iter().flat_map(|c| a.root.iter().map(move |r| (*c, r))) {
            digest::its_root(carried, root).map_err(|e| anyhow!("{trace}: {e:#}"))?;
        }
        let d = export::metrics_of_file(exclude::excluding(input.reader()?, &a.exclude), block).map_err(|e| anyhow!("{trace}: {e:#}"))?;
        if d["total"]["ops"].as_u64() == Some(0) {
            return Err(anyhow!("{trace}: {}", digest::no_call(&a.exclude)));
        }
        d
    } else if let Some(kind) = objectlog::source_of(&first) {
        match a.root.len() {
            0 => return Err(missing_object_root(kind)),
            1 => {}
            n => return Err(anyhow!("{trace}: an object log takes one --root BUCKET[/PREFIX], not {n}")),
        }
        let (d, header) = objectlog::metrics(&opener, &a.root[0], &a.exclude, kind, block).map_err(|e| anyhow!("{trace}: {e:#}"))?;
        if d["total"]["ops"].as_u64() == Some(0) {
            return Err(anyhow!("{trace}: {}", objectlog::none_under(&a.root[0], &header)));
        }
        log = header;
        d
    } else {
        if a.root.is_empty() {
            let mut m = Missing::new();
            m.need(false, "--root <DIR>", "count only calls on paths under DIR (repeatable)", Some("needed for an strace; an exported trace file carries its root"));
            m.check()?;
        }
        let narrowed: Vec<&str> = [("--exclude", !a.exclude.is_empty()), ("--instance-root", !a.instance_root.is_empty())].into_iter().filter(|x| x.1).map(|x| x.0).collect();
        let o = strace::Opts {
            roots: a.root.iter().map(|r| strace::abspath(r)).collect(),
            exclude: a.exclude,
            cwd,
            // a set's instances are its nodes' first processes unless named
            instance_roots: match &input.set {
                Some(set) if a.instance_root.is_empty() => set.roots.clone(),
                _ => a.instance_root,
            },
            chain_gap_us: a.chain_gap_us,
            block,
            links: input.links(),
        };
        let (d, seen) = strace::metrics(input.reader()?, &o).map_err(|e| anyhow!("{trace}: {e:#}"))?;
        if d["total"]["ops"].as_u64() == Some(0) {
            let roots: Vec<String> = d["roots"].as_array().map(|r| r.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
            return Err(anyhow!("{trace}: {}", strace::nothing_counted(&roots, &narrowed, seen)));
        }
        d
    };
    doc["trace"] = json!(trace);
    if let Some(set) = &input.set {
        doc["source"] = json!(set.source);
        doc["capture_set"] = set.json();
    } else if doc.get("source").and_then(Value::as_str) == Some("strace") {
        if let Some((name, _)) = capture_of(&trace, None) {
            doc["source"] = json!(name);
        }
    }
    note_incomplete(&mut doc["notes"], &short);
    note_unnamed(&mut doc["notes"], &trace, input.set.as_ref());
    if let Some(n) = doc["notes"]["calls_on_unnamed_descriptors"].as_u64() {
        aeiou::eprintln_or_drop!("aeiou-trace metrics: {}", aeiou::ebpf::unnamed_calls(n));
    }
    say_links_changed("aeiou-trace metrics", &doc["notes"]);
    let held = doc["notes"]["descriptors_without_open"].as_u64().unwrap_or(0);
    if let Some(roots) = doc["notes"][strace::ROOTS_UNMET].as_str() {
        aeiou::eprintln_or_drop!("aeiou-trace metrics: WARNING: no path of the trace is under --root {roots}: nothing is counted of it");
    }
    aeiou::eprint_or_drop!("{}", strace::linked("aeiou-trace metrics", &doc["notes"]));
    aeiou::eprint_or_drop!("{}", several_stores("aeiou-trace metrics", &log));
    aeiou::eprint_or_drop!("{}", incomplete("aeiou-trace metrics", held, None, "their calls are counted from position 0, the open's own work not at all"));
    let text = serde_json::to_string_pretty(&doc)? + "\n";
    match &a.out {
        Some(out) => {
            write_out(out, &text)?;
            let t = &doc["total"];
            let roots: Vec<&str> = doc["roots"].as_array().map(|r| r.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            print_out(&format!(
                "{} ops under {}: read {} bytes, wrote {} bytes; {} thread(s); {}\n{}",
                t["ops"],
                roots.join(", "),
                t["bytes_read"],
                t["bytes_written"],
                doc["contexts"],
                out.display(),
                notes_lines(&doc["notes"])
            ));
        }
        None => print_out(&text),
    }
    aeiou::eprint_or_drop!("{}", secrets("aeiou-trace metrics", &doc["notes"]));
    Ok(())
}

fn export_cmd(a: ExportArgs) -> Result<()> {
    let mut m = Missing::new();
    let trace = m.want(a.trace, "<TRACE>", "the strace output file, or - for stdin", None);
    let root = m.want(a.root, "--root <DIR>", "the directory the traced application's paths are under; the export is relative to it", None);
    let out = m.want(a.out, "-o <FILE>", "the trace file to write", None);
    m.check()?;
    let (trace, root, out) = (trace.unwrap(), root.unwrap(), out.unwrap());
    let (trace, cwd) = in_capture(trace, &[root.as_str()], a.cwd.clone())?;
    let input = Input::open(&trace)?;
    input.apart(&[("-o", &out)], &[])?;
    let first = input.first_line()?;
    let opener = || input.reader();
    let short = capture_incomplete(&trace, input.set.as_ref());
    // written beside, renamed into place: never an empty or partial trace file at `out`; a device
    // or a pipe there is written to
    let (to, file) = aeiou::saved::target(&out);
    let tmp = if file { to.with_file_name(format!(".{}.aeiou-trace-{}", to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), std::process::id())) } else { to.clone() };
    let result = (|| -> Result<export::Summary> {
        let f = File::create(&tmp).map_err(|e| anyhow!("{}: {}", out.display(), cause(&e)))?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        let summary = if let Some(kind) = objectlog::source_of(&first) {
            let s = objectlog::export(&opener, &root, &a.exclude, kind, None, &mut w).map_err(|e| anyhow!("{trace}: {e:#}"))?;
            if s.lines == 0 {
                if let Some(n) = s.header["notes"].get(objectlog::MARKERS_LEFT_OUT) {
                    return Err(anyhow!("{trace}: nothing to replay under --root {}: {n} request(s) are on directory markers (empty objects whose keys end in `/`), which an export leaves out; {} not written", root.trim_matches('/'), out.display()));
                }
                if let Some(n) = s.header["notes"].get(objectlog::COPIES_LEFT_OUT) {
                    return Err(anyhow!("{trace}: nothing to replay under --root {}: {n} multipart upload(s) have parts the store copied itself (UploadPartCopy), which an export leaves out; {} not written", root.trim_matches('/'), out.display()));
                }
                return Err(anyhow!("{trace}: {}", objectlog::none_under(&root, &s.header)));
            }
            s
        } else {
            let s = export::strace_with_metrics(&opener, &strace::abspath(&root), &a.exclude, cwd.as_deref(), &input.links(), None, None, short.as_deref(), &mut w).map(|(s, _)| s).map_err(|e| anyhow!("{trace}: {e:#}"))?;
            if s.lines == 0 {
                // never an empty trace file: a `trace` node of it would run nothing
                let r = s.header["root"].as_str().unwrap_or("").to_string();
                return Err(anyhow!("{trace}: {}; {} not written", strace::nothing_counted(&[r], if a.exclude.is_empty() { &[] } else { &["--exclude"] }, s.seen), out.display()));
            }
            s
        };
        aeiou::saved::finish(w).map_err(|e| anyhow!("{}: {}", out.display(), cause(&e)))?;
        if file {
            std::fs::rename(&tmp, &to).map_err(|e| anyhow!("{}: {}", out.display(), cause(&e)))?;
        }
        Ok(summary)
    })();
    let s = match result {
        Ok(s) => s,
        Err(e) => {
            if file {
                let _ = std::fs::remove_file(&tmp);
            }
            return Err(e);
        }
    };
    let h = &s.header;
    aeiou::eprint_or_drop!("{}", strace::linked("aeiou-trace export", &h["notes"]));
    aeiou::eprint_or_drop!("{}", incomplete_of("aeiou-trace export", h));
    if let Some(why) = h["unfilled"].as_array().and_then(|f| aeiou::trace::unfilled(f)) {
        aeiou::eprint_or_drop!("aeiou-trace export: WARNING: the trace {why}, and `aeiou run` refuses this file\n");
    }
    aeiou::eprint_or_drop!("{}", left_out_of_a_log(h));
    aeiou::eprint_or_drop!("{}", one_at_a_time("aeiou-trace export", h));
    aeiou::eprint_or_drop!("{}", several_stores("aeiou-trace export", h));
    aeiou::eprint_or_drop!("{}", names_redacted(&h["notes"]));
    print_out(&format!(
        "{} line(s) on {} lane(s), {} open(s), {} path(s) created under {}; {}\nsha256 {}\n{}",
        h["lines"],
        h["lanes"],
        h["opens"],
        ["creates", "in_doubt"].iter().filter_map(|k| h[*k].as_array()).map(Vec::len).sum::<usize>(),
        h["root"].as_str().unwrap_or(""),
        out.display(),
        s.sha256,
        notes_lines(&h["notes"])
    ));
    Ok(())
}

/// `user@host`, as the Python's `getpass.getuser()` finds the user.
fn who() -> String {
    let user = ["LOGNAME", "USER", "LNAME", "USERNAME"].iter().find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty())).unwrap_or_else(|| unsafe { libc::getuid() }.to_string());
    format!("{user}@{}", aeiou::run::hostname())
}

/// Now in UTC to the second, `2026-10-31T12:00:00+00:00`.
fn now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // civil from days (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}+00:00", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn sha256_of(path: &str) -> Result<String> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    std::io::copy(&mut File::open(path).map_err(|e| anyhow!("{path}: {}", cause(&e)))?, &mut h)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// `--application NAME[@VERSION]` checked against the records: the application as the document
/// records it, no record resolved yet.
fn stated_application(records: &applications::Records, stated: &str) -> Result<Value> {
    let (name, version) = stated.split_once('@').unwrap_or((stated, ""));
    if name.is_empty() {
        return Err(usage::err(format!("--application {stated}: expected NAME[@VERSION], and the name is empty; one of {}", records.apps.keys().cloned().collect::<Vec<_>>().join(", "))));
    }
    let Some(app) = records.apps.get(name) else {
        return Err(usage::err(&format!("--application {name}: no such application record; one of {}", records.apps.keys().cloned().collect::<Vec<_>>().join(", "))));
    };
    Ok(json!({"name": app.name, "display": app.display, "version": Some(version).filter(|v| !v.is_empty()), "record": null, "exact": false, "options": {}, "blind_spots": []}))
}

/// The answers file an interactive run leaves beside the document it wrote.
fn answers_beside(out: &str) -> String {
    match out.strip_suffix(".digest.json") {
        Some(stem) => format!("{stem}.answers.json"),
        None => format!("{out}.answers.json"),
    }
}

/// `s` as a shell reads it whole: as it is, or in single quotes.
fn shell_word(s: &str) -> String {
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-./:=,@%+".contains(&b)) {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', r"'\''"))
}

/// The command that writes the document of `a` again from the answers at `answers`: every option
/// given that the document or the report depends on. Who answered and the application stated
/// are in the answers.
fn replay_of(a: &DigestArgs, answers: &str) -> String {
    let mut out = format!("aeiou-trace digest {}", shell_word(a.trace.as_deref().unwrap_or("")));
    let mut opt = |name: &str, v: Option<String>| {
        if let Some(v) = v {
            let eq = if v.starts_with('-') { "=" } else { " " };
            out += &format!(" {name}{eq}{}", shell_word(&v));
        }
    };
    opt("--root", a.root.clone());
    a.exclude.iter().for_each(|g| opt("--exclude", Some(g.clone())));
    opt("--cwd", a.cwd.clone());
    opt("--epochs", a.epochs.map(|n| n.to_string()));
    opt("--candidates", a.candidates.map(|n| n.to_string()));
    opt("--metrics-block", a.metrics_block.map(|n| n.to_string()));
    a.instance_root.iter().for_each(|p| opt("--instance-root", Some(p.to_string())));
    opt("--chain-gap-us", a.chain_gap_us.map(|us| us.to_string()));
    opt("--answers", Some(answers.to_string()));
    opt("-o", a.out.as_ref().map(|p| p.display().to_string()));
    for (name, on) in [("--paths", a.paths), ("--text", a.text)] {
        if on {
            out += &format!(" {name}");
        }
    }
    out
}

fn digest_cmd(a: DigestArgs) -> Result<()> {
    let mut m = Missing::new();
    let trace = m.want(a.trace.clone(), "<TRACE>", "the strace output file, or an exported trace file", None);
    m.check()?;
    let roots: Vec<&str> = a.root.iter().map(String::as_str).collect();
    let (trace, cwd) = in_capture(trace.unwrap(), &roots, a.cwd.clone())?;
    let epochs = a.epochs.unwrap_or(1);
    if epochs < 1 {
        return Err(usage::err("--epochs must be at least 1"));
    }
    if a.candidates.is_some_and(|c| c < 1) {
        return Err(usage::err("--candidates must be at least 1"));
    }
    if a.metrics_block.is_some_and(|b| b < 1) {
        return Err(usage::err("--metrics-block must be at least 1"));
    }
    let mut mo = digest::MetricsOpts { instance_roots: a.instance_root.clone(), chain_gap_us: a.chain_gap_us, block: a.metrics_block.map(|b| b as u64), runner: runs_aeiou(&trace), links: vec![] };
    if trace == "-" {
        return Err(usage::err("the digest reads the trace as a file, never stdin: the comparison after the fit and a re-run with answers read it again"));
    }
    let answers_exist = a.answers.as_deref().is_some_and(|p| std::path::Path::new(p).exists());
    let asking = !a.no_questions && unsafe { libc::isatty(0) } == 1 && !answers_exist;
    if a.answered_by.as_deref().is_some_and(|n| n.trim().is_empty()) {
        return Err(usage::err("--answered-by: empty, and the one who answers is named by it"));
    }
    if a.answered_by.is_some() && !asking && !answers_exist && a.answers.is_none() && a.application.is_none() {
        return Err(usage::err(format!("--answered-by: nothing is asked ({}) or answered (no --answers file, no --application)", if a.no_questions { "--no-questions" } else { "standard input is no terminal" })));
    }
    let records = if asking || a.application.is_some() || a.applications.is_some() {
        Some(match &a.applications {
            Some(dir) => applications::load(std::path::Path::new(dir)).map_err(|e| anyhow!("--applications {e:#}"))?,
            None => applications::shipped(),
        })
    } else {
        None
    };
    let input = Input::open(&trace)?;
    mo.links = input.links();
    if let Some(set) = input.set.as_ref().filter(|_| mo.instance_roots.is_empty()) {
        mo.instance_roots = set.roots.clone();
    }
    let beside = a.out.as_ref().filter(|_| asking).map(|p| answers_beside(&p.to_string_lossy()));
    let mut outputs: Vec<(&str, &std::path::Path)> = a.out.iter().map(|p| ("-o", p.as_path())).collect();
    let mut read: Vec<(String, &std::path::Path)> = vec![];
    match &a.answers {
        Some(p) if answers_exist => read.push(("--answers".into(), p.as_ref())),
        Some(p) => outputs.push(("--answers", p.as_ref())),
        None => outputs.extend(beside.iter().map(|p| ("the answers kept beside -o,", p.as_ref()))),
    }
    let kept = a.applications.as_ref().map(|d| applications::files(std::path::Path::new(d))).unwrap_or_default();
    read.extend(kept.iter().map(|f| ("--applications' record".to_string(), f.as_path())));
    input.apart(&outputs, &read)?;
    let first = input.first_line()?;
    let exported = first.starts_with("{\"aeiou_trace\"");
    refuse_strace_only(&trace, &first, &mo)?;
    if !exported && a.root.is_none() {
        let mut m = Missing::new();
        m.need(false, "--root <DIR>", "digest only calls on paths under DIR", Some("needed for an strace; an exported trace file carries its root"));
        m.check()?;
    }
    let opener = || input.reader();
    let short = capture_incomplete(&trace, input.set.as_ref());
    let mut an = digest::analyze(&opener, &first, a.root.as_deref(), &a.exclude, cwd.as_deref(), &mo).map_err(|e| anyhow!("{trace}: {e:#}"))?;
    aeiou::eprint_or_drop!("{}", strace::linked("aeiou-trace digest", &an.header["notes"]));
    aeiou::eprint_or_drop!("{}", incomplete_of("aeiou-trace digest", &an.header));
    aeiou::eprint_or_drop!("{}", one_at_a_time("aeiou-trace digest", &an.header));
    aeiou::eprint_or_drop!("{}", several_stores("aeiou-trace digest", &an.header));
    if let Some(why) = digest::times_not_told(&an.header) {
        aeiou::eprintln_or_drop!("aeiou-trace digest: WARNING: {why}");
    }
    let sha = input.sha256()?;
    let captured = match &input.set {
        Some(set) => Some((set.source.clone(), json!(set.waived()))),
        None if an.source == "strace" => capture_of(&trace, Some(&sha)),
        None => None,
    };
    if let Some((name, _)) = &captured {
        an.captured_by(name);
    }
    let (mut by, mut at) = (a.answered_by.clone().unwrap_or_else(who), now());
    let o = digest::Opts { epochs, candidates: a.candidates, paths: a.paths };
    let stated = match (&records, &a.application) {
        (Some(r), Some(name)) => Some(stated_application(r, name)?),
        _ => None,
    };
    let mut said = vec![];
    let mut doc = if answers_exist {
        let path = a.answers.as_deref().unwrap();
        let (header, answers) = interview::read_answers(path)?;
        let given = |k: &str| header.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        by = given("by").unwrap_or(by);
        at = given("at").unwrap_or(at);
        let mut doc = an.document(&o, &answers, Some(&by), Some(&at), header.get("application").unwrap_or(&Value::Null));
        if header.get("trace_sha256").and_then(Value::as_str) != Some(sha.as_str()) {
            let other = header.get("trace").and_then(Value::as_str).unwrap_or("None");
            doc["notes"]["answers_trace"] =
                json!(format!("{} was answered on another trace ({}); its answers were checked against this one", named(path, 1, a.paths), named(other, 1, a.paths)));
        }
        doc
    } else if asking {
        let (doc, answers) = interview::interview(&an, &mut interview::Terminal, &o, &by, &at, records.as_ref(), stated);
        if !answers.is_empty() || !doc["application"].is_null() {
            let path = a.answers.clone().or_else(|| a.out.as_ref().map(|p| answers_beside(&p.to_string_lossy())));
            match path {
                Some(path) => {
                    interview::write_answers(&path, &answers, &trace, &sha, &by, &at, &doc["application"])?;
                    said.push(format!("answers: {path}"));
                    said.push(format!("replay without questions: {}", replay_of(&a, &path)));
                }
                None => said.push("answers: in the document only (give -o or --answers FILE to keep them as a file)".into()),
            }
        }
        doc
    } else {
        if let Some(path) = &a.answers {
            return Err(anyhow!("{path}: no such answers file, and no terminal to ask on"));
        }
        let mut answers = vec![];
        let mut application = Value::Null;
        if let (Some(records), Some(mut app)) = (&records, stated) {
            let known = &records.apps[app["name"].as_str().unwrap()];
            let (record, exact) = known.resolve(app["version"].as_str());
            if let Some(record) = record {
                let options: serde_json::Map<String, Value> = record.options.iter().filter_map(|o| Some((o.name.clone(), json!(o.default.as_ref()?)))).collect();
                app["record"] = json!(record.version);
                app["exact"] = json!(exact);
                app["blind_spots"] = json!(records.blind_spots(record, &options));
                app["options"] = json!(options);
                if exact {
                    let all = an.document(&digest::Opts { epochs: 1, candidates: None, paths: true }, &[], None, None, &Value::Null);
                    let templates: Vec<(String, Vec<String>)> = all["templates"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| (t["template"].as_str().unwrap_or("").to_string(), t["raw_paths"].as_array().map(|p| p.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()))
                        .collect();
                    answers = record.assertions(&options, &templates);
                }
            }
            application = app;
        }
        an.document(&o, &answers, Some(&by), Some(&at), &application)
    };
    if let Some(why) = digest::mapped_not_read(&doc) {
        aeiou::eprintln_or_drop!("aeiou-trace digest: WARNING: {why}");
    }
    doc["trace"] = json!(named(&trace, 1, a.paths));
    doc["trace_sha256"] = json!(sha);
    if let Some(set) = &input.set {
        let mut set = set.json();
        let short = |v: &mut Value, keep: usize| *v = json!(named(v.as_str().unwrap_or(""), keep, a.paths));
        short(&mut set["directory"], 1);
        for n in set["nodes"].as_array_mut().into_iter().flatten() {
            short(&mut n["trace"], 2);
        }
        doc["capture_set"] = set;
    }
    if let Some((name, waived)) = captured {
        doc["notes"]["capture"] = json!({"source": name, "waived": waived});
    }
    note_incomplete(&mut doc["notes"], &short);
    note_incomplete(&mut doc["metrics"]["notes"], &short);
    note_unnamed(&mut doc["notes"], &trace, input.set.as_ref());
    say_links_changed("aeiou-trace digest", &doc["notes"]);
    let report = digest::render(&doc);
    if let Some(out) = &a.out {
        write_out(out, &(serde_json::to_string_pretty(&doc)? + "\n"))?;
        print_out(&format!("{report}written: {}\n{}", out.display(), notes_lines(&doc["notes"])));
    } else if a.text {
        print_out(&report);
    } else {
        print_out(&(serde_json::to_string_pretty(&doc)? + "\n"));
    }
    aeiou::eprint_or_drop!("{}", secrets("aeiou-trace digest", &doc["metrics"]["notes"]));
    for line in said {
        aeiou::eprintln_or_drop!("{line}");
    }
    Ok(())
}

fn compare_cmd(a: CompareArgs) -> Result<()> {
    let mut m = Missing::new();
    let first = m.want(a.a, "<A>", "the application's document: a digest, or a metrics document", None);
    let second = m.want(a.b, "<B>", "the document A is compared with, the abstract's", None);
    m.check()?;
    let mut pairs = Vec::new();
    for p in &a.pair {
        match p.split_once('=') {
            Some((x, y)) if !x.is_empty() && !y.is_empty() => pairs.push(p.clone()),
            _ => return Err(usage::err(format!("--pair {p}: give A's template and B's as A=B"))),
        }
    }
    let o = compare::Opts {
        a: first.unwrap(),
        b: second.unwrap(),
        template_a: a.template_a,
        template_b: a.template_b,
        max_distance: a.max_distance,
        judge: a.judge,
        tolerances: a.tolerances,
        selfs: a.selfs,
        only: a.only,
        pairs,
        json: a.json,
    };
    let mut out = String::new();
    let status = compare::run(&o, &mut out);
    print_out(&out);
    match status? {
        0 => Ok(()),
        n => std::process::exit(n),
    }
}

/// A URL's scheme, lowercased: `SCHEME://` and something after it.
fn url_scheme(u: &str) -> Option<String> {
    let (scheme, rest) = u.split_once("://")?;
    let ok = !scheme.is_empty() && scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+.-".contains(c));
    (ok && !rest.is_empty()).then(|| scheme.to_ascii_lowercase())
}

fn capture_cmd(a: CaptureArgs) -> Result<()> {
    if let Some(dir) = &a.convert {
        return capture::convert_again(std::path::Path::new(dir));
    }
    let ranks = a.ranks.unwrap_or(1);
    let mut m = Missing::new();
    let out = m.want(a.out, "-o <DIR>", "the capture directory, new or empty, on a node-local disk", None);
    m.need(!a.root.is_empty() || !a.endpoint.is_empty(), "--root <DIR> | --endpoint <URL>", "at least one: the directories the application's data is under, or the object stores it talks to", None);
    m.need(a.check || !a.command.is_empty(), "<COMMAND>...", "after --: the command to start under the trace", Some("not with --check, which starts nothing"));
    let several = ranks > 1;
    m.need(!several || a.rank.is_some(), "--rank <R>", "this node's index, 0 to N-1", Some("needed with --ranks above 1; aeiou-launch appends it"));
    m.need(!several || a.coordinator.is_some(), "--coordinator <HOST:PORT>", "the coordinator's address: rank 0 listens on it, every rank connects to it", Some("needed with --ranks above 1; aeiou-launch appends it"));
    m.need(!several || a.source.as_deref().is_some_and(|s| s != "auto"), "--source <SOURCE>", "strace on every node: auto may choose differently from node to node", Some("needed with --ranks above 1"));
    m.check()?;
    if ranks < 1 {
        return Err(usage::err(format!("--ranks {ranks}: at least 1")));
    }
    let rank = a.rank.unwrap_or(0);
    if !(0..ranks).contains(&rank) {
        return Err(usage::err(format!("--rank {rank}: 0 to {} with --ranks {ranks}", ranks - 1)));
    }
    if let Some(c) = &a.coordinator {
        if a.ranks.is_none() {
            return Err(usage::err(format!("--coordinator {c}: no --ranks is given, so this node's capture would be the only one; give --ranks <N> and --rank <R> with it (--ranks 1 for one node)")));
        }
        if !c.rsplit_once(':').is_some_and(|(h, p)| !h.is_empty() && p.parse::<u16>().is_ok()) {
            return Err(usage::err(format!("--coordinator {c}: expected HOST:PORT, a port number 0 to 65535")));
        }
    }
    for n in &a.accept {
        if !capture::CHECKS.contains(&n.as_str()) {
            return Err(usage::err(format!("--accept {n}: no such check; one of {}", capture::CHECKS.join(", "))));
        }
    }
    let mut endpoints = Vec::new();
    for u in &a.endpoint {
        match url_scheme(u) {
            Some(s) => endpoints.push((u.clone(), s)),
            None => return Err(usage::err(format!("--endpoint {u}: expected a URL, SCHEME://HOST[/PATH] (s3://BUCKET/PREFIX, http://HOST:PORT)"))),
        }
    }
    let requests_buffer = match &a.requests_buffer {
        Some(b) => aeiou::requests::parse_size(b).map_err(usage::err)?,
        None => aeiou::requests::DEFAULT_BUFFER,
    };
    let requests = a.requests.as_deref().map_or(!endpoints.is_empty(), |r| r == "shim");
    if a.requests_buffer.is_some() && !requests {
        return Err(usage::err("--requests-buffer: the request library's log, and this capture preloads none (give --requests shim, or the store with --endpoint)"));
    }
    let buffer = match &a.buffer {
        Some(_) if a.source.as_deref() == Some("strace") => return Err(usage::err("--buffer: the eBPF source's ring buffer; strace has none (not with --source strace)")),
        Some(b) => aeiou::ebpf::parse_buffer(b).map_err(usage::err)?,
        None => aeiou::ebpf::DEFAULT_BUFFER,
    };
    let fault_gap_ns = match &a.fault_gap {
        Some(_) if a.source.as_deref() == Some("strace") => return Err(usage::err("--fault-gap: the eBPF source's runs of faults; strace traces no faults (not with --source strace)")),
        Some(g) => capture::parse_duration_ns(g).map_err(|e| usage::err(format!("--fault-gap {g}: {e}")))?,
        None => aeiou::ebpf_text::DEFAULT_FAULT_GAP_NS,
    };
    let source = match a.source.as_deref().unwrap_or("auto") {
        "ebpf" => capture::ebpf_source("--source ebpf"),
        "strace" => capture::strace_source("--source strace"),
        _ => match capture::ebpf_source("auto: eBPF can load here") {
            s if s.broken.is_none() => s,
            s => capture::strace_source(&format!("auto: {}", s.broken.unwrap_or_default())),
        },
    };
    let out = capture::expand_out(&out.unwrap(), &aeiou::run::hostname(), std::process::id()).map_err(usage::err)?;
    let out = std::path::Path::new(&out);
    let out = if out.is_absolute() { out.to_path_buf() } else { std::env::current_dir()?.join(out) };
    let o = capture::Opts {
        source,
        roots: a.root,
        endpoints,
        cold: a.cold,
        accept: a.accept,
        check_only: a.check,
        requests,
        requests_buffer,
        buffer,
        fault_gap_ns,
        capture_id: a.capture_id.or_else(|| std::env::var("SLURM_JOB_ID").ok().filter(|v| !v.is_empty())),
        ranks,
        rank,
        coordinator: a.coordinator,
        out,
        command: a.command,
        argv_recorded: a.argv.as_deref() != Some("none"),
    };
    match capture::run(o)? {
        0 => Ok(()),
        n => std::process::exit(n),
    }
}

fn main() {
    let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    let subs = ["metrics", "export", "compare", "digest", "capture"];
    let sub = args.iter().skip(1).find(|a| !a.starts_with('-')).filter(|a| subs.contains(&a.as_str())).cloned();
    let prog = match &sub {
        Some(s) => format!("aeiou-trace {s}"),
        None => "aeiou-trace".into(),
    };
    let usage_text = || {
        let mut cmd = Cli::command();
        match &sub {
            Some(s) => cmd.find_subcommand_mut(s.as_str()).expect("a subcommand of the parser").render_usage().to_string(),
            None => cmd.render_usage().to_string(),
        }
    };
    let usage_exit = |message: &str| -> ! {
        aeiou::eprint_or_drop!("{}", usage::render(&prog, message, &usage_text()));
        std::process::exit(2)
    };
    let cli = match usage::negative_values(Cli::command()).try_get_matches_from(std::env::args_os()).and_then(|m| Cli::from_arg_matches(&m)) {
        Ok(cli) => cli,
        Err(e) => {
            use clap::error::ErrorKind;
            if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
                e.exit();
            }
            aeiou::eprint_or_drop!("{}", usage::reframe(&e.render().to_string(), &prog, &usage_text()));
            std::process::exit(2);
        }
    };
    let result = match cli.cmd {
        None => {
            let mut m = Missing::new();
            m.need(false, "<COMMAND>", "one of metrics, export, compare, digest, capture", None);
            m.check()
        }
        Some(Cmd::Metrics(a)) => metrics(a),
        Some(Cmd::Export(a)) => export_cmd(a),
        Some(Cmd::Compare(a)) => compare_cmd(a),
        Some(Cmd::Digest(a)) => digest_cmd(a),
        Some(Cmd::Capture(a)) => capture_cmd(a),
    };
    if let Err(e) = result {
        if e.downcast_ref::<UsageError>().is_some() {
            usage_exit(&format!("{e:#}"));
        }
        aeiou::eprintln_or_drop!("{prog}: {e:#}");
        std::process::exit(1);
    }
}

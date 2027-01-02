//! `aeiou`: the runner binary. Subcommands: `check` (validate ASTs and print their hashes,
//! as `schema/check.py` does), `dry-run` (the op streams and the fingerprint, no I/O),
//! `datagen` (write the corpus and its manifests), and `run` (execute against a directory
//! through the abstract's I/O APIs, on one host or on several through the TCP coordinator), and
//! `cases` (the use cases it can run, from the catalog's index).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};

use aeiou::backend::{Api, BackendKind, Cache, MmapConsume, MmapMode, S3Api};
use aeiou::coord::{Coordinator, Local, Server, Tcp};
use aeiou::datagen::{self, DatagenOpts, Hosts};
use aeiou::dryrun;
use aeiou::eval::{build_model, Config, ParamSet, Params};
use aeiou::options::{self, Layers};
use aeiou::usage::{self, Missing, UsageError};
use aeiou::payload;
use aeiou::run::{self, Report, RunOpts, UringOpts};

#[derive(Parser)]
#[command(name = "aeiou", version, about = "Author Execute I/O workload runner: author a workload, then execute it", after_help = NEGATION, max_term_width = 120)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// A TOML config file (else $AEIOU_CONFIG, else none; never searched for): one table per
    /// subcommand, keys spelled as the long flags. Under the command line and the environment
    /// (runner/REFERENCE.md §14); every subcommand prints what it resolved and from where.
    #[arg(long, global = true, value_name = "FILE")]
    config: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Validate abstracts and print their canonical hashes and op counts.
    #[command(override_usage = "aeiou check [OPTIONS] <FILES>...")]
    Check {
        /// `.ast.json` files.
        files: Vec<PathBuf>,
    },
    /// Compute every actor's op stream and the workload fingerprint without doing any I/O.
    #[command(after_help = NEGATION, override_usage = "aeiou dry-run [OPTIONS] --replicas <REPLICAS> <ABSTRACT_PATH>")]
    DryRun(DryRunArgs),
    /// Write the datasets an abstract declares under --root, with a manifest per dataset root.
    #[command(override_usage = "aeiou datagen [OPTIONS] --root <DIR> <ABSTRACT_PATH>\n       (--root may also come from $AEIOU_ROOT or `root` in the [datagen] table of the config file)")]
    Datagen(DatagenArgs),
    /// Execute the abstract against --root through the I/O APIs it declares, or --posix and --s3 (several hosts: --ranks R --rank r --coordinator HOST:PORT on each).
    #[command(after_help = NEGATION, override_usage = "aeiou run [OPTIONS] --replicas <REPLICAS> --root <DIR> <ABSTRACT_PATH>\n       (--root may also come from $AEIOU_ROOT or `root` in the [run] table of the config file)")]
    Run(RunCmd),
    /// List the use cases this binary can run, filtered by the catalog's attributes, or show one and the commands that run it.
    #[command(override_usage = "aeiou cases [OPTIONS] [NAME]")]
    Cases(CasesArgs),
}

#[derive(Args)]
struct CasesArgs {
    /// One case by its lock's name (`mechanism/case`, or the case alone when one matches): its records, its attributes, what its lock fixes, and the commands that run it.
    name: Option<String>,
    /// Keep the cases that have a value of an attribute (ATTR=VALUE) or drop them (ATTR!=VALUE); several must all hold. The attributes and their values are below; workloads/CATALOG.md says what each means.
    #[arg(long = "where", value_name = "ATTR=VALUE|ATTR!=VALUE")]
    filters: Vec<String>,
    /// The cases as JSON, each as the catalog's index holds it, with the options and the workloads directory.
    #[arg(long = "[no-]json", alias = "json", overrides_with_all = ["json", "no_json"])]
    json: bool,
    #[arg(long = "no-json", hide = true, overrides_with_all = ["no_json", "json"])]
    no_json: bool,
    /// aeiou's workloads/ directory, whose catalog.json lists the cases [default: bin/../workloads beside the executable].
    #[arg(long, value_name = "DIR")]
    workloads: Option<PathBuf>,
}

/// Every boolean has a negation, shown as `--[no-]x` (runner/REFERENCE.md §14).
const NEGATION: &str = "Every boolean reads --[no-]x: --x turns it on, --no-x turns it off, the last one on the line wins.";

/// What the command line said about a boolean: `--x` (true), `--no-x` (false), or nothing.
fn neg(on: bool, off: bool) -> Option<bool> {
    if on {
        Some(true)
    } else if off {
        Some(false)
    } else {
        None
    }
}

/// Set when standard output's reader has gone (`| head`): the pipe refused a write (EPIPE).
static STDOUT_GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The exit status of a command whose reader went away and nothing else failed: 128 + SIGPIPE,
/// the status the shell shows for a tool the signal stopped (runner/REFERENCE.md §15).
const EXIT_PIPE: i32 = 141;
/// A valid run that did not pass a lock's constraint known after it (`run::DidNotPass`,
/// `DESIGN_REVIEW.md` §3.78 point 9): unused beside 0, 1, 2, 130, 141, 143, and below the 126
/// and up the shell reserves.
const EXIT_DID_NOT_PASS: i32 = 3;

/// Standard output that outlives its reader (runner/REFERENCE.md §15): once the pipe refuses a
/// write (EPIPE), that write and every later one is dropped, so the work goes on to its end, a
/// run's measurement and its report intact, and the command exits quietly with [`EXIT_PIPE`].
/// Every line the subcommands print to stdout goes through it, and a run's also to its text in
/// the run's directory (`--results`, [`tee`]).
struct Out(std::io::Stdout);

fn stdout() -> Out {
    Out(std::io::stdout())
}

/// A run's text kept for its directory: held from the run's first line until the directory is
/// known (rank 0 makes it; another host learns it at `Welcome`), then written to
/// `rank-R.txt` there with every line after.
#[derive(Default)]
struct Tee {
    on: bool,
    held: Vec<u8>,
    file: Option<std::fs::File>,
    /// Where it goes, and why a write of it was refused, the first: the text is not whole.
    path: PathBuf,
    lost: Option<String>,
}

impl Tee {
    fn put(&mut self, buf: &[u8]) {
        if let (None, Some(Err(e))) = (&self.lost, self.file.as_mut().map(|f| f.write_all(buf))) {
            self.lost = Some(format!("{}: {e}: what this host printed from there on may be missing", self.path.display()));
        }
    }
}

/// Why this host's text is not whole, when it is not.
fn tee_lost() -> Option<String> {
    TEE.lock().unwrap_or_else(|p| p.into_inner()).lost.clone()
}

static TEE: std::sync::Mutex<Tee> = std::sync::Mutex::new(Tee { on: false, held: Vec::new(), file: None, path: PathBuf::new(), lost: None });

/// The run's directory, once it is known.
static RUN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Its file system's flush, opened before the run writes there.
static RUN_FLUSH: std::sync::OnceLock<datagen::Flush> = std::sync::OnceLock::new();

/// The state roots this host's check found before it connected (`state::check`), for marking.
static STATE_ROOTS: std::sync::OnceLock<Vec<aeiou::state::Root>> = std::sync::OnceLock::new();

/// Start holding what a run prints, for its directory.
fn tee_hold() {
    TEE.lock().unwrap_or_else(|p| p.into_inner()).on = true;
}

/// The run's directory is `dir` and this host's text goes to `file` in it: what was held, then
/// every later line.
fn tee_to(dir: &Path, file: &str) -> Result<()> {
    let _ = RUN_DIR.set(dir.to_path_buf());
    let _ = RUN_FLUSH.set(datagen::Flush::open(dir).context("--results")?);
    let mut t = TEE.lock().unwrap_or_else(|p| p.into_inner());
    t.path = dir.join(file);
    t.file = Some(std::fs::File::create(&t.path).with_context(|| format!("--results: {}", t.path.display()))?);
    let held = std::mem::take(&mut t.held);
    t.put(&held);
    Ok(())
}

fn tee(buf: &[u8]) {
    let mut t = TEE.lock().unwrap_or_else(|p| p.into_inner());
    if !t.on {
        return;
    }
    match t.file {
        Some(_) => t.put(buf),
        None => t.held.extend_from_slice(buf),
    }
}

impl Out {
    fn gone<T>(r: std::io::Result<T>, dropped: T) -> std::io::Result<T> {
        match r {
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {
                STDOUT_GONE.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(dropped)
            }
            r => r,
        }
    }
}

impl Write for Out {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if STDOUT_GONE.load(std::sync::atomic::Ordering::Relaxed) {
            tee(buf);
            return Ok(buf.len());
        }
        let n = Out::gone(self.0.write(buf), buf.len())?;
        tee(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if STDOUT_GONE.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        Out::gone(self.0.flush(), ())
    }
}

/// The shape and its parameters: what every subcommand that takes an abstract takes.
#[derive(Args)]
struct ShapeArgs {
    /// The abstract (`.ast.json`).
    abstract_path: Option<PathBuf>,
    /// Override a parameter: `--param name=value` (JSON; a bare word is a string).
    #[arg(long = "param", value_name = "NAME=VALUE", help_heading = "Workload")]
    params: Vec<String>,
    /// A parameter file (`.params.json`, schema/README.md §8), applied over the defaults and under --param; repeatable, in order.
    #[arg(long = "params-file", value_name = "FILE", help_heading = "Workload")]
    param_files: Vec<PathBuf>,
    /// A use case by its lock's name (`mechanism/case`, or the case alone when one matches), found under aeiou's workloads/ (DESIGN_REVIEW.md §3.78); in place of ABSTRACT. `aeiou cases` lists them; workloads/CATALOG.md describes them.
    #[arg(long, value_name = "NAME", help_heading = "Workload", conflicts_with_all = ["abstract_path", "case_file"])]
    case: Option<String>,
    /// A use case by its lock's path (`case.lock.json`, aeiou-params lock), no search; in place of ABSTRACT.
    #[arg(long = "case-file", value_name = "PATH", help_heading = "Workload", conflicts_with = "abstract_path")]
    case_file: Option<PathBuf>,
    /// The run of a lock of several runs, by its abstract's name.
    #[arg(long = "case-run", value_name = "NAME", help_heading = "Workload")]
    case_run: Option<String>,
    /// aeiou's workloads/ directory, where a lock's abstract is [default: bin/../workloads beside the executable].
    #[arg(long, value_name = "DIR", help_heading = "Workload")]
    workloads: Option<PathBuf>,
    /// Refuse a lock whose file SHA-256 is not this one, before anything else.
    #[arg(long = "expect-case-sha", value_name = "SHA256", help_heading = "Checks")]
    expect_case_sha: Option<String>,
    /// Refuse a run whose workload id is not this one, before anything else.
    #[arg(long = "expect-workload-id", value_name = "SHA256", help_heading = "Checks")]
    expect_workload_id: Option<String>,
}

/// A use case's lock and the run of it a command executes (contract 0.11).
struct Case {
    lock: aeiou::case::Lock,
    run: aeiou::case::LockRun,
    /// The directory the lock is in, where its `shape.json` and `case.toml` are.
    dir: std::path::PathBuf,
}

/// `--case`/`--case-file`: the lock and its run, the abstract's path put where ABSTRACT goes
/// (the lock's path below aeiou's workloads/), and the checks that need nothing but the file.
fn resolve_case(shape: &mut ShapeArgs) -> Result<Option<Case>> {
    let path = match (&shape.case, &shape.case_file) {
        (None, None) => {
            let stray: Vec<&str> = [
                ("--case-run", shape.case_run.is_some()),
                ("--workloads", shape.workloads.is_some()),
                ("--expect-case-sha", shape.expect_case_sha.is_some()),
                ("--expect-workload-id", shape.expect_workload_id.is_some()),
            ]
            .into_iter()
            .filter_map(|(n, g)| g.then_some(n))
            .collect();
            if !stray.is_empty() {
                aeiou::usage!("{}: options of a use case's lock, and no --case or --case-file names one", stray.join(", "));
            }
            return Ok(None);
        }
        (Some(name), _) => aeiou::case::find(&aeiou::case::workloads_dir(shape.workloads.as_deref())?, name)?,
        (None, Some(p)) => p.clone(),
    };
    for (flag, h) in [("--expect-case-sha", &shape.expect_case_sha), ("--expect-workload-id", &shape.expect_workload_id)] {
        if let Some(x) = h.as_deref().filter(|x| x.len() != 64 || !x.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))) {
            aeiou::usage!("{flag} {x}: not a SHA-256 (64 lowercase hex digits, as the header prints it)");
        }
    }
    let lock = aeiou::case::Lock::load(&path)?;
    if let Some(want) = &shape.expect_case_sha {
        if *want != lock.sha256 {
            bail!("lock {} ({}): its file SHA-256 is {}, not the expected {want}", lock.name, path.display(), lock.sha256);
        }
    }
    let run = lock.run(shape.case_run.as_deref())?.clone();
    let workloads = aeiou::case::workloads_dir(shape.workloads.as_deref())?;
    shape.abstract_path = Some(workloads.join(&run.abstract_rel));
    let dir = path.parent().map_or_else(|| std::path::PathBuf::from("."), |d| d.to_path_buf());
    Ok(Some(Case { lock, run, dir }))
}

/// An identity option of a lock's run (§3.78 point 3): the value a run gives (`given`), else
/// the lock's, else `default` (`None`: the abstract's declaration, for `posix`, `cache`, `s3`);
/// a given value is refused where the lock's entry is locked, or it has none and the rules froze
/// every identity option, and it differs from the value locked (the lock's, else the default).
fn case_option<T>(case: Option<&Case>, name: &str, given: Option<T>, default: Option<T>) -> Result<Option<T>>
where
    T: serde::de::DeserializeOwned + PartialEq + std::fmt::Display + Clone,
{
    if let Some(g) = &given {
        case_holds(case, name, g, default.clone(), "")?;
    }
    case_value(case, name, given, default)
}

/// `case_option` of an option a lower layer may give, its judgement left to `case_holds`: what this
/// run passes over is no value of its own to refuse (RC5 review).
fn case_value<T: serde::de::DeserializeOwned>(case: Option<&Case>, name: &str, given: Option<T>, default: Option<T>) -> Result<Option<T>> {
    let locks = match case.and_then(|c| Some((c, c.run.run.get(name)?.1.clone()?))) {
        Some((c, v)) => Some(serde_json::from_value::<T>(v).with_context(|| format!("lock {}: run.{name}", c.lock.name))?),
        None => None,
    };
    Ok(given.or(locks).or(default))
}

/// The refusal of a value given where the lock holds another; `from` names the layer it is of.
fn case_holds<T>(case: Option<&Case>, name: &str, given: &T, default: Option<T>, from: &str) -> Result<()>
where
    T: serde::de::DeserializeOwned + PartialEq + std::fmt::Display,
{
    let Some(c) = case else { return Ok(()) };
    let state = c.run.run.get(name).map(|(state, _)| *state);
    // the rules freeze an option the lock does not name; one it names has its own state, and one it
    // leaves `required` is the submission's (RC4: it was locked at the default)
    let locked = state.map_or(c.lock.identity_frozen, |s| s == aeiou::eval::State::Locked);
    if let (true, Some(w)) = (locked, case_value(case, name, None, default)?) {
        if *given != w {
            let flag = name.replace('_', "-");
            aeiou::usage!("--{flag} {given}: the lock {} locks {name} at {w}{}{from}", c.lock.name, if state.is_none() { " (its rules freeze every identity option at its default)" } else { "" });
        }
    }
    Ok(())
}

/// An identity option the lock leaves to the submission (`{"required": true}`) and no layer
/// gives: it joins the list of what is missing, as a required parameter is refused (RC2 review,
/// C3: it took the default in silence).
fn case_requires(miss: &mut Missing, case: Option<&Case>, name: &str, given: bool) {
    let Some(c) = case else { return };
    if matches!(c.run.run.get(name), Some((aeiou::eval::State::Required, _))) {
        let flag = name.replace('_', "-");
        miss.need(given, &format!("--{flag} <{}>", name.to_ascii_uppercase()), &format!("an identity option the lock {} requires of the submission", c.lock.name), None);
    }
}

/// The entries of the identity options whose value is the lock's, no layer giving one: the
/// block and the report say `case NAME` of them (RC2 review, C14: `cli`, or `default`).
fn case_sources(l: &mut Layers, case: Option<&Case>, values: &[(&str, &dyn aeiou::options::Show)]) {
    let Some(c) = case else { return };
    for (name, value) in values {
        if matches!(c.run.run.get(*name), Some((_, Some(_)))) {
            l.from_case(&name.replace('_', "-"), *value, &c.lock.name);
        }
    }
}

/// The values an identity option's flag refuses, for `run` (the flag's, or the lock's) and for
/// a `dry-run`, which has the lock's alone (RC2 review, C2).
fn check_identity(write_compress: u64, time_scale: f64, stale_window: f64, l: &Layers) -> Result<()> {
    if write_compress == 0 {
        aeiou::usage!("--write-compress 0: the compression ratio is at least 1{}", l.from(&["write-compress"]));
    }
    if write_compress > aeiou::payload::MAX_COMPRESS {
        aeiou::usage!("--write-compress {write_compress}: the compression ratio is at most {} (one random byte in each 4 KiB piece){}", aeiou::payload::MAX_COMPRESS, l.from(&["write-compress"]));
    }
    if !(time_scale >= 0.0 && time_scale.is_finite()) {
        aeiou::usage!("--time-scale {time_scale}: a factor of 0 or more{}", l.from(&["time-scale"]));
    }
    if !(stale_window >= 0.0 && stale_window.is_finite()) {
        aeiou::usage!("--stale-window {stale_window}: a number of seconds, 0 or more{}", l.from(&["stale-window"]));
    }
    Ok(())
}

/// The identity options in effect.
struct Identity {
    seed: u64,
    backend: BackendKind,
    s3: S3Api,
    write_compress: u64,
    time_scale: f64,
    rank_rotate: i64,
    stale_window: f64,
}

impl Identity {
    /// The `options` of the workload id. One author for `run` and `dry-run`, whose ids of one
    /// workload are one (RC2 review, C2: a lock's `"time_scale": 1` was the integer in a dry
    /// run's id and 1.0 in the run's).
    /// One the lock requires is the submission's, as a required parameter is, and not in the id.
    fn json(&self, ast: &aeiou::ast::Ast, used: aeiou::validate::Protocols, run: &aeiou::case::LockRun) -> serde_json::Value {
        let mut options = serde_json::json!({
            "seed": self.seed,
            "posix": used.posix.then(|| self.backend.api.name()),
            "cache": used.posix.then(|| self.backend.cache.name()),
            "s3": used.s3.then(|| self.s3.name()),
            "time_scale": self.time_scale,
            "rank_rotate": self.rank_rotate,
            "write_compress": self.write_compress,
        });
        // the stale window only where there are answers to judge, so no other workload id moves
        if ast.has_run_order() {
            options["stale_window"] = serde_json::json!(self.stale_window);
        }
        for (name, (state, _)) in &run.run {
            if *state == aeiou::eval::State::Required && options.get(name).is_some_and(|v| !v.is_null()) {
                options[name.as_str()] = serde_json::json!({"required": true});
            }
        }
        options
    }
}

/// What the header and the report say of a use case's run (§3.78 point 12): the lock with its
/// file hash, the workload id, and every parameter's value with its state and source.
struct CaseView {
    lines: Vec<String>,
    json: serde_json::Value,
    id: String,
}

fn case_view(c: &Case, ast: &aeiou::ast::Ast, cfg: &Config, values: &serde_json::Value, options: serde_json::Value) -> CaseView {
    // what the command line gives over the lock: the files after it, then --param
    let mut given: std::collections::BTreeMap<String, String> = Default::default();
    for set in cfg.sets.iter().skip(1) {
        for k in set.states.keys() {
            given.insert(k.clone(), set.path.clone());
        }
    }
    for (k, _) in &cfg.overrides {
        given.insert(k.clone(), "--param".into());
    }
    let vals: std::collections::BTreeMap<String, serde_json::Value> = values.as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    let id = aeiou::case::workload_id(&c.lock, &c.run, ast, &vals, &given.keys().cloned().collect(), &options);
    let mut lines = vec![
        format!("case {}  run {}  lock {} sha256 {}", c.lock.name, c.run.name, c.lock.path, c.lock.sha256),
        format!("workload id {id}"),
    ];
    let mut params = serde_json::Map::new();
    for (name, p) in &ast.params {
        let (state, source) = match (given.get(name), c.run.params.get(name)) {
            (Some(by), _) => ("given".to_string(), by.clone()),
            (None, Some((st, _))) => (st.name().to_string(), c.run.sources.get(name).cloned().unwrap_or_default()),
            (None, None) => ((if p.required() { "required" } else { "default" }).to_string(), "abstract".into()),
        };
        let v = vals.get(name).cloned().unwrap_or(serde_json::Value::Null);
        let shown = match (&p.source, given.contains_key(name)) {
            (Some(src), false) => format!("{v} (st_blksize of `{}`)", src.of),
            _ => {
                let t = v.to_string();
                if t.chars().count() > 72 { format!("{}…", t.chars().take(72).collect::<String>()) } else { t }
            }
        };
        lines.push(format!("  {name} = {shown}  {state}  {source}"));
        params.insert(name.clone(), serde_json::json!({"value": v, "state": state, "source": source}));
    }
    let json = serde_json::json!({
        "name": c.lock.name,
        "file": c.lock.path,
        "file_sha256": c.lock.sha256,
        "run": c.run.name,
        "workload_id": id,
        "params": params,
        "options": options,
        "lock": c.lock.doc,
    });
    CaseView { lines, json, id }
}

/// The facts known at resolve a lock's constraints read; the projection, which walks every
/// file's size, only when one reads `fact.dataset_bytes` or `fact.min_samples_per_replica`.
fn resolve_facts_of(c: &Case, model: &aeiou::eval::Model<'_>) -> Result<std::collections::BTreeMap<String, aeiou::case::Num>> {
    let needs = c.lock.constraints.iter().any(|k| k.names.iter().any(|n| matches!(n.as_str(), "fact.dataset_bytes" | "fact.min_samples_per_replica")));
    let projections = if needs { aeiou::project::project_all(model, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))? } else { &[] };
    let mut f = aeiou::case::resolve_facts(model.ast, projections, model.params.scale);
    if !needs {
        f.retain(|k, _| k == "fact.gpus" || k == "fact.replicas");
    }
    f.extend(aeiou::case::param_facts(model.params));
    Ok(f)
}

/// A lock's constraints known at `when`, judged and printed, their verdicts added to the
/// report; at resolve, the ones judged later are listed with their time. A failure at resolve
/// or the gate is an invalid run, refused before any I/O; after the run, a run that did not
/// pass (exit 3).
fn judge_case(c: &Case, when: aeiou::case::When, known: &std::collections::BTreeMap<String, aeiou::case::Num>, absent: &std::collections::BTreeMap<String, &'static str>, out: &mut dyn Write, doc: &mut aeiou::report::Doc) -> Result<()> {
    use aeiou::case::When;
    if c.lock.constraints.is_empty() {
        return Ok(());
    }
    if when == When::Resolve {
        for k in &c.lock.constraints {
            let w = k.when()?;
            if w != When::Resolve {
                writeln!(out, "constraint checked at {}: {}", w.name(), k.text)?;
            }
        }
    }
    let verdicts = aeiou::case::judge(&c.lock, when, &|n| known.get(n).copied(), absent)?;
    if verdicts.is_empty() {
        return Ok(());
    }
    for v in &verdicts {
        writeln!(out, "constraint at {}: {}", when.name(), v.line())?;
    }
    let list = doc.header.entry("constraints").or_insert_with(|| serde_json::json!([]));
    if let Some(a) = list.as_array_mut() {
        a.extend(verdicts.iter().map(|v| v.json()));
    }
    let failed: Vec<String> = verdicts.iter().filter(|v| !v.passed).map(|v| v.text.clone()).collect();
    if failed.is_empty() {
        return Ok(());
    }
    // a constraint marked `invalid` (P7 (b): the host's lateness budget) makes the run invalid
    // after it too, not a valid run that did not pass
    let invalid: Vec<String> = verdicts.iter().filter(|v| !v.passed && v.invalid).map(|v| v.text.clone()).collect();
    if when == When::After && !invalid.is_empty() {
        bail!("lock {}: constraint(s) not met after the run that make it invalid: {}", c.lock.name, invalid.join("; "));
    }
    if when == When::After {
        return Err(run::DidNotPass(failed.join("; ")).into());
    }
    bail!("lock {}: constraint(s) not met at {}, an invalid run, refused before any I/O: {}", c.lock.name, when.name(), failed.join("; "))
}

/// The parameters whose value in this run is not the lock's own: replaced on the command line, or
/// left to the submission. One the storage reports is the same rule in both.
fn not_the_locks(c: &Case, loaded: &aeiou::Loaded, cfg: &Config) -> Result<Vec<String>> {
    let own = Config { sets: vec![c.run.param_set(&c.lock)], overrides: Vec::new(), ..cfg.clone() };
    let (own, here) = (payload::param_values(&loaded.doc, &own)?, payload::param_values(&loaded.doc, cfg)?);
    Ok(here.iter().filter(|(k, v)| own.get(*k).is_none_or(|w| aeiou::canon::canonical(v) != aeiou::canon::canonical(w))).map(|(k, _)| k.clone()).collect())
}

/// A refused `--endpoint`, with the layer that gave it where the command line did not.
fn placed_by(e: anyhow::Error, layers: &Layers) -> anyhow::Error {
    match layers.from(&["endpoint"]) {
        from if from.is_empty() => e,
        from => usage::err(format!("{e:#}{from}")),
    }
}

/// A fingerprint given to be checked: all of its digits, since one cut short in a paste would be
/// refused only after the whole run.
fn hash_of(flag: &str, h: &str) -> Result<u64> {
    let d = h.strip_prefix("0x").unwrap_or(h);
    match u64::from_str_radix(d, 16) {
        Ok(v) if d.len() == 16 && !d.starts_with('+') => Ok(v),
        _ => Err(usage::err(format!("{flag} {h}: not one (16 hex digits, as the dry run prints it)"))),
    }
}

/// `--expect-workload-id`: refused before anything is done.
fn expect_id(shape: &ShapeArgs, view: &CaseView) -> Result<()> {
    if let Some(want) = &shape.expect_workload_id {
        if *want != view.id {
            bail!("workload id {} does not match the expected {want}", view.id);
        }
    }
    Ok(())
}

/// The lock's run as the bottom layer of the parameters, its abstract checked against the
/// hash the lock pins (§3.78 point 12).
fn case_layer(case: &Case, cfg: &mut Config, loaded: &aeiou::Loaded) -> Result<()> {
    if loaded.sha256 != case.run.ast_sha256 {
        bail!(
            "lock {}: run `{}` pins {} at {}…, and the file there is {}…: the abstract changed since the lock was made (aeiou-params lock remakes it; aeiou-build does for a committed case)",
            case.lock.name,
            case.run.name,
            case.run.abstract_rel,
            &case.run.ast_sha256[..16],
            &loaded.sha256[..16]
        );
    }
    cfg.sets.insert(0, case.run.param_set(&case.lock));
    Ok(())
}

/// A `--coordinator` that cannot be an address, a usage error before anything is done: a host
/// (a name, an IPv4 address, or an IPv6 one in brackets), a colon, and a port number.
fn check_coordinator(given: &mut Option<String>, l: &mut Layers) -> Result<()> {
    let Some(addr) = given.clone() else { return Ok(()) };
    // an address and no --ranks from any layer: each of N hosts would do the whole of it alone, and
    // succeed (RC5 review). aeiou-launch gives both, --ranks 1 for one host too.
    if !l.given("ranks") {
        let why = "no --ranks is given, so this host is the only one";
        if !l.of_config("coordinator") {
            aeiou::usage!("--coordinator {addr}: {why} and would do the whole of it alone; give --ranks <N> and --rank <R> with it (--ranks 1 for one host){}", l.from(&["coordinator"]));
        }
        l.pass_over("coordinator", why);
        *given = None;
        return Ok(());
    }
    match addr.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && port.parse::<u16>().is_ok() => Ok(()),
        _ => aeiou::usage!("--coordinator {addr}: expected HOST:PORT, a port number 0 to 65535{}", l.from(&["coordinator"])),
    }
}

/// The shape, its parameters, and the run's identity: `run` and `dry-run`.
#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    shape: ShapeArgs,
    /// Required: the replicas, data-parallel replicas of a training job or engines of an
    /// inference service (the instances of every actor template whose count is not its own,
    /// global ids 0..R); the GPUs are R × tp × pp, the case's (contract 0.32, brief item 85).
    #[arg(long, help_heading = "Workload")]
    replicas: Option<i64>,
    /// The run seed [default: 0, or the lock's]. The dataset seed is separate and lives in the abstract.
    #[arg(long, help_heading = "Workload")]
    seed: Option<u64>,
}

#[derive(Args)]
struct DatagenArgs {
    #[command(flatten)]
    shape: ShapeArgs,
    /// The replicas, for dataset definitions that read `replicas` or `gpus` [default: 1].
    #[arg(long, help_heading = "Workload")]
    replicas: Option<i64>,
    /// The run seed of the runs the state is for (a namespace declared `state`: the files its
    /// history leaves are the seed's, and a run at another seed is refused) [default: 0, or the
    /// lock's]. The dataset seed is separate and lives in the abstract.
    #[arg(long, help_heading = "Workload")]
    seed: Option<u64>,
    /// Required: directory the abstract's paths are relative to. From the command line, else
    /// $AEIOU_ROOT, else `root` in the [datagen] table of the config file.
    #[arg(long, value_name = "DIR", help_heading = "Writer")]
    root: Option<PathBuf>,
    /// Place a dataset or namespace somewhere other than under --root: NAME=DIR puts the root
    /// directory of the abstract's dataset or namespace NAME at DIR, and NAME=s3://BUCKET[/PREFIX]
    /// puts a name declared `protocol: s3` at that prefix of a bucket, the store named by the
    /// AWS_* environment (a build with the object engine; every object name needs one). Repeatable;
    /// names sharing a root share its place. From the command line, else $AEIOU_ENDPOINT
    /// (whitespace-separated), else `endpoint` in the config file (an array).
    #[arg(long = "endpoint", value_name = "NAME=DIR|URI", help_heading = "Writer")]
    endpoints: Vec<String>,
    /// Writer threads: files, or 64 MiB pieces of an array file, written at once (default: all
    /// cores).
    #[arg(long, value_name = "N", help_heading = "Writer")]
    writers: Option<usize>,
    /// Worker threads of the object engine's runtime, which drive its connections (the
    /// requests are made on the writers' threads). Default 2.
    #[arg(long, value_name = "N", help_heading = "Writer")]
    object_threads: Option<usize>,
    /// Dedupe ratio: files share their content `dedupe` by `dedupe`, at the same offsets (files of
    /// one sample in sets of near sizes), so 4 KiB blocks repeat near `dedupe` times; an array file
    /// repeats 1 MiB blocks, and reaches less where records leave gaps in their slots. At most 65536 [default: 1].
    #[arg(long, help_heading = "Writer")]
    dedupe: Option<u64>,
    /// Compression ratio: in every 4 KiB, the first ⌈4096/C⌉ bytes are random and the rest 0x5A [default: 1].
    #[arg(long, help_heading = "Writer")]
    compress: Option<u64>,
    /// Only these datasets (default: all).
    #[arg(long = "dataset", value_name = "NAME", help_heading = "Writer")]
    datasets: Vec<String>,
    /// Seconds between progress notes: each rank flushes what it has written and reports it,
    /// and rank 0 rewrites each manifest with what is not yet written and prints a line. Default 30.
    #[arg(long, allow_negative_numbers = true, value_name = "SECS", help_heading = "Writer")]
    progress_secs: Option<f64>,
    /// This host's index among --ranks hosts. Default 0.
    #[arg(long, value_name = "R", help_heading = "Several hosts")]
    rank: Option<i64>,
    /// Hosts the datagen is spread over: each claims runs of every dataset's ids from rank 0, and each `array` file is written by one of them. Default 1.
    #[arg(long, value_name = "N", help_heading = "Several hosts")]
    ranks: Option<i64>,
    /// With --ranks above 1: the coordinator's address. Rank 0 listens on it (in-process); every rank connects to it.
    #[arg(long, value_name = "HOST:PORT", help_heading = "Several hosts")]
    coordinator: Option<String>,
    /// Finish the dataset whose root this is (a directory, or s3://BUCKET[/PREFIX]) from its
    /// manifest, in place of an abstract: every file the manifest lists as unfinished is written
    /// again, whole (an object already in the bucket is whole and is kept). The dataset, the
    /// payload, and the format come from the manifest, so no abstract, --root, --endpoint,
    /// parameter, --replicas, --seed, --dedupe, --compress, or --dataset; any host count.
    #[arg(long, value_name = "ROOT", help_heading = "Resume")]
    resume: Option<String>,
    /// Grow the complete dataset at ROOT to a count of N (samples, or files where a file is a
    /// sample), larger than its own: the files past the old count are written, and the old last
    /// file again when it was short. Everything else comes from the manifest, as for --resume;
    /// the dataset id changes with the count. An interrupted grow is finished by --resume ROOT.
    #[arg(long, num_args = 2, value_names = ["N", "ROOT"], help_heading = "Resume")]
    grow: Option<Vec<String>>,
    /// Shrink the complete dataset at ROOT to a count of N, smaller than its own and above 0: the
    /// files past it are removed, with the directories that leaves empty, and the new last file
    /// written again when it is short. As --grow otherwise.
    #[arg(long, num_args = 2, value_names = ["N", "ROOT"], help_heading = "Resume")]
    shrink: Option<Vec<String>>,
    /// Keep what an interrupted datagen, grow, or shrink of the dataset at ROOT reached,
    /// claiming nothing new: the runs it had handed out are finished (a shrink's removals
    /// among them, never more), what it may have written past them is removed, and the
    /// manifest is `complete` at that count, whole files (a directory boundary), with that
    /// count's id. As --resume otherwise; refused, as --resume is, while the manifest is less
    /// than two progress windows old, unless its datagen recorded that it stopped.
    #[arg(long, value_name = "ROOT", help_heading = "Resume")]
    settle: Option<String>,
    /// Write even when the bytes to write exceed the free space statvfs reports at a directory
    /// root (for a system that stores less than it is sent, by deduplicating or compressing).
    #[arg(long = "[no-]ignore-space", alias = "ignore-space", overrides_with_all = ["ignore_space", "no_ignore_space"], help_heading = "Checks")]
    ignore_space: bool,
    #[arg(long = "no-ignore-space", hide = true, overrides_with_all = ["no_ignore_space", "ignore_space"])]
    no_ignore_space: bool,
}

#[derive(Args)]
struct RunCmd {
    #[command(flatten)]
    run: RunArgs,
    /// The API the POSIX names' ops are issued through: `sync` (POSIX calls on one thread per
    /// actor), `io_uring` (an event loop per thread multiplexing the actors over one ring),
    /// `posix-aio` (glibc aio_read/aio_write on one thread per actor), `libaio` (the kernel AIO
    /// calls on the event loop; asynchronous only with --cache direct), `mmap` (reads are page
    /// faults on a mapping of the file). Default: the API the abstract declares (`sync` when it
    /// declares none). Any other is a different workload on the storage, and the run says so.
    /// Refused when no dataset or namespace is `protocol: posix`.
    #[arg(long = "posix", value_name = "API", help_heading = "Backend")]
    posix: Option<String>,
    /// The POSIX names' cache mode: `per-open` (each open's own flags decide whether it
    /// bypasses the page cache) or `direct` (O_DIRECT on every regular-file open; not with
    /// `mmap`). Default: the abstract's (`per-open` when it declares none). Any other is a
    /// different workload on the storage, and the run says so. Refused when no dataset or
    /// namespace is `protocol: posix`.
    #[arg(long, value_name = "MODE", help_heading = "Backend")]
    cache: Option<String>,
    /// How the application's S3 client uses the store for the `protocol: s3` names: `blocking`
    /// (a thread per actor, waiting on each request) or `async` (event loops, many actors'
    /// requests in flight per thread). Either way the requests are made by object_store on the
    /// engine's runtime threads (--object-threads). Default: the abstract's (`blocking` when it
    /// declares none). Any other is a different workload on the storage, and the run says so.
    /// With POSIX names too, both APIs are event-driven or neither. Refused when no dataset or
    /// namespace is `protocol: s3`.
    #[arg(long = "s3", value_name = "API", help_heading = "Backend")]
    s3: Option<String>,
    /// Required: directory the abstract's paths are relative to (datasets and namespaces live
    /// under it). From the command line, else $AEIOU_ROOT, else `root` in the [run] table of
    /// the config file.
    #[arg(long, value_name = "DIR", help_heading = "Backend")]
    root: Option<PathBuf>,
    /// Place a dataset or namespace somewhere other than under --root: NAME=DIR puts the root
    /// directory of the abstract's dataset or namespace NAME at DIR, and NAME=s3://BUCKET[/PREFIX]
    /// puts a name declared `protocol: s3` at that prefix of a bucket, the store named by the
    /// AWS_* environment (a build with the object engine; every object name needs one). Repeatable;
    /// names sharing a root share its place. From the command line, else $AEIOU_ENDPOINT
    /// (whitespace-separated), else `endpoint` in the config file (an array).
    #[arg(long = "endpoint", value_name = "NAME=DIR|URI", help_heading = "Backend")]
    endpoints: Vec<String>,
    /// Event-loop threads for --posix io_uring and libaio and --s3 async (default: one per core,
    /// at most one per actor instance). The other APIs run one thread per actor and refuse it.
    #[arg(long, help_heading = "Backend")]
    threads: Option<usize>,
    /// Per-thread read and write buffer ring, MiB. Default 8.
    #[arg(long, value_name = "MIB", help_heading = "Backend")]
    buffer_mib: Option<usize>,
    /// Compression ratio of the bytes written to namespaces. Default 1.
    #[arg(long, value_name = "C", help_heading = "Backend")]
    write_compress: Option<u64>,
    /// Multiply every `compute` sleep (0 runs the I/O back to back). Default 1.
    #[arg(long, allow_negative_numbers = true, value_name = "X", help_heading = "Backend")]
    time_scale: Option<f64>,
    /// Cap each loop's bounded io-wq workers (IORING_REGISTER_IOWQ_MAX_WORKERS); the
    /// report shows the kernel's default either way.
    #[arg(long, value_name = "N", help_heading = "io_uring")]
    iowq_max_workers: Option<u32>,
    /// A kernel submission thread per loop (IORING_SETUP_SQPOLL) that sleeps after
    /// this many idle milliseconds.
    #[arg(long, value_name = "IDLE_MS", help_heading = "io_uring")]
    sqpoll: Option<u32>,
    /// One submission thread, and one io-wq, shared by every loop
    /// (IORING_SETUP_ATTACH_WQ) instead of one per loop; needs --sqpoll.
    #[arg(long = "[no-]sqpoll-shared", alias = "sqpoll-shared", overrides_with_all = ["sqpoll_shared", "no_sqpoll_shared"], help_heading = "io_uring")]
    sqpoll_shared: bool,
    #[arg(long = "no-sqpoll-shared", hide = true, overrides_with_all = ["no_sqpoll_shared", "sqpoll_shared"])]
    no_sqpoll_shared: bool,
    /// IORING_SETUP_SINGLE_ISSUER with IORING_SETUP_DEFER_TASKRUN (not with --sqpoll).
    #[arg(long = "[no-]defer-taskrun", alias = "defer-taskrun", overrides_with_all = ["defer_taskrun", "no_defer_taskrun"], help_heading = "io_uring")]
    defer_taskrun: bool,
    #[arg(long = "no-defer-taskrun", hide = true, overrides_with_all = ["no_defer_taskrun", "defer_taskrun"])]
    no_defer_taskrun: bool,
    /// IORING_SETUP_COOP_TASKRUN.
    #[arg(long = "[no-]coop-taskrun", alias = "coop-taskrun", overrides_with_all = ["coop_taskrun", "no_coop_taskrun"], help_heading = "io_uring")]
    coop_taskrun: bool,
    #[arg(long = "no-coop-taskrun", hide = true, overrides_with_all = ["no_coop_taskrun", "coop_taskrun"])]
    no_coop_taskrun: bool,
    /// Requests each loop's AIO context holds (io_setup's nr_events; the host's total is
    /// bounded by fs.aio-max-nr). Default 256.
    #[arg(long, value_name = "N", help_heading = "libaio")]
    aio_depth: Option<u32>,
    /// The prefetch before a read's range is consumed: `fault` (none: the touch faults
    /// the pages in), `populate` (MADV_POPULATE_READ over the range), `willneed` (MADV_WILLNEED).
    /// Default fault.
    #[arg(long, value_name = "MODE", help_heading = "mmap")]
    mmap_mode: Option<String>,
    /// How a read's range is consumed: `touch` (one byte of every page is read, so each
    /// page is resident and mapped; nothing under `populate`, which has done that) or `copy`
    /// (the range is copied into the actor's buffer). Default touch.
    #[arg(long, value_name = "HOW", help_heading = "mmap")]
    mmap_consume: Option<String>,
    /// Worker threads of the object engine's runtime, which drive its connections; each actor
    /// makes its requests on its own thread, one at a time. Only with a name placed in an object
    /// store. Default 2.
    #[arg(long, value_name = "N", help_heading = "Object engine")]
    object_threads: Option<usize>,
    /// Part size of the run's uploads to an object store, MiB (5 to 5120): an object written
    /// through one handle goes out in parts of this size as it is written, and as one PUT at
    /// its close when it fits in one. Only with a name placed in an object store. Default 8.
    #[arg(long, value_name = "MIB", help_heading = "Object engine")]
    object_part_mib: Option<u64>,
    /// This host's index among --ranks hosts. Default 0.
    #[arg(long, value_name = "R", help_heading = "Several hosts")]
    rank: Option<i64>,
    /// Hosts the run is spread over; each runs the GPU id range of its --rank. Default 1.
    #[arg(long, value_name = "N", help_heading = "Several hosts")]
    ranks: Option<i64>,
    /// With --ranks above 1: the coordinator's address. Rank 0 listens on it (in-process); every rank connects to it.
    #[arg(long, value_name = "HOST:PORT", help_heading = "Several hosts")]
    coordinator: Option<String>,
    /// Run the GPU range of rank (rank + k) mod ranks, so each host reads what another wrote. Default 0.
    #[arg(long, value_name = "K", help_heading = "Several hosts")]
    rank_rotate: Option<i64>,
    /// Run a dataset whose count is below its corpus's as the corpus's first ids: the count is
    /// rounded up to whole directories (whole files when the dataset has none), which are a fresh
    /// corpus of that count, so the run is that corpus's workload and fingerprint. Only for a
    /// consumed dataset whose count is a parameter; the count comes from --param as always.
    #[arg(long = "[no-]subset", alias = "subset", overrides_with_all = ["subset", "no_subset"], help_heading = "Workload")]
    subset: bool,
    #[arg(long = "no-subset", hide = true, overrides_with_all = ["no_subset", "subset"])]
    no_subset: bool,
    /// Fail unless the run's fingerprint is this (hex, from `aeiou dry-run`).
    #[arg(long, value_name = "HEX", help_heading = "Checks")]
    expect_fingerprint: Option<String>,
    /// Fail unless the demand the run's timelines state is this (hex, the `demand` line of
    /// `aeiou dry-run`): what a run of a timeline of `order: run` is held to, its
    /// operations following the storage under test.
    #[arg(long, value_name = "HEX", help_heading = "Checks")]
    expect_demand: Option<String>,
    /// Fail unless every dataset id is among these.
    #[arg(long = "expect-dataset-id", value_name = "SHA256", help_heading = "Checks")]
    expect_dataset_ids: Vec<String>,
    /// Fail if an input namespace was finished more than this many seconds ago.
    #[arg(long, allow_negative_numbers = true, value_name = "SECS", help_heading = "Checks")]
    max_gap: Option<f64>,
    /// Fail if this host would read input objects it wrote itself, or if pages of a dataset, an
    /// input namespace, a state, or the files a trace reads are in its page cache at the start
    /// (mincore over 256 sampled files of each).
    #[arg(long = "[no-]require-cold", alias = "require-cold", overrides_with_all = ["require_cold", "no_require_cold"], help_heading = "Checks")]
    require_cold: bool,
    #[arg(long = "no-require-cold", hide = true, overrides_with_all = ["no_require_cold", "require_cold"])]
    no_require_cold: bool,
    /// On every host, before the start gate: sync, then drop the page cache, dentries, and
    /// inodes (3 into /proc/sys/vm/drop_caches), then sample the residency of what the run reads. On by
    /// default (a run starts with every client cold); needs root, and the run refuses when it
    /// fails; turned off on a host without root, a run that started warm.
    #[arg(long = "[no-]drop-caches", alias = "drop-caches", overrides_with_all = ["drop_caches", "no_drop_caches"], help_heading = "Checks")]
    drop_caches: bool,
    #[arg(long = "no-drop-caches", hide = true, overrides_with_all = ["no_drop_caches", "drop_caches"])]
    no_drop_caches: bool,
    /// Empty the namespace roots of what earlier runs wrote before starting, instead of refusing.
    /// Never deletes a dataset or a state, or files where no run has written.
    #[arg(long = "[no-]clean-namespaces", alias = "clean-namespaces", overrides_with_all = ["clean_namespaces", "no_clean_namespaces"], help_heading = "Checks")]
    clean_namespaces: bool,
    #[arg(long = "no-clean-namespaces", hide = true, overrides_with_all = ["no_clean_namespaces", "clean_namespaces"])]
    no_clean_namespaces: bool,
    /// Start even when the estimated open files, threads, mappings, or threads' buffers exceed
    /// this host's limits (RLIMIT_NOFILE, RLIMIT_NPROC, kernel.threads-max, vm.max_map_count,
    /// the memory available).
    #[arg(long = "[no-]ignore-limits", alias = "ignore-limits", overrides_with_all = ["ignore_limits", "no_ignore_limits"], help_heading = "Checks")]
    ignore_limits: bool,
    #[arg(long = "no-ignore-limits", hide = true, overrides_with_all = ["no_ignore_limits", "ignore_limits"])]
    no_ignore_limits: bool,
    /// Start even when the bytes the run is to write exceed the free space statvfs reports where
    /// it writes them (for a system that stores less than it is sent, by deduplicating or
    /// compressing). Every host adds up its share before the start gate; the `space:` lines say
    /// how the number was made.
    #[arg(long = "[no-]ignore-space", alias = "ignore-space", overrides_with_all = ["ignore_space", "no_ignore_space"], help_heading = "Checks")]
    ignore_space: bool,
    #[arg(long = "no-ignore-space", hide = true, overrides_with_all = ["no_ignore_space", "ignore_space"])]
    no_ignore_space: bool,
    /// What a timeline's run does at a certain failure (a would-be drop, the lag ceiling crossed,
    /// or a case's window constraint already lost): stop there, what is in flight completing, or
    /// continue to the end. Default stop.
    #[arg(long, value_name = "stop|continue", help_heading = "Timeline")]
    on_certain_failure: Option<String>,
    /// A timeline lane's lag, in seconds, past which the run has certainly failed: for a tuning
    /// run, which stops there and says when and how much (see --on-certain-failure).
    #[arg(long, value_name = "SECS", help_heading = "Timeline")]
    lag_ceiling: Option<f64>,
    /// The gate after a run whose timeline follows the run: an answer the storage gave that is
    /// stale by up to SECS seconds (a client's cached attributes, either way) is legal, counted,
    /// and reported; one staler makes the run invalid. An identity option. Default 60.
    #[arg(long, allow_negative_numbers = true, value_name = "SECS", help_heading = "Timeline")]
    stale_window: Option<f64>,
    /// Bind the abstract's hook NAME (`sync`, `drop_caches`) to COMMAND, run by `sh -c` wherever
    /// the abstract calls the hook out, in place of its generic meaning (sync(2); what
    /// --drop-caches does), with AEIOU_HOOK, AEIOU_HOOK_INSTANCE, AEIOU_HOOK_RANK, and, with
    /// --results, AEIOU_HOOK_RUN_DIR in its environment; a command that fails fails the run.
    /// Repeatable. An identity option, from the command line alone: the report records each
    /// command and its SHA-256.
    #[arg(long = "hook", value_name = "NAME=COMMAND", help_heading = "Run")]
    hooks: Vec<String>,
    /// Make the run's directory PREFIX-<UTC time>/ and write everything the run writes there
    /// (runner/REFERENCE.md §12): `report.json` (rank 0's, the merged one of several hosts; every
    /// other rank's `rank-R.report.json`), written when the run fails too, with the error; each
    /// host's text, `rank-R.txt`; the order log of a timeline of `order: run`, `order/` (required
    /// for such an abstract: a run that leaves no log of its order cannot be checked); with
    /// --series, each host's `rank-R.series.jsonl`. Checked at the gate on every host: one
    /// directory every host shares, apart from the storage under test.
    #[arg(long, value_name = "PREFIX", help_heading = "Report")]
    results: Option<PathBuf>,
    /// With --results: a timeline's run, a second at a time, as JSON lines: for each instance, each
    /// second of run time and of planned time, its ops by kind, creates, bytes, write latency, edge
    /// waits, and lateness; of run time also live lanes, staging held, and the planner's lead; of
    /// planned time eviction batches (runner/REFERENCE.md §2). Each host writes its own.
    #[arg(long = "[no-]series", alias = "series", overrides_with_all = ["series", "no_series"], help_heading = "Report")]
    series: bool,
    #[arg(long = "no-series", hide = true, overrides_with_all = ["no_series", "series"])]
    no_series: bool,
    /// With --results: every take of every instance (stall and compute) in the report, not only
    /// the sums.
    #[arg(long = "[no-]report-takes", alias = "report-takes", overrides_with_all = ["report_takes", "no_report_takes"], help_heading = "Report")]
    report_takes: bool,
    #[arg(long = "no-report-takes", hide = true, overrides_with_all = ["no_report_takes", "report_takes"])]
    no_report_takes: bool,
}

/// `aeiou run`'s options as resolved through the layers (`options.rs`): the command line's
/// identity, and every layered option with its value in effect.
struct RunOptions {
    run: RunArgs,
    abstract_path: PathBuf,
    replicas: i64,
    posix: Option<String>,
    cache: Option<String>,
    s3: Option<String>,
    root: PathBuf,
    endpoints: Vec<String>,
    threads: Option<usize>,
    buffer_mib: usize,
    write_compress: u64,
    time_scale: f64,
    stale_window: f64,
    /// `--hook`, each bound name's command (contract 0.41).
    hooks: std::collections::BTreeMap<String, String>,
    iowq_max_workers: Option<u32>,
    sqpoll: Option<u32>,
    sqpoll_shared: bool,
    defer_taskrun: bool,
    coop_taskrun: bool,
    aio_depth: Option<u32>,
    mmap_mode: Option<String>,
    mmap_consume: Option<String>,
    object_threads: Option<usize>,
    object_part_mib: Option<u64>,
    rank: i64,
    ranks: i64,
    coordinator: Option<String>,
    rank_rotate: i64,
    subset: bool,
    expect_fingerprint: Option<String>,
    expect_demand: Option<String>,
    expect_dataset_ids: Vec<String>,
    max_gap: Option<f64>,
    require_cold: bool,
    drop_caches: bool,
    clean_namespaces: bool,
    ignore_limits: bool,
    ignore_space: bool,
    results: Option<PathBuf>,
    report_takes: bool,
    on_certain_failure: String,
    lag_ceiling: Option<f64>,
    series: bool,
    /// The use case's lock, when the run names one (`--case`, `--case-file`).
    case: Option<Case>,
}

/// The identity of the run as the command line fixes it: the abstract, its parameters, and
/// the run's `--replicas`, in every subcommand's block first.
fn fix_shape(l: &mut Layers, shape: &ShapeArgs) -> Result<()> {
    l.fixed("abstract", &shape.abstract_path, shape.abstract_path.is_some())?;
    l.fixed("case", &shape.case, shape.case.is_some())?;
    l.fixed("case-file", &shape.case_file, shape.case_file.is_some())?;
    l.fixed("case-run", &shape.case_run, shape.case_run.is_some())?;
    l.fixed("workloads", &shape.workloads, shape.workloads.is_some())?;
    l.fixed("expect-case-sha", &shape.expect_case_sha, shape.expect_case_sha.is_some())?;
    l.fixed("expect-workload-id", &shape.expect_workload_id, shape.expect_workload_id.is_some())?;
    l.fixed("param", &shape.params, !shape.params.is_empty())?;
    l.fixed("params-file", &shape.param_files, !shape.param_files.is_empty())
}

/// What `results` (the options in effect that write into the run's directory) and
/// `--sqpoll-shared` make required. Asked with the command line's other wants, of the options
/// typed there; of one from the environment or the config file, which may serve other runs, once
/// those this run cannot use are passed over (`run_checked`; RC3 review: `series = true` refused
/// a run with no timeline for having no `--results`).
fn needs(miss: &mut Missing, l: &Layers, o: &RunOptions, results: &[&str], sqpoll_shared: bool) {
    let because = |what: String, names: &[&str]| -> String {
        let from = l.from_plain(names);
        if from.is_empty() { what } else { format!("{what}, {from}") }
    };
    let by: Vec<String> = results.iter().map(|n| format!("--{n}")).collect();
    miss.need(results.is_empty() || o.results.is_some(), "--results <PREFIX>", "the run's directory, PREFIX-<UTC time>/", Some(&because(format!("needed by {}", by.join(" and ")), results)));
    miss.need(!(sqpoll_shared && o.sqpoll.is_none()), "--sqpoll <IDLE_MS>", "a kernel submission thread per loop", Some(&because("needed by --sqpoll-shared".into(), &["sqpoll-shared"])));
}

fn resolve_run(mut a: RunCmd, config: Option<&Path>) -> Result<(RunOptions, Layers)> {
    let mut l = Layers::new("run", config)?;
    let mut miss = Missing::new();
    let case = resolve_case(&mut a.run.shape)?;
    let abstract_path = miss.want(a.run.shape.abstract_path.clone(), usage::ABSTRACT.0, usage::ABSTRACT.1, None);
    let gpus = miss.want(a.run.replicas, usage::REPLICAS.0, usage::REPLICAS.1, None);
    fix_shape(&mut l, &a.run.shape)?;
    l.fixed("replicas", &a.run.replicas, a.run.replicas.is_some())?;
    // the identity options a lock sets (§3.78 point 3): its value where the run gives none, and
    // a refusal where it gives another of a value the lock, or the rules' freeze, locks
    let c = case.as_ref();
    for (name, given) in [("seed", a.run.seed.is_some()), ("posix", a.posix.is_some()), ("cache", a.cache.is_some()), ("s3", a.s3.is_some())] {
        case_requires(&mut miss, c, name, given);
    }
    let given = [a.run.seed.is_some(), a.posix.is_some(), a.cache.is_some(), a.s3.is_some()];
    a.run.seed = Some(case_option(c, "seed", a.run.seed, Some(0))?.unwrap_or(0));
    a.posix = case_option(c, "posix", a.posix.take(), None)?;
    a.cache = case_option(c, "cache", a.cache.take(), None)?;
    a.s3 = case_option(c, "s3", a.s3.take(), None)?;
    l.fixed("seed", &a.run.seed.unwrap_or(0), given[0])?;
    l.fixed("posix", &a.posix.clone().unwrap_or_else(|| "the abstract's".into()), given[1])?;
    l.fixed("cache", &a.cache.clone().unwrap_or_else(|| "the abstract's".into()), given[2])?;
    l.fixed("s3", &a.s3.clone().unwrap_or_else(|| "the abstract's".into()), given[3])?;
    l.fixed("subset", &a.subset, a.subset || a.no_subset)?;
    l.fixed("expect-fingerprint", &a.expect_fingerprint, a.expect_fingerprint.is_some())?;
    l.fixed("expect-demand", &a.expect_demand, a.expect_demand.is_some())?;
    l.fixed("expect-dataset-id", &a.expect_dataset_ids, !a.expect_dataset_ids.is_empty())?;
    l.fixed("clean-namespaces", &a.clean_namespaces, a.clean_namespaces || a.no_clean_namespaces)?;
    l.fixed("ignore-limits", &a.ignore_limits, a.ignore_limits || a.no_ignore_limits)?;
    l.fixed("ignore-space", &a.ignore_space, a.ignore_space || a.no_ignore_space)?;
    l.fixed("hook", &a.hooks.iter().map(|h| aeiou::hook::shown(h)).collect::<Vec<_>>(), !a.hooks.is_empty())?;
    let r = usage::root("run");
    let root = miss.want(l.layered::<PathBuf>("root", a.root, None)?, r.0, r.1, Some(&r.2));
    aeiou::object::check_dir("--root", root.as_deref().unwrap_or(Path::new("")))?;
    let endpoints = l.layered::<Vec<String>>("endpoint", (!a.endpoints.is_empty()).then_some(a.endpoints), None)?.unwrap_or_default();
    let mut o = RunOptions {
        root: root.unwrap_or_default(),
        endpoints,
        abstract_path: abstract_path.unwrap_or_default(),
        replicas: gpus.unwrap_or(0),
        threads: l.layered("threads", a.threads, None)?,
        buffer_mib: l.layered("buffer-mib", a.buffer_mib, Some(8))?.unwrap_or(8),
        write_compress: {
            let given = l.layered("write-compress", a.write_compress, None)?;
            case_requires(&mut miss, c, "write_compress", given.is_some());
            case_value(c, "write_compress", given, Some(1))?.unwrap_or(1)
        },
        time_scale: {
            let given = l.layered("time-scale", a.time_scale, None)?;
            case_requires(&mut miss, c, "time_scale", given.is_some());
            case_value(c, "time_scale", given, Some(1.0))?.unwrap_or(1.0)
        },
        stale_window: {
            let given = l.layered("stale-window", a.stale_window, None)?;
            case_requires(&mut miss, c, "stale_window", given.is_some());
            case_value(c, "stale_window", given, Some(60.0))?.unwrap_or(60.0)
        },
        iowq_max_workers: l.layered("iowq-max-workers", a.iowq_max_workers, None)?,
        sqpoll: l.layered("sqpoll", a.sqpoll, None)?,
        sqpoll_shared: l.flag("sqpoll-shared", neg(a.sqpoll_shared, a.no_sqpoll_shared), false)?,
        defer_taskrun: l.flag("defer-taskrun", neg(a.defer_taskrun, a.no_defer_taskrun), false)?,
        coop_taskrun: l.flag("coop-taskrun", neg(a.coop_taskrun, a.no_coop_taskrun), false)?,
        aio_depth: l.layered("aio-depth", a.aio_depth, None)?,
        mmap_mode: l.layered("mmap-mode", a.mmap_mode, None)?,
        mmap_consume: l.layered("mmap-consume", a.mmap_consume, None)?,
        object_threads: l.layered("object-threads", a.object_threads, None)?,
        object_part_mib: l.layered("object-part-mib", a.object_part_mib, None)?,
        rank: l.layered("rank", a.rank, Some(0))?.unwrap_or(0),
        ranks: l.layered("ranks", a.ranks, Some(1))?.unwrap_or(1),
        coordinator: l.layered("coordinator", a.coordinator, None)?,
        rank_rotate: {
            let given = l.layered("rank-rotate", a.rank_rotate, None)?;
            case_requires(&mut miss, c, "rank_rotate", given.is_some());
            case_value(c, "rank_rotate", given, Some(0))?.unwrap_or(0)
        },
        max_gap: l.layered("max-gap", a.max_gap, None)?,
        require_cold: l.flag("require-cold", neg(a.require_cold, a.no_require_cold), false)?,
        drop_caches: l.flag("drop-caches", neg(a.drop_caches, a.no_drop_caches), true)?,
        results: l.layered("results", a.results, None)?,
        report_takes: l.flag("report-takes", neg(a.report_takes, a.no_report_takes), false)?,
        on_certain_failure: l.layered("on-certain-failure", a.on_certain_failure, Some("stop".to_string()))?.unwrap_or_else(|| "stop".into()),
        lag_ceiling: l.layered("lag-ceiling", a.lag_ceiling, None)?,
        series: l.flag("series", neg(a.series, a.no_series), false)?,
        run: a.run,
        posix: a.posix,
        cache: a.cache,
        s3: a.s3,
        subset: a.subset,
        expect_fingerprint: a.expect_fingerprint,
        expect_demand: a.expect_demand,
        expect_dataset_ids: a.expect_dataset_ids,
        clean_namespaces: a.clean_namespaces,
        ignore_limits: a.ignore_limits,
        ignore_space: a.ignore_space,
        hooks: aeiou::hook::parse(&a.hooks).map_err(|e| usage::err(format!("{e:#}")))?,
        case,
    };
    case_sources(
        &mut l,
        o.case.as_ref(),
        &[
            ("seed", &o.run.seed),
            ("posix", &o.posix),
            ("cache", &o.cache),
            ("s3", &o.s3),
            ("write_compress", &o.write_compress),
            ("time_scale", &o.time_scale),
            ("stale_window", &o.stale_window),
            ("rank_rotate", &o.rank_rotate),
        ],
    );
    for (name, v) in [("write-compress", o.write_compress.to_string()), ("time-scale", o.time_scale.to_string()), ("stale-window", o.stale_window.to_string()), ("rank-rotate", o.rank_rotate.to_string())] {
        l.show_default(name, v);
    }
    // what the options in effect make required, listed with what is missing outright
    let because = |what: &str, names: &[&str]| -> String {
        let from = l.from_plain(names);
        if from.is_empty() { what.to_string() } else { format!("{what}, {from}") }
    };
    miss.need(
        !(o.ranks > 1 && o.coordinator.is_none()),
        "--coordinator <HOST:PORT>",
        "the coordinator's address: rank 0 listens on it, every rank connects to it",
        Some(&because(&format!("needed with --ranks {}", o.ranks), &["ranks"])),
    );
    let on: Vec<&str> = [("report-takes", o.report_takes), ("series", o.series && l.typed("series"))].into_iter().filter_map(|(n, on)| on.then_some(n)).collect();
    needs(&mut miss, &l, &o, &on, o.sqpoll_shared && l.typed("sqpoll-shared"));
    miss.check()?;
    l.finish()?;
    // (--defer-taskrun against --sqpoll is checked once the backend has passed over the knobs
    // it cannot use: `run_checked`)
    if o.ranks < 1 || o.rank < 0 || o.rank >= o.ranks {
        aeiou::usage!("--rank {} of --ranks {}: rank must be in [0, ranks){}", o.rank, o.ranks, l.from(&["rank", "ranks"]));
    }
    check_coordinator(&mut o.coordinator, &mut l)?;
    aeiou::object::check_dir("--results", o.results.as_deref().unwrap_or(Path::new("")))?;
    if let Some(p) = o.results.as_ref().filter(|p| o.ranks > 1 && p.to_str().is_none()) {
        aeiou::usage!("--results {p:?}: not UTF-8, and rank 0 gives the run's directory to the other hosts as text{}", l.from(&["results"]));
    }
    // values that can only be meaningless, refused rather than clamped to something else
    if o.threads == Some(0) {
        aeiou::usage!("--threads 0: an event loop needs a thread (leave it out for one per core){}", l.from(&["threads"]));
    }
    if o.buffer_mib == 0 || o.buffer_mib.checked_mul(1 << 20).is_none() {
        aeiou::usage!("--buffer-mib {}: a whole number of MiB above 0 that fits in memory{}", o.buffer_mib, l.from(&["buffer-mib"]));
    }
    check_identity(o.write_compress, o.time_scale, o.stale_window, &l)?;
    if o.iowq_max_workers == Some(0) {
        aeiou::usage!("--iowq-max-workers 0: a cap of no workers (leave it out for the kernel's default){}", l.from(&["iowq-max-workers"]));
    }
    if let Some(g) = o.max_gap.filter(|g| !(*g >= 0.0 && g.is_finite())) {
        aeiou::usage!("--max-gap {g}: a number of seconds, 0 or more{}", l.from(&["max-gap"]));
    }
    if !matches!(o.on_certain_failure.as_str(), "stop" | "continue") {
        aeiou::usage!("--on-certain-failure {}: stop or continue{}", o.on_certain_failure, l.from(&["on-certain-failure"]));
    }
    if let Some(c) = o.lag_ceiling.filter(|c| !(*c > 0.0 && c.is_finite())) {
        aeiou::usage!("--lag-ceiling {c}: a number of seconds above 0{}", l.from(&["lag-ceiling"]));
    }
    Ok((o, l))
}

#[derive(Args)]
struct DryRunArgs {
    #[command(flatten)]
    run: RunArgs,
    /// Hosts the run would be spread over, for the bytes-per-host estimate.
    #[arg(long, help_heading = "Output")]
    ranks: Option<i64>,
    /// The st_blksize the storage reports, for the parameters that read it (contract 0.11; a namespace's, 0.12): BYTES for every dataset or namespace they name, NAME=BYTES for one; repeatable [default: each one's fallback].
    #[arg(long = "st-blksize", value_name = "[NAME=]BYTES", help_heading = "Workload")]
    st_blksize: Vec<String>,
    /// Worker threads (default: all cores).
    #[arg(long, help_heading = "Output")]
    threads: Option<usize>,
    /// Walk actor instance G alone, on one thread, and print its op stream as it goes.
    #[arg(long, value_name = "G", help_heading = "Output")]
    gpu: Option<i64>,
    /// With --gpu: only ops whose outermost loop index is in [A, B).
    #[arg(long, value_name = "A..B", help_heading = "Output")]
    steps: Option<String>,
    /// With --gpu: stop printing after N ops.
    #[arg(long, value_name = "N", help_heading = "Output")]
    limit: Option<usize>,
    /// Compute the locality metrics of the op stream (reuse distance, sequential runs,
    /// popularity, request sizes, fan-out and depth, read/write mix); runner/REFERENCE.md §10.
    #[arg(long = "[no-]metrics", alias = "metrics", overrides_with_all = ["metrics", "no_metrics"], help_heading = "Metrics")]
    metrics: bool,
    #[arg(long = "no-metrics", hide = true, overrides_with_all = ["no_metrics", "metrics"])]
    no_metrics: bool,
    /// With --metrics: the block metrics too, reuse and popularity in blocks of BYTES, as the
    /// captures taken before 2026-10-22 have them (the extent metrics are always there).
    #[arg(long, value_name = "BYTES", help_heading = "Metrics")]
    metrics_block: Option<u64>,
    /// Write the metrics, with their histograms, to FILE as JSON (implies --metrics).
    #[arg(long, value_name = "FILE", help_heading = "Metrics")]
    metrics_json: Option<PathBuf>,
    /// Write the op stream to FILE as the runner's trace file (aeiou_trace: 1), for aeiou-trace digest and compare: a lane per context of each instance, the instances interleaved, one microsecond per line.
    #[arg(long, value_name = "FILE", help_heading = "Output")]
    emit_trace: Option<PathBuf>,
    /// Walk the timelines of `order: run` as the run whose directory is RUN walked them (aeiou run
    /// --results PREFIX made it, its log in RUN/order): the ops and the fingerprint of that run,
    /// where a dry run with no log gives those of the plan. A log that ends before the walk or
    /// goes on past it is not this workload's run. Not with --metrics or --emit-trace.
    #[arg(long, value_name = "RUN", help_heading = "Output")]
    order: Option<PathBuf>,
    /// Write each judged measured-group instance to FILE, a JSON line each: its measure, actor
    /// instance, its lane's indices where it ended, its starts and its D on the planned and the
    /// demand clock (a diagnostic: which lanes make a percentile's tail).
    #[arg(long, value_name = "FILE", help_heading = "Output")]
    instances: Option<PathBuf>,
    /// With --instances: the value of the binding NAME where each instance ended, null where none
    /// is in scope; repeatable.
    #[arg(long = "instance-let", value_name = "NAME", help_heading = "Output")]
    instance_let: Vec<String>,
}

fn main() {
    // `args_os`: an argument that is not UTF-8 is clap's to judge (a path takes it, text is a
    // usage error), never a panic here
    let args: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    // the subcommand named on the line, for the frame of a usage error (`usage.rs`): the
    // command as typed and its usage line
    let sub = args.iter().skip(1).map(String::as_str).find(|a| options::SUBCOMMANDS.contains(a)).map(str::to_string);
    let prog = match &sub {
        Some(s) => format!("aeiou {s}"),
        None => "aeiou".to_string(),
    };
    // a datagen at a dataset root (--resume, --grow, --shrink, --settle) takes no abstract and
    // no --root: its usage line is its own form's (the man page's SYNOPSIS)
    let at_root_form = match sub.as_deref() {
        Some("datagen") => args.iter().skip(1).find_map(|a| {
            let flag = a.split('=').next().unwrap_or(a);
            match flag {
                "--resume" | "--settle" => Some(format!("Usage: aeiou datagen [OPTIONS] {flag} <ROOT>\n")),
                "--grow" | "--shrink" => Some(format!("Usage: aeiou datagen [OPTIONS] {flag} <N> <ROOT>\n")),
                _ => None,
            }
        }),
        _ => None,
    };
    let usage_text = || {
        if let Some(u) = &at_root_form {
            return u.clone();
        }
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
    if let Some(a) = args.iter().skip(1).find(|a| a.starts_with("--[no-]")) {
        usage_exit(&format!("{a}: `--[no-]x` is the help's notation for a boolean and its negation; type --{0} to turn it on or --no-{0} to turn it off", &a["--[no-]".len()..]));
    }
    // `aeiou cases --help` gives the vocabulary of the catalog it would read (--workloads, or the default's)
    let command = match sub.as_deref() {
        Some("cases") => {
            let given = args.iter().skip(1).enumerate().find_map(|(i, a)| match a.strip_prefix("--workloads") {
                Some("") => args.get(i + 2).cloned(),
                Some(rest) => rest.strip_prefix('=').map(str::to_string),
                None => None,
            });
            let vocabulary = aeiou::listing::vocabulary_help(aeiou::case::workloads_dir(given.as_deref().map(Path::new)));
            Cli::command().mut_subcommand("cases", |c| c.after_help(vocabulary))
        }
        // the shape's options are every subcommand's; this one datagen only refuses
        _ => Cli::command().mut_subcommand("datagen", |c| c.mut_arg("expect_workload_id", |a| a.hide(true))),
    };
    let cli = match usage::negative_values(command).try_get_matches_from(std::env::args_os()).and_then(|m| Cli::from_arg_matches(&m)) {
        Ok(cli) => cli,
        Err(e) => {
            use clap::error::ErrorKind;
            if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
                e.exit();
            }
            if e.kind() == ErrorKind::InvalidUtf8 {
                // clap does not say which: the arguments that are not UTF-8, as the process has them
                let bad: Vec<String> = std::env::args_os().skip(1).filter(|a| a.to_str().is_none()).map(|a| format!("{a:?}")).collect();
                usage_exit(&format!("{}: not UTF-8, where the option takes text (a path may be any bytes)", bad.join(", ")));
            }
            aeiou::eprint_or_drop!("{}", usage::reframe(&e.render().to_string(), &prog, &usage_text()));
            std::process::exit(2);
        }
    };
    if let Err(e) = real_main(cli) {
        if e.downcast_ref::<UsageError>().is_some() {
            usage_exit(&format!("{e:#}"));
        }
        if e.downcast_ref::<datagen::Stopped>().is_some() {
            // Ctrl-C or SIGTERM: what was finished is recorded, said already; a host another
            // host's signal stopped exits as Ctrl-C's
            std::process::exit(128 + run::stop_signal().unwrap_or(libc::SIGINT));
        }
        if let Some(run::Interrupted(sig)) = e.downcast_ref::<run::Interrupted>() {
            aeiou::eprintln_or_drop!("{prog}: {e:#}");
            std::process::exit(128 + sig);
        }
        if e.downcast_ref::<run::DidNotPass>().is_some() {
            aeiou::eprintln_or_drop!("{prog}: {e:#}");
            std::process::exit(EXIT_DID_NOT_PASS);
        }
        aeiou::eprintln_or_drop!("{prog}: {e:#}");
        std::process::exit(1);
    }
    // the work is done; only its reader went away (`| head`): quiet, as a tool SIGPIPE stops
    if STDOUT_GONE.load(std::sync::atomic::Ordering::Relaxed) {
        std::process::exit(EXIT_PIPE);
    }
}

fn real_main(cli: Cli) -> Result<()> {
    let config = cli.config.as_deref();
    match cli.cmd {
        Cmd::Check { files } => check(files, config),
        Cmd::DryRun(a) => dry_run(a, config),
        Cmd::Datagen(a) => datagen_cmd(a, config),
        Cmd::Run(a) => run_cmd(a, config),
        Cmd::Cases(a) => cases_cmd(a, config),
    }
}

/// `aeiou cases` (DESIGN_REVIEW.md §3.80): the catalog's index of the cases, listed, filtered,
/// or one shown; text or JSON.
fn cases_cmd(a: CasesArgs, config: Option<&Path>) -> Result<()> {
    use aeiou::listing::{self, Filter, Index};
    if a.name.is_some() && !a.filters.is_empty() {
        aeiou::usage!("--where filters the list; NAME shows one case: give one or the other");
    }
    let mut l = Layers::new("cases", config)?;
    l.fixed("name", &a.name, a.name.is_some())?;
    l.fixed("workloads", &a.workloads, a.workloads.is_some())?;
    let filters = match &a.name {
        Some(_) => {
            l.unused("where", "NAME shows one case, and it filters the list");
            Vec::new()
        }
        None => l.layered("where", (!a.filters.is_empty()).then(|| a.filters.clone()), Some(Vec::new()))?.unwrap_or_default(),
    };
    let json = l.flag("json", neg(a.json, a.no_json), false)?;
    l.finish()?;
    let workloads = aeiou::case::workloads_dir(a.workloads.as_deref())?;
    let index = Index::load(&workloads)?;
    let mut out = stdout();
    if let Some(name) = &a.name {
        let case = index.find(name)?;
        let lock = listing::lock_of(case, &workloads)?;
        if json {
            let runs: Vec<serde_json::Value> = case["runs"].as_array().into_iter().flatten().map(|r| {
                let (locked, defaults, required) = listing::states(&lock, r["ast"].as_str().unwrap_or(""));
                serde_json::json!({"run": r["ast"], "locked": locked, "defaults": defaults, "required": required})
            }).collect();
            let doc = serde_json::json!({"options": l.json(), "workloads": workloads.display().to_string(), "case": case, "lock": runs});
            writeln!(out, "{}", serde_json::to_string_pretty(&doc)?)?;
        } else {
            let commands = listing::commands(case, &lock, &index, &workloads, a.workloads.as_deref())?;
            l.print(&mut out)?;
            write!(out, "{}", listing::render_one(case, &lock, &index, &commands))?;
        }
        return Ok(());
    }
    let filters = filters.iter().map(|f| Filter::parse(f, &index)).collect::<Result<Vec<_>>>()?;
    let shown: Vec<&serde_json::Value> = index.cases.iter().filter(|c| filters.iter().all(|f| f.holds(c))).collect();
    if json {
        let doc = serde_json::json!({"options": l.json(), "workloads": workloads.display().to_string(), "total": index.cases.len(), "cases": shown});
        writeln!(out, "{}", serde_json::to_string_pretty(&doc)?)?;
    } else {
        l.print(&mut out)?;
        write!(out, "{}", listing::render_list(&shown, index.cases.len(), &index))?;
    }
    Ok(())
}

fn datagen_cmd(a: DatagenArgs, config: Option<&Path>) -> Result<()> {
    let mut server = None;
    let r = datagen_on(a, config, &mut server);
    if let (Err(e), Some(s)) = (&r, &server) {
        refuse(s, e);
    }
    r
}

/// `datagen_cmd`; `server` is rank 0's coordinator from when it listens.
fn datagen_on(mut a: DatagenArgs, config: Option<&Path>, server: &mut Option<Server>) -> Result<()> {
    let mut l = Layers::new("datagen", config)?;
    let mut miss = Missing::new();
    // a use case's lock: the corpus written from the values a run of it checks against
    if a.shape.expect_workload_id.is_some() {
        aeiou::usage!("--expect-workload-id: a run's check (a dry run prints the id); datagen writes the corpus, whose ids --expect-dataset-id of the run checks");
    }
    let case = if a.resume.is_some() || a.settle.is_some() || a.grow.is_some() || a.shrink.is_some() { None } else { resolve_case(&mut a.shape)? };
    // --resume, --grow, --shrink: the dataset at ROOT, from its manifest
    for (flag, at) in [("--resume", a.resume.as_ref()), ("--settle", a.settle.as_ref()), ("--grow", a.grow.as_ref().map(|v| &v[1])), ("--shrink", a.shrink.as_ref().map(|v| &v[1]))] {
        if let Some(at) = at.filter(|at| aeiou::object::is_uri(at)) {
            aeiou::object::check_uri(at).map_err(|e| usage::err(format!("{flag}: {e}")))?;
        }
    }
    let mut ops: Vec<(&str, Option<i64>, String)> = Vec::new();
    if let Some(r) = &a.resume {
        ops.push(("--resume", None, r.clone()));
    }
    if let Some(r) = &a.settle {
        ops.push(("--settle", None, r.clone()));
    }
    for (flag, v) in [("--grow", &a.grow), ("--shrink", &a.shrink)] {
        if let Some(v) = v {
            let n = match v[0].parse::<i64>() {
                Ok(n) if n > 0 => n,
                _ => aeiou::usage!("{flag} {} {}: N is the dataset's new count, a whole number above 0", v[0], v[1]),
            };
            ops.push((flag, Some(n), v[1].clone()));
        }
    }
    if ops.len() > 1 {
        aeiou::usage!("{}: one at a time", ops.iter().map(|o| o.0).collect::<Vec<_>>().join(", "));
    }
    let op = ops.pop();
    let at_root = op.as_ref().map(|o| o.2.clone());
    if let Some((flag, ..)) = &op {
        // what the manifest fixes is not taken from anywhere else
        let given: Vec<&str> = [
            (a.shape.abstract_path.is_some(), "an abstract"),
            (a.shape.case.is_some() || a.shape.case_file.is_some(), "a lock (--case, --case-file)"),
            (a.shape.case_run.is_some(), "--case-run"),
            (a.shape.expect_case_sha.is_some(), "--expect-case-sha"),
            (a.shape.workloads.is_some(), "--workloads"),
            (!a.shape.params.is_empty(), "--param"),
            (!a.shape.param_files.is_empty(), "--params-file"),
            (a.replicas.is_some(), "--replicas"),
            (a.seed.is_some(), "--seed"),
            (a.dedupe.is_some(), "--dedupe"),
            (a.compress.is_some(), "--compress"),
            (!a.datasets.is_empty(), "--dataset"),
            (a.root.is_some(), "--root"),
            (!a.endpoints.is_empty(), "--endpoint"),
        ]
        .into_iter()
        .filter_map(|(g, n)| g.then_some(n))
        .collect();
        if !given.is_empty() {
            aeiou::usage!("{flag} takes the dataset, its place, the payload, and the format from the manifest at its root: {} given too", given.join(", "));
        }
    }
    let (replicas, dedupe, compress) = (a.replicas.unwrap_or(1), a.dedupe.unwrap_or(1), a.compress.unwrap_or(1));
    let abstract_path = if op.is_some() { None } else { miss.want(a.shape.abstract_path.clone(), usage::ABSTRACT.0, usage::ABSTRACT.1, None) };
    fix_shape(&mut l, &a.shape)?;
    l.fixed("replicas", &replicas, a.replicas.is_some())?;
    case_requires(&mut miss, case.as_ref(), "seed", a.seed.is_some());
    let seed = case_option(case.as_ref(), "seed", a.seed, Some(0))?.unwrap_or(0);
    l.fixed("seed", &seed, a.seed.is_some())?;
    case_sources(&mut l, case.as_ref(), &[("seed", &seed)]);
    l.fixed("dedupe", &dedupe, a.dedupe.is_some())?;
    l.fixed("compress", &compress, a.compress.is_some())?;
    l.fixed("dataset", &a.datasets, !a.datasets.is_empty())?;
    l.fixed("resume", &a.resume, a.resume.is_some())?;
    l.fixed("grow", &a.grow, a.grow.is_some())?;
    l.fixed("shrink", &a.shrink, a.shrink.is_some())?;
    l.fixed("settle", &a.settle, a.settle.is_some())?;
    l.fixed("ignore-space", &a.ignore_space, a.ignore_space || a.no_ignore_space)?;
    let ignore_space = a.ignore_space;
    let r = usage::root("datagen");
    let root = match &op {
        // the place is the manifest's root; an --root from the environment or the file (which
        // may be shared with the fresh datagen that wrote it) is passed over with a warning
        Some((flag, ..)) => {
            for name in ["root", "endpoint"] {
                l.unused(name, &format!("{flag} takes the dataset's place from the manifest at its root"));
            }
            None
        }
        None => miss.want(l.layered::<PathBuf>("root", a.root, None)?, r.0, r.1, Some(&r.2)),
    };
    aeiou::object::check_dir("--root", root.as_deref().unwrap_or(Path::new("")))?;
    let endpoints = match &op {
        Some(_) => Vec::new(),
        None => l.layered::<Vec<String>>("endpoint", (!a.endpoints.is_empty()).then_some(a.endpoints.clone()), None)?.unwrap_or_default(),
    };
    let writers = l.layered::<usize>("writers", a.writers, None)?;
    let object_threads = l.layered::<usize>("object-threads", a.object_threads, None)?;
    let progress_secs = l.layered("progress-secs", a.progress_secs, Some(30.0))?.unwrap_or(30.0);
    let rank = l.layered("rank", a.rank, Some(0))?.unwrap_or(0);
    let ranks = l.layered("ranks", a.ranks, Some(1))?.unwrap_or(1);
    let mut coordinator = l.layered::<String>("coordinator", a.coordinator, None)?;
    let because = |what: &str, names: &[&str]| -> String {
        let from = l.from_plain(names);
        if from.is_empty() { what.to_string() } else { format!("{what}, {from}") }
    };
    miss.need(
        !(ranks > 1 && coordinator.is_none()),
        "--coordinator <HOST:PORT>",
        "the coordinator's address: rank 0 listens on it, every rank connects to it",
        Some(&because(&format!("needed with --ranks {ranks}"), &["ranks"])),
    );
    miss.check()?;
    l.finish()?;
    if ranks < 1 || rank < 0 || rank >= ranks {
        aeiou::usage!("--rank {rank} of --ranks {ranks}: rank must be in [0, ranks){}", l.from(&["rank", "ranks"]));
    }
    check_coordinator(&mut coordinator, &mut l)?;
    let progress =match std::time::Duration::try_from_secs_f64(progress_secs) {
        Ok(d) if progress_secs > 0.0 => d,
        _ => aeiou::usage!("--progress-secs {progress_secs}: a positive number of seconds{}", l.from(&["progress-secs"])),
    };
    if writers == Some(0) {
        aeiou::usage!("--writers 0: the datagen needs a writer (leave it out for one per core){}", l.from(&["writers"]));
    }
    if dedupe == 0 {
        aeiou::usage!("--dedupe 0: the dedupe ratio is at least 1");
    }
    if dedupe > aeiou::payload::MAX_DEDUPE {
        aeiou::usage!("--dedupe {}: the dedupe ratio is at most {} (a writer orders the size draws of {} times as many files at once)", dedupe, aeiou::payload::MAX_DEDUPE, aeiou::payload::DEDUPE_SETS);
    }
    if compress == 0 {
        aeiou::usage!("--compress 0: the compression ratio is at least 1");
    }
    if compress > aeiou::payload::MAX_COMPRESS {
        aeiou::usage!("--compress {}: the compression ratio is at most {} (one random byte in each 4 KiB piece)", compress, aeiou::payload::MAX_COMPRESS);
    }
    let mut cfg = parse_config(&a.shape, replicas, seed)?;
    cfg.hosts = ranks; // contract 0.41's `hosts`
    // at a dataset root, rank 0 alone reads the manifest (DESIGN_REVIEW.md §3.70): with several
    // hosts it listens first, decides, and gives every rank the manifest with `Welcome`, so a
    // refusal reaches them all and no host reads a manifest another is replacing
    let early = at_root.is_some() && ranks > 1;
    *server = match &coordinator {
        Some(addr) if early && rank == 0 => {
            let s = Server::start_held(addr, ranks)?;
            writeln!(stdout(), "{}", s.listening())?;
            Some(s)
        }
        _ => None,
    };
    let at_root_doc = match (&op, rank) {
        (Some((flag, n, at)), 0) => Some(read_at_root(at, flag, *n, &cfg)),
        _ => None,
    };
    let further = !matches!(&at_root_doc, Some(Err(_))) && !matches!(&at_root_doc, Some(Ok(d)) if !d["complete"].is_null());
    if let (Some(s), Some(r)) = (&*server, &at_root_doc) {
        match r {
            Ok(doc) if further => s.welcome(doc.clone()),
            // rank 0 goes no further: every host hears why before it exits
            Ok(doc) => s.last_word(doc.clone()),
            Err(e) => s.last_word(serde_json::json!({"refused": format!("{e:#}")})),
        }
    }
    let mut tcp = match (&coordinator, &op) {
        (Some(addr), Some((flag, n, at))) if early && further => {
            // the same change of the same root on every host; the manifest is rank 0's
            let identity = serde_json::json!({(aeiou::coord::VERSION): env!("CARGO_PKG_VERSION"), "op": &flag[2..], "count": n, "root": at});
            let t = Tcp::connect(addr, rank, ranks, &aeiou::run::hostname(), &identity, &l.json(), &[], aeiou::object::stop_flag())?;
            writeln!(stdout(), "coordinator {}: connected as rank {} of {}  identity {}…", t.addr, rank, ranks, &aeiou::canon::sha256_hex(&identity)[..16])?;
            Some(t)
        }
        _ => None,
    };
    let at_root_doc = match at_root_doc {
        Some(Ok(d)) => Some(d),
        Some(Err(e)) => return Err(e),
        None => tcp.as_ref().filter(|_| op.is_some()).map(|t| t.welcome.clone()),
    };
    let mut resize = None;
    let mut settle = None;
    let (loaded, root, endpoints, dedupe, compress, resume) = match (&at_root, at_root_doc) {
        (Some(at), Some(doc)) => {
            if let Some(e) = doc["refused"].as_str() {
                bail!("rank 0: {e}");
            }
            if let Some(line) = doc["complete"].as_str() {
                writeln!(stdout(), "{line}")?;
                return Ok(());
            }
            let manifest = |k: &str| -> Result<Option<aeiou::payload::Manifest>> { Ok(if doc[k].is_null() { None } else { Some(serde_json::from_value(doc[k].clone())?) }) };
            let m = manifest("manifest")?.ok_or_else(|| anyhow::anyhow!("{at}: rank 0 gave no manifest"))?;
            resize = manifest("resize")?.map(|original| datagen::Resize { original });
            settle = manifest("settle")?.map(|original| datagen::Resize { original });
            let (text, endpoints) = datagen::resume_abstract(&m, at)?;
            let loaded = aeiou::load_str(&text).with_context(|| format!("resume {at}: the manifest's dataset"))?;
            let root = if aeiou::object::is_uri(at) { PathBuf::new() } else { PathBuf::from(at) };
            (loaded, root, endpoints, m.payload.dedupe, m.payload.compress, Some(m))
        }
        _ => {
            let loaded = aeiou::load(&abstract_path.expect("checked"))?;
            if let Some(c) = &case {
                case_layer(c, &mut cfg, &loaded)?;
                writeln!(stdout(), "case {}  run {}  lock {} sha256 {}", c.lock.name, c.run.name, c.lock.path, c.lock.sha256)?;
            }
            cfg.check_sets(&loaded.ast.name, &loaded.sha256)?;
            // a --dataset that names none of the abstract's datasets would write nothing and
            // exit 0: a typo in a tuning loop would look like success
            let unknown: Vec<&String> = a.datasets.iter().filter(|d| !loaded.ast.datasets.contains_key(d.as_str())).collect();
            if !unknown.is_empty() {
                let quote = |v: Vec<&String>| v.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
                aeiou::usage!(
                    "--dataset {}: the abstract has no dataset {} ({})",
                    unknown.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(", "),
                    quote(unknown.clone()),
                    if loaded.ast.datasets.is_empty() { "it has none".into() } else { format!("its datasets: {}", quote(loaded.ast.datasets.keys().collect())) }
                );
            }
            if loaded.ast.datasets.is_empty() && aeiou::state::roots(&loaded.ast)?.is_empty() {
                l.warnings.push("nothing to make: the abstract has no dataset, and no namespace whose `state` it declares".into());
            }
            (loaded, root.expect("checked"), endpoints, dedupe, compress, None)
        }
    };
    let params = Params::new(&loaded.ast, &cfg)?;
    let mut model = build_model(&loaded.ast, &cfg, &params)?;
    model.traces = loaded.traces.clone();
    let endpoints = aeiou::endpoint::Endpoints::parse(&loaded.ast, &endpoints).map_err(|e| placed_by(e, &l))?;
    if resume.is_none() {
        endpoints.datasets_apart(&loaded.ast, Some(&root))?;
    }
    let object_threads = object_engine(&endpoints, object_threads, &mut l)?;
    let writers = writers.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    l.show_default("writers", format!("{writers} (all cores)"));
    // the state at time zero of the namespaces declared `state` (contract 0.38, brief item 59):
    // made, reset, or moved to this plan's after the datasets, unless `--dataset` names some
    let state = (resume.is_none() && a.datasets.is_empty() && !aeiou::state::roots(&loaded.ast)?.is_empty()).then(|| aeiou::datagen::StateWork::default());
    let state_seed = state.as_ref().map(|_| cfg.seed);
    let opts = DatagenOpts { root, endpoints, writers, dedupe, compress, datasets: a.datasets.clone(), rank, ranks, progress, resume, resize, settle, sigint: true, ignore_space, state };
    let mut out = stdout();
    match &opts.resume {
        Some(m) if !m.progress["settle"].is_null() => {
            let (st, left) = (&m.progress["settle"], m.unfinished().iter().map(|(a, b)| b - a).sum::<i64>());
            let was = opts.settle.as_ref().map(|o| o.original.id()).unwrap_or_else(|| m.id());
            writeln!(out, "settle {}: dataset {} of abstract {}  {} at count {} of the {} asked  id {} -> {}  {left} id(s) to finish or remove", at_root.as_deref().unwrap_or(""), m.provenance["dataset"].as_str().unwrap_or("?"), loaded.ast.name, m.state, st["count"], st["asked"], was, m.id())?;
            l.print(&mut out)?;
            writeln!(out, "payload: dedupe {}  compress {}  (the manifest's)", dedupe, compress)?;
        }
        Some(m) if opts.resize.is_some() => {
            let (o, flag) = (&opts.resize.as_ref().unwrap().original, op.as_ref().unwrap().0);
            writeln!(out, "{} {}: dataset {} of abstract {}  count {} -> {}  id {} -> {}", &flag[2..], at_root.as_deref().unwrap_or(""), m.provenance["dataset"].as_str().unwrap_or("?"), loaded.ast.name, m.progress["from"], op.as_ref().unwrap().1.unwrap_or(0), o.id(), m.id())?;
            l.print(&mut out)?;
            writeln!(out, "payload: dedupe {}  compress {}  (the manifest's)", dedupe, compress)?;
        }
        Some(m) => {
            let left: i64 = m.unfinished().iter().map(|(a, b)| b - a).sum();
            let what = if m.state == aeiou::payload::STATE_WRITING { String::new() } else { format!(" ({} from count {})", m.state, m.progress["from"]) };
            writeln!(out, "resume {}: dataset {} of abstract {}  id {}  {left} file(s) unfinished{what}", at_root.as_deref().unwrap_or(""), m.provenance["dataset"].as_str().unwrap_or("?"), loaded.ast.name, m.id())?;
            l.print(&mut out)?;
            writeln!(out, "payload: dedupe {}  compress {}  (the manifest's)", dedupe, compress)?;
        }
        None => {
            writeln!(out, "abstract {}  sha256 {}", loaded.ast.name, loaded.sha256)?;
            l.print(&mut out)?;
            writeln!(out, "{}  params: {}", params.scale.line(), params_line(&cfg))?;
        }
    }
    writeln!(out, "host {}  rank {} of {}  writers {}", aeiou::run::hostname(), rank, ranks, writers)?;
    if let Some(line) = object_line(object_threads) {
        writeln!(out, "{line}")?;
    }
    for line in opts.endpoints.lines(&opts.root) {
        writeln!(out, "{line}")?;
    }
    out.flush()?;

    // several hosts: rank 0 listens, every rank connects and has its configuration checked
    // before anything is written; a host that fails tells the others through it
    // (at a dataset root both were done before, around rank 0's reading of the manifest)
    if server.is_none() {
        *server = match &coordinator {
            Some(addr) if ranks > 1 && rank == 0 => {
                let s = Server::start(addr, ranks)?;
                writeln!(out, "{}", s.listening())?;
                out.flush()?;
                Some(s)
            }
            _ => None,
        };
    }
    if tcp.is_none() {
        tcp = match &coordinator {
            Some(addr) if ranks > 1 => {
                let identity = serde_json::json!({
                    (aeiou::coord::VERSION): env!("CARGO_PKG_VERSION"),
                    "ast_sha256": loaded.sha256,
                    "replicas": cfg.replicas, "tp": params.scale.tp, "pp": params.scale.pp, "gpus": params.scale.gpus(),
                    "params": aeiou::payload::params_json(&loaded.doc, &cfg, &params)?,
                    "dedupe": dedupe,
                    "compress": compress,
                    "datasets": a.datasets,
                    // a state's files at time zero are the plan's, which the seed draws
                    "seed": state_seed,
                });
                let hash = aeiou::canon::sha256_hex(&identity);
                let t = Tcp::connect(addr, rank, ranks, &aeiou::run::hostname(), &identity, &l.json(), &[], aeiou::object::stop_flag())?;
                writeln!(out, "coordinator {}: connected as rank {} of {}  identity {}…", t.addr, rank, ranks, &hash[..16])?;
                out.flush()?;
                Some(t)
            }
            _ => None,
        };
    }
    let hosts = tcp.as_ref().map(|t| Hosts { tcp: t, server: server.as_ref() });
    let results = match datagen::datagen(&loaded, &cfg, &params, &model, &opts, hosts.as_ref(), &mut out) {
        Ok(r) => r,
        Err(e) => {
            // the coordinator relays a failure here to every other host (a no-op after a Stop); rank
            // 0 ends right after, so it tells them itself, not by a message its server may not read
            match (&server, &tcp) {
                (Some(s), _) => s.stop(&format!("rank 0 ({}): {e:#}", aeiou::run::hostname())),
                (None, Some(t)) => t.stop(&format!("{e:#}")),
                _ => {}
            }
            return Err(e);
        }
    };
    if let (Some(at), true) = (a.settle.as_ref(), rank == 0) {
        if let Some(n) = datagen::resume_manifest(at)?.dataset["count"].as_i64() {
            writeln!(out, "settled at a count of {n}: a run takes it by giving that count in place of the one asked for (the parameter the abstract's `count` reads), and `aeiou datagen --grow N {at}` takes it further")?;
        }
    }
    for r in &results {
        // a container's class and writer, as aeiou-datagen prints them
        let class = r.format.as_deref().map(|f| format!("  ({f})")).unwrap_or_default();
        // a resume's objects found already in the store, not sent again
        let there = |n: u64| if n > 0 { format!(", {n} already there") } else { String::new() };
        if ranks == 1 {
            writeln!(out, "dataset {}: {} file(s), {} in {:.2?}{} at {}  id {}{class}", r.name, r.files, dryrun::human_bytes(r.bytes), r.elapsed, there(r.found), r.root.display(), r.id)?;
            continue;
        }
        let mine = match r.owner {
            Some(o) => format!("written by rank {o}"),
            None => format!("this rank {} file(s), {} in {:.2?}{}", r.files, dryrun::human_bytes(r.bytes), r.elapsed, there(r.found)),
        };
        if r.wrote_manifest {
            writeln!(out, "dataset {}: {mine}; all {ranks} hosts {} file(s), {}{} at {}  id {}  manifest written{class}", r.name, r.total_files, dryrun::human_bytes(r.total_bytes), there(r.total_found), r.root.display(), r.id)?;
        } else {
            writeln!(out, "dataset {}: {mine} at {}  id {}  (manifest by rank 0)", r.name, r.root.display(), r.id)?;
        }
    }
    for line in opts.state.iter().flat_map(|st| st.out.lock().unwrap().clone()) {
        writeln!(out, "{line}")?;
    }
    Ok(())
}


/// What rank 0 reads at the dataset root of `--resume`, `--settle`, `--grow N`, or `--shrink N`
/// (`flag`, `n`), checks, and decides: `{"manifest", "resize", "settle"}` (the manifest to
/// run and the one it replaces), or `{"complete"}` (the line to print: nothing to do).
fn read_at_root(at: &str, flag: &str, n: Option<i64>, cfg: &Config) -> Result<serde_json::Value> {
    let mut m = datagen::resume_manifest(at)?;
    let (mut resize, mut settle): (Option<aeiou::payload::Manifest>, Option<aeiou::payload::Manifest>) = (None, None);
    use aeiou::payload::{STATE_COMPLETE, STATE_GROWING, STATE_SHRINKING, STATE_WRITING};
    if m.state != STATE_COMPLETE {
        datagen::check_root_unclaimed(at, &format!("{flag}{} {at}", n.map(|n| format!(" {n}")).unwrap_or_default()))?;
    }
    match n {
        None => {
            let what = &flag[2..];
            if m.state == STATE_COMPLETE {
                return Ok(serde_json::json!({"complete": format!("{what} {at}: the manifest says `complete`; nothing to {}  id {}", if what == "settle" { "settle" } else { "write" }, m.id())}));
            }
            if ![STATE_WRITING, STATE_GROWING, STATE_SHRINKING].contains(&m.state.as_str()) {
                bail!("{what} {at}: the manifest says `{}`, which this aeiou cannot finish", m.state);
            }
            datagen::check_not_live(&m, &format!("{flag} {at}"))?;
            if what == "settle" {
                // the count it settles at comes from the claims the manifest records
                let (text, _) = datagen::resume_abstract(&m, at)?;
                let asked = aeiou::load_str(&text).with_context(|| format!("{flag} {at}: the manifest's dataset"))?;
                let aparams = Params::new(&asked.ast, cfg)?;
                let amodel = build_model(&asked.ast, cfg, &aparams)?;
                let meta = amodel.datasets.first().ok_or_else(|| anyhow::anyhow!("{flag} {at}: the manifest names no dataset"))?;
                let settled = datagen::settle_manifest(&m, meta).with_context(|| format!("{flag} {at}"))?;
                settle = Some(m.clone());
                m = settled;
            }
        }
        Some(n) => {
            let grow = flag == "--grow";
            if m.state != STATE_COMPLETE {
                bail!("{flag} {n} {at}: the manifest says `{}`; finish it first with `aeiou datagen --resume {at}`", m.state);
            }
            if m.dataset["layout"] == "array" {
                bail!("{flag} {n} {at}: an `array` does not grow or shrink");
            }
            // the count it has, as the runner computes it from the manifest's dataset
            let (text, _) = datagen::resume_abstract(&m, at)?;
            let old = aeiou::load_str(&text).with_context(|| format!("{flag} {at}: the manifest's dataset"))?;
            let oparams = Params::new(&old.ast, cfg)?;
            let from = build_model(&old.ast, cfg, &oparams)?.datasets.first().map(|d| d.count()).unwrap_or(0);
            if grow && n <= from {
                aeiou::usage!("--grow {n} {at}: the dataset's count is {from}; a grow takes a larger one (--shrink makes it smaller)");
            }
            if !grow && n >= from {
                aeiou::usage!("--shrink {n} {at}: the dataset's count is {from}; a shrink takes a smaller one (--grow makes it larger)");
            }
            resize = Some(m.clone());
            m = datagen::resize_manifest(&m, from, n)?;
        }
    }
    Ok(serde_json::json!({"manifest": m, "resize": resize, "settle": settle}))
}

fn run_cmd(a: RunCmd, config: Option<&Path>) -> Result<()> {
    let (mut a, mut layers) = resolve_run(a, config)?;
    let mut doc = aeiou::report::Doc { full_takes: a.report_takes, ..Default::default() };
    if let Some(prefix) = &a.results {
        // rank 0 (the only host on one) makes the run's directory now, so a run refused by a
        // later check still leaves its report there; another host learns it at `Welcome`
        tee_hold();
        if a.rank == 0 {
            let dir = aeiou::results::create(prefix).map_err(|e| usage::err(format!("{e:#}{}", layers.from(&["results"]))))?;
            tee_to(&dir, &format!("rank-{}.txt", a.rank))?;
        }
    }
    // Ctrl-C or SIGTERM: the run is stopped, its report written with the error, and the
    // other hosts told why (runner/REFERENCE.md §12)
    run::catch_stop_signals();
    let rank = a.rank;
    let watch = std::thread::Builder::new().name("stop-watch".into()).spawn(move || stop_watch(rank));
    let watch = watch.map_err(|e| run::refused_thread("the watch for a stop signal", e));
    let r = watch.and_then(|_| run_checked(&mut a, &mut layers, &mut doc));
    let r = match (r, run::stop_signal()) {
        (Err(_), Some(sig)) => Err(run::Interrupted(sig).into()),
        (r, _) => r,
    };
    // what this host left there is evidence: a file the storage lost after it was taken makes a
    // failed run
    let kept = RUN_FLUSH.get().map_or(Ok(()), |f| f.sync()).context("--results: the storage lost what this run wrote in its directory");
    let r = match (r, kept) {
        (Err(e), _) if e.downcast_ref::<run::DidNotPass>().is_none() => Err(e),
        (r, Ok(())) => r,
        (_, Err(e)) => Err(e),
    };
    if let Some(path) = report_path(a.rank) {
        // a run that did not pass is a valid run: its report has the verdicts, and no error
        let error = r.as_ref().err().filter(|e| e.downcast_ref::<run::DidNotPass>().is_none()).map(|e| format!("{e:#}"));
        if let Some(why) = tee_lost() {
            doc.header.entry("results").or_insert_with(|| serde_json::json!({}))["text_lost"] = why.into();
        }
        match (doc.write(&path, error.as_deref()), &r) {
            (Ok(()), _) => writeln!(stdout(), "report {}", path.display())?,
            (Err(e), Ok(())) => return Err(e),
            (Err(e), Err(_)) => aeiou::eprintln_or_drop!("aeiou run: {e:#}"),
        }
    }
    if let Some(why) = tee_lost() {
        aeiou::eprintln_or_drop!("aeiou run: WARNING: --results: {why}");
    }
    r
}

/// Where this rank's JSON report goes in the run's directory, once it is known: rank 0's
/// `report.json` (the merged report of several hosts), another's `rank-R.report.json`.
fn report_path(rank: i64) -> Option<PathBuf> {
    RUN_DIR.get().map(|d| d.join(if rank == 0 { "report.json".to_string() } else { format!("rank-{rank}.report.json") }))
}

/// What a stop signal stops in a run: its coordinator and abort flag, once it has them.
#[allow(clippy::type_complexity)]
static RUN_STOP: std::sync::Mutex<Option<(Arc<dyn Coordinator>, Arc<AtomicBool>)>> = std::sync::Mutex::new(None);

/// A run's watch for a stop signal (`run::catch_stop_signals`). Once the coordinator exists,
/// the other hosts are told why (a `Stop` with the reason, so theirs fail with "rank R (HOST):
/// interrupted (SIGINT)") and the run's abort flag is set: every actor, loader, barrier wait,
/// and event loop polls it, the run ends with an error, and `run_cmd` writes the report.
/// Before it, nothing polls: the report says so, and the process exits.
fn stop_watch(rank: i64) {
    let sig = loop {
        if let Some(sig) = run::stop_signal() {
            break sig;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let reason = run::Interrupted(sig).to_string();
    // held to the end: a run registered after this point would never hear of the signal
    let g = RUN_STOP.lock().unwrap_or_else(|p| p.into_inner());
    match &*g {
        Some((coord, aborted)) => {
            coord.stop(&reason);
            aborted.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        None => {
            let reason = format!("{reason} before the run started");
            if let Some(path) = &report_path(rank) {
                if let Err(e) = aeiou::report::Doc::default().write(path, Some(&reason)) {
                    aeiou::eprintln_or_drop!("aeiou run: {e:#}");
                }
            }
            aeiou::eprintln_or_drop!("aeiou run: {reason}");
            std::process::exit(128 + sig);
        }
    }
}

/// What an object-engine option from the environment or the config file is passed over for.
const NO_OBJECT_STORE: &str = "no dataset or namespace is placed in an object store";

/// The object engine's runtime threads when a name is placed in an object store (the option
/// is refused otherwise from the command line, passed over from a lower layer), set before the
/// first object call builds the runtime.
fn object_engine(endpoints: &aeiou::endpoint::Endpoints, given: Option<usize>, l: &mut Layers) -> Result<Option<usize>> {
    if !endpoints.any_object() {
        if given.is_some() && !l.pass_over("object-threads", NO_OBJECT_STORE) {
            aeiou::usage!("--object-threads: {NO_OBJECT_STORE}{}", l.from(&["object-threads"]));
        }
        return Ok(None);
    }
    let n = given.unwrap_or(aeiou::object::DEFAULT_THREADS);
    if n == 0 {
        aeiou::usage!("--object-threads 0: the runtime needs a worker{}", l.from(&["object-threads"]));
    }
    l.show_default("object-threads", n.to_string());
    aeiou::object::set_threads(n);
    Ok(Some(n))
}

/// The part size of a run's uploads, MiB, when a name is placed in an object store.
fn object_part(endpoints: &aeiou::endpoint::Endpoints, given: Option<u64>, l: &mut Layers) -> Result<Option<u64>> {
    if !endpoints.any_object() {
        if given.is_some() && !l.pass_over("object-part-mib", NO_OBJECT_STORE) {
            aeiou::usage!("--object-part-mib: {NO_OBJECT_STORE}{}", l.from(&["object-part-mib"]));
        }
        return Ok(None);
    }
    let mib = given.unwrap_or(aeiou::object::DEFAULT_PART >> 20);
    l.show_default("object-part-mib", mib.to_string());
    if !(aeiou::object::MIN_PART >> 20..=aeiou::object::MAX_PART >> 20).contains(&mib) {
        aeiou::usage!("--object-part-mib {mib}: S3 takes parts of 5 MiB to 5 GiB{}", l.from(&["object-part-mib"]));
    }
    aeiou::object::set_part_size(mib << 20);
    Ok(Some(mib))
}

/// What a run or a datagen prints of the object engine: what carries the S3 names' requests,
/// whatever the POSIX API.
fn object_line(threads: Option<usize>) -> Option<String> {
    threads.map(|n| format!("s3 engine: object_store {} on tokio (epoll sockets)  runtime threads {n}", aeiou::object::LIBRARY_VERSION))
}

/// The run's POSIX backend: --posix and --cache, each defaulting to the abstract's.
fn run_backend(posix: Option<&str>, cache: Option<&str>, declared: BackendKind) -> Result<BackendKind> {
    let api = match posix {
        None => declared.api,
        Some(n) => Api::parse(n).ok_or_else(|| usage::err(format!("--posix {n}: not one of {}", aeiou::backend::API_NAMES)))?,
    };
    let cache = match cache {
        None => declared.cache,
        Some(n) => Cache::parse(n).ok_or_else(|| usage::err(format!("--cache {n}: not one of {}", aeiou::backend::CACHE_NAMES)))?,
    };
    BackendKind::of(api, cache).ok_or_else(|| usage::err(format!("--cache direct under --posix {}: its reads are page faults on a mapping", api.name())))
}

/// The run's S3 API: --s3, defaulting to the abstract's.
fn run_s3(s3: Option<&str>, declared: S3Api) -> Result<S3Api> {
    match s3 {
        None => Ok(declared),
        Some(n) => S3Api::parse(n).ok_or_else(|| usage::err(format!("--s3 {n}: not one of {}", aeiou::backend::S3_NAMES))),
    }
}

/// A backend knob this run cannot use, set from the environment or the config file (which may
/// serve other runs: one file for a cluster), is passed over with a warning in the block and
/// taken as unset; from the command line it stays, for the check after this to refuse.
fn pass_over<T>(layers: &mut Layers, name: &str, value: &mut Option<T>, usable: bool, why: &str) {
    if value.is_some() && !usable && layers.pass_over(name, why) {
        *value = None;
    }
}

/// `pass_over` for a boolean knob.
fn pass_over_flag(layers: &mut Layers, name: &str, value: &mut bool, usable: bool, why: &str) {
    if *value && !usable && layers.pass_over(name, why) {
        *value = false;
    }
}

fn run_checked(a: &mut RunOptions, layers: &mut Layers, doc: &mut aeiou::report::Doc) -> Result<()> {
    let mut cfg = parse_config(&a.run.shape, a.replicas, a.run.seed.unwrap_or(0))?;
    cfg.hosts = a.ranks; // contract 0.41's `hosts`
    // the run is the process: the abstract and the model live for the threads' lifetime
    let loaded: &'static aeiou::Loaded = Box::leak(Box::new(aeiou::load(&a.abstract_path)?));
    if let Some((t, why)) = unfilled(loaded).first() {
        bail!("trace `{t}` {why}");
    }
    warn_incomplete(loaded);
    // an option that would change nothing, by one rule: from the command line, refused; from the
    // environment or the config file, which may serve other runs, passed over with a warning (RC3
    // review: taken in silence). `--write-compress 1` is no compression, asked for or not.
    // (with no name in an object store at all, `object_part` says so)
    let protocols = aeiou::validate::protocols(&loaded.ast, !loaded.traces.is_empty());
    let sends_none = protocols.s3 && !loaded.ast.namespaces.values().any(|n| n.protocol == Some(aeiou::ast::Protocol::S3) && !n.input.unwrap_or(false));
    let no_input = !loaded.ast.namespaces.values().any(|n| n.input.unwrap_or(false));
    for (name, idle) in [
        ("write-compress", (a.write_compress != 1).then(|| aeiou::payload::no_ratio(loaded)).flatten()),
        ("on-certain-failure", (!loaded.ast.has_timeline()).then_some("the abstract has no timeline, whose certain failures it is for")),
        ("stale-window", (!loaded.ast.has_run_order()).then_some("the abstract has no timeline whose order follows the run, so no answer is judged")),
        ("max-gap", no_input.then_some("the abstract reads no input namespace")),
        ("object-part-mib", (sends_none && a.object_part_mib.is_some_and(|m| (aeiou::object::MIN_PART >> 20..=aeiou::object::MAX_PART >> 20).contains(&m))).then_some("the abstract writes to no object store, and parts are an upload's")),
    ] {
        let Some(why) = idle else { continue };
        if layers.typed(name) {   // what the lock says of a typed value comes first
            match name {
                "write-compress" => case_holds(a.case.as_ref(), "write_compress", &a.write_compress, Some(1), "")?,
                "stale-window" => case_holds(a.case.as_ref(), "stale_window", &a.stale_window, Some(60.0), "")?,
                _ => {}
            }
        }
        if layers.typed(name) && name != "write-compress" {
            aeiou::usage!("--{name}: {why}");
        }
        if layers.pass_over(name, why) {
            let case = a.case.as_ref();
            match name {
                "write-compress" => a.write_compress = case_value(case, "write_compress", None, Some(1))?.unwrap_or(1),
                "on-certain-failure" => a.on_certain_failure = "stop".into(),
                "stale-window" => a.stale_window = case_value(case, "stale_window", None, Some(60.0))?.unwrap_or(60.0),
                "max-gap" => a.max_gap = None,
                _ => a.object_part_mib = None,
            }
        }
        if name == "write-compress" && a.write_compress != 1 {
            aeiou::usage!("--write-compress {}: {why}{}", a.write_compress, layers.from(&[name]));
        }
    }
    // the lock's judgement of the identity options a lower layer may give, now that what this run
    // passes over is gone (RC5 review: a cluster's value the run could not use was refused, as if typed)
    let case = a.case.as_ref();
    for (name, given) in [("write_compress", layers.given("write-compress")), ("stale_window", layers.given("stale-window")), ("time_scale", layers.given("time-scale")), ("rank_rotate", layers.given("rank-rotate"))] {
        if !given {
            continue;
        }
        let from = layers.from(&[&name.replace('_', "-")]);
        match name {
            "write_compress" => case_holds(case, name, &a.write_compress, Some(1), &from)?,
            "stale_window" => case_holds(case, name, &a.stale_window, Some(60.0), &from)?,
            "time_scale" => case_holds(case, name, &a.time_scale, Some(1.0), &from)?,
            _ => case_holds(case, name, &a.rank_rotate, Some(0), &from)?,
        }
    }
    // a workload has one id: a value that scales or rotates nothing is the default (or the lock's),
    // said and not refused, `--time-scale 0` being given to any abstract to run its I/O back to back
    // (RC5 review: each gave another workload id to the same run). A lock's own value is the lock's.
    let compute = !loaded.traces.is_empty() || loaded.ast.any_node(&|n| matches!(n, aeiou::ast::Node::Compute { .. }));
    let still = a.time_scale;
    if !compute && layers.given("time-scale") {
        a.time_scale = case_value(a.case.as_ref(), "time_scale", None, Some(1.0))?.unwrap_or(1.0);
        if a.time_scale != still {
            layers.warnings.push(format!("--time-scale {still} changes nothing: the abstract has no compute to scale; the run is the workload at {}", a.time_scale));
        }
    }
    if layers.given("rank-rotate") {
        if a.ranks == 1 && a.rank_rotate != 0 {
            layers.warnings.push(format!("--rank-rotate {} changes nothing: one host has no other's range to run", a.rank_rotate));
        }
        a.rank_rotate = a.rank_rotate.rem_euclid(a.ranks);
    }
    for name in a.hooks.keys() {
        if !loaded.ast.any_node(&|n| matches!(n, aeiou::ast::Node::Hook { name: h, .. } if h == name)) {
            aeiou::usage!("--hook {name}: the abstract calls out no hook `{name}`");
        }
    }
    if let Some(c) = &a.case {
        case_layer(c, &mut cfg, loaded)?;
    }
    let endpoints = aeiou::endpoint::Endpoints::parse(&loaded.ast, &a.endpoints).map_err(|e| placed_by(e, layers))?;
    endpoints.datasets_apart(&loaded.ast, Some(&a.root))?;
    let used = aeiou::validate::protocols(&loaded.ast, !loaded.traces.is_empty());
    if !used.posix {
        let why = "every dataset and namespace is `protocol: s3`";
        pass_over(layers, "iowq-max-workers", &mut a.iowq_max_workers, false, why);
        pass_over(layers, "sqpoll", &mut a.sqpoll, false, why);
        pass_over_flag(layers, "sqpoll-shared", &mut a.sqpoll_shared, false, why);
        pass_over_flag(layers, "defer-taskrun", &mut a.defer_taskrun, false, why);
        pass_over_flag(layers, "coop-taskrun", &mut a.coop_taskrun, false, why);
        pass_over(layers, "aio-depth", &mut a.aio_depth, false, why);
        pass_over(layers, "mmap-mode", &mut a.mmap_mode, false, why);
        pass_over(layers, "mmap-consume", &mut a.mmap_consume, false, why);
    }
    // an option for a protocol the abstract has no names on would change nothing: refused
    if !used.posix {
        let given: Vec<&str> = [
            ("posix", a.posix.is_some()),
            ("cache", a.cache.is_some()),
            ("iowq-max-workers", a.iowq_max_workers.is_some()),
            ("sqpoll", a.sqpoll.is_some() || a.sqpoll_shared),
            ("defer-taskrun", a.defer_taskrun),
            ("coop-taskrun", a.coop_taskrun),
            ("aio-depth", a.aio_depth.is_some()),
            ("mmap-mode", a.mmap_mode.is_some()),
            ("mmap-consume", a.mmap_consume.is_some()),
        ]
        .into_iter()
        .filter_map(|(n, g)| g.then_some(n))
        .collect();
        if !given.is_empty() {
            let flags: Vec<String> = given.iter().map(|n| format!("--{n}")).collect();
            aeiou::usage!("{}: POSIX options, and every dataset and namespace is `protocol: s3`{}", flags.join(", "), layers.from(&given));
        }
    }
    if !used.s3 && a.s3.is_some() {
        aeiou::usage!("--s3: no dataset or namespace is `protocol: s3`{}", layers.from(&["s3"]));
    }
    let declared = aeiou::backend::declared(&loaded.ast)?;
    let backend = run_backend(a.posix.as_deref(), a.cache.as_deref(), declared)?;
    if backend.api == Api::Mmap {
        // an open's own O_DIRECT, which a mapping cannot carry out, refused as --cache direct is
        // (FS_API_SWEEP.md S-24)
        let traced = loaded.traces.iter().flat_map(|(name, tf)| tf.opens.iter().filter(|o| o.direct).map(move |o| format!("trace `{name}`: {}", o.path)));
        if let Some(at) = loaded.direct_opens.iter().cloned().chain(traced).next() {
            aeiou::usage!("--posix mmap: the abstract opens with DIRECT ({at}), and its reads would be page faults on a mapping, through the page cache{}", layers.from(&["posix"]));
        }
    }
    let declared_s3 = aeiou::backend::declared_s3(&loaded.ast)?;
    let s3 = if used.s3 { run_s3(a.s3.as_deref(), declared_s3)? } else { S3Api::Blocking };
    if used.posix && used.s3 && backend.event_loop() != s3.event_loop() {
        aeiou::usage!(
            "--posix {} with --s3 {}: one is event-driven and the other a thread per actor; a run with both protocols takes APIs of one kind until a traced application shows the mix (DESIGN_REVIEW.md §3.65){}",
            backend.api.name(),
            s3.name(),
            layers.from(&["posix", "s3"])
        );
    }
    let event_loop = backend.event_loop() || s3.event_loop();
    // a timeline's lanes are issued at their planned times by the executor (`exec.rs`, brief
    // item 72 (7)): a task a lane on the event loops, a thread a live lane under the blocking backends
    // a ceiling on lanes the abstract does not have: from a lower layer, passed over; from the
    // command line, refused, as the event-loop knobs are
    // so too where every timeline is of run order, whose lanes have no lag (`Ast::has_lag`)
    let no_lag = if loaded.ast.has_timeline() { "every timeline of the abstract is `order: \"run\"`, whose plan holds the run's waits, so its lanes have none" } else { "the abstract has no timeline" };
    pass_over(layers, "lag-ceiling", &mut a.lag_ceiling, loaded.ast.has_lag(), no_lag);
    if a.lag_ceiling.is_some() && !loaded.ast.has_lag() {
        aeiou::usage!("--lag-ceiling bounds a timeline's lanes' lag; {no_lag}{}", layers.from(&["lag-ceiling"]));
    }
    if !a.expect_dataset_ids.is_empty() && loaded.ast.datasets.is_empty() {
        aeiou::usage!("--expect-dataset-id: the abstract has no dataset, so there is no id to check");
    }
    pass_over_flag(layers, "series", &mut a.series, loaded.ast.has_timeline(), "the abstract has no timeline");
    if a.series && !loaded.ast.has_timeline() {
        aeiou::usage!("--series writes a timeline's seconds; the abstract has no timeline{}", layers.from(&["series"]));
    }
    // a timeline of run order (contract 0.30): its run writes the log of its order to the
    // run's directory, or does not start
    if loaded.ast.has_run_order() && a.results.is_none() {
        aeiou::usage!("{}: a timeline whose order follows the run (`order: run`) is run with --results PREFIX, where the log of its order is written: a run that leaves no log of its order cannot be checked", a.abstract_path.display());
    }
    if loaded.ast.has_timeline() {
        if used.s3 {
            bail!("{}: a `timeline` with an object namespace is not run yet (brief item 72 (7))", a.abstract_path.display());
        }
        if a.time_scale != 1.0 {
            aeiou::usage!("--time-scale {}: a timeline's planned clock is the workload, so it runs at 1{}", a.time_scale, layers.from(&["time-scale"]));
        }
    }
    // the rules froze every identity option: an API the lock does not name is the abstract's
    if let Some(c) = a.case.as_ref().filter(|c| c.lock.identity_frozen) {
        for (name, got, want, on) in [("posix", backend.api.name(), declared.api.name(), used.posix), ("cache", backend.cache.name(), declared.cache.name(), used.posix), ("s3", s3.name(), declared_s3.name(), used.s3)] {
            if on && !c.run.run.contains_key(name) && got != want {
                aeiou::usage!("--{name} {got}: the lock {} freezes every identity option, {name} at the abstract's {want}", c.lock.name);
            }
        }
    }
    {
        let api = backend.api.name();
        let no_ring = format!("--posix {api} has no ring");
        pass_over(layers, "iowq-max-workers", &mut a.iowq_max_workers, backend.uring(), &no_ring);
        pass_over(layers, "sqpoll", &mut a.sqpoll, backend.uring(), &no_ring);
        pass_over_flag(layers, "sqpoll-shared", &mut a.sqpoll_shared, backend.uring(), &no_ring);
        pass_over_flag(layers, "defer-taskrun", &mut a.defer_taskrun, backend.uring(), &no_ring);
        pass_over_flag(layers, "coop-taskrun", &mut a.coop_taskrun, backend.uring(), &no_ring);
        pass_over(layers, "aio-depth", &mut a.aio_depth, backend.libaio(), &format!("--posix {api} has no AIO context"));
        pass_over(layers, "threads", &mut a.threads, event_loop, "this run has one thread per actor");
        pass_over(layers, "mmap-mode", &mut a.mmap_mode, backend.mmap(), &format!("--posix {api} maps nothing"));
        pass_over(layers, "mmap-consume", &mut a.mmap_consume, backend.mmap(), &format!("--posix {api} maps nothing"));
        // the block shows what a default comes to
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        layers.show_default("threads", if event_loop { format!("{cores} (one per core, at most one per actor instance)") } else { "one per actor".into() });
        if backend.libaio() {
            layers.show_default("aio-depth", aeiou::aio::DEPTH.to_string());
        }
        if backend.mmap() {
            layers.show_default("mmap-mode", MmapMode::default().name().to_string());
            layers.show_default("mmap-consume", MmapConsume::default().name().to_string());
        }
    }
    let a: &RunOptions = a;
    let mut miss = Missing::new();
    needs(&mut miss, layers, a, if a.series { &["series"] } else { &[] }, a.sqpoll_shared);
    miss.check()?;
    if a.defer_taskrun && a.sqpoll.is_some() {
        aeiou::usage!("--defer-taskrun and --sqpoll exclude each other{}", layers.from(&["defer-taskrun", "sqpoll"]));
    }
    if a.coop_taskrun && a.sqpoll.is_some() {
        aeiou::usage!("--coop-taskrun and --sqpoll exclude each other{}", layers.from(&["coop-taskrun", "sqpoll"]));
    }
    let object_threads = object_engine(&endpoints, a.object_threads, layers)?;
    let object_part = object_part(&endpoints, a.object_part_mib, layers)?;
    let expect_fingerprint = match &a.expect_fingerprint {
        None => None,
        Some(h) => Some(hash_of("--expect-fingerprint", h)?),
    };
    let expect_demand = match &a.expect_demand {
        None => None,
        Some(h) => Some(hash_of("--expect-demand", h)?),
    };
    if expect_demand.is_some() && !loaded.ast.has_demand() {
        aeiou::usage!("--expect-demand checks the demand a timeline states; the abstract has no `demand`");
    }
    if let Some(x) = a.expect_dataset_ids.iter().find(|x| x.len() != 64 || !x.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))) {
        aeiou::usage!("--expect-dataset-id {x}: not a dataset id (64 lowercase hex digits, as the manifest and the run's dataset line print it)");
    }
    let uring = UringOpts { iowq_max_workers: a.iowq_max_workers.unwrap_or(0), sqpoll_idle_ms: a.sqpoll, sqpoll_shared: a.sqpoll_shared, defer_taskrun: a.defer_taskrun, coop_taskrun: a.coop_taskrun };
    if uring.any() && !backend.uring() {
        // the knobs set, by name, and where each came from
        let given: Vec<&str> = [
            ("iowq-max-workers", a.iowq_max_workers.is_some()),
            ("sqpoll", a.sqpoll.is_some()),
            ("sqpoll-shared", a.sqpoll_shared),
            ("defer-taskrun", a.defer_taskrun),
            ("coop-taskrun", a.coop_taskrun),
        ]
        .into_iter()
        .filter_map(|(n, g)| g.then_some(n))
        .collect();
        let flags: Vec<String> = given.iter().map(|n| format!("--{n}")).collect();
        aeiou::usage!("{} {} io_uring {}; --posix {} has no ring{}", flags.join(", "), if given.len() == 1 { "is an" } else { "are" }, if given.len() == 1 { "knob" } else { "knobs" }, backend.api.name(), layers.from(&given));
    }
    uring.check().map_err(|e| usage::err(format!("{e}{}", layers.from(&["sqpoll", "sqpoll-shared", "defer-taskrun", "coop-taskrun", "iowq-max-workers"]))))?;
    if a.aio_depth.is_some() && !backend.libaio() {
        aeiou::usage!("--aio-depth is a libaio knob; --posix {} has no AIO context{}", backend.api.name(), layers.from(&["aio-depth"]));
    }
    if a.aio_depth == Some(0) {
        aeiou::usage!("--aio-depth 0: a context needs room for a request{}", layers.from(&["aio-depth"]));
    }
    if a.threads.is_some() && !event_loop {
        aeiou::usage!("--threads sets the event-loop threads of --posix io_uring and libaio and --s3 async; this run has one thread per actor{}", layers.from(&["threads"]));
    }
    let mmap = match &a.mmap_mode {
        None => MmapMode::default(),
        Some(_) if !backend.mmap() => aeiou::usage!("--mmap-mode is an mmap knob; --posix {} maps nothing{}", backend.api.name(), layers.from(&["mmap-mode"])),
        Some(m) => MmapMode::parse(m).ok_or_else(|| usage::err(format!("--mmap-mode {m}: not one of fault, populate, willneed{}", layers.from(&["mmap-mode"]))))?,
    };
    let mmap_consume = match &a.mmap_consume {
        None => MmapConsume::default(),
        Some(_) if !backend.mmap() => aeiou::usage!("--mmap-consume is an mmap knob; --posix {} maps nothing{}", backend.api.name(), layers.from(&["mmap-consume"])),
        Some(c) => MmapConsume::parse(c).ok_or_else(|| usage::err(format!("--mmap-consume {c}: not one of touch, copy{}", layers.from(&["mmap-consume"]))))?,
    };
    cfg.check_sets(&loaded.ast.name, &loaded.sha256)?;
    // --subset: the corpora's manifests first, since each count run is rounded up from the
    // count asked to whole directories of the corpus at the root, before the model is built
    let subsets = if a.subset {
        let mut s = run::subsets(loaded, &cfg, &(a.root.as_path(), &endpoints))?;
        if !s.iter().any(|s| s.run < s.corpus) {
            aeiou::usage!(
                "--subset: no dataset is run smaller than its corpus{}",
                if s.is_empty() { String::new() } else { format!(" ({} round(s) up to the whole corpus)", s.iter().map(|s| s.describe()).collect::<Vec<_>>().join("; ")) }
            );
        }
        for s in &s {
            cfg.overrides.retain(|(k, _)| *k != s.param);
            cfg.overrides.push((s.param.clone(), s.run.to_string()));
        }
        if let Some(e) = layers.entries.iter_mut().find(|e| e.name == "subset") {
            e.shown = s.iter().map(|s| format!("{}: {}", s.name, s.describe())).collect::<Vec<_>>().join("; ");
        }
        // one rounded up to its whole corpus is that corpus: no subset
        s.retain(|s| s.run < s.corpus);
        s
    } else {
        Vec::new()
    };
    let layers: &Layers = layers;
    // the run's identity first, so the report of a run that fails a check still says which run,
    // the storage's own among them (a dataset not there to report its st_blksize)
    doc.set("abstract", serde_json::json!({"name": loaded.ast.name, "sha256": loaded.sha256}));
    doc.set("seed", serde_json::json!(cfg.seed));
    // resolved once: again below only where the storage reports a parameter (contract 0.11)
    let early = Params::new(&loaded.ast, &cfg);
    let sc = early.as_ref().map_or_else(|_| aeiou::eval::Scale { replicas: cfg.replicas, hosts: cfg.hosts.max(1), ..Default::default() }, |p| p.scale);
    doc.set("replicas", serde_json::json!(sc.replicas));
    doc.set("tp", serde_json::json!(sc.tp));
    doc.set("pp", serde_json::json!(sc.pp));
    doc.set("gpus", serde_json::json!(sc.gpus()));
    if let Some(c) = a.case.as_ref().filter(|c| !c.lock.attributes.is_empty()) {
        doc.set("attributes", serde_json::Value::Object(c.lock.attributes.iter().map(|(k, v)| (k.clone(), serde_json::json!(v))).collect()));
    }
    doc.set("host", serde_json::json!(run::hostname()));
    doc.set("rank", serde_json::json!(a.rank));
    doc.set("ranks", serde_json::json!(a.ranks));
    doc.set("layers", layers.json());
    let mut out = stdout();
    writeln!(out, "abstract {}  sha256 {}", loaded.ast.name, loaded.sha256)?;
    layers.print(&mut out)?;
    // the values the storage reports (contract 0.11), read before the model is built
    let reported = run::st_blksize(loaded, &cfg, &(a.root.as_path(), &endpoints))?;
    cfg.st_blksize = reported.iter().map(|(k, (n, _))| (k.clone(), *n)).collect();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let params: &'static Params = Box::leak(Box::new(if reported.is_empty() { early? } else { Params::new(&loaded.ast, cfg)? }));
    // its parameter-only subexpressions folded once (brief item 94): the runner's copy
    let lowered: &'static aeiou::ast::Ast = Box::leak(Box::new(aeiou::lower::lowered(&loaded.doc, &loaded.ast, cfg, params)?));
    let model = Box::leak(Box::new(build_model(lowered, cfg, params)?));
    model.traces = loaded.traces.clone();
    // a subset reads its corpus's inventory no further than a corpus of its count's would end
    // (DESIGN_REVIEW §3.73 item 5)
    for s in &subsets {
        model.cap_inventory(&s.name);
    }
    doc.set("params", payload::params_json(&loaded.doc, cfg, params)?);
    doc.set("storage_reported", storage_reported(&loaded.ast, cfg));
    // each protocol's API, null for a protocol the abstract has no names on
    doc.set("posix", serde_json::json!(used.posix.then(|| backend.api.name())));
    doc.set("cache", serde_json::json!(used.posix.then(|| backend.cache.name())));
    doc.set("s3", serde_json::json!(used.s3.then(|| s3.name())));
    doc.set("posix_declared", serde_json::json!(used.posix.then(|| declared.api.name())));
    doc.set("cache_declared", serde_json::json!(used.posix.then(|| declared.cache.name())));
    doc.set("s3_declared", serde_json::json!(used.s3.then(|| declared_s3.name())));
    doc.expected_fingerprint = expect_fingerprint;
    let view = match &a.case {
        Some(c) => {
            let id = Identity { seed: cfg.seed, backend, s3, write_compress: a.write_compress, time_scale: a.time_scale, rank_rotate: a.rank_rotate, stale_window: a.stale_window };
            let view = case_view(c, &loaded.ast, cfg, &payload::params_json(&loaded.doc, cfg, params)?, id.json(&loaded.ast, used, &c.run));
            doc.set("case", view.json.clone());
            expect_id(&a.run.shape, &view)?;
            Some(view)
        }
        None => None,
    };

    writeln!(out, "seed {}  {}  params: {}", cfg.seed, aeiou::case::shape_line(params.scale, a.case.as_ref().map(|c| &c.lock)), params_line(cfg))?;
    if let Some(line) = storage_line(&loaded.ast, cfg, |of| reported.get(of).map_or("", |r| r.1)) {
        writeln!(out, "{line}")?;
    }
    for w in model.datasets.iter().filter_map(|d| d.cut_to_slot()) {
        writeln!(out, "{w}")?;
    }
    let mut known = std::collections::BTreeMap::new();
    if let (Some(c), Some(view)) = (&a.case, &view) {
        for line in &view.lines {
            writeln!(out, "{line}")?;
        }
        // the constraints known at resolve, before anything else: one that fails is an invalid run
        known = resolve_facts_of(c, model)?;
        aeiou::case::check_span_names(&c.lock, &loaded.ast.span_names())?;
        aeiou::case::check_count_names(&c.lock, &loaded.ast.count_names())?;
        aeiou::case::check_result_names(&c.lock, &loaded.ast)?;
        aeiou::case::check_param_names(&c.lock, &loaded.ast)?;
        judge_case(c, aeiou::case::When::Resolve, &known, &Default::default(), &mut out, doc)?;
        // the floor on ideal storage the case was checked against, copied for the driver (P7 (h)):
        // the shape's is at the lock's values, so a run of others has none (RC4)
        let floor = aeiou::case::floor(&c.lock, &c.dir, &loaded.sha256, sc.replicas);
        let other = if floor.is_some() { not_the_locks(c, loaded, cfg)? } else { Vec::new() };
        if !other.is_empty() {
            writeln!(out, "floor: none: shape.json's is at the lock's values, and this run's {} differs", other.join(", "))?;
        } else if let Some(f) = floor {
            let ch = &f["alpha_check"];
            if let (Some(m), Some(fl)) = (ch["measure"].as_str(), ch["floor_s"].as_f64()) {
                let fits = if ch["fits"] == true { "under" } else { "NOT under" };
                let at = match ch["seeds"].as_u64() {
                    Some(k) => format!("p{}'s {} % bound over {k} seeds pooled", ch["percentile"], ch["bound"]),
                    None => format!("p{}", ch["percentile"]),
                };
                writeln!(out, "floor: {m} {at} {fl:.3} s on ideal storage, {fits} alpha {} × the SLA's {} s (shape.json, checked in CI)", ch["alpha"], ch["threshold_s"])?;
            }
            doc.set("floor", f);
        }
    }
    let apis = |b: BackendKind, s: S3Api| -> String {
        let mut parts = Vec::new();
        if used.posix {
            parts.push(b.describe());
        }
        if used.s3 {
            parts.push(format!("s3 {}", s.name()));
        }
        parts.join("  ")
    };
    if (used.posix && backend != declared) || (used.s3 && s3 != declared_s3) {
        writeln!(out, "{} is not the abstract's ({}): the storage sees another workload, and this run is not comparable with runs of the abstract as declared", apis(backend, s3), apis(declared, declared_s3))?;
    }
    writeln!(out, "{}  root {}{}", apis(backend, s3), a.root.display(), if uring.any() {
        format!("  io_uring knobs: {}", uring.describe())
    } else if backend.mmap() {
        format!("  mmap mode: {}  consume: {}", mmap.name(), mmap_consume.name())
    } else {
        String::new()
    })?;
    for line in endpoints.lines(&a.root) {
        writeln!(out, "{line}")?;
    }
    if let Some(line) = object_line(object_threads) {
        writeln!(out, "{line}  part {} MiB", object_part.unwrap_or(0))?;
    }
    if let Some(n) = object_threads {
        doc.set("object_threads", serde_json::json!(n));
    }
    if let Some(n) = object_part {
        doc.set("object_part_mib", serde_json::json!(n));
    }

    let checks = run::check_datasets_subset(loaded, cfg, &(a.root.as_path(), &endpoints), &subsets)?;
    for c in &checks {
        if !a.expect_dataset_ids.is_empty() && !a.expect_dataset_ids.iter().any(|x| *x == c.id) {
            bail!("dataset `{}` id {} is not among --expect-dataset-id", c.name, c.id);
        }
        writeln!(
            out,
            "dataset {} at {}/: id {}  payload {} {} dedupe {} compress {}{}",
            c.name,
            c.root,
            c.id,
            c.payload.generator,
            c.payload.version,
            c.payload.dedupe,
            c.payload.compress,
            c.files.map(|n| format!("  ({n} files)")).unwrap_or_default()
        )?;
        if let Some(s) = &c.subset {
            writeln!(out, "  subset: {}", s.describe())?;
            writeln!(out, "  subset: {}", run::SUBSET_AGE)?;
        }
    }
    // the `trace` nodes (`DESIGN_REVIEW.md` §3.58): V16 with the resolved counts, and what
    // each file is, before any host is kept waiting; the paths under --root are checked
    // with the namespaces below
    let traces: Vec<&Arc<aeiou::trace::TraceFile>> = {
        let mut v: Vec<_> = loaded.traces.values().collect();
        v.sort_by(|x, y| x.name.cmp(&y.name));
        v
    };
    if !traces.is_empty() {
        let counts = aeiou::vm::actor_counts(model)?;
        aeiou::trace::check_counts(&loaded.ast, &loaded.traces, &counts)?;
        for t in &traces {
            writeln!(out, "trace {}: {} line(s) on {} lane(s), {} open(s), {} path(s) created; sha256 {}; never CLOSED", t.name, t.lines.len(), t.lanes(), t.opens.len(), t.header.made(), &t.sha256[..16])?;
        }
    }
    doc.set("traces", serde_json::json!(traces.iter().map(|t| serde_json::json!({"file": t.name, "sha256": t.sha256, "lanes": t.lanes(), "lines": t.lines.len(), "ops": t.ops, "opens": t.opens.len(), "creates": t.header.made(), "notes": t.header.notes})).collect::<Vec<_>>()));
    // the measured groups one instance of the whole run has: a window of one is lost with it
    let counts: std::collections::BTreeMap<&str, i64> = aeiou::vm::actor_counts(model)?.into_iter().collect();
    let alone = |m: &str| a.ranks == 1 && loaded.ast.measurers(m, &|k| counts.get(k).copied().unwrap_or(0)) == (1, true);
    let opts = RunOpts {
        root: a.root.clone(),
        endpoints: endpoints.clone(),
        backend,
        s3,
        buffer_bytes: a.buffer_mib.max(1) << 20,
        threads: a.threads.unwrap_or(0),
        write_compress: a.write_compress,
        time_scale: a.time_scale.max(0.0),
        stale_window_ns: (a.stale_window * 1e9).round() as i64,
        uring,
        mmap,
        mmap_consume,
        aio_depth: a.aio_depth.unwrap_or(0),
        clean_namespaces: a.clean_namespaces,
        expect_fingerprint,
        expect_demand,
        expect_dataset_ids: a.expect_dataset_ids.clone(),
        rank: a.rank,
        ranks: a.ranks,
        rank_rotate: a.rank_rotate,
        max_gap: a.max_gap,
        require_cold: a.require_cold,
        drop_caches: a.drop_caches,
        timeline: aeiou::exec::TimelineOpts {
            keep_going: a.on_certain_failure == "continue",
            lag_ceiling_ns: a.lag_ceiling.map(|s| (s * 1e9).round() as i64),
            watches: a.case.as_ref().map(|c| aeiou::case::watches(&c.lock, &alone)).unwrap_or_default(),
            series: a.series,
            // set once the run's directory is known (`results_gate`)
            series_file: None,
            order_log: None,
        },
    };
    let (lo, hi) = run::gpu_range(cfg.replicas, opts.ranks, opts.rank, opts.rank_rotate);
    writeln!(out, "host {}  rank {} of {}  rotate {}  gpu ids [{lo}, {hi})", run::hostname(), opts.rank, opts.ranks, opts.rank_rotate)?;

    // the limits, before any other host is kept waiting: soft limits raised to the hard ones,
    // the estimated open files and threads against them
    let loops = if opts.event_loop() { run::loop_count(model, &opts)? } else { 0 };
    let limits = aeiou::limits::check(model, &opts, loops, a.ignore_limits)?;
    for line in limits.lines() {
        writeln!(out, "{line}")?;
    }
    for p in limits.problems() {
        writeln!(out, "limits: IGNORED: {p}")?;
    }

    doc.set(
        "options",
        serde_json::json!({
            "root": a.root.to_string_lossy(),
            "endpoints": endpoints.json(),
            "threads": a.threads,
            "buffer_bytes": opts.buffer_bytes,
            "write_compress": opts.write_compress,
            "time_scale": opts.time_scale,
            "stale_window": a.stale_window,
            "hooks": (!a.hooks.is_empty()).then(|| aeiou::hook::public(&aeiou::hook::identity(&a.hooks))),
            "io_uring": backend.uring().then_some(&opts.uring),
            "aio_depth": a.aio_depth,
            "mmap_mode": (backend.mmap()).then(|| mmap.name()),
            "mmap_consume": (backend.mmap()).then(|| mmap_consume.name()),
            "clean_namespaces": a.clean_namespaces,
            "rank_rotate": a.rank_rotate,
            "max_gap": a.max_gap,
            "require_cold": a.require_cold,
            "drop_caches": a.drop_caches,
            "ignore_limits": a.ignore_limits,
            "ignore_space": a.ignore_space,
        }),
    );
    doc.set("gpu_ids", serde_json::json!([lo, hi]));
    // the state at time zero (contract 0.38, brief item 59): each host checks the roots it sees
    // before it connects, so its fills go in the identity every host must share
    let state_roots = aeiou::state::check(loaded, cfg, model, &aeiou::state::Place { root: &opts.root, endpoints: &opts.endpoints, writers: 1, compress: opts.write_compress }, a.ranks, a.rank, a.rank_rotate)?;
    let state_fills = aeiou::state::fills(&state_roots);
    let _ = STATE_ROOTS.set(state_roots);
    let facts = run::host_facts();
    doc.set("facts", facts.clone());
    let datasets: Vec<serde_json::Value> = checks.iter().map(|c| serde_json::json!({"name": c.name, "root": c.root, "id": c.id, "payload": c.payload, "files": c.files, "subset": c.subset.as_ref().map(|s| s.json())})).collect();
    doc.set("datasets", serde_json::json!(datasets));
    doc.set("limits", serde_json::json!({"checked": limits, "ignored": limits.problems()}));

    // several hosts: rank 0 listens, every rank connects and has its configuration checked
    // before anything else happens; a host that fails later tells the others through it
    let participants = run::participants(model, &opts)?;
    let aborted = Arc::new(AtomicBool::new(false));
    let server = match &a.coordinator {
        Some(addr) if a.ranks > 1 && a.rank == 0 => {
            // with --results, every host is given the run's directory and rank 0's token there
            // with `Welcome`, to read back before it is ready (`aeiou::results`)
            let s = Server::start_held(addr, a.ranks)?;
            let given = match RUN_DIR.get() {
                Some(dir) => serde_json::json!({"results": {"dir": dir, "token": aeiou::results::write_token(dir).inspect_err(|e| refuse(&s, e))?}}),
                None => serde_json::Value::Null,
            };
            s.welcome(given);
            writeln!(out, "{}", s.listening())?;
            out.flush()?;
            Some(s)
        }
        _ => None,
    };
    let (coord, tcp): (Arc<dyn Coordinator>, Option<Arc<Tcp>>) = match &a.coordinator {
        Some(addr) if a.ranks > 1 => {
            let dataset_ids: Vec<&str> = checks.iter().map(|c| c.id.as_str()).collect();
            let mut identity = serde_json::json!({
                (aeiou::coord::VERSION): env!("CARGO_PKG_VERSION"),
                "ast_sha256": loaded.sha256,
                "seed": cfg.seed,
                "replicas": cfg.replicas, "tp": params.scale.tp, "pp": params.scale.pp, "gpus": params.scale.gpus(),
                "params": payload::params_json(&loaded.doc, cfg, params)?,
                "dataset_ids": dataset_ids,
                "posix": backend.api.name(),
                "cache": backend.cache.name(),
                "s3": s3.name(),
                "mmap_mode": mmap.name(),
                "mmap_consume": mmap_consume.name(),
                "rank_rotate": a.rank_rotate,
                "time_scale": opts.time_scale,
                "stale_window": a.stale_window,
                "write_compress": a.write_compress,
                "drop_caches": a.drop_caches,
                "state_fills": state_fills,
            });
            // contract 0.41: the hooks bound, only where any are, so no other identity moves
            if !a.hooks.is_empty() {
                identity["hooks"] = aeiou::hook::identity(&a.hooks);
            }
            // the hash shown is of what may be shown: no secret can be guessed against it
            let mut shown = identity.clone();
            if !a.hooks.is_empty() {
                shown["hooks"] = aeiou::hook::public(&identity["hooks"]);
            }
            let hash = aeiou::canon::sha256_hex(&shown);
            let t = Arc::new(Tcp::connect(addr, a.rank, a.ranks, &run::hostname(), &identity, &layers.json(), &participants, aborted.clone()).inspect_err(|e| server.iter().for_each(|s| refuse(s, e)))?);
            writeln!(out, "coordinator {}: connected as rank {} of {}  identity {}…", t.addr, a.rank, a.ranks, &hash[..16])?;
            (t.clone(), Some(t))
        }
        _ => (Arc::new(Local::new(&participants)), None),
    };
    *RUN_STOP.lock().unwrap_or_else(|p| p.into_inner()) = Some((coord.clone(), aborted.clone()));
    aeiou::object::stop_with(aborted.clone());
    let mut opts = opts;
    // a refusal here reaches the other hosts as any failure of the run does, below
    let r = (|| -> Result<()> {
        if let Some(t) = &tcp {
            results_given(a, t)?;
        }
        if let Some(dir) = RUN_DIR.get() {
            opts.timeline.order_log = loaded.ast.has_run_order().then(|| dir.join("order"));
            if let Some(o) = &opts.timeline.order_log {
                // there though no instance here has an op to log, so the run can be replayed
                std::fs::create_dir_all(o).with_context(|| format!("the order log {}", o.display()))?;
            }
            opts.timeline.series_file = a.series.then(|| dir.join(format!("rank-{}.series.jsonl", a.rank)));
            if let Some(f) = &opts.timeline.series_file {
                // a place the series cannot be written is found before the run
                std::fs::File::create(f).with_context(|| format!("--series: {}", f.display()))?;
            }
        }
        run_connected(a, loaded, cfg, model, opts, coord, aborted, tcp.as_deref(), server.as_ref(), &mut out, doc, known)
    })();
    if let Err(e) = &r {
        // rank 0's own failure goes to every host from its server, under the state lock, before
        // this process can exit (a `Stop` its client sent might not be read in time; a gate
        // constraint is refused here); another host's goes through the coordinator (a no-op
        // after a Stop)
        if let Some(s) = &server {
            refuse(s, e);
        }
        if let Some(t) = &tcp {
            t.stop(&format!("{e:#}"));
        }
    }
    r
}

/// Rank 0 goes no further: every host hears why, one that has not connected yet too.
fn refuse(s: &Server, e: &anyhow::Error) {
    s.refuse(&format!("{e:#}"), || run::stop_signal().is_some());
}

/// A host other than rank 0 takes the run's directory rank 0 made, given with `Welcome`, and
/// reads rank 0's token there: the directory is shared only if it finds it. Every host gives
/// --results or none does.
fn results_given(a: &RunOptions, t: &Tcp) -> Result<()> {
    let given = &t.welcome["results"];
    match (a.rank, &a.results, given.is_null()) {
        (0, _, _) | (_, None, true) => Ok(()),
        (_, Some(_), true) => bail!("--results: rank 0 was not given --results, so it made no run directory; give every host --results or none"),
        (_, None, false) => bail!("rank 0 was given --results and this host was not; give every host --results or none"),
        (_, Some(_), false) => {
            let dir = PathBuf::from(given["dir"].as_str().unwrap_or_default());
            aeiou::results::check_token(&dir, given["token"].as_str().unwrap_or_default(), &run::hostname())?;
            tee_to(&dir, &format!("rank-{}.txt", a.rank))
        }
    }
}

/// The file systems of the names' own directories that are not that of where they were looked for,
/// `--root` or an endpoint: a link or a mount below it.
fn other_file_systems(ast: &aeiou::ast::Ast, opts: &RunOpts) -> Result<Vec<(String, aeiou::results::Below)>> {
    use aeiou::endpoint::Place;
    let mut by_base: std::collections::BTreeMap<(PathBuf, String), Vec<(String, PathBuf)>> = Default::default();
    let datasets = ast.datasets.keys().map(|n| Ok((format!("dataset `{n}`"), payload::dataset_root(ast, n)?)));
    let namespaces = ast.namespaces.keys().map(|n| Ok((format!("namespace `{n}`"), payload::namespace_root(ast, n)?)));
    for x in datasets.chain(namespaces).collect::<Result<Vec<_>>>()? {
        let (name, rel) = x;
        if opts.object(&rel).is_some() {
            continue;
        }
        let dir = opts.at(&rel);
        let base = match opts.endpoints.placed().iter().find(|p| p.store.is_none() && dir.starts_with(&p.dir)) {
            Some(p) => (p.dir.clone(), format!("--endpoint {}", p.names.join(","))),
            None => (opts.root.clone(), "--root".to_string()),
        };
        by_base.entry(base).or_default().push((name, dir));
    }
    Ok(by_base.into_iter().flat_map(|((base, what), used)| aeiou::results::below(&base, &used).into_iter().map(move |b| (what.clone(), b))).collect())
}

/// The roots of the storage under test this host uses: `--root`, unless the endpoints place every
/// name elsewhere, and each endpoint's directory (an object store's none, recorded as not probed).
fn sut_roots(ast: &aeiou::ast::Ast, opts: &RunOpts) -> Result<Vec<(String, Option<PathBuf>)>> {
    let mut v = if opts.endpoints.place_all(ast)? { Vec::new() } else { vec![("--root".to_string(), Some(opts.root.clone()))] };
    for p in opts.endpoints.placed() {
        v.push((format!("--endpoint {}", p.names.join(",")), p.store.is_none().then(|| p.dir.clone())));
    }
    Ok(v)
}

/// The gate's check of the space the run needs (`aeiou::space`): every host adds up what its own
/// instances write and checks the roots that are its alone (a state's, made so); rank 0 checks the
/// rest, which every host shares, over them all.
#[allow(clippy::too_many_arguments)]
fn space_gate(a: &RunOptions, ast: &aeiou::ast::Ast, model: &aeiou::eval::Model<'_>, opts: &RunOpts, stop: &AtomicBool, tcp: Option<&Tcp>, rounds: &aeiou::datagen::Rounds<'_>, out: &mut impl Write, doc: &mut aeiou::report::Doc) -> Result<()> {
    use aeiou::space::{self, Root};
    let roots = space::roots(ast)?;
    if roots.is_empty() {
        return Ok(());
    }
    let rels: Vec<String> = roots.keys().cloned().collect();
    let t0 = std::time::Instant::now();
    // a walk another host's failure ended says that failure, as the gate does (RC3); a signal's
    // own message is `run_cmd`'s
    let why = |e: anyhow::Error| tcp.filter(|_| stop.load(std::sync::atomic::Ordering::Relaxed)).and_then(|t| t.abort_reason()).map_or(e, |r| anyhow!("{r}"));
    // under --ignore-space nothing is walked, a budget spent before it begins; what this host
    // would have written is then what a host that does check knows it lacks
    let mine = if a.ignore_space {
        space::needs(model, &rels, a.ranks, a.rank, a.rank_rotate, stop, &|| true).map_err(why)?
    } else {
        writeln!(out, "space: walking the plan of this host's instances for what they write, {} s at most", space::WALK.as_secs())?;
        out.flush()?;
        space::needs(model, &rels, a.ranks, a.rank, a.rank_rotate, stop, &|| t0.elapsed() >= space::WALK).map_err(why)?
    };
    // whatever each was told to ignore: one round, always
    let mut hosts = vec![mine.clone()];
    if tcp.is_some() {
        for (_, d) in aeiou::state::Talk::round(rounds, serde_json::to_value(&mine)?)?.into_iter().filter(|(rank, _)| *rank != a.rank) {
            hosts.push(serde_json::from_value(d).context("what a host said it writes")?);
        }
    }
    if a.ignore_space {
        let (line, rows) = space::ignored(&roots);
        writeln!(out, "{line}")?;
        doc.set("space", serde_json::json!(rows));
        return Ok(());
    }
    let own = |rel: &str| STATE_ROOTS.get().is_some_and(|v| v.iter().any(|x| x.shared == Some(false) && x.dir == opts.path(rel)));
    let judged: Vec<Root> = roots
        .into_iter()
        .enumerate()
        .filter(|(_, (rel, _))| a.rank == 0 || own(rel))
        .map(|(i, (rel, names))| {
            let (need, extent) = space::over(&hosts[..if own(&rel) { 1 } else { hosts.len() }], i);
            Root { names, rel, need, extent }
        })
        .collect();
    let (lines, rows) = space::check(&judged, opts, ast.has_run_order())?;
    for line in lines {
        writeln!(out, "{line}")?;
    }
    let written = dryrun::human_bytes(mine.needs.iter().map(|n| n.written).sum());
    let took = t0.elapsed();
    if mine.extent.all() {
        writeln!(out, "space: this host's instances write {written} (the walk took {took:.2?})")?;
    } else {
        writeln!(out, "space: this host's instances write at least {written}: {} of {} walked whole when the walk's {} s were up", mine.extent.whole, mine.extent.of, space::WALK.as_secs())?;
    }
    doc.set("space", serde_json::json!(rows));
    for said in model.writers.unsure() {
        writeln!(out, "{said}")?;
    }
    Ok(())
}

/// The gate's check of the run's directory on this host (`aeiou::results`): apart from every
/// root of the storage under test, and, with several hosts, this host's verdict in its ready
/// file for rank 0 to read before the gate opens.
fn results_gate(a: &RunOptions, ast: &aeiou::ast::Ast, opts: &RunOpts, out: &mut impl Write, doc: &mut aeiou::report::Doc) -> Result<()> {
    let Some(dir) = RUN_DIR.get() else { return Ok(()) };
    let mut roots = sut_roots(ast, opts)?;
    roots.extend(other_file_systems(ast, opts)?.into_iter().map(|(_, b)| (b.name, Some(b.path))));
    let v = aeiou::results::probe_apart(dir, &roots, &run::hostname(), a.rank)?;
    for w in v["warnings"].as_array().into_iter().flatten() {
        writeln!(out, "results: WARNING: {}", w.as_str().unwrap_or_default())?;
    }
    writeln!(out, "results {}: apart from the storage under test ({} root(s) checked)", dir.display(), v["roots"].as_array().map_or(0, |r| r.len()))?;
    if a.ranks > 1 {
        aeiou::results::write_ready(dir, a.rank, &v)?;
    }
    doc.set("results", serde_json::json!({"dir": dir.to_string_lossy(), "hosts": [v]}));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_connected(
    a: &RunOptions,
    loaded: &'static aeiou::Loaded,
    cfg: &'static Config,
    model: &'static aeiou::eval::Model<'static>,
    opts: RunOpts,
    coord: Arc<dyn Coordinator>,
    aborted: Arc<AtomicBool>,
    tcp: Option<&Tcp>,
    server: Option<&Server>,
    out: &mut impl Write,
    doc: &mut aeiou::report::Doc,
    mut known: std::collections::BTreeMap<String, aeiou::case::Num>,
) -> Result<()> {
    let ns_checks = run::check_input_namespaces(loaded, cfg, &opts, &opts)?;
    let inputs: Vec<serde_json::Value> = ns_checks
        .iter()
        .map(|c| {
            serde_json::json!({
                "names": c.names,
                "root": c.root,
                "writer_abstract": c.writer_abstract,
                "writer_sha256": c.writer_sha256,
                "writer_hosts": c.writer_hosts,
                "gap_s": c.gap,
                "same_host": c.same_host,
            })
        })
        .collect();
    doc.set("input_namespaces", serde_json::json!(inputs));
    for c in &ns_checks {
        writeln!(
            out,
            "input namespace(s) {} at {}/: written by `{}` ({}…) on {}, finished {:.1} s ago{}",
            c.names.join(", "),
            c.root,
            c.writer_abstract,
            &c.writer_sha256[..16],
            c.writer_hosts.join(","),
            c.gap,
            if c.same_host { "; WARNING: this host wrote part of the range it will run" } else { "" }
        )?;
    }
    // --root is the storage under test, shared by every host: rank 0 prepares the output
    // namespace roots before the start gate; the other hosts never empty anything
    let traces: Vec<&Arc<aeiou::trace::TraceFile>> = {
        let mut v: Vec<_> = loaded.traces.values().collect();
        v.sort_by(|x, y| x.name.cmp(&y.name));
        v
    };
    let hosts = tcp.map(|tcp| aeiou::datagen::Hosts { tcp, server });
    let rounds = aeiou::datagen::Rounds::new(hosts.as_ref());
    if !traces.is_empty() {
        aeiou::trace::check_links(&loaded.ast, &traces, &opts)?;
        // and every host's are right before rank 0 removes anything
        aeiou::state::Talk::round(&rounds, serde_json::json!({}))?;
    }
    // each marked as this run's before it is looked at; given back as it was should the gate not
    // open; before the cold start, so that no directory is warm for them
    let marks = std::cell::RefCell::new(run::Marks::default());
    if a.rank == 0 {
        if a.clean_namespaces {
            aeiou::trace::check_clean(&loaded.ast, &traces, &opts)?;
        }
        marks.replace(run::mark_namespaces(&loaded.ast, &opts)?);
        let cleaned = run::prepare_marked(&loaded.ast, &opts, a.clean_namespaces, &mut marks.borrow_mut())?;
        for c in &cleaned {
            use aeiou::endpoint::Place;
            // where it is, not its name below --root, which is empty when it is --root itself
            let at = opts.object(c).map_or_else(|| opts.at(c).display().to_string(), |(store, rest)| store.show(&rest));
            writeln!(out, "namespace root {at} emptied")?;
        }

        if a.clean_namespaces {
            for t in traces.iter() {
                let n = aeiou::trace::clean(t, &opts)?;
                if n > 0 {
                    writeln!(out, "trace {}: {n} created path(s) removed", t.name)?;
                }
            }
        }
    }
    // the paths a trace creates are checked absent by rank 0 alone, after its clean: the other
    // hosts would race it (they check what rank 0 does not prepare, the inputs)
    for t in traces.iter() {
        let c = aeiou::trace::check_root(t, &opts, a.rank == 0)?;
        if a.rank == 0 {
            writeln!(out, "trace {}: {} input path(s) present under --root, {} to be created absent", c.file, c.inputs, c.creates)?;
            if let Some(w) = c.unshown() {
                aeiou::eprint_or_drop!("aeiou: {w}");
            }
        } else {
            writeln!(out, "trace {}: {} input path(s) present under --root, {} to be created checked by rank 0", c.file, c.inputs, c.creates)?;
        }
    }
    // after the roots are emptied, so what --clean-namespaces freed counts as free
    space_gate(a, &loaded.ast, model, &opts, &aborted, tcp, &rounds, out, doc)?;
    // the directories rank 0 has made, looked for by every host: one whose storage is another's
    // would write its share there, and the run be called valid (RC6)
    if !run::output_roots(&loaded.ast)?.is_empty() {
        aeiou::state::one_place(&run::shared_outputs(loaded, model, &opts)?, a.ranks, a.rank, &rounds, &Default::default())?;
    }
    out.flush()?;

    // the cold start: after the checks and the namespace preparation, before the gate, so
    // every host has dropped before any op is issued and the drop is outside `elapsed`
    // (printed with the report, this host's and the merged one)
    let cold = aeiou::cold::start(model, &opts)?;

    // `finished` is `started` plus the time this host measured on its monotonic clock: the wall
    // clock may step (NTP, a WSL resume), and with several hosts `started` is rank 0's gate time,
    // so this host's own wall clock could read `finished < started` (RC1 review); rank 0 of several
    // moves it to the slowest host's end once the reports are merged
    // a lock's constraints known at the gate, on every host's facts: rank 0 judges them once
    // every Hello is in and before its own `ready`, so the gate cannot open on a failure (the
    // coordinator tells every host why); the other hosts judge nothing
    if let Some(c) = &a.case {
        let hosts: Option<Vec<serde_json::Value>> = match (tcp, server) {
            (None, _) => Some(vec![run::host_facts()]),
            (Some(_), Some(s)) => Some(s.all_facts()?.into_values().collect()),
            (Some(_), None) => None,
        };
        if let Some(hosts) = hosts {
            known.extend(aeiou::case::gate_facts(&hosts, cfg.replicas));
            judge_case(c, aeiou::case::When::Gate, &known, &Default::default(), out, doc)?;
        }
    }
    // the run's directory, on every host before the gate: apart from the storage under test,
    // and with several hosts this host's verdict where rank 0 reads it before the gate opens
    // the mount line and the mount's counters are --root's: another below it is named (RC4)
    let others = other_file_systems(&loaded.ast, &opts)?;
    for (what, b) in &others {
        let m = b.mount.as_ref().map_or("mount not known".to_string(), |m| format!("{}, {}", m.fstype, m.source));
        writeln!(out, "below {what}, on another file system: {} at {} ({m})", b.name, b.path.display())?;
    }
    doc.set("other_file_systems", serde_json::Value::Array(others.iter().map(|(_, b)| b.json()).collect()));
    results_gate(a, &loaded.ast, &opts, out, doc)?;
    out.flush()?;
    // the state: checked before connecting; marked dirty now, with the run's directory (rank 0 the
    // roots every host shares, each host its own): after every refusal this host makes alone, so a
    // run refused changes nothing, and before its `ready`, so before any op of any host. Should
    // another host refuse, the gate does not open and the marker is taken back. Rank 0 has waited
    // for every host's Hello by now (`wait_connected`), which follows that host's own check: no host
    // finds the marker of the very run it is in; and it asks the clocks after it. The time between
    // the fill and this run is the submitter's, and reported: what a system did to the state in
    // it (dedupe, tiering by age) is its own (WGRulesToDo 42)
    let mut marked = aeiou::state::Marked::default();
    if let Some(s) = server {
        s.wait_connected()?;
    }
    if let Some(roots) = STATE_ROOTS.get() {
        // an empty root is rank 0's to mark first: another host learns there whether it shares it
        if let (Some(t), true) = (tcp, a.rank != 0 && roots.iter().any(|x| x.empty.is_some())) {
            t.others_checked()?;
        }
        let now = aeiou::datagen::now_f64();
        let mut rows = Vec::new();
        marked = aeiou::state::mark(roots, a.rank, RUN_DIR.get().map(|p| p.as_path()))?;
        for x in &marked.roots {
            let what = match &x.fill {
                None => "empty, as this plan's state at time zero is".to_string(),
                Some(f) => format!("fill {} written in {:.1} s, ended {:.1} s before this run", f["id"].as_str().unwrap_or("?"), f["end"].as_f64().unwrap_or(0.0) - f["start"].as_f64().unwrap_or(0.0), now - f["end"].as_f64().unwrap_or(now)),
            };
            writeln!(out, "state root {}: {what}; marked dirty until `aeiou datagen` resets it", x.dir.display())?;
            rows.push(serde_json::json!({"root": x.dir, "fill": x.fill, "shared": x.shared, "manifest_sha256": x.manifest_sha256, "gap_s": x.fill.as_ref().and_then(|f| f["end"].as_f64()).map(|e| now - e)}));
        }
        doc.set("state", serde_json::json!(rows));
    }
    out.flush()?;
    // the gate after the run judges answers across hosts on rank 0's clock: each host's offset
    // is measured now, before the gate opens, and again after the run (brief item 84's stage 3)
    let gated = loaded.ast.has_run_order();
    // contract 0.41: an emit's instants and the phases' marks are put on rank 0's clock by the
    // same measure, before the gate; and since A4 every run of several hosts measures it, each
    // host's receipt of a barrier's release put on rank 0's clock by its offset
    let clocks_start = match (tcp, server) {
        (Some(_), Some(s)) => {
            Some(s.clocks(aeiou::capture::CLOCK_ROUNDS)?)
        }
        _ => None,
    };
    let mut started = aeiou::clock::wall_s();
    let mut since = std::time::Instant::now();
    if let Some(t) = tcp {
        let (t0, hosts) = t.ready().map_err(|e| anyhow!("start gate: {e:#}"))?;
        marked.started();
        started = t0;
        since = std::time::Instant::now();
        writeln!(out, "start gate: {} host(s) ready: {}", hosts.len(), hosts.join(", "))?;
        if let (Some(s), Some(dir)) = (server, RUN_DIR.get()) {
            doc.set("results", serde_json::json!({"dir": dir.to_string_lossy(), "hosts": s.results_ready()}));
        }
        if let Some(s) = server {
            // every host's options block came with its Hello: the report records them all,
            // and the options that differ between hosts are printed (rank always does)
            let all = s.hosts();
            let facts = s.facts();
            doc.set("hosts", serde_json::json!(all.iter().map(|(r, h, l)| serde_json::json!({"rank": r, "host": h, "layers": l, "facts": facts.get(r)})).collect::<Vec<_>>()));
            let refs: Vec<(i64, &serde_json::Value)> = all.iter().map(|(r, _, l)| (*r, l)).collect();
            let rows = options::differences(&refs);
            writeln!(out, "options differing between hosts ({}; rank always does):", if rows.len() > 1 { "layered values are each host's own" } else { "none but rank" })?;
            for (name, values) in &rows {
                writeln!(out, "  {name}: {}", values.iter().map(|(r, v)| format!("rank {r} = {v}")).collect::<Vec<_>>().join(", "))?;
            }
            // no option, and no refusal: a gateway a host may serve one store
            for (key, what) in [("object_server", "object store server (AWS_ENDPOINT_URL)"), ("object_region", "object store region (AWS_REGION)")] {
                if facts.values().any(|f| f[key] != facts[&0][key]) {
                    writeln!(out, "  {what}: {}", facts.iter().map(|(r, f)| format!("rank {r} = {}", f[key].as_str().unwrap_or("none"))).collect::<Vec<_>>().join(", "))?;
                }
            }
        }
        out.flush()?;
    }
    marked.started();
    marks.borrow_mut().started();
    // the run's clock (contract 0.41) starts at the gate, rank 0's time on every host
    aeiou::clock::start(started);
    // known from here on, of a run that fails too
    doc.started = Some(started);
    aeiou::hook::bind(a.hooks.clone(), RUN_DIR.get().cloned());
    let mut report = run::run_with(model, opts.clone(), coord, aborted).map_err(|e| aeiou::space::explain(e, &loaded.ast, &opts))?;
    report.cold = vec![cold];
    // a host of several has its clock's offset from rank 0's since the gate: its own report's
    // instants and phase marks are on rank 0's clock, as the merged one's
    if let Some(t) = tcp {
        report.clocks = t.clock();
    }
    if let Some(roots) = STATE_ROOTS.get() {
        aeiou::state::less_gone(roots, &mut report.stats.mutations);
    }
    // (every host its own; rank 0 the shared roots again once every host has ended)
    marked.still_held()?;
    let finished = started + since.elapsed().as_secs_f64();
    doc.finished = Some(finished);
    let nothing = |r: &Report| {
        let c = &r.stats.counts;
        loaded.did_nothing(r.stats.ops, c.get(&aeiou::vm::OpKind::Read).is_some() || c.get(&aeiou::vm::OpKind::Write).is_some(), "issued")
    };
    // one host of several may have no share of the instances: the whole run's is judged
    doc.host = Some(aeiou::report::result(&report, doc.full_takes, if tcp.is_none() { nothing(&report) } else { None })?);
    doc.fingerprint = Some(report.stats.fingerprint);
    doc.whole_run = tcp.is_none();
    if tcp.is_some() {
        writeln!(out, "--- this host ({}), rank {} of {}", report.host, a.rank, a.ranks)?;
    }
    run::write_report(out, &report)?;

    // what any host was given to expect, from the options each sent with its Hello: rank 0 judges
    // the whole run by it, so one verdict is every host's (RC5 review: another rank's was judged
    // there, after rank 0 had called the run good)
    let expected = |name: &str, own: Option<u64>| -> Vec<(String, u64)> {
        let mut all: Vec<(String, u64)> = own.map(|x| (String::new(), x)).into_iter().collect();
        for (rank, _, layers) in server.map(|s| s.hosts()).unwrap_or_default() {
            let theirs = layers["options"][name]["value"].as_str().and_then(|h| hash_of(name, h).ok());
            all.extend(theirs.filter(|x| rank != a.rank && Some(*x) != own).map(|x| (format!(" (rank {rank}'s --{name})"), x)));
        }
        all
    };
    // the verdict: manifests for what was written and the fingerprint check, on the merged
    // report when there are several hosts
    let verdict = |out: &mut dyn Write, report: &Report, finished: f64| -> Result<()> {
        marked.still_held()?;
        if report.stats.stopped {
            // short of its plan, it did not write all that a manifest would say is there: the
            // marks stay in its place
            for at in marks.borrow().roots() {
                writeln!(out, "namespace root {at}: no manifest, the run stopped before its plan's end")?;
            }
        } else {
            for p in run::write_namespace_manifests(loaded, cfg, &opts, &opts, report, started, finished, Some(&mut marks.borrow_mut()))? {
                writeln!(out, "namespace manifest {}", p.display())?;
            }
        }
        if let Some(w) = nothing(report) {
            writeln!(out, "WARNING: {w}")?;
        }
        // a timeline's run: invalid on a would-be drop or the host's lateness; stopped at a
        // certain failure, its op set is not the plan's, so no fingerprint is judged
        // (brief item 72 (7) step 5)
        if let Some(why) = run::staging_failure(&report.stats) {
            bail!("{why}");
        }
        // a timeline with a window is judged by its case's lateness budget, a constraint
        // that makes a run invalid (contract 0.37; DESIGN_REVIEW.md §3.100, P7 (b))
        if !loaded.ast.has_window() {
            if let Some(why) = run::lateness_failure(&report.stats) {
                bail!("{why}");
            }
        }
        if let Some(why) = &report.stats.certain {
            writeln!(out, "certain failure: {why}{}", if report.stats.stopped { "; the run stopped there" } else { "" })?;
        }
        if let Some((at, l)) = report.stats.lag_ceiling {
            // judged after this, the constraints may still make the run invalid (`with_constraints`)
            return Err(run::DidNotPass(format!("a lane's lag reached {:.3} s, past --lag-ceiling {:.3} s, at {:.3} s into the timeline", l as f64 / 1e9, opts.timeline.lag_ceiling_ns.unwrap_or(0) as f64 / 1e9, at as f64 / 1e9)).into());
        }
        // short of its plan, it did not pass, whatever its constraints find of the part that ran (RC4)
        if report.stats.stopped {
            writeln!(out, "the run stopped at a certain failure: its fingerprint is not judged")?;
            return Err(run::DidNotPass(format!("the run stopped at a certain failure: {}", report.stats.certain.as_deref().unwrap_or("not named"))).into());
        }
        let fingerprints = expected("expect-fingerprint", opts.expect_fingerprint);
        for (by, fp) in &fingerprints {
            if report.stats.fingerprint != *fp {
                bail!("fingerprint {:016x} does not match the expected {fp:016x}{by}{}", report.stats.fingerprint, reported_differs(&loaded.ast, cfg, model.params));
            }
        }
        if !fingerprints.is_empty() {
            writeln!(out, "fingerprint matches")?;
        }
        let demands = expected("expect-demand", opts.expect_demand);
        for (by, d) in &demands {
            if report.stats.demand != *d {
                bail!("demand {:016x} does not match the expected {d:016x}{by}: the run did not ask what the abstract's dry run does", report.stats.demand);
            }
        }
        if !demands.is_empty() {
            writeln!(out, "demand matches")?;
        }
        // a timeline whose staging overflowed: a store would have been dropped (an invalid run)
        if let Some(why) = run::staging_failure(&report.stats) {
            bail!("{why}");
        }
        Ok(())
    };
    // the datasets' bytes beside the hosts' memory, after the run so no host waits on it;
    // reported, never judged (DESIGN_REVIEW §3.74 item 2)
    let memory = |out: &mut dyn Write, doc: &mut aeiou::report::Doc, facts: Vec<serde_json::Value>| -> Result<()> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let projections = aeiou::project::project_all(model, threads)?;
        let block = run::memory_block(&facts, projections);
        if let Some(line) = run::memory_line(&block) {
            writeln!(out, "{line}")?;
        }
        doc.set("memory", block);
        Ok(())
    };
    // the constraints known after the run, on the whole run's report
    let after = |out: &mut dyn Write, doc: &mut aeiou::report::Doc, report: &Report| -> Result<()> {
        let Some(c) = &a.case else { return Ok(()) };
        let mut all = known.clone();
        let wanted = aeiou::case::constraint_names(&c.lock);
        all.extend(aeiou::case::results(report, &wanted));
        judge_case(c, aeiou::case::When::After, &all, &aeiou::case::absent(report, &wanted, &all), out, doc)
    };
    // both, a valid run's constraints judged and reported whether or not it passed so far: one
    // that makes the run invalid wins over what did not pass (RC4: past --lag-ceiling none was judged)
    let judge = |out: &mut dyn Write, doc: &mut aeiou::report::Doc, report: &Report, finished: f64| -> Result<()> {
        match verdict(out, report, finished) {
            Ok(()) => after(out, doc, report),
            Err(e) => {
                let Some(run::DidNotPass(first)) = e.downcast_ref::<run::DidNotPass>() else { return Err(e) };
                match after(out, doc, report) {
                    Ok(()) => Err(e),
                    Err(c) => match c.downcast_ref::<run::DidNotPass>() {
                        Some(run::DidNotPass(more)) => Err(run::DidNotPass(format!("{first}; {more}")).into()),
                        None => Err(c),
                    },
                }
            }
        }
    };
    match (tcp, server) {
        (None, _) => {
            memory(out, doc, vec![run::host_facts()])?;
            if gated {
                let changes = report.stats.mutations.iter().map(|m| m.change()).collect();
                let book = aeiou::gate::Book::new(changes, aeiou::gate::Clocks::default(), opts.stale_window_ns, (started * 1e9) as i64);
                let mut v = book.judge_files(a.rank, &report.stats.answer_files)?;
                v.name(&aeiou::gate::paths_of(&report.stats.mutations, &v.unnamed()));
                answers(out, doc, &v, &aeiou::gate::Clocks::default(), opts.stale_window_ns)?;
            }
            judge(out, doc, &report, finished)
        }
        (Some(t), None) => {
            t.report(&report)?;
            writeln!(out, "report sent to the coordinator; waiting for rank 0's verdict")?;
            out.flush()?;
            if let Some(v) = if gated { judge_here(t, a.rank, &report.stats.answer_files)? } else { None } {
                writeln!(out, "this host's {}", v.line(opts.stale_window_ns))?;
                t.done(&serde_json::to_value(&v)?)?;
            }
            let aeiou::coord::End { ok, fingerprint: fp, error: err, stopped } = t.result_naming(|names| aeiou::gate::paths_of(&report.stats.mutations, names))?;
            doc.fingerprint = Some(fp);
            doc.whole_run = true;
            writeln!(out, "--- all {} hosts: fingerprint {fp:016x}", a.ranks)?;
            if !ok {
                bail!("rank 0: {}", err.unwrap_or_else(|| "failed".into()));
            }
            if let Some(why) = err {
                writeln!(out, "rank 0: a valid run that {why}")?;
            }
            if stopped {
                writeln!(out, "the run stopped at a certain failure: its fingerprint is not judged")?;
            } else if let Some(exp) = opts.expect_fingerprint {
                if fp != exp {
                    bail!("fingerprint {fp:016x} does not match the expected {exp:016x}{}", reported_differs(&loaded.ast, cfg, model.params));
                }
                writeln!(out, "fingerprint matches")?;
            }
            Ok(())
        }
        (Some(t), Some(s)) => {
            t.report(&report)?;
            out.flush()?;
            let mut merged = s.merged()?;
            // contract 0.41: every rank's clock against rank 0's, as measured before the gate; and
            // again now that every host has ended its run, for the bound over it (RC5: the bound was
            // dropped, and only the gate after the run measured again)
            if let Some(start) = clocks_start.as_ref() {
                merged.clocks = aeiou::gate::Clocks::from_rounds(start, &s.clocks(aeiou::capture::CLOCK_ROUNDS)?);
            }
            doc.merged = Some(aeiou::report::result(&merged, doc.full_takes, nothing(&merged))?);
            doc.fingerprint = Some(merged.stats.fingerprint);
            // the run is finished when its slowest host is, not this one: the manifests' time,
            // which a later run's --max-gap counts from, and the report's (RC3)
            let finished = finished.max(started + (merged.lead + merged.elapsed).as_secs_f64());
            doc.finished = Some(finished);
            doc.whole_run = true;
            writeln!(out, "--- all {} hosts ({})", merged.ranks.len(), merged.host)?;
            for r in &merged.ranks {
                writeln!(out, "rank {} {}  gpu ids [{}, {})", r.rank, r.host, r.gpus[0], r.gpus[1])?;
            }
            run::write_report(out, &merged)?;
            memory(out, doc, s.facts().into_values().collect())?;
            let judged = match clocks_start.as_ref().filter(|_| gated) {
                Some(_) => (|| -> Result<()> {
                    let clocks = merged.clocks.clone();
                    let given = serde_json::json!({"clocks": clocks, "window_ns": opts.stale_window_ns, "origin": (started * 1e9) as i64});
                    // this host takes its pieces as they are sent, as every other does
                    let mine = std::thread::scope(|x| -> Result<_> {
                        let mine = std::thread::Builder::new().spawn_scoped(x, || judge_here(t, a.rank, &report.stats.answer_files)).map_err(|e| run::refused_thread("the judge of this host's answers", e))?;
                        let sent = s.judge(given);
                        if let Err(e) = &sent {
                            // the thread above waits for what will not come
                            s.stop(&format!("{e:#}"));
                        }
                        let mine = mine.join().map_err(|_| anyhow!("the judge of this host's answers panicked"))?;
                        sent.and(mine)
                    })?
                    .ok_or_else(|| anyhow!("the coordinator ended before the judging"))?;
                    t.done(&serde_json::to_value(&mine)?)?;
                    let mut v = aeiou::gate::Verdict::default();
                    for (rank, d) in s.gathered()? {
                        v.merge(&serde_json::from_value(d).with_context(|| format!("rank {rank}'s verdict on its answers"))?);
                    }
                    v.name(&aeiou::gate::paths_of(&report.stats.mutations, &v.unnamed()));
                    if !v.unnamed().is_empty() {
                        v.name(&s.paths(v.unnamed())?);
                    }
                    answers(out, doc, &v, &clocks, opts.stale_window_ns)
                })(),
                None => Ok(()),
            };
            let end = |ok, error| s.end(aeiou::coord::End { ok, fingerprint: merged.stats.fingerprint, error, stopped: merged.stats.stopped });
            // the other hosts hear the verdict once the constraints known after the run are
            // judged too: one marked `invalid` makes the run invalid on every host (RC2)
            match judged.and_then(|()| judge(out, doc, &merged, finished)) {
                Ok(()) => {
                    end(true, None)
                }
                // a run that did not pass is a valid run: the other hosts pass, and are told
                Err(e) => {
                    let _ = end(e.downcast_ref::<run::DidNotPass>().is_some(), Some(format!("{e:#}")));
                    Err(e)
                }
            }
        }
    }
}

/// A host's verdict on its own answers, by what rank 0 gives every host (`Server::judge`), of
/// which it keeps the changes of the names its answers are of; `None` when rank 0's verdict
/// came first.
fn judge_here(t: &Tcp, rank: i64, files: &[PathBuf]) -> Result<Option<aeiou::gate::Verdict>> {
    let names = aeiou::gate::names_asked(files)?;
    let mut changes = Vec::new();
    let Some(given) = t.judge_wait(|piece| changes.extend(piece.into_iter().filter(|c| names.contains(&c.name))))? else { return Ok(None) };
    drop(names);
    let clocks: aeiou::gate::Clocks = serde_json::from_value(given["clocks"].clone()).context("the clocks rank 0 gave")?;
    let window = given["window_ns"].as_i64().unwrap_or(0);
    let origin = given["origin"].as_i64().unwrap_or(0);
    aeiou::gate::Book::new(changes, clocks, window, origin).judge_files(rank, files).map(Some)
}

/// The gate's verdict on every host's answers, printed and in the report; an illegal answer
/// makes the run invalid (brief item 84's stage 3).
fn answers(out: &mut dyn Write, doc: &mut aeiou::report::Doc, v: &aeiou::gate::Verdict, clocks: &aeiou::gate::Clocks, window_ns: i64) -> Result<()> {
    let window = window_ns as f64 / 1e9;
    writeln!(out, "{}; clocks within {:.3} ms of rank 0's", v.line(window_ns), clocks.worst() as f64 / 1e6)?;
    for e in &v.examples {
        writeln!(out, "  illegal: {e}")?;
    }
    doc.set("answers", serde_json::json!({"judged": v.judged, "stale": v.stale, "stale_max_s": v.stale_max_ns as f64 / 1e9, "illegal": v.illegal, "examples": v.examples, "window_s": window, "clock_bound_s": clocks.worst() as f64 / 1e9}));
    if v.illegal > 0 {
        bail!("{} answers of the storage no order of the run's calls explains, within the stale window of {window:.3} s: the run is invalid", v.illegal);
    }
    Ok(())
}

fn check(files: Vec<PathBuf>, config: Option<&Path>) -> Result<()> {
    let mut miss = Missing::new();
    miss.need(!files.is_empty(), "<FILES>...", "the abstracts to validate (`.ast.json`, written by aeiou-build from builder scripts)", None);
    miss.check()?;
    let mut l = Layers::new("check", config)?;
    l.fixed("files", &files, true)?;
    l.finish()?;
    let mut out = stdout();
    l.print(&mut out)?;
    let mut failed = 0;
    for f in &files {
        let name = f.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        match aeiou::load(f) {
            Ok(loaded) => {
                let ops: Vec<String> = loaded.ops.iter().map(|(k, v)| format!("{k}={v}")).collect();
                writeln!(out, "ok   {name}  sha256={}…  ops: {}", &loaded.sha256[..16], ops.join(" "))?;
                warn_unfilled(&loaded);
            }
            Err(e) => {
                failed += 1;
                writeln!(out, "FAIL {name}")?;
                for line in format!("{e:#}").lines() {
                    writeln!(out, "  {line}")?;
                }
            }
        }
    }
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

/// Each storage-reported parameter (contract 0.11) with its rule and the number it came to:
/// what the workload id leaves out and the report carries (`DESIGN_REVIEW.md` §3.78 point 11).
fn storage_reported(ast: &aeiou::ast::Ast, cfg: &Config) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for (name, p) in &ast.params {
        if let Some(src) = &p.source {
            let given = cfg.st_blksize.get(&src.of);
            out.insert(name.clone(), serde_json::json!({"from": "st_blksize", "of": src.of, "value": given.copied().unwrap_or(src.fallback), "reported": given.is_some()}));
        }
    }
    serde_json::Value::Object(out)
}

/// The storage-reported parameters (contract 0.11) as the header prints them, each with its
/// number and where it came from (`by` the name it reads); `None` when the abstract has none.
fn storage_line<'a>(ast: &aeiou::ast::Ast, cfg: &Config, by: impl Fn(&str) -> &'a str) -> Option<String> {
    let parts: Vec<String> = ast
        .params
        .iter()
        .filter_map(|(name, p)| {
            let src = p.source.as_ref()?;
            Some(match cfg.st_blksize.get(&src.of) {
                Some(n) => format!("{name}={n} (st_blksize of `{}`, {})", src.of, by(&src.of)),
                None => format!("{name}={} (st_blksize of `{}`: the fallback, none reported)", src.fallback, src.of),
            })
        })
        .collect();
    (!parts.is_empty()).then(|| format!("storage-reported: {}", parts.join("  ")))
}

/// For a fingerprint that is not the one expected: the storage-reported parameters whose number
/// here is not the fallback a dry run takes, and how a dry run is told it (RC3 review: the run
/// failed at its end over `st_blksize` with no word of it); nothing when there is none.
fn reported_differs(ast: &aeiou::ast::Ast, cfg: &Config, params: &Params) -> String {
    use aeiou::ast::{Literal, PValue};
    let mut said = Vec::new();
    let mut told = std::collections::BTreeSet::new();
    for (name, p) in &ast.params {
        let Some(src) = &p.source else { continue };
        let Some(n) = cfg.st_blksize.get(&src.of).filter(|n| **n != src.fallback) else { continue };
        // one a file or --param gave a number of its own is not the storage's
        if matches!(params.values.get(name), Some(PValue::Scalar(Literal::Int(v))) if v == n) {
            said.push(format!("`{name}` = {n}, the st_blksize of `{}`, where a dry run takes {}", src.of, src.fallback));
            told.insert(format!("--st-blksize {}={n}", src.of));
        }
    }
    if said.is_empty() {
        return String::new();
    }
    format!(" (this run's storage reported {}; for this run's fingerprint: aeiou dry-run {})", said.join(", and "), told.into_iter().collect::<Vec<_>>().join(" "))
}

/// `--st-blksize N` for every dataset or namespace a storage-reported parameter names,
/// `--st-blksize NAME=N` for one: what `aeiou dry-run` takes in place of the storage
/// (contract 0.11, namespaces 0.12).
fn st_blksize_given(ast: &aeiou::ast::Ast, given: &[String]) -> Result<std::collections::BTreeMap<String, i64>> {
    let named: std::collections::BTreeSet<&str> = ast.params.values().filter_map(|p| p.source.as_ref()).map(|s| s.of.as_str()).collect();
    let mut out = std::collections::BTreeMap::new();
    for g in given {
        let (ds, n) = match g.split_once('=') {
            Some((d, n)) => (Some(d), n),
            None => (None, g.as_str()),
        };
        let n: i64 = n.parse().ok().filter(|n| *n > 0).ok_or_else(|| usage::err(format!("--st-blksize {g}: expected a positive byte count, or NAME=BYTES")))?;
        match ds {
            Some(d) if !named.contains(d) => aeiou::usage!("--st-blksize {g}: no storage-reported parameter reads `{d}`"),
            Some(d) => {
                out.insert(d.to_string(), n);
            }
            None => {
                for d in &named {
                    out.insert(d.to_string(), n);
                }
            }
        }
    }
    Ok(out)
}

fn parse_config(a: &ShapeArgs, replicas: i64, seed: u64) -> Result<Config> {
    if replicas < 1 {
        aeiou::usage!("--replicas {replicas}: must be at least 1");
    }
    let mut overrides = Vec::new();
    for p in &a.params {
        let Some((k, v)) = p.split_once('=').filter(|(k, _)| !k.is_empty()) else { aeiou::usage!("--param {p}: expected NAME=VALUE") };
        overrides.push((k.to_string(), v.to_string()));
    }
    let mut sets = Vec::new();
    for p in &a.param_files {
        sets.push(ParamSet::load(p)?);
    }
    Ok(Config { seed, replicas, overrides, sets, st_blksize: Default::default(), hosts: 1 })
}

/// The parameters in effect, as the header line prints them: the files (with their hashes)
/// and the `--param` overrides, or `defaults`.
fn params_line(cfg: &Config) -> String {
    let mut parts: Vec<String> = cfg.sets.iter().map(|s| format!("{} ({}…)", s.path, &s.sha256[..16])).collect();
    parts.extend(cfg.overrides.iter().map(|(k, v)| format!("{k}={v}")));
    if parts.is_empty() {
        "defaults".to_string()
    } else {
        parts.join(" ")
    }
}

/// Whether a file could be written at `path`, asked without touching it (RC2 review, C15): an
/// existing one opened to write, or a new one made in its directory; `beside`, written under
/// another name there and renamed.
fn can_write(path: &Path, beside: bool) -> std::io::Result<()> {
    if path.is_dir() {
        return Err(std::io::Error::from_raw_os_error(libc::EISDIR));
    }
    let (path, file) = aeiou::saved::target(path);
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let at = if path.exists() && !(beside && file) { path.as_path() } else { dir };
    let name = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(at.as_os_str()))?;
    match unsafe { libc::access(name.as_ptr(), libc::W_OK) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// A writer that says whether anything was written: `--steps` past an instance's end prints nothing.
struct Wrote<W>(W, std::sync::Arc<std::sync::atomic::AtomicBool>);

impl<W: Write> Write for Wrote<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.1.store(true, std::sync::atomic::Ordering::Relaxed);
        self.0.write(b)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

fn dry_run(mut a: DryRunArgs, config: Option<&Path>) -> Result<()> {
    let mut l = Layers::new("dry-run", config)?;
    let mut miss = Missing::new();
    let case = resolve_case(&mut a.run.shape)?;
    let abstract_path = miss.want(a.run.shape.abstract_path.clone(), usage::ABSTRACT.0, usage::ABSTRACT.1, None);
    let gpus = miss.want(a.run.replicas, usage::REPLICAS.0, usage::REPLICAS.1, None);
    fix_shape(&mut l, &a.run.shape)?;
    l.fixed("replicas", &a.run.replicas, a.run.replicas.is_some())?;
    // the seed alone: a dry run has no flag for the others, which its id leaves out
    case_requires(&mut miss, case.as_ref(), "seed", a.run.seed.is_some());
    let seed = case_option(case.as_ref(), "seed", a.run.seed, Some(0))?.unwrap_or(0);
    l.fixed("seed", &seed, a.run.seed.is_some())?;
    case_sources(&mut l, case.as_ref(), &[("seed", &seed)]);
    l.fixed("st-blksize", &a.st_blksize, !a.st_blksize.is_empty())?;
    l.fixed("gpu", &a.gpu, a.gpu.is_some())?;
    l.fixed("steps", &a.steps, a.steps.is_some())?;
    l.fixed("limit", &a.limit, a.limit.is_some())?;
    if a.no_metrics && a.metrics_json.is_some() {
        aeiou::usage!("--no-metrics and --metrics-json exclude each other: the file is of the metrics");
    }
    l.fixed("metrics", &(a.metrics || a.metrics_json.is_some()), a.metrics || a.no_metrics || a.metrics_json.is_some())?;
    l.fixed("metrics-block", &a.metrics_block, a.metrics_block.is_some())?;
    l.fixed("metrics-json", &a.metrics_json, a.metrics_json.is_some())?;
    l.fixed("emit-trace", &a.emit_trace, a.emit_trace.is_some())?;
    l.fixed("order", &a.order, a.order.is_some())?;
    l.fixed("instances", &a.instances, a.instances.is_some())?;
    l.fixed("instance-let", &a.instance_let, !a.instance_let.is_empty())?;
    let ranks = l.layered::<i64>("ranks", a.ranks, None)?;
    let threads = l.layered::<usize>("threads", a.threads, None)?;
    // an option that only narrows another is never ignored in silence: what it needs joins
    // the list, with every option given that needs it (all are the command line's alone)
    let needed_by = |names: &[(&str, bool)]| -> Option<String> {
        let by: Vec<String> = names.iter().filter(|(_, given)| *given).map(|(n, _)| format!("--{n}")).collect();
        (!by.is_empty()).then(|| format!("needed by {}", by.join(", ")))
    };
    if let Some(why) = needed_by(&[("steps", a.steps.is_some()), ("limit", a.limit.is_some())]) {
        miss.need(a.gpu.is_some(), "--gpu <G>", "the actor instance whose op stream is printed", Some(&why));
    }
    if let Some(why) = needed_by(&[("instance-let", !a.instance_let.is_empty())]) {
        miss.need(a.instances.is_some(), "--instances <FILE>", "the file each judged measured-group instance is written to", Some(&why));
    }
    if let Some(why) = needed_by(&[("metrics-block", a.metrics_block.is_some())]) {
        miss.need(a.metrics || a.metrics_json.is_some(), "--metrics", "compute the locality metrics of the op stream (or --metrics-json <FILE>)", Some(&why));
    }
    miss.check()?;
    l.finish()?;
    if let Some(r) = ranks.filter(|r| *r < 1) {
        aeiou::usage!("--ranks {r}: the run needs at least one host{}", l.from(&["ranks"]));
    }
    if threads == Some(0) {
        aeiou::usage!("--threads 0: the walk needs a thread{}", l.from(&["threads"]));
    }
    if let Some(g) = a.gpu.filter(|g| *g < 0) {
        aeiou::usage!("--gpu {g}: instance ids start at 0");
    }
    // the outermost loop's indices are 0 and up, so an empty or negative range prints nothing
    let steps = match &a.steps {
        None => None,
        Some(s) => {
            let range = s.split_once("..").and_then(|(lo, hi)| Some((lo.trim().parse::<i64>().ok()?, hi.trim().parse::<i64>().ok()?)));
            match range {
                Some((lo, hi)) if 0 <= lo && lo < hi => Some((lo, hi)),
                _ => aeiou::usage!("--steps {s}: expected A..B, whole numbers with 0 <= A < B"),
            }
        }
    };
    if a.limit == Some(0) {
        aeiou::usage!("--limit 0: nothing would be printed");
    }
    if a.metrics_block == Some(0) {
        aeiou::usage!("--metrics-block 0: the block size is at least 1 byte");
    }
    let (abstract_path, gpus) = (abstract_path.expect("checked"), gpus.expect("checked"));
    let mut cfg = parse_config(&a.run.shape, gpus, seed)?;
    cfg.hosts = ranks.unwrap_or(1); // contract 0.41's `hosts`
    let loaded = aeiou::load(&abstract_path)?;
    warn_incomplete(&loaded);
    if let Some(c) = &case {
        case_layer(c, &mut cfg, &loaded)?;
    }
    cfg.check_sets(&loaded.ast.name, &loaded.sha256)?;
    cfg.st_blksize = st_blksize_given(&loaded.ast, &a.st_blksize)?;
    // (a bare number is given to any abstract, for whichever of its parameters read it)
    if !a.st_blksize.is_empty() && cfg.st_blksize.is_empty() {
        l.warnings.push(format!("--st-blksize {} changes nothing: the abstract has no storage-reported parameter", a.st_blksize.join(" ")));
    }
    let params = Params::new(&loaded.ast, &cfg)?;
    // folded as `aeiou run` folds it (brief item 94), so the dry run walks what the run walks
    let lowered = aeiou::lower::lowered(&loaded.doc, &loaded.ast, &cfg, &params)?;
    let mut model = build_model(&lowered, &cfg, &params)?;
    model.traces = loaded.traces.clone();
    if a.instances.is_some() && (loaded.ast.span_names().is_empty() || !loaded.ast.has_timeline()) {
        aeiou::usage!("--instances: the abstract has no timeline that measures a group, so there is no judged instance to write");
    }
    if !a.instance_let.is_empty() {
        let mut bound: std::collections::BTreeSet<String> = loaded.ast.params.keys().cloned().chain(aeiou::validate::RESERVED.map(String::from)).collect();
        aeiou::lower::bound_names(&loaded.doc, &mut bound);
        if let Some(n) = a.instance_let.iter().find(|n| !bound.contains(*n)) {
            l.warnings.push(format!("--instance-let {n}: the abstract binds no such name, so every line has null for it"));
        }
    }
    // a case's constraints known at resolve without the projection (its startup check over its
    // parameters, brief item 85, E6) refuse it before the walk, which a mis-sized case may not finish
    if let Some(c) = &case {
        aeiou::case::check_param_names(&c.lock, &loaded.ast)?;
        let sc = params.scale;
        let mut known = aeiou::case::param_facts(&params);
        known.insert("fact.replicas".into(), aeiou::case::Num::I(sc.replicas));
        known.insert("fact.gpus".into(), aeiou::case::Num::I(sc.gpus()));
        let failed = aeiou::case::failed_early(&c.lock, &known)?;
        if !failed.is_empty() {
            bail!("lock {}: constraint(s) not met at resolve, an invalid run, refused before any I/O: {}", c.lock.name, failed.join("; "));
        }
    }

    let printed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let filter = if let Some(actor) = a.gpu {
        // --gpu names an instance of any template: it must be below the largest count
        let counts = aeiou::vm::actor_counts(&model)?;
        let most = counts.iter().map(|(_, n)| *n).max().unwrap_or(0);
        if actor >= most {
            let each: Vec<String> = counts.iter().map(|(name, n)| format!("{name} 0..{n}")).collect();
            aeiou::usage!("--gpu {actor}: no actor has that instance (ids: {})", each.join(", "));
        }
        Some(dryrun::Filter { actor, steps, limit: a.limit, to: Some(dryrun::Lines::to(std::io::BufWriter::new(Wrote(stdout(), printed.clone())))) })
    } else {
        None
    };
    let threads = threads.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    l.show_default("threads", format!("{threads} (all cores)"));

    // what a wrong command line, or a lock, is refused for, before the walk: a case's is minutes
    let outputs: Vec<(&str, &Path)> = [("--metrics-json", &a.metrics_json), ("--instances", &a.instances), ("--emit-trace", &a.emit_trace)].into_iter().filter_map(|(f, p)| Some((f, p.as_deref()?))).collect();
    if !outputs.is_empty() {
        let mut inputs = vec![("the abstract".to_string(), abstract_path.clone())];
        inputs.extend(case.as_ref().map(|c| ("the lock".into(), PathBuf::from(&c.lock.path))));
        inputs.extend(a.run.shape.param_files.iter().map(|p| ("--params-file".into(), p.clone())));
        inputs.extend(l.config.as_ref().map(|c| ("the config file".into(), c.path.clone())));
        let beside = abstract_path.parent().unwrap_or(Path::new(""));
        inputs.extend(loaded.traces.keys().map(|f| ("the abstract's trace".into(), beside.join(f))));
        if let Some(run) = &a.order {
            // the run's own record: its order log, and the report beside it
            for dir in [run.join("order"), run.clone()] {
                inputs.extend(std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| ("the --order run's".into(), e.path())));
            }
        }
        aeiou::saved::apart(&outputs, &inputs.iter().map(|(w, p)| (w.clone(), p.as_path())).collect::<Vec<_>>())?;
    }
    for (flag, path, beside) in [("--metrics-json", &a.metrics_json, false), ("--instances", &a.instances, false), ("--emit-trace", &a.emit_trace, true)] {
        if let Some(p) = path {
            can_write(p, beside).map_err(|e| usage::err(format!("{flag} {}: {e}", p.display())))?;
        }
    }
    let view = if let Some(c) = &case {
        // the identity options as a run under no option of its own would take them: the lock's,
        // else the abstract's declaration and the runner's defaults
        let used = aeiou::validate::protocols(&loaded.ast, !loaded.traces.is_empty());
        let (declared, declared_s3) = (aeiou::backend::declared(&loaded.ast)?, aeiou::backend::declared_s3(&loaded.ast)?);
        let of = |name: &str| case_option::<String>(Some(c), name, None, None);
        let id = Identity {
            seed: cfg.seed,
            backend: run_backend(of("posix")?.as_deref(), of("cache")?.as_deref(), declared)?,
            s3: run_s3(of("s3")?.as_deref(), declared_s3)?,
            write_compress: case_option(Some(c), "write_compress", None, Some(1))?.unwrap_or(1),
            time_scale: case_option(Some(c), "time_scale", None, Some(1.0))?.unwrap_or(1.0),
            rank_rotate: case_option(Some(c), "rank_rotate", None, Some(0))?.unwrap_or(0),
            stale_window: case_option(Some(c), "stale_window", None, Some(60.0))?.unwrap_or(60.0),
        };
        check_identity(id.write_compress, id.time_scale, id.stale_window, &l).with_context(|| format!("lock {}", c.lock.name))?;
        if let Some(why) = (id.write_compress != 1).then(|| aeiou::payload::no_ratio(&loaded)).flatten() {
            aeiou::usage!("lock {}: --write-compress {}: {why}", c.lock.name, id.write_compress);
        }
        let view = case_view(c, &loaded.ast, &cfg, &payload::params_json(&loaded.doc, &cfg, &params)?, id.json(&loaded.ast, used, &c.run));
        expect_id(&a.run.shape, &view)?;
        aeiou::case::check_span_names(&c.lock, &loaded.ast.span_names())?;
        aeiou::case::check_count_names(&c.lock, &loaded.ast.count_names())?;
        aeiou::case::check_result_names(&c.lock, &loaded.ast)?;
        Some(view)
    } else {
        None
    };

    let started = std::time::Instant::now();
    let metrics = (a.metrics || a.metrics_json.is_some()).then_some(aeiou::metrics::Opts { block: a.metrics_block });
    if a.order.is_some() {
        if !model.ast.has_run_order() {
            aeiou::usage!("--order walks a timeline as a run's log says; the abstract has no timeline whose order follows the run");
        }
        if metrics.is_some() || a.emit_trace.is_some() {
            aeiou::usage!("--order is not combined with --metrics or --emit-trace yet: their walks are their own (brief item 83 (i))");
        }
    }
    let log = a.order.as_ref().map(|run| run.join("order"));
    if let Some(l) = &log {
        if !l.is_dir() {
            aeiou::usage!("--order {}: not a run's directory (no order/ in it, which aeiou run --results makes for a timeline of `order: run`)", a.order.as_ref().unwrap().display());
        }
    }
    if a.instances.is_some() {
        let _ = aeiou::vm::INSTANCES.set(a.instance_let.clone());
    }
    // the options before anything is done, the walk of a case being minutes
    let mut out = std::io::BufWriter::new(stdout());
    writeln!(out, "abstract {}  sha256 {}", loaded.ast.name, loaded.sha256)?;
    l.print(&mut out)?;
    out.flush()?;
    let walking = || Some(dryrun::Progress::start(dryrun::PROGRESS, |line| aeiou::eprintln_or_drop!("aeiou dry-run: {line}")));
    let mut progress = walking();
    // `--gpu` alone walks that instance and no other; what is of the whole run walks them all
    let whole = filter.is_none() || metrics.is_some() || a.emit_trace.is_some() || a.instances.is_some() || ranks.is_some();
    let report = whole.then(|| dryrun::run_ordered(&model, threads, None, metrics, log.as_deref())).transpose()?;
    if let (Some(path), Some(report)) = (&a.instances, &report) {
        let mut text = String::new();
        for i in &report.total.tally.instances {
            text.push_str(&i.to_string());
            text.push('\n');
        }
        aeiou::saved::write(path, text).with_context(|| format!("{}", path.display()))?;
    }
    // the walk is over; a sum of drawn sizes says so itself
    progress.take();
    let projections = aeiou::project::project_all(&model, threads)?;
    progress = walking();
    if let (Some(path), Some(report)) = (&a.metrics_json, &report) {
        let templates: std::collections::BTreeMap<&str, _> = report.templates.iter().filter_map(|t| aeiou::metrics::to_json(&t.run).map(|m| (t.name.as_str(), m))).collect();
        let doc = serde_json::json!({
            "aeiou_metrics": 2,
            "source": "dry-run",
            "abstract": loaded.ast.name,
            "sha256": loaded.sha256,
            "seed": cfg.seed,
            "replicas": cfg.replicas, "tp": params.scale.tp, "pp": params.scale.pp, "gpus": params.scale.gpus(),
            "fingerprint": format!("{:016x}", report.total.fingerprint),
            // the demand's fingerprint (contract 0.30), when a timeline states one
            "demand": (report.total.demands > 0).then(|| format!("{:016x}", report.total.demand)),
            "block": a.metrics_block,
            "order": "round-robin",
            "templates": templates,
            "total": aeiou::metrics::to_json(&report.total),
            "groups": dryrun::groups_json(&report.total),
            "history": dryrun::history_json(&report.total),
            "datasets": projections.iter().map(|p| p.json()).collect::<Vec<_>>(),
        });
        aeiou::saved::write(path, serde_json::to_string_pretty(&doc)? + "\n").with_context(|| format!("{}", path.display()))?;
    }
    let emitted = match (&a.emit_trace, &report) {
        (Some(path), Some(report)) => {
            let identity = serde_json::json!({
                "abstract": loaded.ast.name,
                "sha256": loaded.sha256,
                "seed": cfg.seed,
                "replicas": cfg.replicas, "tp": params.scale.tp, "pp": params.scale.pp, "gpus": params.scale.gpus(),
                "fingerprint": format!("{:016x}", report.total.fingerprint),
                "order": "round-robin",
            });
            Some((path, aeiou::emit::write(&model, path, identity.as_object().expect("an object"))?))
        }
        _ => None,
    };
    let mut elapsed = started.elapsed();

    if filter.is_none() {
        progress.take();
    }
    if loaded.ast.posix.is_some() || loaded.ast.cache.is_some() {
        writeln!(out, "declared {}", aeiou::backend::declared(&loaded.ast)?.describe())?;
    }
    if loaded.ast.s3.is_some() {
        writeln!(out, "declared s3 {}", aeiou::backend::declared_s3(&loaded.ast)?.name())?;
    }
    writeln!(out, "seed {}  {}  params: {}", cfg.seed, aeiou::case::shape_line(params.scale, case.as_ref().map(|c| &c.lock)), params_line(&cfg))?;
    if let Some(line) = storage_line(&loaded.ast, &cfg, |_| "--st-blksize") {
        writeln!(out, "{line}")?;
    }
    let mut verdicts = aeiou::report::Doc::default();
    if let (Some(c), Some(view)) = (&case, &view) {
        for line in &view.lines {
            writeln!(out, "{line}")?;
        }
        let mut known = aeiou::case::resolve_facts(&loaded.ast, &projections, params.scale);
        known.extend(aeiou::case::param_facts(&params));
        judge_case(c, aeiou::case::When::Resolve, &known, &Default::default(), &mut out, &mut verdicts)?;
    }
    let one = match filter {
        Some(f) => {
            // its lines as they are walked: a long run's are gigabytes, more than memory holds
            out.flush()?;
            let (to, t0) = (f.to.clone(), std::time::Instant::now());
            let r = dryrun::run_ordered(&model, 1, Some(f), metrics, log.as_deref())?;
            if let Some(to) = to {
                to.flush()?;
            }
            elapsed += t0.elapsed();
            progress.take();
            if let (Some(steps), false) = (&a.steps, printed.load(std::sync::atomic::Ordering::Relaxed)) {
                writeln!(out, "no op of instance {} is in --steps {steps}", a.gpu.unwrap_or(0))?;
            }
            Some(r)
        }
        None => None,
    };
    let Some(report) = report.or(one) else { unreachable!("a walk of all or of one") };
    dryrun::write_report(&mut out, &report, ranks)?;
    let c = &report.total.total.counts;
    // (one instance alone may have nothing to do)
    if let Some(w) = whole.then(|| loaded.did_nothing(report.total.total.ops, c.contains_key(&aeiou::vm::OpKind::Read) || c.contains_key(&aeiou::vm::OpKind::Write), "planned")).flatten() {
        writeln!(out, "WARNING: {w}")?;
    }
    for said in model.writers.unsure() {
        writeln!(out, "{said}")?;
    }
    for p in projections {
        dryrun::write_projection(&mut out, p)?;
    }
    for w in model.datasets.iter().filter_map(|d| d.cut_to_slot()) {
        writeln!(out, "{w}")?;
    }
    if let Some((path, e)) = &emitted {
        writeln!(out, "emitted trace {}: {} line(s) on {} lane(s), {} open(s)", path.display(), e.lines, e.lanes, e.opens)?;
    }
    // the state at time zero `aeiou datagen` would make (contract 0.38, brief item 59), when the
    // plan has a history: a walk of its own, which a reader of its cost sees apart
    let roots = aeiou::state::roots(&loaded.ast)?;
    if whole && !roots.is_empty() && aeiou::vm::window_history(&model)? > 0 {
        out.flush()?;
        let t0 = std::time::Instant::now();
        let _progress = dryrun::Progress::start(dryrun::PROGRESS, |line| aeiou::eprintln_or_drop!("aeiou dry-run: the state at time zero: {line}"));
        let table = aeiou::state::canonical(&model, &roots, 1, 0, 0, None)?;
        for r in &roots {
            let (files, bytes) = table.count(&roots, r);
            writeln!(out, "state {r}/ at time zero: {files} files, {} (what `aeiou datagen` writes on an empty root)", dryrun::human_bytes(bytes))?;
        }
        writeln!(out, "state walk took {:.2?}: {} files in its table", t0.elapsed(), table.files.len())?;
    }
    writeln!(out, "dry-run took {:.2?}, the walk on {} thread(s)", elapsed, report.threads)?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// RC4: a dry run resolved its parameters again at every place that prints the run's scale,
    /// eight times in this one, each a check of the whole abstract against the given values.
    #[test]
    fn a_dry_run_resolves_its_parameters_once() {
        let dir = std::env::temp_dir().join(format!("aeiou-once-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (ast, m, t) = (dir.join("t.ast.json"), dir.join("m.json"), dir.join("t.jsonl"));
        std::fs::write(&ast, r#"{"ast": "0.36", "name": "t", "doc": "t", "params": {"n": {"default": 2}}, "datasets": {},
            "actors": {"app": {"body": [{"loop": {"index": "i", "to": {"param": "n"}, "body": [{"compute": {"ns": 5}}]}}]}}}"#).unwrap();
        let cli = Cli::try_parse_from(["aeiou", "dry-run", ast.to_str().unwrap(), "--replicas", "1", "--metrics-json", m.to_str().unwrap(), "--emit-trace", t.to_str().unwrap()]).unwrap_or_else(|e| panic!("{e}"));
        let Cmd::DryRun(a) = cli.cmd else { unreachable!() };
        dry_run(a, None).unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(aeiou::eval::PARAMS_RESOLVED.load(std::sync::atomic::Ordering::Relaxed), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `options::ALL_OPTIONS` is the set of long flags (and positionals) of every subcommand.
    #[test]
    fn all_options_lists_every_flag() {
        let cmd = Cli::command();
        let mut names = std::collections::BTreeSet::new();
        let mut collect = |c: &clap::Command| {
            for a in c.get_arguments() {
                if a.get_id() == "help" || a.get_id() == "version" {
                    continue;
                }
                names.insert(match a.get_long() {
                    Some(l) if l.starts_with("no-") => {
                        assert!(a.is_hide_set(), "--{l} is a negation twin and should be hidden");
                        continue;
                    }
                    Some(l) => l.trim_start_matches("[no-]").to_string(),
                    None => a.get_id().as_str().trim_end_matches("_path").to_string(),
                });
            }
        };
        collect(&cmd);
        for sub in cmd.get_subcommands() {
            collect(sub);
        }
        let listed: std::collections::BTreeSet<String> = options::ALL_OPTIONS.iter().map(|s| s.to_string()).collect();
        assert_eq!(names, listed);
    }
}

/// Each `trace` node's file whose reads a replay could not serve, and why (RC8).
fn unfilled(loaded: &aeiou::Loaded) -> Vec<(&str, String)> {
    let mut v: Vec<_> = loaded.traces.values().filter_map(|t| Some((t.name.as_str(), aeiou::trace::unfilled(&t.header.unfilled)?))).collect();
    v.sort();
    v
}

/// The same, said by what issues nothing: the plan is the trace's whatever a replay would read.
fn warn_unfilled(loaded: &aeiou::Loaded) {
    for (t, why) in unfilled(loaded) {
        aeiou::eprint_or_drop!("aeiou: WARNING: trace `{t}` {why}; `aeiou run` refuses it\n");
    }
}

/// Each `trace` node's file that is incomplete, or changes what it did not make, named on stderr before the run goes on.
fn warn_incomplete(loaded: &aeiou::Loaded) {
    warn_unfilled(loaded);
    let mut v: Vec<_> = loaded.traces.values().collect();
    v.sort_by(|x, y| x.name.cmp(&y.name));
    for t in v {
        for w in aeiou::trace::incomplete(t).into_iter().chain(aeiou::trace::changes(t)) {
            aeiou::eprint_or_drop!("aeiou: {w}");
        }
    }
}

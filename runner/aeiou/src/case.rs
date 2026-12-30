//! Use cases, benchmark rules, and the lock (contract 0.11, `DESIGN_REVIEW.md` §3.78): what
//! `--case NAME` and `--case-file PATH` read. A lock (`schema/lock.schema.json`, written by
//! `aeiou-params lock`, never edited) holds each run's abstract by its path below aeiou's
//! `workloads/` and its `ast_sha256`, every parameter with its state and source, the identity
//! options a fragment set, and a rules file's freeze and constraints. This module finds and
//! reads a lock, turns a run of it into the parameter layer the model is built from, computes
//! the **workload id** (the canonical resolved values, without the submission's required
//! values and the storage-reported numbers), and evaluates the constraints over the runner's
//! `fact.` and `result.` names at the time each is known.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::ast::Ast;
use crate::eval::{entry, ParamSet, State};

/// The `lock_version` this runner reads.
pub const LOCK_VERSION: u64 = 1;
/// A use case's lock beside its `case.toml`.
pub const LOCK_FILE: &str = "case.lock.json";
/// The runner's identity options a lock may set (§3.78 point 3), as its `run` table names them.
pub const IDENTITY: &[&str] = &["seed", "posix", "cache", "s3", "time_scale", "rank_rotate", "write_compress", "stale_window"];

/// An entry of a lock: its state and, unless required, its value.
pub type Entry = (State, Option<Value>);

#[derive(Debug, Clone)]
pub struct LockRun {
    /// The abstract's name, what `--case-run` names.
    pub name: String,
    /// The abstract's path below `workloads/`.
    pub abstract_rel: String,
    pub ast_sha256: String,
    pub params: BTreeMap<String, Entry>,
    pub sources: BTreeMap<String, String>,
    pub run: BTreeMap<String, Entry>,
}

#[derive(Debug, Clone)]
pub struct Constraint {
    pub text: String,
    pub expr: Value,
    pub names: Vec<String>,
    pub doc: Option<String>,
    /// Its failure makes the run invalid, not a valid run that did not pass (P7 (b), the host's
    /// lateness budget; `invalid = true` in the case).
    pub invalid: bool,
}

#[derive(Debug, Clone)]
pub struct Lock {
    pub path: String,
    /// SHA-256 of the file's bytes: the **file hash**, whether this is the exact file published.
    pub sha256: String,
    pub name: String,
    /// The case's attributes every result prints beside the GPU shape (`accelerator`,
    /// `model-architecture`; brief item 85, E3), as `aeiou-params lock` copied them.
    pub attributes: Vec<(String, String)>,
    pub runs: Vec<LockRun>,
    /// The rules' freeze locked every identity option (`identity_options: locked`).
    pub identity_frozen: bool,
    pub constraints: Vec<Constraint>,
    /// The file as read, embedded in the report (§3.78 point 14).
    pub doc: Value,
}

fn entries(v: Option<&Value>, what: &str) -> Result<BTreeMap<String, Entry>> {
    let mut out = BTreeMap::new();
    if let Some(v) = v {
        for (k, e) in v.as_object().ok_or_else(|| anyhow!("`{what}` is not an object"))? {
            out.insert(k.clone(), entry(e).with_context(|| format!("{what}: {k}"))?);
        }
    }
    Ok(out)
}

impl Lock {
    pub fn load(path: &Path) -> Result<Lock> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text, &path.display().to_string()).with_context(|| format!("lock {}", path.display()))
    }

    pub fn parse(text: &str, path: &str) -> Result<Lock> {
        use sha2::Digest;
        let sha256 = format!("{:x}", sha2::Sha256::digest(text.as_bytes()));
        let doc: Value = serde_json::from_str(text).context("not JSON")?;
        let ints = crate::canon::int_range_errors(text);
        if !ints.is_empty() {
            bail!("{}", ints.join("\n  "));
        }
        let o = doc.as_object().ok_or_else(|| anyhow!("not a JSON object"))?;
        let version = o.get("lock_version").and_then(Value::as_u64).ok_or_else(|| anyhow!("not a lock: no `lock_version` (aeiou-params lock writes one)"))?;
        if version != LOCK_VERSION {
            bail!("lock_version {version} (this runner reads {LOCK_VERSION})");
        }
        for k in o.keys() {
            if !matches!(k.as_str(), "lock_version" | "name" | "doc" | "attributes" | "runs" | "freeze" | "constraints" | "provenance") {
                bail!("unknown key `{k}`");
            }
        }
        let name = o.get("name").and_then(Value::as_str).ok_or_else(|| anyhow!("`name` missing"))?.to_string();
        let mut attributes = Vec::new();
        if let Some(a) = o.get("attributes") {
            for (k, v) in a.as_object().ok_or_else(|| anyhow!("attributes: not an object"))? {
                attributes.push((k.clone(), v.as_str().ok_or_else(|| anyhow!("attributes: `{k}` is not a string"))?.to_string()));
            }
        }
        let mut runs = Vec::new();
        for (i, r) in o.get("runs").and_then(Value::as_array).filter(|a| !a.is_empty()).ok_or_else(|| anyhow!("`runs` missing or empty"))?.iter().enumerate() {
            let s = |k: &str| r.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(|| anyhow!("runs/{i}: `{k}` missing"));
            let sources = r.get("sources").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
            let run = LockRun {
                name: s("name")?,
                abstract_rel: s("abstract")?,
                ast_sha256: s("ast_sha256")?,
                params: entries(r.get("params"), &format!("runs/{i}/params"))?,
                sources,
                run: entries(r.get("run"), &format!("runs/{i}/run"))?,
            };
            if let Some(k) = run.run.keys().find(|k| !IDENTITY.contains(&k.as_str())) {
                bail!("runs/{i}/run: `{k}` is not an identity option ({})", IDENTITY.join(", "));
            }
            // a run is named by its abstract: a second would be reached by no --case-run, and in no
            // workload id (RC4)
            if runs.iter().any(|r: &LockRun| r.name == run.name) {
                bail!("runs/{i}: a second run of `{}` (a lock names each abstract once: another run of one is another case)", run.name);
            }
            runs.push(run);
        }
        let identity_frozen = o.get("freeze").and_then(|f| f.get("identity_options")).and_then(Value::as_str) == Some("locked");
        let mut constraints = Vec::new();
        for (i, c) in o.get("constraints").and_then(Value::as_array).into_iter().flatten().enumerate() {
            constraints.push(Constraint {
                text: c.get("text").and_then(Value::as_str).ok_or_else(|| anyhow!("constraints/{i}: `text` missing"))?.to_string(),
                expr: c.get("expr").cloned().ok_or_else(|| anyhow!("constraints/{i}: `expr` missing"))?,
                names: c.get("names").and_then(Value::as_array).map(|a| a.iter().filter_map(|n| n.as_str().map(str::to_string)).collect()).unwrap_or_default(),
                doc: c.get("doc").and_then(Value::as_str).map(str::to_string),
                invalid: c.get("invalid").and_then(Value::as_bool).unwrap_or(false),
            });
        }
        Ok(Lock { path: path.to_string(), sha256, name, attributes, runs, identity_frozen, constraints, doc })
    }

    /// The run `--case-run` names: required when the lock has several, refused when it has one.
    pub fn run(&self, which: Option<&str>) -> Result<&LockRun> {
        let names = || self.runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>().join(", ");
        match (which, self.runs.len()) {
            (None, 1) => Ok(&self.runs[0]),
            (None, _) => crate::usage!("lock {} has {} runs ({}): name one with --case-run", self.name, self.runs.len(), names()),
            (Some(w), 1) => crate::usage!("--case-run {w}: lock {} has one run ({}); --case-run is for a lock of several", self.name, names()),
            (Some(w), _) => self.runs.iter().find(|r| r.name == w).ok_or_else(|| crate::usage::err(format!("--case-run {w}: lock {} has no run of that name ({})", self.name, names()))),
        }
    }
}

impl LockRun {
    /// The run's values as the layer under every file and `--param` of the command line: a
    /// lock's locked value is final there too. An entry whose value is a storage-reported rule
    /// keeps the abstract's source.
    pub fn param_set(&self, lock: &Lock) -> ParamSet {
        let (mut values, mut states, mut keep) = (BTreeMap::new(), BTreeMap::new(), BTreeSet::new());
        for (k, (state, v)) in &self.params {
            states.insert(k.clone(), *state);
            match v {
                Some(v) if v.get("from").is_some() => {
                    keep.insert(k.clone());
                }
                Some(v) => {
                    values.insert(k.clone(), v.clone());
                }
                None => {}
            }
        }
        ParamSet { path: format!("lock {}", lock.name), sha256: lock.sha256.clone(), abstract_name: self.name.clone(), ast_sha256: Some(self.ast_sha256.clone()), doc: None, values, states, keep }
    }
}

/// aeiou's `workloads/` directory: `--workloads DIR`, else beside the executable's `bin/` (the
/// release tarball), else the source checkout's (`runner/target/<profile>/aeiou`).
pub fn workloads_dir(given: Option<&Path>) -> Result<PathBuf> {
    if let Some(d) = given {
        if !d.is_dir() {
            crate::usage!("--workloads {}: not a directory", d.display());
        }
        return Ok(d.to_path_buf());
    }
    let exe = std::env::current_exe().context("the executable's path")?;
    let dir = exe.parent().unwrap_or(Path::new("."));
    for c in [dir.join("../workloads"), dir.join("../../../workloads")] {
        if c.is_dir() {
            return Ok(c.canonicalize().unwrap_or(c));
        }
    }
    crate::usage!("aeiou's workloads/ is not beside {} (bin/../workloads in a release): name it with --workloads DIR", exe.display())
}

/// The lock of `name` under `workloads`: a walk for every `case.lock.json`, matched by its
/// `name` (`mechanism/case`) or by its case alone; none or several refused, every match listed,
/// and with none every lock that could not be read, which may be the one named.
pub fn find(workloads: &Path, name: &str) -> Result<PathBuf> {
    let (mut found, mut unread, mut all) = (Vec::new(), Vec::new(), Vec::new());
    let mut stack = vec![workloads.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                stack.push(p);
            } else if p.file_name().and_then(|n| n.to_str()) == Some(LOCK_FILE) {
                match Lock::load(&p) {
                    Ok(l) if crate::listing::matches_name(&l.name, name) => found.push((l.name, p)),
                    Ok(l) => all.push(l.name),
                    Err(e) => unread.push(format!("{e:#}")),
                }
            }
        }
    }
    found.sort();
    unread.sort();
    let unread = match unread.len() {
        0 => String::new(),
        n => format!("; {n} lock{} could not be read:\n  {}", if n == 1 { "" } else { "s" }, unread.join("\n  ")),
    };
    match found.len() {
        1 => Ok(found.remove(0).1),
        0 => {
            all.sort();
            crate::usage!("--case {name}: no lock of that name under {} (a case's lock is cases/<case>/{LOCK_FILE}, made by `aeiou-params lock`){}{unread}", workloads.display(), crate::listing::not_found(&all, name))
        }
        _ => crate::usage!("--case {name}: {} locks match ({}): name it as mechanism/case", found.len(), found.iter().map(|(n, p)| format!("{n} at {}", p.display())).collect::<Vec<_>>().join(", ")),
    }
}

/// The workload id (§3.78 point 12): SHA-256 of the canonical form of what the run does. For
/// the run executed, every parameter's value in effect (the command line's replacements of a
/// default included), `{"required": true}` for a value the lock leaves to the submission, and
/// the rule for a storage-reported one, with the identity options in effect; for the lock's
/// other runs, their entries as the lock holds them. Never the lock's name, docs, sources,
/// constraints, or provenance: a corrected `doc` does not split the results.
/// The scale line with the case's attributes after it: `replicas R  tp T  pp P  gpus G`, then
/// `  accelerator A  model-architecture M` for those the lock carries (brief item 85, E3).
pub fn shape_line(scale: crate::eval::Scale, lock: Option<&Lock>) -> String {
    let mut s = scale.line();
    for (k, v) in lock.map(|l| l.attributes.as_slice()).unwrap_or_default() {
        s.push_str(&format!("  {k} {v}"));
    }
    s
}

pub fn workload_id(lock: &Lock, run: &LockRun, ast: &Ast, values: &BTreeMap<String, Value>, given: &BTreeSet<String>, options: &Value) -> String {
    let mut params = Map::new();
    for (name, p) in &ast.params {
        let state = run.params.get(name).map(|e| e.0);
        let required = state == Some(State::Required) || (state.is_none() && p.required());
        let v = if required {
            json!({"required": true})
        } else if let (Some(src), false) = (&p.source, given.contains(name) || matches!(run.params.get(name), Some((_, Some(v)))  if v.get("from").is_none())) {
            json!({"from": "st_blksize", "of": src.of, "fallback": src.fallback})
        } else {
            values.get(name).cloned().unwrap_or(Value::Null)
        };
        params.insert(name.clone(), v);
    }
    let entries_json = |m: &BTreeMap<String, Entry>| -> Value {
        Value::Object(m.iter().map(|(k, (_, v))| (k.clone(), v.clone().unwrap_or_else(|| json!({"required": true})))).collect())
    };
    let mut with: Vec<Value> = lock
        .runs
        .iter()
        .filter(|r| r.name != run.name)
        .map(|r| json!({"ast_sha256": r.ast_sha256, "params": entries_json(&r.params), "run": entries_json(&r.run)}))
        .collect();
    with.sort_by_key(|v| v["ast_sha256"].as_str().unwrap_or("").to_string());
    crate::canon::sha256_hex(&json!({
        "lock_version": LOCK_VERSION,
        "run": {"ast_sha256": run.ast_sha256, "params": Value::Object(params), "options": options},
        "with": with,
    }))
}

// ---------------------------------------------------------------- facts, results, constraints

/// When a name is known (§3.78 point 8): at resolve (from the parameters and `--replicas`), at the
/// gate (on the hosts, before any I/O), or after the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum When {
    Resolve,
    Gate,
    After,
}

impl When {
    pub fn name(self) -> &'static str {
        match self {
            When::Resolve => "resolve",
            When::Gate => "the gate",
            When::After => "after the run",
        }
    }
}

/// The runner's facts and results, each defined once here and in `runner/REFERENCE.md`;
/// changing a definition is a recorded decision.
pub const NAMES: &[(&str, When, &str)] = &[
    ("fact.replicas", When::Resolve, "R, the replicas of the run (--replicas): data-parallel replicas or engines"),
    ("fact.gpus", When::Resolve, "the GPUs of the run: R × tp × pp"),
    ("fact.dataset_bytes", When::Resolve, "the bytes of every dataset, as datagen writes them (dry-run's projection)"),
    ("fact.min_samples_per_replica", When::Resolve, "the least, over the consumed datasets, of floor(count / R): the distinct samples (or shards) one replica reads in an epoch"),
    ("fact.hosts", When::Gate, "the hosts of the run (--ranks)"),
    ("fact.sum_host_mem", When::Gate, "the hosts' memory summed, each host's MemTotal or its cgroup memory.max, whichever is less"),
    ("fact.min_host_mem", When::Gate, "the least of the hosts' memory, as fact.sum_host_mem counts it"),
    ("fact.max_replicas_per_host", When::Gate, "the most replicas one host runs: ceil(R / hosts)"),
    ("result.elapsed_s", When::After, "the run's elapsed seconds, from the start gate to the end"),
    ("result.busy_fraction", When::After, "compute x time-scale / (compute x time-scale + stall) over every take of every instance but each instance's first"),
    ("result.min_gpu_busy_fraction", When::After, "the least, over the instances that take, of the busy fraction of that instance's takes but its first"),
];

/// A measured group's statistics, `result.group.<measure>.<stat>` (brief item 72 (7) step 5;
/// outside a timeline since contract 0.24; `result.span.` until contract 0.36): D's count, sum,
/// nearest-rank p50 and p99, and maximum, and the worst 5-minute window's p99 by start (planned,
/// or the run's clock outside a timeline), in seconds. And `pPP_cCC_s` (contract 0.36, P6 (b)):
/// the upper bound of a CC % confidence interval for D's PPth percentile, distribution-free,
/// the order statistic of rank r, the least with P(Binomial(n, PP/100) < r) >= CC/100;
/// infinite (no bound) when no rank up to the count reaches it.
pub const SPAN_STATS: &[(&str, &str)] = &[
    ("count", "the spans of that name that ended"),
    ("sum_s", "their D summed"),
    ("p50_s", "D's nearest-rank median"),
    ("p90_s", "D's nearest-rank 90th percentile"),
    ("p99_s", "D's nearest-rank 99th percentile"),
    ("max_s", "D's largest"),
    ("window_p99_s", "the largest, over the 5-minute windows of planned start, of a window's p99"),
    ("late_share", "the host's lateness summed over them, a fraction of their D summed"),
    ("added_p50_s", "in a timeline, what each took past its D on the demand clock, nearest-rank median"),
    ("added_p90_s", "the same, nearest-rank 90th percentile"),
    ("added_p99_s", "the same, nearest-rank 99th percentile"),
    ("added_max_s", "the same, largest"),
    ("open", "a keyed measured group's judged instances that nothing closed, never counted in the rest (contract 0.39: a turn the cut at W + M left open)"),
];

/// The lag of a timeline's body lanes that issued ops, `result.lag.<stat>`: their final L, in
/// seconds (worker and eviction lanes' L is never carried, so not among them).
pub const LAG_STATS: &[(&str, &str)] = &[("p50_s", "the lanes' final L, nearest-rank median"), ("p99_s", "nearest-rank 99th percentile"), ("max_s", "largest")];

fn is_ident(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
}

/// The counter a `result.count.<name>` or `result.count.<name>.judged` reads (contract 0.39),
/// and whether it is the judged window's part.
pub fn count_name(name: &str) -> Option<(&str, bool)> {
    let rest = name.strip_prefix("result.count.")?;
    let (n, judged) = match rest.split_once('.') {
        Some((n, "judged")) => (n, true),
        Some(_) => return None,
        None => (rest, false),
    };
    is_ident(n).then_some((n, judged))
}

/// The statistics of an `emit` a `result.emit.NAME.STAT` name reads (contract 0.41): an
/// instant's `raw`, a `hist`'s the rest; the bare name its value.
pub const EMIT_STATS: &[&str] = &["raw", "count", "mean", "p50", "p90", "p99", "max"];

/// The `emit` a `result.emit.<name>[.<stat>]` name reads (contract 0.41), with the statistic
/// (`""` for its value).
pub fn emit_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("result.emit.")?;
    let (n, stat) = rest.split_once('.').unwrap_or((rest, ""));
    (is_ident(n) && (stat.is_empty() || EMIT_STATS.contains(&stat))).then_some((n, stat))
}

/// The marks of a phase a `result.phase.NAME.MARK` name reads (contract 0.41).
pub const PHASE_MARKS: &[&str] = &["start_s", "end_s", "wall_s"];

/// The phase a `result.phase.<name>.<start_s|end_s|wall_s>` name reads (contract 0.41): any
/// phase name, hyphens, dots, and spaces among it, the last dot's suffix the mark.
/// `aeiou-params lock` wrote the name out of the constraint's text (`lock.py`), and both are held
/// to `schema/constraint-names.json`.
fn phase_name(name: &str) -> Option<(&str, &str)> {
    let (n, stat) = name.strip_prefix("result.phase.")?.rsplit_once('.')?;
    PHASE_MARKS.contains(&stat).then_some((n, stat))
}

/// The measured group a `result.group.<measure>.<stat>` name reads, with the statistic.
fn span_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("result.group.")?;
    let (span, stat) = rest.split_once('.')?;
    (is_ident(span) && (SPAN_STATS.iter().any(|(s, _)| *s == stat) || bound_stat(stat).is_some() || late_stat(stat).is_some())).then_some((span, stat))
}

/// The percentile of a lateness statistic, `late_pPP_s` (contract 0.37): of each judged
/// instance's host lateness summed over its lane's ops, a whole percent from 1 to 99.
pub fn late_stat(stat: &str) -> Option<u32> {
    let p = stat.strip_prefix("late_p")?.strip_suffix("_s")?;
    (!p.is_empty() && p.len() <= 2 && p.bytes().all(|b| b.is_ascii_digit()) && !p.starts_with('0')).then(|| p.parse().ok()).flatten()
}

/// The percentile and confidence of a bound's statistic, `pPP_cCC_s`, each a whole percent
/// from 1 to 99.
pub fn bound_stat(stat: &str) -> Option<(u32, u32)> {
    let (p, c) = stat.strip_prefix('p')?.strip_suffix("_s")?.split_once("_c")?;
    let num = |x: &str| (!x.is_empty() && x.len() <= 2 && x.bytes().all(|b| b.is_ascii_digit()) && !x.starts_with('0')).then(|| x.parse::<u32>().ok()).flatten();
    Some((num(p)?, num(c)?))
}

/// The rank, from 1, of the order statistic that bounds the `p`th quantile above with
/// confidence `conf`, distribution-free, among `n` values: the least r with
/// P(Binomial(n, p) < r) >= conf; `None` when no r up to n does (too few values).
pub fn bound_rank(n: usize, p: f64, conf: f64) -> Option<usize> {
    // the binomial's cumulative from k = 0, in logarithms: its terms underflow at a large n
    let (lp, lq) = (p.ln(), (1.0 - p).ln());
    let mut term = n as f64 * lq; // ln P(X = 0)
    let mut cum = term;
    // a sum that equals the confidence reaches it, whatever its logarithm's last bits (2026-12-30, RC5)
    let target = conf.ln() - 1e-9;
    for k in 0..n {
        // cum is ln P(X <= k) = ln P(X < k + 1)
        if cum >= target {
            return Some(k + 1);
        }
        term += ((n - k) as f64).ln() - ((k + 1) as f64).ln() + lp - lq;
        cum = cum.max(term) + (-(cum - term).abs()).exp().ln_1p();
    }
    None
}

/// The bound of `pPP_cCC_s` over D's values sorted ascending, in nanoseconds; infinite when the
/// values are too few to bound it.
pub fn bound_of(sorted: &[i64], p: u32, c: u32) -> f64 {
    match bound_rank(sorted.len(), p as f64 / 100.0, c as f64 / 100.0) {
        Some(r) => sorted[r - 1] as f64,
        None => f64::INFINITY,
    }
}

pub fn when_of(name: &str) -> Option<When> {
    if let Some((_, w, _)) = NAMES.iter().find(|(n, _, _)| *n == name) {
        return Some(*w);
    }
    // a case's own constraint over its parameters (brief item 85, E6): known at resolve;
    // `check_param_names` holds each to a declared number when the lock is read
    if name.strip_prefix("param.").is_some_and(is_ident) {
        return Some(When::Resolve);
    }
    if span_name(name).is_some() || count_name(name).is_some() || emit_name(name).is_some() || phase_name(name).is_some()
        || name.strip_prefix("result.lag.").is_some_and(|s| LAG_STATS.iter().any(|(x, _)| *x == s))
    {
        return Some(When::After);
    }
    None
}

/// The constraints certain to fail once a window of planned start closes above them (the user's
/// choice of 2026-11-14): of the form `result.group.MEASURE.window_p99_s <= C` (or `<`), or `.max_s`,
/// a maximum over windows, so one window above C decides it. Others are judged after the run. A
/// window's p99 is of every instance's spans in it, and an instance sees its own, so one is
/// watched only of a group a single instance of the whole run has (`alone`); a largest D is the
/// largest whoever has it (RC4: one replica's window above C stopped a run whose own was under it).
pub fn watches(lock: &Lock, alone: &dyn Fn(&str) -> bool) -> Vec<crate::exec::Watch> {
    let mut out = Vec::new();
    for c in &lock.constraints {
        let Some(o) = c.expr.as_object().filter(|o| o.len() == 1) else { continue };
        let (op, args) = o.iter().next().expect("one");
        let strict = match op.as_str() {
            "le" => false,
            "lt" => true,
            _ => continue,
        };
        let Some([l, r]) = args.as_array().map(|a| a.as_slice()).and_then(|a| <&[Value; 2]>::try_from(a).ok()) else { continue };
        let (Some(name), Some(limit)) = (l.get("result").and_then(Value::as_str), r.as_f64()) else { continue };
        let full = format!("result.{name}");
        let Some((span, stat)) = span_name(&full) else { continue };
        let max = match stat {
            "max_s" => true,
            "window_p99_s" if alone(span) => false,
            _ => continue,
        };
        out.push(crate::exec::Watch { span: span.to_string(), max, limit_ns: (limit * 1e9).round() as i64, strict, text: c.text.clone() });
    }
    out
}

/// Every constraint's `result.group.<measure>.` names a measured group the abstract declares
/// (`spans`): checked when the lock is read, so a misspelled one fails before the run, not after.
pub fn check_span_names(lock: &Lock, spans: &BTreeSet<String>) -> Result<()> {
    for c in &lock.constraints {
        for n in names_in(&c.expr) {
            if let Some((span, _)) = span_name(&n) {
                if !spans.contains(span) {
                    let have = if spans.is_empty() { "none".to_string() } else { spans.iter().cloned().collect::<Vec<_>>().join(", ") };
                    bail!("constraint `{}`: the abstract measures no group `{span}` (its measured groups: {have})", c.text);
                }
            }
        }
    }
    Ok(())
}

/// Every constraint's `result.count.NAME` names a `count` of the abstract (contract 0.39), checked
/// when the lock is read, as the measured groups are.
pub fn check_count_names(lock: &Lock, counts: &BTreeSet<String>) -> Result<()> {
    for c in &lock.constraints {
        for n in names_in(&c.expr) {
            if let Some((name, _)) = count_name(&n) {
                if !counts.contains(name) {
                    let have = if counts.is_empty() { "none".to_string() } else { counts.iter().cloned().collect::<Vec<_>>().join(", ") };
                    bail!("constraint `{}`: the abstract counts no `{name}` (its counts: {have})", c.text);
                }
            }
        }
    }
    Ok(())
}

/// The labels the abstract's phases can have: every name written out, in either arm of a `cond`
/// and any of a `table` among them, and whether some phase's name is computed another way (a
/// parameter, a number), so that it can be anything.
fn phase_labels(ast: &Ast) -> (BTreeSet<String>, bool) {
    use crate::ast::{Expr, ExprLike, ExprNode, Literal, Node};
    fn like(e: &ExprLike, out: &mut (BTreeSet<String>, bool)) {
        match e {
            ExprLike::Expr(e) => label(e, out),
            _ => out.1 = true,
        }
    }
    fn label(e: &Expr, out: &mut (BTreeSet<String>, bool)) {
        match e {
            Expr::Lit(Literal::Str(s)) => {
                out.0.insert(s.clone());
            }
            Expr::Node(n) => match n.as_ref() {
                ExprNode::Cond(c) => {
                    like(&c.then, out);
                    like(&c.otherwise, out);
                }
                ExprNode::Table(t) if t.values.is_some() => t.arms().for_each(|a| like(a, out)),
                _ => out.1 = true,
            },
            _ => out.1 = true,
        }
    }
    let out = std::cell::RefCell::new((BTreeSet::new(), false));
    ast.any_node(&|n| {
        if let Node::Phase { name, .. } = n {
            label(name, &mut out.borrow_mut());
        }
        false
    });
    out.into_inner()
}

/// Every constraint's `result.` name is one a run of the abstract can produce (RC3 review): its
/// `emit` declared, with the statistic its reduction has; its phase declared; a lag, of an
/// abstract with a timeline whose lanes have one (`Ast::has_lag`); what a group's instances took
/// past the demand clock, of one with a timeline; a busy fraction
/// of one that takes; and the samples a replica reads, of one that consumes a dataset. Checked when the lock is read, as the groups and counts are;
/// `aeiou-params lock` refuses the same (`lock.py`), both held to `schema/constraint-names.json`.
pub fn check_result_names(lock: &Lock, ast: &Ast) -> Result<()> {
    use crate::ast::{Node, Reduce};
    let (phases, open) = phase_labels(ast);
    let emits = std::cell::RefCell::new(BTreeMap::new());
    ast.any_node(&|n| {
        if let Node::Emit { name, reduce, instant, .. } = n {
            emits.borrow_mut().insert(name.clone(), (*reduce, *instant));
        }
        false
    });
    let emits = emits.into_inner();
    let list = |v: Vec<&str>| if v.is_empty() { "none".to_string() } else { v.join(", ") };
    for c in &lock.constraints {
        for n in names_in(&c.expr) {
            let why = if let Some((name, stat)) = emit_name(&n) {
                match emits.get(name) {
                    None => format!("the abstract emits no `{name}` (its emits: {})", list(emits.keys().map(String::as_str).collect())),
                    Some((Reduce::Hist, _)) if stat.is_empty() || stat == "raw" => {
                        format!("the abstract reduces `{name}` by `hist`, read as result.emit.{name}.{{{}}}", EMIT_STATS[1..].join(","))
                    }
                    Some((Reduce::Hist, _)) => continue,
                    Some((_, true)) if stat == "raw" => continue,
                    Some(_) if stat.is_empty() => continue,
                    Some((_, instant)) => format!("the abstract reduces `{name}` to one value, read as result.emit.{name}{}", if *instant { " or its .raw" } else { "" }),
                }
            } else if let Some((name, _)) = phase_name(&n) {
                if open || phases.contains(name) {
                    continue;
                }
                format!("the abstract has no phase `{name}` (its phases: {})", list(phases.iter().map(String::as_str).collect()))
            } else if n.starts_with("result.lag.") && ast.has_timeline() && !ast.has_lag() {
                format!("no `{n}` is measured of this abstract: every timeline is `order: \"run\"`, whose plan holds the run's waits (constrain a measured group's D or added latency)")
            } else if (n.starts_with("result.lag.") || span_name(&n).is_some_and(|(_, stat)| stat.starts_with("added_"))) && !ast.has_timeline() {
                format!("`{n}` is of a timeline's lanes, and the abstract has no timeline")
            } else if matches!(n.as_str(), "result.busy_fraction" | "result.min_gpu_busy_fraction") && !ast.any_node(&|x| matches!(x, Node::Take { .. })) {
                format!("`{n}` is of an instance's takes, and the abstract has no `take`")
            } else if n == "fact.min_samples_per_replica" && !ast.datasets.values().any(|d| !matches!(d.access, crate::ast::Access::Indexed)) {
                format!("`{n}` is of consumed datasets, and the abstract has none")
            } else {
                continue;
            };
            bail!("constraint `{}`: {why}", c.text);
        }
    }
    Ok(())
}

/// Every constraint's `param.NAME` (a case's own, over its parameters; brief item 85, E6) names a
/// number the abstract declares and resolve knows: never the run's scale, which is `fact.replicas`
/// and `fact.gpus`, nor a parameter the storage reports, known only at the gate. Checked when the
/// lock is read, as the spans are.
pub fn check_param_names(lock: &Lock, ast: &Ast) -> Result<()> {
    for c in &lock.constraints {
        for n in names_in(&c.expr) {
            let Some(p) = n.strip_prefix("param.") else { continue };
            if matches!(p, "replicas" | "gpus") {
                bail!("constraint `{}`: `{n}` is the run's scale, read as fact.{p}", c.text);
            }
            let Some(decl) = ast.params.get(p) else {
                if matches!(p, "tp" | "pp") {
                    continue;
                }
                bail!("constraint `{}`: the abstract declares no parameter `{p}`", c.text);
            };
            if !matches!(decl.kind, crate::ast::Kind::Int | crate::ast::Kind::Float) {
                bail!("constraint `{}`: parameter `{p}` is not a number", c.text);
            }
            if decl.source.is_some() {
                bail!("constraint `{}`: parameter `{p}` is the storage's, known only at the gate", c.text);
            }
        }
    }
    Ok(())
}

/// The parameters a case's constraints read (`param.NAME`): every number in effect, and `tp` and
/// `pp` of the run's scale.
pub fn param_facts(params: &crate::eval::Params) -> BTreeMap<String, Num> {
    use crate::ast::{Literal, PValue};
    let mut out: BTreeMap<String, Num> = params.values.iter().filter_map(|(k, v)| match v {
        PValue::Scalar(Literal::Int(n)) => Some((format!("param.{k}"), Num::I(*n))),
        PValue::Scalar(Literal::Float(x)) => Some((format!("param.{k}"), Num::F(*x))),
        _ => None,
    }).collect();
    out.insert("param.tp".into(), Num::I(params.scale.tp));
    out.insert("param.pp".into(), Num::I(params.scale.pp));
    out
}

impl Constraint {
    /// The time it is checked: the latest of its names'; a name the runner does not define is
    /// refused, so a misspelled result fails at resolve, never after a long run.
    pub fn when(&self) -> Result<When> {
        let mut w = When::Resolve;
        for n in names_in(&self.expr) {
            w = w.max(when_of(&n).ok_or_else(|| {
                let span: Vec<&str> = SPAN_STATS.iter().map(|(s, _)| *s).collect();
                let lag: Vec<&str> = LAG_STATS.iter().map(|(s, _)| *s).collect();
                anyhow!("constraint `{}`: `{n}` is not a name of the runner ({}, result.group.MEASURE.{{{},pPP_cCC_s}}, result.lag.{{{}}}, result.count.NAME[.judged], result.emit.NAME[.{{{}}}], result.phase.NAME.{{start_s,end_s,wall_s}})", self.text, NAMES.iter().map(|(n, _, _)| *n).collect::<Vec<_>>().join(", "), span.join(","), lag.join(","), EMIT_STATS.join(","))
            })?);
        }
        Ok(w)
    }
}

fn names_in(e: &Value) -> Vec<String> {
    let mut out = Vec::new();
    fn walk(e: &Value, out: &mut Vec<String>) {
        match e {
            Value::Object(o) => {
                for (k, v) in o {
                    match (k.as_str(), v.as_str()) {
                        ("fact" | "result" | "param", Some(n)) => out.push(format!("{k}.{n}")),
                        _ => walk(v, out),
                    }
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    walk(e, &mut out);
    out
}

/// A number of a constraint: integer arithmetic where both operands are integers (`div` the
/// floor and `mod` Euclidean, as the abstract's), a float otherwise; a comparison is 1 or 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Num {
    I(i64),
    F(f64),
}

impl Num {
    pub fn f(self) -> f64 {
        match self {
            Num::I(n) => n as f64,
            Num::F(x) => x,
        }
    }

    fn truth(self) -> bool {
        self.f() != 0.0
    }

    pub fn show(self) -> String {
        match self {
            Num::I(n) => n.to_string(),
            Num::F(x) => format!("{x}"),
        }
    }
}

/// The value of a constraint's expression, its names read through `get`.
pub fn eval(e: &Value, get: &dyn Fn(&str) -> Option<Num>) -> Result<Num> {
    Ok(match e {
        Value::Number(n) => n.as_i64().map(Num::I).or_else(|| n.as_f64().map(Num::F)).ok_or_else(|| anyhow!("{n}: not a number"))?,
        Value::Bool(b) => Num::I(*b as i64),
        Value::Object(o) if o.len() == 1 => {
            let (k, v) = o.iter().next().expect("one key");
            let args = |n: usize| -> Result<Vec<Num>> {
                let a = v.as_array().filter(|a| a.len() == n).ok_or_else(|| anyhow!("`{k}` takes {n} operands"))?;
                a.iter().map(|x| eval(x, get)).collect()
            };
            let two = |f: fn(i64, i64) -> Option<i64>, g: fn(f64, f64) -> f64| -> Result<Num> {
                let a = args(2)?;
                Ok(match (a[0], a[1]) {
                    (Num::I(x), Num::I(y)) => Num::I(f(x, y).ok_or_else(|| anyhow!("`{k}` of {x} and {y} is not an integer of 64 bits"))?),
                    (x, y) => Num::F(g(x.f(), y.f())),
                })
            };
            // two integers compare as integers: a byte count passes 2^53, where an f64 rounds
            let cmp = |f: fn(Option<std::cmp::Ordering>) -> bool| -> Result<Num> {
                let a = args(2)?;
                let o = match (a[0], a[1]) {
                    (Num::I(x), Num::I(y)) => Some(x.cmp(&y)),
                    (x, y) => x.f().partial_cmp(&y.f()),
                };
                Ok(Num::I(f(o) as i64))
            };
            let nonzero = |op: &str| -> Result<()> {
                let a = args(2)?;
                if a[1].f() == 0.0 {
                    bail!("`{op}` by zero");
                }
                Ok(())
            };
            match k.as_str() {
                "fact" | "result" | "param" => {
                    let n = format!("{k}.{}", v.as_str().unwrap_or(""));
                    get(&n).ok_or_else(|| anyhow!("`{n}` is not known here"))?
                }
                "add" => two(i64::checked_add, |x, y| x + y)?,
                "sub" => two(i64::checked_sub, |x, y| x - y)?,
                "mul" => two(i64::checked_mul, |x, y| x * y)?,
                "div" => {
                    nonzero("div")?;
                    two(crate::eval::floor_div, |x, y| (x / y).floor())?
                }
                "mod" => {
                    nonzero("mod")?;
                    two(|x, y| x.checked_rem_euclid(y), |x, y| x.rem_euclid(y))?
                }
                "min" => two(|x, y| Some(x.min(y)), f64::min)?,
                "max" => two(|x, y| Some(x.max(y)), f64::max)?,
                "neg" => match eval(v, get)? {
                    Num::I(x) => Num::I(x.checked_neg().ok_or_else(|| anyhow!("`neg` of {x}"))?),
                    Num::F(x) => Num::F(-x),
                },
                "eq" => cmp(|o| o.is_some_and(|o| o.is_eq()))?,
                "ne" => cmp(|o| !o.is_some_and(|o| o.is_eq()))?,
                "lt" => cmp(|o| o.is_some_and(|o| o.is_lt()))?,
                "le" => cmp(|o| o.is_some_and(|o| o.is_le()))?,
                "gt" => cmp(|o| o.is_some_and(|o| o.is_gt()))?,
                "ge" => cmp(|o| o.is_some_and(|o| o.is_ge()))?,
                "and" => {
                    let a = args(2)?;
                    Num::I((a[0].truth() && a[1].truth()) as i64)
                }
                "or" => {
                    let a = args(2)?;
                    Num::I((a[0].truth() || a[1].truth()) as i64)
                }
                "not" => Num::I(!eval(v, get)?.truth() as i64),
                other => bail!("`{other}` is not an operator of a constraint"),
            }
        }
        other => bail!("{other}: not an expression of a constraint"),
    })
}

/// A constraint's verdict, as the header and the report give it.
#[derive(Debug, Clone)]
pub struct Verdict {
    pub text: String,
    pub doc: Option<String>,
    /// A failure of it makes the run invalid.
    pub invalid: bool,
    pub when: When,
    pub passed: bool,
    /// Each name it read with its number.
    pub numbers: Vec<(String, String)>,
}

impl Verdict {
    pub fn line(&self) -> String {
        format!(
            "{} {}{}  ({})",
            if self.passed { "pass" } else { "FAIL" },
            self.text,
            self.doc.as_ref().map(|d| format!("  [{d}]")).unwrap_or_default(),
            self.numbers.iter().map(|(n, v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ")
        )
    }

    pub fn json(&self) -> Value {
        json!({"expr": self.text, "doc": self.doc, "when": self.when.name(), "passed": self.passed, "invalid": self.invalid, "numbers": self.numbers.iter().map(|(n, v)| (n.clone(), Value::String(v.clone()))).collect::<Map<_, _>>()})
    }
}

/// The verdicts of the constraints checked at `when`, every name read through `get`. One that
/// reads a name `absent` (known to have no value, and why) does not pass, whatever its form.
pub fn judge(lock: &Lock, when: When, get: &dyn Fn(&str) -> Option<Num>, absent: &BTreeMap<String, &'static str>) -> Result<Vec<Verdict>> {
    let mut out = Vec::new();
    for c in &lock.constraints {
        if c.when()? != when {
            continue;
        }
        let names: BTreeSet<String> = names_in(&c.expr).into_iter().collect();
        let passed = !names.iter().any(|n| absent.contains_key(n)) && eval(&c.expr, get).with_context(|| format!("constraint `{}`", c.text))?.truth();
        let invalid = c.invalid && !names.iter().any(|n| absent.get(n) == Some(&STOPPED));
        let numbers = names.into_iter().map(|n| { let v = absent.get(&n).map(|why| format!("no value: {why}")).or_else(|| get(&n).map(Num::show)).unwrap_or_default(); (n, v) }).collect();
        out.push(Verdict { text: c.text.clone(), doc: c.doc.clone(), invalid, when, passed, numbers });
    }
    Ok(out)
}

/// The constraints judged at resolve whose every name is in `known` that fail, before anything
/// else is done: a dry run's walk follows them (a case's startup check over its parameters,
/// brief item 85, E6), so a mis-sized case is refused by its check, not by its walk.
pub fn failed_early(lock: &Lock, known: &BTreeMap<String, Num>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for c in &lock.constraints {
        if c.when()? != When::Resolve || !names_in(&c.expr).iter().all(|n| known.contains_key(n)) {
            continue;
        }
        if !eval(&c.expr, &|n| known.get(n).copied()).with_context(|| format!("constraint `{}`", c.text))?.truth() {
            out.push(c.text.clone());
        }
    }
    Ok(out)
}

/// The facts known at resolve (`fact.replicas`, `fact.gpus`, `fact.dataset_bytes`,
/// `fact.min_samples_per_replica`): from the run's scale and each dataset's projection, what
/// `aeiou datagen` writes. Bytes past 2^63-1 are that many (RC5: they came out negative, so a
/// constraint that a corpus be large enough refused the largest).
pub fn resolve_facts(ast: &Ast, projections: &[crate::project::Projection], scale: crate::eval::Scale) -> BTreeMap<String, Num> {
    let mut out = BTreeMap::new();
    let replicas = scale.replicas;
    out.insert("fact.replicas".into(), Num::I(replicas));
    out.insert("fact.gpus".into(), Num::I(scale.gpus()));
    out.insert("fact.dataset_bytes".into(), Num::I(i64::try_from(projections.iter().map(|p| p.bytes as u128).sum::<u128>()).unwrap_or(i64::MAX)));
    let consumed = projections.iter().filter(|p| ast.datasets.get(&p.name).is_some_and(|d| !matches!(d.access, crate::ast::Access::Indexed)));
    if let Some(m) = consumed.map(|p| p.samples.div_euclid(replicas.max(1))).min() {
        out.insert("fact.min_samples_per_replica".into(), Num::I(m));
    }
    out
}

/// The facts known at the gate, from every host's facts (`run::host_facts`, in its Hello):
/// `fact.hosts`, `fact.max_replicas_per_host`, and, when every host knows its memory,
/// `fact.sum_host_mem` and `fact.min_host_mem` (each host's `MemTotal` or cgroup `memory.max`,
/// whichever is less).
pub fn gate_facts(hosts: &[Value], replicas: i64) -> BTreeMap<String, Num> {
    let mut out = BTreeMap::new();
    let n = hosts.len().max(1) as i64;
    out.insert("fact.hosts".into(), Num::I(n));
    out.insert("fact.max_replicas_per_host".into(), Num::I((replicas + n - 1) / n));
    let mem: Option<Vec<i64>> = hosts
        .iter()
        .map(|f| {
            let total = f["memory"].as_u64()?;
            Some(f["cgroup_memory_max"].as_u64().map_or(total, |c| c.min(total)) as i64)
        })
        .collect();
    if let Some(mem) = mem.filter(|m| !m.is_empty()) {
        out.insert("fact.sum_host_mem".into(), Num::I(mem.iter().sum()));
        out.insert("fact.min_host_mem".into(), Num::I(*mem.iter().min().expect("not empty")));
    }
    out
}

/// The results known after the run, from the (merged) report: `result.elapsed_s`, and the busy
/// fractions over every take but each instance's first, which waits on the pipeline filling.
/// Every name a lock's constraints read.
pub fn constraint_names(lock: &Lock) -> Vec<String> {
    lock.constraints.iter().flat_map(|c| names_in(&c.expr)).collect()
}

/// The run's results: every fixed name, and of `wanted` (the names a lock's constraints read)
/// each measured group's bound, `pPP_cCC_s`, which has no fixed list.
pub fn results(report: &crate::run::Report, wanted: &[String]) -> BTreeMap<String, Num> {
    let mut out = BTreeMap::new();
    out.insert("result.elapsed_s".into(), Num::F(report.elapsed.as_secs_f64()));
    let busy = |takes: &[crate::run::TakeRec]| {
        let (c, s) = takes.iter().skip(1).fold((0u64, 0u64), |(c, s), t| (c + t.compute_ns, s + t.stall_ns));
        (c, s)
    };
    let per: Vec<(u64, u64)> = report.actors.iter().filter(|a| a.takes.len() > 1).map(|a| busy(&a.takes)).collect();
    if !per.is_empty() {
        let (c, s) = per.iter().fold((0, 0), |(c, s), (x, y)| (c + x, s + y));
        out.insert("result.busy_fraction".into(), Num::F(crate::report::busy(c, s, report.time_scale)));
        let least = per.iter().map(|(c, s)| crate::report::busy(*c, *s, report.time_scale)).fold(f64::INFINITY, f64::min);
        out.insert("result.min_gpu_busy_fraction".into(), Num::F(least));
    }
    // a timeline's spans and its lanes' lag (brief item 72 (7) step 5)
    let s = |ns: i64| Num::F(ns as f64 / 1e9);
    for (name, ds) in &report.stats.spans {
        let m = crate::exec::summarize(ds);
        out.insert(format!("result.group.{name}.count"), Num::I(m.count as i64));
        out.insert(format!("result.group.{name}.sum_s"), s(m.sum));
        if !report.stats.stopped {
            out.insert(format!("result.group.{name}.open"), Num::I(report.stats.tally.open.get(name.as_str()).copied().unwrap_or(0) as i64));
        }
        // nothing judged: how many, and no more (`absent`)
        if ds.is_empty() {
            continue;
        }
        out.insert(format!("result.group.{name}.p50_s"), s(m.p50));
        out.insert(format!("result.group.{name}.p90_s"), s(m.p90));
        out.insert(format!("result.group.{name}.p99_s"), s(m.p99));
        out.insert(format!("result.group.{name}.max_s"), s(m.max));
        out.insert(format!("result.group.{name}.window_p99_s"), s(m.window_p99));
        out.insert(format!("result.group.{name}.late_share"), Num::F(m.late_share));
        if let Some(x) = m.added_max {
            out.insert(format!("result.group.{name}.added_p50_s"), s(m.added_p50));
            out.insert(format!("result.group.{name}.added_p90_s"), s(m.added_p90));
            out.insert(format!("result.group.{name}.added_p99_s"), s(m.added_p99));
            out.insert(format!("result.group.{name}.added_max_s"), s(x));
        }
    }
    // a keyed group whose every judged instance was left open has no D, its count alone
    for (name, n) in report.stats.tally.open.iter().filter(|_| !report.stats.stopped) {
        out.entry(format!("result.group.{name}.open")).or_insert(Num::I(*n as i64));
    }
    // each `emit` and each phase's marks (contract 0.41)
    for (name, v) in crate::run::emitted(report) {
        out.insert(format!("result.{name}"), Num::F(v));
    }
    // each `count` (contract 0.39): from time zero on, and the judged window's part
    for (name, c) in report.stats.tally.counts.iter().filter(|_| !report.stats.stopped) {
        out.insert(format!("result.count.{name}"), Num::I(c.total));
        out.insert(format!("result.count.{name}.judged"), Num::I(c.judged));
    }
    for w in wanted {
        let Some((g, stat)) = span_name(w) else { continue };
        let Some(ds) = report.stats.spans.get(g).filter(|ds| !ds.is_empty()) else { continue };
        if let Some(p) = late_stat(stat) {
            let mut l: Vec<i64> = ds.iter().map(|x| x.2).collect();
            l.sort_unstable();
            out.insert(w.clone(), s(crate::exec::quantile(&l, p as f64 / 100.0)));
            continue;
        }
        let Some((p, c)) = bound_stat(stat) else { continue };
        let mut d: Vec<i64> = ds.iter().map(|x| x.1).collect();
        d.sort_unstable();
        out.insert(w.clone(), Num::F(bound_of(&d, p, c) / 1e9));
    }
    if !report.stats.lane_lag.is_empty() {
        let mut l = report.stats.lane_lag.clone();
        l.sort_unstable();
        out.insert("result.lag.p50_s".into(), s(crate::exec::quantile(&l, 0.5)));
        out.insert("result.lag.p99_s".into(), s(crate::exec::quantile(&l, 0.99)));
        out.insert("result.lag.max_s".into(), s(*l.last().unwrap()));
    }
    out
}

/// Why a statistic of a measured group has no value: none of its instances was judged.
pub const NONE_JUDGED: &str = "no instance of the group was judged";

/// Why a phase's marks have no value: a phase is marked by its ops.
pub const NO_OP: &str = "no op was issued in a phase of that name";

/// Why an emit has no value.
pub const NO_EMIT: &str = "no instance reached the emit";

/// Why a busy fraction has no value.
pub const NO_SECOND_TAKE: &str = "no instance took twice, and an instance's first take is not counted";

/// Why a lag has no value.
pub const NO_LANE: &str = "no lane issued an op";

/// Why a count has no value, or a group's statistic: the run stopped at a certain failure. What was
/// not found does not make a run invalid (`judge`).
pub const STOPPED: &str = "the run stopped before its plan's end";

/// Of the names a lock's constraints read (`wanted`), those with no value in this run, whose
/// `results` are `known`, each with why: a constraint over one does not pass (`judge`).
pub fn absent(report: &crate::run::Report, wanted: &[String], known: &BTreeMap<String, Num>) -> BTreeMap<String, &'static str> {
    let stopped = report.stats.stopped;
    let none = |n: &str| match span_name(n) {
        Some((g, stat)) if stat == "open" || report.stats.spans.get(g).is_none_or(|ds| ds.is_empty()) => Some(if stopped { STOPPED } else { NONE_JUDGED }),
        Some(_) => None,
        None if stopped => Some(STOPPED),
        None if phase_name(n).is_some() => Some(NO_OP),
        None if emit_name(n).is_some() => Some(NO_EMIT),
        None if n.starts_with("result.lag.") => Some(NO_LANE),
        None if matches!(n, "result.busy_fraction" | "result.min_gpu_busy_fraction") => Some(NO_SECOND_TAKE),
        None => None,
    };
    wanted.iter().filter(|n| !known.contains_key(*n)).filter_map(|n| Some((n.clone(), none(n)?))).collect()
}

/// The case's floor and its α check, for the run's report (stage 6 of brief item 83 (i), P7
/// (h)): each measured group's D as planned on ideal storage, from the `shape.json` beside the
/// lock (the run of `ast_sha256` at `replicas`), and, where the case's `case.toml` has an `alpha`
/// and the lock an SLA (`result.group.MEASURE.pPP_cCC_s` at most a number), whether the floor at
/// that percentile is under alpha × the threshold. Copied, not recomputed: the catalog's check
/// holds it in CI, and neither file is in the lock's hash. `None` without a shape of this run.
pub fn floor(lock: &Lock, dir: &Path, ast_sha256: &str, replicas: i64) -> Option<Value> {
    let shape: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("shape.json")).ok()?).ok()?;
    let run = shape["runs"].as_array()?.iter().find(|r| r["ast_sha256"] == ast_sha256 && r["replicas"] == replicas)?;
    let groups = run["groups"].as_object()?;
    let alpha = std::fs::read_to_string(dir.join("case.toml")).ok().and_then(|t| t.parse::<toml::Table>().ok()).and_then(|t| t.get("alpha").and_then(|a| a.as_float().or_else(|| a.as_integer().map(|i| i as f64))));
    // the SLA: a constraint `result.group.M.pPP_cCC_s <= T` (or `<`)
    let sla = lock.constraints.iter().find_map(|c| {
        let (op, args) = c.expr.as_object()?.iter().next()?;
        let [l, r] = args.as_array()?.as_slice() else { return None };
        if op != "le" && op != "lt" {
            return None;
        }
        let name = format!("result.{}", l["result"].as_str()?);
        let (m, stat) = span_name(&name)?;
        let (p, cc) = bound_stat(stat)?;
        Some((m.to_string(), p, cc, r.as_f64()?))
    });
    let check = match (alpha, sla) {
        // the floor over the seeds pooled, the SLA's bound of it, when the shape has it (brief item 90)
        (Some(alpha), Some((m, p, cc, threshold))) if run["floor"].is_object() => {
            let at = run["floor"]["groups"][&m][format!("p{p}_c{cc}_ns")].as_f64();
            json!({"measure": m, "percentile": p, "bound": cc, "seeds": run["floor"]["seeds"], "threshold_s": threshold, "alpha": alpha,
                "floor_s": at.map(|x| x / 1e9), "fits": at.map(|x| x / 1e9 <= alpha * threshold)})
        }
        (Some(alpha), Some((m, p, _, threshold))) => {
            let at = groups.get(&m).and_then(|g| g["planned_ns"][format!("p{p}")].as_f64());
            json!({"measure": m, "percentile": p, "threshold_s": threshold, "alpha": alpha, "floor_s": at.map(|x| x / 1e9),
                "fits": at.map(|x| x / 1e9 <= alpha * threshold)})
        }
        _ => Value::Null,
    };
    Some(json!({"source": "shape.json beside the lock, checked by the catalog in CI, not in the lock's hash", "seeds": run["seeds"],
        "groups": groups.iter().map(|(k, g)| (k.clone(), json!({"n": g["n"], "planned_ns": g["planned_ns"]}))).collect::<Map<_, _>>(), "alpha": alpha, "alpha_check": check}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A span's and the lanes' lag names are known after the run, a span's for each statistic
    /// the runner defines; any other is not a name of the runner (brief item 72 (7) step 5).
    #[test]
    fn span_and_lag_names_are_results() {
        for n in ["result.group.load.count", "result.group.load.sum_s", "result.group.load.p50_s", "result.group.load.p99_s", "result.group.load.max_s", "result.group.load.window_p99_s", "result.group.load.late_p99_s", "result.group.load.p90_s", "result.group.load.late_share", "result.group.load.added_p99_s", "result.group.load.added_max_s", "result.group.load.late_p5_s", "result.lag.p50_s", "result.lag.p99_s", "result.lag.max_s"] {
            assert_eq!(when_of(n), Some(When::After), "{n}");
        }
        for n in ["result.group.load", "result.group.load.p98_s", "result.group..p99_s", "result.lag.mean_s", "result.group.a.b.p99_s", "result.group.load.late_p100_s", "result.group.load.late_p05_s", "result.group.load.late_p_s"] {
            assert_eq!(when_of(n), None, "{n}");
        }
    }

    /// The names of `schema/constraint-names.json`, which `aeiou-params lock` is held to too
    /// (`builder/tests/test_lock.py`): the fixed names are the runner's, and of the file's
    /// abstract each name taken is known and checked, each refused is refused for the reason given
    /// (RC3 review: an emit's or a phase's misspelled name was found after the run, and no
    /// constraint could name a phase with a hyphen, as every phase of IO500's has).
    #[test]
    fn constraint_names_are_the_locks() {
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../schema/constraint-names.json")).unwrap()).unwrap();
        let strings = |v: &Value| -> Vec<String> { v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect() };
        assert_eq!(NAMES.iter().map(|(n, _, _)| n.to_string()).collect::<Vec<_>>(), strings(&doc["fixed"]));
        assert_eq!(SPAN_STATS.iter().map(|(n, _)| n.to_string()).collect::<Vec<_>>(), strings(&doc["group"]));
        assert_eq!(LAG_STATS.iter().map(|(n, _)| n.to_string()).collect::<Vec<_>>(), strings(&doc["lag"]));
        assert_eq!(EMIT_STATS.iter().map(|n| n.to_string()).collect::<Vec<_>>(), strings(&doc["emit"]));
        assert_eq!(PHASE_MARKS.iter().map(|n| n.to_string()).collect::<Vec<_>>(), strings(&doc["phase"]));
        let of = |d: &Value| {
            let ast = crate::load_str(&d["abstract"].to_string()).unwrap().ast;
            let check = |text: &str, names: &[String]| -> Result<()> {
                let read: Vec<Value> = names.iter().map(|n| { let (space, name) = n.split_once('.').unwrap(); json!({ space: name }) }).collect();
                let c = Constraint { text: text.into(), expr: json!({"min": read}), names: names.to_vec(), doc: None, invalid: false };
                c.when()?;
                let lock = Lock { path: "t".into(), sha256: String::new(), name: "t".into(), attributes: vec![], runs: vec![], identity_frozen: false, constraints: vec![c], doc: Value::Null };
                check_span_names(&lock, &ast.span_names())?;
                check_count_names(&lock, &ast.count_names())?;
                check_result_names(&lock, &ast)
            };
            for c in d["taken"].as_array().unwrap() {
                let text = c[0].as_str().unwrap();
                check(text, &strings(&c[1])).unwrap_or_else(|e| panic!("{text}: {e:#}"));
            }
            for c in d["refused"].as_array().unwrap() {
                let (name, why) = (c[0].as_str().unwrap(), c[1].as_str().unwrap());
                let e = check(&format!("{name} <= 1"), &[name.to_string()]).unwrap_err().to_string();
                assert!(e.starts_with(&format!("constraint `{name} <= 1`: ")) && e.contains(why), "{name}: {e}");
            }
        };
        of(&doc);
        doc["others"].as_array().unwrap().iter().for_each(of);
    }

    /// Contract 0.39's names: a `count`'s `result.count.NAME` and `.judged`, and a keyed group's
    /// `result.group.MEASURE.open`; a count the abstract does not make is refused with the lock.
    #[test]
    fn counts_and_open_turns_are_results() {
        assert_eq!(count_name("result.count.g2_no_room"), Some(("g2_no_room", false)));
        assert_eq!(count_name("result.count.g2_no_room.judged"), Some(("g2_no_room", true)));
        for bad in ["result.count.a.total", "result.count.", "result.count.a-b", "result.counts.a"] {
            assert_eq!(count_name(bad), None, "{bad}");
        }
        assert_eq!(when_of("result.count.requests.judged"), Some(When::After));
        assert_eq!(when_of("result.group.turn.open"), Some(When::After));
        let mut r = crate::run::Report::merge_all(vec![]);
        r.stats.tally.counts.insert("requests".into(), crate::vm::Count { total: 9, judged: 7 });
        r.stats.tally.open.insert("turn".into(), 2);
        r.stats.spans.insert("ttft".into(), vec![(0, 1, 0, 1)]);
        let got = results(&r, &[]);
        assert_eq!((got["result.count.requests"], got["result.count.requests.judged"]), (Num::I(9), Num::I(7)));
        assert_eq!((got["result.group.turn.open"], got["result.group.ttft.open"]), (Num::I(2), Num::I(0)));
        let c = |e: Value| Constraint { text: "c".into(), expr: e, names: vec![], doc: None, invalid: false };
        let lock = Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false, doc: Value::Null,
            constraints: vec![c(json!({"le": [{"result": "count.g2_no_room.judged"}, 0]}))] };
        assert!(check_count_names(&lock, &BTreeSet::from(["g2_no_room".to_string()])).is_ok());
        let e = check_count_names(&lock, &BTreeSet::new()).unwrap_err().to_string();
        assert!(e.contains("the abstract counts no `g2_no_room` (its counts: none)"), "{e}");
        let e = check_count_names(&lock, &BTreeSet::from(["requests".to_string()])).unwrap_err().to_string();
        assert!(e.contains("(its counts: requests)"), "{e}");
    }

    /// The floor a run reports, from the shape beside the lock, and the α check against the
    /// case's SLA (P7 (h)); nothing without a shape of this abstract at these replicas.
    #[test]
    fn the_floor_comes_from_the_shape_beside_the_lock() {
        let dir = std::env::temp_dir().join(format!("aeiou-floor-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lock = |cs: Vec<Constraint>| Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false, doc: Value::Null, constraints: cs };
        let c = |e: Value| Constraint { text: "c".into(), expr: e, names: vec![], doc: None, invalid: false };
        let sla = c(json!({"le": [{"result": "group.ttft.p99_c95_s"}, 4.0]}));
        assert_eq!(floor(&lock(vec![]), &dir, "aa", 1), None);
        let shape = json!({"runs": [{"ast_sha256": "aa", "replicas": 1, "seeds": [1], "groups": {"ttft": {"n": 5, "planned_ns": {"p99": 1.5e9}}}}]});
        std::fs::write(dir.join("shape.json"), shape.to_string()).unwrap();
        assert_eq!(floor(&lock(vec![]), &dir, "bb", 1), None);
        assert_eq!(floor(&lock(vec![]), &dir, "aa", 2), None);
        // no alpha: the groups alone
        let f = floor(&lock(vec![sla.clone()]), &dir, "aa", 1).unwrap();
        assert_eq!((&f["groups"]["ttft"]["n"], &f["alpha_check"]), (&json!(5), &Value::Null));
        std::fs::write(dir.join("case.toml"), "alpha = 0.5\n").unwrap();
        let f = floor(&lock(vec![c(json!({"ge": [{"result": "group.ttft.count"}, 1]})), sla.clone()]), &dir, "aa", 1).unwrap();
        assert_eq!(f["alpha_check"], json!({"measure": "ttft", "percentile": 99, "threshold_s": 4.0, "alpha": 0.5, "floor_s": 1.5, "fits": true}));
        std::fs::write(dir.join("case.toml"), "alpha = 0.25\n").unwrap();
        let f = floor(&lock(vec![c(json!({"lt": [{"result": "group.ttft.p99_c95_s"}, 4]}))]), &dir, "aa", 1).unwrap();
        assert_eq!(f["alpha_check"]["fits"], json!(false));
        // an SLA on a group the shape does not have: no floor to judge
        let f = floor(&lock(vec![c(json!({"le": [{"result": "group.gone.p99_c95_s"}, 4]}))]), &dir, "aa", 1).unwrap();
        assert_eq!(f["alpha_check"]["fits"], Value::Null);
        // brief item 90: a shape that pools its seeds' floor gives the SLA's bound of it, and says so
        let pooled = json!({"runs": [{"ast_sha256": "aa", "replicas": 1, "seeds": [1, 2, 3], "groups": {"ttft": {"n": 5, "planned_ns": {"p99": 1.5e9}}},
            "floor": {"seeds": 12, "groups": {"ttft": {"n": 4000, "p99_ns": 1.8e9, "p99_c95_ns": 1.9e9}}}}]});
        std::fs::write(dir.join("shape.json"), pooled.to_string()).unwrap();
        std::fs::write(dir.join("case.toml"), "alpha = 0.5\n").unwrap();
        let f = floor(&lock(vec![sla.clone()]), &dir, "aa", 1).unwrap();
        assert_eq!(f["alpha_check"], json!({"measure": "ttft", "percentile": 99, "bound": 95, "seeds": 12, "threshold_s": 4.0, "alpha": 0.5, "floor_s": 1.9, "fits": true}));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// P6 (b)'s bound: the rank of the order statistic, from the binomial, as the design note
    /// tabled it (299 values the least at p99 and 95 %, its slowest; 1,000 the 996th); a
    /// statistic's name `pPP_cCC_s`, whole percents 1 to 99.
    #[test]
    fn the_bound_is_the_order_statistic_the_binomial_names() {
        assert_eq!(bound_rank(298, 0.99, 0.95), None);
        assert_eq!(bound_rank(299, 0.99, 0.95), Some(299));
        assert_eq!(bound_rank(1000, 0.99, 0.95), Some(996));
        assert_eq!(bound_rank(10_000, 0.99, 0.95), Some(9917));
        // a large count, where the terms underflow as plain numbers
        assert!(bound_rank(1_000_000, 0.99, 0.95).is_some_and(|r| (990_160..=990_170).contains(&r)));
        assert_eq!(bound_rank(0, 0.5, 0.5), None);
        assert_eq!(bound_rank(1, 0.5, 0.5), Some(1));
        // and by exact arithmetic, the table `catalog.py` is held to as well: at p50 c50 the sum in
        // logarithms fell under a confidence it equals, and the rank was one too high (RC5)
        let table: serde_json::Value = serde_json::from_str(include_str!("../tests/bound_ranks.json")).unwrap();
        for r in table["rows"].as_array().unwrap() {
            let x = |i: usize| r[i].as_u64();
            let (n, p, c) = (x(0).unwrap() as usize, x(1).unwrap() as f64 / 100.0, x(2).unwrap() as f64 / 100.0);
            assert_eq!(bound_rank(n, p, c), x(3).map(|r| r as usize), "{r}");
        }
        let v: Vec<i64> = (1..=1000).collect();
        assert_eq!(bound_of(&v, 99, 95), 996.0);
        assert_eq!(bound_of(&v[..10], 99, 95), f64::INFINITY);
        assert_eq!(bound_stat("p99_c95_s"), Some((99, 95)));
        assert_eq!(bound_stat("p9_c5_s"), Some((9, 5)));
        for bad in ["p100_c95_s", "p0_c95_s", "p09_c95_s", "p99_c95", "p99c95_s", "p_c95_s", "q99_c95_s", "p99_c_s", "p9x_c95_s"] {
            assert_eq!(bound_stat(bad), None, "{bad}");
        }
        assert_eq!(when_of("result.group.ttft.p99_c95_s"), Some(When::After));
        assert_eq!(when_of("result.group.ttft.p99_c100_s"), None);
    }

    /// The results of a run with spans: each span name's statistics in seconds, the worst
    /// window's p99, and the body lanes' final L; none of them in a run without a timeline.
    #[test]
    fn a_runs_spans_and_lag_are_results() {
        let mut r = crate::run::Report::merge_all(vec![]);
        assert!(!results(&r, &[]).keys().any(|k| k.starts_with("result.group.") || k.starts_with("result.lag.")));
        r.stats.spans.insert("load".into(), vec![(0, 1_000_000_000, 4_000_000, 600_000_000), (crate::exec::WINDOW_NS, 3_000_000_000, 1_000_000, 1_000_000_000)]);
        r.stats.lane_lag = vec![0, 2_000_000_000];
        let wanted = ["result.group.load.late_p50_s".to_string(), "result.group.load.late_p99_s".to_string(), "result.group.load.p50_c95_s".to_string(), "result.group.load.p99_c95_s".to_string(), "result.group.gone.p99_c95_s".to_string(), "result.elapsed_s".to_string()];
        let got = results(&r, &wanted);
        // two values bound the median at 95 % only with the larger (P(X < 2) = 0.75 < 0.95: none)
        assert_eq!(got["result.group.load.p50_c95_s"], Num::F(f64::INFINITY));
        assert_eq!(got["result.group.load.p99_c95_s"], Num::F(f64::INFINITY));
        assert!(!got.contains_key("result.group.gone.p99_c95_s"));
        let f = |n: &str| match got[n] {
            Num::F(x) => x,
            Num::I(x) => x as f64,
        };
        assert_eq!(f("result.group.load.count"), 2.0);
        assert_eq!(f("result.group.load.sum_s"), 4.0);
        assert_eq!(f("result.group.load.p50_s"), 1.0);
        assert_eq!(f("result.group.load.p99_s"), 3.0);
        assert_eq!(f("result.group.load.max_s"), 3.0);
        assert_eq!(f("result.group.load.window_p99_s"), 3.0);
        assert_eq!(f("result.lag.p50_s"), 0.0);
        assert_eq!(f("result.lag.max_s"), 2.0);
        // each instance's host lateness, its nearest-rank percentile (contract 0.37)
        assert_eq!(f("result.group.load.late_p50_s"), 0.001);
        assert_eq!(f("result.group.load.late_p99_s"), 0.004);
        // P7 (h): p90, the lateness's share of D, and what each took past its demand-clock D
        assert_eq!(f("result.group.load.p90_s"), 3.0);
        assert_eq!(f("result.group.load.late_share"), 0.00125);
        assert_eq!((f("result.group.load.added_p50_s"), f("result.group.load.added_max_s")), (0.4, 2.0));
        // outside a timeline (no demand clock) nothing added is a result
        r.stats.spans.insert("load".into(), vec![(0, 1_000_000_000, 0, -1)]);
        assert!(!results(&r, &[]).contains_key("result.group.load.added_p99_s"));
    }

    /// The busy fractions, over every take but each instance's first, and the run's time.
    #[test]
    fn a_runs_busy_fractions_and_time_are_results() {
        let mut r = crate::run::Report::merge_all(vec![]);
        r.time_scale = 1.0;
        r.elapsed = std::time::Duration::from_millis(2_500);
        let actor = |takes: &[(u64, u64)]| crate::run::ActorRecord { template: "gpu".into(), actor: 0, elapsed: r.elapsed,
            takes: takes.iter().map(|&(stall_ns, compute_ns)| crate::run::TakeRec { stall_ns, compute_ns }).collect() };
        r.actors = vec![actor(&[(900, 7), (100, 100), (0, 200)]), actor(&[(900, 7), (200, 50), (100, 50)]), actor(&[(900, 7)])];
        let got = results(&r, &[]);
        assert_eq!(got["result.busy_fraction"], Num::F(0.5), "400 of 800, the first takes and an instance of one take left out");
        assert_eq!(got["result.min_gpu_busy_fraction"], Num::F(0.25));
        assert_eq!(got["result.elapsed_s"], Num::F(2.5));
    }

    /// A hundred instances of 1 s to 100 s, not in order: the bound an SLA is judged by is in
    /// seconds, the 59th for the median at 95 % (P(X <= 58) = 0.956 of 100 fair tosses, 0.933 at 57),
    /// and each percentile of what was added and of the lag its nearest rank.
    #[test]
    fn a_groups_bound_and_percentiles_are_of_sorted_values_in_seconds() {
        let mut r = crate::run::Report::merge_all(vec![]);
        let s = 1_000_000_000;
        r.stats.spans.insert("ttft".into(), (1..=100).rev().map(|k| (0, k * s, k * s / 100, 0)).collect());
        r.stats.lane_lag = (1..=100).rev().map(|k| k * s).collect();
        let got = results(&r, &["result.group.ttft.p50_c95_s".into(), "result.group.ttft.late_p90_s".into()]);
        for (name, want) in [("group.ttft.p50_c95_s", 59.0), ("group.ttft.late_p90_s", 0.9), ("group.ttft.added_p50_s", 50.0), ("group.ttft.added_p90_s", 90.0),
            ("group.ttft.added_p99_s", 99.0), ("group.ttft.added_max_s", 100.0), ("lag.p50_s", 50.0), ("lag.p99_s", 99.0), ("lag.max_s", 100.0)] {
            assert_eq!(got[&format!("result.{name}")], Num::F(want), "{name}");
        }
    }

    /// A run stopped before its plan's end has no count and no group left open, and says why; one that
    /// ended and judged none says that.
    #[test]
    fn a_stopped_run_has_no_counts_and_says_why() {
        let wanted: Vec<String> = ["count.requests", "group.turn.open", "group.turn.p99_s"].iter().map(|n| format!("result.{n}")).collect();
        let mut r = crate::run::Report::merge_all(vec![]);
        r.stats.tally.counts.insert("requests".into(), crate::vm::Count { total: 9, judged: 7 });
        r.stats.tally.open.insert("turn".into(), 2);
        let known = results(&r, &wanted);
        assert_eq!(absent(&r, &wanted, &known), BTreeMap::from([(wanted[2].clone(), NONE_JUDGED)]));
        r.stats.stopped = true;
        r.stats.spans.insert("turn".into(), vec![]);
        let known = results(&r, &wanted);
        assert!(!wanted.iter().any(|n| known.contains_key(n)), "{known:?}");
        assert_eq!(absent(&r, &wanted, &known), wanted.iter().map(|n| (n.clone(), STOPPED)).collect());
    }

    /// The runner's own reading of a lock made by hand: a case's constraint over `param.` names a
    /// number the abstract declares, `tp`, or `pp`; and one that fails on what is known at resolve is
    /// found then, one over a later number left for later.
    #[test]
    fn a_hand_made_locks_parameters_are_numbers_and_judged_early() {
        let ast = crate::load_str(r#"{"ast": "0.36", "name": "t", "params": {"n": {"default": 3}, "s": {"default": "x"}, "b": {"default": {"from": "st_blksize", "of": "d", "fallback": 4096}}},
            "datasets": {"d": {"pattern": "d/f{id}", "layout": "whole", "access": "indexed", "count": 1, "size": {"const": 4096}, "seed": 7}}, "actors": {"gpu": {"body": [{"compute": {"ns": 1}}]}}}"#).unwrap().ast;
        let lock = |cs: Vec<Value>| Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false, doc: Value::Null,
            constraints: cs.into_iter().enumerate().map(|(i, expr)| Constraint { text: format!("c{i}"), expr, names: vec![], doc: None, invalid: false }).collect() };
        let over = |p: &str| lock(vec![json!({"le": [{"param": p}, 4]})]);
        for p in ["n", "tp", "pp"] {
            check_param_names(&over(p), &ast).unwrap();
        }
        for (p, why) in [("s", "is not a number"), ("b", "is the storage's"), ("gone", "declares no parameter `gone`"), ("gpus", "read as fact.gpus")] {
            let e = check_param_names(&over(p), &ast).unwrap_err().to_string();
            assert!(e.contains(why), "{p}: {e}");
        }
        let known = BTreeMap::from([("param.n".to_string(), Num::I(5)), ("result.elapsed_s".to_string(), Num::F(9.0))]);
        let l = lock(vec![json!({"le": [{"param": "n"}, 4]}), json!({"le": [{"param": "n"}, 5]}), json!({"le": [{"add": [{"param": "n"}, {"param": "tp"}]}, 4]}),
            json!({"le": [{"result": "elapsed_s"}, 4]})]);
        assert_eq!(failed_early(&l, &known).unwrap(), ["c0"]);
    }

    /// The constraints a run watches, certain to fail once a window closes above them: a span's
    /// A `result.lag.*` constraint needs lanes that can lag: refused with the reason where every
    /// timeline is of run order (2026-12-29, RC3: it read a constant 0 and passed), or none is.
    #[test]
    fn a_lag_constraint_is_refused_where_no_lag_is_measured() {
        let c = Constraint { text: "result.lag.p99_s <= 1".into(), expr: json!({"le": [{"result": "lag.p99_s"}, 1]}), names: vec!["result.lag.p99_s".into()], doc: None, invalid: false };
        let lock = Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false, constraints: vec![c], doc: Value::Null };
        let ast = |body: &str| crate::load_str(&format!(r#"{{"ast": "0.36", "name": "t", "actors": {{"gpu": {{"body": [{body}]}}}}}}"#)).unwrap().ast;
        let tl = |order: &str| ast(&format!(r#"{{"timeline": {{"name": "tl", "order": "{order}", "body": [{{"compute": {{"ns": 1}}}}]}}}}"#));
        check_result_names(&lock, &tl("plan")).unwrap();
        let e = check_result_names(&lock, &tl("run")).unwrap_err().to_string();
        assert!(e.contains("result.lag.p99_s") && e.contains("order: \"run\""), "{e}");
        let e = check_result_names(&lock, &ast("")).unwrap_err().to_string();
        assert!(e.contains("the abstract has no timeline"), "{e}");
    }

    /// `window_p99_s` or `max_s` at most (or below) a number; any other form is judged after.
    #[test]
    fn window_and_max_constraints_are_watched() {
        let c = |t: &str, e: Value| Constraint { text: t.into(), expr: e, names: vec![], doc: None, invalid: false };
        let lock = Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false, doc: Value::Null, constraints: vec![
            c("a", json!({"le": [{"result": "group.load.window_p99_s"}, 2]})),
            c("b", json!({"lt": [{"result": "group.load.max_s"}, 0.5]})),
            c("c", json!({"le": [{"result": "group.load.p99_s"}, 2]})),
            c("d", json!({"ge": [{"result": "group.load.max_s"}, 2]})),
            c("e", json!({"le": [2, {"result": "group.load.max_s"}]})),
            c("f", json!({"le": [{"result": "elapsed_s"}, 2]})),
        ] };
        let w = watches(&lock, &|_| true);
        assert_eq!(w, [
            crate::exec::Watch { span: "load".into(), max: false, limit_ns: 2_000_000_000, strict: false, text: "a".into() },
            crate::exec::Watch { span: "load".into(), max: true, limit_ns: 500_000_000, strict: true, text: "b".into() },
        ]);
    }

    /// A constraint over a span the abstract does not declare is refused when the lock is read,
    /// never after a long run.
    #[test]
    fn a_constraint_over_an_undeclared_span_is_refused() {
        let c = |t: &str, n: &str| Constraint { text: t.into(), expr: json!({"le": [{"result": n}, 2]}), names: vec![format!("result.{n}")], doc: None, invalid: false };
        let lock = Lock { path: String::new(), sha256: String::new(), attributes: Vec::new(), name: "c".into(), runs: vec![], identity_frozen: false,
            constraints: vec![c("result.group.load.p99_s <= 2", "group.load.p99_s"), c("result.elapsed_s <= 2", "elapsed_s")], doc: Value::Null };
        let mut spans = BTreeSet::new();
        spans.insert("load".to_string());
        check_span_names(&lock, &spans).unwrap();
        let e = check_span_names(&lock, &BTreeSet::from(["store".to_string()])).unwrap_err().to_string();
        assert!(e.contains("constraint `result.group.load.p99_s <= 2`: the abstract measures no group `load` (its measured groups: store)"), "{e}");
    }

    /// RC2 review: a constraint's `div` is the abstract's: the floor, for a negative divisor too.
    #[test]
    fn a_constraints_div_is_the_floor() {
        for (x, y, want) in [(7, 2, 3), (7, -2, -4), (-7, 2, -4), (-7, -2, 3), (8, -2, -4)] {
            for e in [json!({"div": [x, y]}), json!({"div": [x, y as f64]})] {
                assert_eq!(eval(&e, &|_| None).unwrap().f(), want as f64, "{e}");
            }
        }
        assert!(eval(&json!({"div": [i64::MIN, -1]}), &|_| None).is_err());
    }

    /// A corpus of more bytes than an i64 holds is large, not negative (RC5).
    #[test]
    fn a_corpus_past_8_eib_is_not_a_negative_one() {
        let loaded = crate::load_str(r#"{"ast": "0.36", "name": "t", "datasets": {}, "actors": {"a": {"body": []}}}"#).unwrap();
        let of = |bytes: &[u64]| {
            let p: Vec<_> = bytes.iter().map(|b| crate::project::Projection { name: "d".into(), samples: 1, files: 1, directories: 1, bytes: *b, inventory_bytes: 0 }).collect();
            resolve_facts(&loaded.ast, &p, crate::eval::Scale { replicas: 1, tp: 1, pp: 1, hosts: 1 })["fact.dataset_bytes"]
        };
        assert!(matches!(of(&[5, 7]), Num::I(12)));
        assert!(matches!(of(&[5 << 60, 5 << 60]), Num::I(i64::MAX)));
        assert!(matches!(of(&[9 << 60]), Num::I(i64::MAX)));
    }
}

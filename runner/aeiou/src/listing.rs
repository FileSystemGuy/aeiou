//! `aeiou cases` (DESIGN_REVIEW.md §3.80): the use cases a binary can run, from the
//! `catalog.json` that `aeiou-catalog write` generates beside `CATALOG.md` from the records
//! under `workloads/`. The runner reads that one file and never the records, so the catalog's
//! derivations (the API, writes, inputs, status, and the measured classes) have one author.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::case::{Lock, LockRun, LOCK_FILE};
use crate::eval::State;

/// The catalog's index, beside `CATALOG.md` in `workloads/`.
pub const INDEX_FILE: &str = "catalog.json";
/// The `catalog_version` this runner reads (`aeiou-catalog`'s `INDEX_VERSION`).
pub const INDEX_VERSION: u64 = 1;

/// One attribute of the vocabulary and its values (a measured one's classes), in the
/// dictionary's order.
#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    pub values: Vec<String>,
}

#[derive(Debug)]
pub struct Index {
    pub path: PathBuf,
    pub attributes: Vec<Attribute>,
    /// Every case, as the index holds it, in the tree's order.
    pub cases: Vec<Value>,
}

impl Index {
    pub fn load(workloads: &Path) -> Result<Index> {
        let path = workloads.join(INDEX_FILE);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("{}: the catalog's index of the cases, which `aeiou-catalog write` makes beside CATALOG.md", path.display()))?;
        let doc: Value = serde_json::from_str(&text).with_context(|| format!("{}: not JSON", path.display()))?;
        let version = doc.get("catalog_version").and_then(Value::as_u64);
        if version != Some(INDEX_VERSION) {
            bail!("{}: catalog_version {} (this runner reads {INDEX_VERSION}); `aeiou-catalog write` of this release makes it", path.display(),
                  version.map_or("missing".to_string(), |v| v.to_string()));
        }
        let shape = || anyhow!("{}: not the catalog's index (`attributes` and `cases`, each a list)", path.display());
        let mut attributes = Vec::new();
        for a in doc.get("attributes").and_then(Value::as_array).ok_or_else(shape)? {
            let name = a.get("name").and_then(Value::as_str).ok_or_else(shape)?.to_string();
            let values = a.get("values").and_then(Value::as_array).ok_or_else(shape)?.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
            attributes.push(Attribute { name, values });
        }
        let cases = doc.get("cases").and_then(Value::as_array).ok_or_else(shape)?.clone();
        if cases.iter().any(|c| c.get("name").and_then(Value::as_str).is_none()) {
            return Err(shape());
        }
        Ok(Index { path, attributes, cases })
    }

    pub fn names(&self) -> Vec<String> {
        self.cases.iter().map(name).collect()
    }

    /// The case `given` names, as `--case` finds a lock: `mechanism/case`, or the case alone when
    /// one matches; several refused with each, none with the names near it.
    pub fn find(&self, given: &str) -> Result<&Value> {
        let found: Vec<&Value> = self.cases.iter().filter(|c| matches_name(&name(c), given)).collect();
        match found.len() {
            1 => Ok(found[0]),
            0 => crate::usage!("{given}: no case of that name{}", not_found(&self.names(), given)),
            n => crate::usage!("{given}: {n} cases match ({}): name it as mechanism/case", found.iter().map(|c| name(c)).collect::<Vec<_>>().join(", ")),
        }
    }
}

fn name(case: &Value) -> String {
    case["name"].as_str().unwrap_or_default().to_string()
}

/// Whether a lock's name (`mechanism/case`) is the one given, whole or by its case.
pub fn matches_name(full: &str, given: &str) -> bool {
    full == given || full.split_once('/').map(|(_, c)| c) == Some(given)
}

/// The names near `given`: its case contains it or is within two edits of it, or `given` (at
/// least three characters) contains it; eight at most, in their order.
pub fn near(names: &[String], given: &str) -> Vec<String> {
    let given_case = given.rsplit('/').next().unwrap_or(given);
    names
        .iter()
        .filter(|n| {
            let case = n.rsplit('/').next().unwrap_or(n);
            (given_case.len() >= 3 && (case.contains(given_case) || n.contains(given))) || edits(case, given_case) <= 2
        })
        .take(8)
        .cloned()
        .collect()
}

/// What a name that matches nothing adds to its error: the names near it, and the listing.
pub fn not_found(names: &[String], given: &str) -> String {
    let close = near(names, given);
    let close = if close.is_empty() { String::new() } else { format!("; near it: {}", close.join(", ")) };
    format!("{close}; `aeiou cases` lists every one")
}

/// Levenshtein distance, by characters.
fn edits(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let here = row[j + 1];
            row[j + 1] = (prev + usize::from(ca != cb)).min(row[j] + 1).min(here + 1);
            prev = here;
        }
    }
    row[b.len()]
}

/// One `--where`: an attribute of the vocabulary and one of its values, kept (`=`) or dropped (`!=`).
#[derive(Debug, Clone)]
pub struct Filter {
    pub attr: String,
    pub value: String,
    pub keep: bool,
}

impl Filter {
    /// `ATTR=VALUE` or `ATTR!=VALUE`, both names of the vocabulary; anything else a usage error
    /// that says what is valid.
    pub fn parse(text: &str, index: &Index) -> Result<Filter> {
        let form = || crate::usage::err(format!("--where {text}: ATTR=VALUE keeps the cases with the value, ATTR!=VALUE drops them"));
        let (attr, value, keep) = match text.split_once("!=") {
            Some((a, v)) => (a, v, false),
            None => {
                let (a, v) = text.split_once('=').ok_or_else(form)?;
                (a, v, true)
            }
        };
        if attr.is_empty() || value.is_empty() || value.contains('=') || attr.contains('!') {
            return Err(form());
        }
        let Some(a) = index.attributes.iter().find(|a| a.name == attr) else {
            crate::usage!("--where {text}: no attribute `{attr}`; the attributes: {}", index.attributes.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", "));
        };
        if !a.values.iter().any(|v| v == value) {
            crate::usage!("--where {text}: `{value}` is not a value of {attr} ({})", a.values.join(", "));
        }
        Ok(Filter { attr: attr.into(), value: value.into(), keep })
    }

    /// A case has a value when it or its mechanism records it (one of several, for an attribute
    /// of several values) or any of its runs derives or measures it.
    pub fn holds(&self, case: &Value) -> bool {
        values(case, &self.attr).iter().any(|v| *v == self.value) == self.keep
    }
}

/// A case's values of an attribute: its own and its mechanism's, then every run's.
pub fn values(case: &Value, attr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut add = |v: Option<&Value>| match v {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => out.extend(a.iter().filter_map(|x| x.as_str().map(str::to_string))),
        _ => {}
    };
    add(case.get("attributes").and_then(|a| a.get(attr)));
    for r in case.get("runs").and_then(Value::as_array).into_iter().flatten() {
        add(r.get("attributes").and_then(|a| a.get(attr)));
    }
    out
}

fn gpus(case: &Value) -> Vec<i64> {
    case.get("replicas").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default()
}

fn gpus_shown(g: &[i64]) -> String {
    let list = g.iter().map(i64::to_string).collect::<Vec<_>>().join(" or ");
    format!("{list} replica{}", if g == [1] { "" } else { "s" })
}

fn str_of<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

/// The listing: a count, then each case on a line (its name, kind, GPU counts, category and
/// class, application) and what each run does on the next.
pub fn render_list(shown: &[&Value], total: usize, index: &Index) -> String {
    let mut out = format!("{} of {total} cases ({})\n", shown.len(), index.path.display());
    let width = shown.iter().map(|c| name(c).len()).max().unwrap_or(0);
    for c in shown {
        let a = &c["attributes"];
        let mut tags = vec![str_of(a, "kind").to_string(), gpus_shown(&gpus(c))];
        let place = [str_of(a, "category"), str_of(a, "class")].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("/");
        if !place.is_empty() {
            tags.push(place);
        }
        if !str_of(a, "application").is_empty() {
            tags.push(str_of(a, "application").to_string());
        }
        out += &format!("\n{:width$}  {}\n", name(c), tags.join(", "));
        let runs = c["runs"].as_array().cloned().unwrap_or_default();
        for r in &runs {
            match runs.len() {
                1 => out += &format!("    {}\n", str_of(r, "does")),
                _ => out += &format!("    {}: {}\n", str_of(r, "ast"), str_of(r, "does")),
            }
        }
    }
    out
}

/// What a lock's run fixes (`locked`), leaves to a run (`default`), and requires of a
/// submission (`required`), by name.
pub fn states(lock: &Lock, run: &str) -> (Vec<String>, Vec<String>, Vec<String>) {
    let (mut locked, mut defaults, mut required) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(r) = lock.runs.iter().find(|r| r.name == run) {
        for (k, (state, _)) in &r.params {
            match state {
                State::Locked => locked.push(k.clone()),
                State::Default => defaults.push(k.clone()),
                State::Required => required.push(k.clone()),
            }
        }
    }
    (locked, defaults, required)
}

/// The case's lock, read from where the index says it is.
pub fn lock_of(case: &Value, workloads: &Path) -> Result<Lock> {
    let rel = str_of(case, "lock");
    if !rel.ends_with(LOCK_FILE) {
        bail!("{}: the index names no lock for it", name(case));
    }
    Lock::load(&workloads.join(rel))
}

fn listed(names: &[String], what: &str) -> String {
    if names.is_empty() {
        "none".to_string()
    } else if what.is_empty() {
        names.join(", ")
    } else {
        format!("{} ({what})", names.join(", "))
    }
}

/// One case: where its records are, its attributes (in the dictionary's order), and per run
/// what it does, what it is, its attributes, and what its lock fixes, leaves, and requires;
/// then `commands`, what makes its data and runs it (`commands`).
pub fn render_one(case: &Value, lock: &Lock, index: &Index, commands: &[String]) -> String {
    let n = name(case);
    let tags = |a: &Value| {
        index
            .attributes
            .iter()
            .filter_map(|attr| match a.get(&attr.name) {
                Some(Value::String(s)) => Some(format!("{}={s}", attr.name)),
                Some(Value::Array(v)) => Some(format!("{}={}", attr.name, v.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(","))),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let row = |label: &str, value: &str| format!("  {label:<13}{value}\n");
    let mut out = format!("case {n}\n");
    out += &row("dir", str_of(case, "dir"));
    out += &row("lock", str_of(case, "lock"));
    out += &row("description", str_of(case, "description"));
    out += &row("replicas", &gpus(case).iter().map(i64::to_string).collect::<Vec<_>>().join(", "));
    out += &row("attributes", &tags(&case["attributes"]));
    let runs = case["runs"].as_array().cloned().unwrap_or_default();
    for r in &runs {
        let ast = str_of(r, "ast");
        let (locked, defaults, required) = states(lock, ast);
        out += &format!("run {ast}\n");
        out += &row("does", str_of(r, "does"));
        out += &row("is", str_of(r, "is"));
        out += &row("attributes", &tags(&r["attributes"]));
        out += &row("locked", &listed(&locked, ""));
        out += &row("defaults", &listed(&defaults, "a run may give another with --param NAME=VALUE"));
        out += &row("required", &listed(&required, "a submission gives each with --param NAME=VALUE"));
    }
    out += "commands\n";
    for c in commands {
        out += &format!("  {c}\n");
    }
    out
}

/// What the abstract of a lock's run has on the storage and needs of its command line, as far
/// as the commands that run it go.
struct Needs {
    /// The patterns of its datasets, which datagen writes.
    datasets: BTreeSet<String>,
    /// Whether datagen makes a state (contract 0.38), of the run's replicas and seed.
    state: bool,
    /// The patterns it reads as another run left them (`input`), by namespace, and those it writes.
    reads: BTreeMap<String, String>,
    writes: BTreeSet<String>,
    /// A timeline of `order: run`, whose run writes its order under `--results`.
    run_order: bool,
}

fn needs(run: &LockRun, workloads: &Path) -> Result<Needs> {
    let ast = crate::load(&workloads.join(&run.abstract_rel))?.ast;
    let input = |n: &crate::ast::Namespace| n.input.unwrap_or(false);
    Ok(Needs {
        datasets: ast.datasets.values().map(|d| d.pattern.clone()).collect(),
        state: ast.namespaces.values().any(|n| n.state.unwrap_or(false)),
        reads: ast.namespaces.iter().filter(|(_, n)| input(n)).map(|(k, n)| (k.clone(), n.pattern.clone())).collect(),
        writes: ast.namespaces.values().filter(|n| !input(n)).map(|n| n.pattern.clone()).collect(),
        run_order: ast.has_run_order(),
    })
}

/// An argument as a shell takes it: quoted where it has anything a shell reads.
fn quoted(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_=./:,+@%".contains(c)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// The commands that make a case's data and run it, in the order they are typed, DIR, PREFIX,
/// VALUE, and SEED the reader's to give (RC2 review, C4: some failed as printed). `datagen` only
/// where a corpus or a state is still to make; a run whose namespaces are another run's output
/// (`input`) after that run, which is the lock's own or another case's, with the parameters both
/// have at this case's values; `--results` where the run does not start without it. `given`, the
/// `--workloads` this listing was read under, goes on every command.
pub fn commands(case: &Value, lock: &Lock, index: &Index, workloads: &Path, given: Option<&Path>) -> Result<Vec<String>> {
    let replicas = gpus(case).first().copied().unwrap_or(1);
    let tree = given.map(|d| format!(" --workloads {}", quoted(&d.display().to_string()))).unwrap_or_default();
    let mut runs: Vec<(&LockRun, Needs)> = lock.runs.iter().map(|r| Ok((r, needs(r, workloads)?))).collect::<Result<_>>()?;
    // the writer first, whatever the lock's order
    runs.sort_by_key(|(_, n)| !n.reads.is_empty());
    let (mut made, mut written) = (BTreeSet::new(), BTreeSet::new());
    let mut out = Vec::new();
    for (run, n) in &runs {
        let missing: Vec<(&str, &str)> = n.reads.iter().filter(|(_, p)| !written.contains(*p)).map(|(k, p)| (k.as_str(), p.as_str())).collect();
        if !missing.is_empty() {
            let what = missing.iter().map(|m| m.0).collect::<Vec<_>>().join(", ");
            match writer(run, n, index, workloads, &lock.name)? {
                Some((from, writer, wn, params)) => {
                    out.push(format!("# {what}: read as a run of {} left it under DIR, which is run first", writer.name));
                    of_run(&mut out, &from, &writer, &wn, &mut made, replicas, &params, &tree);
                }
                None => {
                    let patterns: Vec<&str> = missing.iter().map(|m| m.1).collect();
                    out.push(format!("# {what}: read as the run that wrote it left it under DIR ({}); no case here writes it", patterns.join(", ")));
                }
            }
        }
        of_run(&mut out, lock, run, n, &mut made, replicas, "", &tree);
        written.extend(n.writes.iter().cloned());
    }
    Ok(out)
}

/// The commands of one run of a lock.
#[allow(clippy::too_many_arguments)]
fn of_run(out: &mut Vec<String>, lock: &Lock, run: &LockRun, n: &Needs, made: &mut BTreeSet<String>, replicas: i64, params: &str, tree: &str) {
    let which = if lock.runs.len() > 1 { format!(" --case-run {}", run.name) } else { String::new() };
    let required = |m: &BTreeMap<String, crate::case::Entry>| -> Vec<String> { m.iter().filter(|(_, e)| e.0 == State::Required).map(|(k, _)| k.clone()).collect() };
    let mut params = params.to_string();
    for k in required(&run.params) {
        params += &format!(" --param {k}=VALUE");
    }
    let options = required(&run.run);
    let seed = if options.iter().any(|k| k == "seed") { " --seed SEED" } else { "" };
    if n.state || n.datasets.iter().any(|d| !made.contains(d)) {
        let at = if n.state { format!(" --replicas {replicas}") } else { String::new() };
        out.push(format!("aeiou datagen --case {}{which}{at}{seed}{params}{tree} --root DIR", lock.name));
        made.extend(n.datasets.iter().cloned());
    }
    let given: String = options.iter().map(|k| if k == "seed" { seed.to_string() } else { format!(" --{} VALUE", k.replace('_', "-")) }).collect();
    let results = if n.run_order { " --results PREFIX" } else { "" };
    out.push(format!("aeiou run --case {}{which} --replicas {replicas}{given}{params}{tree} --root DIR{results}", lock.name));
}

/// The case whose run writes what `reader` reads: of the runs that write every one of its
/// input patterns the one with the most of the reader's own values, the case of the same name
/// before another; with it a `--param` for each parameter both have whose value there is
/// another, so that what it leaves is what this case reads.
fn writer(reader: &LockRun, n: &Needs, index: &Index, workloads: &Path, name: &str) -> Result<Option<(Lock, LockRun, Needs, String)>> {
    let same = |full: &str| full.rsplit('/').next() == name.rsplit('/').next();
    let mut best: Option<((usize, bool), (Lock, LockRun, Needs, String))> = None;
    for case in &index.cases {
        // a case that cannot be read is no writer, and its own listing says why
        let Ok(lock) = lock_of(case, workloads) else { continue };
        for run in &lock.runs {
            // by the patterns in its text first: reading every abstract whole takes seconds
            let text = std::fs::read_to_string(workloads.join(&run.abstract_rel)).unwrap_or_default();
            if !n.reads.values().all(|p| text.contains(&Value::String(p.clone()).to_string())) {
                continue;
            }
            let Ok(w) = needs(run, workloads) else { continue };
            if !n.reads.values().all(|p| w.writes.contains(p)) {
                continue;
            }
            let mut params = String::new();
            let mut differ = 0;
            for (k, (state, v)) in &reader.params {
                if let (Some((theirs, there)), Some(v)) = (run.params.get(k), v) {
                    if there.as_ref() != Some(v) && *theirs != State::Locked && *state != State::Required {
                        differ += 1;
                        params += &format!(" --param {}", quoted(&format!("{k}={v}")));
                    }
                }
            }
            let rank = (differ, !same(&lock.name));
            if best.as_ref().is_none_or(|(r, _)| rank < *r) {
                best = Some((rank, (lock.clone(), run.clone(), w, params)));
            }
        }
    }
    Ok(best.map(|(_, b)| b))
}

/// The vocabulary for `aeiou cases --help`: every attribute and its values, without their
/// meanings, which CATALOG.md has; or why there is none.
pub fn vocabulary_help(workloads: Result<PathBuf>) -> String {
    let index = workloads.and_then(|w| Index::load(&w));
    match index {
        Ok(index) => {
            let catalog = index.path.with_file_name("CATALOG.md");
            let mut out = format!("Attributes and their values (from {}; what each means is in {}):\n", index.path.display(), catalog.display());
            for a in &index.attributes {
                out += &format!("  {}: {}\n", a.name, a.values.join(", "));
            }
            out
        }
        Err(e) => format!("Attributes and their values: no catalog.json to read them from ({e:#}); give --workloads DIR"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(attributes: &[(&str, &[&str])]) -> Index {
        Index {
            path: PathBuf::from("w/catalog.json"),
            attributes: attributes.iter().map(|(n, v)| Attribute { name: n.to_string(), values: v.iter().map(|s| s.to_string()).collect() }).collect(),
            cases: Vec::new(),
        }
    }

    /// A lock that fixes a value and requires another: the case shows each by its state, and
    /// its commands give the required one with --param; several GPU counts are listed, the
    /// commands at the first.
    #[test]
    fn one_case_shows_each_state_and_gives_what_is_required() {
        let lock = Lock::parse(r#"{"lock_version": 1, "name": "m/c", "runs": [{"name": "a", "abstract": "x/a.ast.json", "ast_sha256": "0",
            "params": {"seed_bytes": {"locked": 4}, "steps": {"default": 10}, "step_time": {"required": true}}}]}"#, "m/c/case.lock.json").unwrap();
        assert_eq!(states(&lock, "a"), (vec!["seed_bytes".into()], vec!["steps".into()], vec!["step_time".into()]));
        assert_eq!(states(&lock, "b"), (vec![], vec![], vec![]));
        let case = serde_json::json!({"name": "m/c", "dir": "k/m/cases/c", "lock": "k/m/cases/c/case.lock.json", "description": "k/m/cases/c/DESCRIPTION.md",
            "replicas": [8, 16], "attributes": {"kind": "use", "phase": ["training", "inference"]}, "runs": [{"ast": "a", "does": "d", "is": "i", "attributes": {}}]});
        let out = render_one(&case, &lock, &index(&[("phase", &["training", "inference"]), ("kind", &["use"])]), &["aeiou run --root DIR".into()]);
        for want in ["  replicas     8, 16", "  attributes   phase=training,inference kind=use", "  locked       seed_bytes",
                     "  required     step_time (a submission gives each with --param NAME=VALUE)",
                     "  aeiou run --root DIR"] {
            assert!(out.lines().any(|l| l == want), "no {want:?} in:\n{out}");
        }
        assert_eq!(gpus_shown(&[8, 16]), "8 or 16 replicas");
        assert_eq!(gpus_shown(&[1]), "1 replica");
        // a row with no application nor class: the tags it has
        let list = render_list(&[&case], 1, &index(&[]));
        assert!(list.contains("\nm/c  use, 8 or 16 replicas\n    d\n"), "{list}");
        // the index names no lock
        let bad = serde_json::json!({"name": "m/c", "lock": "k/m/cases/c/other.json"});
        assert!(format!("{:#}", lock_of(&bad, Path::new("w")).unwrap_err()).contains("m/c: the index names no lock for it"));
    }

    /// An index that is JSON of the right version but not the index's shape is refused as such.
    #[test]
    fn an_index_of_another_shape_is_refused() {
        let dir = std::env::temp_dir().join(format!("aeiou-listing-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for text in [r#"{"catalog_version": 1, "attributes": {}, "cases": []}"#, r#"{"catalog_version": 1, "attributes": [{"values": []}], "cases": []}"#,
                     r#"{"catalog_version": 1, "attributes": [], "cases": [{"dir": "x"}]}"#, r#"{"attributes": [], "cases": []}"#] {
            std::fs::write(dir.join(INDEX_FILE), text).unwrap();
            let e = format!("{:#}", Index::load(&dir).unwrap_err());
            assert!(e.contains("not the catalog's index") || e.contains("catalog_version missing"), "{text}: {e}");
        }
        std::fs::write(dir.join(INDEX_FILE), r#"{"catalog_version": 1, "attributes": [], "cases": [{"name": "m/c"}]}"#).unwrap();
        assert_eq!(Index::load(&dir).unwrap().names(), vec!["m/c".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Near names: by containment from three characters, by two edits at most, eight at most;
    /// a mechanism/case name given is matched by its case.
    #[test]
    fn near_names_are_few_and_close() {
        let names: Vec<String> = (0..12).map(|i| format!("m/case-{i}")).chain(["n/other".to_string()]).collect();
        assert_eq!(near(&names, "case").len(), 8);
        assert_eq!(near(&names, "othr"), vec!["n/other".to_string()]);
        assert_eq!(near(&names, "x/othr"), vec!["n/other".to_string()]);
        assert!(near(&names, "zz").is_empty());
        assert_eq!(edits("kitten", "sitting"), 3);
        assert_eq!(edits("", "abc"), 3);
        assert!(matches_name("m/c", "c") && matches_name("m/c", "m/c") && !matches_name("m/c", "m"));
    }

    /// A filter's forms, and what a case's values are: its own, then every run's.
    #[test]
    fn filters_parse_and_hold() {
        let idx = index(&[("kind", &["use", "example"]), ("api", &["sync", "mmap"])]);
        let case = serde_json::json!({"attributes": {"kind": "use"}, "runs": [{"attributes": {"api": "sync"}}, {"attributes": {"api": "mmap"}}]});
        assert_eq!(values(&case, "api"), vec!["sync".to_string(), "mmap".to_string()]);
        assert!(Filter::parse("api=mmap", &idx).unwrap().holds(&case));
        assert!(!Filter::parse("api!=mmap", &idx).unwrap().holds(&case));
        assert!(Filter::parse("kind!=example", &idx).unwrap().holds(&case));
        for bad in ["k!ind=use", "kind=use=x", "!=use"] {
            assert!(format!("{:#}", Filter::parse(bad, &idx).unwrap_err()).contains("ATTR=VALUE keeps"), "{bad}");
        }
    }
}

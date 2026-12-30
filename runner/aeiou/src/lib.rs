//! `aeiou`: the abstract-driven I/O workload runner. Layer 3 of the design in
//! `GRAMMAR_OPTIONS.md` Option D: it loads the AST contract (`schema/`), validates it, and
//! executes it: the AST, its canonical hash, the validator, positional randomness, the VM that
//! turns an AST plus `(seed, gpus, params)` into each actor's op stream and the workload
//! fingerprint (`aeiou dry-run`), the blocking I/O backends and the thread-per-actor executor
//! (`aeiou run`), the payload generator and dataset manifest (`aeiou datagen`), and the
//! in-process coordinator.

/// `eprintln!` that drops what a closed standard error cannot take (`2>&1 | head`): a tool
/// cannot say its error stream is gone, so it says nothing of it and keeps its own status,
/// where `eprintln!` panics (status 101). Every message of the runner and of `aeiou-trace`.
#[macro_export]
macro_rules! eprintln_or_drop {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

/// `eprint!` that drops what a closed standard error cannot take, as `eprintln_or_drop!`.
#[macro_export]
macro_rules! eprint_or_drop {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = write!(std::io::stderr(), $($arg)*);
    }};
}

pub mod applications;
pub mod ast;
pub mod aio;
pub mod backend;
pub mod canon;
pub mod capset;
pub mod clock;
pub mod capture;
pub mod case;
pub mod claim;
pub mod compare;
pub mod cold;
pub mod coord;
pub mod counters;
pub mod datagen;
pub mod emit;
pub mod endpoint;
#[cfg(feature = "formats")]
pub mod formats;
pub mod gate;
pub mod hook;
pub mod digest;
pub mod dryrun;
pub mod ebpf;
pub mod ebpf_text;
pub mod eval;
pub mod exclude;
pub mod fasthash;
pub mod exec;
pub mod interview;
pub mod export;
pub mod limits;
pub mod lower;
pub mod listing;
pub mod metrics;
pub mod object;
pub mod objectlog;
mod odds;
pub mod options;
pub mod order;
pub mod pattern;
pub mod glob;
pub mod permute;
pub mod plan;
pub mod project;
pub mod payload;
pub mod report;
pub mod results;
pub mod requests;
pub mod rng;
pub mod run;
pub mod saved;
pub mod seq;
pub mod signals;
pub mod space;
pub mod state;
pub mod sites;
pub mod strace;
#[cfg(test)]
mod testing;
pub mod trace;
pub mod uring;
pub mod usage;
pub mod validate;
pub mod vm;
pub mod writers;
pub mod waits;

use std::path::Path;

/// A loaded, annotated, validated AST with its canonical hash.
pub struct Loaded {
    pub ast: ast::Ast,
    pub sha256: String,
    pub ops: std::collections::BTreeMap<&'static str, usize>,
    /// Where the abstract's opens with `DIRECT` are (`actors/0/body/2`), each once.
    pub direct_opens: Vec<String>,
    /// The document as parsed, for the resolved dataset definitions of the manifest.
    pub doc: serde_json::Value,
    /// The files of the `trace` nodes, by the `file` the node names (`trace.rs`); loaded
    /// relative to the document's directory, so empty for a document loaded from text.
    pub traces: std::collections::HashMap<String, std::sync::Arc<trace::TraceFile>>,
}

impl Loaded {
    /// The warning of a run or a dry run (`what`: "issued" or "planned") whose parameters leave
    /// nothing of the workload: `ops` in all, none a read or a write (`data` false) though the
    /// abstract holds one. A step count or a batch of 0 or less is such (RC4 review: it ended as
    /// any other, with no word), an abstract that holds no op is not. No bound is declared for it to break, so it is not refused.
    pub fn did_nothing(&self, ops: u64, data: bool, what: &str) -> Option<String> {
        fn holds(v: &serde_json::Value) -> bool {
            match v {
                serde_json::Value::Object(o) => o.iter().any(|(k, x)| matches!(k.as_str(), "read" | "write") && x.get("file").is_some() || holds(x)),
                serde_json::Value::Array(a) => a.iter().any(holds),
                _ => false,
            }
        }
        // one of compute and barriers alone has none to leave out
        if self.ops.is_empty() && self.traces.is_empty() {
            return None;
        }
        let none = if ops == 0 {
            "no op"
        } else if !data && holds(&self.doc["actors"]) {
            "no read and no write"
        } else {
            return None;
        };
        Some(format!("{none} was {what}: the parameters in effect leave the workload nothing to do (a count, as of steps or a batch, of 0 or less?)"))
    }
}

/// What an abstract is, for the message when the path given is not one.
const WHAT_AN_ABSTRACT: &str = "an abstract is the `.ast.json` file aeiou-build writes from a builder script";

/// Load an abstract from `path`. A path that is no abstract is a usage error (`usage.rs`):
/// a builder script, a file that does not exist, a file that is not JSON; each message says
/// what an abstract is. A JSON document that is an invalid abstract is a plain failure.
pub fn load(path: &Path) -> anyhow::Result<Loaded> {
    let shown = path.display();
    if path.extension().is_some_and(|e| e == "py") {
        return Err(usage::err(format!(
            "{shown}: a builder script, not an abstract; `aeiou-build {shown}` writes the abstracts it authors (`<name>.ast.json`) next to it, and those are what the runner takes"
        )));
    }
    let text = std::fs::read_to_string(path).map_err(|e| {
        let hint = if path.extension().is_some_and(|e| e == "json") { String::new() } else { format!("; {WHAT_AN_ABSTRACT}") };
        usage::err(format!("{shown}: {e}{hint}"))
    })?;
    if let Err(e) = serde_json::from_str::<serde_json::Value>(&text) {
        return Err(usage::err(format!("{shown}: not an abstract ({e}); {WHAT_AN_ABSTRACT}")));
    }
    let mut loaded = load_str(&text).map_err(|e| anyhow::anyhow!("{shown}: {e}"))?;
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    loaded.traces = trace::load_all(&loaded.ast, &dir).map_err(|e| anyhow::anyhow!("{shown}: {e}"))?;
    Ok(loaded)
}

pub fn load_str(text: &str) -> anyhow::Result<Loaded> {
    let doc: serde_json::Value = serde_json::from_str(text)?;
    // before the hash and the typed parse: an integer outside the contract's range has
    // become a float in `doc`, and would hash and run as one
    let ints = canon::int_range_errors(text);
    if !ints.is_empty() {
        let name = doc.get("name").and_then(|v| v.as_str()).unwrap_or("ast");
        anyhow::bail!("invalid abstract:\n  {}", ints.iter().map(|e| format!("{name}: {e}")).collect::<Vec<_>>().join("\n  "));
    }
    let sha256 = canon::sha256_hex(&doc);
    let ast = ast::parse(text)?;
    let (ops, direct_opens) = validate::check_with_ops(&ast).map_err(|errs| anyhow::anyhow!("invalid abstract:\n  {}", errs.join("\n  ")))?;
    Ok(Loaded { ast, sha256, ops, direct_opens, doc, traces: Default::default() })
}

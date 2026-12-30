//! The AST contract (`schema/abstract-ast.schema.json`, v0.11) as Rust types.
//!
//! Every node, expression, distribution, and handle is externally tagged: a JSON object with
//! exactly one key naming its kind. `deny_unknown_fields` on every struct and serde's enum
//! decoding give the structural checks of the schema; the semantic rules (`schema/README.md`
//! §4) live in `validate.rs`. The types carry nothing but what the JSON carries, plus the
//! `site` of every positional draw, filled by `sites::annotate` after loading.

use std::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;

use serde::Deserialize;

/// The contract versions this runner reads (brief item 80; `ARCHITECTURE.md` 7.5): every one
/// from the floor to its own. A document carries the lowest that holds what it uses
/// (`validate::SINCE`), so an addition changes the hash of no abstract without it. A change
/// that is not an addition raises the floor to its version.
pub const AST_FLOOR: &str = "0.36";
pub const AST_VERSION: &str = "0.43";

/// A version in order (`0.9` before `0.23`), `None` for what is not one in its one spelling.
pub fn version_key(v: &str) -> Option<(u32, u32)> {
    let (a, b) = v.split_once('.')?;
    let k = (a.parse().ok()?, b.parse().ok()?);
    (format!("{}.{}", k.0, k.1) == v).then_some(k)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ast {
    pub ast: String,
    pub name: String,
    #[serde(default, deserialize_with = "present")]
    pub doc: Option<String>,
    /// The API the application this abstract was traced from issues its POSIX I/O through, a
    /// `--posix` name; absent: `sync`. A run uses it unless told otherwise (v0.7; `api` in
    /// v0.6, `backend` before, v0.3).
    #[serde(default, deserialize_with = "present")]
    pub posix: Option<String>,
    /// The application's cache mode on its POSIX names, a `--cache` name: `direct` when it
    /// opens every regular file `O_DIRECT`; absent: `per-open`, the open flags of the op
    /// stream (v0.6).
    #[serde(default, deserialize_with = "present")]
    pub cache: Option<String>,
    /// How the application's S3 client uses the store, an `--s3` name: `blocking` (a thread
    /// waiting on each request) or `async` (many requests in flight per thread); absent:
    /// `blocking` (v0.7).
    #[serde(default, deserialize_with = "present")]
    pub s3: Option<String>,
    /// How a draw's site is named (contract 0.40, brief item 91): `binding`, by the name of the
    /// `let` or `array` whose value holds it and its place in that value; `path` or absent, by
    /// its JSON pointer (`sites.rs`).
    #[serde(default, deserialize_with = "present")]
    pub sites: Option<String>,
    #[serde(default)]
    pub params: BTreeMap<String, Param>,
    #[serde(default)]
    pub datasets: BTreeMap<String, Dataset>,
    #[serde(default)]
    pub namespaces: BTreeMap<String, Namespace>,
    pub actors: BTreeMap<String, Actor>,
    #[serde(default, deserialize_with = "present")]
    pub provenance: Option<serde_json::Map<String, serde_json::Value>>,
    /// The names a `prev` reads (contract 0.15), filled by `sites::annotate` after loading;
    /// empty before, and then no `let` keeps its values for `prev`.
    #[serde(skip)]
    pub prev_names: std::sync::OnceLock<std::collections::HashSet<String>>,
    /// Whether an expression anywhere reads `demand_now` (contract 0.37), filled by
    /// `sites::annotate` as `prev_names` is.
    #[serde(skip)]
    pub demand_now: std::sync::atomic::AtomicBool,
    /// Rule V46's refusals (contract 0.41), judged by `parse` over the document as written
    /// (`clock::v46`), each `path: message`; reported last, as `schema/check.py` reports them.
    #[serde(skip)]
    pub v46: Vec<String>,
    /// What of contract 0.41 the document's actors use, found by `parse` in the JSON as
    /// `schema/check.py`'s `SINCE` finds it: a `clock`, a `word`, and a read of `hosts` or
    /// `host_ranks` anywhere.
    #[serde(skip)]
    pub uses_041: Uses041,
    #[serde(skip)]
    pub uses_042: Uses042,
    #[serde(skip)]
    pub uses_043: Uses043,
    /// Under `sites: "binding"` (contract 0.40), each draw, `pick`, or `fresh` in a body outside
    /// a binding's value, by its document path and kind, filled by `sites::annotate`: rule V45
    /// refuses them.
    #[serde(skip)]
    pub unbound: std::sync::OnceLock<Vec<(String, &'static str)>>,
    /// The document's `group`s (contract 0.35), filled by `parse` when it splices them into
    /// their parents once the sites are annotated: the statements past it never see one.
    #[serde(skip)]
    pub groups: Groups,
}

/// What splicing the `group`s away keeps (contract 0.35, rule V40): each group's name and the
/// document path of the statement, in document order, and, for each statement the splice
/// moved, its spliced path and its path in the document, so an error names the document's.
#[derive(Debug, Default)]
pub struct Groups {
    pub named: Vec<(String, Vec<String>)>,
    /// The groups that name a `staging` with no `measure` (contract 0.36), by path: only a
    /// measured part draws on staging.
    pub unmeasured_staging: Vec<Vec<String>>,
    /// The groups that name a `key` or a `close` with no `measure` (contract 0.39), by path:
    /// only a measured group's instances are one by key.
    pub unmeasured_key: Vec<Vec<String>>,
    remap: std::collections::HashMap<Vec<String>, Vec<String>>,
}

impl Groups {
    /// The document's path of a spliced path: its longest moved prefix replaced.
    pub fn original(&self, path: &[String]) -> Vec<String> {
        if self.remap.is_empty() {
            return path.to_vec();
        }
        for n in (1..=path.len()).rev() {
            if let Some(o) = self.remap.get(&path[..n]) {
                let mut v = o.clone();
                v.extend_from_slice(&path[n..]);
                return v;
            }
        }
        path.to_vec()
    }
}

/// The child bodies of a statement with their path segments below it, its `answer`'s `op`
/// aside (one op, never a body).
fn bodies_mut(n: &mut Node) -> Vec<(Vec<String>, &mut Body)> {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    match n {
        Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. }
        | Node::Answered { body, .. } | Node::Span { body, .. } | Node::Group { body, .. } => vec![(s(&["body"]), body)],
        Node::Timeline { caches, body, .. } => {
            let mut v: Vec<(Vec<String>, &mut Body)> = Vec::new();
            for (c, cache) in caches.iter_mut().enumerate() {
                if let Some(o) = cache.on_evict.as_mut() {
                    v.push((s(&["caches", &c.to_string(), "on_evict", "body"]), &mut o.body));
                }
            }
            v.push((s(&["body"]), body));
            v
        }
        Node::Cond { then, otherwise, .. } => {
            let mut v = vec![(s(&["then"]), then)];
            if let Some(o) = otherwise.as_mut() {
                v.push((s(&["else"]), o));
            }
            v
        }
        Node::Answer { then, otherwise, .. } => vec![(s(&["then"]), then), (s(&["else"]), otherwise)],
        _ => Vec::new(),
    }
}

impl Ast {
    /// Splice every `group` into its parent (contract 0.35): its statements stand where it
    /// stood, in order, so what it binds is read after it; their sites were annotated before.
    /// A measured group (contract 0.36, `measure`) stays one statement, the run's measured part
    /// (`Node::Span`, named by its `measure`), its body spliced in turn.
    pub fn splice_groups(&mut self) {
        fn expand(nodes: Body, orig: &[String], groups: &mut Groups, out: &mut Vec<(Node, Vec<String>, &'static str)>) {
            for (i, n) in nodes.into_iter().enumerate() {
                let mut at = orig.to_vec();
                at.push(i.to_string());
                match n {
                    Node::Group { name, measure: Some(measure), staging, key, close, body } => {
                        groups.named.push((name, [&at[..], &["group".to_string()]].concat()));
                        out.push((Node::Span { name: measure, staging, key, close, body }, at, "group"));
                    }
                    Node::Group { name, measure: None, staging, key, close, body } => {
                        at.push("group".into());
                        if staging.is_some() {
                            groups.unmeasured_staging.push(at.clone());
                        }
                        if key.is_some() || close.is_some() {
                            groups.unmeasured_key.push(at.clone());
                        }
                        groups.named.push((name, at.clone()));
                        at.push("body".into());
                        expand(body, &at, groups, out);
                    }
                    n => {
                        let kind = n.kind();
                        out.push((n, at, kind))
                    }
                }
            }
        }
        fn splice(body: &mut Body, flat: &[String], orig: &[String], groups: &mut Groups) {
            let mut items = Vec::new();
            expand(std::mem::take(body), orig, groups, &mut items);
            for (k, (mut n, at, okind)) in items.into_iter().enumerate() {
                let mut here = flat.to_vec();
                here.push(k.to_string());
                let kind = n.kind();
                if here != at || kind != okind {
                    groups.remap.insert([&here[..], &[kind.to_string()]].concat(), [&at[..], &[okind.to_string()]].concat());
                    groups.remap.insert(here.clone(), at.clone());
                }
                for (seg, b) in bodies_mut(&mut n) {
                    let (mut f, mut o) = (here.clone(), at.clone());
                    f.push(kind.into());
                    o.push(okind.into());
                    f.extend(seg.iter().cloned());
                    o.extend(seg);
                    splice(b, &f, &o, groups);
                }
                body.push(n);
            }
        }
        let mut groups = Groups::default();
        for (name, a) in self.actors.iter_mut() {
            let root = vec!["actors".to_string(), name.clone(), "body".to_string()];
            splice(&mut a.body, &root, &root, &mut groups);
        }
        if !groups.named.is_empty() || !groups.unmeasured_staging.is_empty() || !groups.unmeasured_key.is_empty() {
            self.groups = groups;
        }
    }
}

impl Ast {
    /// Whether a `timeline` is anywhere in the document.
    pub fn has_timeline(&self) -> bool {
        self.actors.values().any(|a| body_has_timeline(&a.body))
    }

    /// Whether a statement anywhere in the document is one `f` holds of.
    pub fn any_node(&self, f: &dyn Fn(&Node) -> bool) -> bool {
        self.actors.values().any(|a| any_node(&a.body, f))
    }

    /// Whether a timeline declares a `window` (contract 0.37) anywhere in the document.
    pub fn has_window(&self) -> bool {
        self.actors.values().any(|a| any_node(&a.body, &|n| matches!(n, Node::Timeline { window: Some(_), .. })))
    }

    /// Whether a measured group holds a store of `present: touch` (contract 0.37): a lookup that
    /// may wait for its cache's room, G1's admission in a request's time to first token.
    pub fn touch_in_measured(&self) -> bool {
        self.any_node(&|n| matches!(n, Node::Span { body, .. } if any_node(body, &|m| matches!(m, Node::Store { present: Present::Touch, .. }))))
    }

    /// Whether a `demand` (contract 0.30) is anywhere in the document.
    pub fn has_demand(&self) -> bool {
        fn walk(nodes: &[Node]) -> bool {
            nodes.iter().any(|n| match n {
                Node::Demand { .. } => true,
                Node::Timeline { body, .. } | Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. }
                | Node::Span { body, .. } => walk(body),
                Node::Cond { then, otherwise, .. } => walk(then) || otherwise.as_deref().is_some_and(walk),
                Node::Answer { then, otherwise, .. } => walk(then) || walk(otherwise),
                _ => false,
            })
        }
        self.actors.values().any(|a| walk(&a.body))
    }

    /// Whether a timeline whose order follows the run (contract 0.30, `order: "run"`) is
    /// anywhere in the document.
    pub fn has_run_order(&self) -> bool {
        self.actors.values().any(|a| body_has_run_order(&a.body))
    }

    /// Whether a timeline's lanes can lag its plan: one of `order: "run"` never does, its plan
    /// holding what the run did (`exec::Lane::lag`), so it has no lag to report, bound, or judge.
    pub fn has_lag(&self) -> bool {
        self.actors.values().any(|a| any_node(&a.body, &|n| matches!(n, Node::Timeline { order, .. } if *order != TlOrder::Run)))
    }

    /// The names of the `span`s anywhere in the document (contract 0.20).
    pub fn span_names(&self) -> std::collections::BTreeSet<String> {
        self.names_of(&|n| match n {
            Node::Span { name, .. } => Some(name),
            _ => None,
        })
    }

    /// The names of the `count`s anywhere in the document (contract 0.39).
    pub fn count_names(&self) -> std::collections::BTreeSet<String> {
        self.names_of(&|n| match n {
            Node::Count { name, .. } => Some(name),
            _ => None,
        })
    }

    /// How many instances could hold a span of the measured group `name`, of `count` by actor, and
    /// whether every one is in a timeline: whose window a window's percentile is.
    pub fn measurers(&self, name: &str, count: &dyn Fn(&str) -> i64) -> (i64, bool) {
        let is = |n: &Node| matches!(n, Node::Span { name: x, .. } if x == name);
        let inside = std::cell::Cell::new(true);
        let n = self
            .actors
            .iter()
            .filter(|(_, a)| any_node(&a.body, &is))
            .map(|(k, a)| {
                fn outside(nodes: &[Node], is: &dyn Fn(&Node) -> bool) -> bool {
                    // a timeline is in its actor's own body, never in a loop or an arm
                    nodes.iter().any(|n| !matches!(n, Node::Timeline { .. }) && any_node(std::slice::from_ref(n), is))
                }
                if outside(&a.body, &is) {
                    inside.set(false);
                }
                count(k)
            })
            .sum();
        (n, inside.get())
    }

    fn names_of(&self, pick: &dyn Fn(&Node) -> Option<&String>) -> std::collections::BTreeSet<String> {
        fn walk(nodes: &[Node], pick: &dyn Fn(&Node) -> Option<&String>, out: &mut std::collections::BTreeSet<String>) {
            for n in nodes {
                if let Some(name) = pick(n) {
                    out.insert(name.clone());
                }
                match n {
                    Node::Span { body, .. } | Node::Timeline { body, .. } | Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } => walk(body, pick, out),
                    Node::Cond { then, otherwise, .. } => {
                        walk(then, pick, out);
                        if let Some(o) = otherwise {
                            walk(o, pick, out);
                        }
                    }
                    Node::Answer { then, otherwise, .. } => {
                        walk(then, pick, out);
                        walk(otherwise, pick, out);
                    }
                    _ => {}
                }
            }
        }
        let mut out = std::collections::BTreeSet::new();
        for a in self.actors.values() {
            walk(&a.body, pick, &mut out);
        }
        out
    }
}

/// Whether `f` holds of a statement anywhere in `nodes`, the bodies of a timeline's caches'
/// `on_evict` included.
pub fn any_node(nodes: &[Node], f: &dyn Fn(&Node) -> bool) -> bool {
    nodes.iter().any(|n| {
        f(n) || match n {
            Node::Timeline { caches, body, .. } => caches.iter().any(|c| c.on_evict.as_ref().is_some_and(|o| any_node(&o.body, f))) || any_node(body, f),
            Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } | Node::Span { body, .. } => any_node(body, f),
            Node::Cond { then, otherwise, .. } => any_node(then, f) || otherwise.as_deref().is_some_and(|o| any_node(o, f)),
            Node::Answer { op, then, otherwise, .. } => any_node(std::slice::from_ref(&**op), f) || any_node(then, f) || any_node(otherwise, f),
            _ => false,
        }
    })
}

/// Whether a timeline whose order follows the run is anywhere in `nodes`.
pub fn body_has_run_order(nodes: &[Node]) -> bool {
    nodes.iter().any(|n| match n {
        Node::Timeline { order, .. } => *order == TlOrder::Run,
        Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Span { body, .. } => body_has_run_order(body),
        Node::Cond { then, otherwise, .. } => body_has_run_order(then) || otherwise.as_deref().is_some_and(body_has_run_order),
        _ => false,
    })
}

/// Whether a `timeline` is anywhere in `nodes`.
pub fn body_has_timeline(nodes: &[Node]) -> bool {
    nodes.iter().any(|n| match n {
        Node::Timeline { .. } => true,
        Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Loader { body, .. } | Node::Phase { body, .. } | Node::Submit { body, .. } | Node::Answered { body, .. } | Node::Span { body, .. } => body_has_timeline(body),
        Node::Cond { then, otherwise, .. } => body_has_timeline(then) || otherwise.as_deref().is_some_and(body_has_timeline),
        _ => false,
    })
}

#[derive(Debug, Deserialize)]
#[serde(try_from = "RawParam")]
pub struct Param {
    /// The value a run takes when no later layer gives one; `None` for a **required**
    /// parameter (contract 0.11), which a use case, a submission, or the command line must
    /// give. A storage-reported parameter's default is its `fallback`.
    pub default: Option<PValue>,
    /// `{"from": "st_blksize", "of": DATASET, "fallback": N}` (contract 0.11): the value the
    /// storage reports, read at the gate, `fallback` where it reports none.
    pub source: Option<Source>,
    /// The kind a value must have: declared with `kind` on a required parameter, the
    /// default's otherwise.
    pub kind: Kind,
    /// An array's element kind; `None` for an empty array default, whose elements are any.
    pub items: Option<Kind>,
    /// What a submission sizes per site (`samples`, contract 0.11): a rules file's `freeze`
    /// makes every `scale` parameter required.
    pub scale: bool,
    pub doc: Option<String>,
    pub cli: Option<bool>,
    pub unit: Option<String>,
}

impl Param {
    pub fn required(&self) -> bool {
        self.default.is_none()
    }
}

/// The kind of a parameter's value (contract 0.11): what a value given for it must be. An
/// `int` takes an integral number (`3e3` is `3000`), a `float` any number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Int,
    Float,
    Bool,
    Str,
    Dist,
    Array,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Int => "int",
            Kind::Float => "float",
            Kind::Bool => "bool",
            Kind::Str => "str",
            Kind::Dist => "dist",
            Kind::Array => "array",
        }
    }

    /// The kind of `v`, and of its first element when it is an array. `null`, the `none`
    /// outcome of a mixture, is taken as a `str` (no committed abstract has a `null` default).
    pub fn of(v: &PValue) -> (Kind, Option<Kind>) {
        match v {
            PValue::Dist(_) => (Kind::Dist, None),
            PValue::Array(a) => (Kind::Array, a.first().map(|x| Kind::of(x).0)),
            PValue::Scalar(Literal::Int(_)) => (Kind::Int, None),
            PValue::Scalar(Literal::Float(_)) => (Kind::Float, None),
            PValue::Scalar(Literal::Bool(_)) => (Kind::Bool, None),
            PValue::Scalar(Literal::Str(_) | Literal::Null) => (Kind::Str, None),
        }
    }
}

/// A value the storage reports (contract 0.11, `DESIGN_REVIEW.md` §3.78 point 11): what the
/// application reads from the file system it runs on, the system under test's by the
/// interposition test, so never a value of the workload.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub from: SourceName,
    /// The dataset whose storage reports it: `fstat` of its first file at the gate.
    pub of: String,
    /// The value where the storage reports none (an object store).
    pub fallback: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum SourceName {
    /// `st_blksize`, the request size of Python's `BufferedReader`.
    #[serde(rename = "st_blksize")]
    StBlksize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawDefault {
    // a value first: a list of the source's three fields would be read as one (RC2)
    Value(PValue),
    From(Source),
}

/// A key that is present is `Some`, `null` included (`"default": null`, the `none` outcome). On
/// every optional key that holds no expression: serde reads its `null` as the key left out, where
/// the schema has no `null` (RC2). An expression's may be one, and is the key left out (V27).
fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawParam {
    #[serde(default, deserialize_with = "present")]
    default: Option<RawDefault>,
    #[serde(default, deserialize_with = "present")]
    kind: Option<Kind>,
    #[serde(default, deserialize_with = "present")]
    items: Option<Kind>,
    #[serde(default, deserialize_with = "present")]
    scale: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    doc: Option<String>,
    #[serde(default, deserialize_with = "present")]
    cli: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    unit: Option<String>,
}

impl TryFrom<RawParam> for Param {
    type Error = String;

    fn try_from(r: RawParam) -> Result<Param, String> {
        let (default, source, kind, items) = match (r.default, r.kind) {
            (Some(_), Some(_)) => return Err("a parameter with a default takes its kind from it; `kind` is for a required one (no default)".into()),
            (None, None) => return Err("a parameter needs a `default` or, required, a `kind`".into()),
            (None, Some(k)) => {
                if (k == Kind::Array) != r.items.is_some() {
                    return Err("`items`, the element kind, goes with `kind: array` and only with it".into());
                }
                if r.items == Some(Kind::Array) {
                    return Err("`items` may not be `array`".into());
                }
                (None, None, k, r.items)
            }
            (Some(d), None) => {
                if r.items.is_some() {
                    return Err("`items` goes with `kind: array` on a required parameter".into());
                }
                match d {
                    RawDefault::From(s) => (Some(PValue::Scalar(Literal::Int(s.fallback))), Some(s), Kind::Int, None),
                    RawDefault::Value(v) => {
                        let v = one_kind(v);
                        let (k, i) = Kind::of(&v);
                        (Some(v), None, k, i)
                    }
                }
            }
        };
        Ok(Param { default, source, kind, items, scale: r.scale.unwrap_or(false), doc: r.doc, cli: r.cli, unit: r.unit })
    }
}

/// A parameter's default as given, but an array that holds a float is an array of floats, its integers
/// the floats they equal: `[1, 2.5]` is `[1.0, 2.5]` (RC4). `payload::param_values` and `check.py`'s
/// `one_kind` do the same to the JSON.
fn one_kind(v: PValue) -> PValue {
    match v {
        PValue::Array(mut a) if a.iter().any(|x| matches!(x, PValue::Scalar(Literal::Float(_)))) => {
            for x in &mut a {
                if let PValue::Scalar(l) = x {
                    if let Literal::Int(n) = *l {
                        *l = Literal::Float(n as f64);
                    }
                }
            }
            PValue::Array(a)
        }
        v => v,
    }
}

/// A parameter value: a scalar, a distribution, or an array of these.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PValue {
    Dist(Dist),
    Array(Vec<PValue>),
    Scalar(Literal),
}

/// A JSON scalar; `null` is the `none` outcome of a mixture.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Literal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

// ---------------------------------------------------------------- distributions

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub enum Dist {
    Const(Box<Expr>),
    Uniform { lo: Box<Expr>, hi: Box<Expr> },
    Uniform64 {},
    Normal { mean: Box<Expr>, sd: Box<Expr>, #[serde(default)] min: Option<Box<Expr>>, #[serde(default)] max: Option<Box<Expr>> },
    Lognormal { median: Box<Expr>, sigma: f64, #[serde(default)] min: Option<Box<Expr>>, #[serde(default)] max: Option<Box<Expr>> },
    Empirical { values: Vec<Literal>, weights: Vec<f64> },
    Zipf { s: f64 },
    Hotset { fraction: f64, weight: f64 },
    Mixture(Vec<MixtureArm>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixtureArm {
    pub weight: f64,
    /// `null` the `none` outcome; without the attribute a key left out would be one too.
    #[serde(deserialize_with = "Option::deserialize")]
    pub dist: Option<DistRef>,
}

/// A distribution, or an expression that evaluates to one (a parameter, or a cond).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum DistRef {
    Dist(Dist),
    Expr(Expr),
}

// ---------------------------------------------------------------- expressions

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Expr {
    Lit(Literal),
    Node(Box<ExprNode>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActorAttr {
    Id,
    Count,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExprNode {
    Param(String),
    Index(String),
    Ref(String),
    At { #[serde(rename = "ref")] name: String, index: Expr },
    Actor(ActorAttr),
    Draw(Draw),
    Elem { array: String, index: Expr },
    Len(String),
    /// How many consecutive indices `from`, `from + 1`, ... an array a `holds` or a `set` bound
    /// holds: its leading run from there (contract 0.28).
    Run { array: String, from: Expr },
    /// How many elements of such an array are less than `bound` (contract 0.28).
    Below { array: String, bound: Expr },
    Sum(String),
    Size(Handle),
    Offset(Handle),
    /// Index of the unit holding a sample, within its file.
    UnitIndex(Handle),
    /// Number of units in a file.
    Units(Handle),
    Chunks(Handle),
    Count(String),
    Dirs(String),
    Add([Expr; 2]),
    Sub([Expr; 2]),
    Mul([Expr; 2]),
    Div([Expr; 2]),
    Mod([Expr; 2]),
    CeilDiv([Expr; 2]),
    Min([Expr; 2]),
    Max([Expr; 2]),
    Neg(Expr),
    Eq([Expr; 2]),
    Ne([Expr; 2]),
    Lt([Expr; 2]),
    Le([Expr; 2]),
    Gt([Expr; 2]),
    Ge([Expr; 2]),
    And(Vec<Expr>),
    Or(Vec<Expr>),
    Not(Expr),
    Cond(CondExpr),
    /// The entries of the named timeline published before this step, in planned order
    /// (contract 0.15, rule V30).
    Published(PublishedArg),
    /// Value `key` of entry `index` of the named timeline, in planned order (rule V30), within
    /// `group` (contract 0.17; 0 when none is given).
    Entry { timeline: String, #[serde(default)] group: Option<Expr>, index: Expr, key: String },
    /// The value the `let` `ref` took in the previous iteration of its loop, `init` in the
    /// first (contract 0.15, rule V31).
    Prev { #[serde(rename = "ref")] name: String, init: Expr },
    /// `n` new blocks, their origin the position of this node (contract 0.16, a `seq`).
    Fresh(Fresh),
    /// The first `n` blocks of the prefix named `id`, the same in every lane, actor, and run.
    Shared { id: Expr, n: Expr },
    /// The first `k` blocks of a `seq`.
    Prefix([Expr; 2]),
    /// One `seq` after another.
    Cat([Expr; 2]),
    /// The blocks of a `seq`.
    SeqLen(Expr),
    /// The key of whole chunk `chunk` of `per` blocks: the chained hash of every block to its end.
    ChunkKey { seq: Expr, chunk: Expr, per: Expr },
    /// This lane's planned time in nanoseconds (contract 0.18, rule V30).
    Now(NowArg),
    /// This lane's demand clock in nanoseconds (contract 0.37, rule V41): its planned time with
    /// every op and wait taking none and a `compute`'s `recompute` none, a function of the demand.
    DemandNow(NowArg),
    /// An attribute of the entry a tier's `order` is computed for (contract 0.18, rule V33).
    Cached(CachedAttr),
    /// What a cache of the enclosing timeline holds at the lane's planned instant, in the
    /// cache's unit; in a cache's timed eviction's `when` and `count`, of that cache at the tick
    /// (contract 0.29, rule V33; until then a statement `used` and, in the rule, `tier: used`).
    /// Member `index` of a cache declared `count` times (contract 0.31): `{"used": {"cache":
    /// NAME, "index": EXPR}}`; a name alone is member 0.
    Used(CacheRef),
    /// How many entries a cache holds; as `used` (contract 0.29, rule V33).
    Entries(CacheRef),
    /// The key of the entry an `on_evict` body runs for (contract 0.19, rule V35).
    Victim(NowArg),
    /// In an `on_evict` body, the member of the cache its victim was evicted from (contract
    /// 0.31; 0 for a cache declared without `count`).
    Member(NowArg),
    /// The run's clock in nanoseconds where the statement stands, from the run's start (contract
    /// 0.41, rule V46): reaches only an `emit`. 0 under `aeiou dry-run`.
    Clock(NowArg),
    /// In a namespace's `content` alone, the index of the 8-byte word being made (contract
    /// 0.41, rule V48).
    Word(NowArg),
    /// In a namespace's `content` alone, the written object's value of one of its integer
    /// fields (contract 0.42, rule V48).
    Field(String),
    /// The `at`-th value of a named generator's permutations of `0..n` (contract 0.42, rule
    /// V49; `permute.rs`): `ior_lfsr`, IOR's `u_lfsr_range` seeded by `seed`.
    Permute(Permute),
    /// Whether the last component of the path a handle names matches a glob (contract 0.43,
    /// rule V51; `glob.rs`): find's `-name`, tested by the runner on the name it formats.
    NameMatches(NameMatches),
    /// A value looked up by the band or the key that holds `at` (contract 0.43, rule V52).
    Table(Table),
}

/// A `permute`'s generator and operands (contract 0.42).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Permute {
    pub r#gen: PermuteGen,
    pub n: Expr,
    pub seed: Expr,
    pub at: Expr,
}

/// The generators a `permute` names (V49).
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PermuteGen {
    IorLfsr,
}

/// A `name_matches`'s operands (contract 0.43).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NameMatches {
    pub of: Handle,
    pub glob: String,
    /// The glob parsed, at its first test (V51 refuses one that does not parse).
    #[serde(skip)]
    pub parsed: std::sync::OnceLock<Result<crate::glob::Glob, String>>,
}

/// A `table` (contract 0.43): `at` looked up among the bands `from` bounds below, or the
/// `keys`; the chosen entry's `values` element, evaluated alone, or, without `values`, its place;
/// `else` the value of a miss.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    pub at: Expr,
    #[serde(default, deserialize_with = "present")]
    pub from: Option<Bounds>,
    #[serde(default, deserialize_with = "present")]
    pub keys: Option<Bounds>,
    #[serde(default, deserialize_with = "present")]
    pub values: Option<Vec<ExprLike>>,
    #[serde(default, rename = "else")]
    pub otherwise: Option<ExprLike>,
    /// Bounds or keys all integer literals (a parameter array's, once brief item 94's fold has
    /// written its values): the list and its order's verdict (V52), made at the first lookup;
    /// none when an element is not a literal.
    #[serde(skip)]
    pub literal: std::sync::OnceLock<Option<Result<Vec<i64>, String>>>,
}

/// A table's bounds or keys: a parameter array's name, or a list of literals and parameters.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Bounds {
    Array(String),
    List(Vec<Expr>),
}

impl Table {
    /// The bounds or the keys, and whether they are keys.
    pub fn bounds(&self) -> Option<(&Bounds, bool)> {
        match (&self.from, &self.keys) {
            (Some(b), None) => Some((b, false)),
            (None, Some(k)) => Some((k, true)),
            _ => None,
        }
    }

    /// Every expression a table holds but its values: `at` and a list's elements.
    pub fn exprs(&self) -> Vec<&Expr> {
        let mut v = vec![&self.at];
        for b in [&self.from, &self.keys].into_iter().flatten() {
            if let Bounds::List(l) = b {
                v.extend(l.iter());
            }
        }
        v
    }

    /// The values and `else`, the arms one of which is chosen.
    pub fn arms(&self) -> impl Iterator<Item = &ExprLike> {
        self.values.iter().flatten().chain(self.otherwise.iter())
    }
}

/// What of contract 0.43 a document uses that is no statement of its own.
#[derive(Debug, Default, Clone, Copy)]
pub struct Uses043 {
    pub name_matches: bool,
    pub table: bool,
}

/// What of contract 0.42 a document's actors use that is no statement of its own.
#[derive(Debug, Default, Clone, Copy)]
pub struct Uses042 {
    pub permute: bool,
}

/// Every expression directly under `e`, those in its distributions, handles, and arms
/// included (brief item 94). Exhaustive by design: a node added to the contract fails to compile
/// here until its children are named.
pub fn each_child<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    let Expr::Node(n) = e else { return };
    match n.as_ref() {
        ExprNode::Param(_) | ExprNode::Index(_) | ExprNode::Ref(_) | ExprNode::Actor(_) | ExprNode::Len(_) | ExprNode::Sum(_)
        | ExprNode::Count(_) | ExprNode::Dirs(_) | ExprNode::Now(_) | ExprNode::DemandNow(_) | ExprNode::Cached(_) | ExprNode::Victim(_)
        | ExprNode::Member(_) | ExprNode::Clock(_) | ExprNode::Word(_) | ExprNode::Field(_) => {}
        ExprNode::At { index, .. } | ExprNode::Elem { index, .. } | ExprNode::Run { from: index, .. } | ExprNode::Below { bound: index, .. } => f(index),
        ExprNode::Draw(d) => each_in_distref(&d.dist, f),
        ExprNode::Size(h) | ExprNode::Offset(h) | ExprNode::UnitIndex(h) | ExprNode::Units(h) | ExprNode::Chunks(h) => each_in_handle(h, f),
        ExprNode::Add(a) | ExprNode::Sub(a) | ExprNode::Mul(a) | ExprNode::Div(a) | ExprNode::Mod(a) | ExprNode::CeilDiv(a) | ExprNode::Min(a)
        | ExprNode::Max(a) | ExprNode::Eq(a) | ExprNode::Ne(a) | ExprNode::Lt(a) | ExprNode::Le(a) | ExprNode::Gt(a) | ExprNode::Ge(a)
        | ExprNode::Prefix(a) | ExprNode::Cat(a) => a.iter().for_each(f),
        ExprNode::And(a) | ExprNode::Or(a) => a.iter().for_each(f),
        ExprNode::Neg(x) | ExprNode::Not(x) | ExprNode::SeqLen(x) => f(x),
        ExprNode::Cond(c) => {
            f(&c.test);
            each_in_exprlike(&c.then, f);
            each_in_exprlike(&c.otherwise, f);
        }
        ExprNode::Published(arg) => arg.group().into_iter().for_each(f),
        ExprNode::Entry { group, index, .. } => {
            group.iter().for_each(&mut *f);
            f(index)
        }
        ExprNode::Prev { init, .. } => f(init),
        ExprNode::Fresh(fr) => f(&fr.n),
        ExprNode::Shared { id, n } => {
            f(id);
            f(n)
        }
        ExprNode::ChunkKey { seq, chunk, per } => [seq, chunk, per].into_iter().for_each(f),
        ExprNode::Used(cr) | ExprNode::Entries(cr) => cr.index().into_iter().for_each(f),
        ExprNode::Permute(p) => [&p.n, &p.seed, &p.at].into_iter().for_each(f),
        ExprNode::NameMatches(nm) => each_in_handle(&nm.of, f),
        ExprNode::Table(t) => {
            t.exprs().into_iter().for_each(&mut *f);
            t.arms().for_each(|v| each_in_exprlike(v, f));
        }
    }
}

pub fn each_in_exprlike<'a>(v: &'a ExprLike, f: &mut dyn FnMut(&'a Expr)) {
    match v {
        ExprLike::Expr(e) => f(e),
        ExprLike::Dist(d) => each_in_dist(d, f),
        ExprLike::Handle(h) => each_in_handle(h, f),
    }
}

fn each_in_distref<'a>(d: &'a DistRef, f: &mut dyn FnMut(&'a Expr)) {
    match d {
        DistRef::Dist(d) => each_in_dist(d, f),
        DistRef::Expr(e) => f(e),
    }
}

fn each_in_dist<'a>(d: &'a Dist, f: &mut dyn FnMut(&'a Expr)) {
    match d {
        Dist::Const(e) => f(e),
        Dist::Uniform { lo, hi } => {
            f(lo);
            f(hi)
        }
        Dist::Normal { mean, sd, min, max } => [Some(mean), Some(sd), min.as_ref(), max.as_ref()].into_iter().flatten().for_each(|e| f(e)),
        Dist::Lognormal { median, min, max, .. } => [Some(median), min.as_ref(), max.as_ref()].into_iter().flatten().for_each(|e| f(e)),
        Dist::Uniform64 {} | Dist::Empirical { .. } | Dist::Zipf { .. } | Dist::Hotset { .. } => {}
        Dist::Mixture(arms) => arms.iter().filter_map(|a| a.dist.as_ref()).for_each(|d| each_in_distref(d, f)),
    }
}

pub fn each_in_handle<'a>(h: &'a Handle, f: &mut dyn FnMut(&'a Expr)) {
    match h {
        Handle::Ref(_) | Handle::Consume(_) | Handle::Inventory(_) => {}
        Handle::File(fh) => {
            fh.id.iter().chain(fh.chunk.iter()).for_each(&mut *f);
            if let Some(of) = &fh.of {
                each_in_handle(of, f);
            }
        }
        Handle::Dir { id, .. } => f(id),
        Handle::Object { fields, .. } => fields.values().for_each(f),
        Handle::Pick(p) => p.dist.iter().for_each(|d| each_in_distref(d, f)),
        Handle::Unit(u) => {
            each_in_handle(&u.of, f);
            u.index.iter().for_each(f);
        }
        Handle::Column(c) => {
            each_in_handle(&c.of, f);
            f(&c.index)
        }
    }
}

/// Whether any node of `e`, itself included, is one `p` holds of (brief item 94).
pub fn any_expr_node(e: &Expr, p: &dyn Fn(&ExprNode) -> bool) -> bool {
    if let Expr::Node(n) = e {
        if p(n) {
            return true;
        }
    }
    let mut found = false;
    each_child(e, &mut |c| found = found || any_expr_node(c, p));
    found
}

/// Whether a content's word reads a `field` (contract 0.42): V48 allows only arithmetic over
/// `word`, `actor`, parameters, literals, and fields, so the walk follows arithmetic alone.
pub fn reads_field(e: &Expr) -> bool {
    match e {
        Expr::Lit(_) => false,
        Expr::Node(n) => match n.as_ref() {
            ExprNode::Field(_) => true,
            ExprNode::Neg(x) => reads_field(x),
            ExprNode::Add(x) | ExprNode::Sub(x) | ExprNode::Mul(x) | ExprNode::Div(x) | ExprNode::Mod(x) | ExprNode::CeilDiv(x) | ExprNode::Min(x)
            | ExprNode::Max(x) => x.iter().any(reads_field),
            _ => false,
        },
    }
}

/// What of contract 0.41 a document's actors use that is no statement of its own (`Ast::uses_041`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Uses041 {
    pub clock: bool,
    pub word: bool,
    pub hosts: bool,
}

/// Who calls out at a `hook` (contract 0.41).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HookScope {
    /// Each instance, where it stands.
    Instance,
    /// Once a host, every instance of the host waiting for it.
    Host,
    /// Once for the run, on rank 0, every instance waiting for it.
    Run,
}

/// How an `emit`'s values become one (contract 0.41).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Reduce {
    Min,
    Max,
    Sum,
    Hist,
}

/// A namespace's declared content (contract 0.41, rule V48): word `i` of an instance's buffer
/// is `word` at `word` = i.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Content {
    pub word: Expr,
}

/// A timeline's window (contract 0.37, rule V41), each in nanoseconds of the demand clock: its
/// lanes start at `-history` (0 when absent), and a measured group is judged when its demand-clock
/// start lies in `[warmup, warmup + measured]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    #[serde(default)]
    pub history: Option<Expr>,
    pub warmup: Expr,
    pub measured: Expr,
}

/// `now` and `victim` take no argument: `{"now": {}}`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NowArg {}

/// What a tier's `order` may read of an entry (contract 0.18): `stored`, `touched`, and `freed`
/// are the tier's event counts when the entry was stored, last looked up, and last released
/// (`stored` until it is first released); `hits` the lookups that found it; `pos` its index in
/// the sequence of the lookup that last found or stored it; `size` its size in the tier's unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CachedAttr {
    Stored,
    Touched,
    Freed,
    Hits,
    Pos,
    Size,
}

impl CachedAttr {
    pub fn name(self) -> &'static str {
        match self {
            CachedAttr::Stored => "stored",
            CachedAttr::Touched => "touched",
            CachedAttr::Freed => "freed",
            CachedAttr::Hits => "hits",
            CachedAttr::Pos => "pos",
            CachedAttr::Size => "size",
        }
    }
}

/// What `published` names: a timeline (its group 0), or a timeline and a group (contract 0.17).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PublishedArg {
    Timeline(String),
    Group(PublishedGroup),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedGroup {
    pub timeline: String,
    pub group: Expr,
}

impl PublishedArg {
    pub fn timeline(&self) -> &str {
        match self {
            PublishedArg::Timeline(t) => t,
            PublishedArg::Group(g) => &g.timeline,
        }
    }

    pub fn group(&self) -> Option<&Expr> {
        match self {
            PublishedArg::Timeline(_) => None,
            PublishedArg::Group(g) => Some(&g.group),
        }
    }
}

/// `fresh`: new blocks at a position. `site` is the hash of the node's JSON pointer, as a
/// draw's.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub struct Fresh {
    pub n: Expr,
    #[serde(skip)]
    pub site: Site,
}

impl Clone for Fresh {
    fn clone(&self) -> Self {
        Fresh { n: self.n.clone(), site: self.site.clone() }
    }
}

/// A positional draw. `site` is the hash of the node's JSON pointer, filled after loading.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub struct Draw {
    pub dist: DistRef,
    #[serde(skip)]
    pub site: Site,
}

/// A site hash slot: written once by `sites::annotate`, read on every draw.
#[derive(Debug, Default)]
pub struct Site(AtomicU64);

impl Site {
    pub fn set(&self, v: u64) {
        self.0.store(v, Ordering::Relaxed);
    }
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

impl Clone for Site {
    fn clone(&self) -> Self {
        Site(AtomicU64::new(self.get()))
    }
}

impl Clone for Draw {
    fn clone(&self) -> Self {
        Draw { dist: self.dist.clone(), site: self.site.clone() }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CondExpr {
    #[serde(rename = "if")]
    pub test: Expr,
    pub then: ExprLike,
    #[serde(rename = "else")]
    pub otherwise: ExprLike,
}

/// Where an expression, a distribution, or a handle may appear (`let` values, `cond` arms).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ExprLike {
    Expr(Expr),
    Dist(Dist),
    Handle(Handle),
}

// ---------------------------------------------------------------- handles

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub enum Handle {
    Ref(String),
    File(FileHandle),
    Dir { dataset: String, id: Expr },
    Object { namespace: String, fields: BTreeMap<String, Expr> },
    Consume(String),
    /// The inventory of a dataset (contract 0.9): the one file `datasets.<name>.inventory`
    /// names in the dataset's root.
    Inventory(String),
    Pick(Pick),
    /// A container unit (row group, record batch, chunk) of a file: `index` of the file
    /// `of` holds or is; without `index`, the unit holding the sample `of`.
    Unit(UnitHandle),
    /// Column chunk `index` of a unit.
    Column(ColumnHandle),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitHandle {
    pub of: Box<Handle>,
    #[serde(default)]
    pub index: Option<Expr>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnHandle {
    pub of: Box<Handle>,
    pub index: Expr,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileHandle {
    #[serde(default, deserialize_with = "present")]
    pub dataset: Option<String>,
    #[serde(default)]
    pub id: Option<Expr>,
    #[serde(default, deserialize_with = "present")]
    pub of: Option<Box<Handle>>,
    #[serde(default)]
    pub chunk: Option<Expr>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pick {
    pub dataset: String,
    #[serde(default)]
    pub dist: Option<DistRef>,
    #[serde(skip)]
    pub site: Site,
}

// ---------------------------------------------------------------- datasets, namespaces, actors

/// How the application finds the dataset's items (contract 0.8, `DESIGN_REVIEW.md` §3.72):
/// consumed from the positional shuffle, over samples (`map`, PyTorch's map-style) or files
/// (`stream`, iterable-style), or looked up by id (`indexed`: the items are not anonymous).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Access {
    Map,
    Stream,
    Indexed,
}

impl Access {
    pub fn consumed(self) -> bool {
        matches!(self, Access::Map | Access::Stream)
    }
}

/// How a unit of storage, a file or an object, holds the dataset's items (contract 0.8,
/// `DESIGN_REVIEW.md` §3.72): one item (`whole`), part of one (`chunked`, `chunk` bytes a
/// unit), several variably sized ones (`compound`, `samples_per_file` a unit, framed by
/// `format`), or fixed-size slots (`array`, `slot` bytes each).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    Whole,
    Chunked,
    Compound,
    Array,
}

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Layout::Whole => "whole",
            Layout::Chunked => "chunked",
            Layout::Compound => "compound",
            Layout::Array => "array",
        }
    }
}

/// A dataset: one shape for every layout (contract 0.8; `files` and `regions` before). The
/// fields a layout takes are rule V20 (`validate.rs`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub pattern: String,
    pub layout: Layout,
    pub access: Access,
    pub count: Expr,
    pub size: DistRef,
    pub seed: u64,
    #[serde(default, deserialize_with = "present")]
    pub samples_per_file: Option<Expr>,
    #[serde(default, deserialize_with = "present")]
    pub chunk: Option<Expr>,
    #[serde(default, deserialize_with = "present")]
    pub slot: Option<Expr>,
    #[serde(default, deserialize_with = "present")]
    pub format: Option<Format>,
    /// A file list of the dataset, read in place of a walk (contract 0.9, `DESIGN_REVIEW.md`
    /// §3.73; rule V22).
    #[serde(default, deserialize_with = "present")]
    pub inventory: Option<Inventory>,
    /// Where the dataset or namespace lives: a file system (`posix`, absent) or an object
    /// store (`s3`) (`DESIGN_REVIEW.md` §3.65, contract 0.6). Not part of its identity.
    #[serde(default, deserialize_with = "present")]
    pub protocol: Option<Protocol>,
    #[serde(default, deserialize_with = "present")]
    pub doc: Option<String>,
}

/// `name`, a file directly in the dataset's root, holding `entry` bytes per item of `count`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    pub name: String,
    pub entry: Expr,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Format {
    pub class: String,
    #[serde(default, deserialize_with = "present")]
    pub reader: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub version: Option<String>,
    #[serde(default, deserialize_with = "present")]
    pub framing: Option<FramingSpec>,
}

/// The container framing a format class declares (`schema/README.md` §2, v0.2; `layout` until
/// v0.8): how a file's bytes are framed around its samples. Every field is an expression over
/// parameters; absent means 0 (alignments: 1). The resolved form and the formulas are
/// `eval::Framing`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FramingSpec {
    /// Samples per unit (default: `samples_per_file`, one unit per file).
    #[serde(default)]
    pub unit: Option<Expr>,
    #[serde(default)]
    pub file_header: Option<Expr>,
    #[serde(default)]
    pub file_header_per_sample: Option<Expr>,
    #[serde(default)]
    pub file_header_per_unit: Option<Expr>,
    #[serde(default)]
    pub file_footer: Option<Expr>,
    #[serde(default)]
    pub file_footer_per_sample: Option<Expr>,
    #[serde(default)]
    pub file_footer_per_unit: Option<Expr>,
    #[serde(default)]
    pub file_align: Option<Expr>,
    #[serde(default)]
    pub unit_header: Option<Expr>,
    #[serde(default)]
    pub unit_header_per_sample: Option<Expr>,
    #[serde(default)]
    pub unit_footer: Option<Expr>,
    #[serde(default)]
    pub unit_footer_per_sample: Option<Expr>,
    #[serde(default)]
    pub unit_align: Option<Expr>,
    /// The column chunks of a unit (default: one column carrying every sample whole).
    #[serde(default, deserialize_with = "present")]
    pub columns: Option<Vec<ColumnSpec>>,
    /// Class-specific writer settings: opaque to the runner, part of the resolved definition.
    #[serde(default, deserialize_with = "present")]
    pub writer: Option<serde_json::Map<String, serde_json::Value>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnSpec {
    #[serde(default)]
    pub header: Option<Expr>,
    /// Bytes per row that do not come from the sample (an int64 label, an offset entry).
    #[serde(default)]
    pub fixed: Option<Expr>,
    /// Share of each sample's bytes this column carries; the last column with a positive
    /// weight takes the remainder. Weights sum to 1.
    #[serde(default)]
    pub weight: f64,
    #[serde(default)]
    pub row_header: Option<Expr>,
    #[serde(default)]
    pub row_footer: Option<Expr>,
    #[serde(default)]
    pub row_align: Option<Expr>,
    #[serde(default)]
    pub align: Option<Expr>,
}

/// The protocol a dataset or namespace is reached through (contract 0.6; `object` became
/// `s3` in 0.7, the dialects being protocols of their own).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Protocol {
    #[default]
    Posix,
    S3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FieldType {
    Int,
    Str,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum NsSize {
    AsWritten(AsWrittenTag),
    Expr(Expr),
}

#[derive(Debug, Deserialize)]
pub enum AsWrittenTag {
    #[serde(rename = "as_written")]
    AsWritten,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Namespace {
    pub pattern: String,
    pub fields: BTreeMap<String, FieldType>,
    pub size: NsSize,
    pub seed: u64,
    /// Written by a previous run; this abstract only reads it (V14).
    #[serde(default, deserialize_with = "present")]
    pub input: Option<bool>,
    /// The names read are positional draws of the writing run: this run must have the
    /// writer's seed, instance count, and common parameters (V15, v0.4).
    #[serde(default, deserialize_with = "present")]
    pub same_run: Option<bool>,
    /// Made before the run by `aeiou datagen` from the history the plan walks before time zero,
    /// and changed in place by the run (contract 0.38, V42, brief item 59).
    #[serde(default, deserialize_with = "present")]
    pub state: Option<bool>,
    /// The bytes every write to it carries in place of the positional payload (contract 0.41,
    /// rule V48).
    #[serde(default, deserialize_with = "present")]
    pub content: Option<Content>,
    /// Where the dataset or namespace lives: a file system (`posix`, absent) or an object
    /// store (`object`) (`DESIGN_REVIEW.md` §3.65, contract 0.6). Not part of its identity.
    #[serde(default, deserialize_with = "present")]
    pub protocol: Option<Protocol>,
    #[serde(default, deserialize_with = "present")]
    pub doc: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actor {
    #[serde(default)]
    pub count: Option<Expr>,
    pub body: Body,
    #[serde(default, deserialize_with = "present")]
    pub doc: Option<String>,
}

pub type Body = Vec<Node>;

// ---------------------------------------------------------------- statements

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
pub enum OpenFlag {
    RDONLY, WRONLY, RDWR, CREAT, TRUNC, EXCL, APPEND, CLOEXEC, DIRECTORY, DIRECT, SYNC, DSYNC, NOATIME, NOFOLLOW,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Whence {
    SET, CUR, END,
}

impl Whence {
    /// Back from an op's `aux` (`*whence as u64`).
    pub fn from_code(code: u64) -> Whence {
        match code {
            0 => Whence::SET,
            1 => Whence::CUR,
            2 => Whence::END,
            _ => panic!("whence code {code}: the VM makes these from the variants"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum IoctlRequest {
    TCGETS, FIONREAD, BLKGETSIZE64,
}

impl IoctlRequest {
    pub fn from_code(code: u64) -> IoctlRequest {
        match code {
            0 => IoctlRequest::TCGETS,
            1 => IoctlRequest::FIONREAD,
            2 => IoctlRequest::BLKGETSIZE64,
            _ => panic!("ioctl request code {code}: the VM makes these from the variants"),
        }
    }
}

/// `posix_fadvise(2)` advice, numbered as Linux numbers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Advice {
    NORMAL = 0,
    RANDOM = 1,
    SEQUENTIAL = 2,
    WILLNEED = 3,
    DONTNEED = 4,
    NOREUSE = 5,
}

impl Advice {
    pub fn from_code(code: u64) -> Advice {
        match code {
            1 => Advice::RANDOM,
            2 => Advice::SEQUENTIAL,
            3 => Advice::WILLNEED,
            4 => Advice::DONTNEED,
            0 => Advice::NORMAL,
            5 => Advice::NOREUSE,
            _ => panic!("advice code {code}: the VM makes these from the variants"),
        }
    }
}

/// A `fallocate(2)` mode flag, with Linux's bit (contract 0.14, `DESIGN_REVIEW.md` §3.92): no
/// flag allocates and extends the file; `KEEP_SIZE` allocates past its end without extending it;
/// `PUNCH_HOLE` (with `KEEP_SIZE`) frees the range; `ZERO_RANGE` zeroes it; `COLLAPSE_RANGE` and
/// `INSERT_RANGE` remove or insert it, moving what follows; `UNSHARE_RANGE` unshares shared
/// extents; `WRITE_ZEROES` writes zeroes the device stores as such.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[allow(non_camel_case_types)]
pub enum FallocFlag {
    KEEP_SIZE,
    PUNCH_HOLE,
    COLLAPSE_RANGE,
    ZERO_RANGE,
    INSERT_RANGE,
    UNSHARE_RANGE,
    WRITE_ZEROES,
}

impl FallocFlag {
    pub const ALL: [FallocFlag; 7] = [FallocFlag::KEEP_SIZE, FallocFlag::PUNCH_HOLE, FallocFlag::COLLAPSE_RANGE, FallocFlag::ZERO_RANGE, FallocFlag::INSERT_RANGE, FallocFlag::UNSHARE_RANGE, FallocFlag::WRITE_ZEROES];

    /// The flag's bit in the `mode` argument (`linux/falloc.h`).
    pub fn bit(self) -> u64 {
        match self {
            FallocFlag::KEEP_SIZE => 0x01,
            FallocFlag::PUNCH_HOLE => 0x02,
            FallocFlag::COLLAPSE_RANGE => 0x08,
            FallocFlag::ZERO_RANGE => 0x10,
            FallocFlag::INSERT_RANGE => 0x20,
            FallocFlag::UNSHARE_RANGE => 0x40,
            FallocFlag::WRITE_ZEROES => 0x80,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FallocFlag::KEEP_SIZE => "KEEP_SIZE",
            FallocFlag::PUNCH_HOLE => "PUNCH_HOLE",
            FallocFlag::COLLAPSE_RANGE => "COLLAPSE_RANGE",
            FallocFlag::ZERO_RANGE => "ZERO_RANGE",
            FallocFlag::INSERT_RANGE => "INSERT_RANGE",
            FallocFlag::UNSHARE_RANGE => "UNSHARE_RANGE",
            FallocFlag::WRITE_ZEROES => "WRITE_ZEROES",
        }
    }

    pub fn from_name(name: &str) -> Option<FallocFlag> {
        FallocFlag::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The `mode` argument of a set of flags.
    pub fn mode(flags: &[FallocFlag]) -> u64 {
        flags.iter().fold(0, |m, f| m | f.bit())
    }

    /// The flags of a `mode` argument, in their order; `None` when it has a bit no flag is.
    pub fn of_mode(mode: u64) -> Option<Vec<FallocFlag>> {
        let flags: Vec<FallocFlag> = FallocFlag::ALL.into_iter().filter(|f| mode & f.bit() != 0).collect();
        (FallocFlag::mode(&flags) == mode).then_some(flags)
    }

    /// Why a set of flags is not a mode `fallocate(2)` takes, as `vfs_fallocate` refuses it
    /// (`EOPNOTSUPP` or `EINVAL`): at most one operation, `PUNCH_HOLE` with `KEEP_SIZE`, and
    /// no `KEEP_SIZE` with an operation that changes the size by itself.
    pub fn refused(flags: &[FallocFlag]) -> Option<String> {
        use FallocFlag::*;
        let ops: Vec<FallocFlag> = flags.iter().copied().filter(|f| *f != KEEP_SIZE).collect();
        let keep = flags.contains(&KEEP_SIZE);
        if ops.len() > 1 {
            return Some(format!("{} and {} together: a mode is at most one operation", ops[0].name(), ops[1].name()));
        }
        match ops.first() {
            Some(PUNCH_HOLE) if !keep => Some("PUNCH_HOLE without KEEP_SIZE: a hole is punched only with KEEP_SIZE".into()),
            Some(f @ (COLLAPSE_RANGE | INSERT_RANGE | WRITE_ZEROES)) if keep => Some(format!("{} with KEEP_SIZE: it takes no other flag", f.name())),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Repeat {
    UntilEof(UntilEofTag),
    Count(Expr),
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub enum UntilEofTag {
    #[serde(rename = "until_eof")]
    UntilEof,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub enum UntilEndTag {
    #[serde(rename = "until_end")]
    UntilEnd,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum BarrierScope {
    Named(String),
}

pub type Expect = Option<Vec<String>>;

/// What an `answer` matches its op's answer against (contract 0.34): the errors named, each one
/// the op expects.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerMatch {
    pub errno: Vec<String>,
}

/// An `access`'s mode (contract 0.42): `F_OK` asks whether the path exists, the others for a
/// permission; `F_OK` stands alone (V50).
#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    #[serde(rename = "F_OK")]
    Exists,
    #[serde(rename = "R_OK")]
    Read,
    #[serde(rename = "W_OK")]
    Write,
    #[serde(rename = "X_OK")]
    Exec,
}

impl AccessMode {
    pub fn name(self) -> &'static str {
        match self {
            AccessMode::Exists => "F_OK",
            AccessMode::Read => "R_OK",
            AccessMode::Write => "W_OK",
            AccessMode::Exec => "X_OK",
        }
    }

    /// The names of `bits`, as a document spells them: `F_OK` for none.
    pub fn names(bits: i32) -> Vec<&'static str> {
        let v: Vec<&str> = [(libc::R_OK, "R_OK"), (libc::W_OK, "W_OK"), (libc::X_OK, "X_OK")].iter().filter(|(b, _)| bits & b != 0).map(|(_, n)| *n).collect();
        if v.is_empty() { vec!["F_OK"] } else { v }
    }

    /// The bits `access(2)` takes.
    pub fn bits(modes: &[AccessMode]) -> i32 {
        modes.iter().fold(0, |b, m| b | match m {
            AccessMode::Exists => libc::F_OK,
            AccessMode::Read => libc::R_OK,
            AccessMode::Write => libc::W_OK,
            AccessMode::Exec => libc::X_OK,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileOp {
    pub file: Handle,
    #[serde(default, deserialize_with = "present")]
    pub expect: Expect,
}

/// The keys a `probe`, `touch`, or `store` acts on (contract 0.23, rule V33): `key` evaluated
/// with `index` bound to `from`, `from + 1`, ..., `count` of them, as an `array`'s value is.
/// The cache knows a key as an integer and nothing of where it came from; `chunk_key` is one
/// expression that gives one. `from` is 0 when not given.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keys {
    pub index: String,
    #[serde(default)]
    pub from: Option<Expr>,
    pub count: Expr,
    pub key: Expr,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub enum Node {
    Let { name: String, value: ExprLike },
    Loop { index: String, #[serde(default)] from: Option<Expr>, to: Expr, #[serde(default)] step: Option<Expr>, body: Body },
    /// Its index takes `from + step × k` for k in `0..width` (`from` and `step` contract 0.31;
    /// 0 and 1 when absent).
    Parallel { index: String, width: Expr, #[serde(default)] from: Option<Expr>, #[serde(default)] step: Option<Expr>, #[serde(default, deserialize_with = "present")] join: Option<bool>, body: Body },
    Channel { name: String, capacity: Expr, #[serde(default, deserialize_with = "present")] ordered: Option<bool> },
    Put { channel: String, seq: Expr },
    Take { channel: String },
    Loader { name: String, index: String, workers: Expr, prefetch: Expr, batches: Expr, #[serde(default, deserialize_with = "present")] ordered: Option<bool>, body: Body },
    Barrier { scope: String },
    /// Emulated compute: `ns` its demand part, on the lane's demand clock as on its planned one;
    /// `recompute` (contract 0.37, rule V41; in a timeline alone) a part that may read what the
    /// run found, on the planned clock alone.
    Compute { ns: Expr, #[serde(default)] recompute: Option<Expr> },
    Cond { #[serde(rename = "if")] test: Expr, then: Body, #[serde(default, deserialize_with = "present", rename = "else")] otherwise: Option<Body> },
    Phase { name: Expr, body: Body },
    /// Statements that are one in their parent (contract 0.35, rule V40): the draws in it keyed
    /// by `name` and their path within it, wherever it stands; transparent to scope. Spliced
    /// into its parent by `parse` once the sites are annotated. With `measure` (contract 0.36,
    /// in place of 0.20's `span`), a measured part of a lane as well: the run reports its D
    /// under `measure`, which several groups may share; `parse` makes it a `Span` with its
    /// body spliced, and `staging` is a measured group's alone.
    /// `key` and `close` (contract 0.39, rule V43; a measured group in a timeline, together):
    /// the instances of its `measure` on a lane with one `key` are one, from the first's launch
    /// to the end of the one whose `close` holds, judged by the first's start; both evaluated
    /// where the group begins.
    Group {
        name: String,
        #[serde(default, deserialize_with = "present")]
        measure: Option<String>,
        #[serde(default, deserialize_with = "present")]
        staging: Option<String>,
        #[serde(default)]
        key: Option<Expr>,
        #[serde(default)]
        close: Option<Expr>,
        body: Body,
    },
    /// Adds `n` to the run's counter `name` (contract 0.39, rule V44; in a timeline alone): a
    /// count of what the run did, from time zero on and apart in the judged window, never demand
    /// and in neither fingerprint.
    Count { name: String, n: Expr },
    /// A callout at this point by name (contract 0.41, rule V47): `sync`, `drop_caches`; each
    /// name's generic meaning the runner's, a command the person running may bind in its place
    /// (`aeiou run --hook NAME=COMMAND`). Issues no op of the abstract; in neither fingerprint.
    Hook { name: String, scope: HookScope },
    /// Reports `value` under `result.emit.NAME`, reduced over every instance on every host
    /// (contract 0.41, rule V46). `instant`: its clock readings net to one (`parse` sets it), so
    /// the run puts it on rank 0's clock.
    Emit { name: String, value: Expr, reduce: Reduce, #[serde(skip)] instant: bool, #[serde(skip)] timed: bool },
    Trace { file: String, sha256: String },
    /// Lanes planned together, taken in planned order (contract 0.15, rule V30).
    Timeline {
        name: String,
        #[serde(default)]
        caches: Vec<CacheDecl>,
        #[serde(default)]
        resources: Vec<ResourceDecl>,
        /// Its store workers (contract 0.20, rule V36).
        #[serde(default)]
        workers: Vec<WorkersDecl>,
        /// Whose order its lanes are stepped in (contract 0.30): the plan's, or the run's.
        #[serde(default)]
        order: TlOrder,
        /// What its lanes' draws are keyed by (contract 0.31): the actor instance, as everywhere,
        /// or, `lanes`, the seed, the site, and the loop indices alone.
        #[serde(default)]
        keyed: TlKeyed,
        /// The judged window and the history before it (contract 0.37, rule V41).
        #[serde(default, deserialize_with = "present")]
        window: Option<Window>,
        body: Body,
    },
    /// `body` run on a worker lane of `workers` at this lane's planned instant: lane (submission
    /// ordinal mod `lanes`), its ops this lane's ops as written (contract 0.20, rule V36).
    /// With `join` (contract 0.26), in a `span` of a timeline: the span, and its lane, wait
    /// for the body to complete.
    Submit {
        workers: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        join: bool,
        body: Body,
    },
    /// A measured part of a lane: the run measures its D, a request's own storage wait, from its
    /// launch to its last op's completion (contract 0.20, rule V36). Nothing in the plan. Its
    /// reads draw on the staging of the timeline's workers `staging` while in flight, loads into
    /// the pool the pending stores hold (contract 0.21). Never in a document since contract
    /// 0.36: a measured `group` becomes one when `parse` splices the groups, named by its
    /// `measure`.
    #[serde(skip_deserializing)]
    Span {
        name: String,
        #[serde(default, deserialize_with = "present")]
        staging: Option<String>,
        /// A keyed measured group's `key` and `close` (contract 0.39).
        #[serde(default)]
        key: Option<Expr>,
        #[serde(default)]
        close: Option<Expr>,
        body: Body,
    },
    /// An entry of the named timeline: these values at this lane's planned time (rule V30).
    /// In `group` (contract 0.17; 0 when none is given).
    Publish { timeline: String, #[serde(default)] group: Option<Expr>, values: std::collections::BTreeMap<String, Expr> },
    /// What this lane asks at this point, by name (contract 0.30, rule V37): integers hashed
    /// with the actor and the loop indices into the walk's demand fingerprint, which no run
    /// changes. Issues nothing and changes nothing.
    Demand { values: std::collections::BTreeMap<String, Expr> },
    /// `count` values computed once, each with `index` bound as a loop's (rule V32).
    Array { name: String, count: Expr, index: String, value: Expr },
    /// `n` units of a resource of the enclosing timeline, held by this lane under `hold` until a
    /// `release`; the lane waits while they are not free (contract 0.18, rule V34).
    /// Member `index` of a resource declared `count` times (contract 0.31; 0 when absent).
    Acquire { resource: String, #[serde(default)] index: Option<Expr>, n: Expr, hold: String },
    /// What this lane holds under `hold`, given back (contract 0.18, rule V34).
    Release { hold: String },
    /// The indices of `keys` whose keys a cache of the enclosing timeline holds, every one,
    /// ascending, bound to `bind` as an array; nothing changed (contract 0.28, rule V33; a
    /// cache one layer, with no tier, since 0.29).
    Holds { cache: String, #[serde(default)] index: Option<Expr>, keys: Keys, bind: String },
    /// `body` run once a key, `index` bound to `from`, `from + 1`, ..., `count` of them, each a
    /// body submitted with `join` to the timeline's `workers`; the keys whose every answering op
    /// (one declaring `expect`) succeeded bound to `bind`, ascending, once every body has ended.
    /// A failed `open` skips the ops on its handle. A walk nobody feeds answers a key present
    /// when `plan`, an array a `holds`, a `set`, or an `answered` bound, holds it (contract
    /// 0.34, rule V39; brief item 84's stage 2, D3).
    Answered {
        index: String,
        #[serde(default)]
        from: Option<Expr>,
        count: Expr,
        workers: String,
        #[serde(default, deserialize_with = "present")]
        plan: Option<String>,
        bind: String,
        body: Body,
    },
    /// `op`, one op that declares `expect`, issued; then `then` walked when its answer is one
    /// `match` names, `else` otherwise. A walk nobody feeds takes `plan`, a truth, as whether it
    /// matches (contract 0.34, rule V39; brief item 84's stage 2, the note "an op that branches
    /// on its answer").
    /// In an `on_evict` body of a cache with timed eviction: the victim stays in the cache in
    /// its place, to be taken again at a later tick (contract 0.34, rule V39; brief item 84's
    /// stage 2, D4: LMCache 0.5.5 keeps a chunk whose unlink found the file gone).
    Keep {},
    Answer {
        op: Box<Node>,
        #[serde(rename = "match")]
        on: AnswerMatch,
        plan: Expr,
        #[serde(default)]
        then: Body,
        #[serde(default, rename = "else")]
        otherwise: Body,
    },
    /// Arrays a `holds` or a `set` bound, combined: `union`, `intersect`, or `minus` (the first
    /// less all the rest), bound to `bind`, ascending (contract 0.28, rule V33).
    Set { bind: String, op: String, of: Vec<String> },
    /// Those of `keys` a cache holds, touched, as one event (contract 0.19; keys 0.23; rule V33).
    Touch { cache: String, #[serde(default)] index: Option<Expr>, keys: Keys },
    /// Those of `keys` a cache lacks, stored, as one event; those it holds left (`present:
    /// keep`) or touched (`touch`, contract 0.23). With `hold` (contract 0.23, rule V34; only
    /// with `present: touch`), what it touched and stored is this lane's until a `release`. With
    /// `found`, the leading run of the keys held before it changed anything; with `taken`, an
    /// array of the indices it stored (contract 0.19; keys 0.23; rule V33).
    Store {
        cache: String,
        /// Member `index` of a cache declared `count` times (contract 0.31; 0 when absent).
        #[serde(default)]
        index: Option<Expr>,
        keys: Keys,
        #[serde(default)]
        size: Option<Expr>,
        #[serde(default)]
        present: Present,
        #[serde(default, deserialize_with = "present")]
        hold: Option<String>,
        #[serde(default, deserialize_with = "present")]
        found: Option<String>,
        #[serde(default, deserialize_with = "present")]
        taken: Option<String>,
    },

    Open { file: Handle, flags: Vec<OpenFlag>, #[serde(default, deserialize_with = "present")] mode: Option<u32>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Close(FileOp),
    Read { file: Handle, len: Expr, #[serde(default)] offset: Option<Expr>, #[serde(default)] repeat: Option<Repeat>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Write { file: Handle, len: Expr, #[serde(default)] offset: Option<Expr>, #[serde(default)] repeat: Option<Expr>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Lseek { file: Handle, offset: Expr, whence: Whence },
    Ioctl { file: Handle, request: IoctlRequest, #[serde(default, deserialize_with = "present")] expect: Expect },
    Fadvise { file: Handle, advice: Advice, #[serde(default)] offset: Option<Expr>, #[serde(default)] len: Option<Expr>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Fstat(FileOp),
    Stat(FileOp),
    /// `access(2)` of the handle's path (contract 0.42, G10): `mode` `F_OK` alone, or some of
    /// `R_OK`, `W_OK`, `X_OK`.
    Access { file: Handle, mode: Vec<AccessMode>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Fsync(FileOp),
    Fdatasync(FileOp),
    Unlink(FileOp),
    Truncate { file: Handle, len: Expr, #[serde(default, deserialize_with = "present")] expect: Expect },
    Ftruncate { file: Handle, len: Expr, #[serde(default, deserialize_with = "present")] expect: Expect },
    Fallocate { file: Handle, #[serde(default)] offset: Option<Expr>, len: Expr, #[serde(default)] mode: Vec<FallocFlag>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Mkdir { dir: Handle, #[serde(default, deserialize_with = "present")] mode: Option<u32>, #[serde(default, deserialize_with = "present")] expect: Expect },
    Rmdir { dir: Handle, #[serde(default, deserialize_with = "present")] expect: Expect },
    Rename { from: Handle, to: Handle, #[serde(default, deserialize_with = "present")] expect: Expect },
    Readdir { dir: Handle, repeat: UntilEndTag, #[serde(default, deserialize_with = "present")] expect: Expect },
}

impl Node {
    /// The JSON key of this statement, as the schema names it.
    pub fn kind(&self) -> &'static str {
        match self {
            Node::Let { .. } => "let",
            Node::Loop { .. } => "loop",
            Node::Parallel { .. } => "parallel",
            Node::Channel { .. } => "channel",
            Node::Put { .. } => "put",
            Node::Take { .. } => "take",
            Node::Loader { .. } => "loader",
            Node::Barrier { .. } => "barrier",
            Node::Compute { .. } => "compute",
            Node::Cond { .. } => "cond",
            Node::Phase { .. } => "phase",
            Node::Group { .. } => "group",
            Node::Trace { .. } => "trace",
            Node::Timeline { .. } => "timeline",
            Node::Submit { .. } => "submit",
            Node::Answered { .. } => "answered",
            Node::Answer { .. } => "answer",
            Node::Keep { .. } => "keep",
            Node::Span { .. } => "group",
            Node::Publish { .. } => "publish",
            Node::Demand { .. } => "demand",
            Node::Count { .. } => "count",
            Node::Hook { .. } => "hook",
            Node::Emit { .. } => "emit",
            Node::Array { .. } => "array",
            Node::Acquire { .. } => "acquire",
            Node::Release { .. } => "release",
            Node::Holds { .. } => "holds",
            Node::Set { .. } => "set",
            Node::Touch { .. } => "touch",
            Node::Store { .. } => "store",
            Node::Open { .. } => "open",
            Node::Close(_) => "close",
            Node::Read { .. } => "read",
            Node::Write { .. } => "write",
            Node::Lseek { .. } => "lseek",
            Node::Ioctl { .. } => "ioctl",
            Node::Fadvise { .. } => "fadvise",
            Node::Fstat(_) => "fstat",
            Node::Stat(_) => "stat",
            Node::Access { .. } => "access",
            Node::Fsync(_) => "fsync",
            Node::Fdatasync(_) => "fdatasync",
            Node::Unlink(_) => "unlink",
            Node::Truncate { .. } => "truncate",
            Node::Ftruncate { .. } => "ftruncate",
            Node::Fallocate { .. } => "fallocate",
            Node::Mkdir { .. } => "mkdir",
            Node::Rmdir { .. } => "rmdir",
            Node::Rename { .. } => "rename",
            Node::Readdir { .. } => "readdir",
        }
    }

    pub fn is_control(&self) -> bool {
        matches!(
            self,
            Node::Let { .. } | Node::Loop { .. } | Node::Parallel { .. } | Node::Channel { .. } | Node::Put { .. }
                | Node::Take { .. } | Node::Loader { .. } | Node::Barrier { .. } | Node::Compute { .. }
                | Node::Cond { .. } | Node::Phase { .. } | Node::Group { .. } | Node::Trace { .. }
                | Node::Timeline { .. } | Node::Publish { .. } | Node::Demand { .. } | Node::Count { .. } | Node::Array { .. }
                | Node::Hook { .. } | Node::Emit { .. }
                | Node::Acquire { .. } | Node::Release { .. } | Node::Holds { .. } | Node::Set { .. } | Node::Touch { .. } | Node::Store { .. }
                | Node::Submit { .. } | Node::Answered { .. } | Node::Answer { .. } | Node::Keep { .. } | Node::Span { .. }
        )
    }

    /// The errors an op declares it may answer (`expect`); `None` for a statement that is no op
    /// or declares none.
    pub fn expect(&self) -> Option<&[String]> {
        match self {
            Node::Open { expect, .. } | Node::Read { expect, .. } | Node::Write { expect, .. } | Node::Ioctl { expect, .. } | Node::Fadvise { expect, .. }
            | Node::Truncate { expect, .. } | Node::Ftruncate { expect, .. } | Node::Fallocate { expect, .. } | Node::Mkdir { expect, .. }
            | Node::Rmdir { expect, .. } | Node::Rename { expect, .. } | Node::Readdir { expect, .. } | Node::Access { expect, .. } => expect.as_deref(),
            Node::Close(f) | Node::Fstat(f) | Node::Stat(f) | Node::Fsync(f) | Node::Fdatasync(f) | Node::Unlink(f) => f.expect.as_deref(),
            _ => None,
        }
    }
}

/// The definition a `lookup`'s binding stands on, for the walks that keep one a binding: it
/// has no `let`.
pub static LOOKUP_DEF: ExprLike = ExprLike::Expr(Expr::Lit(Literal::Int(0)));

/// A cache of a timeline (contract 0.16, rule V33), one layer (contract 0.29; until then a
/// cache held tiers): its capacity, the order its victims are taken in, and what a store that
/// finds no victim does (contract 0.18); when its victims go, and what each runs (contract
/// 0.19).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheDecl {
    pub name: String,
    /// How many members (contract 0.31): each a cache of its own, named by `index`; 1 when
    /// absent. Parameters and literals.
    #[serde(default)]
    pub count: Option<Expr>,
    /// The victim order: the entry whose values are least, compared in turn, is evicted first,
    /// a tie to the entry stored first. Absent, nothing is evicted.
    #[serde(default, deserialize_with = "present")]
    pub order: Option<Vec<Expr>>,
    #[serde(default)]
    pub capacity: Option<Expr>,
    #[serde(default)]
    pub unit: CacheUnit,
    #[serde(default)]
    pub full: Full,
    /// Timed eviction (contract 0.19): victims taken at planned ticks, never at store.
    #[serde(default, deserialize_with = "present")]
    pub evict: Option<TimedEvict>,
    /// The statements each victim runs, on eviction lanes (contract 0.19, rule V35).
    #[serde(default, deserialize_with = "present")]
    pub on_evict: Option<OnEvict>,
}

/// At every planned instant k × `every` from the timeline's start, while lanes remain: if `when`
/// holds, the `count` entries least in the tier's `order` that no lane holds are evicted
/// (contract 0.19). `when` and `count` read parameters, literals, and `tier`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimedEvict {
    pub every: Expr,
    pub when: Expr,
    pub count: Expr,
}

/// `body` run for each victim with `victim` its key, victim i of a batch on eviction lane
/// i mod `lanes`, at the instant of the tick or the store that evicted it (contract 0.19, V35).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnEvict {
    pub lanes: Expr,
    pub body: Body,
}

/// What a `store` does with a chunk the tier holds already (contract 0.19).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Present {
    /// Left as it is.
    #[default]
    Keep,
    /// Touched, in the store's event, before anything is stored (contract 0.23): what a lookup
    /// that stores what it missed does.
    Touch,
}

/// What a store does when the tier has no room and no victim left (contract 0.18).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Full {
    /// The entry is not stored.
    #[default]
    Skip,
    /// The lane waits, in planned time, until a release makes room for the whole lookup.
    Wait,
    /// The walk is refused.
    Fail,
}

impl Full {
    pub fn name(self) -> &'static str {
        match self {
            Full::Skip => "skip",
            Full::Wait => "wait",
            Full::Fail => "fail",
        }
    }
}

/// A counted resource of a timeline (contract 0.18, rule V34): `capacity` units, held by
/// `acquire` and given back by `release`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceDecl {
    pub name: String,
    pub capacity: Expr,
    /// How many members (contract 0.31), each a queue of its own; 1 when absent.
    #[serde(default)]
    pub count: Option<Expr>,
}

/// A cache named in an expression (`used`, `entries`): by name, member 0, or by name and
/// member (contract 0.31).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum CacheRef {
    Name(String),
    Member {
        cache: String,
        index: Box<Expr>,
    },
}

impl CacheRef {
    pub fn name(&self) -> &str {
        match self {
            CacheRef::Name(n) => n,
            CacheRef::Member { cache, .. } => cache,
        }
    }
    pub fn index(&self) -> Option<&Expr> {
        match self {
            CacheRef::Name(_) => None,
            CacheRef::Member { index, .. } => Some(index),
        }
    }
}

/// What a timeline's lanes' draws are keyed by (contract 0.31; `DESIGN_REVIEW.md` §3.100, the
/// note "Item 84's contract: designed and approved", D2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TlKeyed {
    /// The actor instance with the site and the loop indices, as every draw outside.
    #[default]
    Actor,
    /// The site and the loop indices alone: a lane's draws the same on every instance.
    Lanes,
}

/// A timeline's store workers (contract 0.20, rule V36): `lanes` worker lanes the `submit`s
/// naming it go to, by submission ordinal, and `staging`, the bytes their bodies may have issued
/// or queued and not completed in a run before a store would have been dropped.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkersDecl {
    pub name: String,
    pub lanes: Expr,
    pub staging: Expr,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheUnit {
    #[default]
    Entries,
    Bytes,
}

/// The keys whose value the schema lets be a list; `tests/cov_c1.rs` holds them to it.
pub const LIST_KEYS: &[&str] = &[
    "add", "and", "body", "caches", "cat", "ceil_div", "columns", "default", "div", "else", "eq", "expect", "flags", "from", "ge", "gt",
    "keys", "le", "lt", "max", "min", "mixture", "mod", "mode", "mul", "ne", "of", "or", "order", "prefix", "resources", "sub", "then",
    "values", "weights", "workers", "errno",
];

/// A list stands only where the schema has one. serde reads a list as any struct, its fields by
/// their order, so `{"uniform": [1, 9]}` was `{"lo": 1, "hi": 9}` here and refused by `check.py`
/// (RC2).
fn lists(v: &serde_json::Value, key: &str, path: &str) -> anyhow::Result<()> {
    match v {
        serde_json::Value::Array(xs) => {
            if !LIST_KEYS.contains(&key) {
                anyhow::bail!("{path}: a list, where the contract has none");
            }
            // an element is no list, but for a parameter's array of arrays
            let inner = if key == "default" { key } else { "" };
            xs.iter().enumerate().try_for_each(|(i, x)| lists(x, inner, &format!("{path}/{i}")))
        }
        // a format's `writer` settings and the provenance are opaque; a `table`'s keys are a list,
        // a cache statement's an object
        serde_json::Value::Object(o) => o.iter().filter(|(k, _)| *k != "writer" && *k != "provenance").try_for_each(|(k, x)| lists(x, if k == "keys" && !o.contains_key("at") { "" } else { k }, &if path.is_empty() { k.clone() } else { format!("{path}/{k}") })),
        _ => Ok(()),
    }
}

/// The most values an `array` holds, keys a key range (`keys`), and blocks or whole chunks a
/// `chunk_key` hashes: a walk keeps them, so a count is bounded before any of it is taken
/// (2026-12-30, `schema/README.md` §1; `check.py` holds the same).
pub const MAX_ITEMS: i64 = 1 << 24;
/// The most members a cache or a resource has, and lanes a timeline's `parallel` starts.
pub const MAX_MEMBERS: i64 = 1 << 20;

/// What a checker and the walk say of an `array`'s count past `MAX_ITEMS`.
pub fn array_past(name: &str, n: i64) -> String {
    format!("array `{name}`: count {n}, past the {MAX_ITEMS} an array may have")
}

/// Of a key range's.
pub fn keys_past(what: &str, n: i64) -> String {
    format!("{what}: count {n}, past the {MAX_ITEMS} a key range may have")
}

/// Of a cache's or a resource's (`kind`) `count` past `MAX_MEMBERS`.
pub fn members_past(kind: &str, name: &str, n: i64) -> String {
    format!("{kind} `{name}`: count {n}, past the {MAX_MEMBERS} a timeline may have")
}

/// Of a timeline's `parallel`'s width.
pub fn lanes_past(index: &str, n: i64) -> String {
    format!("parallel `{index}`: width {n}, past the {MAX_MEMBERS} lanes a timeline may start at once")
}

/// Load an AST from JSON text: structural checks only. Semantic rules are `validate::check`.
/// Its draws' sites are annotated (`sites::annotate`) and then its `group`s spliced away.
pub fn parse(text: &str) -> anyhow::Result<Ast> {
    let mut ast: Ast = serde_json::from_str(text)?;
    let doc: serde_json::Value = serde_json::from_str(text)?;
    lists(&doc, "", "")?;
    // a document that never names what these passes look for has nothing for them; one with a
    // `\u` escape may spell any of them with it
    let escaped = text.contains("\\u");
    let names = |k: &str| escaped || text.contains(&format!("\"{k}\""));
    if ["clock", "word", "hosts", "host_ranks"].into_iter().any(names) {
        ast.v46 = crate::clock::v46(&doc);
        let timed = crate::clock::names(&doc["actors"]);
        crate::clock::annotate(&mut ast, &timed);
        ast.uses_041 = Uses041 {
            clock: crate::clock::uses(&doc, "clock"),
            word: crate::clock::word_in_actors(&doc),
            hosts: crate::clock::reads_param(&doc, &["hosts", "host_ranks"]),
        };
    }
    if !version_key(&ast.ast).is_some_and(|k| version_key(AST_FLOOR) <= Some(k) && Some(k) <= version_key(AST_VERSION)) {
        anyhow::bail!("ast version `{}` is not one this runner reads, `{}` to `{}`", ast.ast, AST_FLOOR, AST_VERSION);
    }
    if names("permute") {
        ast.uses_042 = Uses042 { permute: crate::clock::uses(&doc, "permute") };
    }
    if names("name_matches") || names("table") {
        let has = |k: &str| crate::clock::uses(&doc, k);
        ast.uses_043 = Uses043 { name_matches: has("name_matches"), table: has("table") };
    }
    crate::sites::annotate(&ast);
    ast.splice_groups();
    Ok(ast)
}

/// The order a timeline's lanes are stepped in (contract 0.30; `DESIGN_REVIEW.md` §3.100, the
/// note "The planner fed by the run: designed and approved"). `Plan`: by planned clock, an op
/// taking no time, as every timeline until 0.30. `Run`: a lane's clock after an op is the time
/// the op completed in the run, so the order of the events that touch the timeline's shared
/// state follows the run; a walk nobody feeds is the planned walk.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TlOrder {
    #[default]
    Plan,
    Run,
}

impl TlOrder {
    pub fn is_plan(&self) -> bool {
        *self == TlOrder::Plan
    }
}

#[cfg(test)]
mod tests {

    /// `each_child` reaches every place an expression may stand under a node: a `word` put in
    /// each is found, a literal there is not (brief item 94's `affine_in_word` asks this).
    #[test]
    fn every_child_of_every_node_is_walked() {
        let cases = [
            r#"{"at": {"ref": "x", "index": W}}"#,
            r#"{"elem": {"array": "a", "index": W}}"#,
            r#"{"run": {"array": "a", "from": W}}"#,
            r#"{"below": {"array": "a", "bound": W}}"#,
            r#"{"draw": W}"#,
            r#"{"draw": {"const": W}}"#,
            r#"{"draw": {"uniform": {"lo": 0, "hi": W}}}"#,
            r#"{"draw": {"normal": {"mean": 1, "sd": 1, "max": W}}}"#,
            r#"{"draw": {"lognormal": {"median": 1, "sigma": 0.5, "min": W}}}"#,
            r#"{"draw": {"mixture": [{"weight": 1, "dist": null}, {"weight": 1, "dist": {"const": W}}]}}"#,
            r#"{"size": {"file": {"dataset": "d", "id": W}}}"#,
            r#"{"offset": {"file": {"of": {"dir": {"dataset": "d", "id": W}}, "chunk": 0}}}"#,
            r#"{"unit_index": {"object": {"namespace": "n", "fields": {"k": W}}}}"#,
            r#"{"units": {"pick": {"dataset": "d", "dist": {"uniform": {"lo": 0, "hi": W}}}}}"#,
            r#"{"chunks": {"unit": {"of": {"ref": "h"}, "index": W}}}"#,
            r#"{"size": {"unit": {"of": {"column": {"of": {"consume": "d"}, "index": W}}}}}"#,
            r#"{"add": [1, W]}"#,
            r#"{"or": [false, W]}"#,
            r#"{"neg": W}"#,
            r#"{"seq_len": W}"#,
            r#"{"cond": {"if": W, "then": 1, "else": 2}}"#,
            r#"{"cond": {"if": true, "then": 1, "else": W}}"#,
            r#"{"cond": {"if": true, "then": {"uniform": {"lo": 0, "hi": W}}, "else": 2}}"#,
            r#"{"cond": {"if": true, "then": {"file": {"dataset": "d", "id": W}}, "else": 2}}"#,
            r#"{"published": {"timeline": "t", "group": W}}"#,
            r#"{"entry": {"timeline": "t", "group": W, "index": 0, "key": "k"}}"#,
            r#"{"entry": {"timeline": "t", "index": W, "key": "k"}}"#,
            r#"{"prev": {"ref": "x", "init": W}}"#,
            r#"{"fresh": W}"#,
            r#"{"shared": {"id": 0, "n": W}}"#,
            r#"{"chunk_key": {"seq": 0, "chunk": 0, "per": W}}"#,
            r#"{"used": {"cache": "c", "index": W}}"#,
            r#"{"entries": {"cache": "c", "index": W}}"#,
            r#"{"permute": {"gen": "ior_lfsr", "n": 4, "seed": 1, "at": W}}"#,
            r#"{"name_matches": {"of": {"file": {"dataset": "d", "id": W}}, "glob": "*"}}"#,
            r#"{"table": {"at": 0, "from": [0, W], "values": [1, 2]}}"#,
            r#"{"table": {"at": 0, "keys": [0], "values": [W], "else": 0}}"#,
            r#"{"table": {"at": 0, "keys": [0], "values": [1], "else": W}}"#,
        ];
        let word = |e: &Expr| any_expr_node(e, &|n| matches!(n, ExprNode::Word(_)));
        for c in cases {
            let with: Expr = serde_json::from_str(&c.replace('W', r#"{"word": {}}"#)).unwrap_or_else(|e| panic!("{c}: {e}"));
            assert!(word(&with), "{c}: the word is not reached");
            let without: Expr = serde_json::from_str(&c.replace('W', "3")).unwrap_or_else(|e| panic!("{c}: {e}"));
            assert!(!word(&without), "{c}");
        }
        // a node with no expression under it has no child
        for c in [r#"{"param": "p"}"#, r#"{"word": {}}"#, r#"{"published": "t"}"#, r#"{"used": "c"}"#, r#"{"size": {"ref": "h"}}"#, r#"{"draw": {"zipf": {"s": 1.1}}}"#] {
            let e: Expr = serde_json::from_str(c).unwrap_or_else(|e| panic!("{c}: {e}"));
            let mut n = 0;
            each_child(&e, &mut |_| n += 1);
            assert_eq!(n, 0, "{c}");
        }
    }
    use super::*;
    use serde_json::{json, Value};

    fn doc(body: Value) -> Ast {
        parse(&json!({"ast": "0.36", "name": "t",
            "namespaces": {"kv": {"pattern": "kv/{key}", "fields": {"key": "int"}, "size": 1, "seed": 1}},
            "actors": {"gpu": {"count": 1, "body": body}}}).to_string())
        .unwrap_or_else(|e| panic!("{e:#}"))
    }

    fn stat(key: i64) -> Value {
        json!({"stat": {"file": {"object": {"namespace": "kv", "fields": {"key": key}}}, "expect": ["ENOENT"]}})
    }

    /// The walks reach the bodies of a `cond`'s `else` and of an `answer`'s branches.
    #[test]
    fn the_walks_reach_every_branch() {
        let a = doc(json!([{"cond": {"if": {"eq": [1, 1]}, "then": [], "else": [{"demand": {"values": {"lane": 0, "len": 1}}}]}}]));
        assert!(a.has_demand());
        let a = doc(json!([{"cond": {"if": {"eq": [1, 1]}, "then": [stat(0)]}}]));
        assert!(!a.has_demand());
        let a = doc(json!([{"answer": {"op": stat(0), "match": {"errno": ["ENOENT"]}, "plan": {"eq": [1, 1]},
            "then": [{"group": {"name": "g1", "measure": "m1", "body": [stat(1)]}}],
            "else": [{"group": {"name": "g2", "measure": "m2", "body": [stat(2)]}}]}}]));
        assert_eq!(a.span_names().into_iter().collect::<Vec<_>>(), ["m1", "m2"]);
        let body = &doc(json!([{"cond": {"if": {"eq": [1, 1]}, "then": [stat(0)], "else": [{"close": {"file": {"object": {"namespace": "kv", "fields": {"key": 3}}}, "expect": ["EBADF"]}}]}}])).actors["gpu"].body;
        assert!(any_node(body, &|n| n.expect().is_some_and(|e| e == ["EBADF"])));
        assert!(!any_node(body, &|n| matches!(n, Node::Keep { .. })));
    }

    /// Every word's name is the one it is read by.
    #[test]
    fn names_read_back() {
        for k in ["int", "float", "bool", "str", "dist", "array"] {
            assert_eq!(serde_json::from_value::<Kind>(json!(k)).unwrap().name(), k);
        }
        for c in ["stored", "touched", "freed", "hits", "pos", "size"] {
            assert_eq!(serde_json::from_value::<CachedAttr>(json!(c)).unwrap().name(), c);
        }
        for f in ["skip", "wait", "fail"] {
            assert_eq!(serde_json::from_value::<Full>(json!(f)).unwrap().name(), f);
        }
        for f in FallocFlag::ALL {
            assert_eq!(FallocFlag::from_name(f.name()), Some(f));
        }
    }

    #[test]
    fn a_mode_fallocate_refuses() {
        use FallocFlag::*;
        assert_eq!(FallocFlag::refused(&[COLLAPSE_RANGE, KEEP_SIZE]).as_deref(), Some("COLLAPSE_RANGE with KEEP_SIZE: it takes no other flag"));
        assert_eq!(FallocFlag::refused(&[ZERO_RANGE, KEEP_SIZE]), None);
    }

    #[test]
    fn an_array_of_arrays_is_refused() {
        let e = serde_json::from_value::<Param>(json!({"kind": "array", "items": "array"})).unwrap_err().to_string();
        assert!(e.contains("`items` may not be `array`"), "{e}");
    }

    #[test]
    fn a_fresh_clones_its_count() {
        let f: Fresh = serde_json::from_value(json!(3)).unwrap();
        assert_eq!(format!("{:?}", f.clone().n), format!("{:?}", f.n));
    }
}
